from hashlib import sha256

from ..aging_features import service as aging
from ..credit_terms.engine import dispatch
from ..credit_terms.contracts import QueueSheet
from ..invoice_cutoff.contracts import Bill
from ..repayment_clock.contracts import CashTransfer
from ..repayment_clock.engine import reconcile_transfers
from ..term_scorecard import service as model
from .contracts import (
    AmountDifference,
    Baseline,
    CorrectionBundle,
    CorrectionLedger,
    CorrectionSheet,
    CorrectionStatus,
    DebtorCorrection,
    DeferredRecord,
    DispositionEffect,
    LedgerEntry,
)


def _fingerprint(payload) -> str:
    return sha256(repr(payload).encode("utf-8")).hexdigest()


def batch_fingerprint(bundle: CorrectionBundle) -> str:
    """对同一批更正凭证给出稳定指纹，重跑结果相同，用于幂等。"""
    bills = tuple(
        sorted(
            (
                bill.number,
                bill.revision,
                bill.cents,
                bill.void,
                bill.posted.isoformat(),
            )
            for bill in bundle.bills
        )
    )
    transfers = tuple(
        sorted(
            (
                transfer.receipt,
                transfer.invoice,
                transfer.happened.isoformat(),
                transfer.recorded.isoformat(),
                transfer.cents,
            )
            for transfer in bundle.transfers
        )
    )
    return _fingerprint(
        (bundle.cutoff.isoformat(), bundle.batch_ref, bills, transfers)
    )


def _split_documents(bundle: CorrectionBundle):
    """截止日（含）之后才到账或入账的凭证顺延下期，不进入本期重评。"""
    current_bills, current_transfers, deferred = [], [], []
    for bill in bundle.bills:
        if bill.posted > bundle.cutoff:
            deferred.append(
                DeferredRecord(
                    "账单",
                    bill.number,
                    bill.debtor,
                    bill.issued,
                    bill.posted,
                    bill.cents,
                    "入账日晚于复核截止日",
                )
            )
        else:
            current_bills.append(bill)
    for transfer in bundle.transfers:
        if transfer.recorded > bundle.cutoff or transfer.happened > bundle.cutoff:
            deferred.append(
                DeferredRecord(
                    "回单",
                    transfer.receipt,
                    transfer.invoice,
                    transfer.happened,
                    transfer.recorded,
                    transfer.cents,
                    "到账或入账晚于复核截止日",
                )
            )
        else:
            current_transfers.append(transfer)
    return tuple(current_bills), tuple(current_transfers), tuple(deferred)


def _merge_bills(baseline: Baseline, corrections: tuple[Bill, ...]):
    """以账单编号归并版本，更正版本号必须更新，禁止用旧版本覆盖已交付结论。"""
    merged = {bill.number: bill for bill in baseline.bills}
    for bill in corrections:
        previous = merged.get(bill.number)
        if previous is not None and bill.revision <= previous.revision:
            raise ValueError(f"账单 {bill.number} 更正版本未递增，拒绝覆盖")
        merged[bill.number] = bill
    return tuple(sorted(merged.values(), key=lambda bill: bill.number))


def _merge_transfers(
    baseline: Baseline, corrections: tuple[CashTransfer, ...]
) -> tuple[CashTransfer, ...]:
    # 同一回单编号重传必须与原记录逐字段一致，否则属于编号冲突，交给 reconcile 隔离
    merged = {transfer.receipt: transfer for transfer in baseline.transfers}
    for transfer in corrections:
        previous = merged.get(transfer.receipt)
        if previous is not None and transfer != previous:
            raise ValueError(f"回单 {transfer.receipt} 与已交付记录冲突")
        merged.setdefault(transfer.receipt, transfer)
    return tuple(sorted(merged.values(), key=lambda item: item.receipt))


def assert_same_scorecard(baseline: Baseline, card) -> None:
    """更正评分卡必须与交付时冻结的卡逐字一致，禁止用换过的卡解释旧结论。"""
    if card.model_id != baseline.card.model_id:
        raise ValueError("更正评分卡与原结论评分卡不一致，禁止用新评分卡解释旧结论")


def reevaluate(baseline: Baseline, bundle: CorrectionBundle):
    """沿用原评分卡与原政策，在截止日边界内合并凭证后整册重评。"""
    if bundle.cutoff != baseline.cutoff:
        raise ValueError("更正截止日必须与原复核单一致")
    current_bills, current_transfers, deferred = _split_documents(bundle)
    bills = _merge_bills(baseline, current_bills)
    transfers = _merge_transfers(baseline, current_transfers)
    # 评分只能引用原结论当时的评分卡；该卡冻结的尺度与校准带不随更正重拟合
    frozen_card = baseline.card
    assert_same_scorecard(baseline, frozen_card)
    cash = reconcile_transfers(bills, transfers, (), baseline.cutoff)
    vintages = aging.aggregate(bills, cash.statements, baseline.cutoff)
    scores = model.evaluate_with_card(frozen_card, vintages)
    queue: QueueSheet = dispatch(vintages, scores, baseline.policy)
    return bills, cash, queue, deferred


def _difference(before: int, after: int) -> AmountDifference:
    return AmountDifference(before, after)


def build_sheet(baseline: Baseline, bundle: CorrectionBundle) -> CorrectionSheet:
    bills, _cash, queue, deferred = reevaluate(baseline, bundle)
    revised_by_debtor = {row.debtor: row for row in queue.decisions}
    original_by_debtor = {row.debtor: row for row in baseline.decisions}
    invoice_debtor = {bill.number: bill.debtor for bill in bills}

    touched: set[str] = set()
    documents_by_debtor: dict[str, list[str]] = {}
    for bill in bundle.bills:
        if bill.posted <= bundle.cutoff and bill.debtor in original_by_debtor:
            touched.add(bill.debtor)
            documents_by_debtor.setdefault(bill.debtor, []).append(bill.number)
    for transfer in bundle.transfers:
        if transfer.recorded > bundle.cutoff or transfer.happened > bundle.cutoff:
            continue
        debtor = invoice_debtor.get(transfer.invoice)
        if debtor in original_by_debtor:
            touched.add(debtor)
            documents_by_debtor.setdefault(debtor, []).append(transfer.receipt)

    corrections = []
    for debtor in sorted(original_by_debtor):
        original = original_by_debtor[debtor]
        documents = tuple(sorted(set(documents_by_debtor.get(debtor, ()))))
        if debtor not in touched:
            corrections.append(
                DebtorCorrection(
                    debtor,
                    CorrectionStatus.UNTOUCHED,
                    original,
                    original,
                    DispositionEffect.ACTIVE,
                    _difference(original.exposure, original.exposure),
                    _difference(original.overdue, original.overdue),
                    original.risk,
                    original.risk,
                    ("本批更正未触及该户",),
                    documents,
                )
            )
            continue

        revised = revised_by_debtor[debtor]
        exposure = _difference(original.exposure, revised.exposure)
        overdue = _difference(original.overdue, revised.overdue)
        flipped = original.term != revised.term
        reasons = [
            f"未结差异 {exposure.delta_cents / 100:.2f} 元",
            f"逾期差异 {overdue.delta_cents / 100:.2f} 元",
        ]
        if not flipped:
            status, effect = CorrectionStatus.CONFIRMED, DispositionEffect.ACTIVE
            reasons.insert(0, "同口径重评后处置不变")
        elif debtor in bundle.referenced:
            status, effect = (
                CorrectionStatus.DIFFERENCE_LOCKED,
                DispositionEffect.LOCKED,
            )
            reasons.insert(0, "原结论已被开票或合同引用，差异仅登记不撤回")
        else:
            status, effect = (
                CorrectionStatus.WITHDRAWN_RESENT,
                DispositionEffect.SUPERSEDED,
            )
            reasons.insert(0, f"原结论撤回，重发为「{revised.term}」")
        corrections.append(
            DebtorCorrection(
                debtor,
                status,
                original,
                revised,
                effect,
                exposure,
                overdue,
                original.risk,
                revised.risk,
                tuple(reasons),
                documents,
            )
        )

    return CorrectionSheet(
        baseline.cutoff,
        baseline.policy,
        baseline.card.model_id,
        bundle.batch_ref,
        tuple(corrections),
        deferred,
        queue.open_seats,
    )


def sheet_fingerprint(sheet: CorrectionSheet) -> str:
    payload = tuple(
        (
            row.debtor,
            str(row.status),
            str(row.original.term),
            None if row.revised is None else str(row.revised.term),
            str(row.effect),
            row.exposure.before_cents,
            row.exposure.after_cents,
            row.overdue.before_cents,
            row.overdue.after_cents,
        )
        for row in sheet.corrections
    )
    return _fingerprint((sheet.batch_ref, sheet.model_id, payload))


def append_ledger(
    ledger: CorrectionLedger,
    bundle: CorrectionBundle,
    sheet: CorrectionSheet,
    run_id: str,
) -> CorrectionLedger:
    """同一批更正重跑返回原流水，不重复写入；新版本顺序追加，旧版保留。"""
    fingerprint = batch_fingerprint(bundle)
    if fingerprint in ledger.seen_fingerprints:
        return ledger
    entries = list(ledger.entries)
    sequence = ledger.next_sequence
    sheet_fp = sheet_fingerprint(sheet)
    for row in sheet.corrections:
        if row.status == CorrectionStatus.UNTOUCHED:
            continue
        entries.append(
            LedgerEntry(
                sequence,
                bundle.batch_ref,
                fingerprint,
                run_id,
                sheet_fp,
                row.status,
                row.debtor,
                str(row.original.term),
                None if row.revised is None else str(row.revised.term),
                row.effect,
                row.exposure.delta_cents,
                row.overdue.delta_cents,
            )
        )
    return CorrectionLedger(
        tuple(entries),
        ledger.seen_fingerprints | {fingerprint},
    )
