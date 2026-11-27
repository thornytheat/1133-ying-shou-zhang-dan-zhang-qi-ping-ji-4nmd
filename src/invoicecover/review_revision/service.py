from csv import DictReader
from datetime import date
from pathlib import Path

from ..invoice_cutoff.engine import read_bill
from ..repayment_clock.engine import transfer_row
from .contracts import (
    Baseline,
    CorrectionBundle,
    CorrectionLedger,
    CorrectionSheet,
    CorrectionStatus,
)
from .engine import append_ledger, build_sheet, sheet_fingerprint


def build_baseline(
    *, cutoff, policy, card, decisions, bills, transfers, run_id
) -> Baseline:
    """从交付运行的原始对象固化基线，保留当时评分卡、政策、账单与回单。"""
    return Baseline(
        cutoff,
        policy,
        card,
        decisions,
        tuple(bills),
        tuple(transfers),
        run_id,
    )


def read_corrections(
    bill_path: Path, transfer_path: Path, *, cutoff: date, referenced, batch_ref: str
) -> CorrectionBundle:
    with bill_path.open(newline="", encoding="utf-8-sig") as source:
        bills = tuple(
            bill for bill in (
                _safe_bill(row) for row in DictReader(source)
            ) if bill is not None
        )
    with transfer_path.open(newline="", encoding="utf-8-sig") as source:
        transfers = tuple(
            transfer for transfer in (
                _safe_transfer(row) for row in DictReader(source)
            ) if transfer is not None
        )
    return CorrectionBundle(
        cutoff,
        bills,
        _dedupe_transfers(transfers),
        frozenset(referenced),
        batch_ref,
    )


def _dedupe_transfers(transfers):
    # 同一回单编号重复送达且内容一致时按同一笔处理，保证重跑不重复入账
    unique = {}
    for transfer in transfers:
        previous = unique.get(transfer.receipt)
        if previous is not None and transfer != previous:
            raise ValueError(f"回单 {transfer.receipt} 在更正文件内存在冲突版本")
        unique.setdefault(transfer.receipt, transfer)
    return tuple(unique.values())


def _safe_bill(row):
    try:
        return read_bill(row)
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def _safe_transfer(row):
    try:
        return transfer_row(row)
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def run_correction(
    baseline: Baseline,
    bundle: CorrectionBundle,
    ledger: CorrectionLedger,
    run_id: str,
):
    sheet = build_sheet(baseline, bundle)
    updated = append_ledger(ledger, bundle, sheet, run_id)
    return sheet, updated


def status_counts(sheet: CorrectionSheet):
    # 顺延下期是凭证级状态，不计入逐户更正状态
    debtor_statuses = [
        status
        for status in CorrectionStatus
        if status != CorrectionStatus.DEFERRED
    ]
    counts = {status.value: 0 for status in debtor_statuses}
    for row in sheet.corrections:
        counts[row.status.value] += 1
    return counts


def correction_rows(sheet: CorrectionSheet):
    rows = []
    for row in sheet.corrections:
        rows.append(
            {
                "经销商": row.debtor,
                "更正状态": row.status,
                "原处置": row.original.term,
                "重评处置": None if row.revised is None else row.revised.term,
                "当前有效处置": row.active_decision.term,
                "处置效力": row.effect,
                "原未结（元）": row.exposure.before_cents / 100,
                "现未结（元）": row.exposure.after_cents / 100,
                "未结差异（元）": row.exposure.delta_cents / 100,
                "原逾期（元）": row.overdue.before_cents / 100,
                "现逾期（元）": row.overdue.after_cents / 100,
                "逾期差异（元）": row.overdue.delta_cents / 100,
                "原逾期概率": _round(row.probability_before),
                "现逾期概率": _round(row.probability_after),
                "依据": "；".join(row.reasons),
                "凭证": "、".join(row.documents) if row.documents else "—",
            }
        )
    return rows


def _round(value):
    return round(value, 5) if value is not None else None


def deferred_rows(sheet: CorrectionSheet):
    return [
        {
            "凭证类型": row.kind,
            "编号": row.reference,
            "归属": row.debtor,
            "到账/开票日": row.event_date.isoformat(),
            "入账日": row.record_date.isoformat(),
            "金额（元）": row.cents / 100,
            "说明": row.reason,
        }
        for row in sheet.deferred
    ]


def evidence(sheet: CorrectionSheet, ledger: CorrectionLedger, run_id: str):
    counts = status_counts(sheet)
    return {
        "title": "复核单更正",
        "summary": (
            f"批次 {sheet.batch_ref}｜撤回重发 {counts[CorrectionStatus.WITHDRAWN_RESENT.value]} 户，"
            f"差异登记 {counts[CorrectionStatus.DIFFERENCE_LOCKED.value]} 户，"
            f"顺延下期 {len(sheet.deferred)} 笔"
        ),
        "评分卡": sheet.model_id,
        "截止日": sheet.cutoff.isoformat(),
        "records": correction_rows(sheet),
        "deferred": deferred_rows(sheet),
        "status_counts": counts,
        "ledger": [
            {
                "版本": entry.sequence,
                "批次": entry.batch_ref,
                "运行": entry.run_id,
                "经销商": entry.debtor,
                "更正状态": entry.status,
                "原处置": entry.before_term,
                "重评处置": entry.after_term,
                "处置效力": entry.effect,
                "未结差异（分）": entry.exposure_delta_cents,
                "逾期差异（分）": entry.overdue_delta_cents,
            }
            for entry in ledger.entries
        ],
        "fingerprints": {
            "run_id": run_id,
            "sheet": sheet_fingerprint(sheet)[:12],
            "ledger_entries": len(ledger.entries),
        },
    }
