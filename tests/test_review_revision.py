from datetime import date
from pathlib import Path

import pytest

from invoicecover.aging_features import service as aging
from invoicecover.aging_features.contracts import FeatureScaler
from invoicecover.credit_terms.contracts import ReviewPolicy, Term
from invoicecover.credit_terms.engine import dispatch
from invoicecover.invoice_cutoff.contracts import Bill
from invoicecover.repayment_clock.contracts import CashTransfer
from invoicecover.repayment_clock.engine import reconcile_transfers
from invoicecover.term_scorecard import service as model
from invoicecover.review_revision.contracts import (
    Baseline,
    CorrectionBundle,
    CorrectionLedger,
    CorrectionStatus,
    DispositionEffect,
)
from invoicecover.review_revision.engine import (
    append_ledger,
    batch_fingerprint,
    build_sheet,
    sheet_fingerprint,
)
from invoicecover.review_revision.service import (
    correction_rows,
    deferred_rows,
    evidence,
    read_corrections,
)
from invoicecover.term_scorecard.contracts import Scorecard

CUTOFF = date(2026, 9, 1)
DATA = Path(__file__).resolve().parents[1] / "sample_data"


def bill(number, debtor, issued, due, posted, revision, cents, *, void=False):
    return Bill(
        number=number,
        debtor=debtor,
        channel="线上批发",
        issued=issued,
        due=due,
        posted=posted,
        revision=revision,
        cents=cents,
        void=void,
    )


def transfer(receipt, invoice, happened, recorded, cents):
    return CashTransfer(receipt, invoice, happened, recorded, cents)


def card():
    # 仅对「逾期比例」给大权重，其余维度零权重；校准带把高分映到 1、低分映到 0，
    # 让重评概率完全由真实账龄聚合决定，便于构造确定性翻转。
    scaler = FeatureScaler(
        center=(0.0,) * 6,
        scales=(1.0,) * 6,
        minimum=(-1e9,) * 6,
        maximum=(1e9,) * 6,
    )
    from invoicecover.term_scorecard.contracts import CalibrationBand

    return Scorecard(
        scaler=scaler,
        weights=(0.0, 10.0, 0.0, 0.0, 0.0, 0.0),
        intercept=0.0,
        bands=(
            CalibrationBand(0.6, 2, 0),
            CalibrationBand(1.0, 2, 2),
        ),
        cutoff=date(2026, 6, 1),
        train_count=4,
        calibration_count=4,
        model_id="card-v1",
    )


def baseline_bundle(bills, transfers, decisions, policy):
    return Baseline(
        cutoff=CUTOFF,
        policy=policy,
        card=card(),
        decisions=tuple(decisions),
        bills=tuple(bills),
        transfers=tuple(transfers),
        run_id="run-1",
    )


def make_baseline():
    # 甲：账单已到期且未付，逾期比例 1，高风险待复核；乙：账单未到期，低风险保留
    bills = [
        bill("INV-A", "甲户", date(2026, 7, 1), date(2026, 7, 20), CUTOFF, 1, 100_000),
        bill("INV-B", "乙户", date(2026, 8, 20), date(2026, 9, 20), CUTOFF, 1, 50_000),
    ]
    # 基线与更正重评走同一条聚合-评分-裁定链路，保证无变更时结论逐字复现
    cash = reconcile_transfers(tuple(bills), (), (), CUTOFF)
    vintages = aging.aggregate(tuple(bills), cash.statements, CUTOFF)
    scores = model.evaluate_with_card(card(), vintages)
    policy = ReviewPolicy(0, high_risk=0.72, medium_risk=0.42, severe_cents=10_000_000)
    queue = dispatch(vintages, scores, policy)
    return bills, queue.decisions, policy


def bundle(bills=(), transfers=(), referenced=frozenset(), ref="COR-1"):
    return CorrectionBundle(CUTOFF, tuple(bills), tuple(transfers), referenced, ref)


def test_unreferenced_flip_is_withdrawn_and_resent():
    bills, decisions, policy = make_baseline()
    base = baseline_bundle(bills, [], decisions, policy)
    # 甲户全部回款，逾期清零，同口径重评应退出待复核
    payment = transfer("RC-X", "INV-A", date(2026, 8, 30), CUTOFF, 100_000)
    sheet = build_sheet(base, bundle(transfers=[payment]))
    row = next(item for item in sheet.corrections if item.debtor == "甲户")
    assert row.status == CorrectionStatus.WITHDRAWN_RESENT
    assert row.effect == DispositionEffect.SUPERSEDED
    assert row.original.term == Term.WAIT
    assert row.revised.term == Term.STANDARD
    assert row.active_decision.term == Term.STANDARD
    assert row.exposure.delta_cents == -100_000
    assert row.overdue.delta_cents == -100_000


def test_referenced_flip_only_registers_difference_and_keeps_original():
    bills, decisions, policy = make_baseline()
    base = baseline_bundle(bills, [], decisions, policy)
    payment = transfer("RC-X", "INV-A", date(2026, 8, 30), CUTOFF, 100_000)
    sheet = build_sheet(base, bundle(transfers=[payment], referenced=frozenset({"甲户"})))
    row = next(item for item in sheet.corrections if item.debtor == "甲户")
    assert row.status == CorrectionStatus.DIFFERENCE_LOCKED
    assert row.effect == DispositionEffect.LOCKED
    # 重评结论确实翻转，但当前有效处置仍是原结论
    assert row.revised.term == Term.STANDARD
    assert row.active_decision.term == Term.WAIT
    assert row.original.term == Term.WAIT


def test_unchanged_revaluation_is_confirmed_without_withdrawal():
    bills, decisions, policy = make_baseline()
    base = baseline_bundle(bills, [], decisions, policy)
    # 乙户部分回款但仍未到期、低风险，处置不变
    payment = transfer("RC-Y", "INV-B", date(2026, 8, 31), CUTOFF, 10_000)
    sheet = build_sheet(base, bundle(transfers=[payment]))
    row = next(item for item in sheet.corrections if item.debtor == "乙户")
    assert row.status == CorrectionStatus.CONFIRMED
    assert row.active_decision.term == Term.STANDARD
    assert row.exposure.delta_cents == -10_000


def test_untouched_debtor_keeps_original_and_zero_difference():
    bills, decisions, policy = make_baseline()
    base = baseline_bundle(bills, [], decisions, policy)
    sheet = build_sheet(base, bundle())
    rows = {item.debtor: item for item in sheet.corrections}
    assert all(item.status == CorrectionStatus.UNTOUCHED for item in rows.values())
    assert all(item.exposure.delta_cents == 0 for item in rows.values())
    assert all(item.active_decision.term == item.original.term for item in rows.values())


def test_post_cutoff_documents_are_deferred_to_next_period():
    bills, decisions, policy = make_baseline()
    base = baseline_bundle(bills, [], decisions, policy)
    late_bill = bill(
        "INV-C", "甲户", date(2026, 7, 1), date(2026, 7, 20), date(2026, 9, 2), 2, 9_000
    )
    late_cash = transfer(
        "RC-LATE", "INV-A", date(2026, 9, 2), date(2026, 9, 3), 50_000
    )
    sheet = build_sheet(base, bundle(bills=[late_bill], transfers=[late_cash]))
    references = {item.reference for item in sheet.deferred}
    assert references == {"INV-C", "RC-LATE"}
    assert all(item.reason for item in sheet.deferred)
    # 顺延凭证不改变本期任何户的处置与差异
    assert all(item.status == CorrectionStatus.UNTOUCHED for item in sheet.corrections)
    projected = deferred_rows(sheet)
    assert projected and all(row["金额（元）"] > 0 for row in projected)


def test_correction_uses_frozen_scorecard_identity():
    bills, decisions, policy = make_baseline()
    base = baseline_bundle(bills, [], decisions, policy)
    sheet = build_sheet(base, bundle())
    assert sheet.model_id == "card-v1"


def test_swapped_scorecard_cannot_explain_old_conclusion():
    from dataclasses import replace as dc_replace

    from invoicecover.review_revision.engine import assert_same_scorecard

    bills, decisions, policy = make_baseline()
    base = baseline_bundle(bills, [], decisions, policy)
    foreign = dc_replace(base.card, model_id="card-v2-retrained")
    with pytest.raises(ValueError, match="评分卡不一致"):
        assert_same_scorecard(base, foreign)
    # 同一张卡（同 model_id）放行
    assert_same_scorecard(base, base.card)


def test_stale_revision_cannot_overwrite_delivered_bill():
    bills, decisions, policy = make_baseline()
    base = baseline_bundle(bills, [], decisions, policy)
    stale = bill("INV-A", "甲户", date(2026, 7, 1), date(2026, 7, 20), CUTOFF, 1, 10_000)
    with pytest.raises(ValueError, match="版本未递增"):
        build_sheet(base, bundle(bills=[stale]))


def test_rerun_same_bundle_does_not_duplicate_ledger_entries():
    bills, decisions, policy = make_baseline()
    base = baseline_bundle(bills, [], decisions, policy)
    payload = bundle(
        transfers=[transfer("RC-X", "INV-A", date(2026, 8, 30), CUTOFF, 100_000)]
    )
    sheet = build_sheet(base, payload)
    ledger = append_ledger(CorrectionLedger(), payload, sheet, "run-1")
    repeated = append_ledger(ledger, payload, sheet, "run-1")
    assert repeated is ledger
    assert len(repeated.entries) == len(ledger.entries) == 1
    assert batch_fingerprint(payload) in repeated.seen_fingerprints


def test_distinct_batches_append_versions_and_keep_previous():
    bills, decisions, policy = make_baseline()
    base = baseline_bundle(bills, [], decisions, policy)
    first_payload = bundle(
        transfers=[transfer("RC-1", "INV-A", date(2026, 8, 29), CUTOFF, 40_000)],
        ref="COR-1",
    )
    second_payload = bundle(
        transfers=[
            transfer("RC-1", "INV-A", date(2026, 8, 29), CUTOFF, 40_000),
            transfer("RC-2", "INV-A", date(2026, 8, 30), CUTOFF, 60_000),
        ],
        ref="COR-2",
    )
    ledger = CorrectionLedger()
    sheet1 = build_sheet(base, first_payload)
    ledger = append_ledger(ledger, first_payload, sheet1, "run-1")
    sheet2 = build_sheet(base, second_payload)
    ledger = append_ledger(ledger, second_payload, sheet2, "run-2")
    assert [entry.sequence for entry in ledger.entries] == [1, 2]
    assert {entry.batch_ref for entry in ledger.entries} == {"COR-1", "COR-2"}
    # 上一版指纹与结论仍保留在流水里，新版本另起一条而不覆盖
    assert ledger.entries[0].sheet_fingerprint == sheet_fingerprint(sheet1)
    assert ledger.entries[1].sheet_fingerprint == sheet_fingerprint(sheet2)
    assert sheet_fingerprint(sheet1) != sheet_fingerprint(sheet2)
    assert ledger.entries[0].before_term == str(Term.WAIT)
    assert ledger.entries[-1].after_term == str(Term.STANDARD)


def test_duplicate_receipt_in_file_is_deduped_not_double_applied():
    payload = read_corrections(
        DATA / "september_correction_invoices.csv",
        DATA / "september_correction_receipts.csv",
        cutoff=CUTOFF,
        referenced=frozenset({"灵石代理"}),
        batch_ref="COR-FILE",
    )
    receipts = [t.receipt for t in payload.transfers]
    assert len(receipts) == len(set(receipts))
    assert "RC-20-1" in receipts


def test_sample_data_exercises_each_correction_status():
    from invoicecover.review_revision.workflow import correct_period, freeze_baseline

    baseline = freeze_baseline(
        DATA, cutoff=CUTOFF, split=date(2026, 6, 1), seats=6, run_id="run-base"
    )
    sheet, ledger = correct_period(
        baseline,
        DATA,
        bill_file="september_correction_invoices.csv",
        receipt_file="september_correction_receipts.csv",
        referenced_file="september_referenced_decisions.csv",
        batch_ref="COR-2026-09-A",
        ledger=CorrectionLedger(),
        run_id="run-base",
    )
    by_status = {}
    for item in sheet.corrections:
        by_status.setdefault(item.status, []).append(item.debtor)
    assert "南湖商贸" in by_status[CorrectionStatus.WITHDRAWN_RESENT]
    assert "海西配件" in by_status[CorrectionStatus.WITHDRAWN_RESENT]
    locked = next(item for item in sheet.corrections if item.debtor == "灵石代理")
    assert locked.status == CorrectionStatus.DIFFERENCE_LOCKED
    assert locked.active_decision.term == Term.STANDARD
    assert locked.revised.term == Term.WAIT
    assert "临港包装" in by_status[CorrectionStatus.CONFIRMED]
    assert {item.reference for item in sheet.deferred} == {"BX-15-1", "RC-21-1"}
    # 证据投影逐户给出状态、有效处置和差异
    projected = {row["经销商"]: row for row in correction_rows(sheet)}
    assert projected["灵石代理"]["当前有效处置"] == Term.STANDARD
    assert projected["海西配件"]["未结差异（元）"] == -4809.50
    stage = evidence(sheet, ledger, "run-base")
    assert stage["评分卡"] == baseline.card.model_id
    assert stage["ledger"] and stage["fingerprints"]["ledger_entries"] >= 1


def test_bundle_requires_batch_reference_and_unique_documents():
    with pytest.raises(ValueError, match="登记编号"):
        CorrectionBundle(CUTOFF, (), (), frozenset(), "")
    duplicate = [
        transfer("RC-DUP", "INV-A", CUTOFF, CUTOFF, 100),
        transfer("RC-DUP", "INV-A", CUTOFF, CUTOFF, 200),
    ]
    with pytest.raises(ValueError, match="回单编号重复"):
        bundle(transfers=duplicate)


def test_cutoff_mismatch_is_rejected():
    bills, decisions, policy = make_baseline()
    base = baseline_bundle(bills, [], decisions, policy)
    payload = CorrectionBundle(
        date(2026, 9, 2), (), (), frozenset(), "COR-OTHER"
    )
    with pytest.raises(ValueError, match="截止日"):
        build_sheet(base, payload)
