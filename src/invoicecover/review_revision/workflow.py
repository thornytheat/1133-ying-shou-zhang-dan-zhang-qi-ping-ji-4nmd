from csv import DictReader
from datetime import date
from pathlib import Path

from ..aging_features import service as aging
from ..credit_terms import service as review
from ..invoice_cutoff import service as invoice
from ..repayment_clock import service as payments
from ..repayment_clock.engine import transfer_row
from ..term_scorecard import service as model
from .contracts import Baseline, CorrectionLedger
from .service import build_baseline, read_corrections, run_correction


def _raw_transfers(path: Path):
    transfers = []
    with path.open(newline="", encoding="utf-8-sig") as source:
        for row in DictReader(source):
            try:
                transfers.append(transfer_row(row))
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
    return tuple(transfers)


def _read_referenced(path: Path):
    if not path.exists():
        return frozenset()
    with path.open(newline="", encoding="utf-8-sig") as source:
        return frozenset(row["debtor"].strip() for row in DictReader(source) if row.get("debtor"))


def freeze_baseline(data_dir: Path, *, cutoff: date, split: date, seats: int, run_id: str):
    """复现交付运行并固化当时的评分卡、政策、账单与回单。"""
    invoices = invoice.from_csv(data_dir / "september_open_invoices.csv", cutoff=cutoff)
    cash = payments.from_csv(data_dir / "clearing_house_receipts.csv", invoices)
    accounts = aging.aggregate(invoices.bills, cash.statements, cutoff)
    history = aging.training_periods(
        data_dir / "matured_month_end_snapshots.csv", cutoff
    )
    risk_model = model.fit(history, split)
    scores = model.evaluate_book(risk_model, accounts)
    queue = review.dispatch(accounts, scores, review.ReviewPolicy(seats))
    transfers = _raw_transfers(data_dir / "clearing_house_receipts.csv")
    return build_baseline(
        cutoff=cutoff,
        policy=queue.policy,
        card=risk_model.card,
        decisions=queue.decisions,
        bills=invoices.bills,
        transfers=transfers,
        run_id=run_id,
    )


def correct_period(
    baseline: Baseline,
    data_dir: Path,
    *,
    bill_file: str,
    receipt_file: str,
    referenced_file: str | None,
    batch_ref: str,
    ledger: CorrectionLedger,
    run_id: str,
):
    referenced = (
        _read_referenced(data_dir / referenced_file) if referenced_file else frozenset()
    )
    bundle = read_corrections(
        data_dir / bill_file,
        data_dir / receipt_file,
        cutoff=baseline.cutoff,
        referenced=referenced,
        batch_ref=batch_ref,
    )
    return run_correction(baseline, bundle, ledger, run_id)
