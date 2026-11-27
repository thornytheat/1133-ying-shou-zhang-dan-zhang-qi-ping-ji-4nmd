from datetime import date
from pathlib import Path

from .review_revision import workflow as revision_workflow
from .pipeline import AS_OF, DATA, SPLIT
from .review_revision.contracts import CorrectionLedger
from .review_revision.service import evidence

CORRECTION_BILLS = "september_correction_invoices.csv"
CORRECTION_RECEIPTS = "september_correction_receipts.csv"
REFERENCED = "september_referenced_decisions.csv"
DEFAULT_SEATS = 6


class CorrectionSession:
    """进程内保存冻结基线与版本流水，支撑撤回中断恢复与重跑幂等。"""

    def __init__(self, data_dir: Path = DATA, seats: int = DEFAULT_SEATS):
        self._seats = seats
        self._baseline = revision_workflow.freeze_baseline(
            data_dir,
            cutoff=AS_OF,
            split=SPLIT,
            seats=seats,
            run_id=f"baseline-seats-{seats}",
        )
        self._ledger = CorrectionLedger()
        self._latest = None

    @property
    def baseline(self):
        return self._baseline

    def apply(self, *, batch_ref, seats=None):
        seats = self._seats if seats is None else seats
        if seats != self._seats:
            raise ValueError("更正必须沿用交付时的复核名额")
        sheet, self._ledger = revision_workflow.correct_period(
            self._baseline,
            DATA,
            bill_file=CORRECTION_BILLS,
            receipt_file=CORRECTION_RECEIPTS,
            referenced_file=REFERENCED,
            batch_ref=batch_ref,
            ledger=self._ledger,
            run_id=self._baseline.run_id,
        )
        self._latest = sheet
        return evidence(sheet, self._ledger, self._baseline.run_id)

    @property
    def ledger(self):
        return self._ledger
