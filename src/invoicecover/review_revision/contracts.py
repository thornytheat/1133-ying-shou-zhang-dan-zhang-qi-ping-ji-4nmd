from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum

from ..credit_terms.contracts import Decision, ReviewPolicy
from ..invoice_cutoff.contracts import Bill
from ..repayment_clock.contracts import CashTransfer
from ..term_scorecard.contracts import Scorecard


class CorrectionStatus(StrEnum):
    # 原结论未被引用，更正触发处置翻转，撤回原结论并以同口径重发
    WITHDRAWN_RESENT = "撤回重发"
    # 原结论已被开票/合同引用，只能登记差异，原结论保持不变
    DIFFERENCE_LOCKED = "差异登记"
    # 更正后结论与原结论一致，无需撤回
    CONFIRMED = "维持原结论"
    # 本批更正未触及该户
    UNTOUCHED = "未触及"
    # 更正凭证在截止日之后才到账/入账，顺延下期
    DEFERRED = "顺延下期"


class DispositionEffect(StrEnum):
    ACTIVE = "当前有效"
    SUPERSEDED = "已撤回"
    LOCKED = "引用锁定"


@dataclass(frozen=True)
class CorrectionBundle:
    """一次更正批次的输入凭证，全部以复核截止日为可见性边界。"""

    cutoff: date
    bills: tuple[Bill, ...] = ()
    transfers: tuple[CashTransfer, ...] = ()
    # 已被开票或合同引用、不允许撤回的原结论（按欠款方）
    referenced: frozenset[str] = frozenset()
    # 业务侧对本批凭证的登记编号，用于幂等识别
    batch_ref: str = ""

    def __post_init__(self):
        if not self.batch_ref:
            raise ValueError("更正批次必须带登记编号")
        bills = {bill.number for bill in self.bills}
        if len(bills) != len(self.bills):
            raise ValueError("更正账单编号重复")
        receipts = [transfer.receipt for transfer in self.transfers]
        if len(receipts) != len(set(receipts)):
            raise ValueError("更正回单编号重复")


@dataclass(frozen=True)
class DeferredRecord:
    """截止日后才到账或入账的凭证，本期不参与评分，留到下期。"""

    kind: str
    reference: str
    debtor: str
    event_date: date
    record_date: date
    cents: int
    reason: str


@dataclass(frozen=True)
class AmountDifference:
    before_cents: int
    after_cents: int

    @property
    def delta_cents(self):
        return self.after_cents - self.before_cents


@dataclass(frozen=True)
class DebtorCorrection:
    debtor: str
    status: CorrectionStatus
    original: Decision
    revised: Decision | None
    effect: DispositionEffect
    exposure: AmountDifference
    overdue: AmountDifference
    probability_before: float | None
    probability_after: float | None
    reasons: tuple[str, ...]
    documents: tuple[str, ...]

    @property
    def active_decision(self) -> Decision:
        """当前有效处置：锁定户保留原结论，其余取重发结论。"""
        if self.status == CorrectionStatus.DIFFERENCE_LOCKED or self.revised is None:
            return self.original
        return self.revised


@dataclass(frozen=True)
class CorrectionSheet:
    """同一张复核单上的本期更正结果。"""

    cutoff: date
    policy: ReviewPolicy
    model_id: str
    batch_ref: str
    corrections: tuple[DebtorCorrection, ...]
    deferred: tuple[DeferredRecord, ...]
    open_seats: int

    def __post_init__(self):
        debtors = [row.debtor for row in self.corrections]
        if len(debtors) != len(set(debtors)):
            raise ValueError("每户在更正单上只能出现一次")


@dataclass(frozen=True)
class Baseline:
    """交付时的复核单快照，重跑更正必须沿用当时的评分卡与政策。"""

    cutoff: date
    policy: ReviewPolicy
    card: Scorecard
    decisions: tuple[Decision, ...]
    bills: tuple[Bill, ...]
    transfers: tuple[CashTransfer, ...]
    run_id: str


@dataclass(frozen=True)
class LedgerEntry:
    sequence: int
    batch_ref: str
    batch_fingerprint: str
    run_id: str
    sheet_fingerprint: str
    status: CorrectionStatus
    debtor: str
    before_term: str
    after_term: str | None
    effect: DispositionEffect
    exposure_delta_cents: int
    overdue_delta_cents: int


@dataclass(frozen=True)
class CorrectionLedger:
    """撤回中断后仍保留上一版的版本流水；同一批次重跑不重复写入。"""

    entries: tuple[LedgerEntry, ...] = field(default_factory=tuple)
    seen_fingerprints: frozenset[str] = frozenset()

    @property
    def next_sequence(self):
        return len(self.entries) + 1
