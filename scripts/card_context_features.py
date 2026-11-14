"""Point-in-time card history features from strictly earlier date/hour buckets.

Card and merchant identifiers index local state; they never enter the model
vector. Call `features_before_day` for every event in a date batch before
calling `record_day`. The optional hour state uses the official 00-23 approval
hour; it never assumes any ordering among transactions in the same hour.
"""

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import date

from train_card_baseline import log_nonnegative, number


CONTEXT_FEATURE_NAMES = (
    "카드_과거거래건수_log",
    "카드_과거평균금액_log",
    "현재금액_카드과거평균대비",
    "카드_직전거래경과일",
    "카드_최근7일건수_log",
    "카드_최근30일건수_log",
    "카드_최근30일금액_log",
    "카드가맹점_과거거래건수_log",
    "카드가맹점_첫거래여부",
    "가맹점_과거거래건수_log",
    "가맹점_과거승인누적금액_log",
    "가맹점_과거평균금액_log",
    "현재금액_가맹점과거평균대비",
    "가맹점_직전거래경과일",
)
HOUR_CONTEXT_FEATURE_NAMES = (
    "카드_직전거래경과시간",
    "카드_최근3시간거래건수_log",
    "카드_당일과거거래건수_log",
    "카드_당일과거가맹점종류수_log",
    "가맹점_당일과거승인건수_log",
)


def ordinal_day(value: str) -> int:
    if len(value) != 8 or not value.isascii() or not value.isdecimal():
        raise ValueError(f"Invalid YYYYMMDD approval date: {value!r}")
    return date(int(value[:4]), int(value[4:6]), int(value[6:8])).toordinal()


def approval_hour(value: str) -> int:
    if not 1 <= len(value) <= 2 or not value.isascii() or not value.isdecimal() or not 0 <= int(value) <= 23:
        raise ValueError("Approval hour must be an integer code from 00 to 23")
    return int(value)


@dataclass
class CardSummary:
    count: int = 0
    amount_sum: float = 0.0
    amount_count: int = 0
    last_day: int | None = None
    recent7: deque[tuple[int, float]] = field(default_factory=deque)
    recent30: deque[tuple[int, float]] = field(default_factory=deque)
    recent30_sum: float = 0.0

    def prune(self, day: int) -> None:
        while self.recent7 and self.recent7[0][0] < day - 7:
            self.recent7.popleft()
        while self.recent30 and self.recent30[0][0] < day - 30:
            _, amount = self.recent30.popleft()
            self.recent30_sum -= amount

    def record(self, day: int, amount: float) -> None:
        self.count += 1
        self.last_day = day
        if math.isfinite(amount) and amount >= 0:
            self.amount_sum += amount
            self.amount_count += 1
            self.recent30_sum += amount
        else:
            amount = 0.0
        self.recent7.append((day, amount))
        self.recent30.append((day, amount))


class CardHistoryState:
    summary_class = CardSummary
    def __init__(self) -> None:
        self.cards: dict[str, CardSummary] = {}
        self.card_merchant_counts: dict[tuple[str, str], int] = defaultdict(int)
        self.merchant_counts: dict[str, int] = defaultdict(int)
        self.merchant_amounts: dict[str, tuple[float, int]] = {}
        self.merchant_last_days: dict[str, int] = {}
        self.latest_recorded_day: int | None = None

    def features_before_day(self, row: dict, day: int) -> tuple[float, ...]:
        if self.latest_recorded_day is not None and day <= self.latest_recorded_day:
            raise ValueError("History lookup must be later than the latest recorded date")
        return self._base_features(row, day)

    def _base_features(self, row: dict, day: int) -> tuple[float, ...]:
        card_key = row["카드KEY"]
        merchant_key = row["가맹점KEY"]
        amount = number(row["통합승인금액"])
        if not card_key:
            return (math.nan,) * len(CONTEXT_FEATURE_NAMES)
        card = self.cards.get(card_key)
        if card is None:
            card = self.summary_class()
        card.prune(day)
        mean_amount = card.amount_sum / card.amount_count if card.amount_count else math.nan
        ratio = amount / mean_amount if math.isfinite(amount) and math.isfinite(mean_amount) and mean_amount > 0 else math.nan
        pair_count = self.card_merchant_counts.get((card_key, merchant_key), 0) if merchant_key else None
        merchant_sum, merchant_amount_count = self.merchant_amounts.get(merchant_key, (0.0, 0))
        merchant_mean = merchant_sum / merchant_amount_count if merchant_amount_count else math.nan
        merchant_ratio = amount / merchant_mean if math.isfinite(amount) and math.isfinite(merchant_mean) and merchant_mean > 0 else math.nan
        merchant_last_day = self.merchant_last_days.get(merchant_key)
        return (
            log_nonnegative(float(card.count)),
            log_nonnegative(mean_amount),
            min(ratio, 100.0) if math.isfinite(ratio) else math.nan,
            float(day - card.last_day) if card.last_day is not None else math.nan,
            log_nonnegative(float(len(card.recent7))),
            log_nonnegative(float(len(card.recent30))),
            log_nonnegative(card.recent30_sum),
            log_nonnegative(float(pair_count)) if pair_count is not None else math.nan,
            float(pair_count == 0) if pair_count is not None else math.nan,
            log_nonnegative(float(self.merchant_counts.get(merchant_key, 0))) if merchant_key else math.nan,
            log_nonnegative(merchant_sum) if merchant_key else math.nan,
            log_nonnegative(merchant_mean),
            min(merchant_ratio, 100.0) if math.isfinite(merchant_ratio) else math.nan,
            float(day - merchant_last_day) if merchant_last_day is not None else math.nan,
        )

    def record_day(self, rows: list[dict], day: int) -> None:
        if self.latest_recorded_day is not None and day <= self.latest_recorded_day:
            raise ValueError("History updates must advance by a full calendar day")
        for row in rows:
            if ordinal_day(row["승인일자"]) != day:
                raise ValueError("Date batch contains a transaction from another day")
        self._record_rows(rows, day)
        self.latest_recorded_day = day

    def _record_rows(self, rows: list[dict], day: int) -> None:
        for row in rows:
            card_key = row["카드KEY"]
            merchant_key = row["가맹점KEY"]
            amount = number(row["통합승인금액"])
            if card_key:
                card = self.cards.setdefault(card_key, self.summary_class())
                card.record(day, amount)
                if merchant_key:
                    self.card_merchant_counts[(card_key, merchant_key)] += 1
            if merchant_key:
                self.merchant_counts[merchant_key] += 1
                merchant_sum, merchant_amount_count = self.merchant_amounts.get(merchant_key, (0.0, 0))
                if math.isfinite(amount) and amount >= 0:
                    self.merchant_amounts[merchant_key] = (merchant_sum + amount, merchant_amount_count + 1)
                self.merchant_last_days[merchant_key] = day


@dataclass
class CardHourSummary(CardSummary):
    last_tick: int | None = None
    recent_hours: deque[int] = field(default_factory=deque)
    daily_day: int | None = None
    daily_count: int = 0
    daily_merchants: set[str] = field(default_factory=set)


class CardHourHistoryState(CardHistoryState):
    summary_class = CardHourSummary

    def __init__(self) -> None:
        super().__init__()
        self.latest_recorded_tick: int | None = None
        self.merchant_daily: dict[str, tuple[int, int]] = {}

    def features_before_day(self, row: dict, day: int) -> tuple[float, ...]:
        raise ValueError("Hour state requires features_before_bucket")

    def record_day(self, rows: list[dict], day: int) -> None:
        raise ValueError("Hour state requires record_bucket")

    def features_before_bucket(self, row: dict, day: int, hour: int) -> tuple[float, ...]:
        tick = day * 24 + hour
        if not 0 <= hour <= 23 or (self.latest_recorded_tick is not None and tick <= self.latest_recorded_tick):
            raise ValueError("Hour lookup must be strictly after the latest recorded bucket")
        base = self._base_features(row, day)
        card_key, merchant_key = row["카드KEY"], row["가맹점KEY"]
        if not card_key:
            return base + (math.nan,) * len(HOUR_CONTEXT_FEATURE_NAMES)
        card = self.cards.get(card_key, CardHourSummary())
        while card.recent_hours and card.recent_hours[0] < tick - 3:
            card.recent_hours.popleft()
        merchant_day, merchant_count = self.merchant_daily.get(merchant_key, (None, 0))
        return base + (
            float(tick - card.last_tick) if card.last_tick is not None else math.nan,
            log_nonnegative(float(len(card.recent_hours))),
            log_nonnegative(float(card.daily_count)) if card.daily_day == day else 0.0,
            log_nonnegative(float(len(card.daily_merchants))) if card.daily_day == day else 0.0,
            log_nonnegative(float(merchant_count)) if merchant_day == day else 0.0,
        )

    def record_bucket(self, rows: list[dict], day: int, hour: int) -> None:
        tick = day * 24 + hour
        if not 0 <= hour <= 23 or (self.latest_recorded_tick is not None and tick <= self.latest_recorded_tick):
            raise ValueError("Hour updates must advance beyond the recorded bucket")
        for row in rows:
            if ordinal_day(row["승인일자"]) != day or approval_hour(row["승인시간대"]) != hour:
                raise ValueError("Hour batch contains a transaction from another bucket")
        self._record_rows(rows, day)
        for row in rows:
            card_key, merchant_key = row["카드KEY"], row["가맹점KEY"]
            if card_key:
                card = self.cards[card_key]
                card.last_tick = tick
                card.recent_hours.append(tick)
                if card.daily_day != day:
                    card.daily_day, card.daily_count = day, 0
                    card.daily_merchants.clear()
                card.daily_count += 1
                if merchant_key:
                    card.daily_merchants.add(merchant_key)
            if merchant_key:
                merchant_day, merchant_count = self.merchant_daily.get(merchant_key, (None, 0))
                self.merchant_daily[merchant_key] = (day, merchant_count + 1 if merchant_day == day else 1)
        self.latest_recorded_tick, self.latest_recorded_day = tick, day
