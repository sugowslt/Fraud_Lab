"""Label-free, bucket-causal card/transfer inputs shared by export and serving.

Every snapshot in a bucket must be taken before commit_bucket. Raw identities
are state keys only. No target, explanation or within-bucket order is retained.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from datetime import date
import math

SCHEMA_VERSION = 'transaction-history-v2'
WINDOWS = (24, 7*24, 30*24, 90*24)
CARD_CATEGORIES = (
    '개인법인구분코드_회원', '국내해외여부', '가맹점광역시도코드', '연령',
    '남녀구분코드', '승인거래코드', '승인발생경로코드', '가맹점승인업종코드',
    '개인법인구분코드_가맹점', '인터넷판매여부', '가맹점상태코드',
    '가맹점형태구분코드', '로고구분코드', '일시불할부구분코드', '카드구분코드',
)
BANK_CATEGORIES = ('자금구분', '매체구분')
SOURCE_FIELDS = {
    'card': frozenset((*CARD_CATEGORIES, '승인일자', '승인시간대', '카드KEY', '가맹점KEY',
                       '통합승인금액', '카드이용한도금액', '할부가능개월수')),
    'bank': frozenset((*BANK_CATEGORIES, '거래일자', '거래시간대', '거래금액',
                       '출금계좌일련번호', '입금계좌일련번호',
                       '출금금융회사일련번호', '입금금융회사일련번호')),
}
CARD_EXCLUDED = ('승인SEQ', '기준년월', '경과일수_최종이용일자', '전월_매출건수',
                 '전월_매출금액', '가맹점누적매출금액_구간화', '가맹점여부_신규')
LIFE_NAMES = ('cold', 'count_log', 'amount_mean_log', 'amount_max_log',
              'log_amount_std', 'amount_log_difference', 'log_amount_z',
              'age_hours_log', 'gap_hours_log', 'distinct_parties_log',
              'pair_count_log', 'new_counterparty', 'channel_share', 'kind_share', 'hour_share')
WINDOW_NAMES = ('count_log', 'amount_sum_log', 'amount_mean_log', 'amount_max_log',
                'distinct_parties_log', 'pair_count_log', 'amount_log_difference',
                'channel_share', 'kind_share', 'hour_share')
RAW_NAMES = ('amount_log', 'hour_sin', 'hour_cos', 'weekday_sin', 'weekday_cos',
             'month_sin', 'month_cos', 'weekend')


def numerical_names(domain):
    if domain not in SOURCE_FIELDS:
        raise ValueError('Unknown transaction domain')
    names = list(RAW_NAMES)
    names += ['limit_log', 'amount_limit_log_difference', 'installment_months'] if domain == 'card' else ['same_institution']
    for scope in ('sender_out', 'recipient_in'):
        names += [f'{scope}_all_{n}' for n in LIFE_NAMES]
        for hours in WINDOWS:
            names += [f'{scope}_{hours}h_{n}' for n in WINDOW_NAMES]
    if domain == 'bank':
        for scope in ('sender_in', 'recipient_out'):
            names += [f'{scope}_all_count_log', f'{scope}_all_mean_log', f'{scope}_gap_hours_log']
            for hours in WINDOWS:
                names += [f'{scope}_{hours}h_count_log', f'{scope}_{hours}h_amount_log']
    return tuple(names)


def categorical_names(domain):
    return CARD_CATEGORIES if domain == 'card' else BANK_CATEGORIES


def optional_number(value):
    if isinstance(value, bool):
        raise ValueError('Boolean is not a numerical transaction field')
    if value is None or value == '':
        return math.nan
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError('Malformed numerical transaction field') from exc
    if not math.isfinite(result) or result < 0:
        raise ValueError('Numerical transaction fields must be finite and nonnegative')
    return result


@dataclass(frozen=True, slots=True)
class Event:
    tick: int
    amount: float
    sender: tuple
    recipient: tuple
    channel: str
    kind: str
    categories: tuple
    raw: tuple


def prepare_event(domain, row):
    if domain not in SOURCE_FIELDS or set(row) != SOURCE_FIELDS[domain]:
        raise ValueError('Exact label-free input schema required')
    card = domain == 'card'
    raw_date = row['승인일자' if card else '거래일자']
    if not isinstance(raw_date, str) or len(raw_date) != 8 or not raw_date.isascii() or not raw_date.isdecimal():
        raise ValueError('Date must be YYYYMMDD')
    day = date(int(raw_date[:4]), int(raw_date[4:6]), int(raw_date[6:8]))
    hour_value = row['승인시간대' if card else '거래시간대']
    try:
        if isinstance(hour_value, bool):
            raise ValueError('Boolean hour')
        hour = int(hour_value)
        if float(hour_value) != hour:
            raise ValueError('Fractional hour')
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError('Invalid hour') from exc
    if hour not in (range(24) if card else range(0, 24, 3)):
        raise ValueError('Unsupported transaction time bucket')
    amount = optional_number(row['통합승인금액' if card else '거래금액'])
    if not math.isfinite(amount) or amount >= 1e17:
        raise ValueError('Amount outside supported finite range')
    def identity(name):
        value = row[name]
        if not isinstance(value, str) or not 0 < len(value) <= 64 or value.strip() != value:
            raise ValueError('Invalid history identity')
        return value
    if card:
        sender, recipient = ('card', identity('카드KEY')), ('merchant', identity('가맹점KEY'))
    else:
        sender = (identity('출금금융회사일련번호'), identity('출금계좌일련번호'))
        recipient = (identity('입금금융회사일련번호'), identity('입금계좌일련번호'))
    categories = tuple(row[f] for f in categorical_names(domain))
    if any(v is not None and (not isinstance(v, str) or len(v) > 64) for v in categories):
        raise ValueError('Invalid categorical code')
    channel, kind = (row['승인발생경로코드'], row['승인거래코드']) if card else (row['매체구분'], row['자금구분'])
    raw = [math.log1p(amount), math.sin(hour*math.tau/24), math.cos(hour*math.tau/24),
           math.sin(day.weekday()*math.tau/7), math.cos(day.weekday()*math.tau/7),
           math.sin((day.month-1)*math.tau/12), math.cos((day.month-1)*math.tau/12), float(day.weekday() >= 5)]
    if card:
        limit = optional_number(row['카드이용한도금액'])
        raw += [math.log1p(limit), math.log1p(amount)-math.log1p(limit) if limit > 0 else math.nan,
                optional_number(row['할부가능개월수'])]
    else:
        raw += [float(sender[0] == recipient[0])]
    return Event(day.toordinal()*24+hour, amount, sender, recipient, channel or '', kind or '', categories, tuple(raw))


class Window:
    __slots__ = ('hours', 'rows', 'maximum', 'amount', 'parties', 'channels', 'kinds', 'hours_count')
    def __init__(self, hours):
        self.hours = hours
        self.rows, self.maximum = deque(), deque()
        self.amount = 0.
        self.parties, self.channels, self.kinds, self.hours_count = Counter(), Counter(), Counter(), Counter()

    def add(self, item):
        tick, amount, party, channel, kind = item
        self.rows.append(item)
        self.amount += amount
        while self.maximum and self.maximum[-1][1] < amount:
            self.maximum.pop()
        self.maximum.append((tick, amount))
        for counter, value in ((self.parties, party), (self.channels, channel), (self.kinds, kind), (self.hours_count, tick % 24)):
            counter[value] += 1

    def prune(self, tick):
        cutoff = tick-self.hours
        while self.rows and self.rows[0][0] < cutoff:
            old_tick, amount, party, channel, kind = self.rows.popleft()
            self.amount -= amount
            for counter, value in ((self.parties, party), (self.channels, channel), (self.kinds, kind), (self.hours_count, old_tick % 24)):
                counter[value] -= 1
                if not counter[value]:
                    del counter[value]
        while self.maximum and self.maximum[0][0] < cutoff:
            self.maximum.popleft()
        if not self.rows:
            self.amount = 0.

    def vector(self, event, party):
        self.prune(event.tick)
        n = len(self.rows)
        mean = max(0., self.amount)/n if n else math.nan
        return (math.log1p(n), math.log1p(max(0., self.amount)), math.log1p(mean),
                math.log1p(self.maximum[0][1]) if n else math.nan,
                math.log1p(len(self.parties)), math.log1p(self.parties.get(party, 0)),
                math.log1p(event.amount)-math.log1p(mean),
                self.channels.get(event.channel, 0)/n if n else math.nan,
                self.kinds.get(event.kind, 0)/n if n else math.nan,
                self.hours_count.get(event.tick % 24, 0)/n if n else math.nan)


class Entity:
    __slots__ = ('n', 'amount', 'maximum', 'log_mean', 'log_m2', 'first', 'last',
                 'parties', 'channels', 'kinds', 'hours', 'windows')
    def __init__(self):
        self.n, self.amount, self.maximum, self.log_mean, self.log_m2 = 0, 0., 0., 0., 0.
        self.first = self.last = None
        self.parties, self.channels, self.kinds, self.hours = Counter(), Counter(), Counter(), Counter()
        self.windows = [Window(hours) for hours in WINDOWS]

    def add(self, event, party):
        self.n += 1
        self.amount += event.amount
        self.maximum = max(self.maximum, event.amount)
        value = math.log1p(event.amount)
        delta = value-self.log_mean
        self.log_mean += delta/self.n
        self.log_m2 += delta*(value-self.log_mean)
        self.first = event.tick if self.first is None else self.first
        self.last = event.tick
        self.parties[party] += 1
        self.channels[event.channel] += 1
        self.kinds[event.kind] += 1
        self.hours[event.tick % 24] += 1
        item = (event.tick, event.amount, party, event.channel, event.kind)
        for window in self.windows:
            window.add(item)
            window.prune(event.tick)

    def vector(self, event, party):
        n = self.n
        mean = self.amount/n if n else math.nan
        std = math.sqrt(max(0., self.log_m2/n)) if n else math.nan
        values = [float(n == 0), math.log1p(n), math.log1p(mean),
                  math.log1p(self.maximum) if n else math.nan, std,
                  math.log1p(event.amount)-math.log1p(mean),
                  (math.log1p(event.amount)-self.log_mean)/math.sqrt(std*std+0.25) if n else math.nan,
                  math.log1p(event.tick-self.first) if n else math.nan,
                  math.log1p(event.tick-self.last) if n else math.nan,
                  math.log1p(len(self.parties)), math.log1p(self.parties.get(party, 0)),
                  float(self.parties.get(party, 0) == 0),
                  self.channels.get(event.channel, 0)/n if n else math.nan,
                  self.kinds.get(event.kind, 0)/n if n else math.nan,
                  self.hours.get(event.tick % 24, 0)/n if n else math.nan]
        for window in self.windows:
            values.extend(window.vector(event, party))
        return values

    def short(self, tick):
        values = [math.log1p(self.n), math.log1p(self.amount/self.n) if self.n else math.nan,
                  math.log1p(tick-self.last) if self.n else math.nan]
        for window in self.windows:
            window.prune(tick)
            values += [math.log1p(len(window.rows)), math.log1p(max(0., window.amount))]
        return values


class TransactionHistory:
    def __init__(self, domain):
        self.domain = domain
        self.names = numerical_names(domain)
        self.outgoing, self.incoming = {}, {}
        self.last_tick = None
        self.last_query_tick = None
        self.empty = Entity()

    def snapshot(self, event):
        if self.last_tick is not None and event.tick <= self.last_tick:
            raise ValueError('History must be strictly earlier than the scored bucket')
        if self.last_query_tick is not None and event.tick < self.last_query_tick:
            raise ValueError('Mutable history queries must not move backwards in time')
        self.last_query_tick = event.tick
        values = [*event.raw,
                  *self.outgoing.get(event.sender, self.empty).vector(event, event.recipient),
                  *self.incoming.get(event.recipient, self.empty).vector(event, event.sender)]
        if self.domain == 'bank':
            values += self.incoming.get(event.sender, self.empty).short(event.tick)
            values += self.outgoing.get(event.recipient, self.empty).short(event.tick)
        if len(values) != len(self.names) or any(math.isinf(v) for v in values):
            raise ValueError('Invalid history feature contract')
        return tuple(values)

    def commit_bucket(self, events):
        if not events:
            raise ValueError('Empty bucket')
        tick = events[0].tick
        if any(event.tick != tick for event in events) or (self.last_tick is not None and tick <= self.last_tick):
            raise ValueError('Commit requires one strictly later complete bucket')
        if self.last_query_tick is not None and tick < self.last_query_tick:
            raise ValueError('Cannot commit a bucket older than an existing query')
        # Stable ordering prevents floating aggregation depending on CSV arrival order.
        for event in sorted(events, key=lambda e: (e.sender, e.recipient, e.amount, e.channel, e.kind)):
            if event.sender not in self.outgoing:
                self.outgoing[event.sender] = Entity()
            if event.recipient not in self.incoming:
                self.incoming[event.recipient] = Entity()
            self.outgoing[event.sender].add(event, event.recipient)
            self.incoming[event.recipient].add(event, event.sender)
        self.last_tick = tick
