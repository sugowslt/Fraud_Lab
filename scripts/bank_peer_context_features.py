"""52 label-free closed-window recipient and population context inputs.

Recipient references and population moments include every earlier observed
bucket, never current/later buckets or invented zero-activity observations.
Current peer midranks include self and peers and require a completed bucket.
Identifiers group accounts by institution; no identifier enters the vector.
"""
import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass

from bank_context_v3_features import _normalize
from bank_context_v2 import account_key, bucket_key

SCHEMA_VERSION = 'bank-peer-context-research-v1'
FEATURE_NAMES = tuple(
    f'v5_{scope}_{name}'
    for scope in ('recipient_all_windows', 'recipient_same_hour_windows',
                  'peer_all_windows', 'peer_same_hour_windows')
    for name in ('cold', 'history_count_log', *(
        f'{metric}_{stat}' for metric in ('count_log', 'amount_log', 'parties_log')
        for stat in ('mean', 'std', 'zscore')))
) + tuple(f'v5_current_{side}_{name}' for side in ('sender', 'recipient')
          for name in ('peer_count_log', 'count_percentile', 'amount_percentile', 'parties_percentile'))


@dataclass
class _Moments:
    n: int = 0
    mean: float = 0.
    m2: float = 0.

    def add(self, value):
        self.n += 1
        delta = value - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (value - self.mean)

    def compare(self, value):
        if not self.n:
            return (0., 0., 0.)
        std = math.sqrt(max(0., self.m2 / self.n))
        return (self.mean, std, (value - self.mean) / math.sqrt(std * std + .25))


def _state():
    return tuple(_Moments() for _ in range(3))


def _reference(distribution, values):
    result = [float(distribution[0].n == 0), math.log1p(distribution[0].n)]
    for node, value in zip(distribution, values, strict=True):
        result.extend(node.compare(value))
    return result


def _rank(values, current):
    return (bisect_left(values, current) + .5 * (bisect_right(values, current) - bisect_left(values, current))) / len(values)


class PeerContextState:
    def __init__(self):
        self.recipients, self.recipient_hours = {}, {}
        self.peers, self.peer_hours = _state(), {}
        self.last_added_bucket = None

    def _window(self, raw):
        if not isinstance(raw, list) or not 0 < len(raw) <= 20_000:
            raise ValueError('Complete peer window requires 1-20000 rows; no truncation')
        events = [_normalize(row) for row in raw]
        keys = {bucket_key(row) for row in events}
        if len(keys) != 1:
            raise ValueError('One closed three-hour peer bucket required')
        key = next(iter(keys))
        if self.last_added_bucket is not None and key <= self.last_added_bucket:
            raise ValueError('Peer reference buckets must be strictly earlier')
        senders, recipients = defaultdict(list), defaultdict(list)
        for event in events:
            senders[account_key(event, '출금')].append(event)
            recipients[account_key(event, '입금')].append(event)
        def aggregate(groups, direction):
            return {account: (math.log1p(len(rows)),
                              math.log1p(math.fsum(sorted(row['거래금액'] for row in rows))),
                              math.log1p(len({account_key(row, direction) for row in rows})))
                    for account, rows in groups.items()}
        return events, key, aggregate(senders, '입금'), aggregate(recipients, '출금')

    def snapshot(self, raw):
        events, _, senders, recipients = self._window(raw)
        hour = events[0]['거래시간대']
        orders = {side: [sorted(values[index] for values in groups.values()) for index in range(3)]
                  for side, groups in (('sender', senders), ('recipient', recipients))}
        sender_vectors, recipient_vectors = {}, {}
        for sender, values in senders.items():
            sender_vectors[sender] = (
                *_reference(self.peers, values),
                *_reference(self.peer_hours.get(hour, _state()), values),
                math.log1p(len(senders)), *(_rank(column, value) for column, value in zip(orders['sender'], values, strict=True)),
            )
        for recipient, values in recipients.items():
            recipient_vectors[recipient] = (
                *_reference(self.recipients.get(recipient, _state()), values),
                *_reference(self.recipient_hours.get((recipient, hour), _state()), values),
                math.log1p(len(recipients)), *(_rank(column, value) for column, value in zip(orders['recipient'], values, strict=True)),
            )
        result = []
        for event in events:
            receiver = recipient_vectors[account_key(event, '입금')]
            sender = sender_vectors[account_key(event, '출금')]
            vector = (*receiver[:22], *sender[:22], *sender[22:], *receiver[22:])
            if len(vector) != len(FEATURE_NAMES) or not all(math.isfinite(value) for value in vector):
                raise ValueError('Invalid finite peer feature vector')
            result.append(vector)
        return result

    def add(self, raw):
        events, key, senders, recipients = self._window(raw)
        hour = events[0]['거래시간대']
        for recipient, values in recipients.items():
            for distribution in (self.recipients.setdefault(recipient, _state()),
                                 self.recipient_hours.setdefault((recipient, hour), _state())):
                for node, value in zip(distribution, values, strict=True):
                    node.add(value)
        # Numeric ordering makes floating moment updates invariant to arrival
        # order and bijective renaming of account identifiers.
        for values in sorted(senders.values()):
            for distribution in (self.peers, self.peer_hours.setdefault(hour, _state())):
                for node, value in zip(distribution, values, strict=True):
                    node.add(value)
        self.last_added_bucket = key
