"""Strictly prior complete-bucket inflow; no labels, IDs-as-features or ordering guesses."""
import math
from collections import defaultdict

from bank_context_v2 import account_key, bucket_key
from bank_context_v3_features import _normalize

FEATURE_NAMES = (
    'last_prior_inflow_present', 'age_in_3h_buckets',
    'last_prior_inflow_count_log', 'last_prior_inflow_total_log',
    'last_prior_inflow_max_log',
    'current_closed_sender_outflow_to_last_prior_inflow_total',
)


class RecentInflowState:
    def __init__(self):
        self.latest = {}
        self.last_bucket = None

    def consume_complete_bucket(self, rows, *, complete):
        if complete is not True or not rows:
            raise ValueError('Explicitly complete nonempty bucket required')
        events = [_normalize(row) for row in rows]
        keys = {bucket_key(event) for event in events}
        if len(keys) != 1:
            raise ValueError('Mixed date/hour buckets')
        now = keys.pop()
        if self.last_bucket is not None and now <= self.last_bucket:
            raise ValueError('Buckets must be strictly increasing and consumed once')
        outgoing, incoming = defaultdict(list), defaultdict(list)
        for event in events:
            outgoing[account_key(event, '출금')].append(event['거래금액'])
            incoming[account_key(event, '입금')].append(event['거래금액'])
        totals = {key: math.fsum(amounts) for key, amounts in outgoing.items()}
        if not all(math.isfinite(total) for total in totals.values()):
            raise ValueError('Nonfinite outflow aggregate')
        vectors = {}
        for sender, total in totals.items():
            previous = self.latest.get(sender)
            if previous is None:
                vector = (0.,) * 6
            else:
                key, count, amount, maximum = previous
                age = (now-key)/3
                if age < 1 or not age.is_integer():
                    raise ValueError('Prior inflow does not precede complete current bucket')
                vector = (1., age, math.log1p(count), math.log1p(amount),
                          math.log1p(maximum), total/amount if amount else 0.)
            if not all(math.isfinite(v) and v >= 0 for v in vector):
                raise ValueError('Nonfinite/negative inflow input')
            vectors[sender] = vector
        result = [vectors[account_key(event, '출금')] for event in events]
        # Transactional commit: every current snapshot precedes all incoming updates.
        updates = {key: (now, len(values), math.fsum(values), max(values))
                   for key, values in incoming.items()}
        if not all(math.isfinite(item[2]) for item in updates.values()):
            raise ValueError('Nonfinite inflow aggregate')
        self.latest.update(updates)
        self.last_bucket = now
        return result
