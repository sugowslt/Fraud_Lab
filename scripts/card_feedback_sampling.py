from __future__ import annotations

from datetime import date
import hashlib
import json
import math

import numpy as np

VERSION = 'card-feedback-cyclic-sampler-v1'
CANDIDATES = ('all_rows_control', 'normal10_to_abnormal1', 'normal5_to_abnormal1')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def array_sha(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(value.dtype.str.encode() + str(value.shape).encode() + value.tobytes()).hexdigest()


def integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError('Invalid integer: ' + name)
    return value


def fit_strata(ticks, amount_log, merchant):
    """Calendar month x normal-fit amount decile x encoded merchant category.

    Called on normal FIT rows only. Missing amounts have a separate band; neither
    development labels nor sampled subsets define these boundaries.
    """
    ticks, amount_log, merchant = map(np.asarray, (ticks, amount_log, merchant))
    if ticks.ndim != 1 or ticks.size == 0 or amount_log.shape != ticks.shape or merchant.shape != ticks.shape:
        raise ValueError('Aligned nonempty fit stratum columns required')
    if ticks.dtype.kind not in 'iu' or merchant.dtype.kind not in 'iu' or np.any(merchant < 0):
        raise ValueError('Integer calendar ticks and merchant codes required')
    days, inverse = np.unique(ticks // 24, return_inverse=True)
    months = np.asarray([date.fromordinal(int(d)).year * 12 + date.fromordinal(int(d)).month for d in days])[inverse]
    finite = np.isfinite(amount_log)
    if np.isinf(amount_log).any() or not finite.any():
        raise ValueError('Finite fit amounts required; missing values may use a separate stratum')
    cuts = np.unique(np.quantile(amount_log[finite], np.arange(1, 10) / 10))
    bands = np.searchsorted(cuts, np.where(finite, amount_log, 0), side='right')
    bands[~finite] = len(cuts) + 1
    _, groups = np.unique(np.column_stack((months, bands, merchant)), axis=0, return_inverse=True)
    return groups.astype('<i8'), {'time_unit': 'calendar_month', 'amount_column': 'amount_log',
        'amount_quantile_fit_scope': 'all normal fit rows', 'amount_cuts': cuts.tolist(),
        'merchant_column': '가맹점승인업종코드', 'stratum_count': int(groups.max()) + 1}


class CyclicSampler:
    def __init__(self, labels, normal_strata, *, seed, source_sha256):
        labels, normal_strata = np.asarray(labels), np.asarray(normal_strata)
        integer(seed, 'seed')
        if labels.ndim != 1 or labels.dtype.kind not in 'iu' or not np.isin(labels, [0, 1]).all():
            raise ValueError('Binary fit labels required')
        self.normal = np.flatnonzero(labels == 0).astype('<i8')
        self.positive = np.flatnonzero(labels == 1).astype('<i8')
        if not len(self.normal) or not len(self.positive):
            raise ValueError('Both fit classes required')
        if normal_strata.shape != self.normal.shape or normal_strata.dtype.kind not in 'iu' or np.any(normal_strata < 0):
            raise ValueError('Strata must align with ALL normal fit rows in source order')
        if not isinstance(source_sha256, str) or len(source_sha256) != 64 or any(c not in '0123456789abcdef' for c in source_sha256):
            raise ValueError('Frozen fit source contract SHA256 required')
        self.seed, self.rows = seed, len(labels)
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 1701])))
        shuffled = rng.permutation(len(self.normal))
        groups, dense = np.unique(normal_strata, return_inverse=True)
        grouped = shuffled[np.argsort(dense[shuffled], kind='stable')]
        counts = np.bincount(dense, minlength=len(groups))
        starts = np.cumsum(counts) - counts
        ranks = np.arange(len(grouped)) - np.repeat(starts, counts)
        phase = rng.random(len(groups))
        positions = (ranks + np.repeat(phase, counts)) / np.repeat(counts, counts)
        self.queue = self.normal[grouped[np.argsort(positions, kind='stable')]].copy()
        self.queue.flags.writeable = self.positive.flags.writeable = self.normal.flags.writeable = False
        self.contract = {'version': VERSION, 'seed': seed, 'numpy': np.__version__,
            'source_sha256': source_sha256, 'fit_rows': self.rows, 'normal_rows': len(self.normal),
            'positive_rows': len(self.positive), 'labels_sha256': array_sha(labels),
            'normal_strata_sha256': array_sha(normal_strata), 'queue_sha256': array_sha(self.queue)}
        self.contract_sha256 = digest(self.contract)

    def normal_count(self, candidate):
        if candidate not in CANDIDATES:
            raise ValueError('Unknown sampling candidate')
        ratio = {'normal10_to_abnormal1': 10, 'normal5_to_abnormal1': 5}.get(candidate)
        return len(self.normal) if ratio is None else min(len(self.normal), ratio * len(self.positive))

    def order(self, candidate, pass_index):
        integer(pass_index, 'pass_index')
        count = self.normal_count(candidate)
        start = pass_index * count % len(self.queue)
        chosen = self.queue[(start + np.arange(count)) % len(self.queue)]
        rows = np.concatenate((chosen, self.positive))
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed, 1702, pass_index])))
        return rows[rng.permutation(len(rows))]


class SamplingCursor:
    """Only committed optimizer updates advance this cursor. Legacy epochs fail closed."""
    def __init__(self, sampler, candidate, batch_size, state=None):
        integer(batch_size, 'batch_size', 1)
        self.sampler, self.candidate, self.batch_size = sampler, candidate, batch_size
        self.rows = sampler.normal_count(candidate) + len(sampler.positive)
        self.pass_index = self.offset = self.steps = self.processed_rows = 0
        self._order = None
        if state is not None:
            expected_keys = set(self.state_dict())
            if set(state) != expected_keys or state['version'] != VERSION:
                raise ValueError('Legacy or unknown sampling cursor refused')
            for name in ('candidate', 'batch_size', 'sampler_sha256', 'rows_per_pass'):
                if state[name] != self.state_dict()[name]:
                    raise ValueError('Sampling contract changed: ' + name)
            for name in ('pass_index', 'offset', 'steps', 'processed_rows'):
                setattr(self, name, integer(state[name], name))
            self._order = None
            if self.offset > self.rows or (self.offset != self.rows and self.offset % batch_size):
                raise ValueError('Cursor is not at a committed batch boundary')
            if self.steps != self.pass_index * math.ceil(self.rows / batch_size) + math.ceil(self.offset / batch_size):
                raise ValueError('Update count and cursor disagree')
            if self.processed_rows != self.pass_index * self.rows + self.offset:
                raise ValueError('Row exposure count and cursor disagree')
            if state != self.state_dict():
                raise ValueError('Next batch/order differs; refusing non-exact continuation')

    def order(self):
        if self._order is None:
            self._order = self.sampler.order(self.candidate, self.pass_index)
            self._order.flags.writeable = False
        return self._order.view()

    def peek(self):
        return self.order()[self.offset:self.offset + self.batch_size].copy()

    def commit(self, count):
        integer(count, 'count', 1)
        if count != min(self.batch_size, self.rows - self.offset):
            raise ValueError('Commit must cover exactly the next batch')
        self.offset += count
        self.steps += 1
        self.processed_rows += count

    def finish_pass(self):
        if self.offset != self.rows:
            raise ValueError('Cannot skip an unfinished pass')
        self.pass_index += 1
        self.offset = 0
        self._order = None

    def state_dict(self):
        return {'version': VERSION, 'candidate': self.candidate, 'batch_size': self.batch_size,
            'sampler_sha256': self.sampler.contract_sha256, 'rows_per_pass': self.rows,
            'pass_index': self.pass_index, 'offset': self.offset, 'steps': self.steps,
            'processed_rows': self.processed_rows, 'pass_order_sha256': array_sha(self.order()),
            'next_batch_sha256': array_sha(self.peek())}
