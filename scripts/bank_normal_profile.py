"""Past-normal empirical tails; numeric artifacts only, never fraud probabilities."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

FEATURES = ('amount_log', 'window_sender_count_log', 'window_sender_amount_log',
            'window_sender_distinct_recipients_log', 'window_pair_count_log',
            'v3_amount_log_zscore', 'v3_hour_surprisal', 'v3_recipient_surprisal')
PERSONAL = (5, 6, 7)
CONTEXT = ('time_bucket', 'channel_code', 'v3_sender_cold_start')


def context_keys(values):
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] != len(CONTEXT):
        raise ValueError('Invalid profile context shape')
    result = np.full(values.shape, -1, dtype=np.int64)
    finite = np.isfinite(values)
    if np.any(values[finite] != np.floor(values[finite])):
        raise ValueError('Context categories must be integral')
    result[finite] = values[finite].astype(np.int64)
    if not np.isin(result[:, 2], [0, 1]).all():
        raise ValueError('Invalid cold-start flag')
    return result


def upper_tail(reference, values):
    """Inclusive ties and add-one correction prevent zero empirical tails."""
    n = len(reference)
    if not n:
        raise ValueError('Empty normal reference')
    return (n - np.searchsorted(reference, values, side='left') + 1) / (n + 1)


class NormalProfile:
    def __init__(self, shrinkage=500.0):
        if not np.isfinite(shrinkage) or shrinkage <= 0:
            raise ValueError('Shrinkage must be positive and finite')
        self.shrinkage = float(shrinkage)
        self.global_reference = None
        self.groups = {}

    def fit(self, values, contexts, labels):
        values = np.asarray(values, dtype=np.float32)
        labels = np.asarray(labels)
        keys = context_keys(contexts)
        if (values.shape != (len(labels), len(FEATURES)) or len(keys) != len(labels)
                or not np.isfinite(values).all() or not np.isin(labels, [0, 1]).all()):
            raise ValueError('Invalid profile training arrays')
        normal = labels == 0
        if not normal.any():
            raise ValueError('No past normal rows')
        reference, keys = values[normal], keys[normal]
        self.global_reference = np.sort(reference, axis=0)
        unique, inverse = np.unique(keys, axis=0, return_inverse=True)
        order = np.argsort(inverse, kind='stable')
        ends = np.r_[0, np.cumsum(np.bincount(inverse, minlength=len(unique)))]
        self.groups = {tuple(key): np.sort(reference[order[a:b]], axis=0)
                       for key, a, b in zip(unique, ends[:-1], ends[1:], strict=True)}
        if sum(len(v) for v in self.groups.values()) != normal.sum():
            raise ValueError('Normal group population mismatch')
        self.fit_rows = len(labels)
        self.normal_rows = int(normal.sum())
        return self

    def score(self, values, contexts):
        values = np.asarray(values, dtype=np.float32)
        keys = context_keys(contexts)
        if (self.global_reference is None or values.shape != (len(keys), len(FEATURES))
                or not np.isfinite(values).all()):
            raise ValueError('Invalid profile scoring arrays')
        tails = np.column_stack([upper_tail(self.global_reference[:, j], values[:, j])
                                 for j in range(len(FEATURES))])
        unique, inverse = np.unique(keys, axis=0, return_inverse=True)
        order = np.argsort(inverse, kind='stable')
        ends = np.r_[0, np.cumsum(np.bincount(inverse, minlength=len(unique)))]
        fallback = 0
        for key, a, b in zip(unique, ends[:-1], ends[1:], strict=True):
            idx = order[a:b]
            ref = self.groups.get(tuple(key)) if not (key < 0).any() else None
            if ref is None:
                fallback += len(idx)
                continue
            weight = len(ref) / (len(ref) + self.shrinkage)
            for j in range(len(FEATURES)):
                tails[idx, j] = weight * upper_tail(ref[:, j], values[idx, j]) + (1 - weight) * tails[idx, j]
        # No personal history does not imply a surprising personal distribution.
        cold = keys[:, 2] == 1
        tails[np.ix_(cold, PERSONAL)] = 1.0
        components = -np.log(tails)
        return components.max(axis=1), {'rows': len(keys), 'global_fallback_rows': fallback,
                                        'cold_start_rows': int(cold.sum())}

    def save(self, path):
        if self.global_reference is None:
            raise ValueError('Profile is not fitted')
        ordered = sorted(self.groups)
        metadata = {'format': 1, 'features': list(FEATURES), 'context': list(CONTEXT),
                    'shrinkage': self.shrinkage, 'fit_rows': self.fit_rows, 'normal_rows': self.normal_rows}
        arrays = {'metadata': np.asarray(json.dumps(metadata)), 'keys': np.asarray(ordered, dtype=np.int64),
                  'global_reference': self.global_reference}
        arrays.update({f'group_{i}': self.groups[key] for i, key in enumerate(ordered)})
        temporary = Path(path).with_suffix('.tmp.npz')
        np.savez(temporary, **arrays)
        temporary.replace(path)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as arrays:
            meta = json.loads(str(arrays['metadata']))
            if meta['format'] != 1 or meta['features'] != list(FEATURES) or meta['context'] != list(CONTEXT):
                raise ValueError('Profile schema mismatch')
            result = cls(meta['shrinkage'])
            result.fit_rows, result.normal_rows = meta['fit_rows'], meta['normal_rows']
            keys = context_keys(arrays['keys'])
            if len(set(map(tuple, keys))) != len(keys):
                raise ValueError('Duplicate profile groups')
            if set(arrays.files) != {'metadata', 'keys', 'global_reference', *(f'group_{i}' for i in range(len(keys)))}:
                raise ValueError('Unexpected profile fields')
            result.global_reference = arrays['global_reference'].copy()
            result.groups = {tuple(key): arrays[f'group_{i}'].copy() for i, key in enumerate(keys)}
        for reference in (result.global_reference, *result.groups.values()):
            if (reference.ndim != 2 or reference.shape[1] != len(FEATURES) or not len(reference)
                    or reference.dtype != np.float32 or not np.isfinite(reference).all()
                    or np.any(reference[1:] < reference[:-1])):
                raise ValueError('Invalid sorted normal reference')
        if (len(result.global_reference) != result.normal_rows or result.normal_rows > result.fit_rows
                or sum(len(r) for r in result.groups.values()) != result.normal_rows):
            raise ValueError('Profile population mismatch')
        return result
