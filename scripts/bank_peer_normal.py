"""Joint normal references for label-free, closed-window peer comparisons.

Availability partitions exclude absent historical comparisons. A fitted
current-peer-only reference handles unseen partitions, without invented
history or an anomaly-type rule. Scores are novelty, not fraud probabilities.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import bank_copula_normal as numeric
from bank_normal_profile import CONTEXT, upper_tail

SCOPES = ('recipient_all_windows', 'recipient_same_hour_windows',
          'peer_all_windows', 'peer_same_hour_windows')
AVAILABILITY = tuple(f'v5_{scope}_cold' for scope in SCOPES)
FEATURES = tuple(f'v5_{scope}_{metric}_log_zscore' for scope in SCOPES
                 for metric in ('count', 'amount', 'parties')) + tuple(
    f'v5_current_{side}_{metric}_percentile' for side in ('sender', 'recipient')
    for metric in ('count', 'amount', 'parties'))
CONFIGURATIONS = {'peer-normal18': FEATURES,
                  'peer-normal12-no-amount': tuple(f for f in FEATURES if 'amount' not in f)}
_METHOD = 'availability-partitioned-peer-gaussian-rank'
_ARRAYS = ('mean', 'covariance', 'cholesky', 'reference')


def availability_keys(values, rows):
    source = np.asarray(values)
    if (source.dtype.kind not in 'biuf' or source.shape != (rows, 4)
            or not np.isin(source, [0, 1]).all()):
        raise ValueError('Four binary reference-absence flags required')
    return source.astype(np.int64) @ np.array([1, 2, 4, 8], dtype=np.int64)


def _group_indices(keys):
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    order = np.argsort(inverse, kind='stable')
    ends = np.r_[0, np.cumsum(np.bincount(inverse, minlength=len(unique)))]
    for key, a, b in zip(unique, ends[:-1], ends[1:], strict=True):
        yield tuple(map(int, key)), order[a:b]


class PeerNormal:
    def __init__(self, configuration='peer-normal18', shrinkage=500., ridge=.001):
        if not isinstance(configuration, str) or configuration not in CONFIGURATIONS:
            raise ValueError('Unknown peer normal configuration')
        # Reuse the already tested numeric parameter validation, without fitting it.
        parameters = numeric.CopulaNormal(shrinkage, ridge)
        self.configuration = configuration
        self.features = CONFIGURATIONS[configuration]
        self.shrinkage, self.ridge = parameters.shrinkage, parameters.ridge
        self.marginals, self.globals, self.groups = {}, {}, {}
        self.partition_counts, self.context_counts = {}, {}
        self.fallback_marginal = self.fallback = None
        self.fit_rows = self.normal_rows = 0

    def dimensions(self, partition):
        if type(partition) is not int or not 0 <= partition < 16:
            raise ValueError('Invalid availability partition')
        absent = {scope for j, scope in enumerate(SCOPES) if partition & (1 << j)}
        return tuple(i for i, feature in enumerate(self.features)
                     if not any(feature.startswith(f'v5_{scope}_') for scope in absent))

    @property
    def current_dimensions(self):
        return tuple(i for i, feature in enumerate(self.features) if feature.startswith('v5_current_'))

    def _inputs(self, values, contexts, availability):
        values = numeric._finite_array(values, 'Peer normal inputs')
        keys = numeric._keys(contexts)
        if values.shape != (len(keys), len(self.features)):
            raise ValueError('Peer normal input shape differs')
        if np.any(values[:, self.current_dimensions] < 0) or np.any(values[:, self.current_dimensions] > 1):
            raise ValueError('Current peer percentile outside [0,1]')
        partitions = availability_keys(availability, len(keys))
        return values, keys, partitions

    def fit(self, values, contexts, availability, labels, progress=None):
        values, keys, partitions = self._inputs(values, contexts, availability)
        labels = np.asarray(labels)
        if (labels.shape != (len(values),) or labels.dtype.kind not in 'biuf'
                or not np.isin(labels, [0, 1]).all() or not np.any(labels == 0)):
            raise ValueError('Original binary labels with past normal rows required')
        normal = labels == 0
        source, keys, partitions = values[normal], keys[normal], partitions[normal]
        notify = progress or (lambda event: None)
        notify({'stage': 'peer_normal_fallback_fit_started', 'normal_rows': len(source)})
        current = source[:, self.current_dimensions]
        fallback_marginal = np.sort(current, axis=0)
        ranked = numeric.gaussian_rank_transform(fallback_marginal, current)
        mean, second = numeric._moments(ranked)
        fallback = numeric._ellipse(ranked, mean, second, self.ridge)
        del current, ranked
        marginals, globals_, groups, counts, context_counts = {}, {}, {}, {}, {}
        for partition in map(int, np.unique(partitions)):
            selected = partitions == partition
            partition_values = source[selected][:, self.dimensions(partition)]
            partition_keys = keys[selected]
            notify({'stage': 'peer_normal_partition_fit_started', 'partition': partition,
                    'normal_rows': len(partition_values), 'dimensions': partition_values.shape[1]})
            marginal = np.sort(partition_values, axis=0)
            ranked = numeric.gaussian_rank_transform(marginal, partition_values)
            mean, second = numeric._moments(ranked)
            marginals[partition] = marginal
            globals_[partition] = numeric._ellipse(ranked, mean, second, self.ridge)
            counts[partition] = len(partition_values)
            for context, indices in _group_indices(partition_keys):
                rows = ranked[indices]
                local_mean, local_second = numeric._moments(rows)
                weight = len(rows) / (len(rows) + self.shrinkage)
                identity = (partition, *context)
                groups[identity] = numeric._ellipse(
                    rows, weight * local_mean + (1 - weight) * mean,
                    weight * local_second + (1 - weight) * second, self.ridge)
                context_counts[identity] = len(rows)
            notify({'stage': 'peer_normal_partition_fit_completed', 'partition': partition,
                    'normal_rows': counts[partition]})
        # Publish fitted state only after every partition has completed.
        self.marginals, self.globals, self.groups = marginals, globals_, groups
        self.partition_counts, self.context_counts = counts, context_counts
        self.fallback_marginal, self.fallback = fallback_marginal, fallback
        self.fit_rows, self.normal_rows = len(labels), int(normal.sum())
        self._validate()
        return self

    def score(self, values, contexts, availability):
        values, keys, partitions = self._inputs(values, contexts, availability)
        if self.fallback is None:
            raise ValueError('Peer normal model is not fitted')
        tails = np.empty(len(values), dtype=np.float64)
        matched, context_fallback, partition_fallback = 0, 0, 0
        for partition in map(int, np.unique(partitions)):
            selected = np.flatnonzero(partitions == partition)
            if partition not in self.globals:
                ranked = numeric.gaussian_rank_transform(self.fallback_marginal,
                                                         values[selected][:, self.current_dimensions])
                tails[selected] = upper_tail(self.fallback.reference, numeric._distance(
                    ranked, self.fallback.mean, self.fallback.cholesky))
                partition_fallback += len(selected)
                continue
            ranked = numeric.gaussian_rank_transform(self.marginals[partition],
                                                     values[selected][:, self.dimensions(partition)])
            global_ = self.globals[partition]
            result = upper_tail(global_.reference, numeric._distance(ranked, global_.mean, global_.cholesky))
            for context, indices in _group_indices(keys[selected]):
                local = self.groups.get((partition, *context)) if min(context) >= 0 else None
                if local is None:
                    context_fallback += len(indices)
                    continue
                weight = len(local.reference) / (len(local.reference) + self.shrinkage)
                local_tail = upper_tail(local.reference, numeric._distance(
                    ranked[indices], local.mean, local.cholesky))
                result[indices] = weight * local_tail + (1 - weight) * result[indices]
                matched += len(indices)
            tails[selected] = result
        if np.any(tails <= 0) or np.any(tails > 1) or not np.isfinite(tails).all():
            raise ValueError('Invalid peer normal tail')
        info = {'rows': len(values), 'context_matched_rows': matched,
                'context_global_fallback_rows': context_fallback,
                'unseen_partition_fallback_rows': partition_fallback,
                'sender_cold_rows': int((keys[:, 2] == 1).sum()),
                'availability_counts': {str(p): int((partitions == p).sum()) for p in np.unique(partitions)}}
        if matched + context_fallback + partition_fallback != len(values):
            raise ValueError('Peer normal scoring population mismatch')
        return -np.log(tails), info

    def _validate(self):
        numeric._positive_count(self.fit_rows, 'fit rows')
        numeric._positive_count(self.normal_rows, 'normal rows')
        if (self.normal_rows > self.fit_rows or not self.globals
                or set(self.globals) != set(self.marginals) or set(self.globals) != set(self.partition_counts)
                or set(self.groups) != set(self.context_counts)
                or sum(self.partition_counts.values()) != self.normal_rows
                or sum(self.context_counts.values()) != self.normal_rows):
            raise ValueError('Peer normal partition population mismatch')
        references = [('fallback', self.fallback_marginal, self.fallback, self.normal_rows, len(self.current_dimensions))]
        for partition, count in self.partition_counts.items():
            d = len(self.dimensions(partition))
            numeric._positive_count(count, 'partition count')
            if sum(n for key, n in self.context_counts.items() if key[0] == partition) != count:
                raise ValueError('Peer normal context population mismatch')
            references.append(('partition', self.marginals[partition], self.globals[partition], count, d))
        for key, count in self.context_counts.items():
            if (len(key) != 4 or any(type(v) is not int for v in key) or key[0] not in self.globals):
                raise ValueError('Invalid peer normal context key')
            numeric._keys(np.asarray([key[1:]], dtype=np.int64))
            numeric._positive_count(count, 'context count')
            references.append(('local', None, self.groups[key], count, len(self.dimensions(key[0]))))
        for kind, marginal, ellipse, count, d in references:
            if kind != 'local' and (not isinstance(marginal, np.ndarray) or marginal.dtype != np.float64
                    or marginal.shape != (count, d) or not np.isfinite(marginal).all()
                    or np.any(marginal[1:] < marginal[:-1])):
                raise ValueError('Invalid sorted peer normal marginal')
            if ellipse is None:
                raise ValueError('Missing peer normal ellipse')
            for array, shape in ((ellipse.mean, (d,)), (ellipse.covariance, (d, d)),
                                 (ellipse.cholesky, (d, d)), (ellipse.reference, (count,))):
                if array.dtype != np.float64 or array.shape != shape or not np.isfinite(array).all():
                    raise ValueError('Invalid peer normal ellipse arrays')
            if (np.any(ellipse.reference < 0) or np.any(ellipse.reference[1:] < ellipse.reference[:-1])
                    or not np.array_equal(ellipse.covariance, ellipse.covariance.T)
                    or np.any(np.diag(ellipse.covariance) < self.ridge - 1e-12)
                    or np.any(np.triu(ellipse.cholesky, 1) != 0) or np.any(np.diag(ellipse.cholesky) <= 0)
                    or not np.allclose(ellipse.cholesky @ ellipse.cholesky.T, ellipse.covariance, rtol=1e-10, atol=1e-12)):
                raise ValueError('Invalid peer normal covariance or distance reference')

    def save(self, path):
        self._validate()
        ordered = sorted(self.groups)
        meta = {'format': 1, 'method': _METHOD, 'configuration': self.configuration,
                'features': list(self.features), 'context': list(CONTEXT), 'availability': list(AVAILABILITY),
                'shrinkage': self.shrinkage, 'ridge': self.ridge,
                'fit_rows': self.fit_rows, 'normal_rows': self.normal_rows,
                'partition_counts': {str(p): n for p, n in sorted(self.partition_counts.items())},
                'context_counts': [self.context_counts[key] for key in ordered]}
        arrays = {'metadata': np.asarray(json.dumps(meta, sort_keys=True, allow_nan=False)),
                  'keys': np.asarray(ordered, dtype=np.int64), 'fallback_marginal': self.fallback_marginal}
        for partition, marginal in self.marginals.items():
            arrays[f'partition_{partition}_marginal'] = marginal
        ellipses = [('fallback', self.fallback),
                    *((f'partition_{p}', self.globals[p]) for p in sorted(self.globals)),
                    *((f'group_{i}', self.groups[key]) for i, key in enumerate(ordered))]
        for prefix, ellipse in ellipses:
            for field in _ARRAYS:
                arrays[f'{prefix}_{field}'] = getattr(ellipse, field)
        destination = Path(path)
        temporary = destination.with_name(destination.name + '.tmp.npz')
        np.savez(temporary, **arrays)
        temporary.replace(destination)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as arrays:
            raw = arrays['metadata']
            if raw.ndim != 0 or raw.dtype.kind != 'U':
                raise ValueError('Invalid peer normal metadata')
            meta = json.loads(str(raw), object_pairs_hook=numeric._strict_object)
            expected = {'format', 'method', 'configuration', 'features', 'context', 'availability',
                        'shrinkage', 'ridge', 'fit_rows', 'normal_rows', 'partition_counts', 'context_counts'}
            if (not isinstance(meta, dict) or set(meta) != expected or type(meta['format']) is not int
                    or meta['format'] != 1 or meta['method'] != _METHOD
                    or not isinstance(meta['configuration'], str) or meta['configuration'] not in CONFIGURATIONS
                    or meta['features'] != list(CONFIGURATIONS[meta['configuration']])
                    or meta['context'] != list(CONTEXT) or meta['availability'] != list(AVAILABILITY)):
                raise ValueError('Peer normal schema mismatch')
            result = cls(meta['configuration'], meta['shrinkage'], meta['ridge'])
            result.fit_rows = numeric._positive_count(meta['fit_rows'], 'fit rows')
            result.normal_rows = numeric._positive_count(meta['normal_rows'], 'normal rows')
            counts = meta['partition_counts']
            if (not isinstance(counts, dict) or not counts
                    or not set(counts).issubset({str(i) for i in range(16)})):
                raise ValueError('Invalid peer normal partition counts')
            result.partition_counts = {int(p): numeric._positive_count(n, 'partition count') for p, n in counts.items()}
            keys = arrays['keys']
            if (keys.dtype != np.int64 or keys.ndim != 2 or keys.shape[1] != 4
                    or not isinstance(meta['context_counts'], list) or len(meta['context_counts']) != len(keys)):
                raise ValueError('Invalid peer normal context keys')
            ordered = [tuple(map(int, key)) for key in keys]
            if ordered != sorted(set(ordered)) or not ordered:
                raise ValueError('Duplicate, unordered or empty peer normal contexts')
            result.context_counts = dict(zip(ordered, (numeric._positive_count(n, 'context count')
                                                       for n in meta['context_counts']), strict=True))
            result.fallback_marginal = arrays['fallback_marginal'].copy()
            expected_arrays = {'metadata', 'keys', 'fallback_marginal'}
            for p in sorted(result.partition_counts):
                field = f'partition_{p}_marginal'
                expected_arrays.add(field)
                result.marginals[p] = arrays[field].copy()
            ellipses = [('fallback', None, None),
                        *((f'partition_{p}', result.globals, p) for p in sorted(result.partition_counts)),
                        *((f'group_{i}', result.groups, key) for i, key in enumerate(ordered))]
            for prefix, target, identity in ellipses:
                fields = [f'{prefix}_{name}' for name in _ARRAYS]
                expected_arrays.update(fields)
                ellipse = numeric._Ellipse(*(arrays[field].copy() for field in fields))
                if target is None:
                    result.fallback = ellipse
                else:
                    target[identity] = ellipse
            if set(arrays.files) != expected_arrays or len(arrays.files) != len(expected_arrays):
                raise ValueError('Unexpected peer normal artifact fields')
        result._validate()
        return result
