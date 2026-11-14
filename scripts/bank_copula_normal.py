"""Joint past-normal distances on the existing eight label-free features.

Fit receives original, row-aligned values, contexts and labels. Independently
sorted marginal columns are rank references only, never joint training rows.
Scores are empirical distance-tail surprisal, not fraud probabilities or
calibrated statistical p-values. One ellipse per context is an assumption.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtri

from bank_normal_profile import CONTEXT, FEATURES, PERSONAL, context_keys, upper_tail

_FORMAT = 1
_METHOD = "gaussian-rank-joint-normality"
_CHUNK_ROWS = 65_536


def _finite_array(values, name):
    source = np.asarray(values)
    if source.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numeric values")
    result = np.asarray(source, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


def _keys(contexts):
    source = np.asarray(contexts)
    if source.dtype.kind not in "iuf" or source.ndim != 2 or source.shape[1] != len(CONTEXT):
        raise ValueError("Invalid copula context shape or numeric type")
    # Nonfinite time/channel means missing; the cold flag must still be known.
    categories = source[:, :2]
    finite = np.isfinite(categories)
    if np.any(categories[finite] < -1) or np.any(categories[finite] >= 2**63):
        raise ValueError("Context categories must be -1 or nonnegative int64 values")
    return context_keys(source)


def gaussian_rank_transform(reference, values, chunk_rows=_CHUNK_ROWS):
    """Exact midrank z: ndtri((less + .5 * equal + .5) / (N + 1)).

    References are sorted columnwise and retain every normal observation,
    including ties. Query rows retain their input order. No clipping is used.
    """
    reference = _finite_array(reference, "Marginal reference")
    values = _finite_array(values, "Rank values")
    if (reference.ndim != 2 or not len(reference) or values.ndim != 2
            or values.shape[1] != reference.shape[1]
            or np.any(reference[1:] < reference[:-1])):
        raise ValueError("Invalid sorted marginal reference or rank shape")
    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, (int, np.integer)) or chunk_rows <= 0:
        raise ValueError("Rank chunk size must be a positive integer")
    result = np.empty(values.shape, dtype=np.float64)
    n = len(reference)
    for start in range(0, len(values), int(chunk_rows)):
        stop = min(start + int(chunk_rows), len(values))
        for column in range(values.shape[1]):
            left = np.searchsorted(reference[:, column], values[start:stop, column], side="left")
            right = np.searchsorted(reference[:, column], values[start:stop, column], side="right")
            result[start:stop, column] = ndtri((0.5 * (left + right) + 0.5) / (n + 1))
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite Gaussian ranks")
    return result


def _moments(values):
    return values.mean(axis=0), (values.T @ values) / len(values)


def _distance(values, mean, cholesky):
    result = np.empty(len(values), dtype=np.float64)
    for start in range(0, len(values), _CHUNK_ROWS):
        stop = min(start + _CHUNK_ROWS, len(values))
        whitened = solve_triangular(cholesky, (values[start:stop] - mean).T,
                                    lower=True, check_finite=False)
        result[start:stop] = np.sqrt(np.einsum("ij,ij->j", whitened, whitened))
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite Mahalanobis distances")
    return result


@dataclass
class _Ellipse:
    mean: np.ndarray
    covariance: np.ndarray
    cholesky: np.ndarray
    reference: np.ndarray


def _ellipse(values, mean, second, ridge):
    covariance = second - np.outer(mean, mean)
    covariance = (covariance + covariance.T) * 0.5
    covariance.flat[::len(mean) + 1] += ridge
    if not np.isfinite(covariance).all():
        raise ValueError("Nonfinite joint covariance")
    try:
        cholesky = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as error:
        raise ValueError("Joint covariance is not positive definite") from error
    return _Ellipse(mean, covariance, cholesky, np.sort(_distance(values, mean, cholesky)))


def _positive_count(value, name, allow_zero=False):
    if type(value) is not int or value < (0 if allow_zero else 1):
        raise ValueError(f"Invalid {name}")
    return value


def _strict_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate metadata field")
        result[key] = value
    return result


class CopulaNormal:
    """Normal-only joint reference with warm eight/cold five dimensions.

    Defaults are protocol constants: moment/tail shrinkage 500 and diagonal
    covariance ridge .001. Changing them defines a different fitted method.
    """
    def __init__(self, shrinkage=500.0, ridge=0.001):
        for name, value in (("Shrinkage", shrinkage), ("Ridge", ridge)):
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
                    or not np.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be positive and finite")
        self.shrinkage, self.ridge = float(shrinkage), float(ridge)
        self.marginals = {}
        self.globals = {}
        self.groups = {}
        self.cold_counts = {}
        self.context_counts = {}
        self.fit_rows = self.normal_rows = 0

    @staticmethod
    def _dimensions(cold):
        return tuple(j for j in range(len(FEATURES)) if not cold or j not in PERSONAL)

    def fit(self, values, contexts, labels):
        values = _finite_array(values, "Copula training values")
        keys = _keys(contexts)
        labels = np.asarray(labels)
        if (labels.ndim != 1 or labels.dtype.kind not in "biuf"
                or values.shape != (len(labels), len(FEATURES)) or len(keys) != len(labels)
                or not np.isin(labels, [0, 1]).all()):
            raise ValueError("Invalid copula training arrays")
        normal = labels == 0
        if not normal.any():
            raise ValueError("No past normal rows")
        # Boolean selection preserves alignment; never replace these rows with
        # the separately sorted columns used to form marginal references.
        values, keys = values[normal], keys[normal]
        marginals, globals_, groups, cold_counts, context_counts = {}, {}, {}, {}, {}
        for cold in (0, 1):
            selected = keys[:, 2] == cold
            if not selected.any():
                continue
            partition = values[selected][:, self._dimensions(cold)]
            partition_keys = keys[selected]
            marginal = np.sort(partition, axis=0)
            ranked = gaussian_rank_transform(marginal, partition)
            mean, second = _moments(ranked)
            marginals[cold] = marginal
            globals_[cold] = _ellipse(ranked, mean, second, self.ridge)
            cold_counts[cold] = len(partition)
            unique, inverse = np.unique(partition_keys, axis=0, return_inverse=True)
            order = np.argsort(inverse, kind="stable")
            ends = np.r_[0, np.cumsum(np.bincount(inverse, minlength=len(unique)))]
            for key, begin, end in zip(unique, ends[:-1], ends[1:], strict=True):
                rows = ranked[order[begin:end]]
                group_mean, group_second = _moments(rows)
                weight = len(rows) / (len(rows) + self.shrinkage)
                group_mean = weight * group_mean + (1 - weight) * mean
                group_second = weight * group_second + (1 - weight) * second
                identity = tuple(map(int, key))
                groups[identity] = _ellipse(rows, group_mean, group_second, self.ridge)
                context_counts[identity] = len(rows)
        self.marginals, self.globals, self.groups = marginals, globals_, groups
        self.cold_counts, self.context_counts = cold_counts, context_counts
        self.fit_rows, self.normal_rows = len(labels), int(normal.sum())
        self._validate()
        return self

    def score(self, values, contexts):
        values = _finite_array(values, "Copula scoring values")
        keys = _keys(contexts)
        if not self.globals or values.shape != (len(keys), len(FEATURES)):
            raise ValueError("Unfitted copula or invalid scoring shape")
        absent = set(map(int, np.unique(keys[:, 2]))) - set(self.globals)
        if absent:
            raise ValueError(f"No normal training history for cold partitions {sorted(absent)}")
        tails = np.empty(len(keys), dtype=np.float64)
        fallback, matched = 0, 0
        for cold in sorted(self.globals):
            selected = np.flatnonzero(keys[:, 2] == cold)
            if not len(selected):
                continue
            ranked = gaussian_rank_transform(self.marginals[cold], values[selected][:, self._dimensions(cold)])
            global_ = self.globals[cold]
            global_tails = upper_tail(global_.reference, _distance(ranked, global_.mean, global_.cholesky))
            unique, inverse = np.unique(keys[selected], axis=0, return_inverse=True)
            order = np.argsort(inverse, kind="stable")
            ends = np.r_[0, np.cumsum(np.bincount(inverse, minlength=len(unique)))]
            for key, begin, end in zip(unique, ends[:-1], ends[1:], strict=True):
                positions = order[begin:end]
                group = self.groups.get(tuple(key)) if not (key < 0).any() else None
                if group is None:
                    fallback += len(positions)
                    continue
                weight = len(group.reference) / (len(group.reference) + self.shrinkage)
                local_tails = upper_tail(group.reference, _distance(ranked[positions], group.mean, group.cholesky))
                global_tails[positions] = weight * local_tails + (1 - weight) * global_tails[positions]
                matched += len(positions)
            tails[selected] = global_tails
        scores = -np.log(tails)
        if not np.isfinite(scores).all() or np.any(scores < 0):
            raise ValueError("Invalid finite nonnegative copula scores")
        return scores, {"rows": len(keys), "global_fallback_rows": fallback,
                        "context_matched_rows": matched, "cold_start_rows": int((keys[:, 2] == 1).sum())}

    def _validate(self):
        _positive_count(self.fit_rows, "fit row count")
        _positive_count(self.normal_rows, "normal row count")
        if (self.normal_rows > self.fit_rows or not self.globals
                or set(self.globals) != set(self.marginals) or set(self.globals) != set(self.cold_counts)
                or not set(self.globals).issubset({0, 1}) or set(self.groups) != set(self.context_counts)):
            raise ValueError("Copula partition/population mismatch")
        if sum(self.cold_counts.values()) != self.normal_rows or sum(self.context_counts.values()) != self.normal_rows:
            raise ValueError("Copula normal population mismatch")
        for cold, count in self.cold_counts.items():
            _positive_count(count, "cold normal count")
            dimensions = len(self._dimensions(cold))
            marginal = self.marginals[cold]
            if (marginal.dtype != np.float64 or marginal.shape != (count, dimensions)
                    or not np.isfinite(marginal).all() or np.any(marginal[1:] < marginal[:-1])):
                raise ValueError("Invalid sorted copula marginal reference")
            if sum(n for key, n in self.context_counts.items() if key[2] == cold) != count:
                raise ValueError("Copula context population mismatch")
        for key in self.groups:
            if len(key) != 3 or any(type(v) is not int for v in key) or key[2] not in self.globals:
                raise ValueError("Invalid copula group key")
            _keys(np.asarray([key], dtype=np.int64))
            _positive_count(self.context_counts[key], "context normal count")
        for cold, model, count in [*( (cold, model, self.cold_counts[cold]) for cold, model in self.globals.items()),
                                    *( (key[2], model, self.context_counts[key]) for key, model in self.groups.items())]:
            dimensions = len(self._dimensions(cold))
            for array, shape in ((model.mean, (dimensions,)), (model.covariance, (dimensions, dimensions)),
                                 (model.cholesky, (dimensions, dimensions)), (model.reference, (count,))):
                if array.dtype != np.float64 or array.shape != shape or not np.isfinite(array).all():
                    raise ValueError("Invalid copula ellipse arrays")
            if (np.any(model.reference < 0) or np.any(model.reference[1:] < model.reference[:-1])
                    or not np.array_equal(model.covariance, model.covariance.T)
                    or np.any(np.diag(model.covariance) < self.ridge - 1e-12)
                    or np.any(np.triu(model.cholesky, 1) != 0) or np.any(np.diag(model.cholesky) <= 0)
                    or not np.allclose(model.cholesky @ model.cholesky.T, model.covariance, rtol=1e-10, atol=1e-12)):
                raise ValueError("Invalid copula covariance, Cholesky or distance reference")
            try:
                np.linalg.cholesky(model.covariance)
            except np.linalg.LinAlgError as error:
                raise ValueError("Copula covariance is not positive definite") from error

    def save(self, path):
        self._validate()
        ordered = sorted(self.groups)
        metadata = {"format": _FORMAT, "method": _METHOD, "features": list(FEATURES), "context": list(CONTEXT),
                    "personal": list(PERSONAL), "shrinkage": self.shrinkage, "ridge": self.ridge,
                    "fit_rows": self.fit_rows, "normal_rows": self.normal_rows, "group_count": len(ordered),
                    "cold_counts": {str(cold): count for cold, count in sorted(self.cold_counts.items())},
                    "context_counts": [self.context_counts[key] for key in ordered]}
        arrays = {"metadata": np.asarray(json.dumps(metadata, allow_nan=False, sort_keys=True)),
                  "keys": np.asarray(ordered, dtype=np.int64)}
        for cold in sorted(self.globals):
            arrays[f"cold_{cold}_marginals"] = self.marginals[cold]
        for prefix, model in [*( (f"cold_{cold}", model) for cold, model in self.globals.items()),
                              *( (f"group_{i}", self.groups[key]) for i, key in enumerate(ordered))]:
            for name in ("mean", "covariance", "cholesky", "reference"):
                arrays[f"{prefix}_{name}"] = getattr(model, name)
        destination = Path(path)
        temporary = destination.with_name(destination.name + ".tmp.npz")
        np.savez(temporary, **arrays)
        temporary.replace(destination)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as arrays:
            raw = arrays["metadata"]
            if raw.ndim != 0 or raw.dtype.kind != "U":
                raise ValueError("Invalid copula JSON metadata")
            meta = json.loads(str(raw), object_pairs_hook=_strict_object)
            expected_meta = {"format", "method", "features", "context", "personal", "shrinkage", "ridge",
                             "fit_rows", "normal_rows", "group_count", "cold_counts", "context_counts"}
            if (not isinstance(meta, dict) or set(meta) != expected_meta or type(meta["format"]) is not int
                    or meta["format"] != _FORMAT or meta["method"] != _METHOD or meta["features"] != list(FEATURES)
                    or meta["context"] != list(CONTEXT) or meta["personal"] != list(PERSONAL)):
                raise ValueError("Copula schema mismatch")
            result = cls(meta["shrinkage"], meta["ridge"])
            result.fit_rows = _positive_count(meta["fit_rows"], "fit row count")
            result.normal_rows = _positive_count(meta["normal_rows"], "normal row count")
            group_count = _positive_count(meta["group_count"], "group count")
            counts = meta["cold_counts"]
            if not isinstance(counts, dict) or not counts or not set(counts).issubset({"0", "1"}):
                raise ValueError("Invalid copula cold counts")
            result.cold_counts = {int(cold): _positive_count(n, "cold normal count") for cold, n in counts.items()}
            keys = arrays["keys"]
            if keys.dtype != np.int64 or keys.shape != (group_count, len(CONTEXT)):
                raise ValueError("Invalid copula group keys")
            keys = [tuple(map(int, key)) for key in _keys(keys)]
            if keys != sorted(set(keys)):
                raise ValueError("Duplicate or unordered copula groups")
            if not isinstance(meta["context_counts"], list) or len(meta["context_counts"]) != group_count:
                raise ValueError("Invalid copula context counts")
            result.context_counts = dict(zip(keys, (_positive_count(n, "context normal count")
                                                   for n in meta["context_counts"]), strict=True))
            expected = {"metadata", "keys"}
            for cold in sorted(result.cold_counts):
                field = f"cold_{cold}_marginals"
                expected.add(field)
                result.marginals[cold] = arrays[field].copy()
            for prefix, target, identity in [*( (f"cold_{cold}", result.globals, cold) for cold in sorted(result.cold_counts)),
                                             *( (f"group_{i}", result.groups, key) for i, key in enumerate(keys))]:
                names = [f"{prefix}_{name}" for name in ("mean", "covariance", "cholesky", "reference")]
                expected.update(names)
                target[identity] = _Ellipse(*(arrays[name].copy() for name in names))
            if set(arrays.files) != expected or len(arrays.files) != len(expected):
                raise ValueError("Unexpected copula artifact fields")
        result._validate()
        return result
