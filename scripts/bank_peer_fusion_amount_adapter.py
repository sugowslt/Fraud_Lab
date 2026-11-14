"""Append six measured relative monetary inputs without changing frozen122 input."""
import numpy as np
import xgboost as xgb
import bank_peer_fusion_amount_support_protocol as protocol


def valid(values):
    if (not isinstance(values, np.ndarray) or values.ndim != 2 or values.shape[1] != 6
            or not len(values) or not np.issubdtype(values.dtype, np.floating)
            or not np.isfinite(values).all() or (values[:, 4:] < 0).any()
            or (values[:, 4:] > 1).any()):
        raise ValueError('Finite6 relative inputs and percentiles within0..1 required')


def fit_scale(past):
    valid(past)
    mean, scale = past.astype(np.float64).mean(axis=0), past.astype(np.float64).std(axis=0)
    scale[scale <= 1e-12] = 1.
    return mean, scale


def scaled(values, mean, scale):
    valid(values)
    if (mean.shape != (6,) or scale.shape != (6,) or mean.dtype != np.float64 or scale.dtype != np.float64
            or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any()):
        raise ValueError('Exact finite float64 six-field past scaling required')
    result = ((values.astype(np.float64) - mean) / scale).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite scaled relative amount input')
    return result


def extend(original, amounts, mean, scale):
    if original.num_col() != 122 or original.num_row() != len(amounts):
        raise ValueError('Original122 row alignment required')
    names = original.feature_names
    if names is None or len(set(names)) != 122 or set(names) & set(protocol.NAMES):
        raise ValueError('Original unique names must exclude all six appended fields')
    old_values = original.get_data().toarray().astype(np.float32)
    values = np.concatenate((old_values, scaled(amounts, mean, scale)), axis=1)
    matrix = xgb.DMatrix(values, label=original.get_label(), weight=original.get_weight(),
        base_margin=original.get_base_margin(), feature_names=names + list(protocol.NAMES),
        feature_types=['q'] * 128, nthread=8)
    if (not np.array_equal(matrix.get_data().toarray()[:, :122], old_values)
            or not np.array_equal(matrix.get_base_margin(), original.get_base_margin())
            or not np.array_equal(matrix.get_weight(), original.get_weight())
            or not np.array_equal(matrix.get_label(), original.get_label())):
        raise ValueError('Original input/margin/weight/label preservation failed')
    return matrix
