from __future__ import annotations

import numpy as np

VERSION = 'card-feedback-recall-policy-v1'
TYPES = (3, 5, 9, 17)


def validate(labels, scores, types, require_all=True):
    labels, scores, types = map(np.asarray, (labels, scores, types))
    if labels.ndim != 1 or not len(labels) or scores.shape != labels.shape or types.shape != labels.shape:
        raise ValueError('Aligned nonempty row-level labels/scores/types required')
    if labels.dtype.kind not in 'iu' or types.dtype.kind not in 'iu' or not np.isin(labels, [0, 1]).all():
        raise ValueError('Integer binary labels and source types required')
    if not np.isin(types, (0, *TYPES)).all() or not np.array_equal(labels > 0, types > 0):
        raise ValueError('Labels and card source types disagree')
    if scores.dtype.kind not in 'fiu' or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError('Finite scores in [0,1] required')
    if not (labels == 0).any() or not (labels == 1).any():
        raise ValueError('Both classes required')
    if require_all and any(not (types == t).any() for t in TYPES):
        raise ValueError('All four abnormal types required for selecting a policy')
    return labels, scores.astype(np.float64), types


def fixed_policy(labels, scores, types, threshold):
    labels, scores, types = validate(labels, scores, types, False)
    if isinstance(threshold, bool) or not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Finite locked threshold in [0,1] required')
    alert = scores >= threshold
    tp, fp = int(np.sum(alert & (labels == 1))), int(np.sum(alert & (labels == 0)))
    positives, normals = int(labels.sum()), int(np.sum(labels == 0))
    return {'threshold': float(threshold), 'rows': len(labels), 'alerts': tp + fp,
        'TP': tp, 'FP': fp, 'FN': positives - tp, 'TN': normals - fp,
        'precision': tp / (tp + fp) if tp + fp else None, 'recall': tp / positives,
        'review_fraction': (tp + fp) / len(labels), 'false_positive_rate': fp / normals,
        'F2': 5 * tp / (5 * tp + 4 * (positives - tp) + fp),
        'type_recalls': {str(t): float(np.mean(alert[types == t])) if (types == t).any() else None for t in TYPES},
        'type_counts': {str(t): int(np.sum(types == t)) for t in TYPES}}


def select_policy(labels, scores, types, *, overall_recall=.98, type_recall=.90, review_cap=.06):
    labels, scores, types = validate(labels, scores, types)
    for x in (overall_recall, type_recall, review_cap):
        if isinstance(x, bool) or not np.isfinite(x) or not 0 < x <= 1:
            raise ValueError('Policy constraints must be in (0,1]')
    order = np.argsort(-scores, kind='stable')
    sorted_scores, y, t = scores[order], labels[order], types[order]
    ends = np.flatnonzero(np.r_[sorted_scores[:-1] != sorted_scores[1:], True])
    alerts = ends + 1
    tp = np.cumsum(y, dtype=np.int64)[ends]
    recalls = tp / int(y.sum())
    type_recalls = np.column_stack([np.cumsum(t == k)[ends] / np.sum(t == k) for k in TYPES])
    goals = (recalls >= overall_recall) & np.all(type_recalls >= type_recall, axis=1)
    fractions = alerts / len(y)

    def first(mask):
        positions = np.flatnonzero(mask)
        return fixed_policy(labels, scores, types, sorted_scores[ends[positions[0]]]) if len(positions) else None

    selected = first(goals & (fractions <= review_cap))
    precisions = tp / alerts
    ap = float(np.sum(np.diff(np.r_[0., recalls]) * precisions))
    frontier = []
    for cap in sorted(set((.01, .02, .03, .04, .05, review_cap, .08, .10))):
        ix = np.flatnonzero(fractions <= cap)
        point = None if not len(ix) else fixed_policy(labels, scores, types, sorted_scores[ends[ix[-1]]])
        frontier.append({'review_cap': cap, 'most_inclusive_boundary_within_cap': point})
    return {'version': VERSION, 'status': 'targets_met' if selected else 'targets_not_met',
        'selection_data': 'development only; natural ratio; no independent validation claim',
        'targets': {'overall_recall': overall_recall, 'each_type_recall': type_recall, 'review_cap': review_cap},
        'selected': selected, 'average_precision': ap,
        'minimum_workload_meeting_recall_goals': first(goals),
        'extended_8pct_diagnostic': {'diagnostic_only': True, 'selected': first(goals & (fractions <= .08))},
        'failure_reason': None if selected else 'No complete score boundary meets recall goals within the review budget',
        'frontier': frontier, 'service_promotion_authorized': False}
