"""Fit-only loss weights and development-only checkpoint policy for C5."""
import copy
import numpy as np
from calibrate_c5_colab import select_threshold


def weight_table(y, types, candidate):
    y, types = np.asarray(y), np.asarray(types)
    if candidate not in ('A', 'B', 'C') or y.ndim != 1 or types.shape != y.shape:
        raise ValueError('Invalid weighting inputs')
    if set(np.unique(y)) != {0, 1} or not np.issubdtype(types.dtype, np.integer) or types.min() < 0 or types.max() > 255:
        raise ValueError('Binary labels and byte subtype codes required')
    positive = types[y == 1]
    if np.any(positive == 0):
        raise ValueError('Positive row requires a nonzero subtype')
    kinds, counts = np.unique(positive, return_counts=True)
    table = np.ones(256, dtype=np.float32)
    base = 1. if candidate == 'A' else float(((len(y)-len(positive))/len(positive))**.5)
    multiplier = np.ones(len(kinds)) if candidate != 'C' else np.minimum(4., np.sqrt(counts.max()/counts))
    normalizer = float(np.dot(counts, multiplier)/len(positive))
    table[kinds] = base*multiplier/normalizer
    return table, {'candidate': candidate, 'fit_rows': len(y), 'fit_positives': len(positive),
                   'negative_weight': 1., 'positive_mean_weight': base,
                   'types': {str(int(t)): {'count': int(n), 'weight': float(table[t])} for t, n in zip(kinds, counts)}}


def development_policy(y, scores, types, domain, ticks=None):
    result = select_threshold(y, scores, types, domain)
    diagnostic = result['diagnostic_precision_constrained']
    recall = diagnostic['recall'] if diagnostic else 0.
    minimum = min(x['recall'] for x in diagnostic['types'].values()) if diagnostic else 0.
    key = [int(result['strict_feasible']), min(1., recall/.8, minimum/.5), recall, result['ap']]
    report = {'selection': result, 'key': key, 'absent_fit_types_not_validated': [],
              'scope': 'development_only_reused_not_independent_validation'}
    if ticks is not None:
        ticks = np.asarray(ticks)
        unique = np.unique(ticks)
        if len(unique) < 2:
            report['time_blocks'] = {'unavailable': 'fewer than two distinct ticks'}
        else:
            boundary = unique[(len(unique)-1)//2]
            report['time_blocks'] = {}
            for name, mask in [('earlier', ticks <= boundary), ('later', ticks > boundary)]:
                if set(np.unique(np.asarray(y)[mask])) != {0, 1}:
                    report['time_blocks'][name] = {'rows': int(mask.sum()), 'unavailable': 'both classes required'}
                else:
                    report['time_blocks'][name] = select_threshold(np.asarray(y)[mask], np.asarray(scores)[mask], np.asarray(types)[mask], domain)
    return report


def advance_progress(progress, policy, epoch, epsilon=1e-5):
    """Pure state transition, serialized identically across an interrupted run."""
    p = copy.deepcopy(progress)
    ap = policy['selection']['ap'];key = policy['key']
    ap_improved = ap > p.get('best_ap', -1.)+epsilon
    goal_improved = tuple(key) > tuple(p.get('best_goal_key', [-1., -1., -1., -1.]))
    # Only material AP/goal-scalar improvements reset patience. Secondary key
    # improvements still preserve the better goal checkpoint.
    previous = p.get('best_goal_key', [-1., -1., -1., -1.])
    reset = ap_improved or key[0] > previous[0] or key[1] > previous[1]+epsilon
    p['bad_epochs'] = 0 if reset else p.get('bad_epochs', 0)+1
    if ap_improved:
        p.update(best_ap=ap, best_ap_epoch=epoch)
    if goal_improved:
        p.update(best_goal_key=list(key), best_goal_epoch=epoch)
    return p, ap_improved, goal_improved
