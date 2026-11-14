"""Pure whole-population accounting; no fitting, threshold selection or adoption."""
import json
import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score


def number_summary(values):
    a = np.asarray(values)
    if not len(a):
        return {'count': 0}
    if not np.isfinite(a).all():
        raise ValueError('Finite observations required')
    return {'count': len(a), 'mean': float(np.mean(a, dtype=np.float64)),
        'quantiles': [float(x) for x in np.quantile(a, [0, .25, .5, .75, 1])]}


def ranks(scores):
    s = np.asarray(scores)
    if s.ndim != 1 or not len(s) or not np.isfinite(s).all() or np.any((s < 0) | (s > 1)):
        raise ValueError('Finite probability vector required')
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    first = len(s) - np.cumsum(counts) + 1
    return first[inverse].astype(np.int32), counts[inverse].astype(np.int32)


def flags(scores, cut):
    s = np.asarray(scores)
    if not 0 < cut < 1 or s.ndim != 1 or not np.isfinite(s).all() or np.any((s < 0) | (s > 1)):
        raise ValueError('Valid probability cut and scores required')
    return s >= cut


def confusion(y, f):
    tp, fp = int(np.sum(f & (y == 1))), int(np.sum(f & (y == 0)))
    fn, tn = int(np.sum(~f & (y == 1))), int(np.sum(~f & (y == 0)))
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'precision': tp / (tp + fp) if tp + fp else None,
            'recall': tp / (tp + fn) if tp + fn else None,
            'alert_rate': (tp + fp) / len(y)}


def transitions(a, b):
    return {'lost': int(np.sum(a & ~b)), 'gained': int(np.sum(~a & b)),
            'retained': int(np.sum(a & b)), 'neither': int(np.sum(~a & ~b))}


def ledger(y, kinds, rowids, raw, b, correction50, correction800, scores, cuts):
    y, kinds, rowids = np.asarray(y), np.asarray(kinds), np.asarray(rowids)
    n = len(y)
    vectors = [kinds, rowids, raw, correction50, correction800, *scores.values()]
    if (not n or any(np.asarray(v).shape != (n,) for v in vectors)
            or not np.isin(y, [0, 1]).all() or len(np.unique(rowids)) != n):
        raise ValueError('Aligned complete labels/types/unique source rowids required')
    base = np.asarray(raw, dtype=np.float64) + b
    arrays = {'rowid': rowids, 'label': y, 'kind': kinds, 'base_margin': base,
        'correction50': correction50, 'correction800': correction800,
        'delta_correction': correction800 - correction50}
    for prefix in (0, 50, 800):
        score = scores[prefix]
        correction = np.zeros(n) if prefix == 0 else arrays[f'correction{prefix}']
        if not np.array_equal(expit(base + correction), score):
            raise ValueError('Frozen base/correction does not reproduce prefix exactly')
        rank, ties = ranks(score)
        arrays[f'score{prefix}'], arrays[f'rank{prefix}'], arrays[f'ties{prefix}'] = score, rank, ties
    arrays['flag50'] = flags(scores[50], cuts[50])
    arrays['fixed50_flag800'] = flags(scores[800], cuts[50])
    arrays['flag800'] = flags(scores[800], cuts[800])
    arrays['rank_change'] = arrays['rank800'] - arrays['rank50']
    arrays['positive_lost'] = (y == 1) & arrays['flag50'] & ~arrays['flag800']
    arrays['positive_gained'] = (y == 1) & ~arrays['flag50'] & arrays['flag800']
    arrays['normal_union'] = (y == 0) & (arrays['flag50'] | arrays['flag800'] | arrays['fixed50_flag800'])
    report = {'rows': n, 'positives': int(y.sum()), 'cuts': {str(k): float(v) for k,v in cuts.items()},
        'confusion50': confusion(y, arrays['flag50']),
        'confusion800_at_fixed50': confusion(y, arrays['fixed50_flag800']),
        'confusion800': confusion(y, arrays['flag800']),
        'average_precision': {str(p): float(average_precision_score(y, scores[p])) for p in (0,50,800)},
        'cohorts': {}}
    cohorts = {'all': np.ones(n, bool), 'normal': y == 0, 'positive': y == 1,
        'positive_lost': arrays['positive_lost'], 'positive_gained': arrays['positive_gained'],
        'normal_union': arrays['normal_union']}
    cohorts.update({'type_' + kind.decode(): (y == 1) & (kinds == kind) for kind in np.unique(kinds[y == 1])})
    for name, mask in cohorts.items():
        a, mid, end = (arrays[k][mask] for k in ('flag50','fixed50_flag800','flag800'))
        report['cohorts'][name] = {'rows': int(mask.sum()),
            'score_change': transitions(a, mid), 'threshold_change': transitions(mid, end),
            'total_change': transitions(a, end),
            'correction50': number_summary(correction50[mask]),
            'correction800': number_summary(correction800[mask]),
            'delta_correction': number_summary(arrays['delta_correction'][mask]),
            'rank_change': number_summary(arrays['rank_change'][mask]),
            'score_ties50': number_summary(arrays['ties50'][mask]),
            'score_ties800': number_summary(arrays['ties800'][mask]),
            'correction_decreased': int(np.sum(arrays['delta_correction'][mask] < 0)),
            'rank_worsened': int(np.sum(arrays['rank_change'][mask] > 0))}
    return arrays, report


def tree_tables(dumps, names):
    rounds, size = len(dumps), 15
    leaves = np.full((rounds, size), np.nan)
    paths = np.zeros((rounds, size, len(names)), dtype=np.int16)
    roots = []
    split_counts = np.zeros((rounds, len(names)), dtype=np.int16)
    for t, dumped in enumerate(dumps):
        root = json.loads(dumped) if isinstance(dumped, str) else dumped
        roots.append(root.get('split', '<constant>'))
        stack = [(root, [])]
        while stack:
            node, route = stack.pop()
            slot = node['nodeid']
            if not 0 <= slot < size:
                raise ValueError('Only frozen depth3 trees supported')
            if 'leaf' in node:
                leaves[t,slot] = float(np.float32(node['leaf']))
                for feature in route:
                    paths[t,slot,names.index(feature)] += 1
            else:
                if node['split'] not in names or len(node['children']) != 2:
                    raise ValueError('Unknown nonbinary split')
                split_counts[t,names.index(node['split'])] += 1
                stack.extend((child, route + [node['split']]) for child in node['children'])
    return leaves, paths, split_counts, roots


def leaf_counts(leaves, selected=None, size=15):
    a = np.asarray(leaves)
    if a.ndim != 2 or not np.issubdtype(a.dtype, np.integer) or np.any((a < 0) | (a >= size)):
        raise ValueError('Bounded integral leaf IDs required')
    if selected is not None:
        a = a[np.asarray(selected, dtype=bool)]
    offsets = np.arange(a.shape[1], dtype=np.int64) * size
    return np.bincount((a + offsets).ravel(), minlength=a.shape[1]*size).reshape(a.shape[1],size)


def manual_paths(dumps, values, names):
    x = np.asarray(values, dtype=np.float32)
    result = np.empty((len(x),len(dumps)), dtype=np.uint8)
    columns = {name:i for i,name in enumerate(names)}
    for t,dumped in enumerate(dumps):
        root = json.loads(dumped) if isinstance(dumped,str) else dumped
        stack = [(root,np.arange(len(x)))]
        while stack:
            node, rows = stack.pop()
            if 'leaf' in node:
                result[rows,t] = node['nodeid']
                continue
            v = x[rows,columns[node['split']]]
            branch = np.where(np.isnan(v), node['missing'],
                np.where(v < np.float32(node['split_condition']),node['yes'],node['no']))
            for child in node['children']:
                stack.append((child, rows[branch == child['nodeid']]))
    return result


def distributions(values, names, y, kinds, raw, weights=None):
    masks = {'all': np.ones(len(y),bool), 'normal': y == 0, 'positive': y == 1}
    masks.update({'type_' + kind.decode(): (y == 1) & (kinds == kind) for kind in np.unique(kinds[y == 1])})
    result = {}
    for cohort,mask in masks.items():
        result[cohort] = {'rows': int(mask.sum()), 'base_margin': number_summary(raw[mask]),
            'features': {name:number_summary(values[mask,i]) for i,name in enumerate(names)}}
        if weights is not None:
            result[cohort]['weight'] = number_summary(weights[mask])
    return result
