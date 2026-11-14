"""Independent selected-row replay and arithmetic checks for27-47; no fits."""
from __future__ import annotations

import json
import math
import time
from collections import Counter

import numpy as np
import xgboost as xgb

import audit_bank_xgb_weighted_loss as audit

REPORT = audit.ROOT/'reports/bank_xgb_weighted_loss_verification.json'


def distribution(a):
    a = np.asarray(a, np.float64).reshape(-1)
    ok = a[np.isfinite(a)]
    n = len(ok)
    return {'rows': len(a), 'finite': n, 'nonfinite': len(a)-n,
            'zero': int(np.count_nonzero(ok == 0)), 'zero_fraction_finite': float(np.count_nonzero(ok == 0)/n) if n else None,
            'mean': float(np.sum(ok)/n) if n else None,
            'std': float(np.sqrt(np.mean((ok-np.mean(ok))**2))) if n else None,
            'min': float(np.min(ok)) if n else None, 'max': float(np.max(ok)) if n else None,
            'quantiles': np.percentile(ok, [5, 25, 50, 75, 95]).tolist() if n else None}


def compare(actual, expected):
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            raise ValueError('Diagnostic dictionary keys differ')
        for key in expected:
            compare(actual[key], expected[key])
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError('Diagnostic list length differs')
        for a, b in zip(actual, expected, strict=True):
            compare(a, b)
    elif isinstance(expected, (float, int)) and not isinstance(expected, bool):
        if not np.isclose(actual, expected, rtol=1e-10, atol=1e-10):
            raise ValueError(f'Diagnostic number differs: {actual} != {expected}')
    elif actual != expected:
        raise ValueError('Diagnostic scalar differs')


def standardized(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if not a.size or not b.size:
        return {'smd': None, 'reason': 'empty_finite_comparison'}
    delta = float(np.mean(a)-np.mean(b))
    denominator = float(np.sqrt((np.std(a)**2+np.std(b)**2)/2))
    return {'mean_difference': delta, 'smd': delta/denominator if denominator else None,
            'reason': 'defined' if denominator else 'zero_variance'}


def verify():
    start = time.monotonic()
    p, r = audit.specification(), audit.read(audit.REPORT)
    if audit.stopped():
        raise RuntimeError('STOP before independent diagnostic replay')
    if r['plan_sha256'] != audit.digest(audit.PLAN):
        raise ValueError('Diagnostic plan binding differs')
    prior = audit.read(audit.PRIOR)
    guard = audit.primary.guard(prior['files_sha256'])
    x, y, types = audit.primary.inputs('development')
    original = {name: np.load(audit.ROOT/info['score_path'], allow_pickle=False) for name, info in p['models'].items()}
    a, b = [original[name] >= p['models'][name]['cut'] for name in ('old', 'new')]
    positive, normal = y == 1, y == 0
    selected = np.sort(np.union1d(np.flatnonzero(positive), np.flatnonzero(normal & (a | b))))
    masks = {'tp_lost': positive & a & ~b, 'tp_new': positive & ~a & b,
             'tp_retained': positive & a & b, 'tp_missed_both': positive & ~a & ~b,
             'fp_removed': normal & a & ~b, 'fp_new': normal & ~a & b, 'fp_retained': normal & a & b}
    for suffix in ('lost', 'new', 'retained', 'missed_both'):
        masks['type3_'+suffix] = masks['tp_'+suffix] & (types.astype(str) == '3.0')
    masks = {key: value[selected] for key, value in masks.items()}
    count = {key: int(value.sum()) for key, value in masks.items()}
    compare(r['exchange'], count)
    if (len(y) != 385429 or int(y.sum()) != 1034 or len(selected) != 1110
            or count['tp_lost'] != 104 or count['tp_new'] != 28
            or count['fp_removed'] != 22 or count['fp_new'] != 14 or count['fp_retained'] != 40):
        raise ValueError('Prior declared loss/population differs')
    compare({key: r[key] for key in ('rows', 'positives', 'selected_rows', 'selected_normal_union')},
            dict(rows=len(y), positives=int(y.sum()), selected_rows=len(selected), selected_normal_union=76))
    expected_types = {kind: {key: int((value & (types[selected].astype(str) == kind)).sum())
                            for key, value in masks.items() if key.startswith('tp_')}
                      for kind in sorted(set(types[positive].astype(str)))}
    compare(r['type_exchange'], expected_types)
    outputs = {}
    for name, info in r['outputs'].items():
        path = audit.ROOT/info['path']
        if audit.digest(path) != info['sha256']:
            raise ValueError('Native cache hash differs')
        outputs[name] = np.load(path, allow_pickle=False)
        if list(outputs[name].shape) != info['shape'] or str(outputs[name].dtype) != info['dtype']:
            raise ValueError('Native cache shape/dtype differs')
    for name, expected in {'indices': selected, 'x': x[selected], 'y': y[selected], 'types': types[selected]}.items():
        actual = outputs[name]
        if not (np.array_equal(actual, expected, equal_nan=True) if actual.dtype.kind == 'f' else np.array_equal(actual, expected)):
            raise ValueError('Selected source pairing differs')
    flat = [i for columns in p['feature_groups'].values() for i in columns]
    if sorted(flat) != list(range(142)):
        raise ValueError('Feature partition differs')
    matrix = xgb.DMatrix(outputs['x'], feature_types=['c' if i in (2, 3) else 'q' for i in range(142)], enable_categorical=True, nthread=8)
    native = {}
    for name, info in p['models'].items():
        if audit.stopped():
            raise RuntimeError('STOP between independent model replays')
        model = xgb.Booster(params={'nthread': 8}); model.load_model(audit.ROOT/info['artifact_path'])
        for key, options in (('contrib', {'pred_contribs': True, 'approx_contribs': False}),
                             ('margin', {'output_margin': True}), ('probability', {}), ('leaf', {'pred_leaf': True})):
            if not np.array_equal(model.predict(matrix, **options), outputs[name+'-'+key]):
                raise ValueError('Independent native replay differs')
        c, m, probability = [outputs[name+'-'+key] for key in ('contrib', 'margin', 'probability')]
        reconstructed = np.sum(c.astype(float), axis=1)
        sigmoid = 1/(1+np.exp(-m.astype(float)))
        tol = p['numeric_tolerance']
        for expected, observed, atol, rtol in ((m, reconstructed, tol['margin_atol'], tol['margin_rtol']),
                (probability, sigmoid, tol['probability_atol'], tol['probability_rtol']),
                (original[name][selected], probability, tol['probability_atol'], tol['probability_rtol'])):
            if not np.allclose(expected, observed, atol=atol, rtol=rtol):
                raise ValueError('Independent numerical reconstruction differs')
        native[name] = {'max_contrib_margin_error': float(abs(reconstructed-m).max()),
                        'max_probability_saved_error': float(abs(original[name][selected]-probability).max())}
        # Independently rebuild native leaf values and ancestor paths by DFS.
        leaf_sum = np.zeros(len(selected)); frequency = Counter(); all_tree = []
        for t, raw in enumerate(model.get_dump(dump_format='json', with_stats=True)):
            stack = [(json.loads(raw), [])]; mapping = {}
            while stack:
                node, ancestry = stack.pop()
                if 'leaf' in node:
                    mapping[node['nodeid']] = (node['leaf'], ancestry)
                else:
                    for child in node['children']:
                        split = {key: node[key] for key in ('nodeid', 'split', 'split_condition', 'yes', 'no', 'missing')}
                        stack.append((child, ancestry+[{**split, 'child': child['nodeid']}]))
            ids = outputs[name+'-leaf'][:, t].astype(int)
            values = np.asarray([mapping[int(i)][0] for i in ids]); leaf_sum += values
            lost, retained = masks['type3_lost'], masks['type3_retained']
            rows = []
            for leaf, n in sorted(Counter(ids[lost]).items()):
                value, path = mapping[int(leaf)]
                for split in path:
                    frequency[split['split']] += n
                rows.append(dict(leaf=int(leaf), lost_rows=int(n), value=float(value), path=path))
            all_tree.append(dict(tree=t, lost_leaf_value=distribution(values[lost]),
                                 retained_leaf_value=distribution(values[retained]),
                                 lost_minus_retained=float(values[lost].mean()-values[retained].mean()) if lost.any() and retained.any() else None,
                                 lost_leaf_paths=rows))
        order = sorted(range(800), key=lambda i: (-abs(all_tree[i]['lost_minus_retained'] or 0), i))
        expected = r['leaves'][name]
        compare(expected['largest_absolute_lost_retained_tree_contrasts'], [all_tree[i] for i in order[:10]])
        compare(expected['all800_tree_contrasts'], [{k:v for k,v in item.items() if k != 'lost_leaf_paths'} for item in all_tree])
        compare(expected['lost_path_feature_occurrences'], dict(frequency))
        cfg = json.loads(model.save_config())['learner']['learner_model_param']
        base = float(json.loads(cfg['base_score'])[0]); intercept = math.log(base/(1-base))
        if not np.allclose(leaf_sum+intercept, m, atol=tol['margin_atol'], rtol=tol['margin_rtol']):
            raise ValueError('Independent initial intercept/leaf sum differs')
        compare(expected['base_probability'], base); compare(expected['initial_margin'], intercept)
        compare(expected['leaf_margin_max_error'], float(abs(leaf_sum+intercept-m).max()))
    delta = outputs['new-contrib'][:, :142].astype(float)-outputs['old-contrib'][:, :142]
    for name, mask in masks.items():
        recorded = r['features']['cohorts'][name]
        compare(recorded['rows'], int(mask.sum()))
        for model in ('old', 'new'):
            margin = outputs[model+'-margin'][mask]
            cut = p['models'][model]['cut']; cut_margin = math.log(cut/(1-cut))
            compare(recorded[model+'_margin'], distribution(margin))
            compare(recorded[model+'_headroom'], distribution(margin-cut_margin))
            compare(recorded['shap_bias_'+model], distribution(outputs[model+'-contrib'][mask, -1]))
        for i, row in enumerate(recorded['all_features']):
            compare(row['index'], i); compare(row['name'], p['feature_names'][i])
            for key, values in [('values', outputs['x'][:, i]), ('old_contrib', outputs['old-contrib'][:, i]),
                                ('new_contrib', outputs['new-contrib'][:, i]), ('delta', delta[:, i])]:
                compare(row[key], distribution(values[mask]))
        ordered = sorted(recorded['all_features'], key=lambda row: (-abs(row['delta']['mean'] or 0), row['index']))
        compare(recorded['contribution_delta_rank'], [row['name'] for row in ordered])
        for group, columns in p['feature_groups'].items():
            compare(recorded['group_delta'][group], distribution(delta[mask][:, columns].sum(axis=1)))
        compare(recorded['no_sender_history'], int(np.count_nonzero(outputs['x'][mask, 23] == 0)))
        compare(recorded['new_pair'], int(np.count_nonzero(outputs['x'][mask, 29] == 0)))
    for other, rows in r['features']['lost_type3_contrasts_all142'].items():
        left, right = masks['type3_lost'], masks[other]
        for i, row in enumerate(rows):
            compare(row['name'], p['feature_names'][i])
            compare(row['value_effect'], standardized(outputs['x'][left, i], outputs['x'][right, i]))
            compare(row['contribution_delta_effect'], standardized(delta[left, i], delta[right, i]))
    shift_cut = math.log(p['models']['new']['cut']/(1-p['models']['new']['cut']))-math.log(p['models']['old']['cut']/(1-p['models']['old']['cut']))
    bias = outputs['new-contrib'][:, -1].astype(float)-outputs['old-contrib'][:, -1]-shift_cut
    headroom = outputs['new-margin'].astype(float)-outputs['old-margin']-shift_cut
    compare(r['features']['cut_logit_difference'], shift_cut)
    compare(r['features']['bias_minus_cut_shift'], distribution(bias))
    compare(r['features']['lost_type3_headroom_delta'], distribution(headroom[masks['type3_lost']]))
    compare(r['features']['headroom_decomposition_max_error'], float(abs(bias+delta.sum(axis=1)-headroom).max()))
    if r['new_models_fit'] != 0 or r['research_fits_total'] != 68 or r['runtime_model_changed'] or r['operational_release_ready']:
        raise ValueError('No-fit/no-promotion boundaries differ')
    value = {'stage': '27-47_independent_verification_complete', 'plan_sha256': audit.digest(audit.PLAN),
             'report_sha256': audit.digest(audit.REPORT), 'guard': guard, 'selected_rows': len(selected),
             'exchange': count, 'all142_cohort_statistics_verified': True, 'all800_native_leaf_contrasts_verified': True,
             'source_reconstruction_reused': True, 'new_sql_reconstruction': False,
             'native_replay': native, 'new_models_fit': 0, 'research_fits_total': 68,
             'seconds': round(time.monotonic()-start, 3)}
    audit.write(REPORT, value); audit.emit(**value)


if __name__ == '__main__':
    verify()
