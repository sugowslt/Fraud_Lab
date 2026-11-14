"""27-47: frozen-model failure diagnostics only; no fitting or policy selection."""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter

import numpy as np
import xgboost as xgb

import bank_xgb_primary_weighted as previous

ROOT = previous.ROOT
PLAN = ROOT / 'reports/bank_xgb_weighted_loss_protocol.json'
REPORT = ROOT / 'reports/bank_xgb_weighted_loss_audit.json'
CACHE = ROOT / 'data/.bank-xgb-weighted-loss-cache'
PRIOR = ROOT / 'data/work-state/stage27-xgb-primary-weighted-progress-20261011.json'
PAUSE = ROOT / 'data/work-state/stage27-xgb-weighted-loss-pause.json'
DESIGN = ROOT / 'data/work-state/stage27-xgb-primary-weighted-loss-audit-next-20261011.md'
read, write, digest, emit = previous.read, previous.write, previous.digest, previous.emit
primary = previous.rolling.primary
NAMES = tuple(primary.NAMES)
TOL = {'margin_atol': 1e-4, 'margin_rtol': 1e-5,
       'probability_atol': 1e-7, 'probability_rtol': 2e-6}


def stopped():
    own = read(PAUSE)['stop'] if PAUSE.exists() else False
    if not isinstance(own, bool):
        raise ValueError('Diagnostic pause must be boolean')
    return primary.stopped() or own


def groups():
    # Disjoint provenance-based groups, not claims about causal mechanisms.
    result = {'current_amount': [0], 'current_transaction': list(range(1, 6)),
              'prior_amount': [*range(9, 15), *range(24, 28), *range(88, 92)],
              'prior_recipient_pair': [15, 16, 17, 22, 28, 29, 30, 35, 87, 97, 98, 101],
              'peer_prior_bucket': list(range(36, 66)),
              'closed_3h_window': [*range(66, 86), *range(102, 114)],
              'earlier_window_distribution': list(range(114, 142))}
    used = {i for values in result.values() for i in values}
    result['prior_activity_time_channel'] = [i for i in range(142) if i not in used]
    flat = [i for values in result.values() for i in values]
    if len(flat) != 142 or sorted(flat) != list(range(142)):
        raise ValueError('Feature groups must partition all142 columns')
    return result


def cases(y, kinds, old, new):
    y = np.asarray(y)
    old, new = np.asarray(old, bool), np.asarray(new, bool)
    if y.ndim != 1 or old.shape != y.shape or new.shape != y.shape or len(kinds) != len(y):
        raise ValueError('Case arrays must align')
    if not np.isin(y, [0, 1]).all():
        raise ValueError('Case labels must be binary')
    pos, normal = y == 1, y == 0
    masks = {'tp_lost': pos & old & ~new, 'tp_new': pos & ~old & new,
             'tp_retained': pos & old & new, 'tp_missed_both': pos & ~old & ~new,
             'fp_removed': normal & old & ~new, 'fp_new': normal & ~old & new,
             'fp_retained': normal & old & new}
    types = np.asarray(kinds).astype(str)
    for outcome in ('lost', 'new', 'retained', 'missed_both'):
        masks[f'type3_{outcome}'] = masks[f'tp_{outcome}'] & (types == '3.0')
    index = np.flatnonzero(pos | (normal & (old | new)))
    return index, {name: mask[index] for name, mask in masks.items()}


def stats(values):
    values = np.asarray(values, dtype=np.float64).ravel()
    finite = values[np.isfinite(values)]
    result = {'rows': len(values), 'finite': len(finite),
              'nonfinite': int(len(values)-len(finite)), 'zero': int((finite == 0).sum())}
    result['zero_fraction_finite'] = float((finite == 0).mean()) if len(finite) else None
    result.update(mean=float(finite.mean()) if len(finite) else None,
                  std=float(finite.std()) if len(finite) else None,
                  min=float(finite.min()) if len(finite) else None,
                  max=float(finite.max()) if len(finite) else None,
                  quantiles=np.quantile(finite, [.05, .25, .5, .75, .95]).tolist() if len(finite) else None)
    return result


def effect(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if not len(a) or not len(b):
        return {'smd': None, 'reason': 'empty_finite_comparison'}
    delta = float(a.mean()-b.mean())
    scale = math.sqrt(float((a.var()+b.var())/2))
    return {'mean_difference': delta, 'smd': delta/scale if scale else None,
            'reason': 'defined' if scale else 'zero_variance'}


def logit(p):
    if not 0 < p < 1:
        raise ValueError('Cut must be strictly inside(0,1)')
    return math.log(p/(1-p))


def numerical(contrib, margin, probability, saved, tol=TOL):
    if contrib.shape != (len(margin), 143) or probability.shape != margin.shape or saved.shape != margin.shape:
        raise ValueError('Native contribution/prediction shapes differ')
    total = contrib.astype(np.float64).sum(axis=1)
    sigmoid = 1/(1+np.exp(-margin.astype(np.float64)))
    if not all(np.isfinite(a).all() for a in (contrib, margin, probability, saved)):
        raise ValueError('Nonfinite native outputs')
    checks = {'contrib_sum_margin': bool(np.allclose(total, margin, atol=tol['margin_atol'], rtol=tol['margin_rtol'])),
              'sigmoid_probability': bool(np.allclose(sigmoid, probability, atol=tol['probability_atol'], rtol=tol['probability_rtol'])),
              'probability_saved': bool(np.allclose(probability, saved, atol=tol['probability_atol'], rtol=tol['probability_rtol']))}
    if not all(checks.values()):
        raise ValueError(f'Frozen native numerical check failed: {checks}')
    return {**checks, 'max_contrib_margin_error': float(abs(total-margin).max(initial=0)),
            'max_sigmoid_probability_error': float(abs(sigmoid-probability).max(initial=0)),
            'max_probability_saved_error': float(abs(probability-saved).max(initial=0))}


def feature_report(x, old, new, margin_old, margin_new, cohorts, plan):
    delta = new[:, :142].astype(float)-old[:, :142]
    summary = {}
    for name, mask in cohorts.items():
        summary[name] = {'rows': int(mask.sum()),
                         'old_margin': stats(margin_old[mask]), 'new_margin': stats(margin_new[mask]),
                         'old_headroom': stats(margin_old[mask]-logit(plan['models']['old']['cut'])),
                         'new_headroom': stats(margin_new[mask]-logit(plan['models']['new']['cut'])),
                         'shap_bias_old': stats(old[mask, -1]), 'shap_bias_new': stats(new[mask, -1]),
                         'group_delta': {group: stats(delta[mask][:, cols].sum(axis=1))
                                         for group, cols in plan['feature_groups'].items()},
                         'no_sender_history': int((x[mask, NAMES.index('sender_all_count_log')] == 0).sum()),
                         'new_pair': int((x[mask, NAMES.index('recipient_all_count_log')] == 0).sum()),
                         'all_features': []}
        for i, feature in enumerate(NAMES):
            summary[name]['all_features'].append({'index': i, 'name': feature, 'values': stats(x[mask, i]),
                                                 'old_contrib': stats(old[mask, i]),
                                                 'new_contrib': stats(new[mask, i]), 'delta': stats(delta[mask, i])})
        summary[name]['contribution_delta_rank'] = [row['name'] for row in sorted(
            summary[name]['all_features'], key=lambda row: (-abs(row['delta']['mean'] or 0), row['index']))]
    contrasts = {}
    for other in ('type3_retained', 'type3_new', 'type3_missed_both', 'fp_new', 'fp_retained', 'fp_removed'):
        lost, reference = cohorts['type3_lost'], cohorts[other]
        contrasts[other] = [{'name': feature, 'value_effect': effect(x[lost, i], x[reference, i]),
                             'contribution_delta_effect': effect(delta[lost, i], delta[reference, i])}
                            for i, feature in enumerate(NAMES)]
    shift = (new[:, -1].astype(float)-old[:, -1])-(logit(plan['models']['new']['cut'])-logit(plan['models']['old']['cut']))
    headroom_delta = margin_new.astype(float)-margin_old-(logit(plan['models']['new']['cut'])-logit(plan['models']['old']['cut']))
    reconstructed = shift+delta.sum(axis=1)
    if not np.allclose(reconstructed, headroom_delta, atol=2*TOL['margin_atol'], rtol=2*TOL['margin_rtol']):
        raise ValueError('Headroom decomposition mismatch')
    return {'cohorts': summary, 'lost_type3_contrasts_all142': contrasts,
            'cut_logit_difference': logit(plan['models']['new']['cut'])-logit(plan['models']['old']['cut']),
            'bias_minus_cut_shift': stats(shift),
            'lost_type3_headroom_delta': stats(headroom_delta[cohorts['type3_lost']]),
            'headroom_decomposition_max_error': float(abs(reconstructed-headroom_delta).max(initial=0))}


def leaf_paths(node, path=()):
    if 'leaf' in node:
        return {int(node['nodeid']): {'value': float(node['leaf']), 'path': list(path)}}
    result = {}
    for child in node['children']:
        item = {k: node[k] for k in ('nodeid', 'split', 'split_condition', 'yes', 'no', 'missing')}
        item['child'] = child['nodeid']
        result.update(leaf_paths(child, (*path, item)))
    return result


def leaf_report(model, leaves, margin, x, cohorts):
    trees = [json.loads(t) for t in model.get_dump(dump_format='json', with_stats=True)]
    if leaves.shape != (len(x), 800):
        raise ValueError('Expected selected-row800 native leaf IDs')
    contribution = np.zeros(len(x), dtype=np.float64)
    detail, frequency = [], Counter()
    for t, tree in enumerate(trees):
        paths = leaf_paths(tree)
        column = leaves[:, t].astype(int)
        if not set(column) <= paths.keys():
            raise ValueError('Native leaf not present in model dump')
        values = np.array([paths[int(leaf)]['value'] for leaf in column])
        contribution += values
        lost, retained = cohorts['type3_lost'], cohorts['type3_retained']
        rows = []
        for leaf, count in sorted(Counter(column[lost]).items()):
            entry = paths[int(leaf)]
            for split in entry['path']:
                frequency[split['split']] += count
            rows.append({'leaf': int(leaf), 'lost_rows': int(count), **entry})
        difference = float(values[lost].mean()-values[retained].mean()) if lost.any() and retained.any() else None
        detail.append({'tree': t, 'lost_leaf_value': stats(values[lost]),
                       'retained_leaf_value': stats(values[retained]), 'lost_minus_retained': difference,
                       'lost_leaf_paths': rows})
    cfg = json.loads(model.save_config())['learner']
    base_probability = float(json.loads(cfg['learner_model_param']['base_score'])[0])
    error = float(abs(contribution+logit(base_probability)-margin).max(initial=0))
    if not np.allclose(contribution+logit(base_probability), margin, atol=TOL['margin_atol'], rtol=TOL['margin_rtol']):
        raise ValueError('Leaf sums plus initial intercept differ from native margin')
    order = sorted(range(800), key=lambda i: (-(abs(detail[i]['lost_minus_retained'] or 0)), i))
    return {'base_probability': base_probability, 'initial_margin': logit(base_probability),
            'leaf_margin_max_error': error,
            'lost_path_feature_occurrences': dict(frequency),
            'all800_tree_contrasts': [{k: v for k, v in item.items() if k != 'lost_leaf_paths'} for item in detail],
            'largest_absolute_lost_retained_tree_contrasts': [detail[i] for i in order[:10]],
            'categorical_path_note': 'Record native child/yes/no/missing and raw category set; no guessed category meanings. Trees are not structurally aligned between models.'}


def prepare():
    if stopped():
        raise RuntimeError('STOP before diagnostic freeze')
    if PLAN.exists():
        specification()
        emit(stage='diagnostic_contract_reused', new_models_fit=0)
        return
    guard = read(PRIOR)
    primary.guard(guard['files_sha256'])
    oldplan, source = read(previous.PLAN), read(previous.REPORT)
    models = {'old': {**oldplan['reuse_full_model'], 'cut': source['references']['depth6_800']['diagnostic']['policy']['threshold']},
              'new': {**source['artifact'], 'score_path': source['score_path'],
                      'score_sha256': source['score_sha256'], 'cut': source['development_p90_diagnostic']['policy']['threshold']}}
    files = dict(guard['files_sha256'])
    for path in (PRIOR, DESIGN, ROOT/'scripts/audit_bank_xgb_weighted_loss.py',
                 ROOT/'scripts/verify_bank_xgb_weighted_loss.py', ROOT/'tests/test_bank_xgb_weighted_loss.py'):
        files[path.relative_to(ROOT).as_posix()] = digest(path)
    definitions = ['bank_context_features', 'bank_context_v2', 'bank_window_features',
                   'bank_context_v3_features', 'bank_window_history_features']
    for info in models.values():
        for kind in ('artifact', 'score'):
            path, expected = info[kind+'_path'], info[kind+'_sha256']
            if digest(ROOT/path) != expected:
                raise ValueError('Source native artifact/score hash differs')
            files[path] = expected
    for name in definitions:
        path = ROOT/f'scripts/{name}.py'
        files[path.relative_to(ROOT).as_posix()] = digest(path)
    CACHE.mkdir(exist_ok=True)
    write(PLAN, {'stage': '27-47_no_fit_diagnostic_frozen', 'files_sha256': files,
                 'models': models, 'feature_names': list(NAMES), 'feature_groups': groups(),
                 'feature_definition_files': [f'scripts/{name}.py' for name in definitions],
                 'final_preprocessor': oldplan['final_preprocessor'], 'numeric_tolerance': TOL,
                 'selection': 'All positives plus all normal rows alerted by either fixed development P90 policy; ascending immutable array row index, deduplicated.',
                 'statistics': 'All142 columns; finite n/zero/mean/population std/min/max/q05,25,50,75,95. SMD=(meanA-meanB)/sqrt((varA+varB)/2); undefined if empty or zero variance. Categorical codes are nominal; numeric code SMD is diagnostic only, not ordinal meaning.',
                 'leaf_rule': 'Every selected row native pred_leaf; all800 tree contrasts lost vs retained type3; show10 largest absolute contrasts per model, with every occupied lost-case leaf/path. No cross-model structural tree alignment or causal interpretation.',
                 'cohort_rule': 'All positive outcome cells; type3 four outcome cells; three union-normal alert cells; losttype3 comparisons with all other type3 and normal cells.',
                 'expected_population': {'development_rows': 385429, 'positives': 1034},
                 'prior_source_proof': {'path': 'reports/bank_xgb_primary_weighted_verification.json',
                                        'sha256': digest(ROOT/'reports/bank_xgb_primary_weighted_verification.json'),
                                        'source_rows': 785769, 'new_sql_reconstruction': False},
                 'new_models_fit': 0, 'research_fits_total': 68, 'runtime_model_changed': False,
                 'operational_release_ready': False,
                 'interpretation': 'Seen synthetic development labels; diagnostic of two completed models, not causal evidence or independent generalization validation. Do not select new cut/round/label or adopt runtime policy.'})
    emit(stage='diagnostic_contract_frozen', signed_files=len(files), new_models_fit=0)


def specification():
    plan = read(PLAN)
    primary.guard(plan['files_sha256'])
    for info in plan['models'].values():
        primary.guard({info[kind+'_path']: info[kind+'_sha256'] for kind in ('artifact', 'score')})
    if (plan['feature_names'] != list(NAMES) or plan['feature_groups'] != groups()
            or plan['numeric_tolerance'] != TOL or plan['new_models_fit'] != 0
            or plan['research_fits_total'] != 68):
        raise ValueError('Frozen no-fit protocol changed')
    return plan


def audit():
    plan = specification()
    if REPORT.exists():
        if read(REPORT)['plan_sha256'] != digest(PLAN):
            raise ValueError('Preserve report: diagnostic protocol changed')
        emit(stage='completed_diagnostic_not_repeated', new_models_fit=0)
        return
    if stopped():
        raise RuntimeError('STOP before selected-row audit')
    start = time.monotonic()
    x, y, kinds = primary.inputs('development')
    scores = {name: np.load(ROOT/info['score_path'], allow_pickle=False) for name, info in plan['models'].items()}
    flags = {name: value >= plan['models'][name]['cut'] for name, value in scores.items()}
    index, cohorts = cases(y, kinds, flags['old'], flags['new'])
    selected = np.asarray(x[index], np.float32)
    arrays = {'indices': index, 'x': selected, 'y': np.asarray(y[index]), 'types': np.asarray(kinds[index])}
    native, leaves = {}, {}
    matrix = xgb.DMatrix(selected, feature_types=['c' if i in (2, 3) else 'q' for i in range(142)], enable_categorical=True, nthread=8)
    for name, info in plan['models'].items():
        if stopped():
            raise RuntimeError('STOP between diagnostic models; saved native outputs retained')
        model = xgb.Booster(params={'nthread': 8}); model.load_model(ROOT/info['artifact_path'])
        values = {'contrib': model.predict(matrix, pred_contribs=True, approx_contribs=False),
                  'margin': model.predict(matrix, output_margin=True), 'probability': model.predict(matrix),
                  'leaf': model.predict(matrix, pred_leaf=True)}
        check = numerical(values['contrib'], values['margin'], values['probability'], scores[name][index])
        leaves[name] = leaf_report(model, values['leaf'], values['margin'], selected, cohorts)
        native[name] = check
        arrays.update({f'{name}-{key}': value for key, value in values.items()})
        emit(stage='selected_native_complete', model=name, rows=len(index), numerical=check, new_models_fit=0)
    output = {}
    for name, value in arrays.items():
        path = CACHE/f'{name}.npy'; primary.save_array(path, value)
        output[name] = {'path': path.relative_to(ROOT).as_posix(), 'sha256': digest(path),
                        'shape': list(value.shape), 'dtype': str(value.dtype)}
    features = feature_report(selected, arrays['old-contrib'], arrays['new-contrib'],
                              arrays['old-margin'], arrays['new-margin'], cohorts, plan)
    exchange = {name: int(mask.sum()) for name, mask in cohorts.items()}
    per_type = {kind: {name: int((mask & (kinds[index].astype(str) == kind)).sum())
                            for name, mask in cohorts.items() if name.startswith('tp_')}
                for kind in sorted(set(kinds[np.asarray(y) == 1].astype(str)))}
    write(REPORT, {'stage': '27-47_completed_no_fit_failure_audit', 'plan_sha256': digest(PLAN),
                   'rows': len(y), 'selected_rows': len(index), 'positives': int(y.sum()),
                   'selected_normal_union': int((y[index] == 0).sum()), 'exchange': exchange, 'type_exchange': per_type,
                   'outputs': output, 'native_checks': native, 'features': features, 'leaves': leaves,
                   'seconds': round(time.monotonic()-start, 3), 'new_models_fit': 0, 'research_fits_total': 68,
                   'runtime_model_changed': False, 'operational_release_ready': False,
                   'evaluation_limit': plan['interpretation']})
    emit(stage='diagnostic_complete', selected_rows=len(index), exchange=exchange,
         seconds=read(REPORT)['seconds'], new_models_fit=0)


if __name__ == '__main__':
    command = argparse.ArgumentParser(); command.add_argument('action', choices=['prepare', 'audit'])
    {'prepare': prepare, 'audit': audit}[command.parse_args().action]()
