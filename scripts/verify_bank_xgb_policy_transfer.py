"""Independent counts, row partitions, raw distributions and ranking bound; no native replay."""
from __future__ import annotations

import math
import time

import numpy as np

import audit_bank_xgb_policy_transfer as experiment

ROOT = experiment.ROOT
REPORT = ROOT/'reports/bank_xgb_policy_transfer_verification.json'


def compare(actual, expected, path='root'):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f'Independent keys differ: {path}')
        for key in expected:
            compare(actual[key], expected[key], f'{path}.{key}')
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f'Independent list differs: {path}')
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            compare(a, b, f'{path}[{i}]')
    elif isinstance(expected, float):
        if actual is None or not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f'Independent number differs: {path}')
    elif actual != expected:
        raise ValueError(f'Independent value differs: {path}')


def counts(y, kinds, flag):
    # Four-cell contingency table, independent of the audit's boolean arithmetic.
    table = np.bincount(2*y.astype(np.int64)+flag.astype(np.int64), minlength=4)
    tn, fp, fn, tp = map(int, table)
    positives, alerts = tp+fn, tp+fp
    types = {k.decode(): {'positives': int((y[kinds == k] == 1).sum()),
                         'detected': int(flag[(kinds == k) & (y == 1)].sum())}
             for k in np.unique(kinds[y == 1])}
    return {'rows': len(y), 'positives': positives, 'alerts': alerts, 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'precision': tp/alerts if alerts else None, 'recall': tp/positives if positives else None,
            'alert_rate': alerts/len(y), 'subtypes': types}


def raw_stats(values):
    values = np.array(values, dtype=np.float64)
    sorted_finite = np.sort(values[np.isfinite(values)])
    n = len(sorted_finite)
    # Linear quantiles reconstructed from sorted order, not the audit helper.
    def quantile(q):
        position = (n-1)*q
        lower, upper = math.floor(position), math.ceil(position)
        return float(sorted_finite[lower]+(sorted_finite[upper]-sorted_finite[lower])*(position-lower))
    # Preserve original finite order for mean/std: exact source, stable tolerance.
    finite = values[np.isfinite(values)]
    mean = float(np.sum(finite, dtype=np.float64)/n) if n else None
    return {'rows': len(values), 'finite': n, 'nan': int(np.count_nonzero(np.isnan(values))),
            'positive_infinity': int(np.count_nonzero(values == np.inf)), 'negative_infinity': int(np.count_nonzero(values == -np.inf)),
            'zero': int(np.count_nonzero(sorted_finite == 0)), 'mean': mean,
            'std': float(np.sqrt(np.sum((finite-mean)**2, dtype=np.float64)/n)) if n else None,
            'min': float(sorted_finite[0]) if n else None, 'max': float(sorted_finite[-1]) if n else None,
            'quantiles': [quantile(q) for q in (.05, .25, .5, .75, .95)] if n else None}


def raw_nominal(values, mapping):
    observed = {raw: int(np.count_nonzero(values == code)) for raw, code in mapping.items()}
    missing = int(np.count_nonzero(np.isnan(values)))
    if sum(observed.values())+missing != len(values) or len(set(mapping.values())) != len(mapping):
        raise ValueError('Unmapped nominal value or ambiguous map')
    return {'rows': len(values), 'missing': missing, 'raw_code_counts': observed}


def distribution(x, maps):
    result = {}
    for i in range(142):
        result[str(i)] = raw_nominal(x[:, i], maps['자금구분' if i == 2 else '매체구분']) if i in (2, 3) else raw_stats(x[:, i])
    return result


def contrasts(a, b):
    result = {}
    for key in a:
        left, right = a[key], b[key]
        if 'raw_code_counts' in left:
            n, m = left['rows']-left['missing'], right['rows']-right['missing']
            delta = {code: left['raw_code_counts'].get(code, 0)/n-right['raw_code_counts'].get(code, 0)/m
                     for code in sorted(left['raw_code_counts'].keys() | right['raw_code_counts'].keys())} if n and m else None
            result[key] = {'raw_frequency_difference': delta, 'total_variation': .5*sum(map(abs, delta.values())) if delta is not None else None}
        else:
            valid = left['finite'] > 0 and right['finite'] > 0
            delta = left['mean']-right['mean'] if valid else None
            variance = .5*(left['std']**2+right['std']**2) if valid else None
            result[key] = {'mean_difference': delta, 'smd': delta/math.sqrt(variance) if variance else None,
                           'reason': 'defined' if variance else ('empty' if variance is None else 'zero_variance')}
    return result


def upper_bound(y, scores, targets):
    # Ascending unique-score histogram and suffix sums instead of sorted prefixes.
    unique, inverse, frequencies = np.unique(scores, return_inverse=True, return_counts=True)
    positive = np.bincount(inverse[y == 1], minlength=len(unique))
    alerts, tp = np.cumsum(frequencies[::-1])[::-1], np.cumsum(positive[::-1])[::-1]
    eligible = (tp/alerts >= targets['precision']) & (alerts/len(y) <= targets['maximum_alert_rate'])
    maximum = int(np.max(np.r_[0, tp[eligible]]))
    required = math.ceil(np.count_nonzero(y == 1)*targets['recall'])
    return {'unique_score_groups': len(unique), 'valid_precision_budget_groups': int(np.count_nonzero(eligible)),
            'maximum_tp': maximum, 'maximum_recall': maximum/int(np.count_nonzero(y == 1)) if np.count_nonzero(y == 1) else None,
            'required_tp': required, 'tp_shortfall': max(0, required-maximum)}


def masks(x, y, kinds):
    return {'all': np.full(len(y), True), 'positive': y == 1, 'type1_positive': (y == 1) & (kinds == b'1.0'),
            'type5_positive': (y == 1) & (kinds == b'5.0'), 'no_history_positive': (y == 1) & (x[:, 23] == 0),
            'new_pair_positive': (y == 1) & (x[:, 29] == 0)}


def reference(current, old):
    compare({k: current[k] for k in ('rows', 'positives', 'precision', 'recall', 'alert_rate')},
            {k: old[k] for k in ('rows', 'positives', 'precision', 'recall', 'alert_rate')})
    compare({k: current[k] for k in ('tp', 'fp', 'fn', 'tn')}, old['confusion'])
    compare(current['alerts'], old['alert_count'])
    compare(current['subtypes'], {k: {'positives': v['positives'], 'detected': v['detected']} for k, v in old['subtypes'].items()})


def verify():
    started = time.perf_counter()
    plan = experiment.specification()
    report = experiment.read(experiment.REPORT)
    if report['protocol_sha256'] != experiment.digest(experiment.PLAN):
        raise ValueError('Audit protocol signature changed')
    experiment.primary.guard(report['artifacts_sha256'])
    blocks, scores = experiment.load(plan)  # Frozen input hashes, not audit statistics.
    pooled = tuple(np.vstack((blocks['november-validation'][i], blocks['december-validation'][i])) if i == 0 else
                   np.r_[blocks['november-validation'][i], blocks['december-validation'][i]] for i in range(3))
    data = {**blocks, 'pooled-past-validation': pooled}
    maps = plan['category_maps']['development']
    distributions = {}
    for name, (x, y, kinds) in data.items():
        if experiment.stopped():
            raise RuntimeError('STOP between independent distributions')
        distributions[name] = {key: distribution(x[mask], maps) for key, mask in masks(x, y, kinds).items()}
        compare(report['distributions'][name], distributions[name], name)
    for key in plan['cohorts']:
        compare(report['future_minus_pooled_past'][key], contrasts(distributions['development'][key], distributions['pooled-past-validation'][key]), key)
    x, y, kinds = blocks['development']
    for w, model in plan['models'].items():
        if experiment.stopped():
            raise RuntimeError('STOP between independent model checks')
        actual, score = report['models'][w], scores[w, 'development']
        code = np.load(ROOT/actual['partition_path'], allow_pickle=False)
        if (code.dtype != np.uint8 or code.shape != y.shape or not np.isin(code, [0, 1, 2]).all()
                or not np.array_equal(code == 2, score >= model['fixed_cut'])
                or not np.array_equal(code >= 1, score >= model['diagnostic_cut'])):
            raise ValueError('Every-row inclusive partition differs')
        compare(actual['partition_shape'], list(code.shape)); compare(actual['partition_dtype'], 'uint8')
        compare(actual['fixed_cut'], model['fixed_cut']); compare(actual['diagnostic_cut'], model['diagnostic_cut'])
        for value, key in enumerate(('below_both', 'between_cuts', 'above_both')):
            subset = code == value
            expected = {'rows': int(np.count_nonzero(subset)), 'positives': int(np.count_nonzero(y[subset] == 1)),
                        'negatives': int(np.count_nonzero(y[subset] == 0)),
                        'positive_types': {k.decode(): int(np.count_nonzero((y[subset] == 1) & (kinds[subset] == k))) for k in np.unique(kinds[subset][y[subset] == 1])},
                        'no_history_positive': int(np.count_nonzero(subset & (y == 1) & (x[:, 23] == 0))),
                        'new_pair_positive': int(np.count_nonzero(subset & (y == 1) & (x[:, 29] == 0))), 'score_stats': raw_stats(score[subset])}
            compare(actual['partitions'][key], expected)
        for policy, flag in (('fixed', code == 2), ('diagnostic', code >= 1)):
            measured = counts(y, kinds, flag)
            compare(actual[policy], measured)
            reference(measured, model['existing_future_results']['frozen_past_cut_evaluation' if policy == 'fixed' else 'development_p90_diagnostic']['diagnostic'])
        for fold, past in model['past'].items():
            _, py, pk = blocks[fold+'-validation']; ps = scores[w, fold+'-validation']
            period = {'pooled_fixed_cut': counts(py, pk, ps >= model['fixed_cut']),
                      'existing_period_cut': counts(py, pk, ps >= past['existing_period_cut']),
                      'positive_score_stats': raw_stats(ps[py == 1]), 'normal_score_stats': raw_stats(ps[py == 0]), 'ap': past['ap']}
            compare(actual['past_periods'][fold], period)
            reference(period['existing_period_cut'], past['reference_metrics'])
        compare(actual['positive_score_stats'], raw_stats(score[y == 1])); compare(actual['normal_score_stats'], raw_stats(score[y == 0]))
        for key, cohort in masks(x, y, kinds).items():
            if key == 'all':
                continue
            for policy, flag in (('fixed', code == 2), ('diagnostic', code >= 1)):
                dist = {}
                for detected, status in ((True, 'detected'), (False, 'missed')):
                    item = actual['contexts'][key][policy][status]
                    ids = np.load(ROOT/item['index_path'], allow_pickle=False)
                    expected = np.where(cohort & (flag == detected))[0]
                    if ids.dtype != np.dtype('<i8') or not np.array_equal(ids, expected) or item['rows'] != len(expected):
                        raise ValueError('Complete original cohort IDs differ')
                    dist[status] = distribution(x[expected], maps)
                    compare(item['distribution'], dist[status])
                compare(actual['context_effects'][f'{key}-{policy}-missed_minus_detected'], contrasts(dist['missed'], dist['detected']))
        _, fy, fk = blocks['full-fit']
        ledger = {}
        for k in np.unique(kinds[y == 1]):
            past_n = int(np.count_nonzero((fy == 1) & (fk == k)))
            n = int(np.count_nonzero((y == 1) & (kinds == k)))
            required = math.ceil(n*plan['targets']['each_observed_type_recall'])
            fixed_n = int(np.count_nonzero((y == 1) & (kinds == k) & (code == 2)))
            diagnostic_n = int(np.count_nonzero((y == 1) & (kinds == k) & (code >= 1)))
            ledger[k.decode()] = {'past_fit_positives': past_n, 'future_positives': n, 'required_tp': required,
                                  'fixed_tp': fixed_n, 'diagnostic_tp': diagnostic_n, 'fixed_shortfall': max(0, required-fixed_n),
                                  'diagnostic_shortfall': max(0, required-diagnostic_n),
                                  'past_positive_share': past_n/int(np.count_nonzero(fy == 1)), 'future_positive_share': n/int(np.count_nonzero(y == 1))}
        compare(actual['subtype_support'], ledger)
        compare(actual['ranking_bound'], upper_bound(y, score, plan['targets']))
    for key, expected in {'new_research_fits': 0, 'research_fits_total': 74, 'new_native_replays': 0,
                          'runtime_model_changed': False, 'goal_met': False, 'operational_release_ready': False}.items():
        compare(report[key], expected)
    experiment.primary.guard(plan['files_sha256']); experiment.primary.guard(report['artifacts_sha256'])
    result = {'stage': '27-49_independent_saved_score_diagnostic_verified', 'protocol_sha256': experiment.digest(experiment.PLAN),
              'audit_sha256': experiment.digest(experiment.REPORT), 'all_original_future_rows': len(y),
              'all142_features_all_declared_cohorts_verified': True, 'all_cohort_ids_and_nominal_maps_verified': True,
              'both_past_periods_existing_cuts_verified': True, 'both_observed_ranking_bounds_verified': True,
              'new_research_fits': 0, 'new_native_replays': 0, 'runtime_model_changed': False,
              'source_row_proof': 'Reuse signed27-48 original pairing/native verification; current feature, label, type and score hashes match. No source reconstruction or native replay.',
              'seconds': round(time.perf_counter()-started, 3)}
    experiment.write(REPORT, result); experiment.emit(**result)


if __name__ == '__main__':
    verify()
