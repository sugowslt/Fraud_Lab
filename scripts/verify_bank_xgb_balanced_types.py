"""Independent inverse-frequency weights, ascending histograms and new native fit audit."""
from __future__ import annotations

import hashlib
import json
import math
import time

import numpy as np
import xgboost as xgb
from threadpoolctl import threadpool_limits

import bank_xgb_balanced_types as experiment
import verify_bank_xgb_primary_weighted as source_audit
import verify_bank_xgb_primary_temporal as metrics
import verify_bank_xgb_primary_depth_control as goals
from verify_bank_xgb_type3_weighted import config_check
from select_bank_mechanism_policy import array_digest

ROOT = experiment.ROOT
REPORT = ROOT/'reports/bank_xgb_balanced_types_verification.json'


def independent_weights(y, kinds, power):
    if power not in (.5, 1.) or y.ndim != 1 or kinds.shape != y.shape or not np.isin(y, [0, 1]).all() or not 0 < y.sum() < len(y):
        raise ValueError('Independent fit-only balance contract differs')
    counts = {code: int(np.count_nonzero(kinds[y == 1] == code)) for code in np.unique(kinds[y == 1])}
    # The common(P/K)**p factor cancels during mass normalization.
    raw = {code: (1/math.sqrt(n) if power == .5 else 1/n) for code, n in counts.items()}
    normalizer = np.count_nonzero(y == 1)/sum(counts[k]*raw[k] for k in counts)
    result = np.ones(len(y), np.float32)
    for code in counts:
        result[(y == 1) & (kinds == code)] = raw[code]*normalizer
    return result


def independent_search(y, kinds, score, period, targets):
    unique, index = np.unique(score, return_inverse=True)
    n = len(unique)
    def histogram(mask):
        return np.cumsum(np.bincount(index[mask], minlength=n)[::-1], dtype=np.int64)
    threshold = unique[::-1]
    grid = {'threshold': threshold, 'period_alerts': [], 'period_tp': [], 'period_rows': [], 'period_positives': [],
            'type_period': [], 'type_code': [], 'type_positives': [], 'type_tp': []}
    feasible, rmin, tmin = np.ones(n, bool), np.ones(n), np.ones(n)
    for pid in (0, 1):
        cohort = period == pid
        rows, positives = int(cohort.sum()), int(((y == 1) & cohort).sum())
        if not positives: raise ValueError('Observed positives required in each independent period')
        alerts, detected = histogram(cohort), histogram(cohort & (y == 1))
        precision = np.divide(detected, alerts, out=np.zeros(n), where=alerts != 0)
        feasible &= (alerts != 0) & (precision >= targets['precision']) & (alerts/rows <= targets['maximum_alert_rate'])
        rmin = np.minimum(rmin, detected/positives)
        grid['period_alerts'].append(alerts); grid['period_tp'].append(detected)
        grid['period_rows'].append(rows); grid['period_positives'].append(positives)
        for code in np.unique(kinds[cohort & (y == 1)]):
            subset = cohort & (y == 1) & (kinds == code)
            count, tp = int(subset.sum()), histogram(subset)
            tmin = np.minimum(tmin, tp/count)
            grid['type_period'].append(pid); grid['type_code'].append(code); grid['type_positives'].append(count); grid['type_tp'].append(tp)
    grid = {key: np.asarray(v) for key, v in grid.items()}
    grid.update(feasible=feasible, minimum_period_recall=rmin, minimum_period_type_recall=tmin)
    feasible_ids = np.where(feasible)[0]
    if not len(feasible_ids):
        return {'distinct_thresholds': n, 'feasible_thresholds': 0, 'threshold': None,
                'minimum_period_type_recall': None, 'minimum_period_recall': None}, grid
    total = grid['period_alerts'].sum(axis=0)
    order = np.lexsort((-threshold[feasible_ids], total[feasible_ids], -rmin[feasible_ids], -tmin[feasible_ids]))
    chosen = feasible_ids[order[0]]
    return {'distinct_thresholds': n, 'feasible_thresholds': len(feasible_ids), 'threshold': float(threshold[chosen]),
            'minimum_period_type_recall': float(tmin[chosen]), 'minimum_period_recall': float(rmin[chosen])}, grid


def independent_choice(candidates):
    if set(candidates) != {'p05', 'p1'}: raise ValueError('Independent power grid differs')
    feasible = [(v['search']['minimum_period_type_recall'], v['search']['minimum_period_recall'], v['ap'],
                 -(.5 if key == 'p05' else 1.), key) for key, v in candidates.items() if v['search']['threshold'] is not None]
    return sorted(feasible, reverse=True)[0][-1] if feasible else None


def verify_fit(path, plan, data, key, selection_sha256=None):
    r = experiment.read(path); x, y, kinds = data; sig = r['signature']; power = plan['powers'][key]
    if (sig['plan_sha256'] != experiment.digest(experiment.PLAN) or sig['power_key'] != key or sig['power'] != power
            or sig['rounds'] != 800 or sig['selection_sha256'] != selection_sha256 or r['completed_rounds'] != 800
            or r['new_research_fits'] != 1 or not r['fit_started'] or r['fit_sample_rate'] != 1.
            or not r['serialized_predictions_verified'] or sig['block'] == 'development'):
        raise ValueError('Independent all-past fit and selection signature differs')
    population = plan['populations'][sig['block']]
    if (sig['population'] != population or x.shape != (population['rows'], 142)
            or array_digest(x) != population['feature_sha256'] or array_digest(y, kinds) != population['target_sha256']):
        raise ValueError('Independent original fit binding differs')
    weights = np.load(ROOT/r['weights_path'], allow_pickle=False)
    tol = plan['numeric_contract']
    expected = independent_weights(y, kinds, power)
    if (weights.dtype != np.float32 or weights.shape != y.shape or not np.isfinite(weights).all() or not (weights > 0).all()
            or not np.allclose(weights, expected, rtol=tol['native_weight_rtol'], atol=tol['native_weight_atol'])
            or not np.all(weights[y == 0] == 1) or experiment.digest(ROOT/r['weights_path']) != sig['weights_sha256']
            or array_digest(weights) != plan['fit_weights'][sig['block']][key]['array_sha256']
            or not np.isclose(weights[y == 1].sum(dtype=np.float64), int(y.sum()), rtol=tol['positive_mass_rtol'], atol=tol['positive_mass_atol'])):
        raise ValueError('Independent fit-only inverse-frequency/native mass differs')
    if r['weight_ledger'] != plan['fit_weights'][sig['block']][key]['types']:
        raise ValueError('Native fit weight ledger differs')
    for kind in ('artifact', 'native_config'):
        if experiment.digest(ROOT/r[kind+'_path']) != r[kind+'_sha256']:
            raise ValueError('Native artifact/config signature differs')
    cfg = experiment.read(ROOT/r['native_config_path']); config_check(cfg, plan['parameters'])
    bias = float(json.loads(cfg['learner']['learner_model_param']['base_score'])[0])
    expected_bias = weights[y == 1].sum(dtype=np.float64)/weights.sum(dtype=np.float64)
    if not math.isclose(bias, expected_bias, rel_tol=tol['bias_rtol'], abs_tol=tol['bias_atol']):
        raise ValueError('Native weighted-mean initialization differs')
    model = xgb.Booster(params={'nthread': 8}); model.load_model(ROOT/r['artifact_path'])
    dump = model.get_dump(dump_format='json', with_stats=True)
    def depth(node): return 0 if 'leaf' in node else 1+max(depth(child) for child in node['children'])
    maximum = max(depth(json.loads(t)) for t in dump)
    identity = {'rounds': 800, 'features': 142, 'actual_base_score': bias, 'actual_max_depth': maximum,
                'tree_dump_sha256': hashlib.sha256(json.dumps(dump, separators=(',', ':')).encode()).hexdigest()}
    native = json.loads(model.save_config())['learner']['learner_model_param']
    if (model.num_boosted_rounds() != 800 or len(dump) != 800 or maximum > 6 or model.num_features() != 142
            or model.feature_types != plan['feature_types'] or native['boost_from_average'] != '1'
            or float(json.loads(native['base_score'])[0]) != bias or identity != r['native_identity']):
        raise ValueError('Independent native800/features/bias/tree identity differs')
    checkpoint = ROOT/r['checkpoint_path']
    if experiment.digest(checkpoint) != r['checkpoint_sha256']: raise ValueError('Committed checkpoint changed')
    restored = xgb.Booster(params={'nthread': 8}); restored.load_model(checkpoint)
    predicted = model.inplace_predict(x)
    if not np.array_equal(predicted, restored.inplace_predict(x)) or array_digest(predicted) != r['fit_prediction_sha256']:
        raise ValueError('All-fit native prediction/serialization differs')
    segments = r['training_segments']
    if (not segments or segments[0]['start_round'] != 0 or segments[-1]['end_round'] != 800
            or any(a['end_round'] != b['start_round'] for a, b in zip(segments, segments[1:]))
            or any(s['end_round'] <= s['start_round'] for s in segments)):
        raise ValueError('Committed training segments differ')
    return model, {'rows': len(y), 'positives': int(y.sum()), 'all_rows_used': True, 'power': power,
                   'sum_positive_weights': float(weights[y == 1].sum(dtype=np.float64)), 'actual_base_score': bias, 'types': r['weight_ledger']}


def verify_candidate(record, parts, plan):
    y = np.concatenate([p[0] for p in parts]); kinds = np.concatenate([p[1] for p in parts]); score = np.concatenate([p[2] for p in parts])
    period = np.r_[np.zeros(len(parts[0][0]), np.uint8), np.ones(len(parts[1][0]), np.uint8)]
    search, grid = independent_search(y, kinds, score, period, plan['targets'])
    if search != record['search'] or array_digest(score) != record['pooled_score_sha256']:
        raise ValueError('Independent every common cut/period choice differs')
    path = ROOT/record['grid_path']
    if experiment.digest(path) != record['grid_sha256']: raise ValueError('Cut count grid signature differs')
    with np.load(path, allow_pickle=False) as stored:
        if set(stored.files) != set(grid) or any(not np.array_equal(stored[k], v) for k, v in grid.items()):
            raise ValueError('All thresholds/types/period count arrays differ')
    metrics.check_measured(y, kinds, score, record['pooled'], plan['targets'], selected=False)
    if record['ap'] != record['pooled']['ap']: raise ValueError('Pooled AP differs')
    for fold, part in zip(experiment.FOLDS, parts, strict=True):
        item = record['periods'][fold]
        if item['policy']['threshold'] != search['threshold']: raise ValueError('Period cut not common')
        metrics.check_measured(*part, item, plan['targets'], selected=False)
    return {'rows': len(y), 'positives': int(y.sum()), **search}


def verify():
    started = time.monotonic()
    plan = experiment.specification(); selection = experiment.read(experiment.SELECTION); report = experiment.read(experiment.REPORT)
    experiment.selection_contract(selection)
    blocks, source = source_audit.verified_inputs(plan)
    fits, candidate_checks = {}, {}
    for key in experiment.POWERS:
        parts = []
        for fold in experiment.FOLDS:
            if experiment.stopped(): raise RuntimeError('STOP between new fit verifications')
            path = ROOT/f'reports/bank_xgb_balanced_types_{key}-{fold}_fit.json'
            model, fits[key+'-'+fold] = verify_fit(path, plan, blocks[fold+'-fit'], key)
            x, y, kinds = blocks[fold+'-validation']; score = model.inplace_predict(x)
            if not np.array_equal(score, np.load(experiment.CACHE/f'{key}-{fold}-scores.npy', allow_pickle=False)):
                raise ValueError('New past native score differs')
            parts.append((y, kinds, score))
        candidate_checks[key] = verify_candidate(selection['candidates'][key], parts, plan)
    saved = experiment.read(ROOT/'reports/bank_xgb_policy_transfer_protocol.json')
    for weight in ('1', '8'):
        parts = []
        for fold in experiment.FOLDS:
            _, y, kinds = blocks[fold+'-validation']; info = saved['models'][weight]['past'][fold]
            if experiment.digest(ROOT/info['score_path']) != info['score_sha256']: raise ValueError('Reference score changed')
            parts.append((y, kinds, np.load(ROOT/info['score_path'], allow_pickle=False)))
        key = 'reference-w'+weight; candidate_checks[key] = verify_candidate(selection['references'][key], parts, plan)
    chosen = independent_choice(selection['candidates'])
    if chosen != selection['selected_key'] or report['selected_key'] != chosen or selection['development_rows_used'] != 0:
        raise ValueError('Independent past-only selected power differs')
    if report['plan_sha256'] != experiment.digest(experiment.PLAN) or report['selection_sha256'] != experiment.digest(experiment.SELECTION):
        raise ValueError('Report binding differs')
    goal_search = None
    if chosen:
        if experiment.stopped(): raise RuntimeError('STOP before full verification')
        path = ROOT/f'reports/bank_xgb_balanced_types_{chosen}-full_fit.json'
        model, fits[chosen+'-full'] = verify_fit(path, plan, blocks['full-fit'], chosen, experiment.digest(experiment.SELECTION))
        entry = report['result']; record = experiment.read(path)
        if entry['artifact'] != {k: record[k] for k in ('artifact_path', 'artifact_sha256', 'native_identity')} or entry['fit_record_sha256'] != experiment.digest(path):
            raise ValueError('Full artifact/record binding differs')
        x, y, kinds = blocks['development']; score = model.inplace_predict(x)
        if experiment.digest(ROOT/entry['score_path']) != entry['score_sha256'] or not np.array_equal(score, np.load(ROOT/entry['score_path'], allow_pickle=False)):
            raise ValueError('All new future native scores differ')
        if entry['frozen_past_cut_evaluation']['policy']['threshold'] != selection['frozen_threshold']: raise ValueError('Future cut not from past')
        metrics.check_measured(y, kinds, score, entry['frozen_past_cut_evaluation'], plan['targets'], selected=False)
        flag = metrics.check_measured(y, kinds, score, entry['development_p90_diagnostic'], plan['targets'], selected=True)
        goal_search = goals.independent_goal_search(y, kinds, score, plan['targets'])
        if goal_search != entry['all_goal_threshold_search']: raise ValueError('Every future goal cut differs')
        for name, col in [('no_sender_history', 23), ('new_sender_recipient_pair', 29)]:
            mask = (y == 1) & (x[:, col] == 0)
            if entry['hard_cases'][name] != {'positives': int(mask.sum()), 'detected': int((mask & flag).sum())}: raise ValueError('Hard case denominator differs')
        for weight, old in experiment.read(experiment.source.REPORT)['results'].items():
            prior = np.load(ROOT/old['score_path'], allow_pickle=False)
            oldflag = prior >= old['development_p90_diagnostic']['policy']['threshold']
            positive = y == 1
            exchange = {'lost_tp': int((positive & oldflag & ~flag).sum()), 'new_tp': int((positive & ~oldflag & flag).sum()),
                        'removed_fp': int((~positive & oldflag & ~flag).sum()), 'new_fp': int((~positive & ~oldflag & flag).sum())}
            types = {k.decode(): {'lost': int((positive & (kinds == k) & oldflag & ~flag).sum()), 'new': int((positive & (kinds == k) & ~oldflag & flag).sum())} for k in np.unique(kinds[positive])}
            expected = {'original_diagnostic': old['development_p90_diagnostic'], 'original_fixed': old['frozen_past_cut_evaluation'], 'alert_exchange': exchange, 'type_exchange': types}
            if entry['references'][weight] != expected: raise ValueError('Independent reference errors/types differ')
    count = 4+int(chosen is not None)
    if (report['new_research_fits'] != count or report['research_fits_total'] != 74+count or len(fits) != count
            or report['full_fit_skipped'] != (chosen is None) or report['runtime_model_changed'] or report['operational_release_ready']
            or report['research_targets_passed'] != (goal_search is not None and goal_search['selected'] is not None)
            or report['frozen_policy_targets_passed'] != (chosen is not None and report['result']['frozen_past_cut_evaluation']['all_goals_passed'])):
        raise ValueError('Independent new fit totals/goals/promotion boundary differ')
    value = {'stage': '27-50_independent_balanced_types_verification_complete', 'plan_sha256': experiment.digest(experiment.PLAN),
             'selection_sha256': experiment.digest(experiment.SELECTION), 'report_sha256': experiment.digest(experiment.REPORT),
             'source': source, 'actual_new_fits': fits, 'past_candidates_and_references': candidate_checks, 'selected_key': chosen,
             'goal_search': goal_search, 'new_research_fits': count, 'research_fits_total': 74+count, 'new_models_fit_by_verifier': 0,
             'old_native_replays': 0, 'runtime_model_changed': False, 'operational_release_ready': False, 'seconds': round(time.monotonic()-started, 3)}
    experiment.write(REPORT, value); experiment.emit(stage=value['stage'], new_research_fits=count, seconds=value['seconds'])


if __name__ == '__main__':
    with threadpool_limits(limits=8): verify()
