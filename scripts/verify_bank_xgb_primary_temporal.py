"""Independently reconstruct source order/maps and replay both temporal fits."""
from __future__ import annotations

import hashlib
import itertools
import json
import sqlite3
import time
from collections import defaultdict
from datetime import datetime

import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import bank_xgb_primary_temporal as experiment
from audit_bank_window_candidates import decision_metrics, subtype_metrics
from bank_joint_policy import verify_counts
from select_bank_mechanism_policy import array_digest

ROOT = experiment.ROOT
REPORT = ROOT / 'reports/bank_xgb_primary_temporal_verification.json'


def independent_cut(y, scores, precision, budget):
    order = np.argsort(-scores, kind='stable')
    values = scores[order]
    ends = np.r_[np.flatnonzero(values[:-1] != values[1:]), len(y) - 1]
    alerts = ends + 1
    tp = np.cumsum(y[order] == 1)[ends]
    valid = np.flatnonzero((tp / alerts >= precision) & (alerts / len(y) <= budget))
    if not len(valid):
        return None
    chosen = min(valid, key=lambda k: (-int(tp[k]), int(alerts[k])))
    return float(values[ends[chosen]])


def independent_metrics(y, kinds, scores, cut, targets):
    flag = scores >= cut if cut is not None else np.zeros(len(y), dtype=bool)
    result = decision_metrics(y, flag)
    result['alert_rate'] = result['alert_count'] / len(y)
    result['subtypes'] = subtype_metrics(y, kinds, flag)
    checks = {
        'precision': result['precision_defined'] and result['precision'] >= targets['precision'],
        'recall': result['recall'] >= targets['recall'],
        'each_observed_type_recall': all(s['recall'] >= targets['each_observed_type_recall']
                                       for s in result['subtypes'].values()),
        'maximum_alert_rate': result['alert_rate'] <= targets['maximum_alert_rate'],
    }
    return result, checks


def check_measured(y, kinds, scores, actual, targets, *, selected):
    cut = independent_cut(y, scores, targets['precision'], targets['maximum_alert_rate']) if selected else actual['policy']['threshold']
    if cut != actual['policy']['threshold']:
        raise ValueError('Independent tie-inclusive cut differs')
    measured, checks = independent_metrics(y, kinds, scores, cut, targets)
    for k in ('rows', 'positives', 'precision', 'recall', 'precision_defined', 'recall_defined',
              'false_positive_rate', 'alert_count', 'alert_rate', 'confusion', 'subtypes'):
        if measured[k] != actual['diagnostic'][k]:
            raise ValueError(f'Independent metric differs: {k}')
    if (float(average_precision_score(y, scores)) != actual['ap'] or checks != actual['goal_checks']
            or all(checks.values()) != actual['all_goals_passed']):
        raise ValueError('Independent AP/goals differ')
    flag = scores >= cut if cut is not None else np.zeros(len(y), dtype=bool)
    verify_counts(y, kinds, flag, actual['diagnostic'])
    return flag


def reconstruct(plan):
    """No training dataset/augment/category helpers: verify every source row."""
    old = experiment.original.v3.old
    count = plan['temporal_counts'][2]
    first = np.load(old.window.CACHE / 'x_fit.npy', mmap_mode='r', allow_pickle=False)
    second = np.load(old.window.CACHE / 'x_tune.npy', mmap_mode='r', allow_pickle=False)
    raw = first[:count] if count <= len(first) else np.concatenate((first, second[:count - len(first)]))
    context = np.load(experiment.original.v3.CACHE / 'extra.npy', mmap_mode='r', allow_pickle=False)
    history = np.load(experiment.original.history.CACHE / 'extra.npy', mmap_mode='r', allow_pickle=False)
    matrix = np.concatenate((raw, context[:count], history[:count]), axis=1)
    if matrix.shape != (count, 142):
        raise ValueError('Independent raw142 cache population differs')
    ids = np.empty(count, dtype='<i8')
    dates = np.empty(count, dtype='S8')
    labels = np.empty(count, dtype=np.uint8)
    kinds = np.empty(count, dtype='S16')
    maps = experiment.read(old.base.CACHE / 'mappings.json')
    con = sqlite3.connect(f'file:{old.base.CACHE / "stage.sqlite"}?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    index = 0
    try:
        cursor = con.execute('SELECT rowid,event_date,sender_bank,sender,amount,hour,fund,channel,recipient_bank,label,anomaly_type '
                             'FROM events WHERE event_date<? ORDER BY event_date,rowid', ('20220401',))
        for day, daily in itertools.groupby(cursor, key=lambda row: row['event_date']):
            groups = defaultdict(list)
            for row in daily:
                groups[(row['sender_bank'], row['sender'])].append(row)
            ordered = [r for group in groups.values() for r in group]
            end = index + len(ordered)
            expected = np.asarray([[np.log1p(r['amount']), r['hour'], maps['자금구분'][r['fund']],
                                    maps['매체구분'][r['channel']], r['sender_bank'] == r['recipient_bank'],
                                    datetime.strptime(day, '%Y%m%d').weekday()]
                                   for r in ordered], dtype=np.float32)
            if end > count or not np.array_equal(expected, raw[index:end, :6]):
                raise ValueError('Independent source raw features/order differ')
            ids[index:end] = [r['rowid'] for r in ordered]
            labels[index:end] = [r['label'] for r in ordered]
            kinds[index:end] = [r['anomaly_type'].encode('ascii') for r in ordered]
            dates[index:end] = day.encode('ascii')
            index = end
    finally:
        con.close()
    a, b, c = plan['temporal_counts']
    if (index != c or len(np.unique(ids)) != c or not np.isin(labels, [0, 1]).all()
            or not (dates[:a] < b'20211001').all()
            or not ((dates[a:b] >= b'20211001') & (dates[a:b] < b'20220101')).all()
            or not ((dates[b:] >= b'20220101') & (dates[b:] < b'20220401')).all()):
        raise ValueError('Independent date/identity/label split differs')
    blocks, maps_verified = {}, {}
    for prefix, fit_end, validation_start, validation_end, processor in (
        ('inner', a, a, b, plan['inner_preprocessor']),
        ('final', b, b, c, plan['final_preprocessor']),
    ):
        x = matrix[:validation_end].copy()
        independent_vocabulary = {}
        for i in (2, 3):
            values = sorted(float(v) for v in np.unique(matrix[:fit_end, i]) if np.isfinite(v) and v >= 0)
            independent_vocabulary[str(i)] = values
            lookup = {v: j for j, v in enumerate(values)}
            x[:, i] = np.asarray([lookup.get(float(v), np.nan) for v in matrix[:validation_end, i]], dtype=np.float32)
        raw_maps = {name: {raw_code: independent_vocabulary[str(i)].index(float(code))
                          for raw_code, code in maps[name].items() if float(code) in independent_vocabulary[str(i)]}
                    for name, i in (('자금구분', 2), ('매체구분', 3))}
        if (processor['category_vocabulary_from_fit_only'] != independent_vocabulary
                or processor['raw_category_mappings'] != raw_maps
                or processor['ordered_source_identity_sha256'] != hashlib.sha256(ids[:validation_end].tobytes()).hexdigest()):
            raise ValueError('Independent fit-only vocabulary/source identity differs')
        maps_verified[prefix] = raw_maps
        for block, start, end in (
            ('inner-fit' if prefix == 'inner' else 'full-fit', 0, fit_end),
            ('inner-validation' if prefix == 'inner' else 'development', validation_start, validation_end),
        ):
            data = x[start:end], labels[start:end], kinds[start:end]
            stored = experiment.inputs(block)
            if any(not np.array_equal(actual, expected, equal_nan=True) if actual.dtype.kind == 'f'
                   else not np.array_equal(actual, expected) for actual, expected in zip(data, stored, strict=True)):
                raise ValueError(f'Independent original inputs differ: {block}')
            p = plan['populations'][block]
            type_counts = {kind.decode('ascii'): int(((data[1] == 1) & (data[2] == kind)).sum())
                           for kind in np.unique(data[2][data[1] == 1])}
            if (p['rows'] != end - start or p['positives'] != int(data[1].sum())
                    or p['positive_types'] != type_counts or p['feature_sha256'] != array_digest(data[0])
                    or p['target_sha256'] != array_digest(data[1], data[2])):
                raise ValueError('Independent population hashes/counts differ')
            blocks[block] = data
    return blocks, {'source_rows': count, 'unique_original_ids': len(np.unique(ids)),
                    'ordered_source_identity_sha256': hashlib.sha256(ids.tobytes()).hexdigest(),
                    'split_date_order_verified': True, 'fit_only_vocabulary_verified': maps_verified,
                    'all142_cached_features_reconstructed': True,
                    'feature_history_limit': 'Uses immutable causal feature caches and builders; this verifier rechecks source rows/maps, not an independent full historical feature implementation.'}


def verify_model(record, block, plan, rounds):
    x, y, _ = block
    for k in ('artifact', 'native_config'):
        if experiment.digest(ROOT / record[k + '_path']) != record[k + '_sha256']:
            raise ValueError('Native artifact/config checksum differs')
    model = xgb.Booster()
    model.load_model(ROOT / record['artifact_path'])
    checkpoint = xgb.Booster()
    checkpoint.load_model(experiment.OUTPUT / f"{record['fit_id']}-checkpoint.ubj")
    if (experiment.digest(experiment.OUTPUT / f"{record['fit_id']}-checkpoint.ubj") != record['checkpoint_sha256']
            or model.num_boosted_rounds() != rounds or model.num_features() != 142
            or model.feature_types != plan['feature_types'] or record['fit_sample_rate'] != 1.0
            or record['new_research_fits'] != 1 or not record['serialized_predictions_verified']):
        raise ValueError('Native rounds/features/full rows/research count differ')
    cfg = experiment.read(ROOT / record['native_config_path'])
    learner = cfg['learner']
    native = learner['gradient_booster']['tree_train_param']
    for name, key in (('eta', 'learning_rate'), ('lambda', 'reg_lambda'), ('max_depth', 'max_depth'),
                      ('min_child_weight', 'min_child_weight'), ('max_delta_step', 'max_delta_step'),
                      ('max_bin', 'max_bin'), ('subsample', 'subsample'), ('colsample_bytree', 'colsample_bytree')):
        if not np.isclose(float(native[key]), float(plan['parameters'][name]), rtol=1e-7, atol=0):
            raise ValueError('Recorded native configuration differs')
    bias = float(json.loads(learner['learner_model_param']['base_score'])[0])
    restored_bias = float(json.loads(json.loads(model.save_config())['learner']['learner_model_param']['base_score'])[0])
    if not np.isclose(bias, y.mean(), rtol=2e-6, atol=1e-9) or bias != restored_bias:
        raise ValueError('Fit-only automatic bias differs')
    score = model.inplace_predict(x)
    if (not np.array_equal(score, checkpoint.inplace_predict(x))
            or array_digest(score) != record['fit_prediction_sha256']):
        raise ValueError('Independent checkpoint/serialized predictions differ on all fit rows')
    depths = []
    def depth(node):
        return 0 if 'leaf' in node else 1 + max(depth(n) for n in node['children'])
    for tree in model.get_dump(dump_format='json'):
        depths.append(depth(json.loads(tree)))
    if len(depths) != rounds or max(depths) > 3:
        raise ValueError('Actual tree depth/rounds differ')
    return model, {'rounds': rounds, 'max_actual_depth': max(depths), 'fit_rows': len(y), 'actual_base_score': bias}


def main():
    started = time.monotonic()
    plan = experiment.specification()
    if experiment.stopped():
        experiment.emit(stage='stopped_before_primary_verification')
        return
    report = experiment.read(experiment.REPORT)
    selection = experiment.read(experiment.SELECTION)
    if (report['plan_sha256'] != experiment.digest(experiment.PLAN)
            or report['selection_sha256'] != experiment.digest(experiment.SELECTION)
            or selection['development_rows_used'] != 0
            or selection['plan_sha256'] != experiment.digest(experiment.PLAN)):
        raise ValueError('Research/selection identity differs')
    blocks, source = reconstruct(plan)
    inner_record = experiment.read(ROOT / 'reports/bank_xgb_primary_temporal_inner_fit.json')
    final_record = experiment.read(ROOT / 'reports/bank_xgb_primary_temporal_final_fit.json')
    if (selection['inner_fit_record_sha256'] != experiment.digest(ROOT / 'reports/bank_xgb_primary_temporal_inner_fit.json')
            or report['final_fit_record_sha256'] != experiment.digest(ROOT / 'reports/bank_xgb_primary_temporal_final_fit.json')
            or final_record['signature']['selection_sha256'] != experiment.digest(experiment.SELECTION)
            or any(r['signature']['plan_sha256'] != experiment.digest(experiment.PLAN) for r in (inner_record, final_record))):
        raise ValueError('Selection/final-fit binding differs')
    inner, native_inner = verify_model(inner_record, blocks['inner-fit'], plan, 800)
    x, y, t = blocks['inner-validation']
    ap = {}
    for rounds in experiment.PREFIXES:
        scores = inner.inplace_predict(x, iteration_range=(0, rounds))
        path = experiment.CACHE / f'inner-validation-{rounds}-scores.npy'
        measured = selection['prefixes'][str(rounds)]
        if experiment.digest(path) != measured['score_sha256'] or not np.array_equal(scores, np.load(path, allow_pickle=False)):
            raise ValueError('Past-validation prefix prediction differs')
        check_measured(y, t, scores, measured, plan['targets'], selected=True)
        ap[rounds] = float(average_precision_score(y, scores))
    chosen = sorted(ap, key=lambda k: (-ap[k], k))[0]
    cut = selection['prefixes'][str(chosen)]['policy']['threshold']
    if chosen != selection['selected_rounds'] or cut != selection['frozen_threshold'] or cut != report['frozen_threshold']:
        raise ValueError('Independent past-only round/cut selection differs')
    final, native_final = verify_model(final_record, blocks['full-fit'], plan, chosen)
    x, y, t = blocks['development']
    scores = final.inplace_predict(x)
    if (experiment.digest(ROOT / report['score_path']) != report['score_sha256']
            or not np.array_equal(scores, np.load(ROOT / report['score_path'], allow_pickle=False))):
        raise ValueError('Final development prediction differs')
    check_measured(y, t, scores, report['frozen_past_cut_evaluation'], plan['targets'], selected=False)
    candidate_flag = check_measured(y, t, scores, report['development_p90_diagnostic'], plan['targets'], selected=True)
    original = experiment.read(ROOT / plan['control_record'])
    control_model = xgb.Booster()
    control_model.load_model(ROOT / original['artifact_path'])
    original_scores = control_model.inplace_predict(x)
    if not np.array_equal(original_scores, np.load(ROOT / original['score_path'], allow_pickle=False)):
        raise ValueError('Original control prediction differs')
    control_flag = check_measured(y, t, original_scores, report['original142_control'], plan['targets'], selected=True)
    p = y == 1
    exchange = {'lost_tp': int((p & control_flag & ~candidate_flag).sum()),
                'new_tp': int((p & ~control_flag & candidate_flag).sum()),
                'removed_fp': int((~p & control_flag & ~candidate_flag).sum()),
                'new_fp': int((~p & ~control_flag & candidate_flag).sum())}
    if exchange != report['diagnostic_alert_exchanges']:
        raise ValueError('Independent alert exchange differs')
    for name, feature in (('no_sender_history', 'sender_all_count_log'),
                          ('new_sender_recipient_pair', 'recipient_all_count_log')):
        mask = p & (x[:, experiment.NAMES.index(feature)] == 0)
        actual = {'positives': int(mask.sum()), 'control_detected': int((mask & control_flag).sum()),
                  'candidate_detected': int((mask & candidate_flag).sum())}
        if actual != report['diagnostic_hard_cases'][name]:
            raise ValueError('Independent hard-case counts differ')
    # Exhaustive inclusive-threshold goal search independent of the selector.
    order = np.argsort(-scores, kind='stable')
    ranked = scores[order]
    ends = np.r_[np.flatnonzero(ranked[:-1] != ranked[1:]), len(y) - 1]
    alerts = ends + 1
    tp = np.cumsum(p[order])[ends]
    valid = (tp / alerts >= .9) & (tp / p.sum() >= .8) & (alerts / len(y) <= .02)
    for kind in np.unique(t[p]):
        subtype = p & (t == kind)
        valid &= np.cumsum(subtype[order])[ends] / subtype.sum() >= .5
    search = report['development_all_goal_threshold_search']
    if (search['eligible_thresholds'] != int(valid.sum()) or search['distinct_thresholds_checked'] != len(ends)
            or report['research_targets_passed'] != bool(valid.any())
            or report['frozen_policy_targets_passed'] != report['frozen_past_cut_evaluation']['all_goals_passed']
            or report['new_research_fits'] != 2 or report['research_fits_total'] != plan['prior_research_fits_total'] + 2
            or report['runtime_model_changed'] is not False or report['operational_release_ready'] is not False):
        raise ValueError('Independent all-goal/research count/readiness differs')
    result = {'stage': 'raw142_temporal_candidate_independently_verified',
              'plan_sha256': experiment.digest(experiment.PLAN), 'report_sha256': experiment.digest(experiment.REPORT),
              'selection_sha256': experiment.digest(experiment.SELECTION), 'code_sha256': experiment.digest(__file__),
              'source': source, 'inner_native': native_inner, 'final_native': native_final,
              'original142_control_reused': True, 'all_prefixes_replayed': list(experiment.PREFIXES),
              'selection_development_rows_used': 0, 'development_rows': len(y),
              'development_positives': int(y.sum()), 'all_goal_thresholds_checked': len(ends),
              'eligible_thresholds': int(valid.sum()), 'fit_count_verified': 2, 'new_models_fit_by_verifier': 0,
              'runtime_model_changed': False, 'operational_release_ready': False,
              'seconds': round(time.monotonic() - started, 3), 'evaluation_limit': plan['evaluation_limit']}
    experiment.write(REPORT, result)
    experiment.emit(**result)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
