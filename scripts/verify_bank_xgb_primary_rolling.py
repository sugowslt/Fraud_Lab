"""Independent source reconstruction, rolling score/selection and full-prefix audit."""
from __future__ import annotations

import hashlib
import itertools
import json
import sqlite3
import time
from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import bank_xgb_primary_rolling as experiment
import verify_bank_xgb_primary_temporal as metrics
import verify_bank_xgb_primary_depth_control as independent
from select_bank_mechanism_policy import array_digest

ROOT = experiment.ROOT
REPORT = ROOT / 'reports/bank_xgb_primary_rolling_verification.json'


def recode(matrix, fit_end):
    """Fit category vocabulary only on the strict past; future codes become NaN."""
    x = matrix.copy()
    vocabulary = {}
    for column in (2, 3):
        values = sorted(float(v) for v in np.unique(matrix[:fit_end, column]) if np.isfinite(v) and v >= 0)
        vocabulary[str(column)] = values
        lookup = {v: i for i, v in enumerate(values)}
        x[:, column] = np.asarray([lookup.get(float(v), np.nan) for v in matrix[:, column]], dtype=np.float32)
    return x, vocabulary


def reconstruct(plan):
    """Rebuild original ordering/raw fields/labels, then independently map all142 inputs."""
    original = experiment.primary.original
    old = original.v3.old
    count = 785769
    first = np.load(old.window.CACHE / 'x_fit.npy', mmap_mode='r', allow_pickle=False)
    second = np.load(old.window.CACHE / 'x_tune.npy', mmap_mode='r', allow_pickle=False)
    raw = first[:count] if count <= len(first) else np.concatenate((first, second[:count-len(first)]))
    context = np.load(original.v3.CACHE / 'extra.npy', mmap_mode='r', allow_pickle=False)
    history = np.load(original.history.CACHE / 'extra.npy', mmap_mode='r', allow_pickle=False)
    matrix = np.concatenate((raw, context[:count], history[:count]), axis=1)
    if matrix.shape != (count, 142):
        raise ValueError('Independent raw142 shape differs')
    ids, dates = np.empty(count, dtype='<i8'), np.empty(count, dtype='S8')
    y, kinds = np.empty(count, dtype=np.uint8), np.empty(count, dtype='S16')
    maps = experiment.read(old.base.CACHE / 'mappings.json')
    con = sqlite3.connect(f'file:{old.base.CACHE / "stage.sqlite"}?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    index = 0
    try:
        rows = con.execute('SELECT rowid,event_date,sender_bank,sender,amount,hour,fund,channel,recipient_bank,label,anomaly_type '
                           'FROM events WHERE event_date<? ORDER BY event_date,rowid', ('20220401',))
        for day, daily in itertools.groupby(rows, key=lambda r: r['event_date']):
            groups = defaultdict(list)
            for row in daily:
                groups[(row['sender_bank'], row['sender'])].append(row)
            ordered = [row for group in groups.values() for row in group]
            end = index+len(ordered)
            expected = np.asarray([[np.log1p(r['amount']), r['hour'], maps['자금구분'][r['fund']],
                                    maps['매체구분'][r['channel']], r['sender_bank'] == r['recipient_bank'],
                                    datetime.strptime(day, '%Y%m%d').weekday()] for r in ordered], dtype=np.float32)
            if end > count or not np.array_equal(raw[index:end, :6], expected):
                raise ValueError('Original ordering/raw feature reconstruction differs')
            ids[index:end] = [r['rowid'] for r in ordered]
            dates[index:end] = day.encode('ascii')
            y[index:end] = [r['label'] for r in ordered]
            kinds[index:end] = [r['anomaly_type'].encode('ascii') for r in ordered]
            index = end
    finally:
        con.close()
    if index != count or len(np.unique(ids)) != count or not np.isin(y, [0, 1]).all():
        raise ValueError('Original source population/identity differs')
    blocks, support = {}, {}
    scopes = [(f['id'], f['development_start'], (datetime.strptime(f['development_end'], '%Y%m%d')+timedelta(days=1)).strftime('%Y%m%d'), plan['preprocessors'][f['id']])
              for f in plan['folds']]
    scopes += [('full', '20220101', '20220401', plan['final_preprocessor'])]
    for name, start_day, end_day, processor in scopes:
        start = int((dates < start_day.encode('ascii')).sum())
        end = int((dates < end_day.encode('ascii')).sum())
        if (not (dates[:start] < start_day.encode('ascii')).all()
                or not ((dates[start:end] >= start_day.encode('ascii')) & (dates[start:end] < end_day.encode('ascii'))).all()
                or processor['fit_rows'] != start or processor['development_rows'] != end-start
                or name != 'full' and plan['ranges'][name] != [start, end]):
            raise ValueError('Independent date partition differs')
        x, vocabulary = recode(matrix[:end], start)
        raw_maps = {label: {code: vocabulary[str(i)].index(float(value))
                           for code, value in maps[label].items() if float(value) in vocabulary[str(i)]}
                    for label, i in (('자금구분', 2), ('매체구분', 3))}
        if (vocabulary != processor['category_vocabulary_from_fit_only'] or raw_maps != processor['raw_category_mappings']
                or hashlib.sha256(ids[:end].tobytes()).hexdigest() != processor['ordered_source_identity_sha256']):
            raise ValueError('Independent fit vocabulary/source identity differs')
        support[name] = {}
        for suffix, a, b in (('fit', 0, start), ('validation', start, end)):
            block = ('full-fit' if suffix == 'fit' else 'development') if name == 'full' else name+'-'+suffix
            expected = (x[a:b], y[a:b], kinds[a:b])
            stored = experiment.primary.inputs(block) if name == 'full' else experiment.inputs(block)
            if any(not np.array_equal(actual, wanted, equal_nan=True) if actual.dtype.kind == 'f'
                   else not np.array_equal(actual, wanted) for actual, wanted in zip(stored, expected, strict=True)):
                raise ValueError(f'Independent all142 input/label differs: {block}')
            types = {kind.decode('ascii'): int(((y[a:b] == 1) & (kinds[a:b] == kind)).sum())
                     for kind in np.unique(kinds[a:b][y[a:b] == 1])}
            measured = {'rows': b-a, 'positives': int(y[a:b].sum()), 'positive_types': types,
                        'feature_sha256': array_digest(x[a:b]), 'target_sha256': array_digest(y[a:b], kinds[a:b])}
            population = (experiment.read(experiment.primary.PLAN)['populations'][block]
                          if name == 'full' else plan['populations'][block])
            if measured != population:
                raise ValueError('Independent population/support hashes differ')
            support[name][suffix] = measured
            blocks[block] = stored
        del x
    return blocks, {'source_rows': count, 'unique_original_ids': len(np.unique(ids)),
                    'source_identity_sha256': hashlib.sha256(ids.tobytes()).hexdigest(),
                    'disjoint_past_validation_rows': 205960, 'support': support,
                    'source_dates_labels_order_and_fit_only_vocabulary_verified': True,
                    'feature_history_limit': 'Reconstructs all142 immutable cached inputs and raw fields; no independent full historical feature algorithm.'}


def verify_fit(name, plan, data):
    record = experiment.read(ROOT / f'reports/bank_xgb_primary_rolling_{name}_fit.json')
    x, y, _ = data
    if (record['signature'] != {'plan_sha256': experiment.digest(experiment.PLAN), 'fit_id': name,
                              'population': plan['populations'][name+'-fit'], 'rounds': 800}
            or record['completed_rounds'] != 800 or record['new_research_fits'] != 1 or record['fit_sample_rate'] != 1.0
            or not record['fit_started'] or not record['serialized_predictions_verified']):
        raise ValueError('Actual rolling fit/signature/full rows differs')
    for field in ('artifact', 'native_config'):
        if experiment.digest(ROOT / record[field+'_path']) != record[field+'_sha256']:
            raise ValueError('Rolling fit artifact/config changed')
    cfg = experiment.read(ROOT / record['native_config_path'])['learner']
    native = cfg['gradient_booster']['tree_train_param']
    for key, actual in (('eta', 'learning_rate'), ('lambda', 'reg_lambda'), ('max_depth', 'max_depth'),
                        ('min_child_weight', 'min_child_weight'), ('max_delta_step', 'max_delta_step'),
                        ('max_bin', 'max_bin'), ('subsample', 'subsample'), ('colsample_bytree', 'colsample_bytree')):
        if not np.isclose(float(native[actual]), plan['parameters'][key], rtol=1e-7, atol=0):
            raise ValueError('Actual fitting native parameter differs')
    if (cfg['objective']['name'] != 'binary:logistic' or cfg['gradient_booster']['name'] != 'gbtree'
            or cfg['gradient_booster']['gbtree_train_param']['tree_method'] != 'hist'
            or cfg['generic_param']['device'] != 'cpu' or int(cfg['generic_param']['nthread']) != 8
            or int(cfg['generic_param']['seed']) != 42 or cfg['learner_model_param']['boost_from_average'] != '1'
            or float(cfg['objective']['reg_loss_param']['scale_pos_weight']) != 1):
        raise ValueError('Actual native objective/CPU/seed/bias/weight differs')
    model = xgb.Booster()
    model.load_model(ROOT / record['artifact_path'])
    _, bias = independent.verify_source_model(model, y, record['native_identity'])
    if json.loads(bias) != json.loads(cfg['learner_model_param']['base_score']):
        raise ValueError('Recorded automatic fit bias differs')
    checkpoint = experiment.OUTPUT / f'{name}-checkpoint.ubj'
    if experiment.digest(checkpoint) != record['checkpoint_sha256']:
        raise ValueError('Final checkpoint hash differs')
    restored = xgb.Booster()
    restored.load_model(checkpoint)
    score = model.inplace_predict(x)
    if not np.array_equal(score, restored.inplace_predict(x)) or array_digest(score) != record['fit_prediction_sha256']:
        raise ValueError('All rolling fit predictions differ after restore')
    return model, {'rows': len(y), 'positives': int(y.sum()), 'rounds': 800, 'actual_max_depth': record['native_identity']['actual_max_depth']}


def main():
    if experiment.stopped():
        experiment.emit(stage='stopped_before_rolling_verification')
        return
    start = time.monotonic()
    plan = experiment.specification()
    selection, report = experiment.read(experiment.SELECTION), experiment.read(experiment.REPORT)
    experiment.selection_contract(selection)
    if (report['plan_sha256'] != experiment.digest(experiment.PLAN) or report['selection_sha256'] != experiment.digest(experiment.SELECTION)
            or report['new_research_fits'] != 2 or report['research_fits_total'] != 63
            or report['runtime_model_changed'] or report['operational_release_ready']):
        raise ValueError('Rolling report identity/readiness/fit count differs')
    blocks, source = reconstruct(plan)
    models, actual_fits = {}, {}
    for fold in plan['folds']:
        name = fold['id']
        models[name], actual_fits[name] = verify_fit(name, plan, blocks[name+'-fit'])
    aps = {}
    for rounds in plan['prefixes']:
        parts = []
        item = selection['prefixes'][str(rounds)]
        for fold in plan['folds']:
            name = fold['id']
            x, y, kinds = blocks[name+'-validation']
            score = models[name].inplace_predict(x, iteration_range=(0, rounds))
            path = experiment.CACHE / f'{name}-{rounds}-scores.npy'
            if experiment.digest(path) != item['periods'][name]['score_sha256'] or not np.array_equal(score, np.load(path, allow_pickle=False)):
                raise ValueError('Rolling past prefix score differs')
            metrics.check_measured(y, kinds, score, item['periods'][name], plan['targets'], selected=True)
            parts.append((y, kinds, score))
        y, kinds, score = (np.concatenate([part[i] for part in parts]) for i in range(3))
        if len(y) != 205960 or int(y.sum()) != 441 or array_digest(score) != item['pooled_score_sha256']:
            raise ValueError('Independent chronological pool differs')
        metrics.check_measured(y, kinds, score, item, plan['targets'], selected=True)
        aps[rounds] = float(average_precision_score(y, score))
    chosen = min(aps, key=lambda k: (-aps[k], k))
    cut = selection['prefixes'][str(chosen)]['policy']['threshold']
    if selection['selected_rounds'] != chosen or report['selected_rounds'] != chosen or report['frozen_threshold'] != cut:
        raise ValueError('Independent past round/cut selection differs')
    xf, yf, _ = blocks['full-fit']
    x, y, kinds = blocks['development']
    full = xgb.Booster()
    full.load_model(ROOT / plan['reuse_full_model']['artifact_path'])
    trees, bias = independent.verify_source_model(full, yf, plan['reuse_full_model']['native_identity'])
    artifact = report['artifact']
    if experiment.digest(ROOT / artifact['artifact_path']) != artifact['artifact_sha256']:
        raise ValueError('Selected full prefix artifact differs')
    prefix = xgb.Booster()
    prefix.load_model(ROOT / artifact['artifact_path'])
    if (prefix.get_dump(dump_format='json', with_stats=True) != trees[:chosen]
            or prefix.num_boosted_rounds() != chosen or prefix.num_features() != 142 or prefix.feature_types != full.feature_types
            or json.loads(prefix.save_config())['learner']['learner_model_param']['base_score'] != bias
            or experiment.reuse.tree_hash(prefix) != artifact['tree_dump_sha256']
            or not artifact['first_original_trees_unchanged'] or artifact['new_models_fit'] != 0
            or artifact['serialized_all_fit_rows_verified'] != len(yf) or artifact['serialized_all_development_rows_verified'] != len(y)):
        raise ValueError('First original trees/order/statistics/auto bias differs')
    fit_score, score = prefix.inplace_predict(xf), prefix.inplace_predict(x)
    if (not np.array_equal(fit_score, full.inplace_predict(xf, iteration_range=(0, chosen)))
            or not np.array_equal(score, full.inplace_predict(x, iteration_range=(0, chosen)))
            or array_digest(fit_score) != artifact['fit_predictions_sha256']
            or experiment.digest(ROOT / report['score_path']) != report['score_sha256']
            or not np.array_equal(score, np.load(ROOT / report['score_path'], allow_pickle=False))):
        raise ValueError('Full fit/development prefix predictions differ')
    if report['frozen_past_cut_evaluation']['policy']['threshold'] != cut:
        raise ValueError('Frozen past cut differs in future evaluation')
    metrics.check_measured(y, kinds, score, report['frozen_past_cut_evaluation'], plan['targets'], selected=False)
    flags = metrics.check_measured(y, kinds, score, report['development_p90_diagnostic'], plan['targets'], selected=True)
    goals = independent.independent_goal_search(y, kinds, score, plan['targets'])
    if (goals != report['all_goal_threshold_search'] or report['research_targets_passed'] != (goals['selected'] is not None)
            or report['frozen_policy_targets_passed'] != report['frozen_past_cut_evaluation']['all_goals_passed']):
        raise ValueError('Independent goal search/readiness differs')
    prior = experiment.read(experiment.primary.REPORT)
    depth = experiment.read(experiment.reuse.REPORT)['comparisons']['200']
    refs = {'depth6_800': (plan['reuse_full_model']['score_path'], prior['original142_control']),
            'depth3_200': (prior['score_path'], prior['development_p90_diagnostic']),
            'depth6_200': (depth['score_path'], depth['development_p90_diagnostic'])}
    for name, (path, measured) in refs.items():
        values = np.load(ROOT / path, allow_pickle=False)
        item = report['references'][name]
        previous_flags = metrics.check_measured(y, kinds, values, item['diagnostic'], plan['targets'], selected=True)
        if (item['diagnostic'] != measured or item['score_sha256'] != array_digest(values)
                or independent.independent_exchange(y, previous_flags, flags) != item['alert_exchange']):
            raise ValueError('Independent reference/alert exchange differs')
    for name, feature in (('no_sender_history', 'sender_all_count_log'), ('new_sender_recipient_pair', 'recipient_all_count_log')):
        mask = (y == 1) & (x[:, plan['feature_names'].index(feature)] == 0)
        if report['diagnostic_hard_cases'][name] != {'positives': int(mask.sum()), 'detected': int((mask & flags).sum())}:
            raise ValueError('Independent history hard-case counts differ')
    result = {'stage': '27-45_rolling_independently_verified', 'plan_sha256': experiment.digest(experiment.PLAN),
              'selection_sha256': experiment.digest(experiment.SELECTION), 'report_sha256': experiment.digest(experiment.REPORT),
              'source': source, 'actual_fits': actual_fits, 'selected_rounds': chosen,
              'past_prefixes_replayed_per_fold': list(experiment.PREFIXES), 'full_fit_rows': len(yf), 'development_rows': len(y),
              'goal_search': goals, 'new_research_fits': 2, 'research_fits_total': 63,
              'runtime_model_changed': False, 'operational_release_ready': False,
              'seconds': round(time.monotonic()-start, 3), 'evaluation_limit': plan['evaluation_limit']}
    experiment.write(REPORT, result)
    experiment.emit(stage=result['stage'], selected_rounds=chosen, actual_fits=actual_fits,
                    source_rows=source['source_rows'], new_research_fits=2, seconds=result['seconds'])


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
