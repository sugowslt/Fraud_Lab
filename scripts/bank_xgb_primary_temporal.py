"""Stage27-43: two bounded raw142 fits; select only on earlier temporal rows."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import sqlite3
import time
from pathlib import Path

import numpy as np
import sklearn
import xgboost as xgb
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import experiment_bank_window_history as original
from bank_joint_policy import verify_counts
from select_bank_capacity_policy import eligible_policy
from select_bank_mechanism_policy import array_digest

ROOT = original.v3.ROOT
CACHE = ROOT / 'data/.bank-xgb-primary-temporal-cache'
OUTPUT = ROOT / 'models/bank_window_candidates/xgb-primary-temporal'
PLAN = ROOT / 'reports/bank_xgb_primary_temporal_protocol.json'
SELECTION = ROOT / 'reports/bank_xgb_primary_temporal_selection.json'
REPORT = ROOT / 'reports/bank_xgb_primary_temporal_2022Q1.json'
PRIOR = ROOT / 'data/work-state/stage27-continuous-offset-loss-progress-20261011.json'
DESIGN = ROOT / 'data/work-state/stage27-xgb-primary-temporal-learning-next-20261011.md'
PREFIXES = (50, 100, 200, 400, 600, 800)
NAMES = original.FEATURE_NAMES
read = original.v3.read
write = original.v3.old.write_json
digest = original.v3.old.digest


def emit(**value):
    print(json.dumps(value, allow_nan=False), flush=True)


def stopped():
    value = read(original.STOP)['stop']
    if not isinstance(value, bool):
        raise ValueError('STOP must be a boolean')
    return value


def guard(files):
    mismatches = [p for p, expected in files.items()
                  if not (ROOT / p).is_file() or digest(ROOT / p) != expected]
    if mismatches:
        raise ValueError(f'Immutable source changed: {mismatches}')
    return {'signed_count': len(files), 'mismatches': []}


def temporal_counts(connection):
    boundaries = ('20211001', '20220101', '20220401')
    counts = [connection.execute('SELECT COUNT(*) FROM events WHERE event_date<?',
                                 (day,)).fetchone()[0] for day in boundaries]
    if not 0 < counts[0] < counts[1] < counts[2]:
        raise ValueError('Empty or overlapping temporal splits')
    if counts[1:] != [400340, 785769]:
        raise ValueError('Frozen original full-past/development population changed')
    return counts


def goals(result, targets):
    return {
        'precision': result['precision_defined'] and result['precision'] >= targets['precision'],
        'recall': result['recall'] >= targets['recall'],
        'each_observed_type_recall': all(s['recall'] >= targets['each_observed_type_recall']
                                         for s in result['subtypes'].values()),
        'maximum_alert_rate': result['alert_rate'] <= targets['maximum_alert_rate'],
    }


def evaluate(y, kinds, scores, targets, threshold=None, *, select=False):
    if (scores.shape != y.shape or kinds.shape != y.shape or not len(y)
            or not np.isin(y, [0, 1]).all() or not y.sum()
            or not np.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all()):
        raise ValueError('Invalid labeled score population')
    if select:
        policy = original.v3.old.precision_policy(y, scores, targets['precision'], targets['maximum_alert_rate'])
        threshold = policy['threshold']
    else:
        if threshold is not None and (not np.isfinite(threshold) or not 0 <= threshold <= 1):
            raise ValueError('Invalid frozen threshold')
        policy = {'threshold': threshold, 'feasible': threshold is not None}
    flags = scores >= threshold if threshold is not None else np.zeros(len(y), dtype=bool)
    result = original.v3.old.evaluate(y, kinds, flags)
    verify_counts(y, kinds, flags, result)
    checks = goals(result, targets)
    return {'ap': float(average_precision_score(y, scores)), 'policy': policy,
            'diagnostic': result, 'goal_checks': checks, 'all_goals_passed': all(checks.values())}


def choose_prefix(records):
    if (set(records) != set(map(str, PREFIXES))
            or any(not np.isfinite(r['ap']) or not 0 <= r['ap'] <= 1 for r in records.values())):
        raise ValueError('Six finite past-only prefix evaluations required')
    return min(PREFIXES, key=lambda r: (-records[str(r)]['ap'], r))


def save_array(path, values):
    path = Path(path)
    temp = path.with_suffix('.tmp.npy')
    np.save(temp, values, allow_pickle=False)
    temp.replace(path)


def inputs(block):
    return tuple(np.load(CACHE / f'{block}-{k}.npy', mmap_mode='r', allow_pickle=False)
                 for k in ('x', 'y', 'type'))


def save_block(block, data):
    x, y, kinds = data
    if x.shape != (len(y), 142) or kinds.shape != y.shape:
        raise ValueError('Raw142 input shape mismatch')
    numeric = [i for i in range(142) if i not in (2, 3)]
    if not np.isfinite(x[:, numeric]).all():
        raise ValueError('Nonfinite numeric features')
    for i in (2, 3):
        values = x[:, i]
        finite = values[np.isfinite(values)]
        if np.isinf(values).any() or (finite < 0).any() or (finite != np.floor(finite)).any():
            raise ValueError('Invalid categorical input')
    result = {'rows': len(y), 'positives': int(y.sum()),
              'positive_types': original.v3.old.type_counts(y, kinds),
              'feature_sha256': array_digest(x), 'target_sha256': array_digest(y, kinds)}
    for k, a in zip(('x', 'y', 'type'), data, strict=True):
        p = CACHE / f'{block}-{k}.npy'
        save_array(p, a)
    return result


def prepare():
    if stopped():
        emit(stage='stopped_before_prepare')
        return
    if PLAN.exists():
        plan = specification()
        emit(stage='prepared_inputs_reused', rows=plan['populations'], new_models_fit=0)
        return
    started = time.monotonic()
    prior = read(PRIOR)
    initial_guard = guard(prior['files_sha256'])
    base, parent, control_params = original.specification()
    # All existing completion markers are required; no historical cache rebuild.
    for p in (original.history.CACHE / 'complete.json', original.v3.CACHE / 'complete.json'):
        if not p.is_file():
            raise ValueError('Existing signed raw history cache is required')
    meta = original.history.prepare()
    original.validate_context_cache(meta)
    outer = next(f for f in parent['selection_folds'] if f['id'] == '2022Q1')
    inner = {'id': '2021Q4-inner', 'fit_end': '20210930',
             'development_start': '20211001', 'development_end': '20211231'}
    con = sqlite3.connect(f'file:{original.v3.old.base.CACHE / "stage.sqlite"}?mode=ro', uri=True)
    try:
        counts = temporal_counts(con)
    finally:
        con.close()
    inner_data = original.v3.dataset(inner, meta['signature']['base_context'])
    extension = np.load(original.history.CACHE / 'extra.npy', mmap_mode='r', allow_pickle=False)
    inner_data = original.augment(inner_data, extension, counts[0], counts[1])
    CACHE.mkdir(exist_ok=True)
    populations = {
        'inner-fit': save_block('inner-fit', inner_data[:3]),
        'inner-validation': save_block('inner-validation', inner_data[3:6]),
    }
    inner_population = inner_data[7]
    del inner_data
    gc.collect()
    data, fine_control = original.dataset(outer, meta, control_params)
    old_record = read(original.record_path(outer))
    original.v3.old.verify_resume(original.signature(outer, meta, data, base, fine_control), old_record)
    for k in ('artifact', 'score'):
        if digest(ROOT / old_record[k + '_path']) != old_record[k + '_sha256']:
            raise ValueError('Original142 control artifact/score changed')
    if old_record['completed_rounds'] != 800 or data[0].shape != (400340, 142) or data[3].shape != (385429, 142):
        raise ValueError('Original142 control training population changed')
    populations.update({'full-fit': save_block('full-fit', data[:3]),
                        'development': save_block('development', data[3:6])})
    if not populations['inner-fit']['positives'] or not populations['inner-validation']['positives']:
        raise ValueError('Temporal selection needs real observed positives in both past splits')
    parameters = {**base['parameters'], 'max_depth': 3}
    source_files = dict(prior['files_sha256'])
    additions = [__file__, ROOT / 'scripts/verify_bank_xgb_primary_temporal.py',
                 ROOT / 'tests/test_bank_xgb_primary_temporal.py', DESIGN, PRIOR]
    additions += sorted(CACHE.glob('*.npy'))
    for p in additions:
        p = Path(p)
        source_files[p.relative_to(ROOT).as_posix()] = digest(p)
    plan = {
        'stage': '27-43_raw142_temporal_candidate_declared', 'new_models_fit': 0,
        'design_sha256': digest(DESIGN), 'initial_guard': initial_guard,
        'files_sha256': source_files, 'parent_protocol_sha256': digest(original.PLAN),
        'feature_names': list(NAMES), 'feature_types': ['c' if i in (2, 3) else 'q' for i in range(142)],
        'inner_fold': inner, 'outer_fold': outer, 'temporal_counts': counts,
        'populations': populations, 'inner_preprocessor': inner_population,
        'final_preprocessor': data[7], 'parameters': parameters,
        'max_rounds': 800, 'prefixes': list(PREFIXES), 'checkpoint_interval': 50,
        'selection_rule': 'Maximum average precision on2021Q4 only; exact ties use smaller rounds.',
        'cut_rule': 'Freeze selected inner-validation P90/alert2% cut before final fit and development prediction; null means no alerts.',
        'targets': base['targets'], 'maximum_new_research_fits': 2,
        'prior_research_fits_total': prior['research_fits_total'],
        'numeric_contract': {
            'feature_dtype': 'float32', 'native_probability_dtype': 'float32',
            'base_score': 'XGBoost3.4.1 boost_from_average=1: bias estimated from each fit labels only',
            'base_margin': 'absent', 'weights': 'absent; one row one contribution',
            'initial_model': 'new native binary logistic GBDT; no HGB/normal auxiliary scores or offset',
            'fit_matrix': 'QuantileDMatrix with fit-only cuts; no validation matrix in training',
            'comparison_limit': 'Only recorded explicit original parameters are maintained except depth; old absent defaults are not claimed identical.'},
        'environment': {'python': platform.python_version(), 'numpy': np.__version__,
                        'xgboost': xgb.__version__, 'sklearn': sklearn.__version__},
        'control_record': original.record_path(outer).relative_to(ROOT).as_posix(),
        'control_record_sha256': digest(original.record_path(outer)),
        'seconds': round(time.monotonic() - started, 3),
        'runtime_model_changed': False, 'operational_release_ready': False,
        'evaluation_limit': 'Seen synthetic development labels, not independent real-fraud validation.'}
    write(PLAN, plan)
    emit(stage=plan['stage'], populations=populations, new_models_fit=0)


def specification():
    plan = read(PLAN)
    guard(plan['files_sha256'])
    base = read(original.PLAN)
    if (plan['parent_protocol_sha256'] != digest(original.PLAN)
            or plan['parameters'] != {**base['parameters'], 'max_depth': 3}
            or plan['targets'] != base['targets'] or plan['prefixes'] != list(PREFIXES)
            or plan['feature_names'] != list(NAMES) or plan['maximum_new_research_fits'] != 2
            or plan['environment']['xgboost'] != xgb.__version__ or xgb.__version__ != '3.4.1'):
        raise ValueError('Frozen raw142 temporal contract changed')
    return plan


def validate_native_config(model, plan, labels, rounds):
    config = json.loads(model.save_config())
    learner = config['learner']
    tree = learner['gradient_booster']['tree_train_param']
    params = plan['parameters']
    for name, native in (('eta', 'learning_rate'), ('lambda', 'reg_lambda'),
                         ('max_depth', 'max_depth'), ('min_child_weight', 'min_child_weight'),
                         ('max_delta_step', 'max_delta_step'), ('max_bin', 'max_bin'),
                         ('subsample', 'subsample'), ('colsample_bytree', 'colsample_bytree')):
        if not np.isclose(float(tree[native]), float(params[name]), rtol=1e-7, atol=0):
            raise ValueError(f'Actual native parameter differs: {native}')
    bias = float(json.loads(learner['learner_model_param']['base_score'])[0])
    if (model.num_boosted_rounds() != rounds or model.num_features() != 142
            or model.feature_types != plan['feature_types']
            or learner['objective']['name'] != 'binary:logistic'
            or learner['gradient_booster']['name'] != 'gbtree'
            or learner['gradient_booster']['gbtree_train_param']['tree_method'] != 'hist'
            or learner['generic_param']['device'] != 'cpu'
            or int(learner['generic_param']['nthread']) != 8
            or int(learner['generic_param']['seed']) != 42
            or learner['learner_model_param']['boost_from_average'] != '1'
            or not np.isclose(bias, labels.mean(), rtol=2e-6, atol=1e-9)):
        raise ValueError('Actual native numerical/bias/feature contract differs')
    return config


class Checkpoint(xgb.callback.TrainingCallback):
    def __init__(self, record, path, checkpoint, total):
        self.record, self.path, self.checkpoint, self.total = record, path, checkpoint, total
        self.started = time.monotonic()

    def after_iteration(self, model, epoch, evals_log):
        rounds, stop = model.num_boosted_rounds(), stopped()
        if rounds % 50 == 0 or rounds == self.total or stop:
            temp = self.checkpoint.with_name('checkpoint.tmp.ubj')
            model.save_model(temp)
            temp.replace(self.checkpoint)
            self.record.update(stage='checkpointed', completed_rounds=rounds,
                               checkpoint_sha256=digest(self.checkpoint))
            write(self.path, self.record)
            emit(stage='primary_checkpoint', fit=self.record['fit_id'], rounds=rounds,
                 total_rounds=self.total, stop=stop, seconds=round(time.monotonic() - self.started, 3))
        return stop


def fit(plan, fit_id, block, rounds, selection_sha256=None):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = ROOT / f'reports/bank_xgb_primary_temporal_{fit_id}_fit.json'
    checkpoint = OUTPUT / f'{fit_id}-checkpoint.ubj'
    artifact = OUTPUT / f'{fit_id}.ubj'
    x, y, _ = inputs(block)
    signature = {'plan_sha256': digest(PLAN), 'fit_id': fit_id, 'block': block, 'rounds': rounds,
                 'selection_sha256': selection_sha256, 'population': plan['populations'][block]}
    record = read(path) if path.exists() else {
        'stage': 'prepared', 'signature': signature, 'fit_id': fit_id, 'completed_rounds': 0,
        'fit_started': False, 'new_research_fits': 0, 'fit_sample_rate': 1.0, 'training_segments': []}
    if record['signature'] != signature:
        raise ValueError('Preserve old fit: resume signature differs')
    if 'artifact_sha256' in record:
        if digest(artifact) != record['artifact_sha256']:
            raise ValueError('Completed model changed')
        return record
    if stopped():
        write(path, record)
        return None
    completed = record['completed_rounds']
    model = None
    if completed:
        if digest(checkpoint) != record['checkpoint_sha256']:
            raise ValueError('Checkpoint changed')
        model = xgb.Booster()
        model.load_model(checkpoint)
        if model.num_boosted_rounds() != completed:
            raise ValueError('Checkpoint round mismatch')
        model.set_param(plan['parameters'])
    if completed < rounds:
        matrix = xgb.QuantileDMatrix(x, label=y, max_bin=2048, feature_types=plan['feature_types'],
                                    enable_categorical=True, nthread=8)
        if stopped():
            write(path, record)
            return None
        if not completed and record['fit_started']:
            raise ValueError('Fit was started without a checkpoint; investigate instead of silently repeating')
        record.update(fit_started=True, new_research_fits=1)
        write(path, record)
        emit(stage='primary_fit_started', fit=fit_id, rows=len(y), positives=int(y.sum()),
             start_round=completed, target_round=rounds)
        start = time.monotonic()
        model = xgb.train(plan['parameters'], matrix, num_boost_round=rounds - completed,
                          xgb_model=model, callbacks=[Checkpoint(record, path, checkpoint, rounds)])
        record['training_segments'].append({'start_round': completed, 'end_round': model.num_boosted_rounds(),
                                             'seconds': round(time.monotonic() - start, 3)})
        del matrix
    if model.num_boosted_rounds() != rounds:
        record['stage'] = 'paused_training'
        write(path, record)
        return None
    config = validate_native_config(model, plan, y, rounds)
    native = OUTPUT / f'{fit_id}-native-config.json'
    write(native, config)
    # Compare predictions before and after serialization on every actual fit row.
    before = model.inplace_predict(x)
    model.save_model(artifact)
    restored = xgb.Booster()
    restored.load_model(artifact)
    after = restored.inplace_predict(x)
    if not np.array_equal(before, after):
        raise ValueError('Serialized full-fit-row predictions differ')
    record.update(stage='completed_fit', completed_rounds=rounds,
                  artifact_path=artifact.relative_to(ROOT).as_posix(), artifact_sha256=digest(artifact),
                  native_config_path=native.relative_to(ROOT).as_posix(), native_config_sha256=digest(native),
                  fit_prediction_sha256=array_digest(before), serialized_predictions_verified=True)
    write(path, record)
    emit(stage=record['stage'], fit=fit_id, rounds=rounds)
    return record


def inner():
    plan = specification()
    if stopped():
        emit(stage='stopped_before_inner')
        return
    if SELECTION.exists():
        selection = read(SELECTION)
        if selection['plan_sha256'] != digest(PLAN) or selection['selected_rounds'] != choose_prefix(selection['prefixes']):
            raise ValueError('Stored past-only selection changed')
        emit(stage='completed_inner_not_repeated', selected_rounds=selection['selected_rounds'], new_models_fit=0)
        return
    record = fit(plan, 'inner', 'inner-fit', 800)
    if record is None:
        return
    model = xgb.Booster()
    model.load_model(ROOT / record['artifact_path'])
    x, y, t = inputs('inner-validation')
    prefixes = {}
    for rounds in PREFIXES:
        if stopped():
            emit(stage='stopped_before_inner_prefix', rounds=rounds)
            return
        scores = model.inplace_predict(x, iteration_range=(0, rounds))
        prefixes[str(rounds)] = evaluate(y, t, scores, plan['targets'], select=True)
        p = CACHE / f'inner-validation-{rounds}-scores.npy'
        save_array(p, scores)
        prefixes[str(rounds)]['score_sha256'] = digest(p)
        emit(stage='past_validation_prefix', rounds=rounds, ap=prefixes[str(rounds)]['ap'],
             precision=prefixes[str(rounds)]['diagnostic']['precision'], recall=prefixes[str(rounds)]['diagnostic']['recall'])
    selected = choose_prefix(prefixes)
    write(SELECTION, {'stage': 'past_only_selection_frozen', 'plan_sha256': digest(PLAN),
                     'inner_fit_record_sha256': digest(ROOT / 'reports/bank_xgb_primary_temporal_inner_fit.json'),
                     'prefixes': prefixes, 'selected_rounds': selected,
                     'frozen_threshold': prefixes[str(selected)]['policy']['threshold'],
                     'development_rows_used': 0, 'new_research_fits': 1,
                     'runtime_model_changed': False, 'operational_release_ready': False})
    emit(stage='past_only_selection_frozen', selected_rounds=selected,
         frozen_threshold=prefixes[str(selected)]['policy']['threshold'])


def final():
    plan = specification()
    if stopped():
        emit(stage='stopped_before_final')
        return
    selection = read(SELECTION)
    if (selection['plan_sha256'] != digest(PLAN) or selection['development_rows_used'] != 0
            or selection['selected_rounds'] != choose_prefix(selection['prefixes'])):
        raise ValueError('Past-only selection contract changed')
    if REPORT.exists():
        report = read(REPORT)
        if report['plan_sha256'] != digest(PLAN) or report['selection_sha256'] != digest(SELECTION):
            raise ValueError('Completed research report changed')
        emit(stage='completed_final_not_repeated', new_models_fit=0)
        return
    record = fit(plan, 'final', 'full-fit', selection['selected_rounds'], digest(SELECTION))
    if record is None or stopped():
        return
    x, y, t = inputs('development')
    model = xgb.Booster()
    model.load_model(ROOT / record['artifact_path'])
    scores = model.inplace_predict(x)
    sp = CACHE / 'development-final-scores.npy'
    save_array(sp, scores)
    frozen = evaluate(y, t, scores, plan['targets'], selection['frozen_threshold'])
    diagnostic = evaluate(y, t, scores, plan['targets'], select=True)
    old = read(ROOT / plan['control_record'])
    old_scores = np.load(ROOT / old['score_path'], allow_pickle=False)
    old_model = xgb.Booster()
    old_model.load_model(ROOT / old['artifact_path'])
    if not np.array_equal(old_scores, old_model.inplace_predict(x)):
        raise ValueError('Original control replay differs on new exact raw142 development rows')
    control = evaluate(y, t, old_scores, plan['targets'], select=True)
    if any(control[k] != old[k] for k in ('ap', 'policy', 'diagnostic')):
        raise ValueError('Original control measured outcomes changed')
    search = eligible_policy(y, t, scores, plan['targets'])
    candidate_flag = scores >= diagnostic['policy']['threshold'] if diagnostic['policy']['feasible'] else np.zeros(len(y), dtype=bool)
    control_flag = old_scores >= control['policy']['threshold'] if control['policy']['feasible'] else np.zeros(len(y), dtype=bool)
    positive = y == 1
    exchanges = {
        'lost_tp': int((positive & control_flag & ~candidate_flag).sum()),
        'new_tp': int((positive & ~control_flag & candidate_flag).sum()),
        'removed_fp': int((~positive & control_flag & ~candidate_flag).sum()),
        'new_fp': int((~positive & ~control_flag & candidate_flag).sum()),
    }
    hard = {}
    for name, mask in {
        'no_sender_history': x[:, NAMES.index('sender_all_count_log')] == 0,
        'new_sender_recipient_pair': x[:, NAMES.index('recipient_all_count_log')] == 0,
    }.items():
        positive_mask = positive & mask
        hard[name] = {'positives': int(positive_mask.sum()),
                      'control_detected': int((positive_mask & control_flag).sum()),
                      'candidate_detected': int((positive_mask & candidate_flag).sum())}
    report = {'stage': 'completed_raw142_temporal_candidate_goal_checked',
              'plan_sha256': digest(PLAN), 'selection_sha256': digest(SELECTION),
              'final_fit_record_sha256': digest(ROOT / 'reports/bank_xgb_primary_temporal_final_fit.json'),
              'selected_rounds': selection['selected_rounds'], 'frozen_threshold': selection['frozen_threshold'],
              'development_rows': len(y), 'development_positives': int(y.sum()),
              'score_path': sp.relative_to(ROOT).as_posix(), 'score_sha256': digest(sp),
              'frozen_past_cut_evaluation': frozen, 'development_p90_diagnostic': diagnostic,
              'original142_control': control, 'development_all_goal_threshold_search': search,
              'diagnostic_alert_exchanges': exchanges, 'diagnostic_hard_cases': hard,
              'new_research_fits': 2, 'research_fits_total': plan['prior_research_fits_total'] + 2,
              'research_targets_passed': search['selected'] is not None,
              'frozen_policy_targets_passed': frozen['all_goals_passed'],
              'runtime_model_changed': False, 'operational_release_ready': False,
              'evaluation_limit': plan['evaluation_limit']}
    write(REPORT, report)
    emit(stage=report['stage'], selected_rounds=report['selected_rounds'],
         frozen_cut=frozen['diagnostic'], p90_diagnostic=diagnostic['diagnostic'],
         research_targets_passed=report['research_targets_passed'], new_research_fits=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'inner', 'final', 'guard'))
    args = parser.parse_args()
    with threadpool_limits(limits=8):
        if args.action == 'guard':
            plan = specification()
            emit(stage='immutable_protocol_verified', signatures=len(plan['files_sha256']), new_models_fit=0)
        else:
            globals()[args.action]()
