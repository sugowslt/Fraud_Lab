"""Stage27-45: two all-past fits, rolling past selection, immutable full-model reuse."""
from __future__ import annotations

import argparse
import gc
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from threadpoolctl import threadpool_limits

import bank_xgb_primary_temporal as primary
import bank_xgb_primary_depth_control as reuse
from select_bank_mechanism_policy import array_digest
from select_bank_capacity_policy import eligible_policy

ROOT = primary.ROOT
CACHE = ROOT / 'data/.bank-xgb-primary-rolling-cache'
OUTPUT = ROOT / 'models/bank_window_candidates/xgb-primary-rolling'
PLAN = ROOT / 'reports/bank_xgb_primary_rolling_protocol.json'
SELECTION = ROOT / 'reports/bank_xgb_primary_rolling_selection.json'
REPORT = ROOT / 'reports/bank_xgb_primary_rolling_2022Q1.json'
PRIOR = ROOT / 'data/work-state/stage27-xgb-primary-depth-control-progress-20261011.json'
DESIGN = ROOT / 'data/work-state/stage27-xgb-primary-rolling-learning-next-20261011.md'
PAUSE = ROOT / 'data/work-state/stage27-xgb-primary-rolling-pause.json'
PREFIXES = primary.PREFIXES
read, write, digest, emit = primary.read, primary.write, primary.digest, primary.emit
FOLDS = (
    {'id': 'november', 'fit_end': '20211031', 'development_start': '20211101', 'development_end': '20211130'},
    {'id': 'december', 'fit_end': '20211130', 'development_start': '20211201', 'development_end': '20211231'},
)
EXPECTED = {
    'november-fit': (194380, 259, {'1.0': 11, '2.0': 194, '3.0': 44, '5.0': 10}),
    'november-validation': (86282, 164, {'1.0': 25, '2.0': 86, '3.0': 52, '5.0': 1}),
    'december-fit': (280662, 423, {'1.0': 36, '2.0': 280, '3.0': 96, '5.0': 11}),
    'december-validation': (119678, 277, {'1.0': 62, '2.0': 118, '3.0': 92, '5.0': 5}),
}


def stopped():
    value = read(PAUSE)['stop'] if PAUSE.exists() else False
    if not isinstance(value, bool):
        raise ValueError('Rolling pause must be boolean')
    return primary.stopped() or value


def inputs(block):
    return tuple(np.load(CACHE / f'{block}-{k}.npy', mmap_mode='r', allow_pickle=False)
                 for k in ('x', 'y', 'type'))


def store(block, data):
    x, y, kinds = data
    numeric = [i for i in range(142) if i not in (2, 3)]
    if (x.dtype != np.float32 or x.shape != (len(y), 142) or kinds.shape != y.shape
            or not np.isfinite(x[:, numeric]).all() or not np.isin(y, [0, 1]).all()):
        raise ValueError('Invalid raw142 population')
    for i in (2, 3):
        values = x[:, i]
        finite = values[np.isfinite(values)]
        if np.isinf(values).any() or (finite < 0).any() or (finite != np.floor(finite)).any():
            raise ValueError('Invalid categorical input')
    support = primary.original.v3.old.type_counts(y, kinds)
    if (len(y), int(y.sum()), support) != EXPECTED[block]:
        raise ValueError(f'Frozen source support differs: {block}')
    for k, a in zip(('x', 'y', 'type'), data, strict=True):
        primary.save_array(CACHE / f'{block}-{k}.npy', a)
    return {'rows': len(y), 'positives': int(y.sum()), 'positive_types': support,
            'feature_sha256': array_digest(x), 'target_sha256': array_digest(y, kinds)}


def validate_dates(folds):
    if (len(folds) != 2 or folds[0]['development_end'] >= folds[1]['development_start']
            or any(f['fit_end'] >= f['development_start'] or f['development_start'] > f['development_end']
                   or f['development_end'] >= '20220101' for f in folds)):
        raise ValueError('Past rolling validation must be disjoint and strictly later than fit')


def prepare():
    if stopped():
        emit(stage='stopped_before_rolling_prepare')
        return
    if PLAN.exists():
        specification()
        emit(stage='completed_rolling_prepare_not_repeated', new_models_fit=0)
        return
    start = time.monotonic()
    prior = read(PRIOR)
    guard = primary.guard(prior['files_sha256'])
    previous = read(primary.PLAN)
    base, _, _ = primary.original.specification()
    old_reuse = read(reuse.PLAN)
    if base['parameters'] != old_reuse['parameters'] or base['parameters'] != {**previous['parameters'], 'max_depth': 6}:
        raise ValueError('Original explicit full-model parameters differ')
    validate_dates(FOLDS)
    for p in (primary.original.history.CACHE / 'complete.json', primary.original.v3.CACHE / 'complete.json'):
        if not p.is_file():
            raise ValueError('Existing signed history caches required; no implicit rebuild')
    meta = primary.original.history.prepare()
    primary.original.validate_context_cache(meta)
    extra = np.load(primary.original.history.CACHE / 'extra.npy', mmap_mode='r', allow_pickle=False)
    CACHE.mkdir(exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    populations, processors, ranges = {}, {}, {}
    db = primary.original.v3.old.base.CACHE / 'stage.sqlite'
    con = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
    try:
        for fold in FOLDS:
            start_row = con.execute('SELECT COUNT(*) FROM events WHERE event_date<?', (fold['development_start'],)).fetchone()[0]
            end_row = con.execute('SELECT COUNT(*) FROM events WHERE event_date<=?', (fold['development_end'],)).fetchone()[0]
            data = primary.original.v3.dataset(fold, meta['signature']['base_context'])
            data = primary.original.augment(data, extra, start_row, end_row)
            populations[fold['id'] + '-fit'] = store(fold['id'] + '-fit', data[:3])
            populations[fold['id'] + '-validation'] = store(fold['id'] + '-validation', data[3:6])
            processors[fold['id']] = data[7]
            ranges[fold['id']] = [start_row, end_row]
            emit(stage='rolling_inputs_prepared', fold=fold['id'], fit_rows=start_row, validation_rows=end_row-start_row)
            del data
            gc.collect()
    finally:
        con.close()
    source = dict(prior['files_sha256'])
    paths = [Path(__file__), ROOT / 'scripts/verify_bank_xgb_primary_rolling.py',
             ROOT / 'tests/test_bank_xgb_primary_rolling.py', DESIGN, PRIOR]
    paths += sorted(CACHE.glob('*.npy'))
    for path in paths:
        source[path.relative_to(ROOT).as_posix()] = digest(path)
    plan = {'stage': '27-45_rolling_contract_frozen', 'initial_guard': guard, 'files_sha256': source,
            'folds': list(FOLDS), 'ranges': ranges, 'populations': populations, 'preprocessors': processors,
            'parameters': base['parameters'], 'feature_names': previous['feature_names'],
            'feature_types': previous['feature_types'], 'targets': base['targets'],
            'max_rounds': 800, 'prefixes': list(PREFIXES), 'checkpoint_interval': 50,
            'maximum_new_research_fits': 2, 'prior_research_fits_total': prior['research_fits_total'],
            'reuse_full_model': old_reuse['reuse']['full'], 'final_preprocessor': previous['final_preprocessor'],
            'original_full_record': previous['control_record'],
            'original_full_record_sha256': previous['control_record_sha256'],
            'selection_rule': 'Concatenate nonoverlapping November and December validation in date order; maximize pooled AP; exact ties choose smaller rounds.',
            'cut_rule': 'Freeze pooled past P90/alert2% inclusive-tie threshold before full-model prefix prediction; null means no alerts.',
            'numeric_contract': previous['numeric_contract'], 'environment': previous['environment'],
            'full_model_reuse_contract': old_reuse['native_contract'],
            'development_rows_used_for_selection': 0, 'final_fit_rows': 400340,
            'runtime_model_changed': False, 'operational_release_ready': False,
            'evaluation_limit': previous['evaluation_limit'], 'seconds': round(time.monotonic()-start, 3)}
    write(PLAN, plan)
    emit(stage=plan['stage'], signed_files=len(source), new_models_fit=0)


def specification():
    plan = read(PLAN)
    primary.guard(plan['files_sha256'])
    previous = read(primary.PLAN)
    if (plan['folds'] != list(FOLDS) or plan['parameters'] != {**previous['parameters'], 'max_depth': 6}
            or plan['prefixes'] != list(PREFIXES) or plan['feature_names'] != list(primary.NAMES)
            or plan['feature_types'] != previous['feature_types'] or plan['targets'] != previous['targets']
            or plan['maximum_new_research_fits'] != 2 or plan['max_rounds'] != 800
            or plan['prior_research_fits_total'] != 61 or plan['environment']['xgboost'] != xgb.__version__
            or plan['reuse_full_model'] != read(reuse.PLAN)['reuse']['full']):
        raise ValueError('Frozen rolling learning/reuse contract changed')
    return plan


class Checkpoint(xgb.callback.TrainingCallback):
    def __init__(self, record, path, checkpoint):
        self.record, self.path, self.checkpoint = record, path, checkpoint
        self.started = time.monotonic()

    def after_iteration(self, model, epoch, evals_log):
        rounds, pause = model.num_boosted_rounds(), stopped()
        if rounds % 50 == 0 or rounds == 800 or pause:
            temp = self.checkpoint.with_suffix('.tmp.ubj')
            model.save_model(temp)
            temp.replace(self.checkpoint)
            self.record.update(stage='checkpointed', completed_rounds=rounds, checkpoint_sha256=digest(self.checkpoint))
            write(self.path, self.record)
            emit(stage='rolling_checkpoint', fit=self.record['fit_id'], rounds=rounds,
                 stop=pause, seconds=round(time.monotonic()-self.started, 3))
        return pause


def fit(plan, fit_id):
    block = fit_id + '-fit'
    x, y, _ = inputs(block)
    path = ROOT / f'reports/bank_xgb_primary_rolling_{fit_id}_fit.json'
    checkpoint = OUTPUT / f'{fit_id}-checkpoint.ubj'
    artifact = OUTPUT / f'{fit_id}.ubj'
    signature = {'plan_sha256': digest(PLAN), 'fit_id': fit_id, 'population': plan['populations'][block], 'rounds': 800}
    record = read(path) if path.exists() else {'stage': 'prepared', 'signature': signature, 'fit_id': fit_id,
             'completed_rounds': 0, 'fit_started': False, 'new_research_fits': 0,
             'fit_sample_rate': 1.0, 'training_segments': []}
    if record['signature'] != signature:
        raise ValueError('Preserve old fit: resume signature differs')
    if 'artifact_sha256' in record:
        if digest(artifact) != record['artifact_sha256']:
            raise ValueError('Completed rolling model changed')
        emit(stage='completed_rolling_fit_not_repeated', fit=fit_id, new_models_fit=0)
        return record
    if stopped():
        write(path, record)
        return None
    completed, model = record['completed_rounds'], None
    if completed:
        if digest(checkpoint) != record['checkpoint_sha256']:
            raise ValueError('Rolling checkpoint changed')
        model = xgb.Booster()
        model.load_model(checkpoint)
        if model.num_boosted_rounds() != completed:
            raise ValueError('Checkpoint rounds differ')
        model.set_param(plan['parameters'])
    if completed < 800:
        matrix = xgb.QuantileDMatrix(x, label=y, max_bin=2048, feature_types=plan['feature_types'], enable_categorical=True, nthread=8)
        if stopped():
            write(path, record)
            return None
        if not completed and record['fit_started']:
            raise ValueError('Fit started without checkpoint: investigate, do not silently repeat')
        record.update(fit_started=True, new_research_fits=1)
        write(path, record)
        emit(stage='rolling_fit_started', fit=fit_id, rows=len(y), positives=int(y.sum()), start_round=completed)
        start = time.monotonic()
        model = xgb.train(plan['parameters'], matrix, num_boost_round=800-completed,
                          xgb_model=model, callbacks=[Checkpoint(record, path, checkpoint)])
        record['training_segments'].append({'start_round': completed, 'end_round': model.num_boosted_rounds(), 'seconds': round(time.monotonic()-start, 3)})
        del matrix
    if model.num_boosted_rounds() != 800:
        record['stage'] = 'paused_training'
        write(path, record)
        return None
    config = primary.validate_native_config(model, plan, y, 800)
    native = OUTPUT / f'{fit_id}-native-config.json'
    write(native, config)
    before = model.inplace_predict(x)
    model.save_model(artifact)
    restored = xgb.Booster()
    restored.load_model(artifact)
    after = restored.inplace_predict(x)
    if not np.array_equal(before, after):
        raise ValueError('Serialized predictions differ on actual all fit rows')
    identity = reuse.model_identity(restored, y)
    record.update(stage='completed_fit', completed_rounds=800,
                  artifact_path=artifact.relative_to(ROOT).as_posix(), artifact_sha256=digest(artifact),
                  native_config_path=native.relative_to(ROOT).as_posix(), native_config_sha256=digest(native),
                  fit_prediction_sha256=array_digest(before), serialized_predictions_verified=True, native_identity=identity)
    write(path, record)
    emit(stage='rolling_fit_completed', fit=fit_id, actual_max_depth=identity['actual_max_depth'], rows=len(y))
    return record


def pool(parts):
    if len(parts) != 2:
        raise ValueError('Exactly two chronologically ordered past validation parts required')
    for y, kinds, scores in parts:
        if kinds.shape != y.shape or scores.shape != y.shape:
            raise ValueError('Pool source shapes differ')
    return tuple(np.concatenate([part[i] for part in parts]) for i in range(3))


def selection_contract(selection):
    if (selection['plan_sha256'] != digest(PLAN) or selection['development_rows_used'] != 0
            or selection['selected_rounds'] != primary.choose_prefix(selection['prefixes'])
            or selection['frozen_threshold'] != selection['prefixes'][str(selection['selected_rounds'])]['policy']['threshold']):
        raise ValueError('Frozen past-only rolling selection changed')
    for name, sha in selection['fit_records_sha256'].items():
        if digest(ROOT / f'reports/bank_xgb_primary_rolling_{name}_fit.json') != sha:
            raise ValueError('Selected rolling fit record changed')


def select():
    plan = specification()
    if stopped():
        emit(stage='stopped_before_rolling_selection')
        return
    if SELECTION.exists():
        selection_contract(read(SELECTION))
        emit(stage='completed_rolling_selection_not_repeated', new_models_fit=0)
        return
    models, parts, records = {}, {}, {}
    for fold in FOLDS:
        name = fold['id']
        record = read(ROOT / f'reports/bank_xgb_primary_rolling_{name}_fit.json')
        if record['completed_rounds'] != 800 or digest(ROOT / record['artifact_path']) != record['artifact_sha256']:
            raise ValueError('Complete rolling model required before selection')
        model = xgb.Booster()
        model.load_model(ROOT / record['artifact_path'])
        models[name], parts[name] = model, inputs(name + '-validation')
        records[name] = digest(ROOT / f'reports/bank_xgb_primary_rolling_{name}_fit.json')
    prefixes = {}
    for rounds in PREFIXES:
        if stopped():
            emit(stage='stopped_before_rolling_prefix', rounds=rounds)
            return
        fragments, periods = [], {}
        for fold in FOLDS:
            name = fold['id']
            x, y, kinds = parts[name]
            score = models[name].inplace_predict(x, iteration_range=(0, rounds))
            path = CACHE / f'{name}-{rounds}-scores.npy'
            primary.save_array(path, score)
            periods[name] = {**primary.evaluate(y, kinds, score, plan['targets'], select=True), 'score_sha256': digest(path)}
            fragments.append((y, kinds, score))
        y, kinds, scores = pool(fragments)
        if len(y) != 205960 or int(y.sum()) != 441:
            raise ValueError('Pooled past support differs')
        prefixes[str(rounds)] = {**primary.evaluate(y, kinds, scores, plan['targets'], select=True),
                                 'periods': periods, 'pooled_score_sha256': array_digest(scores)}
        emit(stage='rolling_past_prefix', rounds=rounds, ap=prefixes[str(rounds)]['ap'], recall=prefixes[str(rounds)]['diagnostic']['recall'])
    chosen = primary.choose_prefix(prefixes)
    write(SELECTION, {'stage': 'rolling_past_selection_frozen', 'plan_sha256': digest(PLAN),
                      'fit_records_sha256': records, 'prefixes': prefixes, 'selected_rounds': chosen,
                      'frozen_threshold': prefixes[str(chosen)]['policy']['threshold'],
                      'development_rows_used': 0, 'new_research_fits': 2,
                      'runtime_model_changed': False, 'operational_release_ready': False})
    emit(stage='rolling_past_selection_frozen', selected_rounds=chosen, frozen_threshold=prefixes[str(chosen)]['policy']['threshold'])


def evaluate():
    plan = specification()
    if stopped():
        emit(stage='stopped_before_rolling_development')
        return
    selection = read(SELECTION)
    selection_contract(selection)
    if REPORT.exists():
        report = read(REPORT)
        if report['plan_sha256'] != digest(PLAN) or report['selection_sha256'] != digest(SELECTION):
            raise ValueError('Completed rolling report identity differs')
        emit(stage='completed_rolling_evaluation_not_repeated', new_models_fit=0)
        return
    xf, yf, tf = primary.inputs('full-fit')
    x, y, kinds = primary.inputs('development')
    original = read(ROOT / plan['original_full_record'])
    if (original['signature']['base']['feature_sha256'] != array_digest(xf, x)
            or original['signature']['base']['target_sha256'] != array_digest(yf, y, tf, kinds)
            or plan['final_preprocessor'] != read(primary.PLAN)['final_preprocessor']):
        raise ValueError('Original full142 input/preprocessor identity differs; no third fit authorized')
    source = xgb.Booster()
    source.load_model(ROOT / plan['reuse_full_model']['artifact_path'])
    if reuse.model_identity(source, yf) != plan['reuse_full_model']['native_identity']:
        raise ValueError('Full source identity differs')
    rounds = selection['selected_rounds']
    scores, artifact = reuse.materialize_prefix(source, rounds, xf, x, OUTPUT / f'full-prefix-{rounds}.ubj')
    score_path = CACHE / 'development-selected-scores.npy'
    primary.save_array(score_path, scores)
    frozen = primary.evaluate(y, kinds, scores, plan['targets'], selection['frozen_threshold'])
    diagnostic = primary.evaluate(y, kinds, scores, plan['targets'], select=True)
    old = read(primary.REPORT)
    control = read(reuse.REPORT)
    references = {
        'depth6_800': (np.load(ROOT / plan['reuse_full_model']['score_path'], allow_pickle=False), old['original142_control']),
        'depth3_200': (np.load(ROOT / old['score_path'], allow_pickle=False), old['development_p90_diagnostic']),
        'depth6_200': (np.load(ROOT / control['comparisons']['200']['score_path'], allow_pickle=False), control['comparisons']['200']['development_p90_diagnostic']),
    }
    flag = reuse.subset_flag(scores, diagnostic)
    comparisons = {name: {'diagnostic': measured, 'score_sha256': array_digest(s),
                          'alert_exchange': reuse.exchange(y, reuse.subset_flag(s, measured), flag)}
                   for name, (s, measured) in references.items()}
    hard = {}
    for name, feature in (('no_sender_history', 'sender_all_count_log'), ('new_sender_recipient_pair', 'recipient_all_count_log')):
        mask = (y == 1) & (x[:, primary.NAMES.index(feature)] == 0)
        hard[name] = {'positives': int(mask.sum()), 'detected': int((mask & flag).sum())}
    search = eligible_policy(y, kinds, scores, plan['targets'])
    report = {'stage': '27-45_rolling_selection_goal_checked', 'plan_sha256': digest(PLAN),
              'selection_sha256': digest(SELECTION), 'selected_rounds': rounds, 'frozen_threshold': selection['frozen_threshold'],
              'development_rows': len(y), 'development_positives': int(y.sum()), 'artifact': artifact,
              'score_path': score_path.relative_to(ROOT).as_posix(), 'score_sha256': digest(score_path),
              'frozen_past_cut_evaluation': frozen, 'development_p90_diagnostic': diagnostic,
              'references': comparisons, 'diagnostic_hard_cases': hard, 'all_goal_threshold_search': search,
              'new_research_fits': 2, 'research_fits_total': plan['prior_research_fits_total']+2,
              'research_targets_passed': search['selected'] is not None,
              'frozen_policy_targets_passed': frozen['all_goals_passed'],
              'runtime_model_changed': False, 'operational_release_ready': False, 'evaluation_limit': plan['evaluation_limit']}
    write(REPORT, report)
    emit(stage=report['stage'], rounds=rounds, ap=diagnostic['ap'], precision=diagnostic['diagnostic']['precision'],
         recall=diagnostic['diagnostic']['recall'], goals=report['research_targets_passed'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'november', 'december', 'select', 'evaluate'))
    args = parser.parse_args()
    with threadpool_limits(limits=8):
        if args.action in ('november', 'december'):
            fit(specification(), args.action)
        else:
            globals()[args.action]()


if __name__ == '__main__':
    main()
