"""27-46: native raw142 class weights selected only on two past validation periods."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from threadpoolctl import threadpool_limits

import bank_xgb_primary_rolling as rolling
from select_bank_mechanism_policy import array_digest
from select_bank_capacity_policy import eligible_policy

ROOT = rolling.ROOT
PLAN = ROOT / 'reports/bank_xgb_primary_weighted_protocol.json'
SELECTION = ROOT / 'reports/bank_xgb_primary_weighted_selection.json'
REPORT = ROOT / 'reports/bank_xgb_primary_weighted_2022Q1.json'
PRIOR = ROOT / 'data/work-state/stage27-xgb-primary-rolling-progress-20261011.json'
DESIGN = ROOT / 'data/work-state/stage27-xgb-primary-weighted-learning-next-20261011.md'
PAUSE = ROOT / 'data/work-state/stage27-xgb-primary-weighted-pause.json'
CACHE = ROOT / 'data/.bank-xgb-primary-weighted-cache'
OUTPUT = ROOT / 'models/bank_window_candidates/xgb-primary-weighted'
PREFIXES = rolling.PREFIXES
WEIGHTS = (1, 3, 8)
read, write, digest, emit = rolling.read, rolling.write, rolling.digest, rolling.emit


def stopped():
    value = read(PAUSE)['stop'] if PAUSE.exists() else False
    if not isinstance(value, bool):
        raise ValueError('Weighted pause must be boolean')
    return rolling.primary.stopped() or value


def parameters(plan, weight):
    if weight not in WEIGHTS:
        raise ValueError('Undeclared class weight')
    return {**plan['parameters'], 'scale_pos_weight': weight}


def expected_bias(y, weight):
    """Native automatic intercept: mean for weight1, one Newton intercept for3/8."""
    positive, negative = int(y.sum()), len(y)-int(y.sum())
    if not np.isin(y, [0, 1]).all() or not positive or not negative or weight not in WEIGHTS:
        raise ValueError('Automatic bias requires both binary classes and declared weight')
    if weight == 1:
        return positive/len(y)
    margin = 2*(weight*positive-negative)/(weight*positive+negative)
    return float(1/(1+np.exp(-margin)))


def identity(model, labels, weight, rounds):
    cfg = json.loads(model.save_config())['learner']
    bias = float(json.loads(cfg['learner_model_param']['base_score'])[0])
    trees = model.get_dump(dump_format='json', with_stats=True)
    def depth(node):
        return 0 if 'leaf' in node else 1+max(depth(c) for c in node['children'])
    maximum = max(depth(json.loads(t)) for t in trees)
    if (model.num_features() != 142 or model.num_boosted_rounds() != rounds or len(trees) != rounds
            or maximum > 6 or model.feature_types != ['c' if i in (2, 3) else 'q' for i in range(142)]
            or cfg['objective']['name'] != 'binary:logistic' or cfg['gradient_booster']['name'] != 'gbtree'
            or float(cfg['objective']['reg_loss_param']['scale_pos_weight']) != weight
            or cfg['learner_model_param']['boost_from_average'] != '1'
            or not np.isclose(bias, expected_bias(labels, weight), rtol=2e-6, atol=1e-9)):
        raise ValueError('Native weighted identity/bias/depth/rounds differs')
    return {'rounds': rounds, 'features': 142, 'weight': weight, 'actual_base_score': bias,
            'actual_max_depth': maximum, 'tree_dump_sha256': rolling.reuse.tree_hash(model)}


def validate_config(model, plan, y, weight, rounds):
    cfg = json.loads(model.save_config())
    learner = cfg['learner']
    tree = learner['gradient_booster']['tree_train_param']
    params = parameters(plan, weight)
    for name, native in (('eta', 'learning_rate'), ('lambda', 'reg_lambda'), ('max_depth', 'max_depth'),
                         ('min_child_weight', 'min_child_weight'), ('max_delta_step', 'max_delta_step'),
                         ('max_bin', 'max_bin'), ('subsample', 'subsample'), ('colsample_bytree', 'colsample_bytree')):
        if not np.isclose(float(tree[native]), params[name], rtol=1e-7, atol=0):
            raise ValueError(f'Actual weighted native parameter differs: {native}')
    if (learner['gradient_booster']['gbtree_train_param']['tree_method'] != 'hist'
            or learner['generic_param']['device'] != 'cpu' or int(learner['generic_param']['nthread']) != 8
            or int(learner['generic_param']['seed']) != 42):
        raise ValueError('Weighted CPU/seed/thread contract differs')
    identity(model, y, weight, rounds)
    return cfg


def prepare():
    if stopped():
        emit(stage='stopped_before_weighted_prepare')
        return
    if PLAN.exists():
        specification()
        emit(stage='completed_weighted_prepare_not_repeated', new_models_fit=0)
        return
    previous = read(rolling.PLAN)
    prior = read(PRIOR)
    guard = rolling.primary.guard(prior['files_sha256'])
    audit = ROOT / 'data/work-state/stage27-xgb-primary-weighted-duplicate-audit-20261011.json'
    if read(audit)['matching_weight3_or8_bin2048_parameter_records']:
        raise ValueError('Potential prior exact candidate needs verification before starting a new fit')
    source = dict(prior['files_sha256'])
    paths = [PRIOR, DESIGN, Path(__file__), ROOT / 'scripts/verify_bank_xgb_primary_weighted.py',
             ROOT / 'tests/test_bank_xgb_primary_weighted.py', audit,
             ROOT / 'data/work-state/stage27-xgb-primary-weighted-bias-fixture-20261011.json']
    paths += list((ROOT / 'data/work-state').glob('stage27-xgb-primary-weighted-bias-fixture-w*.ubj'))
    for p in paths:
        source[p.relative_to(ROOT).as_posix()] = digest(p)
    CACHE.mkdir(exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    references = {name: read(ROOT / f'reports/bank_xgb_primary_rolling_{name}_fit.json')
                  for name in ('november', 'december')}
    plan = {'stage': '27-46_weighted_contract_frozen', 'files_sha256': source, 'initial_guard': guard,
            'rolling_protocol_sha256': digest(rolling.PLAN), 'folds': previous['folds'],
            'populations': previous['populations'], 'preprocessors': previous['preprocessors'],
            'parameters': previous['parameters'], 'feature_names': previous['feature_names'],
            'feature_types': previous['feature_types'], 'targets': previous['targets'],
            'weights': list(WEIGHTS), 'new_weights': [3, 8], 'prefixes': list(PREFIXES),
            'max_rounds': 800, 'maximum_new_research_fits': 5, 'prior_research_fits_total': 63,
            'weight1_reference_fits': references, 'reuse_full_model': previous['reuse_full_model'],
            'final_preprocessor': previous['final_preprocessor'], 'original_full_record': previous['original_full_record'],
            'selection_rule': 'Exclude null P90/alert2% cuts; maximize pooled past minimum observed-type recall, then overall recall, AP, smaller weight, smaller rounds.',
            'cut_rule': 'Inclusive-tie pooled past P90/alert2% threshold frozen before final fit or development prediction.',
            'numeric_contract': {'input': 'Existing immutable float32 raw142; categories2/3 with fit-only vocabulary.',
              'matrix': 'QuantileDMatrix fit-only max_bin2048; no validation matrix in training.',
              'weights': 'Only native scale_pos_weight3/8; no row weights or base_margin.',
              'bias': 'Automatic boost_from_average1: weight1 positive fraction; weight3/8 sigmoid(2*(w*positive-negative)/(w*positive+negative)), verified native fixture.',
              'evaluation': 'Original unweighted validation labels; one original row one contribution.',
              'selection': 'Past only; no development labels/scores in selection or tie breaking.'},
            'environment': previous['environment'], 'evaluation_limit': previous['evaluation_limit'],
            'runtime_model_changed': False, 'operational_release_ready': False}
    write(PLAN, plan)
    emit(stage=plan['stage'], signed_files=len(source), new_models_fit=0)


def specification():
    plan = read(PLAN)
    rolling.primary.guard(plan['files_sha256'])
    previous = read(rolling.PLAN)
    if (plan['rolling_protocol_sha256'] != digest(rolling.PLAN) or plan['parameters'] != previous['parameters']
            or plan['weights'] != list(WEIGHTS) or plan['new_weights'] != [3, 8] or plan['prefixes'] != list(PREFIXES)
            or plan['feature_names'] != list(rolling.primary.NAMES) or plan['targets'] != previous['targets']
            or plan['maximum_new_research_fits'] != 5 or plan['prior_research_fits_total'] != 63
            or plan['environment']['xgboost'] != xgb.__version__):
        raise ValueError('Frozen class weight/input/selection contract differs')
    return plan


class Checkpoint(xgb.callback.TrainingCallback):
    def __init__(self, record, path, checkpoint, total):
        self.record, self.path, self.checkpoint, self.total = record, path, checkpoint, total
        self.started = time.monotonic()

    def after_iteration(self, model, epoch, evals_log):
        rounds, pause = model.num_boosted_rounds(), stopped()
        if rounds % 50 == 0 or rounds == self.total or pause:
            temp = self.checkpoint.with_suffix('.tmp.ubj')
            model.save_model(temp)
            temp.replace(self.checkpoint)
            self.record.update(stage='checkpointed', completed_rounds=rounds, checkpoint_sha256=digest(self.checkpoint))
            write(self.path, self.record)
            emit(stage='weighted_checkpoint', fit=self.record['fit_id'], rounds=rounds, stop=pause,
                 seconds=round(time.monotonic()-self.started, 3))
        return pause


def fit(plan, fit_id, block, weight, rounds=800, selection_sha256=None):
    x, y, _ = rolling.primary.inputs(block) if block == 'full-fit' else rolling.inputs(block)
    population = read(rolling.primary.PLAN)['populations'][block] if block == 'full-fit' else plan['populations'][block]
    path = ROOT / f'reports/bank_xgb_primary_weighted_{fit_id}_fit.json'
    checkpoint, artifact = OUTPUT / f'{fit_id}-checkpoint.ubj', OUTPUT / f'{fit_id}.ubj'
    sig = {'plan_sha256': digest(PLAN), 'fit_id': fit_id, 'block': block, 'weight': weight, 'rounds': rounds,
           'population': population, 'selection_sha256': selection_sha256}
    record = read(path) if path.exists() else {'signature': sig, 'fit_id': fit_id, 'stage': 'prepared',
             'completed_rounds': 0, 'fit_started': False, 'new_research_fits': 0, 'fit_sample_rate': 1.0, 'training_segments': []}
    if record['signature'] != sig:
        raise ValueError('Preserve fit: weighted resume signature differs')
    if 'artifact_sha256' in record:
        if digest(artifact) != record['artifact_sha256']:
            raise ValueError('Completed weighted artifact changed')
        emit(stage='completed_weighted_fit_not_repeated', fit=fit_id, new_models_fit=0)
        return record
    if stopped():
        write(path, record)
        return None
    completed, model = record['completed_rounds'], None
    if completed:
        if digest(checkpoint) != record['checkpoint_sha256']:
            raise ValueError('Weighted checkpoint changed')
        model = xgb.Booster()
        model.load_model(checkpoint)
        if model.num_boosted_rounds() != completed:
            raise ValueError('Weighted checkpoint round mismatch')
        model.set_param(parameters(plan, weight))
    if completed < rounds:
        if not completed and record['fit_started']:
            raise ValueError('Fit started without checkpoint: investigate instead of refitting')
        matrix = xgb.QuantileDMatrix(x, label=y, max_bin=2048, feature_types=plan['feature_types'], enable_categorical=True, nthread=8)
        if stopped():
            write(path, record)
            return None
        record.update(fit_started=True, new_research_fits=1)
        write(path, record)
        emit(stage='weighted_fit_started', fit=fit_id, rows=len(y), positives=int(y.sum()), weight=weight, start_round=completed)
        start = time.monotonic()
        model = xgb.train(parameters(plan, weight), matrix, num_boost_round=rounds-completed,
                          xgb_model=model, callbacks=[Checkpoint(record, path, checkpoint, rounds)])
        record['training_segments'].append({'start_round': completed, 'end_round': model.num_boosted_rounds(), 'seconds': round(time.monotonic()-start, 3)})
        del matrix
    if model.num_boosted_rounds() != rounds:
        record['stage'] = 'paused_training'
        write(path, record)
        return None
    native = OUTPUT / f'{fit_id}-native-config.json'
    write(native, validate_config(model, plan, y, weight, rounds))
    before = model.inplace_predict(x)
    model.save_model(artifact)
    restored = xgb.Booster()
    restored.load_model(artifact)
    if not np.array_equal(before, restored.inplace_predict(x)):
        raise ValueError('Weighted serialized predictions differ on all fit rows')
    record.update(stage='completed_fit', completed_rounds=rounds, native_identity=identity(restored, y, weight, rounds),
                  artifact_path=artifact.relative_to(ROOT).as_posix(), artifact_sha256=digest(artifact),
                  native_config_path=native.relative_to(ROOT).as_posix(), native_config_sha256=digest(native),
                  fit_prediction_sha256=array_digest(before), serialized_predictions_verified=True)
    write(path, record)
    emit(stage='weighted_fit_completed', fit=fit_id, weight=weight, actual_max_depth=record['native_identity']['actual_max_depth'])
    return record


def choose(records):
    expected = {f'{w}-{r}' for w in WEIGHTS for r in PREFIXES}
    if set(records) != expected:
        raise ValueError('All18 predeclared past candidate evaluations required')
    feasible = {key: item for key, item in records.items() if item['policy']['threshold'] is not None}
    if not feasible:
        raise ValueError('No past P90/alert2% candidate; preserve failure rather than relax policy')
    def key(item):
        w, rounds = map(int, item[0].split('-'))
        result = item[1]['diagnostic']
        return (min(t['recall'] for t in result['subtypes'].values()), result['recall'], item[1]['ap'], -w, -rounds)
    return max(feasible.items(), key=key)[0]


def selection_contract(selection):
    if (selection['plan_sha256'] != digest(PLAN) or selection['development_rows_used'] != 0
            or selection['selected_key'] != choose(selection['candidates'])
            or selection['frozen_threshold'] != selection['candidates'][selection['selected_key']]['policy']['threshold']
            or [selection['selected_weight'], selection['selected_rounds']] != list(map(int, selection['selected_key'].split('-')))):
        raise ValueError('Past-only weighted choice/cut contract differs')
    for path, sha in selection['fit_records_sha256'].items():
        if digest(ROOT / path) != sha:
            raise ValueError('Selected weighted source fit record changed')


def select():
    plan = specification()
    if stopped():
        emit(stage='stopped_before_weighted_selection')
        return
    if SELECTION.exists():
        selection_contract(read(SELECTION))
        emit(stage='completed_weighted_selection_not_repeated', new_models_fit=0)
        return
    models, fit_shas = {}, {}
    for w in WEIGHTS:
        for fold in plan['folds']:
            name = fold['id']
            path = (ROOT / f'reports/bank_xgb_primary_rolling_{name}_fit.json' if w == 1
                    else ROOT / f'reports/bank_xgb_primary_weighted_w{w}-{name}_fit.json')
            record = read(path)
            if record['completed_rounds'] != 800 or digest(ROOT / record['artifact_path']) != record['artifact_sha256']:
                raise ValueError('Complete signed past models required before selection')
            model = xgb.Booster()
            model.load_model(ROOT / record['artifact_path'])
            models[w, name] = model
            fit_shas[path.relative_to(ROOT).as_posix()] = digest(path)
    candidates = {}
    for w in WEIGHTS:
        for rounds in PREFIXES:
            if stopped():
                emit(stage='stopped_before_weighted_prefix', weight=w, rounds=rounds)
                return
            fragments, periods = [], {}
            for fold in plan['folds']:
                name = fold['id']
                x, y, kinds = rolling.inputs(name+'-validation')
                score = models[w, name].inplace_predict(x, iteration_range=(0, rounds))
                path = CACHE / f'w{w}-{name}-{rounds}-scores.npy'
                rolling.primary.save_array(path, score)
                periods[name] = {**rolling.primary.evaluate(y, kinds, score, plan['targets'], select=True), 'score_sha256': digest(path)}
                fragments.append((y, kinds, score))
            y, kinds, score = rolling.pool(fragments)
            candidates[f'{w}-{rounds}'] = {**rolling.primary.evaluate(y, kinds, score, plan['targets'], select=True),
                                         'periods': periods, 'pooled_score_sha256': array_digest(score)}
            result = candidates[f'{w}-{rounds}']
            emit(stage='weighted_past_prefix', weight=w, rounds=rounds, ap=result['ap'], recall=result['diagnostic']['recall'],
                 minimum_type_recall=min(t['recall'] for t in result['diagnostic']['subtypes'].values()))
    selected = choose(candidates)
    w, rounds = map(int, selected.split('-'))
    write(SELECTION, {'stage': 'weighted_past_selection_frozen', 'plan_sha256': digest(PLAN), 'candidates': candidates,
                      'selected_key': selected, 'selected_weight': w, 'selected_rounds': rounds,
                      'frozen_threshold': candidates[selected]['policy']['threshold'], 'fit_records_sha256': fit_shas,
                      'development_rows_used': 0, 'new_research_fits': 4})
    emit(stage='weighted_past_selection_frozen', selected=selected, frozen_threshold=candidates[selected]['policy']['threshold'])


def evaluate():
    plan = specification()
    if stopped():
        emit(stage='stopped_before_weighted_final')
        return
    selection = read(SELECTION)
    selection_contract(selection)
    if REPORT.exists():
        report = read(REPORT)
        if report['plan_sha256'] != digest(PLAN) or report['selection_sha256'] != digest(SELECTION):
            raise ValueError('Completed weighted report differs')
        emit(stage='completed_weighted_final_not_repeated', new_models_fit=0)
        return
    w, rounds = selection['selected_weight'], selection['selected_rounds']
    xf, yf, tf = rolling.primary.inputs('full-fit')
    x, y, kinds = rolling.primary.inputs('development')
    original = read(ROOT / plan['original_full_record'])
    if (original['signature']['base']['feature_sha256'] != array_digest(xf, x)
            or original['signature']['base']['target_sha256'] != array_digest(yf, y, tf, kinds)):
        raise ValueError('Full original142 fit/development identity differs')
    final_record = None
    if w == 1:
        source = xgb.Booster()
        source.load_model(ROOT / plan['reuse_full_model']['artifact_path'])
        scores, artifact = rolling.reuse.materialize_prefix(source, rounds, xf, x, OUTPUT/f'full-w1-prefix-{rounds}.ubj')
        new_fits = 4
    else:
        record = fit(plan, f'full-w{w}', 'full-fit', w, rounds, digest(SELECTION))
        if record is None or stopped():
            return
        model = xgb.Booster()
        model.load_model(ROOT / record['artifact_path'])
        scores = model.inplace_predict(x)
        artifact = {key: record[key] for key in ('artifact_path', 'artifact_sha256', 'native_identity')}
        final_record = ROOT / f'reports/bank_xgb_primary_weighted_full-w{w}_fit.json'
        new_fits = 5
    score_path = CACHE / 'development-selected-scores.npy'
    rolling.primary.save_array(score_path, scores)
    frozen = rolling.primary.evaluate(y, kinds, scores, plan['targets'], selection['frozen_threshold'])
    measured = rolling.primary.evaluate(y, kinds, scores, plan['targets'], select=True)
    flag = rolling.reuse.subset_flag(scores, measured)
    prior = read(rolling.REPORT)
    references = {}
    paths = {'depth6_800': plan['reuse_full_model']['score_path'], 'depth3_200': read(rolling.primary.REPORT)['score_path'],
             'depth6_200': read(rolling.reuse.REPORT)['comparisons']['200']['score_path']}
    for name, path in paths.items():
        values = np.load(ROOT/path, allow_pickle=False)
        old = prior['references'][name]['diagnostic']
        references[name] = {'diagnostic': old, 'score_sha256': array_digest(values),
                            'alert_exchange': rolling.reuse.exchange(y, rolling.reuse.subset_flag(values, old), flag)}
    hard = {}
    for name, feature in (('no_sender_history', 'sender_all_count_log'), ('new_sender_recipient_pair', 'recipient_all_count_log')):
        mask = (y == 1) & (x[:, plan['feature_names'].index(feature)] == 0)
        hard[name] = {'positives': int(mask.sum()), 'detected': int((mask & flag).sum())}
    search = eligible_policy(y, kinds, scores, plan['targets'])
    report = {'stage': '27-46_weighted_candidate_goal_checked', 'plan_sha256': digest(PLAN), 'selection_sha256': digest(SELECTION),
              'selected_weight': w, 'selected_rounds': rounds, 'frozen_threshold': selection['frozen_threshold'],
              'artifact': artifact, 'score_path': score_path.relative_to(ROOT).as_posix(), 'score_sha256': digest(score_path),
              'final_fit_record_sha256': digest(final_record) if final_record else None,
              'development_rows': len(y), 'development_positives': int(y.sum()), 'frozen_past_cut_evaluation': frozen,
              'development_p90_diagnostic': measured, 'references': references, 'diagnostic_hard_cases': hard,
              'all_goal_threshold_search': search, 'research_targets_passed': search['selected'] is not None,
              'frozen_policy_targets_passed': frozen['all_goals_passed'], 'new_research_fits': new_fits,
              'research_fits_total': 63+new_fits, 'runtime_model_changed': False, 'operational_release_ready': False,
              'evaluation_limit': plan['evaluation_limit']}
    write(REPORT, report)
    emit(stage=report['stage'], weight=w, rounds=rounds, ap=measured['ap'], precision=measured['diagnostic']['precision'],
         recall=measured['diagnostic']['recall'], goals=report['research_targets_passed'], new_research_fits=new_fits)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=('prepare', 'fit', 'select', 'evaluate'))
    p.add_argument('--weight', type=int, choices=(3,8))
    p.add_argument('--fold', choices=('november','december'))
    a = p.parse_args()
    with threadpool_limits(limits=8):
        if a.action == 'fit':
            if a.weight is None or a.fold is None:
                p.error('fit needs --weight and --fold')
            fit(specification(), f'w{a.weight}-{a.fold}', a.fold+'-fit', a.weight)
        else:
            globals()[a.action]()


if __name__ == '__main__':
    main()
