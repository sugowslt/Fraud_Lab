"""27-44: reuse immutable depth6 raw142 prefixes; never fit a research model."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from threadpoolctl import threadpool_limits

import bank_peer_fusion_data as warm_source
import bank_xgb_primary_temporal as primary
from select_bank_capacity_policy import eligible_policy
from select_bank_mechanism_policy import array_digest

ROOT = primary.ROOT
PRIOR = ROOT / 'data/work-state/stage27-xgb-primary-temporal-progress-20261011.json'
DESIGN = ROOT / 'data/work-state/stage27-xgb-primary-depth-control-next-20261011.md'
PLAN = ROOT / 'reports/bank_xgb_primary_depth_control_protocol.json'
SELECTION = ROOT / 'reports/bank_xgb_primary_depth_control_selection.json'
REPORT = ROOT / 'reports/bank_xgb_primary_depth_control_2022Q1.json'
VERIFICATION = ROOT / 'reports/bank_xgb_primary_depth_control_verification.json'
WARMUP = ROOT / 'reports/bank_peer_fusion_warmup_2021Q4.json'
CACHE = ROOT / 'data/.bank-xgb-primary-depth-control-cache'
OUTPUT = ROOT / 'models/bank_window_candidates/xgb-primary-depth-control'
PREFIXES = primary.PREFIXES
read, write, digest, emit = primary.read, primary.write, primary.digest, primary.emit


def tree_hash(model):
    value = model.get_dump(dump_format='json', with_stats=True)
    return hashlib.sha256(json.dumps(value, separators=(',', ':')).encode('utf-8')).hexdigest()


def model_identity(model, fit_labels, expected_rounds=800):
    config = json.loads(model.save_config())['learner']
    bias = float(json.loads(config['learner_model_param']['base_score'])[0])
    def depth(node):
        return 0 if 'leaf' in node else 1 + max(depth(c) for c in node['children'])
    trees = model.get_dump(dump_format='json', with_stats=True)
    maximum = max(depth(json.loads(t)) for t in trees)
    if (model.num_features() != 142 or model.num_boosted_rounds() != expected_rounds
            or len(trees) != expected_rounds or maximum > 6
            or model.feature_types != ['c' if i in (2, 3) else 'q' for i in range(142)]
            or config['objective']['name'] != 'binary:logistic'
            or config['gradient_booster']['name'] != 'gbtree'
            or config['learner_model_param']['boost_from_average'] != '1'
            or not np.isclose(bias, fit_labels.mean(), rtol=2e-6, atol=1e-9)):
        raise ValueError('Reused native raw142 feature/round/objective/bias/depth identity differs')
    return {'features': model.num_features(), 'rounds': model.num_boosted_rounds(),
            'actual_max_depth': maximum, 'actual_base_score': bias,
            'objective': config['objective']['name'], 'booster': config['gradient_booster']['name'],
            'feature_types': model.feature_types, 'tree_dump_sha256': tree_hash(model)}


def records():
    original_plan = read(primary.original.PLAN)
    warm = read(WARMUP)
    full = read(ROOT / primary.read(primary.PLAN)['control_record'])
    return original_plan, warm, full


def validate_record_contract(original_plan, warm, full, primary_plan, fusion_plan):
    if (warm['stage'] != 'completed_fusion_warmup'
            or warm['fit_rows'] != 92369 or warm['fit_positives'] != 91
            or warm['prediction_rows'] != 307971 or warm['prediction_positives'] != 609
            or warm['signature']['block']['base_fit_end'] != '20210930'
            or warm['signature']['block']['prediction_start'] != '20211001'
            or warm['signature']['block']['prediction_end'] != '20211231'
            or warm['signature']['source_population'] != primary_plan['inner_preprocessor']
            or warm['signature']['feature_names'][:142] != primary_plan['feature_names']
            or original_plan['parameters'] != fusion_plan['base_supervised']['parameters']
            or original_plan['parameters'] != {**primary_plan['parameters'], 'max_depth': 6}
            or original_plan['rounds'] != 800
            or full['stage'] != 'completed_window_history_unit'
            or full['fit_rows'] != 400340 or full['development_rows'] != 385429
            or full['signature']['base']['population'] != primary_plan['final_preprocessor']
            or full['signature']['feature_names'] != primary_plan['feature_names']
            or full['signature']['base']['fold'] != primary_plan['outer_fold']
            or full['signature']['base']['configuration']['parameters'] != original_plan['parameters']
            or full['completed_rounds'] != 800 or full['fit_sample_rate'] != 1.0
            or not full['serialized_predictions_verified']):
        raise ValueError('Immutable depth6 temporal/full-past parameter/preprocessor contract differs')
    head = warm['models']['history142']
    if (head['stage'] != 'completed' or head['fit_rows'] != 92369 or head['fit_positives'] != 91
            or head['completed_rounds'] != 800 or not head['serialized_predictions_verified']
            or warm['signature']['environment']['xgboost'] != xgb.__version__
            or full['signature']['base']['environment']['xgboost'] != xgb.__version__):
        raise ValueError('Completed warmup/native environment identity differs')
    return head


def prepare():
    if primary.stopped():
        emit(stage='stopped_before_depth_control_prepare')
        return
    if PLAN.exists():
        plan = specification()
        emit(stage='completed_depth_control_preparation_not_repeated', signed_files=len(plan['files_sha256']), new_models_fit=0)
        return
    start = time.monotonic()
    prior = read(PRIOR)
    initial_guard = primary.guard(prior['files_sha256'])
    primary_plan = primary.specification()
    fusion_plan, _, _, _, data, expected = warm_source.load_block('20211001')
    original_plan, warm, full = records()
    head = validate_record_contract(original_plan, warm, full, primary_plan, fusion_plan)
    expected.update(runner_code_sha256=digest(ROOT / 'scripts/prepare_bank_peer_fusion_warmup.py'),
                    checkpoint_restore_code_sha256=digest(primary.original.__file__),
                    normal_code_sha256=digest(warm_source.experiment.normal.__file__))
    if expected != warm['signature']:
        raise ValueError('Original194-dimensional warmup signature differs')
    xf, yf, tf, xd, yd, td, _, _ = data
    for name, actual in (('inner-fit', (xf[:, :142], yf, tf)),
                        ('inner-validation', (xd[:, :142], yd, td))):
        stored = primary.inputs(name)
        if any(not np.array_equal(a, b, equal_nan=True) if a.dtype.kind == 'f'
               else not np.array_equal(a, b) for a, b in zip(actual, stored, strict=True)):
            raise ValueError('Exact warmup142 input/target reconstruction differs')
    full_x, full_y, full_t = primary.inputs('full-fit')
    dev_x, dev_y, dev_t = primary.inputs('development')
    base = full['signature']['base']
    if (base['feature_sha256'] != array_digest(full_x, dev_x)
            or base['target_sha256'] != array_digest(full_y, dev_y, full_t, dev_t)):
        raise ValueError('Original full-past142 feature/target identity differs')
    reuse = {}
    for key, record, labels, x in (('inner', head, yf, xd[:, :142]), ('full', full, full_y, dev_x)):
        for field in ('artifact', 'score'):
            if digest(ROOT / record[field + '_path']) != record[field + '_sha256']:
                raise ValueError('Immutable native source artifact/score changed')
        model = xgb.Booster()
        model.load_model(ROOT / record['artifact_path'])
        identity = model_identity(model, labels)
        values = model.inplace_predict(x)
        if not np.array_equal(values, np.load(ROOT / record['score_path'], allow_pickle=False)):
            raise ValueError('Native800 source scores differ on exact temporal input')
        reuse[key] = {'artifact_path': record['artifact_path'], 'artifact_sha256': record['artifact_sha256'],
                      'score_path': record['score_path'], 'score_sha256': record['score_sha256'],
                      'native_identity': identity}
    del data, xf, xd
    gc.collect()
    source_files = dict(prior['files_sha256'])
    for path in (Path(__file__), ROOT / 'scripts/verify_bank_xgb_primary_depth_control.py',
                 ROOT / 'tests/test_bank_xgb_primary_depth_control.py', PRIOR, DESIGN):
        source_files[path.relative_to(ROOT).as_posix()] = digest(path)
    plan = {'stage': '27-44_depth6_reuse_contract_frozen', 'initial_guard': initial_guard,
            'files_sha256': source_files, 'primary_protocol_sha256': digest(primary.PLAN),
            'warmup_record_sha256': digest(WARMUP),
            'original142_record_sha256': digest(ROOT / primary_plan['control_record']),
            'design_sha256': digest(DESIGN), 'feature_names': primary_plan['feature_names'],
            'parameters': original_plan['parameters'], 'prefixes': list(PREFIXES),
            'targets': primary_plan['targets'], 'populations': primary_plan['populations'],
            'inner_fold': primary_plan['inner_fold'], 'outer_fold': primary_plan['outer_fold'],
            'reuse': reuse, 'same_round_control': 200,
            'selection_rule': 'Past2021Q4 AP maximum over50/100/200/400/600/800; exact ties choose smaller rounds.',
            'development_comparisons': 'Predeclared200-round control and depth6 past-AP-selected prefix; deduplicate equal rounds.',
            'threshold_rule': 'Each comparison freezes its2021Q4 P90/alert2% threshold before any new development score.',
            'native_contract': 'Original142 NumPy float32 input, categorical2/3; unchanged per-source fit-only bias, firstKtrees/order/stats and serialization. Original explicit parameters match; unavailable original native defaults are not asserted equal.',
            'maximum_new_research_fits': 0, 'new_models_fit': 0,
            'research_fits_total': prior['research_fits_total'], 'environment': primary_plan['environment'],
            'runtime_model_changed': False, 'operational_release_ready': False,
            'evaluation_limit': primary_plan['evaluation_limit'], 'seconds': round(time.monotonic() - start, 3)}
    write(PLAN, plan)
    emit(stage=plan['stage'], signed_files=len(source_files), reused_native_models=2, new_models_fit=0)


def specification():
    plan = read(PLAN)
    primary.guard(plan['files_sha256'])
    previous = read(primary.PLAN)
    if (plan['primary_protocol_sha256'] != digest(primary.PLAN)
            or plan['parameters'] != {**previous['parameters'], 'max_depth': 6}
            or plan['feature_names'] != previous['feature_names'] or plan['targets'] != previous['targets']
            or plan['prefixes'] != list(PREFIXES) or plan['same_round_control'] != 200
            or plan['maximum_new_research_fits'] != 0 or plan['research_fits_total'] != 61
            or plan['environment']['xgboost'] != xgb.__version__):
        raise ValueError('Frozen depth-control reuse/selection/fit-count contract differs')
    return plan


def selection_contract(selection):
    if (selection['plan_sha256'] != digest(PLAN) or selection['development_rows_used'] != 0
            or selection['selected_rounds'] != primary.choose_prefix(selection['prefixes'])
            or selection['comparison_rounds'] != sorted({200, selection['selected_rounds']})
            or selection['frozen_thresholds'] != {str(r): selection['prefixes'][str(r)]['policy']['threshold']
                                                 for r in selection['comparison_rounds']}):
        raise ValueError('Past-only depth6 selection/cuts changed')


def select():
    if primary.stopped():
        emit(stage='stopped_before_depth_control_selection')
        return
    plan = specification()
    if SELECTION.exists():
        selection_contract(read(SELECTION))
        emit(stage='completed_depth_control_selection_not_repeated', new_models_fit=0)
        return
    x, y, kinds = primary.inputs('inner-validation')
    model = xgb.Booster()
    model.load_model(ROOT / plan['reuse']['inner']['artifact_path'])
    CACHE.mkdir(exist_ok=True)
    prefixes = {}
    for rounds in PREFIXES:
        if primary.stopped():
            emit(stage='stopped_before_depth_control_prefix', rounds=rounds)
            return
        scores = model.inplace_predict(x, iteration_range=(0, rounds))
        path = CACHE / f'past-{rounds}-scores.npy'
        if path.exists() and not np.array_equal(np.load(path, allow_pickle=False), scores):
            raise ValueError('Preserve old prefix: stored predictions changed')
        primary.save_array(path, scores)
        measured = primary.evaluate(y, kinds, scores, plan['targets'], select=True)
        prefixes[str(rounds)] = {**measured, 'score_sha256': digest(path)}
        emit(stage='depth6_past_prefix', rounds=rounds, ap=measured['ap'],
             precision=measured['diagnostic']['precision'], recall=measured['diagnostic']['recall'])
    chosen = primary.choose_prefix(prefixes)
    comparisons = sorted({200, chosen})
    selection = {'stage': 'depth6_past_only_selection_frozen', 'plan_sha256': digest(PLAN),
                 'prefixes': prefixes, 'selected_rounds': chosen, 'comparison_rounds': comparisons,
                 'frozen_thresholds': {str(r): prefixes[str(r)]['policy']['threshold'] for r in comparisons},
                 'development_rows_used': 0, 'new_models_fit': 0,
                 'runtime_model_changed': False, 'operational_release_ready': False}
    write(SELECTION, selection)
    emit(stage=selection['stage'], selected_rounds=chosen, comparisons=comparisons,
         frozen_thresholds=selection['frozen_thresholds'], new_models_fit=0)


def subset_flag(scores, measured):
    cut = measured['policy']['threshold']
    return scores >= cut if cut is not None else np.zeros(len(scores), dtype=bool)


def exchange(y, old_flag, new_flag):
    positive = y == 1
    return {'lost_tp': int((positive & old_flag & ~new_flag).sum()),
            'new_tp': int((positive & ~old_flag & new_flag).sum()),
            'removed_fp': int((~positive & old_flag & ~new_flag).sum()),
            'new_fp': int((~positive & ~old_flag & new_flag).sum())}


def materialize_prefix(source_model, rounds, fit_x, dev_x, path):
    """No training: keep actual firstK trees, bias and all-row predictions."""
    prefix = source_model[:rounds]
    source_trees = source_model.get_dump(dump_format='json', with_stats=True)[:rounds]
    if prefix.get_dump(dump_format='json', with_stats=True) != source_trees:
        raise ValueError('Sliced native prefix changes original trees or statistics')
    before_config = json.loads(source_model.save_config())['learner']['learner_model_param']
    prefix_config = json.loads(prefix.save_config())['learner']['learner_model_param']
    if prefix_config['base_score'] != before_config['base_score']:
        raise ValueError('Sliced prefix changes original bias')
    if path.exists():
        restored = xgb.Booster()
        restored.load_model(path)
        if restored.get_dump(dump_format='json', with_stats=True) != source_trees:
            raise ValueError('Preserve existing prefix: serialized trees differ')
    else:
        prefix.save_model(path)
        restored = xgb.Booster()
        restored.load_model(path)
    fit_scores = source_model.inplace_predict(fit_x, iteration_range=(0, rounds))
    dev_scores = source_model.inplace_predict(dev_x, iteration_range=(0, rounds))
    if (not np.array_equal(fit_scores, restored.inplace_predict(fit_x))
            or not np.array_equal(dev_scores, restored.inplace_predict(dev_x))
            or restored.num_boosted_rounds() != rounds or restored.num_features() != 142
            or restored.feature_types != source_model.feature_types
            or restored.get_dump(dump_format='json', with_stats=True) != source_trees):
        raise ValueError('Prefix serialization differs on complete fit/development rows')
    return dev_scores, {'rounds': rounds, 'artifact_path': path.relative_to(ROOT).as_posix(),
                        'artifact_sha256': digest(path), 'tree_dump_sha256': tree_hash(restored),
                        'fit_predictions_sha256': array_digest(fit_scores),
                        'serialized_all_fit_rows_verified': len(fit_scores),
                        'serialized_all_development_rows_verified': len(dev_scores),
                        'first_original_trees_unchanged': True, 'new_models_fit': 0}


def evaluate():
    if primary.stopped():
        emit(stage='stopped_before_depth_control_evaluation')
        return
    plan = specification()
    selection = read(SELECTION)
    selection_contract(selection)
    if REPORT.exists():
        report = read(REPORT)
        if report['plan_sha256'] != digest(PLAN) or report['selection_sha256'] != digest(SELECTION):
            raise ValueError('Completed depth-control report identity changed')
        emit(stage='completed_depth_control_evaluation_not_repeated', new_models_fit=0)
        return
    start = time.monotonic()
    full_x, _, _ = primary.inputs('full-fit')
    x, y, kinds = primary.inputs('development')
    source = xgb.Booster()
    source.load_model(ROOT / plan['reuse']['full']['artifact_path'])
    old = read(primary.REPORT)
    old_scores = np.load(ROOT / plan['reuse']['full']['score_path'], allow_pickle=False)
    shallow_scores = np.load(ROOT / old['score_path'], allow_pickle=False)
    old_flag = subset_flag(old_scores, old['original142_control'])
    shallow_flag = subset_flag(shallow_scores, old['development_p90_diagnostic'])
    positive = y == 1
    OUTPUT.mkdir(parents=True, exist_ok=True)
    comparisons = {}
    for rounds in selection['comparison_rounds']:
        if primary.stopped():
            emit(stage='stopped_before_depth_control_comparison', rounds=rounds)
            return
        path = OUTPUT / f'prefix-{rounds}.ubj'
        scores, artifact = materialize_prefix(source, rounds, full_x, x, path)
        sp = CACHE / f'development-{rounds}-scores.npy'
        if sp.exists() and not np.array_equal(np.load(sp, allow_pickle=False), scores):
            raise ValueError('Preserve existing development prefix score evidence')
        primary.save_array(sp, scores)
        frozen = primary.evaluate(y, kinds, scores, plan['targets'], selection['frozen_thresholds'][str(rounds)])
        diagnostic = primary.evaluate(y, kinds, scores, plan['targets'], select=True)
        flags = subset_flag(scores, diagnostic)
        search = eligible_policy(y, kinds, scores, plan['targets'])
        hard_cases = {}
        for name, feature in (('no_sender_history', 'sender_all_count_log'),
                              ('new_sender_recipient_pair', 'recipient_all_count_log')):
            mask = positive & (x[:, primary.NAMES.index(feature)] == 0)
            hard_cases[name] = {'positives': int(mask.sum()), 'detected': int((mask & flags).sum())}
        comparisons[str(rounds)] = {
            'roles': [name for name, r in (('same200_round_depth_control', 200),
                                           ('depth6_past_ap_selected', selection['selected_rounds'])) if r == rounds],
            'artifact': artifact, 'score_path': sp.relative_to(ROOT).as_posix(), 'score_sha256': digest(sp),
            'frozen_past_cut_evaluation': frozen, 'development_p90_diagnostic': diagnostic,
            'all_goal_threshold_search': search, 'diagnostic_hard_cases': hard_cases,
            'diagnostic_exchange_vs_original800': exchange(y, old_flag, flags),
            'diagnostic_exchange_vs_depth3_200': exchange(y, shallow_flag, flags),
            'research_targets_passed': search['selected'] is not None,
            'frozen_policy_targets_passed': frozen['all_goals_passed']}
        emit(stage='depth6_comparison_complete', rounds=rounds, ap=diagnostic['ap'],
             diagnostic_precision=diagnostic['diagnostic']['precision'],
             diagnostic_recall=diagnostic['diagnostic']['recall'],
             frozen_precision=frozen['diagnostic']['precision'], frozen_recall=frozen['diagnostic']['recall'],
             all_goal_thresholds=search['eligible_thresholds'], new_models_fit=0)
    report = {'stage': '27-44_depth6_reuse_comparison_completed', 'plan_sha256': digest(PLAN),
              'selection_sha256': digest(SELECTION), 'selected_rounds': selection['selected_rounds'],
              'comparison_rounds': selection['comparison_rounds'], 'comparisons': comparisons,
              'depth3_200_reference': old['development_p90_diagnostic'],
              'depth6_800_reference': old['original142_control'],
              'development_rows': len(y), 'development_positives': int(y.sum()),
              'new_models_fit': 0, 'research_fits_total': plan['research_fits_total'],
              'runtime_model_changed': False, 'operational_release_ready': False,
              'evaluation_limit': plan['evaluation_limit'], 'seconds': round(time.monotonic() - start, 3)}
    write(REPORT, report)
    emit(stage=report['stage'], comparison_rounds=report['comparison_rounds'], new_models_fit=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'select', 'evaluate', 'guard'))
    action = parser.parse_args().action
    with threadpool_limits(limits=8):
        if action == 'guard':
            p = specification()
            emit(stage='depth_control_immutable_guard_passed', signed_files=len(p['files_sha256']), new_models_fit=0)
        else:
            globals()[action]()
