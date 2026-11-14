"""27-50: fit-only subtype balance and common cuts feasible in both past periods."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import bank_xgb_type3_weighted as source
from select_bank_capacity_policy import eligible_policy
from select_bank_mechanism_policy import array_digest

ROOT, primary = source.ROOT, source.primary
read, write, digest, emit, inputs = source.read, source.write, source.digest, source.emit, source.inputs
PRIOR = ROOT/'data/work-state/stage27-xgb-policy-transfer-progress-20261011.json'
DESIGN = ROOT/'data/work-state/stage27-xgb-balanced-types-learning-next-20261011.md'
PREFLIGHT = ROOT/'data/work-state/stage27-xgb-balanced-types-preflight-20261012.json'
PLAN = ROOT/'reports/bank_xgb_balanced_types_protocol.json'
SELECTION = ROOT/'reports/bank_xgb_balanced_types_selection.json'
REPORT = ROOT/'reports/bank_xgb_balanced_types_2022Q1.json'
CACHE = ROOT/'data/.bank-xgb-balanced-types-cache'
OUTPUT = ROOT/'models/bank_window_candidates/xgb-balanced-types'
PAUSE = ROOT/'data/work-state/stage27-xgb-balanced-types-pause.json'
POWERS = {'p05': .5, 'p1': 1.}
FOLDS = ('november', 'december')


def stopped():
    own = read(PAUSE)['stop'] if PAUSE.exists() else False
    if not isinstance(own, bool):
        raise ValueError('Balanced pause must be boolean')
    return primary.stopped() or own


def balanced_weights(y, kinds, power):
    if (power not in POWERS.values() or y.ndim != 1 or kinds.shape != y.shape
            or not np.isin(y, [0, 1]).all() or not 0 < int(y.sum()) < len(y)):
        raise ValueError('Declared power and aligned two-class past labels required')
    types, counts = np.unique(kinds[y == 1], return_counts=True)
    positive = int(y.sum())
    raw = (positive/(len(types)*counts.astype(np.float64)))**power
    normalized = raw*positive/np.dot(counts.astype(np.float64), raw)
    weights = np.ones(len(y), np.float32)
    ledger = {}
    for kind, count, value in zip(types, counts, normalized, strict=True):
        weights[(y == 1) & (kinds == kind)] = value
        ledger[kind.decode()] = {'fit_positives': int(count), 'float64_weight': float(value), 'native_float32_weight': float(np.float32(value))}
    if not np.isclose(weights[y == 1].sum(dtype=np.float64), positive, rtol=1e-7, atol=1e-6):
        raise ValueError('Positive weight mass differs')
    return weights, ledger


def period_search(y, kinds, scores, period, targets):
    if (y.ndim != 1 or kinds.shape != y.shape or scores.shape != y.shape or period.shape != y.shape
            or not len(y) or not np.isin(y, [0, 1]).all() or not np.isfinite(scores).all()
            or not ((scores >= 0) & (scores <= 1)).all() or set(np.unique(period)) != {0, 1}):
        raise ValueError('Two aligned original periods and finite binary scores required')
    order = np.argsort(-scores, kind='stable')
    ranked = scores[order]
    ends = np.r_[np.flatnonzero(ranked[:-1] != ranked[1:]), len(y)-1]
    grid = {'threshold': ranked[ends], 'period_alerts': [], 'period_tp': [], 'period_rows': [],
            'period_positives': [], 'type_period': [], 'type_code': [], 'type_positives': [], 'type_tp': []}
    feasible = np.ones(len(ends), bool)
    minimum_recall, minimum_type = np.ones(len(ends)), np.ones(len(ends))
    for pid in (0, 1):
        mask = period == pid; positives = int(y[mask].sum()); rows = int(mask.sum())
        if not positives:
            raise ValueError('Each past period requires observed positives')
        alerts = np.cumsum(mask[order], dtype=np.int64)[ends]
        tp = np.cumsum((mask & (y == 1))[order], dtype=np.int64)[ends]
        precision = np.divide(tp, alerts, out=np.zeros(len(ends)), where=alerts > 0)
        feasible &= (alerts > 0) & (precision >= targets['precision']) & (alerts/rows <= targets['maximum_alert_rate'])
        minimum_recall = np.minimum(minimum_recall, tp/positives)
        grid['period_alerts'].append(alerts); grid['period_tp'].append(tp)
        grid['period_rows'].append(rows); grid['period_positives'].append(positives)
        for kind in np.unique(kinds[mask & (y == 1)]):
            typed = mask & (y == 1) & (kinds == kind); count = int(typed.sum())
            detected = np.cumsum(typed[order], dtype=np.int64)[ends]
            minimum_type = np.minimum(minimum_type, detected/count)
            grid['type_period'].append(pid); grid['type_code'].append(kind); grid['type_positives'].append(count); grid['type_tp'].append(detected)
    grid = {key: np.asarray(value) for key, value in grid.items()}
    grid.update(feasible=feasible, minimum_period_recall=minimum_recall, minimum_period_type_recall=minimum_type)
    candidates = np.flatnonzero(feasible)
    if not len(candidates):
        return {'distinct_thresholds': len(ends), 'feasible_thresholds': 0, 'threshold': None,
                'minimum_period_type_recall': None, 'minimum_period_recall': None}, grid
    total_alerts = grid['period_alerts'].sum(axis=0)
    # Canonical cut tie: fewest total alerts, then highest cut. AP is constant within one candidate.
    index = int(max(candidates, key=lambda k: (minimum_type[k], minimum_recall[k], -int(total_alerts[k]), float(ranked[ends[k]]))))
    return {'distinct_thresholds': len(ends), 'feasible_thresholds': len(candidates), 'threshold': float(ranked[ends[index]]),
            'minimum_period_type_recall': float(minimum_type[index]), 'minimum_period_recall': float(minimum_recall[index])}, grid


def choose(candidates):
    if set(candidates) != set(POWERS):
        raise ValueError('Both declared balance powers required')
    feasible = [key for key in candidates if candidates[key]['search']['threshold'] is not None]
    return max(feasible, key=lambda k: (candidates[k]['search']['minimum_period_type_recall'],
               candidates[k]['search']['minimum_period_recall'], candidates[k]['ap'], -POWERS[k])) if feasible else None


def existing_duplicates(populations, params, prior):
    inspected, matches = [], []
    records = [(name, read(ROOT/name)) for name in prior['files_sha256']
               if name.startswith('reports/') and name.endswith('_fit.json')]
    for name, record in records:
        if not isinstance(record, dict) or 'native_config_path' not in record or 'artifact_sha256' not in record:
            continue
        signature = record.get('signature', {})
        population = signature.get('population', {})
        if not isinstance(population, dict) or record.get('completed_rounds') != 800:
            continue
        for block in ('november-fit', 'december-fit', 'full-fit'):
            expected = populations[block]
            if population.get('feature_sha256') != expected['feature_sha256'] or population.get('target_sha256') != expected['target_sha256']:
                continue
            inspected.append({'record': name, 'block': block})
            try:
                source.validate_config(read(ROOT/record['native_config_path']), params)
            except ValueError:
                continue  # Existing native contract differs, not an execution failure.
            _, y, kinds = inputs(block)
            old = np.load(ROOT/record['weights_path'], allow_pickle=False) if 'weights_path' in record else np.ones(len(y), np.float32)
            for key, power in POWERS.items():
                weights, _ = balanced_weights(y, kinds, power)
                if np.array_equal(old, weights):
                    matches.append({'record': name, 'block': block, 'power_key': key})
    return {'registry': 'Signed completed raw142 native800 fit records with exact feature/target binding and native parameters',
            'inspected': inspected, 'eligible_matches': matches,
            'earlier_hgb_balance_is_not_identical': {'report': 'reports/bank_window_balanced_experiment.json', 'reason': 'HGB estimator, different86 inputs/periods and capped square-root policy; not this native142 XGB contract.'}}


def prepare():
    if stopped():
        raise RuntimeError('STOP before balance freeze')
    if PLAN.exists():
        specification(); emit(stage='completed_balance_prepare_not_repeated'); return
    prior, parent = read(PRIOR), read(source.PLAN)
    primary.guard(prior['files_sha256'])
    duplicate = existing_duplicates(parent['populations'], parent['parameters'], prior)
    if duplicate['eligible_matches']:
        raise RuntimeError('Existing identical balanced fit found: review signed reuse before new fitting')
    weights = {}
    for block in ('november-fit', 'december-fit', 'full-fit'):
        _, y, kinds = inputs(block)
        weights[block] = {key: {'types': ledger, 'array_sha256': array_digest(value),
                               'positive_mass_float64': float(value[y == 1].sum(dtype=np.float64)), 'expected_native_bias': source.weighted_bias(y, value)}
                          for key, power in POWERS.items() for value, ledger in [balanced_weights(y, kinds, power)]}
    files = dict(prior['files_sha256'])
    for path in (PRIOR, DESIGN, PREFLIGHT, Path(__file__), ROOT/'scripts/verify_bank_xgb_balanced_types.py', ROOT/'tests/test_bank_xgb_balanced_types.py'):
        files[path.relative_to(ROOT).as_posix()] = digest(path)
    guard = primary.guard(files)
    CACHE.mkdir(exist_ok=True); OUTPUT.mkdir(parents=True, exist_ok=True)
    write(PLAN, {'stage': '27-50_fit_only_type_balance_and_period_feasible_policy_frozen', 'files_sha256': files, 'initial_guard': guard,
                 'parameters': parent['parameters'], 'feature_names': parent['feature_names'], 'feature_types': parent['feature_types'],
                 'populations': parent['populations'], 'folds': parent['folds'], 'targets': parent['targets'], 'powers': POWERS,
                 'rounds': 800, 'maximum_new_research_fits': 5, 'prior_research_fits_total': 74, 'fit_weights': weights,
                 'duplicates': duplicate, 'final_preprocessor': parent['final_preprocessor'], 'environment': parent['environment'],
                 'weight_rule': 'FIT positive a_t=(P/(K*n_t))**p; normalize positive mass toP; native float32 row weights; every normal1. No validation/future labels in weights or142 inputs.',
                 'selection_rule': 'Common tie-inclusive cut must have definedP>=90% and alerts<=2% in EACH past period. Maximize min period/typeR, min periodR; cut tie fewest total alerts then highestcut. Across p candidates pooledAP then smallerp. References only compared, never refit.',
                 'checkpoint_rule': 'Two alternating atomic model slots; commit record after inactive slot write. Record training segment endpoint at each checkpoint50 or STOP.',
                 'numeric_contract': {'native_weight_rtol': 1e-7, 'native_weight_atol': 1e-7, 'positive_mass_rtol': 1e-7,
                                      'positive_mass_atol': 1e-6, 'bias_rtol': 2e-6, 'bias_atol': 1e-9},
                 'runtime_model_changed': False, 'operational_release_ready': False,
                 'evaluation_limit': 'Seen synthetic2022Q1 labels are diagnostic only; no independent holdout, real-fraud validation, promotion or newly observed types4/7 learning support.'})
    emit(stage='balanced_protocol_frozen', files=len(files), duplicate_matches=len(duplicate['eligible_matches']), maximum_new_research_fits=5)


def specification():
    p = read(PLAN); primary.guard(p['files_sha256'])
    parent = read(source.PLAN)
    if (p['powers'] != POWERS or p['rounds'] != 800 or p['maximum_new_research_fits'] != 5
            or p['prior_research_fits_total'] != 74 or p['feature_names'] != list(primary.NAMES)
            or p['environment']['xgboost'] != xgb.__version__ or p['runtime_model_changed']
            or any(p[key] != parent[key] for key in ('parameters', 'targets', 'feature_types', 'populations', 'folds', 'final_preprocessor'))):
        raise ValueError('Frozen balance contract differs')
    return p


class Checkpoint(xgb.callback.TrainingCallback):
    def __init__(self, record, path):
        self.record, self.path, self.start = record, path, time.monotonic()

    def after_iteration(self, model, epoch, evals_log):
        rounds, stop = model.num_boosted_rounds(), stopped()
        if rounds % 50 == 0 or rounds == 800 or stop:
            old = self.record.get('checkpoint_path', '')
            slot = 1 if old.endswith('-slot0.ubj') else 0
            target = OUTPUT/f"{self.record['fit_id']}-slot{slot}.ubj"
            temp = target.with_suffix('.tmp.ubj'); model.save_model(temp); temp.replace(target)
            self.record.update(stage='checkpointed', completed_rounds=rounds, checkpoint_path=target.relative_to(ROOT).as_posix(), checkpoint_sha256=digest(target))
            self.record['training_segments'][-1].update(end_round=rounds, seconds=round(time.monotonic()-self.start, 3))
            write(self.path, self.record)
            emit(stage='balanced_checkpoint', fit=self.record['fit_id'], rounds=rounds, stop=stop)
        return stop


def fit(plan, key, block, selection_sha256=None):
    if key not in POWERS or block not in ('november-fit', 'december-fit', 'full-fit'):
        raise ValueError('Only declared past balance fits allowed')
    x, y, kinds = inputs(block); weights, ledger = balanced_weights(y, kinds, POWERS[key])
    p = plan['populations'][block]
    if array_digest(x) != p['feature_sha256'] or array_digest(y, kinds) != p['target_sha256'] or array_digest(weights) != plan['fit_weights'][block][key]['array_sha256']:
        raise ValueError('Original fit/weight binding differs')
    fit_id = f'{key}-{block.removesuffix("-fit")}'
    path = ROOT/f'reports/bank_xgb_balanced_types_{fit_id}_fit.json'
    artifact, weight_path = OUTPUT/f'{fit_id}.ubj', CACHE/f'{fit_id}-weights.npy'
    if weight_path.exists():
        if not np.array_equal(np.load(weight_path, allow_pickle=False), weights):
            raise ValueError('Preserve saved fit weights: changed')
    else:
        primary.save_array(weight_path, weights)
    signature = {'plan_sha256': digest(PLAN), 'fit_id': fit_id, 'block': block, 'power_key': key, 'power': POWERS[key],
                 'rounds': 800, 'population': p, 'weights_sha256': digest(weight_path), 'selection_sha256': selection_sha256}
    r = read(path) if path.exists() else {'signature': signature, 'fit_id': fit_id, 'stage': 'prepared', 'completed_rounds': 0,
        'fit_started': False, 'new_research_fits': 0, 'fit_sample_rate': 1., 'training_segments': [],
        'weights_path': weight_path.relative_to(ROOT).as_posix(), 'weight_ledger': ledger}
    if r['signature'] != signature:
        raise ValueError('Preserve fit: balanced resume signature differs')
    if 'artifact_sha256' in r:
        if digest(artifact) != r['artifact_sha256']:
            raise ValueError('Completed balanced artifact changed')
        emit(stage='completed_balanced_fit_not_repeated', fit=fit_id); return r
    if stopped():
        write(path, r); return None
    completed, model = r['completed_rounds'], None
    if completed:
        checkpoint = ROOT/r['checkpoint_path']
        if digest(checkpoint) != r['checkpoint_sha256']:
            raise ValueError('Committed balanced checkpoint changed')
        model = xgb.Booster(); model.load_model(checkpoint)
        if model.num_boosted_rounds() != completed:
            raise ValueError('Checkpoint rounds differ')
        model.set_param(plan['parameters'])
    if completed < 800:
        if not completed and r['fit_started']:
            raise ValueError('Started without committed checkpoint; do not repeat automatically')
        matrix = xgb.QuantileDMatrix(x, label=y, weight=weights, max_bin=2048,
                                   feature_types=plan['feature_types'], enable_categorical=True, nthread=8)
        if stopped():
            write(path, r); return None
        r.update(fit_started=True, new_research_fits=1)
        r['training_segments'].append({'start_round': completed, 'end_round': completed, 'seconds': 0})
        write(path, r); emit(stage='balanced_fit_started', fit=fit_id, rows=len(y), positives=int(y.sum()), start_round=completed)
        model = xgb.train(plan['parameters'], matrix, num_boost_round=800-completed, xgb_model=model, callbacks=[Checkpoint(r, path)])
        del matrix
    if model.num_boosted_rounds() != 800:
        r['stage'] = 'paused_training'; write(path, r); return None
    cfg = json.loads(model.save_config()); source.validate_config(cfg, plan['parameters'])
    native = OUTPUT/f'{fit_id}-native-config.json'; write(native, cfg)
    before = model.inplace_predict(x); model.save_model(artifact)
    restored = xgb.Booster(params={'nthread': 8}); restored.load_model(artifact)
    if not np.array_equal(before, restored.inplace_predict(x)):
        raise ValueError('All-fit serialized predictions differ')
    r.update(stage='completed_fit', completed_rounds=800, native_identity=source.identity(restored, y, weights),
             artifact_path=artifact.relative_to(ROOT).as_posix(), artifact_sha256=digest(artifact),
             native_config_path=native.relative_to(ROOT).as_posix(), native_config_sha256=digest(native),
             fit_prediction_sha256=array_digest(before), serialized_predictions_verified=True)
    write(path, r); emit(stage='balanced_fit_complete', fit=fit_id, actual_base_score=r['native_identity']['actual_base_score'])
    return r


def candidate(key, parts, plan):
    y = np.concatenate([v[0] for v in parts]); kinds = np.concatenate([v[1] for v in parts]); score = np.concatenate([v[2] for v in parts])
    period = np.concatenate([np.full(len(v[0]), i, np.uint8) for i, v in enumerate(parts)])
    search, grid = period_search(y, kinds, score, period, plan['targets'])
    path = CACHE/f'{key}-all-common-cut-counts.npz'; temp = path.with_suffix('.tmp.npz')
    np.savez_compressed(temp, **grid); temp.replace(path)
    cut = search['threshold']
    return {'search': search, 'ap': float(average_precision_score(y, score)), 'periods': {
            fold: primary.evaluate(v[0], v[1], v[2], plan['targets'], cut) for fold, v in zip(FOLDS, parts, strict=True)},
            'pooled': primary.evaluate(y, kinds, score, plan['targets'], cut), 'pooled_score_sha256': array_digest(score),
            'grid_path': path.relative_to(ROOT).as_posix(), 'grid_sha256': digest(path)}


def selection_contract(s):
    if s['plan_sha256'] != digest(PLAN) or s['development_rows_used'] != 0 or s['selected_key'] != choose(s['candidates']):
        raise ValueError('Past-only balanced choice differs')
    key = s['selected_key']
    if s['frozen_threshold'] != (s['candidates'][key]['search']['threshold'] if key else None):
        raise ValueError('Frozen common cut differs')
    primary.guard(s['artifacts_sha256'])


def select():
    plan = specification()
    if stopped():
        raise RuntimeError('STOP before balanced past selection')
    if SELECTION.exists():
        selection_contract(read(SELECTION)); emit(stage='completed_balanced_selection_not_repeated'); return
    candidates, artifacts = {}, {}
    for key in POWERS:
        parts = []
        for fold in FOLDS:
            record_path = ROOT/f'reports/bank_xgb_balanced_types_{key}-{fold}_fit.json'; record = read(record_path)
            if record['completed_rounds'] != 800 or digest(ROOT/record['artifact_path']) != record['artifact_sha256']:
                raise ValueError('Signed completed past balanced fit required')
            if stopped():
                raise RuntimeError('STOP between balanced past predictions')
            x, y, kinds = inputs(fold+'-validation'); path = CACHE/f'{key}-{fold}-scores.npy'
            if not path.exists():
                model = xgb.Booster(params={'nthread': 8}); model.load_model(ROOT/record['artifact_path'])
                primary.save_array(path, model.inplace_predict(x))
            score = np.load(path, allow_pickle=False); parts.append((y, kinds, score))
            for p in (record_path, path): artifacts[p.relative_to(ROOT).as_posix()] = digest(p)
        candidates[key] = candidate(key, parts, plan)
        artifacts[candidates[key]['grid_path']] = candidates[key]['grid_sha256']
        emit(stage='balanced_past_candidate', key=key, ap=candidates[key]['ap'], search=candidates[key]['search'])
    references = {}
    saved = read(ROOT/'reports/bank_xgb_policy_transfer_protocol.json')
    for weight in ('1', '8'):
        parts = []
        for fold in FOLDS:
            _, y, kinds = inputs(fold+'-validation'); info = saved['models'][weight]['past'][fold]
            if digest(ROOT/info['score_path']) != info['score_sha256']:
                raise ValueError('Reused control score changed')
            parts.append((y, kinds, np.load(ROOT/info['score_path'], allow_pickle=False)))
        key = 'reference-w'+weight; references[key] = candidate(key, parts, plan)
        references[key]['original_pooled_cut'] = saved['models'][weight]['fixed_cut']
        references[key]['original_period_results'] = read(ROOT/'reports/bank_xgb_policy_transfer_audit.json')['models'][weight]['past_periods']
        artifacts[references[key]['grid_path']] = references[key]['grid_sha256']
    key = choose(candidates)
    write(SELECTION, {'stage': 'balanced_past_selection_frozen', 'plan_sha256': digest(PLAN), 'candidates': candidates,
                      'references': references, 'selected_key': key, 'frozen_threshold': candidates[key]['search']['threshold'] if key else None,
                      'selected_power': POWERS[key] if key else None, 'selected_rounds': 800, 'development_rows_used': 0, 'artifacts_sha256': artifacts})
    emit(stage='balanced_past_selection_frozen', selected_key=key, cut=read(SELECTION)['frozen_threshold'])


def evaluate():
    plan, selection = specification(), read(SELECTION); selection_contract(selection)
    if REPORT.exists():
        r = read(REPORT)
        if r['plan_sha256'] != digest(PLAN) or r['selection_sha256'] != digest(SELECTION):
            raise ValueError('Preserve completed balanced report: binding differs')
        emit(stage='completed_balanced_evaluation_not_repeated'); return
    if stopped():
        raise RuntimeError('STOP before selected full balance fit')
    key = selection['selected_key']; result = None
    if key is not None:
        record = fit(plan, key, 'full-fit', digest(SELECTION))
        if record is None or stopped(): return
        x, y, kinds = inputs('development'); path = CACHE/f'{key}-development-scores.npy'
        if not path.exists():
            model = xgb.Booster(params={'nthread': 8}); model.load_model(ROOT/record['artifact_path'])
            primary.save_array(path, model.inplace_predict(x))
        score = np.load(path, allow_pickle=False)
        diagnostic = primary.evaluate(y, kinds, score, plan['targets'], select=True)
        frozen = primary.evaluate(y, kinds, score, plan['targets'], selection['frozen_threshold'])
        flag = source.rolling.reuse.subset_flag(score, diagnostic)
        hard = {name: {'positives': int(((y == 1) & (x[:, col] == 0)).sum()),
                       'detected': int(((y == 1) & (x[:, col] == 0) & flag).sum())} for name, col in [('no_sender_history', 23), ('new_sender_recipient_pair', 29)]}
        references = {}
        for weight, old in read(source.REPORT)['results'].items():
            if digest(ROOT/old['score_path']) != old['score_sha256']:
                raise ValueError('Reused future score changed')
            oldscore = np.load(ROOT/old['score_path'], allow_pickle=False)
            flags = source.rolling.reuse.subset_flag(oldscore, old['development_p90_diagnostic'])
            references[weight] = {'original_diagnostic': old['development_p90_diagnostic'],
                'original_fixed': old['frozen_past_cut_evaluation'], 'alert_exchange': source.rolling.reuse.exchange(y, flags, flag),
                'type_exchange': {k.decode(): {'lost': int(((y == 1) & (kinds == k) & flags & ~flag).sum()),
                                              'new': int(((y == 1) & (kinds == k) & ~flags & flag).sum())} for k in np.unique(kinds[y == 1])}}
        result = {'artifact': {k: record[k] for k in ('artifact_path', 'artifact_sha256', 'native_identity')},
                  'fit_record_sha256': digest(ROOT/f'reports/bank_xgb_balanced_types_{key}-full_fit.json'),
                  'score_path': path.relative_to(ROOT).as_posix(), 'score_sha256': digest(path),
                  'frozen_past_cut_evaluation': frozen, 'development_p90_diagnostic': diagnostic,
                  'all_goal_threshold_search': eligible_policy(y, kinds, score, plan['targets']), 'hard_cases': hard, 'references': references}
    count = sum(read(path)['new_research_fits'] for path in (ROOT/'reports').glob('bank_xgb_balanced_types_*_fit.json'))
    if count > 5: raise ValueError('Balanced research fit ceiling exceeded')
    write(REPORT, {'stage': '27-50_balanced_types_goal_checked', 'plan_sha256': digest(PLAN), 'selection_sha256': digest(SELECTION),
                   'selected_key': key, 'result': result, 'full_fit_skipped': key is None, 'new_research_fits': count, 'research_fits_total': 74+count,
                   'research_targets_passed': result is not None and result['all_goal_threshold_search']['selected'] is not None,
                   'frozen_policy_targets_passed': result is not None and result['frozen_past_cut_evaluation']['all_goals_passed'],
                   'runtime_model_changed': False, 'operational_release_ready': False, 'evaluation_limit': plan['evaluation_limit']})
    emit(stage='balanced_goal_checked', selected_key=key, new_research_fits=count, research_fits_total=74+count,
         frozen=frozen['diagnostic'] if result else None, diagnostic=diagnostic['diagnostic'] if result else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=('prepare', 'fit', 'select', 'evaluate'))
    parser.add_argument('--key', choices=tuple(POWERS)); parser.add_argument('--fold', choices=FOLDS)
    args = parser.parse_args()
    with threadpool_limits(limits=8):
        if args.action == 'fit':
            if args.key is None or args.fold is None: parser.error('fit requires key and fold')
            fit(specification(), args.key, args.fold+'-fit')
        else: globals()[args.action]()
