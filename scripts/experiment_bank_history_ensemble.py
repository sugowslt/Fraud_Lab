"""Reuse verified past-only scores; never fit or replace a serving model."""
from __future__ import annotations

import gc
import json
import time

import numpy as np
from threadpoolctl import threadpool_limits

import experiment_bank_window_history as history
import experiment_bank_copula as copula
import bank_gated_policy as gated
import bank_joint_policy as joint

v3 = history.v3
PLAN = v3.ROOT / 'reports/bank_history_ensemble_protocol.json'
REPORT = v3.ROOT / 'reports/bank_history_ensemble_selection.json'
CACHE = v3.ROOT / 'data/.bank-history-ensemble-cache'
CONFIGURATIONS = {
    'history': ['history'], 'fine': ['fine'], 'deep': ['deep'],
    'history_fine': ['history', 'fine'], 'history_deep': ['history', 'deep'],
    'history_fine_deep': ['history', 'fine', 'deep'],
}
GATED_CONFIGURATIONS = ['history', 'history_fine', 'history_deep', 'history_fine_deep']
DEPENDENCIES = {
    'history': history.PLAN, 'fine': history.fine.PLAN,
    'deep': history.deep.PLAN, 'copula': copula.PLAN,
}


def specification():
    plan = v3.read(PLAN)
    training, parent, control = history.specification()
    normal, normal_parent = copula.specification()
    deep, deep_parent = history.deep.specification()
    if (plan['dependencies'] != {key: v3.old.digest(path) for key, path in DEPENDENCIES.items()}
            or plan['folds'] != [f['id'] for f in parent['selection_folds']]
            or parent != normal_parent or parent != deep_parent
            or plan['targets'] != training['targets'] or plan['targets'] != normal['targets']
            or plan['configurations'] != CONFIGURATIONS
            or plan['gated_configurations'] != GATED_CONFIGURATIONS
            or plan['novelty_tail_levels'] != normal['novelty_tail_levels']
            or plan['gate_thresholds'] != normal['gate_thresholds']
            or plan['past_end'] != v3.read(v3.PLAN)['past_end'] or plan['past_end'] >= '20240101'
            or plan['runtime_model_changed'] is not False or plan['new_model_fits'] != 0):
        raise ValueError('Frozen history-ensemble boundaries, sources or targets differ')
    return plan, parent, training, control, deep, normal


def combine(scores, members):
    if not members or len(set(members)) != len(members):
        raise ValueError('Ensemble needs distinct declared heads')
    parts = [np.asarray(scores[key]) for key in members]
    if (parts[0].ndim != 1 or not len(parts[0])
            or any(part.shape != parts[0].shape or not np.isfinite(part).all()
                   or not ((part >= 0) & (part <= 1)).all() for part in parts)):
        raise ValueError('Ensemble scores must share finite probability-range populations')
    # Promote before summation, including controls; no learned mixing weights.
    return np.mean(np.stack(parts).astype(np.float64), axis=0)


def verified_scores(record, expected_stage, rows, probability=True):
    if (record['stage'] != expected_stage or not record['serialized_predictions_verified']
            or record['development_rows'] != rows or record['runtime_model_changed'] is not False
            or record['operational_release_ready'] is not False):
        raise ValueError('Incomplete or mismatched score unit')
    for field in ('artifact', 'score'):
        if v3.old.digest(v3.ROOT / record[field + '_path']) != record[field + '_sha256']:
            raise ValueError('Completed score/artifact checksum differs')
    values = np.load(v3.ROOT / record['score_path'], allow_pickle=False)
    if (values.shape != (rows,) or not np.isfinite(values).all() or np.any(values < 0)
            or (probability and np.any(values > 1))):
        raise ValueError('Saved score range or population differs')
    return values


def load_verified():
    plan, parent, training, control, deep_plan, normal_plan = specification()
    # Require existing caches; this score-only experiment must not build features.
    for path in (history.history.CACHE / 'complete.json', v3.CACHE / 'complete.json'):
        if not path.exists():
            raise ValueError('Verified existing feature cache required; no implicit rebuild')
    meta = history.history.prepare()
    labels, kinds, cold, money, novelty, evidence, offsets = [], [], [], [], [], [], {}
    scores = {key: [] for key in ('history', 'fine', 'deep')}
    offset = 0
    for fold in parent['selection_folds']:
        data, fine_record = history.dataset(fold, meta, control)
        hrecord = v3.read(history.record_path(fold))
        v3.old.verify_resume(history.signature(fold, meta, data, training, fine_record), hrecord)
        base_data = (data[0][:, :114], *data[1:3], data[3][:, :114], *data[4:])
        drecord = v3.read(history.deep.record_path(fold))
        v3.old.verify_resume(history.deep.signature(fold, meta['signature']['base_context'], base_data, deep_plan), drecord)
        nrecord = v3.read(copula.record_path(fold))
        v3.old.verify_resume(copula.signature(fold, base_data, meta['signature']['base_context'], fine_record, normal_plan), nrecord)
        n = len(data[4])
        if hrecord['completed_rounds'] != training['rounds']:
            raise ValueError('Incomplete history model rounds')
        for key, record, stage in (
            ('history', hrecord, 'completed_window_history_unit'),
            ('fine', fine_record, 'completed_fine_unit'),
            ('deep', drecord, 'completed_deep_context_unit'),
        ):
            if record['fit_rows'] != len(data[1]) or record['fit_sample_rate'] != 1.0:
                raise ValueError('Supervised model must use all strictly earlier fit rows')
            scores[key].append(verified_scores(record, stage, n))
        if (nrecord['fit_rows'] != len(data[1])
                or nrecord['normal_fit_rows'] != int((data[1] == 0).sum())
                or nrecord['normal_sample_rate'] != 1.0):
            raise ValueError('Normal model did not use all earlier normal rows')
        novelty.append(verified_scores(nrecord, 'completed_copula_unit', n, probability=False))
        labels.append(data[4]); kinds.append(data[5]); cold.append(data[3][:, 86] == 1); money.append(data[6])
        offsets[fold['id']] = [offset, offset + n]
        offset += n
        paths = [history.record_path(fold), history.fine.report_path(fold),
                 history.deep.record_path(fold), copula.record_path(fold)]
        evidence.append({'fold': fold['id'], 'fit_rows': len(data[1]), 'development_rows': n,
                         'target_sha256': hrecord['signature']['base']['target_sha256'],
                         'records': {path.relative_to(v3.ROOT).as_posix(): v3.old.digest(path) for path in paths},
                         'source_signatures_rechecked': True,
                         'previous_serialized_replay_verified': True})
        print(json.dumps({'stage': 'history_ensemble_sources_verified', 'fold': fold['id']}), flush=True)
        del data, base_data
        gc.collect()
    y, t, is_cold, amounts, nscore = map(np.concatenate, (labels, kinds, cold, money, novelty))
    heads = {key: np.concatenate(parts) for key, parts in scores.items()}
    return plan, y, t, heads, nscore, is_cold, amounts, offsets, evidence


def metrics(y, t, flag, offsets, cold, amounts, targets=None):
    pooled = v3.old.evaluate(y, t, flag)
    joint.verify_counts(y, t, flag, pooled, targets)
    masks = {'sender_cold': cold, 'sender_history': ~cold,
             'amount_below_2m': amounts < 2_000_000,
             'amount_2m_to_10m': (amounts >= 2_000_000) & (amounts < 10_000_000),
             'amount_at_least_10m': amounts >= 10_000_000}
    return {'pooled': pooled,
            'folds': {key: v3.old.evaluate(y[a:b], t[a:b], flag[a:b]) for key, (a, b) in offsets.items()},
            'cohorts': {key: v3.old.evaluate(y[mask], t[mask], flag[mask]) for key, mask in masks.items() if mask.any()}}


def changed_alerts(y, t, baseline, candidate):
    added, removed = candidate & ~baseline, baseline & ~candidate
    return {'additional_true_alerts': int((added & (y == 1)).sum()),
            'lost_true_alerts': int((removed & (y == 1)).sum()),
            'additional_false_alerts': int((added & (y == 0)).sum()),
            'removed_false_alerts': int((removed & (y == 0)).sum()),
            'types': {kind.decode('ascii'): {
                'additional': int((added & (y == 1) & (t == kind)).sum()),
                'lost': int((removed & (y == 1) & (t == kind)).sum())}
                for kind in np.unique(t[y == 1])}}


def evidence_signature(plan, y, t, s, novelty, evidence):
    return {'plan_sha256': v3.old.digest(PLAN), 'code_sha256': v3.old.digest(__file__),
            'gate_code_sha256': v3.old.digest(gated.__file__),
            'joint_code_sha256': v3.old.digest(joint.__file__),
            'population_sha256': v3.array_digest(y, t), 'scores_sha256': v3.array_digest(s, novelty),
            'source_evidence': evidence, 'targets': plan['targets']}


def validate_unit(unit, signature):
    if unit.get('stage') != 'history_ensemble_configuration_completed' or unit.get('signature') != signature:
        raise ValueError('Saved ensemble configuration source or implementation differs')


def stopped():
    return history.STOP.exists() and v3.read(history.STOP).get('stop') is True


def main():
    if stopped():
        print(json.dumps({'stage': 'history_ensemble_stopped_before_selection'}), flush=True)
        return
    started = time.monotonic()
    plan, y, t, heads, novelty, cold, amounts, offsets, evidence = load_verified()
    CACHE.mkdir(exist_ok=True)
    controls, control_flags = {}, {}
    for key in ('history', 'fine', 'deep'):
        measured = history.diagnostic(y, t, heads[key], plan['targets'])
        controls[key] = measured
        control_flags[key] = heads[key] >= measured['policy']['threshold'] if measured['policy']['feasible'] else np.zeros(len(y), dtype=bool)
    results, candidates = {}, []
    novelty_cuts = list(map(float, -np.log(plan['novelty_tail_levels'])))
    for key in plan['gated_configurations']:
        if stopped():
            print(json.dumps({'stage': 'history_ensemble_paused_before_configuration', 'configuration': key}), flush=True)
            return
        s = combine(heads, plan['configurations'][key])
        signature = evidence_signature(plan, y, t, s, novelty, evidence)
        unit_path = CACHE / f'{key}.json'
        if unit_path.exists():
            result = v3.read(unit_path)
            validate_unit(result, signature)
        else:
            print(json.dumps({'stage': 'history_ensemble_policy_started', 'configuration': key}), flush=True)
            single = history.diagnostic(y, t, s, plan['targets'])
            search = gated.search(y, t, s, novelty, novelty_cuts, plan['gate_thresholds'], plan['targets'])
            result = {'stage': 'history_ensemble_configuration_completed', 'signature': signature,
                      'standalone': single, 'search': search}
        for policy_key, evaluation_key in (('selected', 'selected_evaluation'), ('diagnostic', 'diagnostic')):
            policy = result['search'][policy_key]
            flag = gated.flags(s, novelty, policy) if policy else np.zeros(len(y), dtype=bool)
            actual = metrics(y, t, flag, offsets, cold, amounts,
                             plan['targets'] if policy_key == 'selected' and policy else None) if policy else None
            if policy and (actual['pooled']['confusion']['tp'] != policy['tp'] or actual['pooled']['confusion']['fp'] != policy['fp']):
                raise ValueError('Prefix search disagrees with direct ensemble alert counts')
            if evaluation_key in result and result[evaluation_key] != actual:
                raise ValueError('Resumed ensemble configuration metrics differ')
            result[evaluation_key] = actual
        diagnostic = result['search']['diagnostic']
        flag = gated.flags(s, novelty, diagnostic) if diagnostic else np.zeros(len(y), dtype=bool)
        result['changes_vs_controls'] = {name: changed_alerts(y, t, base_flag, flag) for name, base_flag in control_flags.items()}
        v3.old.write_json(unit_path, result)
        results[key] = result
        if result['search']['selected']:
            candidates.append({'configuration': key, **result['search']['selected']})
        print(json.dumps({'stage': result['stage'], 'configuration': key,
                          'diagnostic': result['diagnostic']['pooled'] if result['diagnostic'] else None,
                          'selected': result['search']['selected']}), flush=True)
    selected = min(candidates, key=lambda p: (-p['tp'], p['fp'], p['configuration'])) if candidates else None
    best = min((key for key, r in results.items() if r['search']['diagnostic']),
               key=lambda key: (-results[key]['search']['diagnostic']['tp'], results[key]['search']['diagnostic']['fp'], key), default=None)
    report = {'stage': 'history_ensemble_pooled_selection_completed',
              'plan_sha256': v3.old.digest(PLAN), 'code_sha256': v3.old.digest(__file__),
              'rows': len(y), 'positives': int(y.sum()), 'source_evidence': evidence,
              'controls': controls, 'configurations': results, 'selected_policy': selected,
              'best_precision_budget_diagnostic': best, 'new_model_fits': 0,
              'measured_research_targets_passed': selected is not None,
              'runtime_model_changed': False, 'operational_release_ready': False,
              'evaluation_limit': plan['evaluation_limit'], 'seconds': round(time.monotonic() - started, 3)}
    v3.old.write_json(REPORT, report)
    print(json.dumps({'stage': report['stage'], 'best_diagnostic': best, 'selected_policy': selected,
                      'seconds': report['seconds']}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
