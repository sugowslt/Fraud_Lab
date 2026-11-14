"""Reuse frozen fully trained models; separately declare development gate selection."""
import gc
import json
import math
import time
import numpy as np
import experiment_bank_normal_profile as experiment
import bank_gated_policy as gated
import bank_joint_policy as joint

v3 = experiment.v3
PLAN = v3.ROOT / 'reports' / 'bank_gated_profile_protocol.json'


def main():
    started = time.monotonic()
    plan, parent = v3.read(PLAN), v3.read(v3.old.PROTOCOL)
    normal_plan, _ = experiment.specification()
    if (plan['normal_protocol_sha256'] != v3.old.digest(experiment.PLAN)
            or plan['normal_selection_sha256'] != v3.old.digest(v3.ROOT / 'reports' / 'bank_normal_profile_selection.json')
            or plan['targets'] != normal_plan['targets'] or plan['folds'] != normal_plan['folds']
            or plan['novelty_tail_levels'] != normal_plan['novelty_tail_levels']
            or plan['runtime_model_changed'] or plan['operational_release_ready']):
        raise ValueError('Frozen gated-profile experiment changed')
    meta = v3.prepare()
    yparts, tparts, sparts, nparts, amounts, cold, pairs, evidence = [], [], [], [], [], [], [], []
    offsets, offset = {}, 0
    for fold in parent['selection_folds']:
        data = v3.dataset(fold, meta)
        base, score = experiment.baseline_record(fold, data, meta)
        record = v3.read(experiment.report_path(fold))
        v3.old.verify_resume(experiment.signature(fold, data, meta, base), record)
        if record['stage'] != 'completed_normal_profile_unit' or not record['serialized_predictions_verified']:
            raise ValueError('Verified normal-profile unit required')
        for field in ('artifact', 'score'):
            if v3.old.digest(v3.ROOT / record[field + '_path']) != record[field + '_sha256']:
                raise ValueError('Gated model evidence changed')
        novelty = np.load(v3.ROOT / record['score_path'], allow_pickle=False)
        if novelty.shape != data[4].shape or not np.isfinite(novelty).all() or np.any(novelty < 0):
            raise ValueError('Invalid novelty score population')
        yparts.append(data[4]); tparts.append(data[5]); sparts.append(score); nparts.append(novelty); amounts.append(data[6])
        cold.append(data[3][:, v3.FEATURE_NAMES.index('v3_sender_cold_start')] == 1)
        pairs.append(data[3][:, v3.FEATURE_NAMES.index('v3_pair_cold_start')] == 1)
        evidence.append({'fold': fold['id'], 'normal_report_sha256': v3.old.digest(experiment.report_path(fold)),
                         'normal_score_sha256': record['score_sha256'], 'supervised_score_sha256': base['score_sha256'],
                         'source_population': data[7], 'source_stage_sha256': record['signature']['stage_sqlite_sha256']})
        offsets[fold['id']] = [offset, offset + len(data[4])]; offset += len(data[4])
        print(json.dumps({'stage': 'gated_profile_fold_verified', 'fold': fold['id']}), flush=True)
        del data; gc.collect()
    y, t, s, n, money = map(np.concatenate, (yparts, tparts, sparts, nparts, amounts))
    sender_cold, pair_cold = np.concatenate(cold), np.concatenate(pairs)
    masks = {'sender_cold': sender_cold, 'sender_history': ~sender_cold, 'new_pair': pair_cold, 'existing_pair': ~pair_cold,
             'amount_below_2m': money < 2_000_000, 'amount_2m_to_10m': (money >= 2_000_000) & (money < 10_000_000),
             'amount_at_least_10m': money >= 10_000_000}
    cuts = list(map(float, -np.log(plan['novelty_tail_levels'])))
    search = gated.search(y, t, s, n, cuts, plan['gate_thresholds'], plan['targets'])
    if search['zero_gate_control'] != v3.read(v3.ROOT / 'reports' / 'bank_normal_profile_selection.json')['search']:
        raise ValueError('Zero gate failed exact ungated-control search regression')
    def evaluation(policy, target_check=False):
        if policy is None: return None
        flag = gated.flags(s, n, policy)
        metrics = v3.old.evaluate(y, t, flag)
        joint.verify_counts(y, t, flag, metrics, plan['targets'] if target_check else None)
        if target_check:
            tp, fp = metrics['confusion']['tp'], metrics['confusion']['fp']
            if (10*tp < 9*(tp+fp) or 5*tp < 4*int(y.sum()) or 50*(tp+fp) > len(y)
                    or any(2*r['detected'] < r['positives'] for r in metrics['subtypes'].values())):
                raise ValueError('Selected policy failed exact integer target verification')
        if metrics['confusion']['tp'] != policy['tp'] or metrics['confusion']['fp'] != policy['fp']:
            raise ValueError('Gated prefix search and direct counts disagree')
        return {'pooled': metrics, 'folds': {k: v3.old.evaluate(y[a:b], t[a:b], flag[a:b]) for k, (a, b) in offsets.items()},
                'cohorts': {k: v3.old.evaluate(y[m], t[m], flag[m]) for k, m in masks.items() if m.any()}}
    selected, diagnostic = evaluation(search['selected'], True), evaluation(search['diagnostic'])
    control = v3.read(v3.ROOT / 'reports' / 'bank_normal_profile_selection.json')['baseline_policy']
    base_flag = joint.flags(s, n, control)
    flag = gated.flags(s, n, search['diagnostic']) if diagnostic else np.zeros(len(y), dtype=bool)
    report = {'stage': 'gated_profile_selection_completed', 'plan_sha256': v3.old.digest(PLAN),
              'code_sha256': v3.old.digest(__file__), 'policy_code_sha256': v3.old.digest(gated.__file__),
              'rows': len(y), 'positives': int(y.sum()), 'evidence': evidence, 'search': search,
              'selected_policy': search['selected'], 'selected_evaluation': selected, 'diagnostic': diagnostic,
              'measured_research_targets_passed': selected is not None, 'models_refitted': 0,
              'ungated_control_search_exactly_reproduced': True,
              'diagnostic_changes_vs_baseline': {'added_tp': int((flag & ~base_flag & (y == 1)).sum()),
                  'added_fp': int((flag & ~base_flag & (y == 0)).sum()),
                  'removed_tp': int((~flag & base_flag & (y == 1)).sum()), 'removed_fp': int((~flag & base_flag & (y == 0)).sum())},
              'evaluation_limit': plan['evaluation_limit'], 'operational_release_ready': False,
              'runtime_model_changed': False, 'seconds': round(time.monotonic() - started, 3)}
    v3.old.write_json(v3.ROOT / 'reports' / 'bank_gated_profile_selection.json', report)
    print(json.dumps({'stage': report['stage'], 'selected_policy': report['selected_policy'],
                      'diagnostic_policy': search['diagnostic'], 'diagnostic': diagnostic['pooled'] if diagnostic else None,
                      'changes': report['diagnostic_changes_vs_baseline'], 'seconds': report['seconds']}), flush=True)


if __name__ == '__main__': main()
