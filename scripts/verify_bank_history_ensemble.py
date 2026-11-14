"""Independent saved-score alert audit, without feature building or training."""
import json
import sqlite3

import numpy as np

import experiment_bank_history_ensemble as experiment


def direct_flags(scores, novelty, policy):
    if policy is None:
        return np.zeros(len(scores), dtype=bool)
    primary = (scores >= policy['supervised_threshold'] if policy['supervised_threshold'] is not None
               else np.zeros(len(scores), dtype=bool))
    extra = ((novelty >= policy['novelty_threshold']) & (scores >= policy['gate_threshold'])
             if policy['novelty_threshold'] is not None else np.zeros(len(scores), dtype=bool))
    return primary | extra


def main():
    v3 = experiment.v3
    plan, parent, *_ = experiment.specification()
    report = v3.read(experiment.REPORT)
    if (report['stage'] != 'history_ensemble_pooled_selection_completed'
            or report['plan_sha256'] != v3.old.digest(experiment.PLAN)
            or report['code_sha256'] != v3.old.digest(experiment.__file__)
            or report['new_model_fits'] != 0 or report['runtime_model_changed'] is not False
            or report['operational_release_ready'] is not False):
        raise ValueError('Completed ensemble selection identity differs')
    all_y = np.concatenate([np.load(v3.old.graph.CACHE / f'y_{part}.npy') for part in ('fit', 'tune')])
    all_t = np.concatenate([np.load(v3.old.graph.CACHE / f'type_{part}.npy') for part in ('fit', 'tune')])
    prior_count = np.concatenate([np.load(v3.old.window.CACHE / f'x_{part}.npy', mmap_mode='r')[:, 23]
                                  for part in ('fit', 'tune')])
    labels, kinds, cold, novelty, evidence, indices, offsets = [], [], [], [], [], [], {}
    heads = {key: [] for key in ('history', 'fine', 'deep')}
    offset = 0
    con = sqlite3.connect(f'file:{v3.old.base.CACHE / "stage.sqlite"}?mode=ro', uri=True)
    try:
        for fold in parent['selection_folds']:
            if fold['fit_end'] >= fold['development_start'] or fold['development_end'] >= '20240101':
                raise ValueError('Audit cannot include overlapping or future rows')
            fit_end = con.execute('SELECT COUNT(*) FROM events WHERE event_date<=?', (fold['fit_end'],)).fetchone()[0]
            start = con.execute('SELECT COUNT(*) FROM events WHERE event_date<?', (fold['development_start'],)).fetchone()[0]
            end = con.execute('SELECT COUNT(*) FROM events WHERE event_date<=?', (fold['development_end'],)).fetchone()[0]
            target_hash = v3.array_digest(all_y[:fit_end], all_y[start:end], all_t[:fit_end], all_t[start:end])
            paths = {'history': experiment.history.record_path(fold),
                     'fine': experiment.history.fine.report_path(fold),
                     'deep': experiment.history.deep.record_path(fold), 'copula': experiment.copula.record_path(fold)}
            record_hashes = {}
            for key, path in paths.items():
                record = v3.read(path)
                source = record['signature']['source'] if key == 'copula' else record['signature']['base']
                if source['fold'] != fold or source['target_sha256'] != target_hash or record['fit_rows'] != fit_end:
                    raise ValueError('Audit original temporal targets differ from saved model')
                stage = {'history': 'completed_window_history_unit', 'fine': 'completed_fine_unit',
                         'deep': 'completed_deep_context_unit', 'copula': 'completed_copula_unit'}[key]
                values = experiment.verified_scores(record, stage, end - start, probability=key != 'copula')
                if key == 'copula':
                    if source['stage_sqlite_sha256'] != v3.old.digest(v3.old.base.CACHE / 'stage.sqlite'):
                        raise ValueError('Audit source database changed')
                    novelty.append(values)
                else:
                    heads[key].append(values)
                record_hashes[path.relative_to(v3.ROOT).as_posix()] = v3.old.digest(path)
            evidence.append({'fold': fold['id'], 'fit_rows': fit_end, 'development_rows': end - start,
                             'target_sha256': target_hash, 'records': record_hashes,
                             'source_signatures_rechecked': True, 'previous_serialized_replay_verified': True})
            indices.append(np.arange(start, end))
            labels.append(all_y[start:end]); kinds.append(all_t[start:end]); cold.append(prior_count[start:end] == 0)
            offsets[fold['id']] = [offset, offset + end - start]
            offset += end - start
    finally:
        con.close()
    y, t, is_cold, nscore = map(np.concatenate, (labels, kinds, cold, novelty))
    idx = np.concatenate(indices)
    if (len(np.unique(idx)) != len(idx) or report['rows'] != len(y) or report['positives'] != int(y.sum())
            or report['source_evidence'] != evidence):
        raise ValueError('Audit population is changed, overlapping or reported incorrectly')
    heads = {key: np.concatenate(parts) for key, parts in heads.items()}
    checked, eligible = {}, []
    control_flags = {}
    for key, values in heads.items():
        measured = experiment.history.diagnostic(y, t, values, plan['targets'])
        if report['controls'][key] != measured:
            raise ValueError('Reported single-head control differs')
        control_flags[key] = values >= measured['policy']['threshold'] if measured['policy']['feasible'] else np.zeros(len(y), dtype=bool)
    for key, result in report['configurations'].items():
        # Independent arithmetic, without calling experiment.combine.
        score = sum(heads[member].astype(np.float64) for member in plan['configurations'][key]) / len(plan['configurations'][key])
        signature = experiment.evidence_signature(plan, y, t, score, nscore, evidence)
        experiment.validate_unit(result, signature)
        grid = [(float(gate), cut) for i, gate in enumerate(plan['gate_thresholds'])
                for cut in ([None] if i == 0 else []) + list(map(float, -np.log(plan['novelty_tail_levels'])))]
        checks = result['search']['checks']
        threshold_count = len(np.unique(score)) + 1
        if ([(row['gate_threshold'], row['novelty_threshold']) for row in checks] != grid
                or any(row['checked_supervised_thresholds'] != threshold_count for row in checks)
                or sum(row['eligible_policies'] for row in checks) != result['search']['eligible_policies']):
            raise ValueError('Reported fixed search grid or tied threshold coverage differs')
        if result['standalone'] != experiment.history.diagnostic(y, t, score, plan['targets']):
            raise ValueError('Reported standalone ensemble differs')
        for policy_key, evaluation_key in (('selected', 'selected_evaluation'), ('diagnostic', 'diagnostic')):
            policy = result['search'][policy_key]
            actual = result[evaluation_key]
            if policy is None:
                if actual is not None or (policy_key == 'selected' and result['search']['eligible_policies'] != 0):
                    raise ValueError('Null policy and evaluation/eligibility disagree')
                continue
            flag = direct_flags(score, nscore, policy)
            measured = v3.old.evaluate(y, t, flag)
            experiment.joint.verify_counts(y, t, flag, measured, plan['targets'] if policy_key == 'selected' else None)
            if (measured != actual['pooled'] or measured['confusion']['tp'] != policy['tp']
                    or measured['confusion']['fp'] != policy['fp']
                    or actual['folds'] != {k: v3.old.evaluate(y[a:b], t[a:b], flag[a:b]) for k, (a, b) in offsets.items()}
                    or actual['cohorts']['sender_cold'] != v3.old.evaluate(y[is_cold], t[is_cold], flag[is_cold])
                    or actual['cohorts']['sender_history'] != v3.old.evaluate(y[~is_cold], t[~is_cold], flag[~is_cold])):
                raise ValueError('Independent actual alert/fold/cold counts differ')
            if policy_key == 'selected':
                eligible.append({'configuration': key, **policy})
        policy = result['search']['diagnostic']
        flag = direct_flags(score, nscore, policy)
        changes = {name: experiment.changed_alerts(y, t, base_flag, flag) for name, base_flag in control_flags.items()}
        if changes != result['changes_vs_controls']:
            raise ValueError('Reported complementary and regressed alerts differ')
        measured_diagnostic = result['diagnostic']['pooled'] if result['diagnostic'] else None
        checked[key] = {'confusion': measured_diagnostic['confusion'] if measured_diagnostic else None,
                        'cold_start_positives': int(((y == 1) & is_cold).sum()),
                        'cold_start_detected': int(((y == 1) & is_cold & flag).sum()),
                        'observed_types': measured_diagnostic['subtypes'] if measured_diagnostic else None}
    selected = min(eligible, key=lambda p: (-p['tp'], p['fp'], p['configuration'])) if eligible else None
    best = min((k for k, r in report['configurations'].items() if r['search']['diagnostic']),
               key=lambda k: (-report['configurations'][k]['search']['diagnostic']['tp'],
                              report['configurations'][k]['search']['diagnostic']['fp'], k), default=None)
    if (set(report['configurations']) != set(plan['gated_configurations']) or selected != report['selected_policy']
            or best != report['best_precision_budget_diagnostic']
            or report['measured_research_targets_passed'] != (selected is not None)):
        raise ValueError('Reported configuration set, selection or readiness differs')
    hard_cases = {}
    for cohort, mask in {'night_positives': (y == 1) & (t == b'7.0'),
                         'cold_start_positives': (y == 1) & is_cold}.items():
        hard_cases[cohort] = {'positives': int(mask.sum()), 'scores': {}}
        if not mask.any():
            continue
        for key, values in {**heads, 'copula_novelty': nscore}.items():
            selected_values = values[mask]
            hard_cases[cohort]['scores'][key] = {
                'min': float(selected_values.min()), 'median': float(np.median(selected_values)),
                'max': float(selected_values.max())}
    result = {'stage': 'history_ensemble_counts_verified', 'rows': len(y), 'positives': int(y.sum()),
              'selection_report_sha256': v3.old.digest(experiment.REPORT),
              'verification_code_sha256': v3.old.digest(__file__), 'configurations': checked,
              'selected_policy': selected, 'best_precision_budget_diagnostic': best,
              'hard_case_score_summary': hard_cases,
              'new_model_fits': 0, 'runtime_model_changed': False, 'operational_release_ready': False,
              'evaluation_limit': plan['evaluation_limit']}
    v3.old.write_json(v3.ROOT / 'reports/bank_history_ensemble_verification.json', result)
    print(json.dumps({'stage': result['stage'], 'rows': len(y), 'positives': int(y.sum()),
                      'configurations_verified': len(checked), 'best_diagnostic': best, 'selected_policy': selected}), flush=True)


if __name__ == '__main__':
    main()
