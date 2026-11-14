"""Recount 194-input alerts from saved scores and original temporal targets."""
import json
import sqlite3

import numpy as np

import experiment_bank_peer_context as experiment
from bank_joint_policy import verify_counts


def checked_changes(y, flags, control_flags):
    added, lost = flags & ~control_flags, control_flags & ~flags
    return {'additional_true_alerts': int(((y == 1) & added).sum()),
            'lost_true_alerts': int(((y == 1) & lost).sum()),
            'additional_false_alerts': int(((y == 0) & added).sum()),
            'removed_false_alerts': int(((y == 0) & lost).sum())}


def main():
    plan, parent, _ = experiment.specification()
    v3 = experiment.v3
    report = v3.read(experiment.REPORT)
    meta = v3.read(experiment.builder.CACHE / 'complete.json')
    experiment.validate_cache(meta)
    if v3.old.digest(experiment.builder.CACHE / 'extra.npy') != meta['extra_sha256']:
        raise ValueError('Prepared peer input checksum changed')
    if (report['stage'] != 'peer_context_pooled_selection_completed'
            or report['plan_sha256'] != v3.old.digest(experiment.PLAN)
            or report['code_sha256'] != v3.old.digest(experiment.__file__)
            or report['runtime_model_changed'] is not False
            or report['operational_release_ready'] is not False):
        raise ValueError('Completed peer selection identity differs')
    labels = np.concatenate([np.load(v3.old.graph.CACHE / f'y_{s}.npy', allow_pickle=False)
                             for s in ('fit', 'tune')])
    kinds = np.concatenate([np.load(v3.old.graph.CACHE / f'type_{s}.npy', allow_pickle=False)
                            for s in ('fit', 'tune')])
    prior = np.concatenate([np.load(v3.old.window.CACHE / f'x_{s}.npy', mmap_mode='r')[:, 23]
                            for s in ('fit', 'tune')])
    if not len(labels) == len(kinds) == len(prior) == meta['rows']:
        raise ValueError('Original complete population differs')
    con = sqlite3.connect(f'file:{v3.old.base.CACHE / "stage.sqlite"}?mode=ro', uri=True)
    indices, scores, controls, offsets, evidence, units = [], [], [], {}, [], []
    offset = 0
    try:
        for fold in parent['selection_folds']:
            if fold['development_end'] >= '20240101':
                raise ValueError('Future rows cannot enter development verification')
            start = con.execute('SELECT COUNT(*) FROM events WHERE event_date<?',
                                (fold['development_start'],)).fetchone()[0]
            end = con.execute('SELECT COUNT(*) FROM events WHERE event_date<=?',
                              (fold['development_end'],)).fetchone()[0]
            record = v3.read(experiment.record_path(fold))
            control = v3.read(experiment.history.record_path(fold))
            signature = record['signature']
            original_target = v3.array_digest(labels[:start], labels[start:end],
                                             kinds[:start], kinds[start:end])
            expected_config = {'id': plan['configuration_id'], 'algorithm': 'xgboost',
                               'rounds': plan['rounds'], 'parameters': plan['parameters']}
            if (record['stage'] != 'completed_peer_context_unit'
                    or record['completed_rounds'] != plan['rounds']
                    or record['fit_sample_rate'] != 1.0
                    or record['fit_rows'] != start or record['development_rows'] != end - start
                    or not record['serialized_predictions_verified']
                    or record['runtime_model_changed'] is not False
                    or record['operational_release_ready'] is not False
                    or signature['base']['fold'] != fold
                    or signature['base']['configuration'] != expected_config
                    or signature['base']['target_sha256'] != original_target
                    or signature['base']['population'] != control['signature']['base']['population']
                    or signature['base']['target_sha256'] != control['signature']['base']['target_sha256']
                    or signature['feature_names'] != list(experiment.FEATURE_NAMES)
                    or signature['protocol_sha256'] != report['plan_sha256']
                    or signature['code_sha256'] != report['code_sha256']
                    or signature['peer_sha256'] != meta['extra_sha256']
                    or signature['preparation_signature'] != meta['signature']
                    or signature['checkpoint_code_sha256'] != v3.old.digest(experiment.deep.__file__)
                    or signature['control_code_sha256'] != v3.old.digest(experiment.history.__file__)
                    or signature['control_record_sha256'] != v3.old.digest(experiment.history.record_path(fold))):
                raise ValueError('Candidate/control full-past original identity differs')
            if (control['stage'] != 'completed_window_history_unit'
                    or control['fit_rows'] != start or control['development_rows'] != end - start
                    or control['completed_rounds'] != plan['rounds']
                    or control['fit_sample_rate'] != 1.0
                    or not control['serialized_predictions_verified']):
                raise ValueError('Immutable completed 142 control required')
            for unit in (record, control):
                for item in ('artifact', 'score'):
                    if v3.old.digest(v3.ROOT / unit[item + '_path']) != unit[item + '_sha256']:
                        raise ValueError('Candidate/control saved evidence changed')
            values, baseline = (np.load(v3.ROOT / u['score_path'], allow_pickle=False)
                                for u in (record, control))
            for score in (values, baseline):
                if (score.shape != (end - start,) or not np.isfinite(score).all()
                        or not ((score >= 0) & (score <= 1)).all()):
                    raise ValueError('Invalid original development score population')
            measured = experiment.history.diagnostic(labels[start:end], kinds[start:end],
                                                     values, plan['targets'])
            if any(record[k] != measured[k] for k in ('ap', 'policy', 'diagnostic')):
                raise ValueError('Reported unit diagnostic differs')
            indices.append(np.arange(start, end)); scores.append(values); controls.append(baseline)
            offsets[fold['id']] = [offset, offset + end - start]
            offset += end - start
            evidence.append({'fold': fold['id'], 'signature': signature,
                             'artifact_sha256': record['artifact_sha256'],
                             'score_sha256': record['score_sha256']})
            units.append({'fold': fold['id'], 'fit_rows': start, 'development_rows': end - start,
                          'target_sha256': original_target,
                          'training_type7_positives': int(((labels[:start] == 1) & (kinds[:start] == b'7.0')).sum())})
    finally:
        con.close()
    idx = np.concatenate(indices)
    y, t = labels[idx], kinds[idx]
    score, baseline = np.concatenate(scores), np.concatenate(controls)
    if (report['rows'] != len(y) or report['positives'] != int(y.sum())
            or len(np.unique(idx)) != len(idx) or evidence != report['evidence']):
        raise ValueError('Reported original development population or evidence differs')
    measured, control_measured = (experiment.history.diagnostic(y, t, s, plan['targets'])
                                 for s in (score, baseline))
    for key in ('ap', 'policy', 'diagnostic'):
        if report[key] != measured[key] or report['history_control'][key] != control_measured[key]:
            raise ValueError('Reported candidate/control measurement differs')
    policy, control_policy = measured['policy'], control_measured['policy']
    flag = score >= policy['threshold'] if policy['feasible'] else np.zeros(len(y), dtype=bool)
    control_flag = baseline >= control_policy['threshold'] if control_policy['feasible'] else np.zeros(len(y), dtype=bool)
    counts = {'tp': int(((y == 1) & flag).sum()), 'fp': int(((y == 0) & flag).sum()),
              'fn': int(((y == 1) & ~flag).sum()), 'tn': int(((y == 0) & ~flag).sum())}
    if counts != report['diagnostic']['confusion']:
        raise ValueError('Independent confusion counts differ')
    verify_counts(y, t, flag, report['diagnostic'])
    search = v3.eligible_policy(y, t, score, plan['targets'])
    if search != report['search'] or search['selected'] != report['selected_policy']:
        raise ValueError('Reported common threshold search differs')
    selected = v3.old.evaluate(y, t, score >= search['selected']['threshold']) if search['selected'] else None
    if selected != report['selected_evaluation'] or report['measured_research_targets_passed'] != (selected is not None):
        raise ValueError('Reported target-passing policy differs')
    if selected:
        verify_counts(y, t, score >= search['selected']['threshold'], selected, plan['targets'])
    changes = checked_changes(y, flag, control_flag)
    if changes != report['changes_vs_control']:
        raise ValueError('Reported gained/lost alert outcomes differ')
    folds = {k: v3.old.evaluate(y[a:b], t[a:b], flag[a:b]) for k, (a, b) in offsets.items()}
    if folds != report['folds']:
        raise ValueError('Reported fold outcomes at common threshold differ')
    cold = (prior[idx] == 0) & (y == 1)
    if (report['cold_start_positives'] != int(cold.sum())
            or report['cold_start_detected'] != int((cold & flag).sum())):
        raise ValueError('Reported hard cold-start outcomes differ')
    result = {'stage': 'peer_context_training_counts_verified',
              'selection_report_sha256': v3.old.digest(experiment.REPORT),
              'verification_code_sha256': v3.old.digest(__file__),
              'rows': len(y), 'positives': int(y.sum()), 'units': units,
              'saved_artifact_checksums_verified': 8, 'confusion_verified': counts,
              'cold_start_positives': int(cold.sum()), 'cold_start_detected': int((cold & flag).sum()),
              'cold_start_missed': int((cold & ~flag).sum()), 'observed_types': measured['diagnostic']['subtypes'],
              'changes_vs_control': changes, 'all_policy_targets_rechecked': True,
              'measured_research_targets_passed': selected is not None, 'runtime_model_changed': False,
              'operational_release_ready': False,
              'verification_scope': 'Original target/time identities, saved checksums, independently recounted alert outcomes and common policy search. Shares threshold/metric functions with trainer; does not repeat native model prediction or feature reconstruction. Those replays have separate recorded evidence.',
              'evaluation_limit': plan['evaluation_limit']}
    v3.old.write_json(v3.ROOT / 'reports/bank_peer_context_training_verification.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
