"""Aggregate-only past audit of cold/night inputs; no fitting or future rows."""
import gc
import json

import numpy as np

import experiment_bank_window_history as history

v3 = history.v3
REPORT = v3.ROOT / 'reports/bank_hard_context_audit.json'


def exact_matches(matrix, vector):
    """Use cheap filters then every feature, treating equal missing values alike."""
    if matrix.ndim != 2 or vector.shape != (matrix.shape[1],):
        raise ValueError('Exact comparison requires the same complete feature schema')
    mask = np.ones(len(matrix), dtype=bool)
    for index in (0, 1, 2, 3, 66, 86):
        mask &= np.isnan(matrix[:, index]) if np.isnan(vector[index]) else matrix[:, index] == vector[index]
    indices = np.flatnonzero(mask)
    values = matrix[indices]
    same = np.all((values == vector) | (np.isnan(values) & np.isnan(vector)), axis=1)
    return indices[same]


def summary(values):
    return {'rows': len(values), 'min': float(values.min()), 'median': float(np.median(values)),
            'max': float(values.max())} if len(values) else {'rows': 0}


def main():
    plan, parent, control = history.specification()
    meta = history.history.prepare()
    names = history.FEATURE_NAMES
    fields = ('amount_log', 'time_bucket', 'window_sender_count_log',
              'window_sender_amount_log', 'window_sender_distinct_recipients_log',
              'window_recipient_count_log', 'window_recipient_distinct_senders_log',
              'graph_recipientInflow90dCount_log', 'graph_recipientInflow90dAmount_log',
              'v3_hour_surprisal', 'v3_amount_log_zscore', 'v4_all_windows_count_log_zscore')
    folds, evidence = {}, []
    for fold in parent['selection_folds']:
        data, baseline = history.dataset(fold, meta, control)
        record = v3.read(history.record_path(fold))
        v3.old.verify_resume(history.signature(fold, meta, data, plan, baseline), record)
        if record['stage'] != 'completed_window_history_unit' or not record['serialized_predictions_verified']:
            raise ValueError('Completed history input evidence required')
        if v3.old.digest(v3.ROOT / record['score_path']) != record['score_sha256']:
            raise ValueError('Past score checksum changed')
        x, y, kinds = data[3:6]
        scores = np.load(v3.ROOT / record['score_path'])
        cold = x[:, names.index('v3_sender_cold_start')] == 1
        cohorts = {'night_positive': (y == 1) & (kinds == b'7.0'),
                   'cold_positive': (y == 1) & cold,
                   'cold_normal': (y == 0) & cold,
                   'warm_positive': (y == 1) & ~cold}
        results = {}
        for cohort, mask in cohorts.items():
            results[cohort] = {
                'rows': int(mask.sum()), 'score': summary(scores[mask]),
                'types': v3.old.type_counts(y[mask], kinds[mask]),
                'hour_counts': {str(int(hour)): int((mask & (x[:, 1] == hour)).sum())
                                for hour in np.unique(x[mask, 1])},
                'features': {field: summary(x[mask, names.index(field)]) for field in fields},
            }
        hard = cohorts['night_positive'] | cohorts['cold_positive']
        seen, groups = set(), []
        for index in np.flatnonzero(hard):
            identity = x[index].tobytes()
            if identity in seen:
                continue
            seen.add(identity)
            matches = exact_matches(x, x[index])
            if not np.all(scores[matches] == scores[index]):
                raise ValueError('Identical model inputs have different saved predictions')
            groups.append({'hard_positives': int(hard[matches].sum()),
                           'all_positives': int(y[matches].sum()), 'normal_rows': int((y[matches] == 0).sum()),
                           'mixed_labels': bool(np.any(y[matches] == 0)),
                           'same_saved_prediction_verified': True})
        folds[fold['id']] = {'fit_rows': len(data[1]), 'development_rows': len(y),
                             'fit_positive_types': v3.old.type_counts(data[1], data[2]),
                             'cohorts': results, 'exact_feature_groups': groups,
                             'hard_positive_rows': int(hard.sum()),
                             'hard_positive_rows_sharing_normal_inputs': sum(g['hard_positives'] for g in groups if g['mixed_labels'])}
        evidence.append({'fold': fold['id'], 'record_sha256': v3.old.digest(history.record_path(fold)),
                         'feature_sha256': record['signature']['base']['feature_sha256'],
                         'target_sha256': record['signature']['base']['target_sha256']})
        print(json.dumps({'stage': 'hard_context_fold_audited', 'fold': fold['id'],
                          'cold_positives': results['cold_positive']['rows'],
                          'night_positives': results['night_positive']['rows'],
                          'hard_positive_rows_sharing_normal_inputs': folds[fold['id']]['hard_positive_rows_sharing_normal_inputs']}), flush=True)
        del data, x
        gc.collect()
    result = {'stage': 'hard_context_past_audit_completed', 'code_sha256': v3.old.digest(__file__),
              'history_protocol_sha256': v3.old.digest(history.PLAN), 'evidence': evidence,
              'folds': folds, 'runtime_model_changed': False, 'operational_release_ready': False,
              'limits': 'Observed past development diagnostics. Exact vector comparisons apply to the existing 142 inputs in each fold only; not a proof of an irreducible task error or a model performance ceiling. No raw account or transaction rows exported; no2024 selection.'}
    v3.old.write_json(REPORT, result)


if __name__ == '__main__':
    main()
