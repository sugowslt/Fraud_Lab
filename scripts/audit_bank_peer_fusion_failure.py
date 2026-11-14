"""No-fit first-fold fusion failure audit; viewed labels are diagnostic only."""
import json
import math
import time

import numpy as np
from threadpoolctl import threadpool_limits

import audit_bank_peer_errors as ranked
import experiment_bank_peer_fusion_mlp as mlp
import verify_bank_peer_fusion_mlp as support

v3 = mlp.v3
REPORT = v3.ROOT / 'reports/bank_peer_fusion_failure_audit.json'
PRIOR_STATE = v3.ROOT / 'data/work-state/stage27-peer-fusion-mlp-progress-20261008.json'
MUTABLE_WORK_RECORDS = {'docs/model-validation.md', 'data/work-state/resume-20261007.md',
                        'data/work-state/remaining-phases.md'}
FIELDS = ('window_sender_count_log', 'window_sender_distinct_recipients_log',
          'window_recipient_count_log', 'v3_sender_cold_start', 'v3_hour_surprisal',
          'v4_all_windows_count_log_zscore', 'v4_same_hour_windows_count_log_zscore',
          'v5_peer_all_windows_count_log_mean', 'v5_peer_same_hour_windows_count_log_zscore',
          'v5_current_sender_count_percentile')


def distribution(values):
    values = np.asarray(values)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError('Finite one-dimensional audit values required')
    if not len(values):
        return {'rows': 0}
    return {'rows': len(values), 'mean': float(values.mean()),
            'quantiles': dict(zip(('min', 'p10', 'p25', 'median', 'p75', 'p90', 'max'),
                                 map(float, np.quantile(values, [0, .1, .25, .5, .75, .9, 1])), strict=True))}


def weight_evidence(labels, kinds):
    weights = mlp.linear.past_weights(labels, kinds)
    negative = labels == 0
    total = float(weights.sum())
    groups = {'normal': {'rows': int(negative.sum()), 'weight_per_row': float(weights[negative][0]),
                         'weight_mass_fraction': float(weights[negative].sum() / total)}}
    for kind in np.unique(kinds[~negative]):
        mask = ~negative & (kinds == kind)
        groups[kind.decode()] = {'rows': int(mask.sum()), 'weight_per_row': float(weights[mask][0]),
                                'weight_mass_fraction': float(weights[mask].sum() / total),
                                'row_weight_to_normal': float(weights[mask][0] / weights[negative][0])}
    return {'rows': len(labels), 'positives': int(labels.sum()),
            'observed_positive_rate': float(labels.mean()), 'weighted_positive_mass': .5,
            'weights_sha256': v3.array_digest(weights), 'groups': groups,
            'objective': 'Weighted binary cross-entropy; no explicit precision90 or recall80 constraint',
            'effect_on_future_ranking_causally_proven': False}


def shift_evidence(past, future, past_labels, future_labels, names):
    if (past.ndim != 2 or future.ndim != 2 or past.shape[1] != len(names)
            or future.shape[1] != len(names) or past_labels.shape != (len(past),)
            or future_labels.shape != (len(future),) or not np.isfinite(past).all()
            or not np.isfinite(future).all() or len(set(names)) != len(names)
            or not np.isin(past_labels, [0, 1]).all() or not np.isin(future_labels, [0, 1]).all()
            or not (past_labels == 0).any() or not (future_labels == 0).any()):
        raise ValueError('Aligned finite past/future normal populations required')
    a, b = past[past_labels == 0], future[future_labels == 0]
    means, scales = a.mean(axis=0), a.std(axis=0)
    results, constants = [], []
    for j, name in enumerate(names):
        if scales[j] == 0:
            constants.append({'name': name, 'past_value': float(means[j]),
                              'future_changed_rows': int((b[:, j] != means[j]).sum())})
            continue
        results.append({'name': name, 'normal_mean_shift_in_past_normal_std': float((b[:, j].mean() - means[j]) / scales[j]),
                        'future_normal_outside_past_normal_range': int(((b[:, j] < a[:, j].min()) | (b[:, j] > a[:, j].max())).sum())})
    results.sort(key=lambda row: (-abs(row['normal_mean_shift_in_past_normal_std']), row['name']))
    return {'past_normal_rows': len(a), 'future_normal_rows': len(b),
            'largest_normal_mean_shifts': results[:10], 'past_constant_numeric_fields': constants,
            'normal_only_not_label_prevalence_shift': True, 'causal_effect_on_alerts_proven': False}


def subtype_evidence(labels, kinds, scores, targets, global_fp_budget):
    curve = ranked.ScoreCurve(labels, scores)
    normals = np.sort(scores[labels == 0])
    result = {}
    for kind in np.unique(kinds[labels == 1]):
        cohort = (labels == 1) & (kinds == kind)
        required = math.ceil(int(cohort.sum()) * targets['each_observed_type_recall'])
        coverage = curve.coverage(cohort, required, targets['maximum_alert_rate'])
        coverage['scope'] = 'First-fold subtype50 diagnosis; not required first-fold coverage of a pooled subtype'
        result[kind.decode()] = {
            'scores': distribution(scores[cohort]),
            'normal_rows_at_or_above_each_positive_score': distribution(
                len(normals) - np.searchsorted(normals, scores[cohort], side='left')),
            'first_fold_half_coverage': coverage}
        if kind == b'7.0':
            result[kind.decode()]['pooled_night_optimistic_bound'] = support.cohort_bound(
                labels, cohort, scores, global_fp_budget, required)
    return result


def load_evidence():
    # Check the prior immutable artifact set before touching the completed data loader.
    state = v3.read(PRIOR_STATE)
    for name, sha in state['files_sha256'].items():
        if name not in MUTABLE_WORK_RECORDS and v3.old.digest(v3.ROOT / name) != sha:
            raise ValueError(f'Prior completed evidence changed: {name}')
    plan, nf, af, yf, tf, nd, ad, yd, td, scores, signature = mlp.load_data()
    record = v3.read(mlp.REPORT)
    v3.old.verify_resume(signature, record)
    replay_path = v3.ROOT / 'reports/bank_peer_fusion_context-mlp32x16_2022Q1_verification.json'
    replay = v3.read(replay_path)
    if (record['stage'] != 'completed_context_mlp_first_fold'
            or record['completed_epochs'] != plan['meta_training']['epochs']
            or replay['record_sha256'] != v3.old.digest(mlp.REPORT)
            or not replay['full_scores_exact'] or replay['new_models_fit'] != 0):
        raise ValueError('Completed full-epoch MLP and replay evidence required')
    if v3.old.digest(mlp.SCORES) != record['score_sha256']:
        raise ValueError('Saved MLP scores changed')
    scores['context-mlp32x16'] = np.load(mlp.SCORES, allow_pickle=False)
    for values in scores.values():
        ranked.ScoreCurve(yd, values)
    frozen_support = v3.read(v3.ROOT / 'reports/bank_peer_fusion_support.json')
    if (v3.old.digest(v3.ROOT / 'reports/bank_peer_fusion_support.json') != plan['support_audit_sha256']
            or len(yd) != frozen_support['first_fold_rows']
            or int(yd.sum()) != frozen_support['first_fold_positives']
            or any(unit['fold']['observed_type7_positives'] for unit in plan['development_folds'][1:])
            or int(((yd == 1) & (td == b'7.0')).sum()) != sum(
                unit['fold']['observed_type7_positives'] for unit in plan['development_folds'])):
        raise ValueError('Original support populations changed')
    return plan, nf, af, yf, tf, nd, ad, yd, td, scores, signature, record, replay, frozen_support


def run():
    if mlp.experiment.stopped():
        return
    if REPORT.exists():
        raise ValueError('Preserve completed audit; use verification instead of overwriting')
    started = time.monotonic()
    plan, nf, af, yf, tf, nd, ad, yd, td, scores, signature, record, replay, frozen = load_evidence()
    schema = signature['input_preparation_signature']
    names, categories = schema['numeric_names'], schema['category_names']
    candidates = {}
    for name, values in scores.items():
        diag = mlp.experiment.peer.history.diagnostic(yd, td, values, plan['targets'])
        expected = record if name == 'context-mlp32x16' else record['controls'][name]
        if any(diag[key] != expected[key] for key in diag):
            raise ValueError('Saved first-fold metrics differ')
        candidates[name] = {'ap': diag['ap'], 'policy': diag['policy'], 'diagnostic': diag['diagnostic'],
                            'normal_scores': distribution(values[yd == 0]),
                            'subtypes': subtype_evidence(yd, td, values, plan['targets'], frozen['fp_budget_global_optimistic'])}
    cohorts = {'past_normal': (nf, yf == 0), 'development_normal': (nd, yd == 0)}
    for kind in (b'3.0', b'7.0'):
        cohorts[f'past_type_{kind.decode()}'] = (nf, (yf == 1) & (tf == kind))
        cohorts[f'development_type_{kind.decode()}'] = (nd, (yd == 1) & (td == kind))
    context = {name: {field: distribution(matrix[mask, names.index(field)]) for field in FIELDS}
               for name, (matrix, mask) in cohorts.items()}
    hour = categories.index('time_bucket')
    hours = {}
    for raw in np.unique(np.concatenate((af[:, hour], ad[:, hour]))):
        a, b = af[:, hour] == raw, ad[:, hour] == raw
        hours[str(raw)] = {'past_normal': int((a & (yf == 0)).sum()),
                           'past_positive': int((a & (yf == 1)).sum()),
                           'development_normal': int((b & (yd == 0)).sum()),
                           'development_night_positive': int((b & (yd == 1) & (td == b'7.0')).sum())}
    weights = weight_evidence(yf, tf)
    if weights['weights_sha256'] != record['weights_sha256']:
        raise ValueError('Completed training weights differ from audited original labels')
    weights['unseen_positive_types'] = sorted(set(k.decode() for k in td[yd == 1]) - set(k.decode() for k in tf[yf == 1]))
    output = {'stage': 'first_fold_fusion_failure_audit_completed',
              'audit_code_sha256': v3.old.digest(__file__), 'prior_state_sha256': v3.old.digest(PRIOR_STATE),
              'input_signature': signature, 'mlp_record_sha256': v3.old.digest(mlp.REPORT),
              'mlp_verification_sha256': v3.old.digest(v3.ROOT / 'reports/bank_peer_fusion_context-mlp32x16_2022Q1_verification.json'),
              'same_first_fold_rows': len(yd), 'same_first_fold_positives': int(yd.sum()),
              'targets': plan['targets'], 'pooled_optimistic_fp_budget': frozen['fp_budget_global_optimistic'],
              'candidates': candidates, 'training_weight_evidence': weights,
              'numeric_normal_shift': shift_evidence(nf, nd, yf, yd, names),
              'context_by_cohort': context, 'time_bucket_counts': hours,
              'mlp_loss_and_ap': {'epoch_loss_first': record['epoch_loss'][0], 'epoch_loss_last': record['epoch_loss'][-1],
                                  'training_in_sample_ap': replay['behavior_diagnostic']['training_in_sample_ap'],
                                  'development_ap': record['ap'], 'causal_explanation_proven': False},
              'input_limits': {'raw_fields': 9, 'time_resolution_hours': 3,
                               'same_bucket_order_known': False, 'closed_window_inputs_are_immediate': False,
                               'account_identifiers_are_model_features': False,
                               'context_money_fields_removed_but_base_scores_still_use_money': True,
                               'existing_relative_count_and_time_features': list(FIELDS),
                               'new_information_or_new_independent_labels_obtained': False},
              'new_models_fit': 0, 'runtime_model_changed': False, 'common_policy_selected': False,
              'independent_features_regenerated': False, 'independent_fraud_validation': False,
              'causal_ablation_completed': False, 'seconds': time.monotonic() - started,
              'limits': 'Viewed synthetic development labels; first-fold coverage points are diagnostics, not operating thresholds; night bound is specific to each fixed saved score and one inclusive threshold; observations do not prove causes'}
    v3.old.write_json(REPORT, output)
    print(json.dumps({'stage': output['stage'], 'rows': len(yd), 'new_models_fit': 0,
                      'seconds': output['seconds'], 'report_sha256': v3.old.digest(REPORT)}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
