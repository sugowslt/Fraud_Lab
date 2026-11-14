"""Direct-mask verification of the no-fit diagnosis, not independent labels."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

import audit_bank_peer_fusion_failure as audit


def direct_point(labels, scores, point, cohort=None):
    flags = scores >= point['threshold'] if point['threshold'] is not None else np.zeros(len(labels), dtype=bool)
    tp, fp = int((flags & (labels == 1)).sum()), int((flags & (labels == 0)).sum())
    expected = {'alerts': tp + fp, 'tp': tp, 'fp': fp, 'fn': int(labels.sum()) - tp,
                'precision': tp / (tp + fp) if tp + fp else None,
                'recall': tp / int(labels.sum()), 'alert_rate': (tp + fp) / len(labels)}
    if any(point[key] != value for key, value in expected.items()):
        raise ValueError('Direct alert counts differ from sorted diagnostic point')
    if cohort is not None and int((flags & cohort).sum()) != point['cohort_detected']:
        raise ValueError('Direct positive subtype coverage differs')


def verify_night_bound(labels, scores, cohort, bound):
    budget, required = bound['optimistic_global_fp_budget'], bound['required_cohort_detected']
    normal = np.sort(scores[labels == 0])
    possible = scores[cohort] > normal[-budget - 1] if budget < len(normal) else np.ones(int(cohort.sum()), dtype=bool)
    cut = float(np.sort(scores[cohort])[-required])
    if (int(possible.sum()) != bound['maximum_cohort_detected_with_fp_budget']
            or cut != bound['inclusive_threshold_for_required_diagnostic_only']
            or int(((scores >= cut) & (labels == 0)).sum()) != bound['minimum_first_fold_fp_for_required']
            or int(((scores >= cut) & cohort).sum()) < required
            or bound['cannot_reach_required_even_with_all_other_folds_perfect'] != (int(possible.sum()) < required)):
        raise ValueError('Direct inclusive night budget bound differs')


def run():
    if audit.mlp.experiment.stopped():
        return
    result = audit.v3.read(audit.REPORT)
    plan, nf, af, yf, tf, nd, ad, yd, td, scores, signature, record, replay, frozen = audit.load_evidence()
    if (result['audit_code_sha256'] != audit.v3.old.digest(audit.__file__)
            or result['input_signature'] != signature or result['new_models_fit'] != 0
            or result['same_first_fold_rows'] != len(yd) or result['same_first_fold_positives'] != int(yd.sum())
            or result['targets'] != plan['targets']
            or result['mlp_record_sha256'] != audit.v3.old.digest(audit.mlp.REPORT)):
        raise ValueError('Audit signatures, populations or no-fit scope differ')
    points = 0
    for name, values in scores.items():
        candidate = result['candidates'][name]
        diag = audit.mlp.experiment.peer.history.diagnostic(yd, td, values, plan['targets'])
        if any(candidate[key] != diag[key] for key in ('ap', 'policy', 'diagnostic')):
            raise ValueError('Candidate original metrics differ')
        for kind, data in candidate['subtypes'].items():
            cohort = (yd == 1) & (td == kind.encode())
            normals = np.sort(values[yd == 0])
            collisions = len(normals) - np.searchsorted(normals, values[cohort], side='left')
            if (data['scores'] != audit.distribution(values[cohort])
                    or data['normal_rows_at_or_above_each_positive_score'] != audit.distribution(collisions)):
                raise ValueError('Subtype score/rank summary differs')
            coverage = data['first_fold_half_coverage']
            required = int(np.ceil(cohort.sum() * plan['targets']['each_observed_type_recall']))
            smallest = coverage['minimum_alert_point']
            if (coverage['required_detected'] != required
                    or smallest['threshold'] != float(np.sort(values[cohort])[-required])):
                raise ValueError('Highest inclusive subtype coverage threshold differs')
            direct_point(yd, values, smallest, cohort)
            points += 1
            best = coverage['maximum_precision_with_coverage_and_alert_budget']
            if best is not None:
                direct_point(yd, values, best, cohort)
                if best['cohort_detected'] < required or best['alert_rate'] > plan['targets']['maximum_alert_rate']:
                    raise ValueError('Diagnostic coverage or alert budget differs')
                points += 1
            if kind == '7.0':
                verify_night_bound(yd, values, cohort, data['pooled_night_optimistic_bound'])
    schema = signature['input_preparation_signature']
    weight = audit.weight_evidence(yf, tf)
    if any(result['training_weight_evidence'][key] != value for key, value in weight.items()):
        raise ValueError('Original type/class weight evidence differs')
    if result['numeric_normal_shift'] != audit.shift_evidence(nf, nd, yf, yd, schema['numeric_names']):
        raise ValueError('Normal-only temporal shift evidence differs')
    cohorts = {'past_normal': (nf, yf == 0), 'development_normal': (nd, yd == 0)}
    for kind in (b'3.0', b'7.0'):
        cohorts[f'past_type_{kind.decode()}'] = (nf, (yf == 1) & (tf == kind))
        cohorts[f'development_type_{kind.decode()}'] = (nd, (yd == 1) & (td == kind))
    for name, (matrix, mask) in cohorts.items():
        for field in audit.FIELDS:
            if result['context_by_cohort'][name][field] != audit.distribution(matrix[mask, schema['numeric_names'].index(field)]):
                raise ValueError('Original input cohort distribution differs')
    hour = schema['category_names'].index('time_bucket')
    for raw, counts in result['time_bucket_counts'].items():
        a, b = af[:, hour] == raw, ad[:, hour] == raw
        actual = {'past_normal': int((a & (yf == 0)).sum()), 'past_positive': int((a & (yf == 1)).sum()),
                  'development_normal': int((b & (yd == 0)).sum()),
                  'development_night_positive': int((b & (yd == 1) & (td == b'7.0')).sum())}
        if counts != actual:
            raise ValueError('Original time bucket labels differ')
    output = {'stage': 'first_fold_failure_audit_verified', 'new_models_fit': 0,
              'audit_report_sha256': audit.v3.old.digest(audit.REPORT),
              'verification_code_sha256': audit.v3.old.digest(__file__), 'rows': len(yd),
              'candidates': list(scores), 'direct_coverage_points_checked': points,
              'all_four_night_inclusive_bounds_direct_checked': True,
              'same_original_metrics_and_targets': True, 'past_weight_and_normal_shift_recomputed': True,
              'subtype_rank_and_original_context_summaries_checked': True,
              'original_time_bucket_label_counts_checked': True,
              'shared_feature_loader_and_summary_code': True, 'independent_features_regenerated': False,
              'independent_fraud_validation': False, 'operational_policy_selected': False}
    audit.v3.old.write_json(audit.REPORT.with_name('bank_peer_fusion_failure_verification.json'), output)
    print(json.dumps(output), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
