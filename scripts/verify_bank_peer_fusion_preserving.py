"""Independent direct counting of saved rank/context audit; no model fit."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
import audit_bank_peer_fusion_preserving as audit

OUTPUT = audit.REPORT.with_name('bank_peer_fusion_preserving_verification.json')


def direct_bound(y, cohort, margin, delta, budget, required):
    positives = margin[cohort] + delta
    normals = margin[y == 0] - delta
    cuts = np.unique(positives)
    hits = [int((positives >= cut).sum()) for cut in cuts]
    false = [int((normals >= cut).sum()) for cut in cuts]
    maximum = max((n for n, f in zip(hits, false, strict=True) if f <= budget), default=0)
    index = np.flatnonzero(np.asarray(hits) >= required)
    needed = min(false[i] for i in index)
    return maximum, needed


def main():
    if audit.baseline.experiment.stopped():
        return
    plan, nf, af, yf, tf, nd, ad, yd, td, scores, _, support, signature = audit.load()
    record = audit.v3.read(audit.REPORT)
    audit.v3.old.verify_resume(signature, record)
    if record['stage'] != 'preserving_score_context_audit_completed' or record['new_models_fit'] != 0:
        raise ValueError('Completed no-fit preserving audit required')
    recomputed = {name: audit.baseline.experiment.peer.history.diagnostic(yd, td, value, plan['targets'])
                  for name, value in scores.items()}
    if recomputed != record['candidates']:
        raise ValueError('Same-source candidate diagnostics differ')
    old = audit.flags(scores['history142'], recomputed['history142'])
    points = 0
    for name, evidence in record['exchanges_from_history142'].items():
        current = audit.flags(scores[name], recomputed[name])
        # Count boolean intersections directly rather than invoking audit.exchanges.
        masks = {'lost_positive': (yd == 1) & old & ~current,
                 'recovered_positive': (yd == 1) & ~old & current,
                 'retained_positive': (yd == 1) & old & current,
                 'new_false_positive': (yd == 0) & ~old & current,
                 'removed_false_positive': (yd == 0) & old & ~current}
        for label, mask in masks.items():
            counts = evidence['at_each_candidate_p90_diagnostic_only'][label]
            if counts['rows'] != np.count_nonzero(mask):
                raise ValueError('Direct exchange counts differ')
            for kind, n in counts['positive_types'].items():
                if n != np.count_nonzero(mask & (td == kind.encode())):
                    raise ValueError('Direct subtype exchange counts differ')
            context = evidence['context'][label]
            if context != audit.context(nd, ad, mask, plan['numeric_names'], plan['category_names']):
                raise ValueError('Context cohort summary differs')
            for i, name in enumerate(plan['category_names']):
                if context['categories'][name] != {str(k): int(np.count_nonzero(ad[mask, i] == k)) for k in set(ad[mask, i])}:
                    raise ValueError('Direct category counts differ')
            points += 1
    night = (yd == 1) & (td == b'7.0')
    for key, bound in record['bounded_correction_night_oracles'].items():
        maximum, minimum = direct_bound(yd, night, nd[:, 0], float(key), support['fp_budget_global_optimistic'], support['required_night_detected'])
        if maximum != bound['oracle_maximum_cohort_detected'] or minimum != bound['oracle_minimum_fp_for_required']:
            raise ValueError('Direct inclusive bounded oracle differs')
    if record['reused_and_support'] != support['and_support_bounds']:
        raise ValueError('Existing signed AND evidence changed')
    output = {'stage': 'preserving_audit_direct_counts_verified', 'audit_sha256': audit.v3.old.digest(audit.REPORT),
              'verification_code_sha256': audit.v3.old.digest(__file__), 'new_models_fit': 0,
              'same_source_rows_targets_scores_verified': True, 'candidate_diagnostics_verified': len(scores),
              'direct_exchange_cohorts_verified': points, 'direct_oracle_bounds_verified': 2,
              'context_and_category_mapping_verified': True, 'oracle_is_unavailable_label_bound_not_model': True,
              'independent_features_regenerated': False, 'independent_fraud_validation': False,
              'runtime_model_changed': False, 'common_policy_selected': False}
    if OUTPUT.exists():
        if audit.v3.read(OUTPUT) != output:
            raise ValueError('Preserve completed preserving verification')
    else:
        audit.v3.old.write_json(OUTPUT, output)
    print(json.dumps(output), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
