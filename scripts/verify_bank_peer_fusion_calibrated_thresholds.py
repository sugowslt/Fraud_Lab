"""Directly separate fixed-threshold correction effects and threshold movement."""
import json

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

import audit_bank_peer_fusion_calibrated as audit
import verify_bank_peer_fusion_calibrated_audit as verified

candidate, v3 = audit.candidate, audit.v3
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_calibrated_threshold_verification.json'


def counts(y, flags):
    tp = int(((y == 1) & flags).sum())
    fp = int(((y == 0) & flags).sum())
    return {'tp': tp, 'fp': fp, 'fn': int(y.sum()) - tp,
            'tn': int((y == 0).sum()) - fp, 'alerts': tp + fp,
            'precision': tp / (tp + fp) if tp + fp else None,
            'recall': tp / int(y.sum()), 'alert_rate': (tp + fp) / len(y)}


def main():
    if candidate.baseline.experiment.stopped():
        return
    plan, data, record, _, _, _, _, raw, _, b = audit.load()
    y, kinds = data[7], data[8]
    stored, previous = v3.read(audit.REPORT), v3.read(verified.OUTPUT)
    if (previous['audit_sha256'] != v3.old.digest(audit.REPORT)
            or previous['verification_code_sha256'] != v3.old.digest(verified.__file__)
            or not previous['all_raw_encoded_source_case_arrays_exact']):
        raise ValueError('Completed prior direct case/path verification required')
    original = data[9]['history142']
    scalar = expit(raw.astype(np.float64) + b)
    full = np.load(candidate.SCORES, allow_pickle=False)
    metrics = stored['development_population']['metrics']
    old_flags = original >= metrics['original_history142']['policy']['threshold']
    before = scalar >= metrics['scalar_only']['policy']['threshold']
    fixed = full >= metrics['scalar_only']['policy']['threshold']
    after = full >= metrics['full_context']['policy']['threshold']
    if (not np.array_equal(before, old_flags)
            or metrics['full_context']['policy']['threshold'] <= metrics['scalar_only']['policy']['threshold']):
        raise ValueError('This saved candidate must exhibit identical base/scalar alerts and a raised diagnostic cut')
    points = {'scalar_only': counts(y, before), 'full_at_scalar_cut': counts(y, fixed),
              'full_at_own_cut': counts(y, after)}
    decomposition = {}
    for name, a, z in [('score_change_at_scalar_threshold', before, fixed),
                        ('threshold_change_on_full_scores', fixed, after), ('net_scalar_to_full', before, after)]:
        direct = {'lost_positive': int(((y == 1) & a & ~z).sum()),
                  'recovered_positive': int(((y == 1) & ~a & z).sum()),
                  'new_false_positive': int(((y == 0) & ~a & z).sum()),
                  'removed_false_positive': int(((y == 0) & a & ~z).sum())}
        if direct != stored['development_population']['threshold_decomposition_diagnostic_not_causal'][name]:
            raise ValueError('Direct fixed-cut versus moved-cut decomposition differs')
        decomposition[name] = direct
    lost = (y == 1) & before & ~after
    source_cases = {c['development_index']: c for c in stored['cases']}
    subtype_losses = {}
    for kind in np.unique(kinds[y == 1]):
        mask = lost & (kinds == kind)
        first = int((mask & ~fixed).sum())
        second = int((mask & fixed & ~after).sum())
        if first + second != int(mask.sum()):
            raise ValueError('Each lost subtype must be fully accounted for')
        for i in np.flatnonzero(mask):
            c = source_cases[int(i)]
            expected = {'original': True, 'scalar': True, 'full_at_scalar_threshold': bool(fixed[i]),
                        'full_at_own_threshold': False}
            if c['alerts'] != expected:
                raise ValueError('Saved changed case threshold flags differ')
        subtype_losses[kind.decode()] = {'lost': int(mask.sum()), 'crossed_fixed_cut': first,
                                         'lost_at_raised_cut': second}
    output = {'stage': 'calibrated_threshold_decomposition_directly_verified', 'new_models_fit': 0,
        'audit_sha256': v3.old.digest(audit.REPORT), 'case_verification_sha256': v3.old.digest(verified.OUTPUT),
        'verification_code_sha256': v3.old.digest(__file__), 'direct_stage_points': points,
        'direct_threshold_decomposition': decomposition, 'direct_lost_subtype_partition': subtype_losses,
        'base_scalar_all_alert_flags_exact': True, 'decomposition_not_a_causal_feature_ablation': True,
        'thresholds_not_selected_for_operation': True, 'common_policy_selected': False,
        'runtime_model_changed': False, 'independent_fraud_validation': False, 'operational_release_ready': False}
    if OUTPUT.exists():
        if v3.read(OUTPUT) != output:
            raise ValueError('Preserve completed threshold verification')
    else:
        v3.old.write_json(OUTPUT, output)
    print(json.dumps(output), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
