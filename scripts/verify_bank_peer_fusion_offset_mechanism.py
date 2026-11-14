"""Direct masks verify past split witnesses; full numeric replay is not a new fit."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

import audit_bank_peer_fusion_offset_mechanism as audit

OUTPUT = audit.REPORT.with_name('bank_peer_fusion_offset_mechanism_verification.json')


def main():
    if audit.baseline.experiment.stopped():
        return
    plan = audit.protocol.specification()
    data, record, model, train, dev, mf, md = audit.rejected.load()
    stored = audit.v3.read(audit.REPORT)
    if (stored['protocol_sha256'] != audit.v3.old.digest(audit.protocol.OUTPUT)
            or stored['audit_code_sha256'] != audit.v3.old.digest(audit.__file__)
            or stored['candidate_signature'] != data[10]
            or stored['candidate_record_sha256'] != audit.v3.old.digest(audit.candidate.REPORT)
            or stored['rejection_report_sha256'] != audit.v3.old.digest(audit.rejected.REPORT)
            or stored['new_models_fit'] != 0 or not stored['candidate_remains_rejected']):
        raise ValueError('Preserved no-fit audit and original candidate bindings required')
    scores, numerical = audit.compose(model, dev, margin=md)
    _, past_numerical = audit.compose(model, train, margin=mf)
    if (audit.v3.old.digest(audit.SCORES) != stored['score_sha256']
            or not np.array_equal(scores, np.load(audit.SCORES, allow_pickle=False))
            or numerical != stored['new_formula_development'] or past_numerical != stored['new_formula_training']
            or not stored['new_composition_full_reload_exact']):
        raise ValueError('Full separately composed scores and fixed numeric checks differ')
    targets = audit.v3.read(audit.candidate.protocol.OUTPUT)['targets']
    metrics = audit.baseline.experiment.peer.history.diagnostic(data[7], data[8], scores, targets)
    if any(stored[key] != value for key, value in metrics.items()):
        raise ValueError('Same-boundary new composition diagnostic differs')
    native = np.load(audit.rejected.SCORES, allow_pickle=False)
    if float(np.max(np.abs(native - scores))) != stored['maximum_score_difference_from_native']:
        raise ValueError('Original rejected scores comparison differs')
    native_record = audit.v3.read(audit.rejected.REPORT)
    flags = scores >= stored['policy']['threshold']
    before = native >= native_record['policy']['threshold']
    changes, _ = audit.candidate.protocol.audit.exchanges(data[7], data[8], before, flags)
    if changes != stored['diagnostic_detection_changes_vs_rejected_native']:
        raise ValueError('New/native diagnostic exchanges differ')
    features = train.get_data().toarray()
    checked, saturated, maximum_sum_error, maximum_weight_error = 0, 0, 0., 0.
    def direct_gain(g, h):
        w = min(1., max(-1., -g / (h + 10.)))
        return -(2 * g * w + (h + 10.) * w * w), w
    for completed in audit.protocol.SNAPSHOTS:
        snapshot = stored['past_root_snapshots'][str(completed)]
        probabilities = audit.probabilities_before(model, train, completed)
        g, h = audit.derivatives(probabilities, train.get_label(), train.get_weight())
        root, weight = direct_gain(float(g.sum(dtype=np.float64)), float(h.sum(dtype=np.float64)))
        if abs(root - snapshot['root_gain']) > 1e-5 or weight != snapshot['clipped_root_weight']:
            raise ValueError('Direct past root sums differ')
        for j, name in enumerate(train.feature_names):
            best = snapshot['fields'][name]['best']
            if best is None:
                continue
            left = features[:, j] < best['threshold_right_inclusive']
            lg, lh = float(g[left].sum(dtype=np.float64)), float(h[left].sum(dtype=np.float64))
            rg, rh = float(g[~left].sum(dtype=np.float64)), float(h[~left].sum(dtype=np.float64))
            a, lw = direct_gain(lg, lh)
            b, rw = direct_gain(rg, rh)
            sum_error = max(abs(value - best[key]) for key, value in [('left_gradient', lg), ('left_hessian', lh),
                            ('right_gradient', rg), ('right_hessian', rh), ('split_gain', a + b - root)])
            weight_error = max(abs(lw - best['left_weight']), abs(rw - best['right_weight']))
            maximum_sum_error = max(maximum_sum_error, sum_error)
            maximum_weight_error = max(maximum_weight_error, weight_error)
            if (int(left.sum()) != best['left_rows'] or min(lh, rh) < 10.
                    or sum_error > plan['numeric_tolerance'] or weight_error > plan['numeric_tolerance']):
                raise ValueError(f'Direct tied-row past split witness differs: round={completed+1}, '
                                 f'feature={name}, sum_error={sum_error}, weight_error={weight_error}, '
                                 f'rows={int(left.sum())}/{best["left_rows"]}')
            checked += 1
            if weight == lw == rw == 1.:
                if abs(a + b - root + 10.) > 1e-5:
                    raise ValueError('Same clipped child weights must give minus-lambda gain')
                saturated += 1
    trees = [json.loads(tree) for tree in model.get_dump(dump_format='json')]
    if len(trees) != 50 or any('leaf' not in tree for tree in trees):
        raise ValueError('Current reused model must still have50 constant roots')
    output = {'stage': 'offset_past_split_witnesses_and_new_composition_verified', 'new_models_fit': 0,
              'audit_sha256': audit.v3.old.digest(audit.REPORT), 'verification_code_sha256': audit.v3.old.digest(__file__),
              'past_snapshots_verified': list(audit.protocol.SNAPSHOTS), 'direct_best_split_witnesses': checked,
              'direct_same_positive_saturated_weight_witnesses': saturated,
              'direct_vs_sorted_maximum_sum_error': maximum_sum_error,
              'direct_vs_sorted_maximum_weight_error': maximum_weight_error,
              'full_new_composition_scores_exact': True, 'fixed_numeric_tolerance': plan['numeric_tolerance'],
              'old_native_numeric_failure_not_overwritten': True, 'all50_constant_roots_verified': True,
              'new_training_or_unrestricted_setting_selected': False,
              'all_histogram_bins_or_all50_snapshots_independently_replayed': False,
              'shared_feature_generation_not_independent_labels': True,
              'candidate_remains_rejected': True, 'runtime_model_changed': False,
              'common_policy_selected': False, 'independent_fraud_validation': False}
    if OUTPUT.exists():
        if audit.v3.read(OUTPUT) != output:
            raise ValueError('Preserve completed mechanism verification')
    else:
        audit.v3.old.write_json(OUTPUT, output)
    print(json.dumps(output), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
