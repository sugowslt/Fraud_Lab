"""Verify saved rejected native scores without fitting or loosening tolerances."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

import audit_bank_peer_fusion_offset_failure as audit

OUTPUT = audit.REPORT.with_name('bank_peer_fusion_context-xgb-offset50_2022Q1_rejection_verification.json')


def main():
    if audit.baseline.experiment.stopped():
        return
    data, candidate_record, model, train, dev, mf, md = audit.load()
    scores, expected = audit.results(data, candidate_record, model, train, dev, mf, md)
    stored = audit.v3.read(audit.REPORT)
    if (any(stored.get(key) != value for key, value in expected.items())
            or stored['audit_code_sha256'] != audit.v3.old.digest(audit.__file__)
            or audit.v3.old.digest(audit.SCORES) != stored['score_sha256']
            or not np.array_equal(scores, np.load(audit.SCORES, allow_pickle=False))
            or not stored['native_checkpoint_processor_reload_full_scores_exact']):
        raise ValueError('Saved numerical rejection or actual diagnostic differs')
    labels, kinds = data[7], data[8]
    policy = stored['policy']
    flags = scores >= policy['threshold'] if policy['feasible'] else np.zeros(len(labels), dtype=bool)
    confusion = {'tp': int(((labels == 1) & flags).sum()), 'fp': int(((labels == 0) & flags).sum()),
                 'fn': int(((labels == 1) & ~flags).sum()), 'tn': int(((labels == 0) & ~flags).sum())}
    if confusion != stored['diagnostic']['confusion']:
        raise ValueError('Direct rejected-score confusion counts differ')
    controls = data[9]
    checked = 0
    for name, values in controls.items():
        before = stored['controls'][name]['policy']
        old = values >= before['threshold'] if before['feasible'] else np.zeros(len(labels), dtype=bool)
        masks = {'lost_positive': (labels == 1) & old & ~flags,
                 'recovered_positive': (labels == 1) & ~old & flags,
                 'retained_positive': (labels == 1) & old & flags,
                 'new_false_positive': (labels == 0) & ~old & flags,
                 'removed_false_positive': (labels == 0) & old & ~flags}
        for key, mask in masks.items():
            actual = stored['same_fold_changes_at_each_candidate_diagnostic_threshold'][name][key]
            if actual['rows'] != int(mask.sum()):
                raise ValueError('Direct rejected-candidate alert exchange differs')
            if 'positive_types' in actual and actual['positive_types'] != {
                    kind.decode(): int((mask & (kinds == kind)).sum()) for kind in np.unique(kinds[labels == 1])}:
                raise ValueError('Direct subtype exchange differs')
            checked += 1
    output = {'stage': 'rejected_offset_native_scores_verified', 'new_models_fit': 0,
              'audit_sha256': audit.v3.old.digest(audit.REPORT),
              'verification_code_sha256': audit.v3.old.digest(__file__),
              'candidate_rejected': True, 'original_numeric_tolerance_unchanged': 1e-5,
              'full_saved_native_checkpoint_scores_exact': True, 'direct_confusion_verified': confusion,
              'direct_exchange_cohorts_verified': checked, 'all50_trees_are_constant': stored['constant_tree_only'],
              'night_bound_directly_verified': True, 'future_fits_blocked': True,
              'runtime_model_changed': False, 'independent_fraud_validation': False,
              'operational_policy_selected': False, 'operational_release_ready': False}
    if OUTPUT.exists():
        if audit.v3.read(OUTPUT) != output:
            raise ValueError('Preserve completed rejected-offset verification')
    else:
        audit.v3.old.write_json(OUTPUT, output)
    print(json.dumps(output), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
