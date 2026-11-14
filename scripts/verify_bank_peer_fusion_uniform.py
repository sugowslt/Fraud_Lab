"""Replay the uniform-weight fit and compare ranks with frozen controls."""
import json

import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import experiment_bank_peer_fusion_uniform as candidate
import verify_bank_peer_fusion_mlp as support
import verify_bank_peer_fusion_failure as direct


def main():
    baseline, v3 = candidate.baseline, candidate.v3
    if baseline.experiment.stopped():
        return
    plan, nf, af, yf, tf, nd, ad, yd, td, controls, signature = candidate.load_data()
    record = v3.read(candidate.REPORT)
    v3.old.verify_resume(signature, record)
    if (record['stage'] != 'completed_uniform_context_mlp_first_fold'
            or record['completed_epochs'] != plan['training']['epochs']
            or record['configuration'] != plan['configuration']):
        raise ValueError('Completed frozen full-epoch uniform MLP required')
    bundle = baseline.linear.load_bundle(candidate.CHECKPOINT, record['checkpoint_sha256'])
    schema = signature['source_mlp_signature']['input_preparation_signature']
    processor = baseline.context.fit_preprocessor(nf, af, schema['numeric_names'], schema['category_names'])
    arrays = baseline.load_export(candidate.ARTIFACT, record['artifact_sha256'])
    old_record = v3.read(baseline.REPORT)
    old_arrays = baseline.load_export(baseline.ARTIFACT, old_record['artifact_sha256'])
    if (not baseline.context.same_preprocessor(processor, bundle['processor'])
            or not baseline.context.same_preprocessor(processor, baseline.validate_export(arrays))
            or not baseline.context.same_preprocessor(processor, baseline.validate_export(old_arrays))):
        raise ValueError('Uniform/weighted-control past-only preprocessing differs')
    model, settings = bundle['classifier'], plan['training']
    keys = ('solver', 'activation', 'batch_size', 'learning_rate_init', 'alpha', 'random_state',
            'early_stopping', 'tol', 'n_iter_no_change')
    weights = np.ones(len(yf), dtype=np.float64)
    if (model.t_ != len(yf) * record['completed_epochs'] or model.hidden_layer_sizes != baseline.HIDDEN
            or model.max_iter != settings['epochs'] or not model.shuffle or model.out_activation_ != 'logistic'
            or not np.array_equal(model.classes_, [0, 1])
            or any(getattr(model, key) != settings[key] for key in keys)
            or any(not np.array_equal(arrays[f'weight_{i}'], model.coefs_[i])
                   or not np.array_equal(arrays[f'intercept_{i}'], model.intercepts_[i]) for i in range(3))
            or v3.array_digest(weights) != record['weights_sha256']
            or not np.array_equal(candidate.uniform_weights(yf, tf), weights)):
        raise ValueError('Uniform weights, full-past model settings or row usage differs')
    train, fit_unknown = baseline.context.transform(nf, af, processor)
    dev, dev_unknown = baseline.context.transform(nd, ad, processor)
    if (fit_unknown != record['fit_unknown_categories'] or dev_unknown != record['development_unknown_categories']
            or fit_unknown != old_record['fit_unknown_categories'] or dev_unknown != old_record['development_unknown_categories']
            or train.shape[1] != record['encoded_features'] or train.shape[1] != old_record['encoded_features']):
        raise ValueError('Same one-hot schema or unknown counts differ')
    scores, unknown = baseline.exported_predict(nd, ad, arrays)
    if (unknown != dev_unknown or v3.old.digest(candidate.SCORES) != record['score_sha256']
            or not np.array_equal(scores, np.load(candidate.SCORES, allow_pickle=False))
            or not np.array_equal(scores, model.predict_proba(dev)[:, 1])):
        raise ValueError('All uniform native/export/saved scores must match')
    result = baseline.experiment.peer.history.diagnostic(yd, td, scores, plan['targets'])
    control_results = {name: baseline.experiment.peer.history.diagnostic(yd, td, values, plan['targets'])
                       for name, values in controls.items()}
    if any(result[key] != record[key] for key in result) or control_results != record['controls']:
        raise ValueError('Uniform diagnostic/control populations differ')
    def alerts(values, policy):
        return values >= policy['threshold'] if policy['feasible'] else np.zeros(len(values), dtype=bool)
    flags = alerts(scores, record['policy'])
    changes = {}
    for name, values in controls.items():
        old = alerts(values, control_results[name]['policy'])
        changes[name] = {'positive_recovered': int(((yd == 1) & flags & ~old).sum()),
                         'positive_lost': int(((yd == 1) & ~flags & old).sum()),
                         'new_false_positives': int(((yd == 0) & flags & ~old).sum()),
                         'removed_false_positives': int(((yd == 0) & ~flags & old).sum())}
    frozen = v3.read(v3.ROOT / 'reports/bank_peer_fusion_support.json')
    if v3.old.digest(v3.ROOT / 'reports/bank_peer_fusion_support.json') != plan['support_audit_sha256']:
        raise ValueError('Original night optimistic support changed')
    night = (yd == 1) & (td == b'7.0')
    parent = v3.read(v3.ROOT / 'reports/bank_peer_fusion_protocol.json')
    if (len(yd) != frozen['first_fold_rows'] or int(yd.sum()) != frozen['first_fold_positives']
            or int(night.sum()) != 23 or any(unit['fold']['observed_type7_positives'] for unit in parent['development_folds'][1:])):
        raise ValueError('Original first-fold night population differs')
    bound = support.cohort_bound(yd, night, scores, frozen['fp_budget_global_optimistic'], frozen['required_night_detected'])
    direct.verify_night_bound(yd, scores, night, bound)
    if flags.any():
        tp, fp = int((flags & (yd == 1)).sum()), int((flags & (yd == 0)).sum())
        if (tp != record['diagnostic']['confusion']['tp'] or fp != record['diagnostic']['confusion']['fp']):
            raise ValueError('Direct uniform policy counts differ')
    output = {'stage': 'uniform_context_mlp_first_fold_verified', 'record_sha256': v3.old.digest(candidate.REPORT),
              'verification_code_sha256': v3.old.digest(__file__), 'new_models_fit': 0,
              'full_scores_exact': True, 'native_export_reload_exact': True, 'same_past_preprocessing_and_input_schema': True,
              'uniform_row_weights_verified': True, 'all_past_rows_per_epoch_verified': True,
              'fit_rows': len(yf), 'development_rows': len(yd), 'encoded_features': train.shape[1],
              'unknown_counts': dev_unknown, 'training_in_sample_ap': float(average_precision_score(yf, model.predict_proba(train)[:, 1])),
              'same_fold_changes_at_each_candidate_diagnostic_threshold': changes,
              'night_common_threshold_optimistic_bound': bound,
              'later_fit_expansion_blocked_by_night_bound': bound['cannot_reach_required_even_with_all_other_folds_perfect'],
              'scope_of_loss_ablation': 'One initialization/first viewed synthetic fold; observed changes reflect this training-weight intervention, not proof of a general cause or expected future improvement',
              'independent_features_regenerated': False, 'independent_fraud_validation': False,
              'operational_policy_selected': False, 'runtime_model_changed': False}
    v3.old.write_json(v3.ROOT / 'reports/bank_peer_fusion_context-mlp32x16-row-uniform_2022Q1_verification.json', output)
    print(json.dumps(output), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
