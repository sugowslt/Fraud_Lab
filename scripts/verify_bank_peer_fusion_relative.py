"""Replay one relative-input candidate without fitting or changing old exports."""
import json

import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import experiment_bank_peer_fusion_relative as candidate
import verify_bank_peer_fusion_mlp as support
import verify_bank_peer_fusion_failure as direct

OUTPUT = candidate.REPORT.with_name('bank_peer_fusion_context-mlp32x16-relative_2022Q1_verification.json')


def main():
    baseline, v3 = candidate.baseline, candidate.v3
    if baseline.experiment.stopped():
        return
    plan, nf, af, yf, tf, nd, ad, yd, td, controls, signature, processor = candidate.load_data()
    record = v3.read(candidate.REPORT)
    v3.old.verify_resume(signature, record)
    if (record['stage'] != 'completed_relative_context_mlp_first_fold'
            or record['completed_epochs'] != plan['training']['epochs']
            or record['configuration'] != plan['configuration']):
        raise ValueError('Completed frozen relative-input first fold required')
    bundle = baseline.linear.load_bundle(candidate.CHECKPOINT, record['checkpoint_sha256'])
    arrays = candidate.load_export(candidate.ARTIFACT, record['artifact_sha256'])
    old_record = v3.read(baseline.REPORT)
    old_arrays = baseline.load_export(baseline.ARTIFACT, old_record['artifact_sha256'])
    selected_old = candidate.select_processor(baseline.validate_export(old_arrays))
    if (not baseline.context.same_preprocessor(processor, bundle['processor'])
            or not baseline.context.same_preprocessor(processor, candidate.validate_export(arrays))
            or not baseline.context.same_preprocessor(processor, selected_old)
            or processor['numeric_names'] != plan['numeric_names']
            or processor['category_names'] != plan['category_names']):
        raise ValueError('Retained past-only statistics and unchanged vocabulary differ')
    model, settings = bundle['classifier'], plan['training']
    keys = ('solver', 'activation', 'batch_size', 'learning_rate_init', 'alpha', 'random_state',
            'early_stopping', 'tol', 'n_iter_no_change')
    weights = baseline.linear.past_weights(yf, tf)
    if (model.t_ != len(yf) * record['completed_epochs'] or model.hidden_layer_sizes != baseline.HIDDEN
            or model.max_iter != settings['epochs'] or not model.shuffle or model.out_activation_ != 'logistic'
            or not np.array_equal(model.classes_, [0, 1])
            or any(getattr(model, key) != settings[key] for key in keys)
            or any(not np.array_equal(arrays[f'weight_{i}'], model.coefs_[i])
                   or not np.array_equal(arrays[f'intercept_{i}'], model.intercepts_[i]) for i in range(3))
            or v3.array_digest(weights) != record['weights_sha256']
            or record['weights_sha256'] != old_record['weights_sha256']
            or record['fit_positive_types'] != old_record['fit_positive_types']):
        raise ValueError('Same type-balanced weights, settings or full-past usage differ')
    train, fit_unknown = baseline.context.transform(nf, af, processor)
    dev, dev_unknown = baseline.context.transform(nd, ad, processor)
    if (fit_unknown != record['fit_unknown_categories'] or dev_unknown != record['development_unknown_categories']
            or fit_unknown != old_record['fit_unknown_categories'] or dev_unknown != old_record['development_unknown_categories']
            or train.shape[1] != 123 or train.shape[1] != record['encoded_features']
            or old_record['encoded_features'] - train.shape[1] != len(candidate.protocol.OMITTED)):
        raise ValueError('Declared ten-field reduction or category mapping differs')
    scores, unknown = candidate.exported_predict(nd, ad, arrays)
    if (unknown != dev_unknown or v3.old.digest(candidate.SCORES) != record['score_sha256']
            or not np.array_equal(scores, np.load(candidate.SCORES, allow_pickle=False))
            or not np.array_equal(scores, model.predict_proba(dev)[:, 1])):
        raise ValueError('All relative native/export/saved scores must match')
    result = baseline.experiment.peer.history.diagnostic(yd, td, scores, plan['targets'])
    control_results = {name: baseline.experiment.peer.history.diagnostic(yd, td, values, plan['targets'])
                       for name, values in controls.items()}
    if any(result[key] != record[key] for key in result) or control_results != record['controls']:
        raise ValueError('Relative diagnostic/control populations differ')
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
    frozen_path = v3.ROOT / 'reports/bank_peer_fusion_support.json'
    if v3.old.digest(frozen_path) != plan['support_audit_sha256']:
        raise ValueError('Original optimistic support changed')
    frozen = v3.read(frozen_path)
    parent = v3.read(v3.ROOT / 'reports/bank_peer_fusion_protocol.json')
    night = (yd == 1) & (td == b'7.0')
    if (len(yd) != frozen['first_fold_rows'] or int(yd.sum()) != frozen['first_fold_positives']
            or int(night.sum()) != 23 or any(unit['fold']['observed_type7_positives'] for unit in parent['development_folds'][1:])):
        raise ValueError('Same first-fold-only night population required')
    bound = support.cohort_bound(yd, night, scores, frozen['fp_budget_global_optimistic'], frozen['required_night_detected'])
    direct.verify_night_bound(yd, scores, night, bound)
    if flags.any():
        tp, fp = int((flags & (yd == 1)).sum()), int((flags & (yd == 0)).sum())
        if tp != record['diagnostic']['confusion']['tp'] or fp != record['diagnostic']['confusion']['fp']:
            raise ValueError('Direct relative diagnostic counts differ')
    output = {'stage': 'relative_context_mlp_first_fold_verified', 'record_sha256': v3.old.digest(candidate.REPORT),
              'verification_code_sha256': v3.old.digest(__file__), 'new_models_fit': 0,
              'full_scores_exact': True, 'native_export_reload_exact': True,
              'retained_past_statistics_and_original_category_vocabulary_exact': True,
              'original_type_balanced_weights_verified': True, 'all_past_rows_per_epoch_verified': True,
              'fit_rows': len(yf), 'development_rows': len(yd), 'numeric_features': nf.shape[1],
              'encoded_features': train.shape[1], 'numeric_export_version': 3, 'unknown_counts': dev_unknown,
              'training_in_sample_ap': float(average_precision_score(yf, model.predict_proba(train)[:, 1])),
              'training_in_sample_not_generalization': True,
              'same_fold_changes_at_each_candidate_diagnostic_threshold': changes,
              'night_common_threshold_optimistic_bound': bound,
              'later_fit_expansion_blocked_by_night_bound': bound['cannot_reach_required_even_with_all_other_folds_perfect'],
              'scope_of_input_ablation': plan['initialization_limit'] + '; viewed synthetic first fold only, no universal causal or future-performance claim',
              'independent_features_regenerated': False, 'independent_fraud_validation': False,
              'operational_policy_selected': False, 'runtime_model_changed': False}
    if OUTPUT.exists():
        if v3.read(OUTPUT) != output:
            raise ValueError('Preserve completed relative verification; no overwrite')
    else:
        v3.old.write_json(OUTPUT, output)
    print(json.dumps(output), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
