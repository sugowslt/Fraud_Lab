"""Replay first-fold MLP and check its inclusive-threshold night support."""
import json

import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import experiment_bank_peer_fusion_mlp as mlp


def cohort_bound(labels, cohort, scores, fp_budget, required):
    """Exact optimistic support; viewed labels give a bound, never a policy."""
    if (labels.ndim != 1 or not len(labels) or cohort.shape != labels.shape or cohort.dtype != bool
            or scores.shape != labels.shape or not np.isin(labels, [0, 1]).all()
            or np.any(cohort & (labels != 1)) or not np.isfinite(scores).all()
            or (scores < 0).any() or (scores > 1).any() or type(fp_budget) is not int or fp_budget < 0
            or type(required) is not int or not 0 < required <= int(cohort.sum())):
        raise ValueError('Invalid inclusive-threshold support inputs')
    negatives, positives = np.sort(scores[labels == 0]), np.sort(scores[cohort])
    cuts = np.unique(positives)
    false = len(negatives) - np.searchsorted(negatives, cuts, side='left')
    hits = len(positives) - np.searchsorted(positives, cuts, side='left')
    maximum = int(hits[false <= fp_budget].max()) if (false <= fp_budget).any() else 0
    needed_cut = positives[-required]
    needed_fp = int(len(negatives) - np.searchsorted(negatives, needed_cut, side='left'))
    return {'maximum_cohort_detected_with_fp_budget': maximum,
            'cohort_positives': len(positives), 'required_cohort_detected': required,
            'minimum_first_fold_fp_for_required': needed_fp,
            'inclusive_threshold_for_required_diagnostic_only': float(needed_cut),
            'optimistic_global_fp_budget': fp_budget,
            'cannot_reach_required_even_with_all_other_folds_perfect': maximum < required}


def main():
    if mlp.experiment.stopped():
        return
    plan, nf, af, yf, tf, nd, ad, yd, td, controls, signature = mlp.load_data()
    v3 = mlp.v3
    record = v3.read(mlp.REPORT)
    v3.old.verify_resume(signature, record)
    if record['stage'] != 'completed_context_mlp_first_fold' or record['completed_epochs'] != plan['meta_training']['epochs']:
        raise ValueError('Completed frozen full-epoch MLP required')
    bundle = mlp.linear.load_bundle(mlp.CHECKPOINT, record['checkpoint_sha256'])
    schema = signature['input_preparation_signature']
    processor = mlp.context.fit_preprocessor(nf, af, schema['numeric_names'], schema['category_names'])
    arrays = mlp.load_export(mlp.ARTIFACT, record['artifact_sha256'])
    if (not mlp.context.same_preprocessor(processor, bundle['processor'])
            or not mlp.context.same_preprocessor(processor, mlp.validate_export(arrays))):
        raise ValueError('MLP checkpoint/export past-only preprocessing differs')
    model, settings = bundle['classifier'], plan['meta_training']
    keys = ('solver', 'activation', 'batch_size', 'learning_rate_init', 'alpha', 'random_state',
            'early_stopping', 'tol', 'n_iter_no_change')
    if (model.t_ != len(yf) * record['completed_epochs'] or model.hidden_layer_sizes != mlp.HIDDEN
            or model.max_iter != settings['epochs'] or not model.shuffle or model.out_activation_ != 'logistic'
            or not np.array_equal(model.classes_, [0, 1])
            or any(getattr(model, key) != settings[key] for key in keys)
            or any(not np.array_equal(arrays[f'weight_{i}'], model.coefs_[i])
                   or not np.array_equal(arrays[f'intercept_{i}'], model.intercepts_[i]) for i in range(3))
            or v3.array_digest(mlp.linear.past_weights(yf, tf)) != record['weights_sha256']):
        raise ValueError('MLP full-past model settings or weights differ')
    train, fit_unknown = mlp.context.transform(nf, af, processor)
    dev, dev_unknown = mlp.context.transform(nd, ad, processor)
    if (fit_unknown != record['fit_unknown_categories'] or dev_unknown != record['development_unknown_categories']
            or train.shape[1] != record['encoded_features']):
        raise ValueError('MLP one-hot schema or unknown counts differ')
    scores, unknown = mlp.exported_predict(nd, ad, arrays)
    if (unknown != dev_unknown or v3.old.digest(mlp.SCORES) != record['score_sha256']
            or not np.array_equal(scores, np.load(mlp.SCORES, allow_pickle=False))
            or not np.array_equal(scores, model.predict_proba(dev)[:, 1])):
        raise ValueError('All MLP native/export/saved scores must match')
    result = mlp.experiment.peer.history.diagnostic(yd, td, scores, plan['targets'])
    control_results = {name: mlp.experiment.peer.history.diagnostic(yd, td, values, plan['targets'])
                       for name, values in controls.items()}
    if any(result[k] != record[k] for k in result) or control_results != record['controls']:
        raise ValueError('MLP diagnostic populations or controls differ')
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
    support_path = v3.ROOT / 'reports/bank_peer_fusion_support.json'
    if v3.old.digest(support_path) != plan['support_audit_sha256']:
        raise ValueError('Frozen optimistic support evidence changed')
    support = v3.read(support_path)
    night = (yd == 1) & (td == b'7.0')
    if (len(yd) != support['first_fold_rows'] or int(yd.sum()) != support['first_fold_positives']
            or int(night.sum()) != sum(unit['fold']['observed_type7_positives'] for unit in plan['development_folds'])
            or any(unit['fold']['observed_type7_positives'] for unit in plan['development_folds'][1:])):
        raise ValueError('Original first-fold-only night population differs')
    bound = cohort_bound(yd, night, scores, support['fp_budget_global_optimistic'], support['required_night_detected'])
    cut = bound['inclusive_threshold_for_required_diagnostic_only']
    if (int(((scores >= cut) & (yd == 0)).sum()) != bound['minimum_first_fold_fp_for_required']
            or int(((scores >= cut) & night).sum()) < bound['required_cohort_detected']):
        raise ValueError('Direct inclusive support counts differ')
    behavior = {'training_in_sample_ap': float(average_precision_score(yf, model.predict_proba(train)[:, 1])),
                'training_in_sample_not_generalization': True, 'development_ap': record['ap'],
                'same_fold_changes_at_each_candidate_diagnostic_threshold': changes,
                'night_common_threshold_optimistic_bound': bound, 'causal_explanation_proven': False,
                'limits': 'Viewed synthetic development labels; bound covers this fixed first-fold MLP with one common inclusive threshold, not every model or rule; train AP is in-sample'}
    output = {'stage': 'context_mlp_first_fold_reload_verified', 'record_sha256': v3.old.digest(mlp.REPORT),
              'verification_code_sha256': v3.old.digest(__file__), 'full_scores_exact': True,
              'numeric_export_and_native_checkpoint_exact': True, 'past_only_preprocessing_and_weights_exact': True,
              'categorical_mapping_correspondence_verified': True, 'unknown_counts': dev_unknown,
              'all_past_rows_per_epoch_verified': True, 'new_models_fit': 0,
              'fit_rows': len(yf), 'development_rows': len(yd), 'encoded_features': train.shape[1],
              'behavior_diagnostic': behavior, 'support_audit_sha256': plan['support_audit_sha256'],
              'independent_features_regenerated': False, 'independent_fraud_validation': False}
    v3.old.write_json(v3.ROOT / 'reports/bank_peer_fusion_context-mlp32x16_2022Q1_verification.json', output)
    print(json.dumps(output), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
