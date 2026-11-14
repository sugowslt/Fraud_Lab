"""Verify the first context-linear checkpoint and numeric export without fitting."""
import json

import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import experiment_bank_peer_fusion_context as context


def main():
    if context.experiment.stopped():
        return
    plan, nf, af, yf, tf, nd, ad, yd, td, controls, signature = context.load_data()
    v3 = context.v3
    record = v3.read(context.REPORT)
    v3.old.verify_resume(signature, record)
    if record['stage'] != 'completed_context_linear_first_fold' or record['completed_epochs'] != plan['meta_training']['epochs']:
        raise ValueError('Completed frozen full-epoch context-linear model required')
    bundle = context.linear.load_bundle(context.CHECKPOINT, record['checkpoint_sha256'])
    processor = context.fit_preprocessor(nf, af, signature['numeric_names'], signature['category_names'])
    arrays = context.load_export(context.ARTIFACT, record['artifact_sha256'])
    numeric_processor = context.validate_export(arrays)
    if not context.same_preprocessor(processor, bundle['processor']) or not context.same_preprocessor(processor, numeric_processor):
        raise ValueError('Checkpoint or numeric export differs from past-only preprocessing')
    model = bundle['classifier']
    settings = plan['meta_training']
    keys = ('solver', 'activation', 'batch_size', 'learning_rate_init', 'alpha', 'random_state',
            'early_stopping', 'tol', 'n_iter_no_change')
    if (model.t_ != len(yf) * record['completed_epochs'] or model.hidden_layer_sizes != ()
            or model.max_iter != settings['epochs'] or not model.shuffle
            or not np.array_equal(model.classes_, [0, 1])
            or any(getattr(model, key) != settings[key] for key in keys)
            or not np.array_equal(arrays['weight'], model.coefs_[0])
            or not np.array_equal(arrays['intercept'], model.intercepts_[0])
            or v3.array_digest(context.linear.past_weights(yf, tf)) != record['weights_sha256']):
        raise ValueError('Full-past model, fixed settings or weights differ')
    train, fit_unknown = context.transform(nf, af, processor)
    dev, dev_unknown = context.transform(nd, ad, processor)
    if (fit_unknown != record['fit_unknown_categories'] or dev_unknown != record['development_unknown_categories']
            or train.shape[1] != record['encoded_features']):
        raise ValueError('One-hot unknown counts or encoded schema differ')
    scores, unknown = context.exported_predict(nd, ad, arrays)
    if (unknown != dev_unknown or v3.old.digest(context.SCORES) != record['score_sha256']
            or not np.array_equal(scores, np.load(context.SCORES, allow_pickle=False))
            or not np.array_equal(scores, model.predict_proba(dev)[:, 1])):
        raise ValueError('All native and numeric saved predictions must match')
    result = context.experiment.peer.history.diagnostic(yd, td, scores, plan['targets'])
    control_results = {name: context.experiment.peer.history.diagnostic(yd, td, values, plan['targets'])
                       for name, values in controls.items()}
    if any(result[k] != record[k] for k in result) or control_results != record['controls']:
        raise ValueError('Diagnostic populations or control counts differ')
    # These are diagnostics after viewed development labels, not model selection
    # or independent performance. Meta-training scores are explicitly in-sample.
    train_scores = model.predict_proba(train)[:, 1]
    flags = scores >= record['policy']['threshold']
    changes = {}
    for name, values in controls.items():
        control_flags = values >= control_results[name]['policy']['threshold']
        changes[name] = {
            'positive_recovered': int(((yd == 1) & flags & ~control_flags).sum()),
            'positive_lost': int(((yd == 1) & ~flags & control_flags).sum()),
            'new_false_positives': int(((yd == 0) & flags & ~control_flags).sum()),
            'removed_false_positives': int(((yd == 0) & ~flags & control_flags).sum())}
    zero_std = np.flatnonzero(nf.std(axis=0) == 0)
    shifted = np.abs(dev[:, :len(processor['mean'])].mean(axis=0))
    largest = np.argsort(shifted)[-10:][::-1]
    behavior = {
        'training_in_sample_ap': float(average_precision_score(yf, train_scores)),
        'training_in_sample_not_generalization': True,
        'development_ap': record['ap'], 'same_fold_changes_at_each_candidate_diagnostic_threshold': changes,
        'largest_absolute_development_standardized_means': [
            {'feature': processor['numeric_names'][i], 'absolute_standardized_mean': float(shifted[i]),
             'linear_coefficient': float(model.coefs_[0][i, 0])} for i in largest],
        'past_constant_numeric_fields': [
            {'feature': processor['numeric_names'][i], 'future_changed_rows': int((nd[:, i] != nf[0, i]).sum()),
             'linear_coefficient': float(model.coefs_[0][i, 0])} for i in zero_std],
        'causal_explanation_proven': False,
        'limits': 'In-sample/development gap and shifted numeric inputs are observations; no causal ablation or independent validation'}
    output = {'stage': 'context_linear_first_fold_reload_verified', 'record_sha256': v3.old.digest(context.REPORT),
              'verification_code_sha256': v3.old.digest(__file__), 'full_scores_exact': True,
              'numeric_export_and_native_checkpoint_exact': True, 'past_only_preprocessing_and_weights_exact': True,
              'categorical_mapping_correspondence_verified': True, 'unknown_counts': dev_unknown,
              'all_past_rows_per_epoch_verified': True, 'new_models_fit': 0,
              'fit_rows': len(yf), 'development_rows': len(yd), 'encoded_features': train.shape[1],
              'behavior_diagnostic': behavior,
              'independent_features_regenerated': False, 'independent_fraud_validation': False}
    v3.old.write_json(v3.ROOT / 'reports/bank_peer_fusion_context-linear_2022Q1_verification.json', output)
    print(json.dumps(output), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
