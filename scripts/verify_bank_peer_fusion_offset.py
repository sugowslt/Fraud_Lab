"""Replay the actual bounded-offset model and count same-boundary detections."""
import json

import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import experiment_bank_peer_fusion_offset as candidate
import verify_bank_peer_fusion_mlp as support
import verify_bank_peer_fusion_failure as direct

OUTPUT = candidate.REPORT.with_name('bank_peer_fusion_context-xgb-offset50_2022Q1_verification.json')


def main():
    baseline, v3 = candidate.baseline, candidate.v3
    if baseline.experiment.stopped():
        return
    plan, nf, af, yf, tf, nd, ad, yd, td, controls, signature, processor = candidate.load_data()
    record = v3.read(candidate.REPORT)
    v3.old.verify_resume(signature, record)
    if (record['stage'] != candidate.COMPLETED or record['completed_rounds'] != candidate.protocol.ROUNDS
            or record['parameters'] != candidate.protocol.PARAMETERS or record['configuration'] != plan['configuration']
            or record['fit_rows'] != len(yf) or record['fit_positives'] != int(yf.sum())
            or record['fit_sample_rate'] != 1. or record['eligible_past_row_uses'] != len(yf) * candidate.protocol.ROUNDS
            or len(record['round_loss']) != candidate.protocol.ROUNDS or not np.isfinite(record['round_loss']).all()):
        raise ValueError('Completed frozen full-past50-round bounded offset required')
    saved_processor = candidate.load_processor(candidate.PROCESSOR, record['processor_sha256'])
    if not baseline.context.same_preprocessor(processor, saved_processor):
        raise ValueError('Original past-only95 statistics and28 category vocabulary must match')
    weights = baseline.linear.past_weights(yf, tf)
    mf, md = nf[:, 0].astype(np.float32), nd[:, 0].astype(np.float32)
    train, fit_unknown, fit_sha = candidate.prepare(nf, af, saved_processor, margin=mf, labels=yf, weights=weights)
    dev, dev_unknown, dev_sha = candidate.prepare(nd, ad, saved_processor, margin=md)
    expected_matrix = {'fit_encoded_sha256': fit_sha, 'development_encoded_sha256': dev_sha,
                       'weights_sha256': v3.array_digest(weights), 'native_base_margins_sha256': v3.array_digest(mf, md)}
    types = {kind.decode(): int(((tf == kind) & (yf == 1)).sum()) for kind in np.unique(tf[yf == 1])}
    if (record['matrix_signature'] != expected_matrix or record['fit_positive_types'] != types
            or not np.array_equal(train.get_label(), yf.astype(np.float32))
            or not np.array_equal(train.get_weight(), weights.astype(np.float32))
            or not np.array_equal(train.get_base_margin(), mf) or not np.array_equal(dev.get_base_margin(), md)
            or fit_unknown != record['fit_unknown_categories'] or dev_unknown != record['development_unknown_categories']
            or record['encoded_features'] != 123):
        raise ValueError('Native training rows, labels, balanced weights or margin alignment differ')
    model = candidate.restore(candidate.ARTIFACT, record['artifact_sha256'], signature, saved_processor,
                              record['processor_sha256'], candidate.protocol.ROUNDS)
    checkpoint = candidate.restore(candidate.CHECKPOINT, record['checkpoint_sha256'], signature, saved_processor,
                                   record['processor_sha256'], candidate.protocol.ROUNDS)
    proof = candidate.validate_model(model, saved_processor, candidate.protocol.ROUNDS)
    scores, correction = candidate.prediction_checks(model, dev, md)
    if (proof != record['tree_bound'] or correction != record['actual_correction']
            or v3.old.digest(candidate.SCORES) != record['score_sha256']
            or not np.array_equal(scores, np.load(candidate.SCORES, allow_pickle=False))
            or not np.array_equal(scores, checkpoint.predict(dev))
            or not record['native_checkpoint_reload_full_scores_exact']
            or not record['numeric_processor_reload_full_scores_exact']):
        raise ValueError('All original/checkpoint/numeric processor/reloaded scores or bounds differ')
    result = baseline.experiment.peer.history.diagnostic(yd, td, scores, plan['targets'])
    control_results = {name: baseline.experiment.peer.history.diagnostic(yd, td, values, plan['targets'])
                       for name, values in controls.items()}
    if any(record[key] != value for key, value in result.items()) or record['controls'] != control_results:
        raise ValueError('Actual candidate and same-source controls differ')
    def alerts(values, policy):
        return values >= policy['threshold'] if policy['feasible'] else np.zeros(len(values), dtype=bool)
    flags = alerts(scores, record['policy'])
    tp, fp = int((flags & (yd == 1)).sum()), int((flags & (yd == 0)).sum())
    if tp != record['diagnostic']['confusion']['tp'] or fp != record['diagnostic']['confusion']['fp']:
        raise ValueError('Direct whole-population confusion counts differ')
    changes = {}
    for name, values in controls.items():
        old = alerts(values, control_results[name]['policy'])
        changes[name], _ = candidate.protocol.audit.exchanges(yd, td, old, flags)
    frozen_path = v3.ROOT / 'reports/bank_peer_fusion_support.json'
    parent = v3.read(v3.ROOT / 'reports/bank_peer_fusion_protocol.json')
    if v3.old.digest(frozen_path) != parent['support_audit_sha256']:
        raise ValueError('Original pooled optimistic support changed')
    frozen = v3.read(frozen_path)
    night = (yd == 1) & (td == b'7.0')
    if (len(yd) != frozen['first_fold_rows'] or int(yd.sum()) != frozen['first_fold_positives']
            or int(night.sum()) != 23 or any(outer['fold']['observed_type7_positives'] for outer in parent['development_folds'][1:])):
        raise ValueError('Same first-fold-only night population required')
    bound = support.cohort_bound(yd, night, scores, frozen['fp_budget_global_optimistic'], frozen['required_night_detected'])
    direct.verify_night_bound(yd, scores, night, bound)
    fit_scores, fit_correction = candidate.prediction_checks(model, train, mf)
    output = {'stage': 'bounded_offset_first_fold_verified', 'record_sha256': v3.old.digest(candidate.REPORT),
              'verification_code_sha256': v3.old.digest(__file__), 'new_models_fit': 0,
              'full_scores_exact': True, 'native_checkpoint_processor_reload_exact': True,
              'retained_past_statistics_and_original_category_vocabulary_exact': True,
              'original_type_balanced_weights_verified_in_native_float32': True,
              'all_past_rows_per_round_verified': True, 'base_heads_processor_correction_versions_bound': True,
              'fit_rows': len(yf), 'development_rows': len(yd), 'numeric_features': 95, 'encoded_features': 123,
              'processor_version': 4, 'unknown_counts': dev_unknown, 'tree_bound': proof,
              'actual_development_correction': correction, 'actual_training_correction': fit_correction,
              'training_in_sample_ap': float(average_precision_score(yf, fit_scores)),
              'training_in_sample_not_generalization': True,
              'same_fold_changes_at_each_candidate_diagnostic_threshold': changes,
              'night_common_threshold_optimistic_bound': bound,
              'later_fit_expansion_blocked_by_night_bound': bound['cannot_reach_required_even_with_all_other_folds_perfect'],
              'large_gap_rank_guarantee': plan['rank_guarantee'], 'all_old_alerts_or_close_ranks_preserved': False,
              'base_margin_native_float32_rounding_not_exact_original_probability': True,
              'ubj_training_settings_reapplied_from_signed_protocol_not_assumed_serialized': True,
              'independent_features_regenerated': False, 'independent_fraud_validation': False,
              'operational_policy_selected': False, 'runtime_model_changed': False,
              'operational_release_ready': False}
    if OUTPUT.exists():
        if v3.read(OUTPUT) != output:
            raise ValueError('Preserve completed offset verification; no overwrite')
    else:
        v3.old.write_json(OUTPUT, output)
    print(json.dumps(output), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
