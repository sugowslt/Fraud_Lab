"""Preserve a fitted50-tree rejection; never relax or rewrite its protocol."""
import json
import time

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
import xgboost as xgb

import experiment_bank_peer_fusion_offset as candidate
import verify_bank_peer_fusion_mlp as support
import verify_bank_peer_fusion_failure as direct

v3, baseline = candidate.v3, candidate.baseline
REPORT = candidate.REPORT.with_name('bank_peer_fusion_context-xgb-offset50_2022Q1_rejection.json')
SCORES = candidate.SCORES.with_name('context-xgb-offset50-2022Q1-rejected-native.npy')


def measure(model, matrix, margin):
    if not np.array_equal(matrix.get_base_margin(), margin):
        raise ValueError('Aligned explicit native margin still required for rejection audit')
    scores, raw = model.predict(matrix), model.predict(matrix, output_margin=True)
    zero = xgb.DMatrix(matrix.get_data(), base_margin=np.zeros_like(margin),
                       feature_names=matrix.feature_names, feature_types=matrix.feature_types, nthread=8)
    trees = model.predict(zero, output_margin=True)
    if (scores.shape != margin.shape or not np.isfinite(scores).all() or not np.isfinite(raw).all()
            or not np.isfinite(trees).all() or (scores < 0).any() or (scores > 1).any()):
        raise ValueError('Finite native scores required even for rejected model')
    delta = raw.astype(np.float64) - margin
    gap = np.abs(delta - trees)
    limits = {'maximum_absolute_native_correction': float(np.max(np.abs(delta))),
              'minimum_native_correction': float(delta.min()), 'maximum_native_correction': float(delta.max()),
              'base_margin_addition_max_error': float(gap.max()),
              'sigmoid_max_error': float(np.max(np.abs(expit(raw) - scores))),
              'native_correction_over_1_plus_tolerance_rows': int((np.abs(delta) > 1.00001).sum()),
              'base_margin_addition_over_tolerance_rows': int((gap > 1e-5).sum()),
              'zero_margin_tree_output_unique_values': int(len(np.unique(trees))),
              'minimum_zero_margin_tree_output': float(trees.min()),
              'maximum_zero_margin_tree_output': float(trees.max()),
              'original_frozen_numeric_contract_passed': bool(np.max(np.abs(delta)) <= 1.00001
                                                           and gap.max() <= 1e-5
                                                           and np.max(np.abs(expit(raw) - scores)) <= 1e-5)}
    return scores, limits


def load():
    data = candidate.load_data()
    plan, nf, af, yf, tf, nd, ad, yd, td, controls, signature, processor = data
    record = v3.read(candidate.REPORT)
    v3.old.verify_resume(signature, record)
    if (record['stage'] != 'checkpointed_bounded_offset' or record['completed_rounds'] != 50
            or record['eligible_past_row_uses'] != len(yf) * 50 or len(record['round_loss']) != 50
            or not np.isfinite(record['round_loss']).all() or record['parameters'] != plan['parameters']
            or record['fit_rows'] != len(yf) or record['fit_positives'] != int(yf.sum())
            or record['fit_sample_rate'] != 1.):
        raise ValueError('Preserved actually fitted50-round candidate required; never refit')
    saved = candidate.load_processor(candidate.PROCESSOR, record['processor_sha256'])
    if not baseline.context.same_preprocessor(processor, saved):
        raise ValueError('Unchanged past-only retained processor required')
    weights = baseline.linear.past_weights(yf, tf)
    mf, md = nf[:, 0].astype(np.float32), nd[:, 0].astype(np.float32)
    train, fit_unknown, fit_sha = candidate.prepare(nf, af, saved, margin=mf, labels=yf, weights=weights)
    dev, dev_unknown, dev_sha = candidate.prepare(nd, ad, saved, margin=md)
    matrix_signature = {'fit_encoded_sha256': fit_sha, 'development_encoded_sha256': dev_sha,
                        'weights_sha256': v3.array_digest(weights), 'native_base_margins_sha256': v3.array_digest(mf, md)}
    if (record['matrix_signature'] != matrix_signature or record['encoded_features'] != 123
            or fit_unknown != record['fit_unknown_categories'] or dev_unknown != record['development_unknown_categories']
            or not np.array_equal(train.get_label(), yf.astype(np.float32))
            or not np.array_equal(train.get_weight(), weights.astype(np.float32))
            or not np.array_equal(train.get_base_margin(), mf)):
        raise ValueError('Rejected candidate still requires signed rows, weights, labels, margins and encoding')
    model = candidate.restore(candidate.CHECKPOINT, record['checkpoint_sha256'], signature, saved,
                              record['processor_sha256'], 50)
    if candidate.validate_model(model, saved, 50) != record['tree_bound']:
        raise ValueError('Original fitted tree bounds changed')
    return data, record, model, train, dev, mf, md


def results(data, record, model, train, dev, mf, md):
    plan, nf, af, yf, tf, nd, ad, yd, td, controls, signature, processor = data
    scores, numeric = measure(model, dev, md)
    training_scores, training_numeric = measure(model, train, mf)
    tree_proof = candidate.validate_model(model, processor, 50)
    if numeric['original_frozen_numeric_contract_passed']:
        raise ValueError('This audit handles a real numerical rejection, not a successful candidate')
    metrics = baseline.experiment.peer.history.diagnostic(yd, td, scores, plan['targets'])
    comparison = {name: baseline.experiment.peer.history.diagnostic(yd, td, values, plan['targets'])
                  for name, values in controls.items()}
    def flags(values, policy):
        return values >= policy['threshold'] if policy['feasible'] else np.zeros(len(values), dtype=bool)
    actual = flags(scores, metrics['policy'])
    changes = {name: candidate.protocol.audit.exchanges(yd, td, flags(values, comparison[name]['policy']), actual)[0]
               for name, values in controls.items()}
    frozen = v3.read(v3.ROOT / 'reports/bank_peer_fusion_support.json')
    parent = v3.read(v3.ROOT / 'reports/bank_peer_fusion_protocol.json')
    if (v3.old.digest(v3.ROOT / 'reports/bank_peer_fusion_support.json') != parent['support_audit_sha256']
            or len(yd) != frozen['first_fold_rows'] or int(yd.sum()) != frozen['first_fold_positives']
            or int(((td == b'7.0') & (yd == 1)).sum()) != 23
            or any(outer['fold']['observed_type7_positives'] for outer in parent['development_folds'][1:])):
        raise ValueError('Same original night population and optimistic support required')
    night = (yd == 1) & (td == b'7.0')
    bound = support.cohort_bound(yd, night, scores, frozen['fp_budget_global_optimistic'], frozen['required_night_detected'])
    direct.verify_night_bound(yd, scores, night, bound)
    from sklearn.metrics import average_precision_score
    return scores, {'stage': 'bounded_offset_fit_rejected', 'new_models_fit_in_audit': 0,
                    'actual_research_candidate_fits': 1, 'configuration': plan['configuration'],
                    'signature': signature, 'candidate_record_sha256': v3.old.digest(candidate.REPORT),
                    'checkpoint_path': record['checkpoint_path'], 'checkpoint_sha256': record['checkpoint_sha256'],
                    'processor_path': record['processor_path'], 'processor_sha256': record['processor_sha256'],
                    'fit_rows': len(yf), 'fit_positives': int(yf.sum()), 'fit_sample_rate': 1.,
                    'development_rows': len(yd), 'development_positives': int(yd.sum()), 'completed_rounds': 50,
                    'eligible_past_row_uses': record['eligible_past_row_uses'], 'tree_bound': tree_proof,
                    'past_weighted_loss_first': record['round_loss'][0], 'past_weighted_loss_last': record['round_loss'][-1],
                    'numeric_development': numeric, 'numeric_training': training_numeric,
                    'constant_tree_only': tree_proof['leaves'] == tree_proof['trees'],
                    'no_context_split_learned': tree_proof['leaves'] == tree_proof['trees'],
                    'original_numeric_tolerance_unchanged': 1e-5, 'candidate_rejected': True,
                    'four_goals_verified': False, **metrics, 'controls': comparison,
                    'same_fold_changes_at_each_candidate_diagnostic_threshold': changes,
                    'night_common_threshold_optimistic_bound': bound,
                    'later_fit_expansion_blocked_by_numeric_failure': True,
                    'later_fit_expansion_blocked_by_night_bound': bound['cannot_reach_required_even_with_all_other_folds_perfect'],
                    'training_in_sample_ap': float(average_precision_score(yf, training_scores)),
                    'training_in_sample_not_generalization': True, 'unknown_counts': record['development_unknown_categories'],
                    'common_policy_selected': False, 'runtime_model_changed': False,
                    'independent_features_regenerated': False, 'independent_fraud_validation': False,
                    'operational_release_ready': False}


def run():
    if baseline.experiment.stopped():
        return
    started = time.monotonic()
    data, record, model, train, dev, mf, md = load()
    scores, result = results(data, record, model, train, dev, mf, md)
    restored_processor = candidate.load_processor(candidate.PROCESSOR, record['processor_sha256'])
    nd, ad = data[5], data[6]
    restored_dev, _, encoded_sha = candidate.prepare(nd, ad, restored_processor, margin=md)
    restored = candidate.restore(candidate.CHECKPOINT, record['checkpoint_sha256'], data[10], restored_processor,
                                 record['processor_sha256'], 50)
    if not np.array_equal(scores, restored.predict(restored_dev)) or encoded_sha != record['matrix_signature']['development_encoded_sha256']:
        raise ValueError('Rejected full native/checkpoint/processor replay still must match')
    result.update(audit_code_sha256=v3.old.digest(__file__), native_checkpoint_processor_reload_full_scores_exact=True)
    if SCORES.exists():
        if not np.array_equal(scores, np.load(SCORES, allow_pickle=False)):
            raise ValueError('Preserve rejected native scores; never overwrite changed results')
    else:
        v3.old.save_scores(SCORES, scores)
    result.update(score_path=SCORES.relative_to(v3.ROOT).as_posix(), score_sha256=v3.old.digest(SCORES))
    if REPORT.exists():
        previous = v3.read(REPORT)
        if any(previous.get(key) != value for key, value in result.items()):
            raise ValueError('Preserve actual rejection report; no overwrite')
    else:
        result['audit_seconds'] = round(time.monotonic() - started, 3)
        v3.old.write_json(REPORT, result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
