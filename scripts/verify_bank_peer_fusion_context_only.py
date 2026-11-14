"""Reconstruct selected inputs and native scores; no fit or scalar optimization."""
import json
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
import xgboost as xgb

import experiment_bank_peer_fusion_context_only as candidate

v3, adapter, old = candidate.v3, candidate.adapter, candidate.old
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_context-xgb-no-base-split50_2022Q1_verification.json'


def matrix(n, a, processor, selection, raw, b, labels=None, weights=None):
    # Reconstruct from original123 directly, independently of the selected adapter.
    full, unknown, full_sha = candidate.source.prepare(n, a, processor,
        margin=raw, labels=labels, weights=weights)
    values = full.get_data().toarray()[:, 1:].astype(np.float32)
    names = full.feature_names[1:]
    if names != selection['tree_feature_names']:
        raise ValueError('Direct full123 to selected122 order differs')
    selected = xgb.DMatrix(values, label=labels, weight=weights,
        base_margin=(raw.astype(np.float64) + b).astype(np.float32),
        feature_names=names, feature_types=['q'] * 122, nthread=8)
    return selected, unknown, {'full_encoded_sha256': full_sha,
                              'selected_encoded_sha256': v3.array_digest(values)}


def scores(model, matrix, raw, b):
    zero = xgb.DMatrix(matrix.get_data(), base_margin=np.zeros_like(raw),
        feature_names=matrix.feature_names, feature_types=matrix.feature_types, nthread=8)
    correction = model.predict(zero, output_margin=True).astype(np.float64)
    leaf_sum = old.mechanism.leaf_reference(model, zero)
    combined = raw.astype(np.float64) + b + correction
    result = expit(combined)
    proof = {'maximum_absolute_context': float(np.max(np.abs(correction))),
        'tree_vs_leaf_sum_max_error': float(np.max(np.abs(correction - leaf_sum))),
        'float64_addition_max_error': float(np.max(np.abs((combined - (raw.astype(np.float64) + b)) - correction))),
        'scalar_separate_from_context_bound': True}
    if (not np.isfinite(result).all() or not np.isfinite(correction).all()
            or proof['maximum_absolute_context'] > 1.00001
            or np.max(np.abs(leaf_sum)) > 1.00001
            or proof['tree_vs_leaf_sum_max_error'] > 1e-5
            or proof['float64_addition_max_error'] > 1e-5):
        raise ValueError('Direct full-population numeric bounds failed')
    return result, correction, proof


def main():
    if candidate.baseline.experiment.stopped():
        return
    plan = candidate.protocol.specification()
    _, nf, af, yf, tf, nd, ad, yd, td, controls, original, processor = candidate.source.load_data()
    record = v3.read(candidate.REPORT)
    sig = candidate.signature(original)
    v3.old.verify_resume(sig, record)
    candidate.verify_parts(record)
    if (record['stage'] != 'completed_context_only_first_fold' or record['completed_rounds'] != 50
            or len(record['round_loss']) != 50 or record['eligible_past_tree_row_uses'] != len(yf) * 50
            or record['actual_research_candidate_fits'] != 1 or record['scalar_component_fits'] != 0):
        raise ValueError('Exactly one complete50 context fit and no scalar fit required')
    saved = candidate.source.load_processor(v3.ROOT / record['processor_path'], record['processor_sha256'])
    if not candidate.baseline.context.same_preprocessor(processor, saved):
        raise ValueError('Original past-only processor changed')
    selection = v3.read(candidate.SELECTION)
    adapter.validate_selection(selection, saved, record['processor_sha256'])
    mf, md = nf[:, 0].astype(np.float32), nd[:, 0].astype(np.float32)
    weights = candidate.baseline.linear.past_weights(yf, tf).astype(np.float32)
    b = candidate.source_scalar(record, mf, yf, tf, weights)
    train, fu, fs = matrix(nf, af, saved, selection, mf, b, yf, weights)
    actual = {**fs, 'raw_fit_margin_sha256': v3.array_digest(mf),
        'native_fit_margin_sha256': v3.array_digest(train.get_base_margin()),
        'native_weights_sha256': v3.array_digest(train.get_weight()),
        'labels_sha256': v3.array_digest(train.get_label())}
    dev, du, ds = matrix(nd, ad, saved, selection, md, b)
    if (actual != record['matrix_signature'] or fu != record['fit_unknown_categories']
            or ds != record['development_matrix_signature'] or du != record['development_unknown_categories']):
        raise ValueError('Direct entire full/selected encoding, labels, weights or margins differ')
    p = old.mechanism.probabilities_before(None, train, 0)
    g, h = old.mechanism.derivatives(p, train.get_label(), train.get_weight())
    values = train.get_data().toarray()
    count, sum_error = 0, 0.
    for j, name in enumerate(train.feature_names):
        best = record['past_support']['fields'][name]['best']
        if best is None:
            continue
        left = values[:, j] < best['threshold_right_inclusive']
        lg, lh = float(g[left].sum(dtype=np.float64)), float(h[left].sum(dtype=np.float64))
        rg, rh = float(g[~left].sum(dtype=np.float64)), float(h[~left].sum(dtype=np.float64))
        observed = np.array([lg, lh, rg, rh])
        stored = np.array([best[k] for k in ('left_gradient', 'left_hessian', 'right_gradient', 'right_hessian')])
        sum_error = max(sum_error, float(np.max(np.abs(observed - stored))))
        parent, _ = old.mechanism.gain(lg + rg, lh + rh)
        gl, _ = old.mechanism.gain(lg, lh)
        gr, _ = old.mechanism.gain(rg, rh)
        if (int(left.sum()) != best['left_rows'] or min(lh, rh) < 10.
                or np.max(np.abs(observed - stored)) > 1e-5
                or abs(float(gl + gr - parent) - best['split_gain']) > 1e-5):
            raise ValueError('Independent inclusive native past split witness differs')
        count += 1
    stored_scores = np.load(candidate.SCORES, allow_pickle=False)
    for path, sha in ((candidate.CHECKPOINT, record['checkpoint_sha256']), (candidate.ARTIFACT, record['artifact_sha256'])):
        model = adapter.restore(path, sha, sig, record['scalar_sha256'], saved,
            record['processor_sha256'], selection, record['selection_sha256'], 50)
        if adapter.validate_model(model, selection, 50) != record['tree_bound']:
            raise ValueError('Every tree/depth/leaf bound/selected split differs')
        replay, delta, numeric = scores(model, dev, md, b)
        train_scores, train_delta, train_numeric = scores(model, train, mf, b)
        if (not np.array_equal(replay, stored_scores) or numeric != record['numeric_development']
                or train_numeric != record['numeric_training']):
            raise ValueError('Full checkpoint/artifact/processor/selection scores or numerics differ')
    result = candidate.summarize(yf, tf, train_scores, train_delta, yd, td, replay, delta,
                                mf, md, b, weights, controls, plan['targets'])
    if any(record[k] != value for k, value in result.items()):
        raise ValueError('All-type scores/ranks/exchanges/thresholds/targets/night bound differ')
    flags = replay >= record['policy']['threshold'] if record['policy']['feasible'] else np.zeros(len(yd), dtype=bool)
    confusion = {'tp': int(((yd == 1) & flags).sum()), 'fp': int(((yd == 0) & flags).sum()),
                 'fn': int(((yd == 1) & ~flags).sum()), 'tn': int(((yd == 0) & ~flags).sum())}
    if confusion != record['diagnostic']['confusion']:
        raise ValueError('Direct diagnostic confusion differs')
    for kind in np.unique(td[yd == 1]):
        mask = (yd == 1) & (td == kind)
        subtype = record['diagnostic']['subtypes'][kind.decode()]
        if int(mask.sum()) != subtype['positives'] or int((mask & flags).sum()) != subtype['detected']:
            raise ValueError('Direct every-subtype numerator/denominator differs')
    output = {'stage': 'context_only_candidate_saved_outputs_verified', 'new_models_fit': 0,
        'record_sha256': v3.old.digest(candidate.REPORT), 'protocol_sha256': v3.old.digest(candidate.protocol.OUTPUT),
        'verification_code_sha256': v3.old.digest(__file__), 'past_split_witnesses_checked': count,
        'maximum_direct_sum_gap': sum_error, 'full_original123_and_selected122_inputs_verified': True,
        'full_saved_checkpoint_artifact_processor_selection_scores_exact': True,
        'original_scalar_reused_without_optimization': True, 'all_types_and_four_goals_checked': True,
        'confusion': confusion, 'numeric_development': numeric, 'numeric_training': train_numeric,
        'runtime_model_changed': False, 'common_policy_selected': False,
        'independent_fraud_validation': False, 'operational_release_ready': False}
    if OUTPUT.exists():
        if v3.read(OUTPUT) != output:
            raise ValueError('Preserve completed context-only verification')
    else:
        v3.old.write_json(OUTPUT, output)
    print(json.dumps(output), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
