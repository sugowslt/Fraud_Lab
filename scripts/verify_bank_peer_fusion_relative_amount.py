"""Independently reconstruct128 inputs, native scores and all saved diagnostics; no fit."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
import xgboost as xgb
import experiment_bank_peer_fusion_relative_amount as candidate
import verify_bank_peer_fusion_context_only as direct

v3, adapter, old = candidate.v3, candidate.adapter, candidate.calibrated
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_context-xgb-relative-amount128_2022Q1_verification.json'


def matrix(n, a, amounts, processor, selection, scales, raw, b, labels=None, weights=None):
    full, unknown, full_sha = candidate.source.prepare(n, a, processor,
        margin=raw, labels=labels, weights=weights)
    base = full.get_data().toarray()[:, 1:].astype(np.float32)
    relative = ((amounts.astype(np.float64) - scales['mean']) / scales['scale']).astype(np.float32)
    values = np.column_stack((base, relative)).astype(np.float32)
    names = full.feature_names[1:] + list(candidate.protocol.support.NAMES)
    if names != selection['tree_feature_names'] or values.shape != (len(raw), 128) or not np.isfinite(values).all():
        raise ValueError('Direct original123/122 plus relative6 input differs')
    selected = xgb.DMatrix(values, label=labels, weight=weights,
        base_margin=(raw.astype(np.float64) + b).astype(np.float32),
        feature_names=names, feature_types=['q'] * 128, nthread=8)
    return selected, unknown, {'original_full_encoded_sha256': full_sha,
        'original_selected_encoded_sha256': v3.array_digest(base),
        'expanded_encoded_sha256': v3.array_digest(values),
        'scaled_amount_sha256': v3.array_digest(relative)}


def main():
    if candidate.baseline.experiment.stopped():
        return
    plan = candidate.protocol.specification()
    _, nf, af, yf, tf, nd, ad, yd, td, controls, original, processor = candidate.source.load_data()
    record = v3.read(candidate.REPORT)
    sig = candidate.signature(original)
    v3.old.verify_resume(sig, record)
    candidate.verify_parts(record)
    if (record['stage'] != 'completed_relative_amount_first_fold' or record['completed_rounds'] != 50
            or len(record['round_loss']) != 50 or len(record['round_seconds']) != 50
            or record['eligible_past_tree_row_uses'] != len(yf) * 50
            or record['actual_research_candidate_fits'] != 1 or record['scalar_component_fits'] != 0):
        raise ValueError('Exactly one complete50 relative fit and no scalar fit required')
    saved = candidate.source.load_processor(v3.ROOT / record['processor_path'], record['processor_sha256'])
    if not candidate.baseline.context.same_preprocessor(processor, saved):
        raise ValueError('Original past-only processor changed')
    # Read and calculate scaling here without calling the training adapter or loader.
    if v3.old.digest(candidate.support.ARRAYS) != record['relative_arrays_sha256']:
        raise ValueError('Frozen relative source arrays changed')
    with np.load(candidate.support.ARRAYS, allow_pickle=False) as source:
        past, development = source['past_amount'].copy(), source['development_amount'].copy()
        mean = np.mean(past, axis=0, dtype=np.float64)
        scale = np.std(past.astype(np.float64), axis=0)
        scale[scale <= 1e-12] = 1.
        if not np.array_equal(mean, source['mean']) or not np.array_equal(scale, source['scale']):
            raise ValueError('Independent all-past relative scaling differs')
        with np.load(candidate.support.residual.SOURCE_IDS, allow_pickle=False) as ids:
            if (not np.array_equal(source['past_rowids'], ids['past_oof_rowids'])
                    or not np.array_equal(source['development_rowids'], ids['development_rowids'])):
                raise ValueError('Independent full source rowids differ')
    scales = adapter.load_scale(candidate.SCALE, record['amount_scale_sha256'])
    if (not np.array_equal(scales['mean'], mean) or not np.array_equal(scales['scale'], scale)
            or scales['fit_values_sha256'].item() != v3.array_digest(past)):
        raise ValueError('Serialized six-scaler all-past provenance differs')
    selection = v3.read(candidate.SELECTION)
    adapter.validate_selection(selection, saved, record['processor_sha256'], record['amount_scale_sha256'])
    mf, md = nf[:, 0].astype(np.float32), nd[:, 0].astype(np.float32)
    weights = candidate.baseline.linear.past_weights(yf, tf).astype(np.float32)
    b = candidate.original.source_scalar(record, mf, yf, tf, weights)
    train, fu, fs = matrix(nf, af, past, saved, selection, scales, mf, b, yf, weights)
    actual = {**fs, 'raw_fit_margin_sha256': v3.array_digest(mf),
        'native_fit_margin_sha256': v3.array_digest(train.get_base_margin()),
        'native_weights_sha256': v3.array_digest(train.get_weight()), 'labels_sha256': v3.array_digest(train.get_label())}
    dev, du, ds = matrix(nd, ad, development, saved, selection, scales, md, b)
    if (actual != record['matrix_signature'] or fu != record['fit_unknown_categories']
            or ds != record['development_matrix_signature'] or du != record['development_unknown_categories']):
        raise ValueError('Entire independently encoded128 inputs/labels/weights/margins differ')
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
            raise ValueError('Independent128 past split witness differs')
        count += 1
    stored_scores = np.load(candidate.SCORES, allow_pickle=False)
    for path, sha in ((candidate.CHECKPOINT, record['checkpoint_sha256']), (candidate.ARTIFACT, record['artifact_sha256'])):
        model = adapter.restore(path, sha, sig, record['scalar_sha256'], saved, record['processor_sha256'],
            selection, record['selection_sha256'], scales, record['amount_scale_sha256'], 50)
        if adapter.validate_model(model, selection, 50) != record['tree_bound']:
            raise ValueError('Every tree/depth/leaf128 split differs')
        replay, delta, numeric = direct.scores(model, dev, md, b)
        train_scores, train_delta, train_numeric = direct.scores(model, train, mf, b)
        if (not np.array_equal(replay, stored_scores) or numeric != record['numeric_development']
                or train_numeric != record['numeric_training']):
            raise ValueError('Full checkpoint/artifact/processor/selection/scaler scores differ')
    result = candidate.summarize(yf, tf, train_scores, train_delta, yd, td, replay, delta,
                                mf, md, b, weights, controls, plan['targets'])
    if any(record[k] != value for k, value in result.items()):
        raise ValueError('All-type scores/exchanges/thresholds/four targets/night bound differ')
    flags = replay >= record['policy']['threshold'] if record['policy']['feasible'] else np.zeros(len(yd), dtype=bool)
    confusion = {'tp': int(((yd == 1) & flags).sum()), 'fp': int(((yd == 0) & flags).sum()),
        'fn': int(((yd == 1) & ~flags).sum()), 'tn': int(((yd == 0) & ~flags).sum())}
    if confusion != record['diagnostic']['confusion']:
        raise ValueError('Direct relative diagnostic confusion differs')
    for kind in np.unique(td[yd == 1]):
        mask = (yd == 1) & (td == kind)
        subtype = record['diagnostic']['subtypes'][kind.decode()]
        if int(mask.sum()) != subtype['positives'] or int((mask & flags).sum()) != subtype['detected']:
            raise ValueError('Direct every-subtype numerator/denominator differs')
    output = {'stage': 'relative_amount_candidate_saved_outputs_verified', 'new_models_fit': 0,
        'record_sha256': v3.old.digest(candidate.REPORT), 'protocol_sha256': v3.old.digest(candidate.protocol.OUTPUT),
        'verification_code_sha256': v3.old.digest(__file__), 'past_split_witnesses_checked': count,
        'maximum_direct_sum_gap': sum_error, 'original123_122_plus_relative6_inputs_verified': True,
        'full_saved_checkpoint_artifact_processor_selection_scaler_scores_exact': True,
        'original_scalar_reused_without_optimization': True, 'all_types_and_four_goals_checked': True,
        'confusion': confusion, 'numeric_development': numeric, 'numeric_training': train_numeric,
        'runtime_model_changed': False, 'common_policy_selected': False,
        'independent_fraud_validation': False, 'operational_release_ready': False}
    if OUTPUT.exists():
        if v3.read(OUTPUT) != output:
            raise ValueError('Preserve completed relative amount verification')
    else:
        v3.old.write_json(OUTPUT, output)
    print(json.dumps(output), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
