"""Replay a saved candidate; independently check scalar root and split witnesses."""
import json

import numpy as np
from scipy.optimize import bisect
from scipy.special import expit
from threadpoolctl import threadpool_limits

import experiment_bank_peer_fusion_calibrated as candidate

v3 = candidate.v3
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_context-xgb-calibrated50_2022Q1_verification.json'


def main():
    if candidate.baseline.experiment.stopped():
        return
    plan = candidate.protocol.specification()
    _, nf, af, yf, tf, nd, ad, yd, td, controls, original, processor = candidate.source.load_data()
    record = v3.read(candidate.REPORT)
    expected_signature = {'protocol_sha256': v3.old.digest(candidate.protocol.OUTPUT),
        'source_signature': original, 'base_heads': original['base_heads'],
        'code_sha256': v3.old.digest(candidate.__file__), 'xgboost_version': candidate.xgb.__version__,
        'scipy_version': candidate.scipy.__version__}
    v3.old.verify_resume(expected_signature, record)
    if record['stage'] not in candidate.TERMINAL or not record['scalar_component_completed']:
        raise ValueError('Completed scalar and terminal candidate required')
    candidate.verify_parts(record)
    scalar = v3.read(candidate.SCALAR)
    mf, md = nf[:, 0].astype(np.float32), nd[:, 0].astype(np.float32)
    weights = candidate.baseline.linear.past_weights(yf, tf).astype(np.float32)
    expected_scalar_source = {'protocol_sha256': expected_signature['protocol_sha256'],
        'margin_sha256': v3.array_digest(mf), 'labels_sha256': v3.array_digest(yf),
        'types_sha256': v3.array_digest(tf), 'native_weights_sha256': v3.array_digest(weights)}
    if scalar['signature'] != expected_scalar_source or scalar['solver'] != plan['solver']:
        raise ValueError('Saved scalar past source or frozen solver differs')
    raw, y, w = mf.astype(np.float64), yf.astype(np.float64), weights.astype(np.float64)
    def gradient(b):
        return float(np.sum(w * (expit(raw + b) - y), dtype=np.float64) / w.sum())
    # Bisection and direct sums, independently of the fitted Brent/dot procedure.
    root = bisect(gradient, *plan['solver']['bracket'], xtol=1e-10, rtol=1e-12, maxiter=100)
    b = scalar['b']
    gap = abs(root - b)
    loss = float(np.sum(w * (np.logaddexp(0., raw + b) - y * (raw + b)), dtype=np.float64) / w.sum())
    if gap > 1e-8 or abs(gradient(b)) > 1e-10 or abs(loss - scalar['weighted_logloss_after']) > 1e-10:
        raise ValueError('Independent scalar convex-root/loss replay differs')
    saved = candidate.source.load_processor(candidate.PROCESSOR, record['processor_sha256'])
    if not candidate.baseline.context.same_preprocessor(processor, saved):
        raise ValueError('Original past preprocessing differs')
    train, fu, fs = candidate.prepare(nf, af, saved, raw_margin=mf, b=b, labels=yf, weights=weights)
    matrix_signature = {'fit_encoded_sha256': fs, 'raw_fit_margin_sha256': v3.array_digest(mf),
        'native_fit_margin_sha256': v3.array_digest(train.get_base_margin()),
        'native_weights_sha256': v3.array_digest(train.get_weight()), 'labels_sha256': v3.array_digest(train.get_label())}
    if matrix_signature != record['matrix_signature'] or fu != record['fit_unknown_categories']:
        raise ValueError('Encoded past source, native labels/weights/margins differ')
    p = candidate.mechanism.probabilities_before(None, train, 0)
    g, h = candidate.mechanism.derivatives(p, train.get_label(), train.get_weight())
    values = train.get_data().toarray()
    witness_count, maximum_sum_gap = 0, 0.
    for j, name in enumerate(train.feature_names):
        best = record['past_support']['fields'][name]['best']
        if best is None:
            continue
        left = values[:, j] < best['threshold_right_inclusive']
        lg, lh = float(g[left].sum(dtype=np.float64)), float(h[left].sum(dtype=np.float64))
        rg, rh = float(g[~left].sum(dtype=np.float64)), float(h[~left].sum(dtype=np.float64))
        actual = np.array([lg, lh, rg, rh])
        stored = np.array([best[k] for k in ('left_gradient', 'left_hessian', 'right_gradient', 'right_hessian')])
        maximum_sum_gap = max(maximum_sum_gap, float(np.max(np.abs(actual - stored))))
        parent, _ = candidate.mechanism.gain(lg + rg, lh + rh)
        gl, _ = candidate.mechanism.gain(lg, lh)
        gr, _ = candidate.mechanism.gain(rg, rh)
        if (int(left.sum()) != best['left_rows'] or min(lh, rh) < 10.
                or np.max(np.abs(actual - stored)) > 1e-5
                or abs(float(gl + gr - parent) - best['split_gain']) > 1e-5):
            raise ValueError('Direct tied-row calibrated past split witness differs')
        witness_count += 1
    output = {'stage': 'calibrated_candidate_saved_outputs_verified', 'new_models_fit': 0,
        'record_sha256': v3.old.digest(candidate.REPORT), 'protocol_sha256': v3.old.digest(candidate.protocol.OUTPUT),
        'verification_code_sha256': v3.old.digest(__file__), 'independent_bisection_root_gap': gap,
        'past_split_witnesses_checked': witness_count, 'maximum_direct_sum_gap': maximum_sum_gap,
        'scalar_b': b, 'runtime_model_changed': False, 'common_policy_selected': False,
        'independent_fraud_validation': False, 'operational_release_ready': False}
    if record['stage'] == 'completed_calibrated_first_fold':
        if (record['completed_rounds'] != 50 or len(record['round_loss']) != 50
                or record['eligible_past_tree_row_uses'] != len(yf) * 50):
            raise ValueError('Full fifty-round past-row coverage required')
        dev, du, ds = candidate.prepare(nd, ad, saved, raw_margin=md, b=b)
        if du != record['development_unknown_categories'] or ds != record['development_encoded_sha256']:
            raise ValueError('Full development processor replay differs')
        scores = np.load(candidate.SCORES, allow_pickle=False)
        for path, sha in ((candidate.CHECKPOINT, record['checkpoint_sha256']),
                          (candidate.ARTIFACT, record['artifact_sha256'])):
            model = candidate.restore(path, sha, expected_signature, record['scalar_sha256'], saved,
                                      record['processor_sha256'], 50)
            if candidate.source.validate_model(model, saved, 50) != record['tree_bound']:
                raise ValueError('All stored shrunk leaf/context bounds differ')
            replay, numeric = candidate.compose(model, dev, raw_margin=md, b=b)
            if not np.array_equal(scores, replay) or numeric != record['numeric_development']:
                raise ValueError('Every saved/checkpoint/artifact/processor score differs')
        _, train_numeric = candidate.compose(model, train, raw_margin=mf, b=b)
        if train_numeric != record['numeric_training']:
            raise ValueError('Full-past numeric composition differs')
        result = candidate.diagnostic(yd, td, scores, controls, plan['targets'])
        if any(record[key] != value for key, value in result.items()):
            raise ValueError('All-type metrics, controls, exchange or night bound differs')
        flags = scores >= record['policy']['threshold'] if record['policy']['feasible'] else np.zeros(len(yd), dtype=bool)
        confusion = {'tp': int(((yd == 1) & flags).sum()), 'fp': int(((yd == 0) & flags).sum()),
                     'fn': int(((yd == 1) & ~flags).sum()), 'tn': int(((yd == 0) & ~flags).sum())}
        if confusion != record['diagnostic']['confusion']:
            raise ValueError('Direct alert confusion counts differ')
        output.update(full_saved_checkpoint_artifact_processor_scores_exact=True,
                      direct_confusion=confusion,
                      direct_type_hits={t.decode(): int(((td == t) & (yd == 1) & flags).sum())
                                        for t in np.unique(td[yd == 1])},
                      all_type_metrics_and_six_controls_verified=True,
                      night_bound_direct_counts_verified=True, context_bound_verified=True)
    elif record['completed_rounds'] != 0 or record['past_support']['tree_fit_supported']:
        raise ValueError('Unsupported scalar-only candidate must not fit trees')
    if OUTPUT.exists():
        if v3.read(OUTPUT) != output:
            raise ValueError('Preserve completed calibrated verification')
    else:
        v3.old.write_json(OUTPUT, output)
    print(json.dumps(output), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
