"""Replay the completed first linear fusion without additional fitting."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
import experiment_bank_peer_fusion_linear as linear


def main():
    plan, xf, yf, tf, xd, yd, td, control, expected = linear.load_data()
    v3 = linear.v3
    record = v3.read(linear.REPORT)
    v3.old.verify_resume(expected, record)
    if record['stage'] != 'completed_score_linear_first_fold' or record['completed_epochs'] != plan['meta_training']['epochs']:
        raise ValueError('Completed frozen full-epoch model required')
    bundle = linear.load_bundle(linear.ARTIFACT, record['artifact_sha256'])
    mean, scale = xf.mean(axis=0), xf.std(axis=0)
    scale[scale == 0] = 1.
    if not np.array_equal(mean, bundle['mean']) or not np.array_equal(scale, bundle['scale']):
        raise ValueError('Past-only preprocessing differs')
    if bundle['classifier'].t_ != len(yf) * record['completed_epochs']:
        raise ValueError('All past rows per epoch required')
    if v3.array_digest(linear.past_weights(yf, tf)) != record['weights_sha256']:
        raise ValueError('Past-only training weights differ')
    scores = bundle['classifier'].predict_proba((xd - mean) / scale)[:, 1]
    if v3.old.digest(linear.SCORES) != record['score_sha256'] or not np.array_equal(scores, np.load(linear.SCORES, allow_pickle=False)):
        raise ValueError('Full saved prediction replay differs')
    result = linear.experiment.peer.history.diagnostic(yd, td, scores, plan['targets'])
    if any(result[k] != record[k] for k in result): raise ValueError('All diagnostic counts differ')
    output = {'stage': 'linear_fusion_first_fold_reload_verified', 'record_sha256': v3.old.digest(linear.REPORT),
              'verification_code_sha256': v3.old.digest(__file__), 'full_scores_exact': True,
              'past_only_scaler_and_weights_exact': True, 'new_models_fit': 0,
              'fit_rows': len(yf), 'development_rows': len(yd), 'independent_fraud_validation': False}
    v3.old.write_json(v3.ROOT / 'reports/bank_peer_fusion_score-linear_2022Q1_verification.json', output)
    print(json.dumps(output), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8): main()
