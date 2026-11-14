"""First frozen score-only logistic control, with resumable Adam epochs."""
import gc
import json
import time

import numpy as np
import skops.io as sio
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

import bank_peer_fusion_reuse as reused
import prepare_bank_peer_fusion_warmup as storage

source, experiment, v3 = reused.source, reused.experiment, reused.v3
REPORT = v3.ROOT / 'reports/bank_peer_fusion_score-linear_2022Q1.json'
ARTIFACT = v3.ROOT / 'models/bank_window_candidates/peer-fusion/score-linear/2022Q1/model.skops'
SCORES = v3.ROOT / 'data/.bank-peer-fusion-cache/score-linear-2022Q1.npy'
ALLOWED_TYPES = {'sklearn.neural_network._stochastic_optimizers.AdamOptimizer'}


def score_features(supervised, novelty, epsilon):
    if (supervised.ndim != 1 or supervised.shape != novelty.shape or not len(supervised)
            or not np.isfinite(supervised).all() or not np.isfinite(novelty).all()
            or (supervised < 0).any() or (supervised > 1).any() or (novelty < 0).any()
            or not 0 < epsilon < .5):
        raise ValueError('Invalid base fusion scores')
    p = np.clip(supervised.astype(np.float64), epsilon, 1 - epsilon)
    return np.column_stack((np.log(p) - np.log1p(-p), novelty))


def past_weights(labels, kinds):
    if labels.ndim != 1 or labels.shape != kinds.shape or not np.isin(labels, [0, 1]).all():
        raise ValueError('Invalid past labels')
    positive = labels == 1
    if not positive.any() or positive.all(): raise ValueError('Both past classes required')
    observed = np.unique(kinds[positive])
    weights = np.full(len(labels), len(labels) / (2 * (~positive).sum()), dtype=np.float64)
    for kind in observed:
        mask = positive & (kinds == kind)
        weights[mask] = len(labels) / (2 * len(observed) * mask.sum())
    return weights


def load_bundle(path, sha):
    if v3.old.digest(path) != sha: raise ValueError('Fusion checkpoint changed')
    types = sio.get_untrusted_types(file=path)
    if not set(types) <= ALLOWED_TYPES: raise ValueError('Unexpected checkpoint types')
    return sio.load(path, trusted=types)


def load_data():
    plan, _, _, _, data, expected, _ = reused.load_block()
    outer = plan['development_folds'][0]
    if outer['fold']['id'] != '2022Q1': raise ValueError('Frozen first outer fold differs')
    warm_path = v3.ROOT / 'reports/bank_peer_fusion_warmup_2021Q4.json'
    extended_path = v3.ROOT / 'reports/bank_peer_fusion_2022Q1Q3.json'
    warm, extended = v3.read(warm_path), v3.read(extended_path)
    if (warm['stage'] != 'completed_fusion_warmup' or extended['stage'] != 'completed_reused_fusion_predictions'
            or any(extended['signature'].get(k) != value for k, value in expected.items())):
        raise ValueError('Signed completed past base prediction records required')
    cut = outer['coverage']['warmup_rows_kept_in_base_and_history']
    yf, tf = data[1][cut:], data[2][cut:]
    count = expected['original_overlap']['rows']
    yd, td = data[4][:count], data[5][:count]
    if (len(yf) != outer['coverage']['meta_rows'] or int(yf.sum()) != outer['coverage']['meta_positives']
            or v3.array_digest(data[1][:cut], yf, data[2][:cut], tf) != warm['signature']['target_sha256']
            or v3.array_digest(data[1], yd, data[2], td) != outer['target_sha256']
            or np.any(tf[yf == 1] == b'7.0')):
        raise ValueError('Original honest OOF labels or first outer boundary differ')
    def values(record, limit):
        result = []
        for name in ('history142', 'peer-normal18'):
            head = record['models'][name]; path = v3.ROOT / head['score_path']
            if head['stage'] != 'completed' or v3.old.digest(path) != head['score_sha256']:
                raise ValueError('Base prediction file changed')
            scores = np.load(path, allow_pickle=False)
            if scores.shape != (record['prediction_rows'],): raise ValueError('Base prediction rows differ')
            result.append(scores[:limit])
        return result
    base_fit, base_dev = values(warm, len(yf)), values(extended, count)
    epsilon = plan['meta_features']['supervised_clip_epsilon']
    xf, xd = score_features(*base_fit, epsilon), score_features(*base_dev, epsilon)
    signature = {'protocol_sha256': source.PROTOCOL_SHA256, 'outer': outer,
        'code_sha256': v3.old.digest(__file__), 'raw_source_signature': expected,
        'warmup_record_sha256': v3.old.digest(warm_path), 'extended_record_sha256': v3.old.digest(extended_path),
        'features_sha256': v3.array_digest(xf, xd), 'targets_sha256': v3.array_digest(yf, yd, tf, td),
        'configuration': plan['configurations'][0], 'training': plan['meta_training'],
        'environment': {'numpy': np.__version__, 'sklearn': __import__('sklearn').__version__,
                        'skops': __import__('skops').__version__}}
    del data; gc.collect()
    return plan, xf, yf, tf, xd, yd, td, base_dev[0], signature


def run():
    if experiment.stopped(): return
    started = time.monotonic()
    plan, xf, yf, tf, xd, yd, td, control, expected = load_data()
    record = v3.read(REPORT) if REPORT.exists() else {
        'stage': 'prepared_score_linear', 'signature': expected, 'completed_epochs': 0,
        'configuration': 'score-linear',
        'fit_rows': len(yf), 'fit_positives': int(yf.sum()), 'fit_sample_rate': 1.,
        'development_rows': len(yd), 'development_positives': int(yd.sum()),
        'runtime_model_changed': False, 'operational_release_ready': False,
        'common_policy_selected': False, 'independent_validation': False}
    v3.old.verify_resume(expected, record)
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    if record['completed_epochs']:
        bundle = load_bundle(ARTIFACT, record['artifact_sha256'])
    else:
        if ARTIFACT.exists(): raise ValueError('Unrecorded checkpoint exists; preserve for review')
        mean, scale = xf.mean(axis=0), xf.std(axis=0)
        scale[scale == 0] = 1.
        settings = plan['meta_training']
        keys = ('solver', 'activation', 'batch_size', 'learning_rate_init', 'alpha', 'random_state',
                'early_stopping', 'tol', 'n_iter_no_change')
        bundle = {'mean': mean, 'scale': scale,
                  'classifier': MLPClassifier(hidden_layer_sizes=(), shuffle=True,
                    max_iter=settings['epochs'], **{key: settings[key] for key in keys})}
    model = bundle['classifier']
    train, dev = (xf - bundle['mean']) / bundle['scale'], (xd - bundle['mean']) / bundle['scale']
    weights = past_weights(yf, tf)
    record['weights_sha256'] = v3.array_digest(weights)
    record['fit_positive_types'] = {kind.decode('ascii'): int(((tf == kind) & (yf == 1)).sum())
                                    for kind in np.unique(tf[yf == 1])}
    v3.old.write_json(REPORT, record)
    while record['completed_epochs'] < plan['meta_training']['epochs']:
        if experiment.stopped(): return
        model.partial_fit(train, yf, classes=np.array([0, 1]), sample_weight=weights)
        epoch = record['completed_epochs'] + 1
        if model.t_ != epoch * len(yf): raise ValueError('Full-past epoch count differs')
        temporary = ARTIFACT.with_name('checkpoint.tmp.skops')
        sio.dump(bundle, temporary); temporary.replace(ARTIFACT)
        record.update(stage='checkpointed_score_linear', completed_epochs=epoch,
                      artifact_path=ARTIFACT.relative_to(v3.ROOT).as_posix(), artifact_sha256=v3.old.digest(ARTIFACT))
        v3.old.write_json(REPORT, record)
        print(json.dumps({'stage': record['stage'], 'epoch': epoch, 'loss': model.loss_}), flush=True)
    if experiment.stopped(): return
    scores = model.predict_proba(dev)[:, 1]
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError('Invalid learned scores')
    if 'score_sha256' not in record and SCORES.exists(): raise ValueError('Unrecorded learned scores exist')
    storage.score_check(record, scores, SCORES)
    restored = load_bundle(ARTIFACT, record['artifact_sha256'])
    replay = restored['classifier'].predict_proba((xd - restored['mean']) / restored['scale'])[:, 1]
    if not np.array_equal(scores, replay): raise ValueError('Whole learned prediction reload differs')
    result = experiment.peer.history.diagnostic(yd, td, scores, plan['targets'])
    baseline = experiment.peer.history.diagnostic(yd, td, control, plan['targets'])
    record.update(stage='completed_score_linear_first_fold', **result, control=baseline,
                  serialized_predictions_verified=True, new_meta_models_fit=1,
                  seconds=round(time.monotonic() - started, 3))
    v3.old.write_json(REPORT, record)
    print(json.dumps({k: record[k] for k in ('stage', 'completed_epochs', 'fit_rows', 'development_rows', 'ap', 'policy', 'diagnostic', 'seconds')}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8): run()
