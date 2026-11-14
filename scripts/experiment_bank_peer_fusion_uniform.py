"""Frozen same-input/architecture first-fold MLP, only sample weights differ."""
import json
import time

import numpy as np
import skops.io as sio
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

import bank_peer_fusion_uniform_protocol as protocol

baseline, v3 = protocol.baseline, protocol.v3
REPORT = v3.ROOT / 'reports/bank_peer_fusion_context-mlp32x16-row-uniform_2022Q1.json'
CHECKPOINT = v3.ROOT / 'models/bank_window_candidates/peer-fusion/context-mlp32x16-row-uniform/2022Q1/checkpoint.skops'
ARTIFACT = CHECKPOINT.with_name('model.npz')
SCORES = v3.ROOT / 'data/.bank-peer-fusion-cache/context-mlp32x16-row-uniform-2022Q1.npy'


def uniform_weights(labels, kinds):
    if (labels.ndim != 1 or not len(labels) or kinds.shape != labels.shape
            or not np.isin(labels, [0, 1]).all() or not labels.any() or labels.all()):
        raise ValueError('Both aligned original binary classes required')
    return np.ones(len(labels), dtype=np.float64)


def validate_inputs(plan, parent, signature, yf, tf, yd, td):
    if (plan['source_mlp_signature'] != signature or plan['outer'] != parent['development_folds'][0]
            or plan['training'] != protocol.uniform_training(parent['meta_training']) or plan['targets'] != parent['targets']
            or len(yf) != plan['outer']['coverage']['meta_rows']
            or int(yf.sum()) != plan['outer']['coverage']['meta_positives']
            or v3.array_digest(yf, yd, tf, td) != signature['input_preparation_signature']['targets_sha256']
            or np.any(np.isin(tf[yf == 1], [b'4.0', b'7.0']))):
        raise ValueError('Original past OOF row/target boundary or unchanged input signature differs')


def load_data():
    plan = protocol.specification()
    parent, nf, af, yf, tf, nd, ad, yd, td, controls, source = baseline.load_data()
    validate_inputs(plan, parent, source, yf, tf, yd, td)
    control = v3.read(baseline.REPORT)
    v3.old.verify_resume(source, control)
    for part in ('checkpoint', 'artifact', 'score'):
        if v3.old.digest(v3.ROOT / control[part + '_path']) != control[part + '_sha256']:
            raise ValueError('Frozen weighted MLP control changed')
    controls['context-mlp32x16'] = np.load(baseline.SCORES, allow_pickle=False)
    signature = {'protocol_sha256': v3.old.digest(protocol.OUTPUT), 'source_mlp_signature': source,
                 'code_sha256': v3.old.digest(__file__), 'configuration': plan['configuration'],
                 'training': plan['training'], 'row_weight': 1.}
    return plan, nf, af, yf, tf, nd, ad, yd, td, controls, signature


def run():
    if baseline.experiment.stopped():
        return
    started = time.monotonic()
    plan, nf, af, yf, tf, nd, ad, yd, td, controls, expected = load_data()
    record = v3.read(REPORT) if REPORT.exists() else {
        'stage': 'prepared_uniform_context_mlp', 'signature': expected, 'completed_epochs': 0,
        'configuration': plan['configuration'], 'fit_rows': len(yf), 'fit_positives': int(yf.sum()),
        'fit_sample_rate': 1., 'development_rows': len(yd), 'development_positives': int(yd.sum()),
        'runtime_model_changed': False, 'operational_release_ready': False, 'common_policy_selected': False,
        'independent_validation': False, 'epoch_loss': []}
    v3.old.verify_resume(expected, record)
    if record['stage'] == 'completed_uniform_context_mlp_first_fold':
        print(json.dumps({'stage': record['stage'], 'completed_fit_not_repeated': True}), flush=True)
        return
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    schema = expected['source_mlp_signature']['input_preparation_signature']
    processor = baseline.context.fit_preprocessor(nf, af, schema['numeric_names'], schema['category_names'])
    if record['completed_epochs']:
        bundle = baseline.linear.load_bundle(CHECKPOINT, record['checkpoint_sha256'])
        if (not baseline.context.same_preprocessor(processor, bundle['processor'])
                or bundle['classifier'].t_ != record['completed_epochs'] * len(yf)):
            raise ValueError('Uniform checkpoint preprocessing or completed row uses differ')
    else:
        if CHECKPOINT.exists() or ARTIFACT.exists() or SCORES.exists():
            raise ValueError('Unrecorded uniform outputs exist; preserve for review')
        settings = plan['training']
        keys = ('solver', 'activation', 'batch_size', 'learning_rate_init', 'alpha', 'random_state',
                'early_stopping', 'tol', 'n_iter_no_change')
        bundle = {'processor': processor, 'classifier': MLPClassifier(hidden_layer_sizes=baseline.HIDDEN,
                  shuffle=True, max_iter=settings['epochs'], **{key: settings[key] for key in keys})}
    train, fit_unknown = baseline.context.transform(nf, af, processor)
    dev, dev_unknown = baseline.context.transform(nd, ad, processor)
    model, weights = bundle['classifier'], uniform_weights(yf, tf)
    if train.shape[1] != plan['encoded_features']:
        raise ValueError('Same encoded133 inputs required')
    record.update(weights_sha256=v3.array_digest(weights), encoded_features=train.shape[1],
                  fit_unknown_categories=fit_unknown, development_unknown_categories=dev_unknown,
                  fit_positive_types={kind.decode(): int(((tf == kind) & (yf == 1)).sum()) for kind in np.unique(tf[yf == 1])})
    v3.old.write_json(REPORT, record)
    while record['completed_epochs'] < plan['training']['epochs']:
        if baseline.experiment.stopped():
            return
        model.partial_fit(train, yf, classes=np.array([0, 1]), sample_weight=weights)
        epoch = record['completed_epochs'] + 1
        if model.t_ != epoch * len(yf):
            raise ValueError('Uniform MLP did not consume all past rows in each epoch')
        temporary = CHECKPOINT.with_name('checkpoint.tmp.skops')
        sio.dump(bundle, temporary)
        temporary.replace(CHECKPOINT)
        record['epoch_loss'].append(float(model.loss_))
        record.update(stage='checkpointed_uniform_context_mlp', completed_epochs=epoch,
                      checkpoint_path=CHECKPOINT.relative_to(v3.ROOT).as_posix(), checkpoint_sha256=v3.old.digest(CHECKPOINT))
        v3.old.write_json(REPORT, record)
        print(json.dumps({'stage': record['stage'], 'epoch': epoch, 'loss': model.loss_}), flush=True)
    if baseline.experiment.stopped():
        return
    scores = model.predict_proba(dev)[:, 1]
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError('Invalid uniform MLP scores')
    baseline.linear.storage.score_check(record, scores, SCORES)
    arrays = baseline.export_arrays(bundle)
    exported, unknown = baseline.exported_predict(nd, ad, arrays)
    if unknown != dev_unknown or not np.array_equal(scores, exported):
        raise ValueError('Full uniform native/numeric predictions differ')
    if 'artifact_sha256' not in record and ARTIFACT.exists():
        raise ValueError('Unrecorded uniform numeric artifact exists')
    if 'artifact_sha256' in record:
        arrays = baseline.load_export(ARTIFACT, record['artifact_sha256'])
    else:
        temporary = ARTIFACT.with_name('model.tmp.npz')
        np.savez(temporary, **arrays)
        temporary.replace(ARTIFACT)
        record.update(artifact_path=ARTIFACT.relative_to(v3.ROOT).as_posix(), artifact_sha256=v3.old.digest(ARTIFACT))
        v3.old.write_json(REPORT, record)
        arrays = baseline.load_export(ARTIFACT, record['artifact_sha256'])
    replay, _ = baseline.exported_predict(nd, ad, arrays)
    restored = baseline.linear.load_bundle(CHECKPOINT, record['checkpoint_sha256'])
    if (not np.array_equal(scores, replay)
            or not np.array_equal(scores, restored['classifier'].predict_proba(dev)[:, 1])):
        raise ValueError('Whole saved uniform predictions differ after reload')
    result = baseline.experiment.peer.history.diagnostic(yd, td, scores, plan['targets'])
    control_results = {name: baseline.experiment.peer.history.diagnostic(yd, td, values, plan['targets'])
                       for name, values in controls.items()}
    record.update(stage='completed_uniform_context_mlp_first_fold', **result, controls=control_results,
                  serialized_predictions_verified=True, numpy_export_full_predictions_exact=True,
                  checkpoint_full_predictions_exact=True, new_meta_models_fit=1,
                  seconds=round(time.monotonic() - started, 3))
    v3.old.write_json(REPORT, record)
    print(json.dumps({key: record[key] for key in ('stage', 'completed_epochs', 'fit_rows', 'encoded_features',
                     'development_rows', 'ap', 'policy', 'diagnostic', 'seconds')}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
