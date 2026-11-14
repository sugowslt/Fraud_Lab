"""One frozen context-MLP32x16 outer fold; never changes a serving model."""
import json
import time

import numpy as np
import skops.io as sio
from scipy.special import expit
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

import experiment_bank_peer_fusion_context as context

v3, experiment, linear = context.v3, context.experiment, context.linear
HIDDEN = (32, 16)
REPORT = v3.ROOT / 'reports/bank_peer_fusion_context-mlp32x16_2022Q1.json'
CHECKPOINT = v3.ROOT / 'models/bank_window_candidates/peer-fusion/context-mlp32x16/2022Q1/checkpoint.skops'
ARTIFACT = CHECKPOINT.with_name('model.npz')
SCORES = v3.ROOT / 'data/.bank-peer-fusion-cache/context-mlp32x16-2022Q1.npy'
PREPROCESSOR_KEYS = ('mean', 'scale', 'numeric_names', 'category_names', 'vocabulary', 'offsets')


def export_arrays(bundle):
    model, processor = bundle['classifier'], bundle['processor']
    if (model.hidden_layer_sizes != HIDDEN or model.activation != 'relu'
            or model.out_activation_ != 'logistic' or not np.array_equal(model.classes_, [0, 1])):
        raise ValueError('Frozen binary ReLU MLP32x16 export required')
    arrays = {'format_version': np.array([2], dtype=np.int64),
              'hidden_layer_sizes': np.asarray(HIDDEN, dtype=np.int64),
              'mean': processor['mean'], 'scale': processor['scale'],
              'numeric_names': np.asarray(processor['numeric_names'], dtype='<U80'),
              'category_names': np.asarray(processor['category_names'], dtype='<U32'),
              'vocabulary': np.concatenate(processor['vocabularies']),
              'offsets': np.cumsum([0] + [len(v) for v in processor['vocabularies']], dtype=np.int64)}
    for i in range(3):
        arrays[f'weight_{i}'], arrays[f'intercept_{i}'] = model.coefs_[i], model.intercepts_[i]
    validate_export(arrays)
    return arrays


def validate_export(arrays):
    expected = set(PREPROCESSOR_KEYS) | {'format_version', 'hidden_layer_sizes'}
    expected |= {f'{name}_{i}' for i in range(3) for name in ('weight', 'intercept')}
    if (set(arrays) != expected or not np.array_equal(arrays['format_version'], [2])
            or not np.array_equal(arrays['hidden_layer_sizes'], HIDDEN)):
        raise ValueError('Invalid frozen MLP numeric format')
    for i, output in enumerate((*HIDDEN, 1)):
        weight, intercept = arrays[f'weight_{i}'], arrays[f'intercept_{i}']
        if (weight.ndim != 2 or weight.shape[1] != output or intercept.shape != (output,)
                or not np.isfinite(weight).all() or not np.isfinite(intercept).all()
                or i and weight.shape[0] != HIDDEN[i - 1]):
            raise ValueError('Invalid MLP layer schema or nonfinite parameters')
    # Reuse the signed linear schema validator solely for the shared preprocessing.
    # The actual three MLP layers are validated above and used below.
    proxy = {key: arrays[key] for key in PREPROCESSOR_KEYS}
    proxy.update(format_version=np.array([1], dtype=np.int64),
                 weight=arrays['weight_0'][:, :1], intercept=arrays['intercept_2'])
    return context.validate_export(proxy)


def exported_predict(numeric, categories, arrays):
    processor = validate_export(arrays)
    activation, unknown = context.transform(numeric, categories, processor)
    for i in range(3):
        activation = activation @ arrays[f'weight_{i}']
        activation += arrays[f'intercept_{i}']
        if not np.isfinite(activation).all():
            raise ValueError('Nonfinite MLP forward activation')
        if i < 2:
            np.maximum(activation, 0., out=activation)
        else:
            expit(activation, out=activation)
    return activation.ravel(), unknown


def load_export(path, sha):
    if v3.old.digest(path) != sha:
        raise ValueError('MLP numeric model changed')
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    validate_export(arrays)
    return arrays


def load_data():
    plan, nf, af, yf, tf, nd, ad, yd, td, controls, source_signature = context.load_data()
    configuration = plan['configurations'][2]
    if configuration != {'id': 'context-mlp32x16', 'hidden_layer_sizes': [32, 16], 'context': True}:
        raise ValueError('Frozen first context-MLP configuration differs')
    control = v3.read(context.REPORT)
    v3.old.verify_resume(source_signature, control)
    if (control['stage'] != 'completed_context_linear_first_fold'
            or control['completed_epochs'] != plan['meta_training']['epochs']
            or not control['numpy_export_full_predictions_exact']
            or not control['checkpoint_full_predictions_exact']):
        raise ValueError('Completed signed context-linear control required')
    for part in ('artifact', 'checkpoint', 'score'):
        if v3.old.digest(v3.ROOT / control[part + '_path']) != control[part + '_sha256']:
            raise ValueError('Context-linear control artifact changed')
    scores = np.load(context.SCORES, allow_pickle=False)
    if scores.shape != yd.shape or not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError('Context-linear control prediction population differs')
    controls['context-linear'] = scores
    signature = {'protocol_sha256': linear.source.PROTOCOL_SHA256,
                 'input_preparation_signature': source_signature,
                 'code_sha256': v3.old.digest(__file__),
                 'context_dependency_sha256': v3.old.digest(context.__file__),
                 'context_control_record_sha256': v3.old.digest(context.REPORT),
                 'configuration': configuration, 'training': plan['meta_training']}
    return plan, nf, af, yf, tf, nd, ad, yd, td, controls, signature


def run():
    if experiment.stopped():
        return
    started = time.monotonic()
    plan, nf, af, yf, tf, nd, ad, yd, td, controls, expected = load_data()
    record = v3.read(REPORT) if REPORT.exists() else {
        'stage': 'prepared_context_mlp', 'signature': expected, 'completed_epochs': 0,
        'configuration': 'context-mlp32x16', 'fit_rows': len(yf), 'fit_positives': int(yf.sum()),
        'fit_sample_rate': 1., 'development_rows': len(yd), 'development_positives': int(yd.sum()),
        'runtime_model_changed': False, 'operational_release_ready': False,
        'common_policy_selected': False, 'independent_validation': False, 'epoch_loss': []}
    v3.old.verify_resume(expected, record)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    schema = expected['input_preparation_signature']
    processor = context.fit_preprocessor(nf, af, schema['numeric_names'], schema['category_names'])
    if record['completed_epochs']:
        bundle = linear.load_bundle(CHECKPOINT, record['checkpoint_sha256'])
        if not context.same_preprocessor(processor, bundle['processor']):
            raise ValueError('MLP checkpoint past-only preprocessing differs')
    else:
        if CHECKPOINT.exists() or ARTIFACT.exists() or SCORES.exists():
            raise ValueError('Unrecorded MLP output exists; preserve for review')
        settings = plan['meta_training']
        keys = ('solver', 'activation', 'batch_size', 'learning_rate_init', 'alpha', 'random_state',
                'early_stopping', 'tol', 'n_iter_no_change')
        bundle = {'processor': processor, 'classifier': MLPClassifier(hidden_layer_sizes=HIDDEN, shuffle=True,
                  max_iter=settings['epochs'], **{key: settings[key] for key in keys})}
    train, fit_unknown = context.transform(nf, af, processor)
    dev, dev_unknown = context.transform(nd, ad, processor)
    model, weights = bundle['classifier'], linear.past_weights(yf, tf)
    record.update(weights_sha256=v3.array_digest(weights), encoded_features=train.shape[1],
                  fit_unknown_categories=fit_unknown, development_unknown_categories=dev_unknown,
                  fit_positive_types={kind.decode('ascii'): int(((tf == kind) & (yf == 1)).sum())
                                      for kind in np.unique(tf[yf == 1])})
    v3.old.write_json(REPORT, record)
    while record['completed_epochs'] < plan['meta_training']['epochs']:
        if experiment.stopped():
            return
        model.partial_fit(train, yf, classes=np.array([0, 1]), sample_weight=weights)
        epoch = record['completed_epochs'] + 1
        if model.t_ != epoch * len(yf):
            raise ValueError('MLP full-past epoch row count differs')
        temporary = CHECKPOINT.with_name('checkpoint.tmp.skops')
        sio.dump(bundle, temporary)
        temporary.replace(CHECKPOINT)
        record['epoch_loss'].append(float(model.loss_))
        record.update(stage='checkpointed_context_mlp', completed_epochs=epoch,
                      checkpoint_path=CHECKPOINT.relative_to(v3.ROOT).as_posix(),
                      checkpoint_sha256=v3.old.digest(CHECKPOINT))
        v3.old.write_json(REPORT, record)
        print(json.dumps({'stage': record['stage'], 'epoch': epoch, 'loss': model.loss_}), flush=True)
    if experiment.stopped():
        return
    scores = model.predict_proba(dev)[:, 1]
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError('Invalid learned MLP probabilities')
    linear.storage.score_check(record, scores, SCORES)
    arrays = export_arrays(bundle)
    exported, unknown = exported_predict(nd, ad, arrays)
    if unknown != dev_unknown or not np.array_equal(scores, exported):
        raise ValueError('Whole numeric exported MLP prediction differs')
    if 'artifact_sha256' not in record and ARTIFACT.exists():
        raise ValueError('Unrecorded exported MLP artifact exists')
    if 'artifact_sha256' in record:
        arrays = load_export(ARTIFACT, record['artifact_sha256'])
    else:
        temporary = ARTIFACT.with_name('model.tmp.npz')
        np.savez(temporary, **arrays)
        temporary.replace(ARTIFACT)
        record.update(artifact_path=ARTIFACT.relative_to(v3.ROOT).as_posix(),
                      artifact_sha256=v3.old.digest(ARTIFACT))
        v3.old.write_json(REPORT, record)
        arrays = load_export(ARTIFACT, record['artifact_sha256'])
    replay, _ = exported_predict(nd, ad, arrays)
    restored = linear.load_bundle(CHECKPOINT, record['checkpoint_sha256'])
    if (not np.array_equal(scores, replay)
            or not np.array_equal(scores, restored['classifier'].predict_proba(dev)[:, 1])):
        raise ValueError('Whole saved MLP prediction reload differs')
    result = experiment.peer.history.diagnostic(yd, td, scores, plan['targets'])
    control_results = {name: experiment.peer.history.diagnostic(yd, td, values, plan['targets'])
                       for name, values in controls.items()}
    record.update(stage='completed_context_mlp_first_fold', **result, controls=control_results,
                  serialized_predictions_verified=True, numpy_export_full_predictions_exact=True,
                  checkpoint_full_predictions_exact=True, new_meta_models_fit=1,
                  seconds=round(time.monotonic() - started, 3))
    v3.old.write_json(REPORT, record)
    print(json.dumps({key: record[key] for key in ('stage', 'completed_epochs', 'fit_rows', 'encoded_features',
                     'development_rows', 'ap', 'policy', 'diagnostic', 'seconds')}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
