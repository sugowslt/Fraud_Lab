"""Type-balanced123-input MLP comparison; never edits frozen133-input code."""
import json
import time

import numpy as np
import skops.io as sio
from scipy.special import expit
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

import bank_peer_fusion_relative_protocol as protocol

baseline, v3 = protocol.baseline, protocol.v3
REPORT = v3.ROOT / 'reports/bank_peer_fusion_context-mlp32x16-relative_2022Q1.json'
CHECKPOINT = v3.ROOT / 'models/bank_window_candidates/peer-fusion/context-mlp32x16-relative/2022Q1/checkpoint.skops'
ARTIFACT = CHECKPOINT.with_name('model.npz')
SCORES = v3.ROOT / 'data/.bank-peer-fusion-cache/context-mlp32x16-relative-2022Q1.npy'


def reduce_inputs(numeric, names):
    retained = protocol.selected_names(names)
    if numeric.ndim != 2 or numeric.shape[1] != len(names) or not np.isfinite(numeric).all():
        raise ValueError('Finite original105 input matrix required')
    indices = [names.index(name) for name in retained]
    return numeric[:, indices], indices


def select_processor(original):
    names = original['numeric_names']
    retained = protocol.selected_names(names)
    indices = [names.index(name) for name in retained]
    return {**original, 'mean': original['mean'][indices], 'scale': original['scale'][indices],
            'numeric_names': retained}


def validate_export(arrays):
    expected = set(baseline.PREPROCESSOR_KEYS) | {'format_version', 'hidden_layer_sizes',
                                                'source_numeric_names', 'omitted_numeric_names'}
    expected |= {f'{part}_{i}' for i in range(3) for part in ('weight', 'intercept')}
    if (set(arrays) != expected or not np.array_equal(arrays['format_version'], [3])
            or arrays['source_numeric_names'].dtype.kind != 'U'
            or arrays['omitted_numeric_names'].dtype.kind != 'U'
            or not np.array_equal(arrays['omitted_numeric_names'], protocol.OMITTED)):
        raise ValueError('Declared new version3 relative-input numeric format required')
    retained = protocol.selected_names(arrays['source_numeric_names'].tolist())
    if (arrays['numeric_names'].tolist() != retained or arrays['mean'].shape != (95,)
            or arrays['weight_0'].shape != (123, 32)):
        raise ValueError('Exact retained95 numeric and123 encoded inputs required')
    # Signed validators are reused only for generic finite layers/preprocessor checks.
    proxy = {name: value for name, value in arrays.items() if name not in ('source_numeric_names', 'omitted_numeric_names')}
    proxy['format_version'] = np.array([2], dtype=np.int64)
    return baseline.validate_export(proxy)


def export_arrays(bundle, source_names):
    arrays = baseline.export_arrays(bundle)
    arrays.update(format_version=np.array([3], dtype=np.int64),
                  source_numeric_names=np.asarray(source_names, dtype='<U80'),
                  omitted_numeric_names=np.asarray(protocol.OMITTED, dtype='<U80'))
    validate_export(arrays)
    return arrays


def exported_predict(numeric, categories, arrays):
    values, unknown = baseline.context.transform(numeric, categories, validate_export(arrays))
    for i in range(3):
        values = values @ arrays[f'weight_{i}']
        values += arrays[f'intercept_{i}']
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite relative-input forward activation')
        if i < 2:
            np.maximum(values, 0., out=values)
        else:
            expit(values, out=values)
    return values.ravel(), unknown


def load_export(path, sha):
    if v3.old.digest(path) != sha:
        raise ValueError('Relative numeric model changed')
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    validate_export(arrays)
    return arrays


def load_data():
    plan = protocol.specification()
    parent, nf, af, yf, tf, nd, ad, yd, td, controls, source = baseline.load_data()
    control = v3.read(baseline.REPORT)
    v3.old.verify_resume(source, control)
    if (source != plan['source_mlp_signature'] or plan['training'] != parent['meta_training']
            or plan['targets'] != parent['targets'] or plan['outer'] != parent['development_folds'][0]):
        raise ValueError('Unchanged full-past first-fold training/target signature required')
    for part in ('artifact', 'checkpoint', 'score'):
        if v3.old.digest(v3.ROOT / control[part + '_path']) != control[part + '_sha256']:
            raise ValueError('Completed weighted MLP control changed')
    controls['context-mlp32x16'] = np.load(baseline.SCORES, allow_pickle=False)
    uniform = v3.read(protocol.uniform.REPORT)
    if (uniform['stage'] != 'completed_uniform_context_mlp_first_fold'
            or uniform['signature']['source_mlp_signature'] != source
            or uniform['signature']['code_sha256'] != v3.old.digest(protocol.uniform.__file__)
            or v3.old.digest(protocol.uniform.SCORES) != uniform['score_sha256']):
        raise ValueError('Completed same-source uniform MLP control differs')
    controls['context-mlp32x16-row-uniform'] = np.load(protocol.uniform.SCORES, allow_pickle=False)
    schema = source['input_preparation_signature']
    full_processor = baseline.context.fit_preprocessor(nf, af, schema['numeric_names'], schema['category_names'])
    old_arrays = baseline.load_export(baseline.ARTIFACT, control['artifact_sha256'])
    if not baseline.context.same_preprocessor(full_processor, baseline.validate_export(old_arrays)):
        raise ValueError('Same original full-past statistics/vocabularies required')
    rf, indices = reduce_inputs(nf, schema['numeric_names'])
    rd, dev_indices = reduce_inputs(nd, schema['numeric_names'])
    if (indices != dev_indices or plan['numeric_names'] != protocol.selected_names(schema['numeric_names'])
            or any(values.shape != yd.shape or not np.isfinite(values).all() for values in controls.values())):
        raise ValueError('Retained columns or aligned control scores differ')
    signature = {'protocol_sha256': v3.old.digest(protocol.OUTPUT), 'source_mlp_signature': source,
                 'code_sha256': v3.old.digest(__file__), 'configuration': plan['configuration'],
                 'training': plan['training'], 'numeric_names': plan['numeric_names'],
                 'omitted_numeric_names': list(protocol.OMITTED),
                 'reduced_features_sha256': v3.array_digest(rf, rd),
                 'targets_sha256': v3.array_digest(yf, yd, tf, td)}
    return plan, rf, af, yf, tf, rd, ad, yd, td, controls, signature, select_processor(full_processor)


def run():
    if baseline.experiment.stopped():
        return
    started = time.monotonic()
    plan, nf, af, yf, tf, nd, ad, yd, td, controls, expected, processor = load_data()
    record = v3.read(REPORT) if REPORT.exists() else {
        'stage': 'prepared_relative_context_mlp', 'signature': expected, 'completed_epochs': 0,
        'configuration': plan['configuration'], 'fit_rows': len(yf), 'fit_positives': int(yf.sum()),
        'fit_sample_rate': 1., 'development_rows': len(yd), 'development_positives': int(yd.sum()),
        'runtime_model_changed': False, 'operational_release_ready': False,
        'common_policy_selected': False, 'independent_validation': False, 'epoch_loss': []}
    v3.old.verify_resume(expected, record)
    if record['stage'] == 'completed_relative_context_mlp_first_fold':
        print(json.dumps({'stage': record['stage'], 'completed_fit_not_repeated': True}), flush=True)
        return
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    if record['completed_epochs']:
        bundle = baseline.linear.load_bundle(CHECKPOINT, record['checkpoint_sha256'])
        if (not baseline.context.same_preprocessor(processor, bundle['processor'])
                or bundle['classifier'].t_ != record['completed_epochs'] * len(yf)):
            raise ValueError('Relative checkpoint preprocessing/row usage differs')
    else:
        if CHECKPOINT.exists() or ARTIFACT.exists() or SCORES.exists():
            raise ValueError('Unrecorded relative outputs exist; preserve for review')
        settings = plan['training']
        keys = ('solver', 'activation', 'batch_size', 'learning_rate_init', 'alpha', 'random_state',
                'early_stopping', 'tol', 'n_iter_no_change')
        bundle = {'processor': processor, 'classifier': MLPClassifier(hidden_layer_sizes=baseline.HIDDEN,
                  shuffle=True, max_iter=settings['epochs'], **{key: settings[key] for key in keys})}
    train, fit_unknown = baseline.context.transform(nf, af, processor)
    dev, dev_unknown = baseline.context.transform(nd, ad, processor)
    if train.shape[1] != plan['encoded_features']:
        raise ValueError('Frozen123 encoded inputs required')
    model, weights = bundle['classifier'], baseline.linear.past_weights(yf, tf)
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
            raise ValueError('Relative MLP must consume every eligible past row')
        temporary = CHECKPOINT.with_name('checkpoint.tmp.skops')
        sio.dump(bundle, temporary)
        temporary.replace(CHECKPOINT)
        record['epoch_loss'].append(float(model.loss_))
        record.update(stage='checkpointed_relative_context_mlp', completed_epochs=epoch,
                      checkpoint_path=CHECKPOINT.relative_to(v3.ROOT).as_posix(), checkpoint_sha256=v3.old.digest(CHECKPOINT))
        v3.old.write_json(REPORT, record)
        print(json.dumps({'stage': record['stage'], 'epoch': epoch, 'loss': model.loss_}), flush=True)
    if baseline.experiment.stopped():
        return
    scores = model.predict_proba(dev)[:, 1]
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError('Invalid relative MLP scores')
    baseline.linear.storage.score_check(record, scores, SCORES)
    arrays = export_arrays(bundle, plan['source_numeric_names'])
    exported, unknown = exported_predict(nd, ad, arrays)
    if unknown != dev_unknown or not np.array_equal(scores, exported):
        raise ValueError('Full relative native/numeric scores differ')
    if 'artifact_sha256' not in record and ARTIFACT.exists():
        raise ValueError('Unrecorded relative numeric artifact exists')
    if 'artifact_sha256' in record:
        arrays = load_export(ARTIFACT, record['artifact_sha256'])
    else:
        temporary = ARTIFACT.with_name('model.tmp.npz')
        np.savez(temporary, **arrays)
        temporary.replace(ARTIFACT)
        record.update(artifact_path=ARTIFACT.relative_to(v3.ROOT).as_posix(), artifact_sha256=v3.old.digest(ARTIFACT))
        v3.old.write_json(REPORT, record)
        arrays = load_export(ARTIFACT, record['artifact_sha256'])
    replay, _ = exported_predict(nd, ad, arrays)
    restored = baseline.linear.load_bundle(CHECKPOINT, record['checkpoint_sha256'])
    if (not np.array_equal(scores, replay)
            or not np.array_equal(scores, restored['classifier'].predict_proba(dev)[:, 1])):
        raise ValueError('Full relative saved scores differ after reload')
    result = baseline.experiment.peer.history.diagnostic(yd, td, scores, plan['targets'])
    comparison = {name: baseline.experiment.peer.history.diagnostic(yd, td, values, plan['targets'])
                  for name, values in controls.items()}
    record.update(stage='completed_relative_context_mlp_first_fold', **result, controls=comparison,
                  serialized_predictions_verified=True, numpy_export_full_predictions_exact=True,
                  checkpoint_full_predictions_exact=True, new_meta_models_fit=1,
                  seconds=round(time.monotonic() - started, 3))
    v3.old.write_json(REPORT, record)
    print(json.dumps({key: record[key] for key in ('stage', 'completed_epochs', 'fit_rows', 'encoded_features',
                     'development_rows', 'ap', 'policy', 'diagnostic', 'seconds')}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
