"""Frozen first-fold context-linear fusion, with past-only input transforms."""
import gc
import json
import time

import numpy as np
import skops.io as sio
from scipy.special import expit
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

import experiment_bank_peer_fusion_linear as linear

v3, experiment = linear.v3, linear.experiment
REPORT = v3.ROOT / 'reports/bank_peer_fusion_context-linear_2022Q1.json'
CHECKPOINT = v3.ROOT / 'models/bank_window_candidates/peer-fusion/context-linear/2022Q1/checkpoint.skops'
ARTIFACT = CHECKPOINT.with_name('model.npz')
SCORES = v3.ROOT / 'data/.bank-peer-fusion-cache/context-linear-2022Q1.npy'
UNKNOWN = '__unknown__'
MAPPING_FIELDS = {'fund_code': '자금구분', 'channel_code': '매체구분'}


def categorical_values(matrix, names, categorical, mappings):
    """Recover raw category meanings instead of treating fold-local IDs as ranks."""
    if matrix.ndim != 2 or matrix.shape[1] != len(names) or len(set(names)) != len(names):
        raise ValueError('Context schema differs')
    result = np.full((len(matrix), len(categorical)), UNKNOWN, dtype='<U32')
    for j, name in enumerate(categorical):
        values = matrix[:, names.index(name)]
        if name in MAPPING_FIELDS:
            mapping = mappings[MAPPING_FIELDS[name]]
            if (not mapping or len(set(mapping.values())) != len(mapping)
                    or any(not isinstance(k, str) or len(k) > 31 or k == UNKNOWN
                           or type(v) is not int or v < 0 for k, v in mapping.items())):
                raise ValueError('Invalid raw category mapping')
            known = np.isnan(values)
            for raw, code in mapping.items():
                mask = values == code
                result[mask, j] = raw
                known |= mask
            if not known.all():
                raise ValueError('Category ID has no raw meaning')
        else:
            if (not np.isfinite(values).all() or (values < 0).any()
                    or (values > 1000).any() or (values != np.floor(values)).any()):
                raise ValueError('Invalid categorical context')
            result[:, j] = values.astype(np.int64).astype(str)
    return result


def numeric_values(scores, matrix, names, categorical):
    indices = [i for i, name in enumerate(names) if name not in categorical]
    if scores.shape != (len(matrix), 2) or not np.isfinite(scores).all():
        raise ValueError('Invalid aligned base scores')
    values = np.column_stack((scores, matrix[:, indices])).astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite numeric context')
    return values


def fit_preprocessor(numeric, categories, numeric_names, category_names):
    if (numeric.ndim != 2 or not len(numeric) or not np.isfinite(numeric).all()
            or numeric.shape[1] != len(numeric_names)
            or categories.shape != (len(numeric), len(category_names))
            or categories.dtype.kind != 'U'):
        raise ValueError('Invalid past-only preprocessing rows')
    mean, scale = numeric.mean(axis=0), numeric.std(axis=0)
    scale[scale == 0] = 1.
    vocabularies = [np.unique(column[column != UNKNOWN]) for column in categories.T]
    if any(not len(vocabulary) for vocabulary in vocabularies):
        raise ValueError('Past category has no known values')
    return {'mean': mean, 'scale': scale, 'numeric_names': list(numeric_names),
            'category_names': list(category_names), 'vocabularies': vocabularies}


def transform(numeric, categories, processor):
    if (numeric.ndim != 2 or numeric.shape[1] != len(processor['mean'])
            or not np.isfinite(numeric).all()
            or categories.shape != (len(numeric), len(processor['category_names']))):
        raise ValueError('Prediction preprocessing schema differs')
    parts = [(numeric - processor['mean']) / processor['scale']]
    unknown = {}
    for j, (name, vocabulary) in enumerate(zip(processor['category_names'], processor['vocabularies'], strict=True)):
        part = (categories[:, j, None] == vocabulary[None, :]).astype(np.float64)
        unknown[name] = int((part.sum(axis=1) == 0).sum())
        parts.append(part)
    values = np.column_stack(parts)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite transformed context')
    return values, unknown


def same_preprocessor(a, b):
    return (a['numeric_names'] == b['numeric_names'] and a['category_names'] == b['category_names']
            and np.array_equal(a['mean'], b['mean']) and np.array_equal(a['scale'], b['scale'])
            and len(a['vocabularies']) == len(b['vocabularies'])
            and all(np.array_equal(x, y) for x, y in zip(a['vocabularies'], b['vocabularies'], strict=True)))


def export_arrays(bundle):
    model, processor = bundle['classifier'], bundle['processor']
    if model.hidden_layer_sizes != () or not np.array_equal(model.classes_, [0, 1]):
        raise ValueError('Frozen binary linear export required')
    offsets = np.cumsum([0] + [len(v) for v in processor['vocabularies']], dtype=np.int64)
    return {'format_version': np.array([1], dtype=np.int64),
            'weight': model.coefs_[0], 'intercept': model.intercepts_[0],
            'mean': processor['mean'], 'scale': processor['scale'],
            'numeric_names': np.asarray(processor['numeric_names'], dtype='<U80'),
            'category_names': np.asarray(processor['category_names'], dtype='<U32'),
            'vocabulary': np.concatenate(processor['vocabularies']), 'offsets': offsets}


def validate_export(arrays):
    keys = {'format_version', 'weight', 'intercept', 'mean', 'scale', 'numeric_names',
            'category_names', 'vocabulary', 'offsets'}
    if set(arrays) != keys or not np.array_equal(arrays['format_version'], [1]):
        raise ValueError('Invalid numeric model format')
    mean, scale, offsets = arrays['mean'], arrays['scale'], arrays['offsets']
    numeric_names = arrays['numeric_names'].tolist()
    category_names = arrays['category_names'].tolist()
    vocabulary = arrays['vocabulary']
    if (mean.ndim != 1 or scale.shape != mean.shape or len(numeric_names) != len(mean)
            or offsets.dtype.kind not in 'iu' or offsets.shape != (len(category_names) + 1,)
            or offsets[0] != 0 or offsets[-1] != len(vocabulary) or (np.diff(offsets) <= 0).any()
            or arrays['weight'].shape != (len(mean) + len(vocabulary), 1)
            or arrays['intercept'].shape != (1,) or (scale <= 0).any()
            or any(arrays[k].dtype.kind != 'U' for k in ('numeric_names', 'category_names', 'vocabulary'))
            or len(set(numeric_names + category_names)) != len(numeric_names) + len(category_names)
            or any(not np.isfinite(arrays[k]).all() for k in ('weight', 'intercept', 'mean', 'scale'))):
        raise ValueError('Invalid numeric model schema or values')
    vocabularies = [vocabulary[offsets[i]:offsets[i + 1]] for i in range(len(category_names))]
    if any(UNKNOWN in v or not np.array_equal(v, np.unique(v)) for v in vocabularies):
        raise ValueError('Invalid past-only one-hot vocabulary')
    return {'mean': mean, 'scale': scale, 'numeric_names': numeric_names,
            'category_names': category_names, 'vocabularies': vocabularies}


def exported_predict(numeric, categories, arrays):
    processor = validate_export(arrays)
    values, unknown = transform(numeric, categories, processor)
    return expit((values @ arrays['weight'] + arrays['intercept']).ravel()), unknown


def load_export(path, sha):
    if v3.old.digest(path) != sha:
        raise ValueError('Numeric model changed')
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    validate_export(arrays)
    return arrays


def load_data():
    plan, _, _, _, data, source_signature, _ = linear.reused.load_block()
    outer = plan['development_folds'][0]
    configuration = plan['configurations'][1]
    fields, categorical = plan['meta_features']['context_names'], plan['meta_features']['categorical_one_hot']
    if (outer['fold']['id'] != '2022Q1' or configuration != {'id': 'context-linear', 'hidden_layer_sizes': [], 'context': True}
            or len(fields) != 108 or not set(categorical).issubset(fields)):
        raise ValueError('Frozen first context-linear specification differs')
    warm_path = v3.ROOT / 'reports/bank_peer_fusion_warmup_2021Q4.json'
    extended_path = v3.ROOT / 'reports/bank_peer_fusion_2022Q1Q3.json'
    warm, extended = v3.read(warm_path), v3.read(extended_path)
    if (warm['stage'] != 'completed_fusion_warmup' or extended['stage'] != 'completed_reused_fusion_predictions'
            or any(extended['signature'].get(k) != value for k, value in source_signature.items())):
        raise ValueError('Completed signed base prediction records required')
    cut = outer['coverage']['warmup_rows_kept_in_base_and_history']
    count = source_signature['original_overlap']['rows']
    yf, tf, yd, td = data[1][cut:], data[2][cut:], data[4][:count], data[5][:count]
    if (len(yf) != outer['coverage']['meta_rows'] or int(yf.sum()) != outer['coverage']['meta_positives']
            or v3.array_digest(data[1][:cut], yf, data[2][:cut], tf) != warm['signature']['target_sha256']
            or v3.array_digest(data[1], yd, data[2], td) != outer['target_sha256']
            or np.any(tf[yf == 1] == b'7.0')):
        raise ValueError('Honest past-only OOF labels or first boundary differ')
    mappings = data[7]['raw_category_mappings']
    if mappings != warm['signature']['source_population']['raw_category_mappings']:
        raise ValueError('First-fold raw category mapping changed across OOF blocks')
    names = source_signature['feature_names']
    indices = [names.index(name) for name in fields]
    cf, cd = data[0][cut:, indices], data[3][:count, indices]
    def base_scores(record, limit):
        result = []
        for name in ('history142', 'peer-normal18'):
            head = record['models'][name]
            path = v3.ROOT / head['score_path']
            if head['stage'] != 'completed' or v3.old.digest(path) != head['score_sha256']:
                raise ValueError('Completed base scores changed')
            values = np.load(path, allow_pickle=False)
            if values.shape != (record['prediction_rows'],):
                raise ValueError('Base score row alignment differs')
            result.append(values[:limit])
        return result
    bf, bd = base_scores(warm, len(yf)), base_scores(extended, count)
    epsilon = plan['meta_features']['supervised_clip_epsilon']
    sf, sd = linear.score_features(*bf, epsilon), linear.score_features(*bd, epsilon)
    score_record = v3.read(linear.REPORT)
    if (score_record['stage'] != 'completed_score_linear_first_fold'
            or score_record['signature']['raw_source_signature'] != source_signature
            or score_record['signature']['code_sha256'] != v3.old.digest(linear.__file__)
            or score_record['signature']['features_sha256'] != v3.array_digest(sf, sd)
            or score_record['signature']['targets_sha256'] != v3.array_digest(yf, yd, tf, td)
            or v3.old.digest(linear.SCORES) != score_record['score_sha256']):
        raise ValueError('Frozen score-linear control or input alignment differs')
    controls = {'history142': bd[0], 'score-linear': np.load(linear.SCORES, allow_pickle=False)}
    nf, nd = numeric_values(sf, cf, fields, categorical), numeric_values(sd, cd, fields, categorical)
    af, ad = categorical_values(cf, fields, categorical, mappings), categorical_values(cd, fields, categorical, mappings)
    numeric_names = plan['meta_features']['score_names'] + [name for name in fields if name not in categorical]
    signature = {'protocol_sha256': linear.source.PROTOCOL_SHA256, 'outer': outer,
                 'code_sha256': v3.old.digest(__file__), 'linear_dependency_sha256': v3.old.digest(linear.__file__),
                 'source_signature': source_signature, 'warmup_record_sha256': v3.old.digest(warm_path),
                 'extended_record_sha256': v3.old.digest(extended_path),
                 'control_record_sha256': v3.old.digest(linear.REPORT),
                 'features_sha256': v3.array_digest(nf, nd, af, ad),
                 'targets_sha256': v3.array_digest(yf, yd, tf, td),
                 'numeric_names': numeric_names, 'category_names': categorical,
                 'raw_category_mappings': mappings, 'raw_mappings_equal_across_blocks': True,
                 'configuration': configuration, 'training': plan['meta_training'],
                 'environment': {'numpy': np.__version__, 'scipy': __import__('scipy').__version__,
                                 'sklearn': __import__('sklearn').__version__, 'skops': __import__('skops').__version__}}
    del data, cf, cd
    gc.collect()
    return plan, nf, af, yf, tf, nd, ad, yd, td, controls, signature


def run():
    if experiment.stopped():
        return
    started = time.monotonic()
    plan, nf, af, yf, tf, nd, ad, yd, td, controls, expected = load_data()
    record = v3.read(REPORT) if REPORT.exists() else {
        'stage': 'prepared_context_linear', 'signature': expected, 'completed_epochs': 0,
        'configuration': 'context-linear', 'fit_rows': len(yf), 'fit_positives': int(yf.sum()),
        'fit_sample_rate': 1., 'development_rows': len(yd), 'development_positives': int(yd.sum()),
        'runtime_model_changed': False, 'operational_release_ready': False,
        'common_policy_selected': False, 'independent_validation': False, 'epoch_loss': []}
    v3.old.verify_resume(expected, record)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    processor = fit_preprocessor(nf, af, expected['numeric_names'], expected['category_names'])
    if record['completed_epochs']:
        bundle = linear.load_bundle(CHECKPOINT, record['checkpoint_sha256'])
        if not same_preprocessor(processor, bundle['processor']):
            raise ValueError('Past-only preprocessing differs from checkpoint')
    else:
        if CHECKPOINT.exists() or ARTIFACT.exists() or SCORES.exists():
            raise ValueError('Unrecorded fusion output exists; preserve for review')
        settings = plan['meta_training']
        keys = ('solver', 'activation', 'batch_size', 'learning_rate_init', 'alpha', 'random_state',
                'early_stopping', 'tol', 'n_iter_no_change')
        bundle = {'processor': processor, 'classifier': MLPClassifier(hidden_layer_sizes=(), shuffle=True,
                  max_iter=settings['epochs'], **{key: settings[key] for key in keys})}
    train, fit_unknown = transform(nf, af, processor)
    dev, dev_unknown = transform(nd, ad, processor)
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
            raise ValueError('Full-past epoch row count differs')
        temporary = CHECKPOINT.with_name('checkpoint.tmp.skops')
        sio.dump(bundle, temporary)
        temporary.replace(CHECKPOINT)
        record['epoch_loss'].append(float(model.loss_))
        record.update(stage='checkpointed_context_linear', completed_epochs=epoch,
                      checkpoint_path=CHECKPOINT.relative_to(v3.ROOT).as_posix(),
                      checkpoint_sha256=v3.old.digest(CHECKPOINT))
        v3.old.write_json(REPORT, record)
        print(json.dumps({'stage': record['stage'], 'epoch': epoch, 'loss': model.loss_}), flush=True)
    if experiment.stopped():
        return
    scores = model.predict_proba(dev)[:, 1]
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError('Invalid learned probabilities')
    linear.storage.score_check(record, scores, SCORES)
    arrays = export_arrays(bundle)
    exported, unknown = exported_predict(nd, ad, arrays)
    if unknown != dev_unknown or not np.array_equal(scores, exported):
        raise ValueError('Whole numeric exported prediction differs')
    if 'artifact_sha256' not in record and ARTIFACT.exists():
        raise ValueError('Unrecorded exported artifact exists')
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
        raise ValueError('Whole saved model prediction reload differs')
    result = experiment.peer.history.diagnostic(yd, td, scores, plan['targets'])
    control_results = {name: experiment.peer.history.diagnostic(yd, td, values, plan['targets'])
                       for name, values in controls.items()}
    record.update(stage='completed_context_linear_first_fold', **result, controls=control_results,
                  serialized_predictions_verified=True, numpy_export_full_predictions_exact=True,
                  checkpoint_full_predictions_exact=True, new_meta_models_fit=1,
                  seconds=round(time.monotonic() - started, 3))
    v3.old.write_json(REPORT, record)
    print(json.dumps({key: record[key] for key in ('stage', 'completed_epochs', 'fit_rows', 'encoded_features',
                     'development_rows', 'ap', 'policy', 'diagnostic', 'seconds')}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
