"""Fit one frozen bounded offset; row-specific base margins are mandatory."""
import hashlib
import json
import time

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
import xgboost as xgb

import bank_peer_fusion_offset_protocol as protocol

relative = protocol.audit.relative
baseline, v3 = relative.baseline, relative.v3
PRIOR = v3.ROOT / 'data/work-state/stage27-peer-fusion-preserving-progress-20261008.json'
PRIOR_SHA256 = '9c8e4db31370b23b3d32f6a881d38820ea56415347b3b8ffd0d67738dc76c506'
REPORT = v3.ROOT / 'reports/bank_peer_fusion_context-xgb-offset50_2022Q1.json'
CHECKPOINT = v3.ROOT / 'models/bank_window_candidates/peer-fusion/context-xgb-offset50/2022Q1/checkpoint.ubj'
ARTIFACT = CHECKPOINT.with_name('model.ubj')
PROCESSOR = CHECKPOINT.with_name('preprocessor.npz')
SCORES = v3.ROOT / 'data/.bank-peer-fusion-cache/context-xgb-offset50-2022Q1.npy'
COMPLETED = 'completed_bounded_offset_first_fold'
PROCESSOR_KEYS = set(baseline.PREPROCESSOR_KEYS) | {'format_version'}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode('utf-8')).hexdigest()


def schema():
    frozen = v3.read(protocol.OUTPUT)
    return frozen['numeric_names'], frozen['category_names'], frozen['encoded_features']


def validate_processor(arrays):
    names, categories, width = schema()
    if (set(arrays) != PROCESSOR_KEYS or any(not isinstance(a, np.ndarray) for a in arrays.values())
            or arrays['format_version'].dtype.kind not in 'iu'
            or not np.array_equal(arrays['format_version'], [4])
            or arrays['numeric_names'].tolist() != names or arrays['category_names'].tolist() != categories
            or arrays['mean'].shape != (95,) or arrays['vocabulary'].shape != (28,)
            or any(arrays[key].dtype.kind not in 'fiu' for key in ('mean', 'scale'))
            or width != 123):
        raise ValueError('Exact version4 retained95/one-hot28 offset processor required')
    proxy = {key: arrays[key] for key in baseline.PREPROCESSOR_KEYS}
    proxy.update(format_version=np.array([1], dtype=np.int64), weight=np.zeros((width, 1)),
                 intercept=np.zeros(1))
    return baseline.context.validate_export(proxy)


def export_processor(processor):
    arrays = {'format_version': np.array([4], dtype=np.int64), 'mean': processor['mean'],
              'scale': processor['scale'], 'numeric_names': np.asarray(processor['numeric_names'], dtype='<U80'),
              'category_names': np.asarray(processor['category_names'], dtype='<U32'),
              'vocabulary': np.concatenate(processor['vocabularies']),
              'offsets': np.cumsum([0] + [len(v) for v in processor['vocabularies']], dtype=np.int64)}
    validate_processor(arrays)
    return arrays


def load_processor(path, sha):
    if v3.old.digest(path) != sha:
        raise ValueError('Offset processor file changed')
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    return validate_processor(arrays)


def feature_names(processor):
    names = processor['numeric_names'] + [f'{name}__onehot_{i}'
             for name, vocabulary in zip(processor['category_names'], processor['vocabularies'], strict=True)
             for i in range(len(vocabulary))]
    if len(names) != 123 or len(set(names)) != 123 or any(any(c in name for c in '[]<') for name in names):
        raise ValueError('Unique legal123 XGBoost feature names required')
    return names


def prepare(numeric, categories, processor, *, margin, labels=None, weights=None):
    validate_processor(export_processor(processor))
    if (not isinstance(numeric, np.ndarray) or numeric.ndim != 2 or numeric.shape[1] != 95
            or not len(numeric) or not np.isfinite(numeric).all()
            or categories.shape != (len(numeric), 5) or categories.dtype.kind != 'U'
            or not isinstance(margin, np.ndarray) or margin.shape != (len(numeric),)
            or margin.dtype != np.float32 or not np.isfinite(margin).all()
            or not np.array_equal(margin, numeric[:, 0].astype(np.float32))):
        raise ValueError('Explicit aligned finite float32 history142_logit margin required')
    if labels is not None and (labels.shape != margin.shape or not np.isin(labels, [0, 1]).all()):
        raise ValueError('Aligned binary past-only labels required')
    if weights is not None and (labels is None or weights.shape != margin.shape
                                or not np.isfinite(weights).all() or (weights <= 0).any()):
        raise ValueError('Aligned positive finite past weights required')
    encoded, unknown = baseline.context.transform(numeric, categories, processor)
    encoded = encoded.astype(np.float32)
    if not np.isfinite(encoded).all():
        raise ValueError('Float32 encoded inputs must stay finite')
    matrix = xgb.DMatrix(encoded, label=labels, weight=weights, base_margin=margin,
                         feature_names=feature_names(processor), feature_types=['q'] * 123,
                         nthread=protocol.PARAMETERS['nthread'])
    return matrix, unknown, v3.array_digest(encoded)


def validate_model(model, processor, completed):
    if type(completed) is not int or not 1 <= completed <= protocol.ROUNDS:
        raise ValueError('Recorded completed rounds must be within frozen50')
    config = json.loads(model.save_config())['learner']
    trees = model.get_dump(dump_format='json')
    if (model.num_boosted_rounds() != completed or len(trees) != completed or model.num_features() != 123
            or model.feature_names != feature_names(processor) or model.feature_types != ['q'] * 123
            or config['objective']['name'] != 'binary:logistic'
            or config['gradient_booster']['name'] != 'gbtree'):
        raise ValueError('Frozen binary123-feature single-tree-per-round offset required')
    leaf_limit = protocol.PARAMETERS['eta'] * protocol.PARAMETERS['max_delta_step']
    maxima, leaf_count = [], 0
    for tree in trees:
        stack, maximum = [(json.loads(tree), 0)], 0.
        while stack:
            node, depth = stack.pop()
            if depth > protocol.PARAMETERS['max_depth']:
                raise ValueError('Offset tree exceeds frozen depth')
            if 'leaf' in node:
                leaf = float(node['leaf'])
                if not np.isfinite(leaf) or abs(leaf) > leaf_limit + 1e-7:
                    raise ValueError('Offset shrunk leaf exceeds frozen bound')
                leaf_count += 1
                maximum = max(maximum, abs(leaf))
            else:
                if (node['split'] not in model.feature_names or not np.isfinite(node['split_condition'])
                        or len(node.get('children', [])) != 2):
                    raise ValueError('Invalid offset split schema')
                stack.extend((child, depth + 1) for child in node['children'])
        maxima.append(maximum)
    total = float(sum(maxima))
    if total > completed * leaf_limit + 1e-5:
        raise ValueError('Sum of tree absolute bounds exceeds declared correction')
    return {'trees': len(trees), 'leaves': leaf_count, 'maximum_absolute_shrunk_leaf': max(maxima),
            'sum_tree_absolute_bounds': total, 'declared_absolute_bound': completed * leaf_limit}


def bind_model(model, signature, processor_sha):
    model.set_attr(offset_signature_sha256=fingerprint(signature), offset_preprocessor_sha256=processor_sha,
                   offset_base_heads_sha256=fingerprint(signature['base_heads']))


def restore(path, sha, signature, processor, processor_sha, completed):
    if v3.old.digest(path) != sha:
        raise ValueError('Offset booster file changed')
    model = xgb.Booster(model_file=path)
    expected = {'offset_signature_sha256': fingerprint(signature), 'offset_preprocessor_sha256': processor_sha,
                'offset_base_heads_sha256': fingerprint(signature['base_heads'])}
    if any(model.attr(key) != value for key, value in expected.items()):
        raise ValueError('Offset/base-head/processor version binding differs')
    validate_model(model, processor, completed)
    # UBJ stores trees/objective, not all training configuration. Restore the signed settings explicitly.
    model.set_param(dict(protocol.PARAMETERS))
    return model


def save_model(model, path):
    temporary = path.with_name(path.stem + '.tmp.ubj')
    model.save_model(temporary)
    temporary.replace(path)


def prediction_checks(model, matrix, margin):
    if not np.array_equal(matrix.get_base_margin(), margin):
        raise ValueError('Prediction DMatrix base-margin alignment differs')
    scores, raw = model.predict(matrix), model.predict(matrix, output_margin=True)
    if (scores.shape != margin.shape or not np.isfinite(scores).all()
            or (scores < 0).any() or (scores > 1).any() or not np.isfinite(raw).all()):
        raise ValueError('Invalid bounded offset predictions')
    delta = raw.astype(np.float64) - margin
    # A changed margin on the SAME DMatrix can leave a cached prediction.
    # A separate object verifies the tree contribution without mutating inference inputs.
    zero = xgb.DMatrix(matrix.get_data(), base_margin=np.zeros_like(margin),
                       feature_names=matrix.feature_names, feature_types=matrix.feature_types,
                       nthread=protocol.PARAMETERS['nthread'])
    correction = model.predict(zero, output_margin=True)
    agreement = float(np.max(np.abs(delta - correction)))
    sigmoid_gap = float(np.max(np.abs(expit(raw) - scores)))
    maximum = float(np.max(np.abs(delta)))
    if maximum > 1. + 1e-5 or agreement > 1e-5 or sigmoid_gap > 1e-5:
        raise ValueError('Actual full margin correction/sigmoid exceeds declared tolerance')
    return scores, {'maximum_absolute_margin_correction': maximum, 'minimum_margin_correction': float(delta.min()),
                    'maximum_margin_correction': float(delta.max()), 'base_margin_addition_max_error': agreement,
                    'sigmoid_max_error': sigmoid_gap, 'all_row_explicit_base_margin_verified': True}


def load_data():
    if v3.old.digest(PRIOR) != PRIOR_SHA256:
        raise ValueError('Previous preserving completion changed')
    prior = v3.read(PRIOR)
    for name, sha in prior['files_sha256'].items():
        if name not in relative.protocol.prior_design.MUTABLE and v3.old.digest(v3.ROOT / name) != sha:
            raise ValueError('Previous immutable source changed: ' + name)
    plan = protocol.specification()
    _, nf, af, yf, tf, nd, ad, yd, td, controls, source, processor = relative.load_data()
    if (source != plan['source_input_signature'] or processor['numeric_names'] != plan['numeric_names']
            or processor['category_names'] != plan['category_names'] or len(yf) != 307971 or int(yf.sum()) != 609
            or len(yd) != 385429 or int(yd.sum()) != 1034 or plan['rounds'] != protocol.ROUNDS
            or plan['parameters'] != protocol.PARAMETERS or plan['sample_rate_of_eligible_past_oof_rows'] != 1.
            or np.any(np.isin(tf[yf == 1], [b'4.0', b'7.0']))):
        raise ValueError('Unchanged past source, processor, targets or bounded protocol required')
    rr = v3.read(relative.REPORT)
    v3.old.verify_resume(source, rr)
    if rr['stage'] != 'completed_relative_context_mlp_first_fold' or v3.old.digest(relative.SCORES) != rr['score_sha256']:
        raise ValueError('Completed same-source relative control required')
    controls['context-mlp32x16-relative'] = np.load(relative.SCORES, allow_pickle=False)
    if (list(controls) != plan['controls'] or any(values.shape != yd.shape or not np.isfinite(values).all()
            or (values < 0).any() or (values > 1).any() for values in controls.values())):
        raise ValueError('All six unchanged aligned controls required')
    heads = {}
    for population, path in [('past_oof', v3.ROOT / 'reports/bank_peer_fusion_warmup_2021Q4.json'),
                             ('development', v3.ROOT / 'reports/bank_peer_fusion_2022Q1Q3.json')]:
        source_record = v3.read(path)
        heads[population] = {'record_path': path.relative_to(v3.ROOT).as_posix(),
                             'record_sha256': v3.old.digest(path), 'models': source_record['models']}
        for name in ('history142', 'peer-normal18'):
            head = source_record['models'][name]
            if head['stage'] != 'completed' or v3.old.digest(v3.ROOT / head['score_path']) != head['score_sha256']:
                raise ValueError('Versioned base-head score source changed')
            if population == 'past_oof' and v3.old.digest(v3.ROOT / head['artifact_path']) != head['artifact_sha256']:
                raise ValueError('Versioned past OOF base-head artifact changed')
    mf, md = nf[:, 0].astype(np.float32), nd[:, 0].astype(np.float32)
    epsilon = plan['base_margin']['clip_epsilon']
    clipped = np.clip(controls['history142'].astype(np.float64), epsilon, 1 - epsilon)
    if not np.array_equal(nd[:, 0], np.log(clipped) - np.log1p(-clipped)):
        raise ValueError('Development offset must be original frozen history142 logit')
    weights = baseline.linear.past_weights(yf, tf)
    if v3.array_digest(weights) != v3.read(baseline.REPORT)['weights_sha256']:
        raise ValueError('Original type-balanced full-past weights changed')
    signature = {'protocol_sha256': v3.old.digest(protocol.OUTPUT), 'prior_state_sha256': PRIOR_SHA256,
                 'source_input_signature': source, 'code_sha256': v3.old.digest(__file__),
                 'base_heads': heads, 'parameters': dict(protocol.PARAMETERS), 'rounds': protocol.ROUNDS,
                 'xgboost_version': xgb.__version__, 'weights_sha256': v3.array_digest(weights),
                 'native_base_margins_sha256': v3.array_digest(mf, md),
                 'processor_arrays_sha256': {key: v3.array_digest(value) for key, value in export_processor(processor).items()}}
    return plan, nf, af, yf, tf, nd, ad, yd, td, controls, signature, processor


def run():
    if baseline.experiment.stopped():
        return
    started = time.monotonic()
    plan, nf, af, yf, tf, nd, ad, yd, td, controls, signature, processor = load_data()
    record = v3.read(REPORT) if REPORT.exists() else {
        'stage': 'prepared_bounded_offset', 'signature': signature, 'configuration': plan['configuration'],
        'completed_rounds': 0, 'fit_rows': len(yf), 'fit_positives': int(yf.sum()), 'fit_sample_rate': 1.,
        'development_rows': len(yd), 'development_positives': int(yd.sum()),
        'parameters': dict(protocol.PARAMETERS), 'round_loss': [], 'runtime_model_changed': False,
        'operational_release_ready': False, 'common_policy_selected': False, 'independent_validation': False}
    v3.old.verify_resume(signature, record)
    if record['stage'] == COMPLETED:
        for part in ('artifact', 'checkpoint', 'score', 'processor'):
            if v3.old.digest(v3.ROOT / record[part + '_path']) != record[part + '_sha256']:
                raise ValueError('Completed offset output changed; no refit')
        print(json.dumps({'stage': COMPLETED, 'completed_fit_not_repeated': True}), flush=True)
        return
    completed = record['completed_rounds']
    if type(completed) is not int or not 0 <= completed <= protocol.ROUNDS:
        raise ValueError('Invalid completed offset round count')
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    if 'processor_sha256' in record:
        saved = load_processor(PROCESSOR, record['processor_sha256'])
        if not baseline.context.same_preprocessor(processor, saved):
            raise ValueError('Offset checkpoint past-only processor differs')
    else:
        if any(path.exists() for path in (PROCESSOR, CHECKPOINT, ARTIFACT, SCORES)):
            raise ValueError('Unrecorded offset outputs exist; preserve for review')
        temporary = PROCESSOR.with_name('preprocessor.tmp.npz')
        np.savez(temporary, **export_processor(processor))
        temporary.replace(PROCESSOR)
        record.update(processor_path=PROCESSOR.relative_to(v3.ROOT).as_posix(), processor_sha256=v3.old.digest(PROCESSOR))
        v3.old.write_json(REPORT, record)
    model = restore(CHECKPOINT, record['checkpoint_sha256'], signature, processor,
                    record['processor_sha256'], completed) if completed else None
    if not completed and CHECKPOINT.exists():
        raise ValueError('Unrecorded offset checkpoint exists; preserve for review')
    weights = baseline.linear.past_weights(yf, tf)
    mf, md = nf[:, 0].astype(np.float32), nd[:, 0].astype(np.float32)
    train, fit_unknown, train_sha = prepare(nf, af, processor, margin=mf, labels=yf, weights=weights)
    dev, dev_unknown, dev_sha = prepare(nd, ad, processor, margin=md)
    matrix_signature = {'fit_encoded_sha256': train_sha, 'development_encoded_sha256': dev_sha,
                        'weights_sha256': v3.array_digest(weights), 'native_base_margins_sha256': v3.array_digest(mf, md)}
    if 'matrix_signature' in record and record['matrix_signature'] != matrix_signature:
        raise ValueError('Checkpoint encoded inputs, weights or margin alignment differs')
    record.update(matrix_signature=matrix_signature, encoded_features=123, fit_unknown_categories=fit_unknown,
                  development_unknown_categories=dev_unknown,
                  fit_positive_types={kind.decode(): int(((tf == kind) & (yf == 1)).sum()) for kind in np.unique(tf[yf == 1])})
    v3.old.write_json(REPORT, record)
    while record['completed_rounds'] < protocol.ROUNDS:
        if baseline.experiment.stopped():
            return
        result = {}
        model = xgb.train(dict(protocol.PARAMETERS), train, num_boost_round=1, xgb_model=model,
                          evals=[(train, 'past_fit')], evals_result=result, verbose_eval=False)
        completed = record['completed_rounds'] + 1
        proof = validate_model(model, processor, completed)
        bind_model(model, signature, record['processor_sha256'])
        save_model(model, CHECKPOINT)
        record['round_loss'].append(float(result['past_fit']['logloss'][-1]))
        record.update(stage='checkpointed_bounded_offset', completed_rounds=completed, tree_bound=proof,
                      checkpoint_path=CHECKPOINT.relative_to(v3.ROOT).as_posix(), checkpoint_sha256=v3.old.digest(CHECKPOINT),
                      eligible_past_row_uses=completed * len(yf))
        v3.old.write_json(REPORT, record)
        print(json.dumps({'stage': record['stage'], 'round': completed, 'past_weighted_logloss': record['round_loss'][-1]}), flush=True)
    if baseline.experiment.stopped():
        return
    scores, correction = prediction_checks(model, dev, md)
    if SCORES.exists() and 'score_sha256' not in record:
        raise ValueError('Unrecorded offset score file exists; preserve for review')
    baseline.linear.storage.score_check(record, scores, SCORES)
    v3.old.write_json(REPORT, record)
    if ARTIFACT.exists() and 'artifact_sha256' not in record:
        raise ValueError('Unrecorded final offset artifact exists; preserve for review')
    if 'artifact_sha256' not in record:
        save_model(model, ARTIFACT)
        record.update(artifact_path=ARTIFACT.relative_to(v3.ROOT).as_posix(), artifact_sha256=v3.old.digest(ARTIFACT))
        v3.old.write_json(REPORT, record)
    for path, sha in ((ARTIFACT, record['artifact_sha256']), (CHECKPOINT, record['checkpoint_sha256'])):
        replay = restore(path, sha, signature, processor, record['processor_sha256'], protocol.ROUNDS)
        if not np.array_equal(scores, replay.predict(dev)):
            raise ValueError('All native/checkpoint/reloaded offset predictions must match exactly')
    restored_processor = load_processor(PROCESSOR, record['processor_sha256'])
    restored_dev, unknown, restored_sha = prepare(nd, ad, restored_processor, margin=md)
    if restored_sha != dev_sha or unknown != dev_unknown or not np.array_equal(scores, replay.predict(restored_dev)):
        raise ValueError('Full numeric processor reload predictions differ')
    diagnostic = baseline.experiment.peer.history.diagnostic(yd, td, scores, plan['targets'])
    comparison = {name: baseline.experiment.peer.history.diagnostic(yd, td, values, plan['targets'])
                  for name, values in controls.items()}
    record.update(stage=COMPLETED, **diagnostic, controls=comparison, actual_correction=correction,
                  native_checkpoint_reload_full_scores_exact=True, numeric_processor_reload_full_scores_exact=True,
                  new_meta_models_fit=1, seconds=round(time.monotonic() - started, 3))
    v3.old.write_json(REPORT, record)
    print(json.dumps({key: record[key] for key in ('stage', 'completed_rounds', 'fit_rows', 'encoded_features',
                     'development_rows', 'ap', 'policy', 'diagnostic', 'actual_correction', 'seconds')}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
