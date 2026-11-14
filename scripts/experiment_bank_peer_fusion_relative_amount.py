"""Fit one128-input bounded correction from all eligible past OOF; no new base/scalar fit."""
import json
import time
import numpy as np
from threadpoolctl import threadpool_limits
import xgboost as xgb

import bank_peer_fusion_relative_amount_execution_protocol as protocol
import bank_peer_fusion_relative_amount_adapter as adapter
import audit_bank_peer_fusion_amount_support as support

original, source, v3 = adapter.original, adapter.source, adapter.v3
baseline, calibrated = original.baseline, original.old
REPORT = v3.ROOT / 'reports/bank_peer_fusion_context-xgb-relative-amount128_2022Q1.json'
FOLDER = v3.ROOT / 'models/bank_window_candidates/peer-fusion/context-xgb-relative-amount128/2022Q1'
SELECTION, SCALE, CHECKPOINT, ARTIFACT = (FOLDER / name for name in (
    'selection.json', 'amount-scale.npz', 'checkpoint.ubj', 'model.ubj'))
SCORES = v3.ROOT / 'data/.bank-peer-fusion-cache/context-xgb-relative-amount128-2022Q1.npy'
TERMINAL = {'completed_relative_amount_first_fold', 'blocked_relative_amount_past_support'}


def signature(original_signature):
    return {'protocol_sha256': v3.old.digest(protocol.OUTPUT), 'source_signature': original_signature,
        'base_heads': original_signature['base_heads'], 'relative_arrays_sha256': protocol.learning()['relative_arrays_sha256'],
        'runner_code_sha256': v3.old.digest(__file__), 'adapter_code_sha256': v3.old.digest(adapter.__file__),
        'xgboost_version': xgb.__version__}


def load_amounts():
    expected = protocol.learning()['relative_arrays_sha256']
    if v3.old.digest(support.ARRAYS) != expected:
        raise ValueError('Source-replayed relative amount arrays changed')
    with np.load(support.ARRAYS, allow_pickle=False) as saved:
        if (set(saved.files) != {'past_amount', 'development_amount', 'mean', 'scale', 'past_rowids',
                                'development_rowids', 'past_leaf_groups'}
                or any(saved[key].dtype.hasobject for key in saved.files)):
            raise ValueError('Exact nonpickle seven-array relative input artifact required')
        arrays = {key: saved[key].copy() for key in saved.files}
    past, development = arrays['past_amount'], arrays['development_amount']
    if past.shape != (307971, 6) or development.shape != (385429, 6) or past.dtype != np.float32 or development.dtype != np.float32:
        raise ValueError('Exact full-past/development relative6 population required')
    mean, scale = adapter.extension.fit_scale(past)
    if not np.array_equal(mean, arrays['mean']) or not np.array_equal(scale, arrays['scale']):
        raise ValueError('Full-past-only relative6 scaling differs')
    with np.load(support.residual.SOURCE_IDS, allow_pickle=False) as ids:
        if (not np.array_equal(arrays['past_rowids'], ids['past_oof_rowids'])
                or not np.array_equal(arrays['development_rowids'], ids['development_rowids'])):
            raise ValueError('All signed original source rowids differ')
    return past, development


def verify_parts(record):
    parts = ['scalar', 'processor', 'amount_scale', 'selection', 'relative_arrays']
    if record['stage'] == 'completed_relative_amount_first_fold':
        parts += ['checkpoint', 'artifact', 'score']
    for part in parts:
        if v3.old.digest(v3.ROOT / record[part + '_path']) != record[part + '_sha256']:
            raise ValueError('Saved relative amount part changed; no refit: ' + part)


def verify_completed(record):
    sig = record['signature']
    if (sig['protocol_sha256'] != v3.old.digest(protocol.OUTPUT)
            or sig['runner_code_sha256'] != v3.old.digest(__file__)
            or sig['adapter_code_sha256'] != v3.old.digest(adapter.__file__)
            or sig['relative_arrays_sha256'] != protocol.learning()['relative_arrays_sha256']):
        raise ValueError('Completed128 candidate binding changed')
    verify_parts(record)


def summarize(yf, tf, train_scores, train_delta, yd, td, scores, delta, mf, md, b, weights, controls, targets):
    controls = {**controls, 'context122': np.load(original.SCORES, allow_pickle=False)}
    result = original.summarize(yf, tf, train_scores, train_delta, yd, td, scores, delta,
                                mf, md, b, weights, controls, targets)
    checked, eligible = original.direct.direct_goal(yd, td, controls['context122'], targets)
    result['first_fold_target_existence']['previous_context122'] = {
        'distinct_thresholds_checked': checked, 'eligible_thresholds': eligible}
    return result


def run():
    if baseline.experiment.stopped():
        return
    started = time.monotonic()
    plan = protocol.specification()
    if REPORT.exists():
        completed_record = v3.read(REPORT)
        if completed_record['stage'] in TERMINAL:
            verify_completed(completed_record)
            print(json.dumps({'stage': completed_record['stage'], 'completed_candidate_not_repeated': True})); return
    _, nf, af, yf, tf, nd, ad, yd, td, controls, original_signature, processor = source.load_data()
    past_amount, dev_amount = load_amounts()
    sig, prior = signature(original_signature), v3.read(original.REPORT)
    record = v3.read(REPORT) if REPORT.exists() else {
        'stage': 'prepared_relative_amount', 'signature': sig, 'completed_rounds': 0,
        'fit_rows': len(yf), 'fit_positives': int(yf.sum()), 'fit_sample_rate': 1.,
        'development_rows': len(yd), 'development_positives': int(yd.sum()),
        'round_loss': [], 'round_seconds': [], 'actual_research_candidate_fits': 0,
        'scalar_component_fits': 0, 'tree_component_started': False, 'parameters': dict(plan['parameters']),
        'scalar_path': prior['scalar_path'], 'scalar_sha256': prior['scalar_sha256'],
        'processor_path': prior['processor_path'], 'processor_sha256': prior['processor_sha256'],
        'relative_arrays_path': support.ARRAYS.relative_to(v3.ROOT).as_posix(),
        'relative_arrays_sha256': v3.old.digest(support.ARRAYS),
        'runtime_model_changed': False, 'independent_validation': False, 'operational_release_ready': False}
    v3.old.verify_resume(sig, record)
    saved = source.load_processor(v3.ROOT / record['processor_path'], record['processor_sha256'])
    if not baseline.context.same_preprocessor(processor, saved):
        raise ValueError('Original frozen95/categorical processor changed')
    scales = adapter.scale_arrays(past_amount)
    FOLDER.mkdir(parents=True, exist_ok=True)
    if 'amount_scale_sha256' not in record:
        if any(path.exists() for path in (SCALE, SELECTION, CHECKPOINT, ARTIFACT, SCORES)):
            raise ValueError('Unrecorded128 output exists; preserve for review')
        support.residual.previous.save_npz(SCALE, scales)
        record.update(amount_scale_path=SCALE.relative_to(v3.ROOT).as_posix(), amount_scale_sha256=v3.old.digest(SCALE))
        v3.old.write_json(REPORT, record)
    reloaded_scale = adapter.load_scale(SCALE, record['amount_scale_sha256'])
    if any(not np.array_equal(scales[key], reloaded_scale[key]) for key in scales):
        raise ValueError('Actual all-past scaler differs from serialized version')
    selection = adapter.manifest(saved, record['processor_sha256'], record['amount_scale_sha256'])
    if 'selection_sha256' not in record:
        if SELECTION.exists():
            raise ValueError('Unrecorded128 selection exists; preserve for review')
        v3.old.write_json(SELECTION, selection)
        record.update(selection_path=SELECTION.relative_to(v3.ROOT).as_posix(), selection_sha256=v3.old.digest(SELECTION))
        v3.old.write_json(REPORT, record)
    elif v3.old.digest(SELECTION) != record['selection_sha256'] or v3.read(SELECTION) != selection:
        raise ValueError('Recorded128 selection changed')
    mf, md = nf[:, 0].astype(np.float32), nd[:, 0].astype(np.float32)
    weights = baseline.linear.past_weights(yf, tf).astype(np.float32)
    b = original.source_scalar(record, mf, yf, tf, weights)
    train, fu, fs = adapter.prepare(nf, af, past_amount, saved, selection, reloaded_scale,
        processor_sha=record['processor_sha256'], scale_sha=record['amount_scale_sha256'],
        raw_margin=mf, b=b, labels=yf, weights=weights)
    matrix_sig = {**fs, 'raw_fit_margin_sha256': v3.array_digest(mf),
        'native_fit_margin_sha256': v3.array_digest(train.get_base_margin()),
        'native_weights_sha256': v3.array_digest(train.get_weight()), 'labels_sha256': v3.array_digest(train.get_label())}
    if (fs['original_full_encoded_sha256'] != prior['matrix_signature']['full_encoded_sha256']
            or fs['original_selected_encoded_sha256'] != prior['matrix_signature']['selected_encoded_sha256']
            or any(matrix_sig[key] != prior['matrix_signature'][key] for key in (
                'raw_fit_margin_sha256', 'native_fit_margin_sha256', 'native_weights_sha256', 'labels_sha256'))):
        raise ValueError('Original input/offset/label/weight values differ')
    measured = v3.read(support.REPORT)
    if fs['expanded_encoded_sha256'] != measured['past_encoded_sha256']:
        raise ValueError('Full measured128 encoding changed')
    if 'matrix_signature' in record and matrix_sig != record['matrix_signature']:
        raise ValueError('Full128 training input changed on resume')
    record.update(matrix_signature=matrix_sig, fit_unknown_categories=fu, scalar_b=b,
        original_encoded_features=123, expanded_full_input_features=129, tree_encoded_features=128,
        fit_positive_types={kind.decode(): int(((yf == 1) & (tf == kind)).sum()) for kind in np.unique(tf[yf == 1])})
    if 'past_support' not in record:
        if baseline.experiment.stopped():
            return
        record['past_support'] = calibrated.past_support(train)
        expected = {**prior['past_support']['fields'], **measured['stages']['before_fit']}
        if record['past_support']['fields'] != expected:
            raise ValueError('Measured past native split support must remain exact')
        record['stage'] = 'relative_amount_support_completed'
        v3.old.write_json(REPORT, record)
    if not record['past_support']['tree_fit_supported']:
        record.update(stage='blocked_relative_amount_past_support', seconds=round(time.monotonic() - started, 3))
        v3.old.write_json(REPORT, record); return
    completed = record['completed_rounds']
    if type(completed) is not int or not 0 <= completed <= 50 or len(record['round_loss']) != completed or len(record['round_seconds']) != completed:
        raise ValueError('Invalid128 checkpoint round coverage')
    if completed:
        model = adapter.restore(CHECKPOINT, record['checkpoint_sha256'], sig, record['scalar_sha256'],
            saved, record['processor_sha256'], selection, record['selection_sha256'], reloaded_scale,
            record['amount_scale_sha256'], completed)
    else:
        if CHECKPOINT.exists():
            raise ValueError('Unrecorded128 checkpoint; preserve for review')
        model = None
    while completed < 50:
        if baseline.experiment.stopped():
            return
        if not record['tree_component_started']:
            record.update(stage='relative_amount_fit_started', tree_component_started=True, actual_research_candidate_fits=1)
            v3.old.write_json(REPORT, record)
        round_start, losses = time.perf_counter(), {}
        model = xgb.train(dict(plan['parameters']), train, num_boost_round=1, xgb_model=model,
                          evals=[(train, 'past_fit')], evals_result=losses, verbose_eval=False)
        completed += 1
        proof = adapter.validate_model(model, selection, completed)
        model.set_attr(**adapter.attrs(sig, record['scalar_sha256'], record['processor_sha256'],
                                      record['selection_sha256'], record['amount_scale_sha256']))
        source.save_model(model, CHECKPOINT)
        record['round_loss'].append(float(losses['past_fit']['logloss'][-1]))
        record['round_seconds'].append(time.perf_counter() - round_start)
        record.update(stage='checkpointed_relative_amount', completed_rounds=completed, tree_bound=proof,
            checkpoint_path=CHECKPOINT.relative_to(v3.ROOT).as_posix(), checkpoint_sha256=v3.old.digest(CHECKPOINT),
            eligible_past_tree_row_uses=completed * len(yf))
        v3.old.write_json(REPORT, record)
        if completed == 1 or completed % 10 == 0:
            print(json.dumps({'round': completed, 'past_weighted_logloss': record['round_loss'][-1],
                'leaves': proof['leaves'], 'relative_amount_splits': proof['relative_amount_split_count']}), flush=True)
    if baseline.experiment.stopped():
        return
    dev, du, ds = adapter.prepare(nd, ad, dev_amount, saved, selection, reloaded_scale,
        processor_sha=record['processor_sha256'], scale_sha=record['amount_scale_sha256'], raw_margin=md, b=b)
    if ds['expanded_encoded_sha256'] != measured['development_encoded_sha256']:
        raise ValueError('Full measured development128 encoding changed')
    scores, dev_numeric = adapter.compose(model, dev, raw_margin=md, b=b)
    train_scores, train_numeric = adapter.compose(model, train, raw_margin=mf, b=b)
    for part, path, save in [('score', SCORES, lambda: v3.old.save_scores(SCORES, scores)),
                            ('artifact', ARTIFACT, lambda: source.save_model(model, ARTIFACT))]:
        if part + '_sha256' not in record:
            if path.exists():
                raise ValueError('Unrecorded final128 output; preserve for review')
            save()
            record.update({part + '_path': path.relative_to(v3.ROOT).as_posix(), part + '_sha256': v3.old.digest(path)})
            v3.old.write_json(REPORT, record)
        elif v3.old.digest(path) != record[part + '_sha256']:
            raise ValueError('Recorded final128 output changed')
    if not np.array_equal(scores, np.load(SCORES, allow_pickle=False)):
        raise ValueError('Saved full128 scores differ')
    reloaded_processor = source.load_processor(v3.ROOT / record['processor_path'], record['processor_sha256'])
    new_scales, new_selection = adapter.load_scale(SCALE, record['amount_scale_sha256']), v3.read(SELECTION)
    replay_dev, ru, rs = adapter.prepare(nd, ad, dev_amount, reloaded_processor, new_selection, new_scales,
        processor_sha=record['processor_sha256'], scale_sha=record['amount_scale_sha256'], raw_margin=md, b=b)
    if ru != du or rs != ds:
        raise ValueError('Entire processor/128selection/six-scaler reload differs')
    for path, sha in ((CHECKPOINT, record['checkpoint_sha256']), (ARTIFACT, record['artifact_sha256'])):
        restored = adapter.restore(path, sha, sig, record['scalar_sha256'], reloaded_processor,
            record['processor_sha256'], new_selection, record['selection_sha256'], new_scales, record['amount_scale_sha256'], 50)
        if not np.array_equal(scores, adapter.compose(restored, replay_dev, raw_margin=md, b=b)[0]):
            raise ValueError('Entire checkpoint/artifact/scaler/processor128 scores differ')
    def correction(matrix, raw):
        zero = xgb.DMatrix(matrix.get_data(), base_margin=np.zeros_like(raw),
            feature_names=matrix.feature_names, feature_types=matrix.feature_types, nthread=8)
        return model.predict(zero, output_margin=True).astype(np.float64)
    result = summarize(yf, tf, train_scores, correction(train, mf), yd, td, scores, correction(dev, md),
                       mf, md, b, weights, controls, plan['targets'])
    record.update(**result, stage='completed_relative_amount_first_fold', numeric_training=train_numeric,
        numeric_development=dev_numeric, development_unknown_categories=du, development_matrix_signature=ds,
        full_checkpoint_artifact_processor_selection_scaler_scores_exact=True, tree_component_completed=True,
        training_seconds=sum(record['round_seconds']), seconds=round(time.monotonic() - started, 3))
    v3.old.write_json(REPORT, record)
    print(json.dumps({key: record[key] for key in ('stage', 'ap', 'policy', 'diagnostic',
        'night_common_threshold_optimistic_bound', 'first_fold_target_existence', 'seconds')},), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
