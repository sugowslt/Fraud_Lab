"""Fit ONE all-past strict128 candidate, changing only node-column sampling."""
import json
import time
import numpy as np
from threadpoolctl import threadpool_limits
import xgboost as xgb
import bank_peer_fusion_context_sampling_protocol as protocol
import bank_peer_fusion_context_sampling_adapter as adapter
import audit_bank_peer_fusion_relative_amount_residual as paths

previous, v3 = protocol.previous, protocol.v3
source, baseline = previous.source, previous.baseline
REPORT = v3.ROOT / 'reports/bank_peer_fusion_context-xgb-node-half128_2022Q1.json'
FOLDER = v3.ROOT / 'models/bank_window_candidates/peer-fusion/context-xgb-node-half128/2022Q1'
CHECKPOINT, ARTIFACT = (FOLDER / name for name in ('checkpoint.ubj', 'model.ubj'))
SCORES = v3.ROOT / 'data/.bank-peer-fusion-cache/context-xgb-node-half128-2022Q1.npy'
TERMINAL = 'completed_context_sampling_first_fold'


def signature(original):
    return {'protocol_sha256': v3.old.digest(protocol.OUTPUT), 'source_signature': original,
        'base_heads': original['base_heads'], 'parameters': protocol.learning()['parameters'],
        'runner_code_sha256': v3.old.digest(__file__), 'adapter_code_sha256': v3.old.digest(adapter.__file__),
        'relative_arrays_sha256': protocol.learning()['relative_arrays_sha256'], 'xgboost_version': xgb.__version__}


def verify_parts(record):
    parts = ['scalar', 'processor', 'amount_scale', 'selection', 'relative_arrays']
    if record['stage'] == TERMINAL:
        parts += ['checkpoint', 'artifact', 'score']
    for part in parts:
        if v3.old.digest(v3.ROOT / record[part + '_path']) != record[part + '_sha256']:
            raise ValueError('Recorded sampling input/output changed: ' + part)


def verify_completed(record):
    sig = record['signature']
    if (sig['protocol_sha256'] != v3.old.digest(protocol.OUTPUT)
            or sig['runner_code_sha256'] != v3.old.digest(__file__)
            or sig['adapter_code_sha256'] != v3.old.digest(adapter.__file__)
            or sig['parameters'] != protocol.learning()['parameters']):
        raise ValueError('Completed sampling code/parameter binding changed')
    verify_parts(record)


def load_amounts(record):
    verify_parts(record)
    with np.load(v3.ROOT / record['relative_arrays_path'], allow_pickle=False) as saved:
        if (set(saved.files) != {'past_amount', 'development_amount', 'mean', 'scale', 'past_rowids',
                'development_rowids', 'past_leaf_groups'} or any(saved[key].dtype.hasobject for key in saved.files)):
            raise ValueError('Exact frozen nonpickle relative amount inputs required')
        past, dev = saved['past_amount'].copy(), saved['development_amount'].copy()
        with np.load(previous.support.residual.SOURCE_IDS, allow_pickle=False) as ids:
            if (not np.array_equal(saved['past_rowids'], ids['past_oof_rowids'])
                    or not np.array_equal(saved['development_rowids'], ids['development_rowids'])):
                raise ValueError('Ordered original128 rowids differ')
    if (past.shape != (307971, 6) or dev.shape != (385429, 6)
            or past.dtype != np.float32 or dev.dtype != np.float32
            or not np.isfinite(past).all() or not np.isfinite(dev).all()):
        raise ValueError('Exact full frozen relative6 population required')
    return past, dev


def summarize(*args):
    values = list(args)
    values[-2] = {**values[-2], 'previous_context128': np.load(previous.SCORES, allow_pickle=False)}
    result = previous.summarize(*values)
    checked, eligible = previous.original.direct.direct_goal(values[4], values[5],
        values[-2]['previous_context128'], values[-1])
    result['first_fold_target_existence']['previous_context128'] = {
        'distinct_thresholds_checked': checked, 'eligible_thresholds': eligible}
    return result


def path_statistics(model, train, dev, yf, tf, yd, td):
    fit = model.predict(train, pred_leaf=True).astype(np.int64)
    development = model.predict(dev, pred_leaf=True).astype(np.int64)
    if fit.shape != (len(yf), 50) or development.shape != (len(yd), 50):
        raise ValueError('Native all50 path coverage required')
    limit = [[] for _ in range(50)]
    f, _, _, _ = paths.path_support(yf, tf, fit, np.flatnonzero(yf == 1), limit)
    d, _, _, _ = paths.path_support(yd, td, development, np.flatnonzero(yd == 1), limit)
    support, _ = paths.past_signature_support(yf, tf, fit, yd, td, development, np.flatnonzero(yd == 1))
    for item in (f, d):
        del item['saturated_leaf_visits_by_type']
    return {'past': f, 'development': d, 'development_type_past_support': support,
        'past_native_leaf_sha256': v3.array_digest(fit),
        'development_native_leaf_sha256': v3.array_digest(development)}


def run():
    if baseline.experiment.stopped():
        return
    started = time.monotonic()
    plan = protocol.specification()
    if REPORT.exists():
        done = v3.read(REPORT)
        if done['stage'] == TERMINAL:
            verify_completed(done)
            print(json.dumps({'stage': TERMINAL, 'completed_candidate_not_repeated': True})); return
    _, nf, af, yf, tf, nd, ad, yd, td, controls, original, processor = source.load_data()
    sig, prior = signature(original), v3.read(previous.REPORT)
    record = v3.read(REPORT) if REPORT.exists() else {
        'stage': 'prepared_context_sampling', 'signature': sig, 'parameters': dict(plan['parameters']),
        'completed_rounds': 0, 'round_loss': [], 'round_seconds': [], 'fit_rows': len(yf),
        'fit_positives': int(yf.sum()), 'fit_sample_rate': 1., 'development_rows': len(yd),
        'development_positives': int(yd.sum()), 'actual_research_candidate_fits': 0,
        'scalar_component_fits': 0, 'base_or_normal_component_fits': 0, 'tree_component_started': False,
        'past_support': prior['past_support'], 'past_support_reused_from_exact_original128_inputs': True,
        **{key: prior[key] for part in ('scalar', 'processor', 'amount_scale', 'selection', 'relative_arrays')
           for key in (part + '_path', part + '_sha256')},
        'runtime_model_changed': False, 'independent_validation': False, 'operational_release_ready': False}
    v3.old.verify_resume(sig, record)
    if record['parameters'] != plan['parameters']:
        raise ValueError('Recorded sampling parameters differ')
    past, development = load_amounts(record)
    saved = source.load_processor(v3.ROOT / record['processor_path'], record['processor_sha256'])
    if not baseline.context.same_preprocessor(processor, saved):
        raise ValueError('Original128 processor changed')
    scales = previous.adapter.load_scale(v3.ROOT / record['amount_scale_path'], record['amount_scale_sha256'])
    if scales['fit_values_sha256'].item() != v3.array_digest(past):
        raise ValueError('Reused original scaler past population differs')
    selection = v3.read(v3.ROOT / record['selection_path'])
    mf, md = nf[:, 0].astype(np.float32), nd[:, 0].astype(np.float32)
    weights = baseline.linear.past_weights(yf, tf).astype(np.float32)
    b = previous.original.source_scalar(record, mf, yf, tf, weights)
    def matrix(n, a, amount, raw, labels=None, weight=None):
        return adapter.prepare(n, a, amount, saved, selection, scales,
            processor_sha=record['processor_sha256'], scale_sha=record['amount_scale_sha256'],
            raw_margin=raw, b=b, labels=labels, weights=weight)
    train, fu, fs = matrix(nf, af, past, mf, yf, weights)
    matrix_sig = {**fs, 'raw_fit_margin_sha256': v3.array_digest(mf),
        'native_fit_margin_sha256': v3.array_digest(train.get_base_margin()),
        'native_weights_sha256': v3.array_digest(train.get_weight()), 'labels_sha256': v3.array_digest(train.get_label())}
    if matrix_sig != prior['matrix_signature'] or fu != prior['fit_unknown_categories'] or b != prior['scalar_b']:
        raise ValueError('Entire original128 training input/offset/label/weight/scalar differs')
    record.update(matrix_signature=matrix_sig, fit_unknown_categories=fu, scalar_b=b,
        original_encoded_features=123, expanded_full_input_features=129, tree_encoded_features=128,
        fit_positive_types=prior['fit_positive_types'])
    completed = record['completed_rounds']
    if (type(completed) is not int or not 0 <= completed <= 50 or len(record['round_loss']) != completed
            or len(record['round_seconds']) != completed or not record['past_support']['tree_fit_supported']):
        raise ValueError('Invalid strict128 checkpoint/support coverage')
    FOLDER.mkdir(parents=True, exist_ok=True)
    def restore(path, sha, rounds):
        return adapter.restore(path, sha, sig, record['scalar_sha256'], saved, record['processor_sha256'],
            selection, record['selection_sha256'], scales, record['amount_scale_sha256'], rounds)
    if completed:
        model = restore(CHECKPOINT, record['checkpoint_sha256'], completed)
    else:
        if any(path.exists() for path in (CHECKPOINT, ARTIFACT, SCORES)):
            raise ValueError('Unrecorded sampling output exists; preserve for review')
        model = xgb.Booster(dict(plan['parameters']), cache=[train])
    while completed < 50:
        if baseline.experiment.stopped():
            return
        if not record['tree_component_started']:
            record.update(stage='context_sampling_fit_started', tree_component_started=True, actual_research_candidate_fits=1)
            v3.old.write_json(REPORT, record)
        round_start = time.perf_counter()
        model.update(train, iteration=completed)
        completed += 1
        proof = adapter.validate_model(model, selection, completed)
        model.set_attr(**adapter.attrs(sig, record['scalar_sha256'], record['processor_sha256'],
            record['selection_sha256'], record['amount_scale_sha256']))
        adapter.save_training_state(model)
        source.save_model(model, CHECKPOINT)
        record['round_loss'].append(float(model.eval_set([(train, 'past_fit')], iteration=completed - 1)
            .split('past_fit-logloss:')[-1]))
        record['round_seconds'].append(time.perf_counter() - round_start)
        record.update(stage='checkpointed_context_sampling', completed_rounds=completed, tree_bound=proof,
            checkpoint_path=CHECKPOINT.relative_to(v3.ROOT).as_posix(), checkpoint_sha256=v3.old.digest(CHECKPOINT),
            eligible_past_tree_row_uses=completed * len(yf))
        v3.old.write_json(REPORT, record)
        if completed == 1 or completed % 10 == 0:
            print(json.dumps({'round': completed, 'past_weighted_logloss': record['round_loss'][-1],
                'leaves': proof['leaves'], 'native_colsample_bynode': proof['native_parameters']['colsample_bynode']}), flush=True)
    if baseline.experiment.stopped():
        return
    dev, du, ds = matrix(nd, ad, development, md)
    if ds != prior['development_matrix_signature'] or du != prior['development_unknown_categories']:
        raise ValueError('Entire original128 development encoding differs')
    scores, dn = adapter.compose(model, dev, raw_margin=md, b=b)
    fit_scores, fn = adapter.compose(model, train, raw_margin=mf, b=b)
    for part, path, save in (('score', SCORES, lambda: v3.old.save_scores(SCORES, scores)),
                            ('artifact', ARTIFACT, lambda: source.save_model(model, ARTIFACT))):
        if part + '_sha256' not in record:
            if path.exists():
                raise ValueError('Unrecorded final sampling output exists')
            save()
            record.update({part + '_path': path.relative_to(v3.ROOT).as_posix(), part + '_sha256': v3.old.digest(path)})
            v3.old.write_json(REPORT, record)
        elif v3.old.digest(path) != record[part + '_sha256']:
            raise ValueError('Recorded final sampling output changed')
    if not np.array_equal(scores, np.load(SCORES, allow_pickle=False)):
        raise ValueError('Saved full sampling scores differ')
    for path, sha in ((CHECKPOINT, record['checkpoint_sha256']), (ARTIFACT, record['artifact_sha256'])):
        if not np.array_equal(scores, adapter.compose(restore(path, sha, 50), dev, raw_margin=md, b=b)[0]):
            raise ValueError('Entire sampling checkpoint/artifact scores differ')
    def correction(matrix, raw):
        zero = xgb.DMatrix(matrix.get_data(), base_margin=np.zeros_like(raw),
            feature_names=matrix.feature_names, feature_types=matrix.feature_types, nthread=8)
        return model.predict(zero, output_margin=True).astype(np.float64)
    result = summarize(yf, tf, fit_scores, correction(train, mf), yd, td, scores, correction(dev, md),
        mf, md, b, weights, controls, plan['targets'])
    record.update(**result, stage=TERMINAL, numeric_training=fn, numeric_development=dn,
        development_unknown_categories=du, development_matrix_signature=ds,
        path_statistics=path_statistics(model, train, dev, yf, tf, yd, td),
        full_checkpoint_artifact_processor_selection_scaler_scores_exact=True, tree_component_completed=True,
        training_seconds=sum(record['round_seconds']), seconds=round(time.monotonic() - started, 3))
    v3.old.write_json(REPORT, record)
    print(json.dumps({key: record[key] for key in ('stage', 'ap', 'policy', 'diagnostic',
        'night_common_threshold_optimistic_bound', 'first_fold_target_existence', 'path_statistics', 'seconds')}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
