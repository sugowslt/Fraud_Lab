"""One independent129 all-past800 candidate; native prediction, no forced offset."""
import json
import time
import numpy as np
from threadpoolctl import threadpool_limits
import xgboost as xgb
import bank_peer_fusion_standalone_protocol as protocol
import bank_peer_fusion_standalone_adapter as adapter
import experiment_bank_peer_fusion_context_sampling as sampling

previous, v3 = protocol.previous, protocol.v3
source, baseline = previous.source, previous.baseline
REPORT = v3.ROOT / 'reports/bank_peer_fusion_standalone129_2022Q1.json'
FOLDER = v3.ROOT / 'models/bank_window_candidates/peer-fusion/standalone129/2022Q1'
SELECTION, CHECKPOINT, ARTIFACT = (FOLDER / name for name in ('selection.json', 'checkpoint.ubj', 'model.ubj'))
SCORES = v3.ROOT / 'data/.bank-peer-fusion-cache/standalone129-2022Q1.npy'
PAST_SCORES = v3.ROOT / 'data/.bank-peer-fusion-cache/standalone129-past.npy'
TERMINAL = 'completed_standalone_first_fold'


def signature(original):
    return {'protocol_sha256': v3.old.digest(protocol.OUTPUT), 'source_signature': original,
        'base_heads': original['base_heads'], 'parameters': protocol.learning()['parameters'],
        'runner_code_sha256': v3.old.digest(__file__), 'adapter_code_sha256': v3.old.digest(adapter.__file__),
        'relative_arrays_sha256': protocol.learning()['relative_arrays_sha256'], 'xgboost_version': xgb.__version__}


def verify_parts(record):
    parts = ['processor', 'amount_scale', 'selection', 'relative_arrays']
    parts += [key for key in ('checkpoint', 'artifact', 'score', 'past_score') if key + '_sha256' in record]
    for part in parts:
        if v3.old.digest(v3.ROOT / record[part + '_path']) != record[part + '_sha256']:
            raise ValueError('Independent source/output changed: ' + part)


def verify_completed(record):
    sig = record['signature']
    if (record['stage'] != TERMINAL or record['completed_rounds'] != 800
            or sig['protocol_sha256'] != v3.old.digest(protocol.OUTPUT)
            or sig['runner_code_sha256'] != v3.old.digest(__file__)
            or sig['adapter_code_sha256'] != v3.old.digest(adapter.__file__)
            or sig['parameters'] != protocol.learning()['parameters']
            or record['actual_research_candidate_fits'] != 1
            or record['new_base_normal_scalar_scaler_fits'] != 0
            or any(part + '_sha256' not in record for part in ('checkpoint', 'artifact', 'score', 'past_score'))):
        raise ValueError('Complete signed one-fit independent800 candidate required')
    verify_parts(record)


def summarize(yf, tf, fit_scores, yd, td, scores, controls, targets):
    controls = {**controls, 'context122': np.load(previous.original.SCORES, allow_pickle=False),
        'context128': np.load(previous.SCORES, allow_pickle=False),
        'node_half128': np.load(sampling.SCORES, allow_pickle=False)}
    result = previous.calibrated.diagnostic(yd, td, scores, controls, targets)
    goals = {}
    for name, values in {'standalone129': scores, **controls}.items():
        checked, eligible = previous.original.direct.direct_goal(yd, td, values, targets)
        goals[name] = {'distinct_thresholds_checked': checked, 'eligible_thresholds': eligible}
    return {**result, 'past_diagnostic': baseline.experiment.peer.history.diagnostic(yf, tf, fit_scores, targets),
        'first_fold_target_existence': goals, 'all_four_goals_checked': True,
        'all_four_goals_met': goals['standalone129']['eligible_thresholds'] > 0,
        'scalar_b_added': False, 'native_base_margin_empty': True}


def checkpoint(model, train, record, completed):
    proof = adapter.validate_model(model, v3.read(SELECTION), completed)
    model.set_attr(**adapter.attrs(record['signature'], record['processor_sha256'],
        record['selection_sha256'], record['amount_scale_sha256']))
    adapter.save_training_state(model)
    source.save_model(model, CHECKPOINT)
    record['checkpoints'].append({'round': completed, 'past_weighted_logloss':
        float(model.eval_set([(train, 'past_fit')], iteration=completed - 1).split('past_fit-logloss:')[-1])})
    record.update(stage='checkpointed_standalone', completed_rounds=completed, tree_bound=proof,
        checkpoint_path=CHECKPOINT.relative_to(v3.ROOT).as_posix(), checkpoint_sha256=v3.old.digest(CHECKPOINT),
        eligible_past_tree_row_uses=completed * record['fit_rows'])
    v3.old.write_json(REPORT, record)


def fit(model, train, record):
    completed = saved_round = record['completed_rounds']
    while completed < 800:
        if baseline.experiment.stopped():
            if completed > saved_round:
                checkpoint(model, train, record, completed)
            return False
        if not record['tree_component_started']:
            record.update(stage='standalone_fit_started', tree_component_started=True, actual_research_candidate_fits=1)
            v3.old.write_json(REPORT, record)
        started = time.perf_counter()
        model.update(train, iteration=completed)
        record['round_training_seconds'].append(time.perf_counter() - started)
        completed += 1
        if completed == 1 or completed % 20 == 0:
            checkpoint(model, train, record, completed)
            saved_round = completed
            print(json.dumps(record['checkpoints'][-1]), flush=True)
    return not baseline.experiment.stopped()


def run():
    if baseline.experiment.stopped():
        return
    started = time.monotonic()
    plan = protocol.specification()
    if REPORT.exists() and v3.read(REPORT)['stage'] == TERMINAL:
        verify_completed(v3.read(REPORT))
        print(json.dumps({'stage': TERMINAL, 'completed_candidate_not_repeated': True})); return
    _, nf, af, yf, tf, nd, ad, yd, td, controls, original, processor = source.load_data()
    prior, sig = v3.read(previous.REPORT), signature(original)
    record = v3.read(REPORT) if REPORT.exists() else {
        'stage': 'prepared_standalone', 'signature': sig, 'parameters': dict(plan['parameters']),
        'completed_rounds': 0, 'checkpoints': [], 'round_training_seconds': [],
        'fit_rows': len(yf), 'fit_positives': int(yf.sum()), 'fit_sample_rate': 1.,
        'development_rows': len(yd), 'development_positives': int(yd.sum()),
        'actual_research_candidate_fits': 0, 'new_base_normal_scalar_scaler_fits': 0,
        'tree_component_started': False, 'runtime_model_changed': False,
        'independent_validation': False, 'operational_release_ready': False,
        **{key: prior[key] for part in ('processor', 'amount_scale', 'relative_arrays')
           for key in (part + '_path', part + '_sha256')}}
    v3.old.verify_resume(sig, record)
    if record['parameters'] != plan['parameters'] or len(yf) != 307971 or int(yf.sum()) != 609:
        raise ValueError('Exact unchanged all-past inputs and declared parameters required')
    past, development = sampling.load_amounts(prior)
    saved = source.load_processor(v3.ROOT / record['processor_path'], record['processor_sha256'])
    if not baseline.context.same_preprocessor(processor, saved):
        raise ValueError('Past processor changed')
    scales = previous.adapter.load_scale(v3.ROOT / record['amount_scale_path'], record['amount_scale_sha256'])
    if scales['fit_values_sha256'].item() != v3.array_digest(past):
        raise ValueError('Reused scaler past inputs differ')
    selection = adapter.manifest(saved, record['processor_sha256'], record['amount_scale_sha256'])
    FOLDER.mkdir(parents=True, exist_ok=True)
    if 'selection_sha256' not in record:
        if SELECTION.exists():
            raise ValueError('Unrecorded selection exists; preserve for review')
        v3.old.write_json(SELECTION, selection)
        record.update(selection_path=SELECTION.relative_to(v3.ROOT).as_posix(), selection_sha256=v3.old.digest(SELECTION))
        v3.old.write_json(REPORT, record)
    verify_parts(record)
    if v3.read(SELECTION) != selection:
        raise ValueError('Stored independent selection differs')
    weights = baseline.linear.past_weights(yf, tf).astype(np.float32)
    def matrix(n, a, amount, labels=None, weight=None):
        return adapter.prepare(n, a, amount, saved, selection, scales,
            processor_sha=record['processor_sha256'], scale_sha=record['amount_scale_sha256'],
            labels=labels, weights=weight)
    train, fu, fs = matrix(nf, af, past, yf, weights)
    if 'matrix_signature' in record and record['matrix_signature'] != fs:
        raise ValueError('Full independent input/weight/label/margin hashes differ')
    record.update(matrix_signature=fs, fit_unknown_categories=fu, tree_encoded_features=129,
        fit_positive_types={kind.decode(): int(((tf == kind) & (yf == 1)).sum()) for kind in np.unique(tf[yf == 1])})
    completed = record['completed_rounds']
    if type(completed) is not int or not 0 <= completed <= 800 or len(record['round_training_seconds']) != completed:
        raise ValueError('Invalid independent checkpoint coverage')
    def restore(path, sha, rounds):
        return adapter.restore(path, sha, sig, saved, record['processor_sha256'], selection,
            record['selection_sha256'], scales, record['amount_scale_sha256'], rounds)
    if completed:
        model = restore(CHECKPOINT, record['checkpoint_sha256'], completed)
    else:
        if any(path.exists() for path in (CHECKPOINT, ARTIFACT, SCORES, PAST_SCORES)):
            raise ValueError('Unrecorded independent outputs exist; preserve for review')
        model = xgb.Booster(dict(plan['parameters']), cache=[train])
        if (not np.array_equal(model.predict(train, output_margin=True), np.zeros(len(yf), np.float32))
                or not np.array_equal(model.predict(train), np.full(len(yf), .5, np.float32))):
            raise ValueError('Native initial global margin must be zero without per-row offset')
        record['native_initial_margin_zero_full_past'] = True
        v3.old.write_json(REPORT, record)
    if not fit(model, train, record):
        return
    dev, du, ds = matrix(nd, ad, development)
    scores, dn = adapter.scores(model, dev)
    fit_scores, fn = adapter.scores(model, train)
    for part, path, action in (
            ('score', SCORES, lambda: v3.old.save_scores(SCORES, scores)),
            ('past_score', PAST_SCORES, lambda: v3.old.save_scores(PAST_SCORES, fit_scores)),
            ('artifact', ARTIFACT, lambda: source.save_model(model, ARTIFACT))):
        if part + '_sha256' not in record:
            if path.exists():
                raise ValueError('Unrecorded independent final output exists')
            action()
            record.update({part + '_path': path.relative_to(v3.ROOT).as_posix(), part + '_sha256': v3.old.digest(path)})
            v3.old.write_json(REPORT, record)
    verify_parts(record)
    if not np.array_equal(scores, np.load(SCORES, allow_pickle=False)) or not np.array_equal(fit_scores, np.load(PAST_SCORES, allow_pickle=False)):
        raise ValueError('Entire independent saved scores differ')
    for part in ('checkpoint', 'artifact'):
        loaded = restore(v3.ROOT / record[part + '_path'], record[part + '_sha256'], 800)
        if not np.array_equal(loaded.predict(dev), scores) or not np.array_equal(loaded.predict(train), fit_scores):
            raise ValueError('Full checkpoint/artifact scores are not bit exact')
    record.update(**summarize(yf, tf, fit_scores, yd, td, scores, controls, plan['targets']),
        stage=TERMINAL, numeric_training=fn, numeric_development=dn,
        development_unknown_categories=du, development_matrix_signature=ds,
        full_saved_outputs_exact=True, tree_component_completed=True,
        training_seconds=float(sum(record['round_training_seconds'])), seconds=round(time.monotonic() - started, 3))
    v3.old.write_json(REPORT, record)
    print(json.dumps({key: record[key] for key in ('stage', 'ap', 'policy', 'diagnostic',
        'night_common_threshold_optimistic_bound', 'first_fold_target_existence', 'seconds')}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
