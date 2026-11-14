"""One support-gated122 context ablation, retaining the saved base margin and scalar."""
import json
import time
import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import xgboost as xgb

import bank_peer_fusion_context_only_execution_protocol as protocol
import bank_peer_fusion_context_only_adapter as adapter
import audit_bank_peer_fusion_calibrated as audit
import verify_bank_peer_fusion_calibrated_audit as direct

old, source, v3 = adapter.old, adapter.source, adapter.v3
baseline = old.baseline
REPORT = v3.ROOT / 'reports/bank_peer_fusion_context-xgb-no-base-split50_2022Q1.json'
FOLDER = v3.ROOT / 'models/bank_window_candidates/peer-fusion/context-xgb-no-base-split50/2022Q1'
SELECTION, CHECKPOINT, ARTIFACT = (FOLDER / n for n in ('selection.json', 'checkpoint.ubj', 'model.ubj'))
SCORES = v3.ROOT / 'data/.bank-peer-fusion-cache/context-xgb-no-base-split50-2022Q1.npy'
TERMINAL = {'completed_context_only_first_fold', 'blocked_context_only_past_support'}


def signature(original):
    return {'protocol_sha256': v3.old.digest(protocol.OUTPUT), 'source_signature': original,
        'base_heads': original['base_heads'], 'runner_code_sha256': v3.old.digest(__file__),
        'adapter_code_sha256': v3.old.digest(adapter.__file__), 'xgboost_version': xgb.__version__}


def verify_parts(record):
    parts = ['scalar', 'processor', 'selection']
    if record['stage'] == 'completed_context_only_first_fold':
        parts += ['checkpoint', 'artifact', 'score']
    for part in parts:
        if v3.old.digest(v3.ROOT / record[part + '_path']) != record[part + '_sha256']:
            raise ValueError('Saved context-only part changed; no refit: ' + part)


def source_scalar(record, mf, yf, tf, weights):
    scalar = v3.read(v3.ROOT / record['scalar_path'])
    original = v3.read(old.REPORT)
    expected = {'protocol_sha256': v3.old.digest(old.protocol.OUTPUT),
        'margin_sha256': v3.array_digest(mf), 'labels_sha256': v3.array_digest(yf),
        'types_sha256': v3.array_digest(tf), 'native_weights_sha256': v3.array_digest(weights)}
    if (record['scalar_sha256'] != original['scalar_sha256']
            or v3.old.digest(v3.ROOT / record['scalar_path']) != record['scalar_sha256']
            or scalar['signature'] != expected or scalar['b'] != original['scalar_b']):
        raise ValueError('Exact original frozen scalar/past-source binding required; never refit b')
    return scalar['b']


def summarize(yf, tf, train_scores, train_delta, yd, td, scores, dev_delta, mf, md, b, weights, controls, targets):
    old_scores = np.load(old.SCORES, allow_pickle=False)
    controls = {**controls, 'scalar_only': expit(md.astype(np.float64) + b),
                'full_context123': old_scores}
    result = old.diagnostic(yd, td, scores, controls, targets)
    _, _, fit_analysis = audit.population(yf, tf, mf, b, train_delta,
        np.asarray(expit(mf.astype(np.float64))), targets, weights=weights)
    stage_scores, _, dev_analysis = audit.population(yd, td, md, b, dev_delta,
        controls['history142'], targets)
    stage_scores['previous_full_context123'] = old_scores
    goals = {}
    for name, value in stage_scores.items():
        checked, eligible = direct.direct_goal(yd, td, value, targets)
        goals[name] = {'distinct_thresholds_checked': checked, 'eligible_thresholds': eligible}
    return {**result, 'score_analysis_training': fit_analysis,
        'training_original_probability_not_available_margin_proxy': True,
        'score_analysis_development': dev_analysis, 'first_fold_target_existence': goals,
        'training_in_sample_ap': float(average_precision_score(yf, train_scores))}


def run():
    if baseline.experiment.stopped():
        return
    started = time.monotonic()
    plan = protocol.specification()
    _, nf, af, yf, tf, nd, ad, yd, td, controls, original, processor = source.load_data()
    sig = signature(original)
    prior = v3.read(old.REPORT)
    record = v3.read(REPORT) if REPORT.exists() else {
        'stage': 'prepared_context_only', 'signature': sig, 'completed_rounds': 0,
        'fit_rows': len(yf), 'fit_positives': int(yf.sum()), 'fit_sample_rate': 1.,
        'development_rows': len(yd), 'development_positives': int(yd.sum()),
        'round_loss': [], 'actual_research_candidate_fits': 0, 'scalar_component_fits': 0,
        'tree_component_started': False, 'parameters': dict(plan['parameters']),
        'scalar_path': prior['scalar_path'], 'scalar_sha256': prior['scalar_sha256'],
        'processor_path': prior['processor_path'], 'processor_sha256': prior['processor_sha256'],
        'runtime_model_changed': False, 'independent_validation': False, 'operational_release_ready': False}
    v3.old.verify_resume(sig, record)
    if record['stage'] in TERMINAL:
        verify_parts(record)
        print(json.dumps({'stage': record['stage'], 'completed_candidate_not_repeated': True}), flush=True)
        return
    saved = source.load_processor(v3.ROOT / record['processor_path'], record['processor_sha256'])
    if not baseline.context.same_preprocessor(processor, saved):
        raise ValueError('Original past-only processor must remain exact')
    selection = adapter.manifest(saved, record['processor_sha256'])
    FOLDER.mkdir(parents=True, exist_ok=True)
    if 'selection_sha256' not in record:
        if any(p.exists() for p in (SELECTION, CHECKPOINT, ARTIFACT, SCORES)):
            raise ValueError('Unrecorded context-only output exists; preserve for review')
        v3.old.write_json(SELECTION, selection)
        record.update(selection_path=SELECTION.relative_to(v3.ROOT).as_posix(),
                      selection_sha256=v3.old.digest(SELECTION))
        v3.old.write_json(REPORT, record)
    elif v3.old.digest(SELECTION) != record['selection_sha256'] or v3.read(SELECTION) != selection:
        raise ValueError('Saved column selection changed')
    mf, md = nf[:, 0].astype(np.float32), nd[:, 0].astype(np.float32)
    weights = baseline.linear.past_weights(yf, tf).astype(np.float32)
    b = source_scalar(record, mf, yf, tf, weights)
    train, fu, fs = adapter.prepare(nf, af, saved, selection, processor_sha=record['processor_sha256'],
        raw_margin=mf, b=b, labels=yf, weights=weights)
    matrix_sig = {**fs, 'raw_fit_margin_sha256': v3.array_digest(mf),
        'native_fit_margin_sha256': v3.array_digest(train.get_base_margin()),
        'native_weights_sha256': v3.array_digest(train.get_weight()),
        'labels_sha256': v3.array_digest(train.get_label())}
    old_matrix = {('full_encoded_sha256' if k == 'fit_encoded_sha256' else k): value
                  for k, value in prior['matrix_signature'].items()}
    if any(matrix_sig[k] != value for k, value in old_matrix.items()):
        raise ValueError('Original full123 inputs/native margin/weights/labels differ')
    if 'matrix_signature' in record and record['matrix_signature'] != matrix_sig:
        raise ValueError('Selected122 training source changed')
    record.update(matrix_signature=matrix_sig, fit_unknown_categories=fu,
        original_encoded_features=123, tree_encoded_features=122, scalar_b=b,
        fit_positive_types={t.decode(): int(((tf == t) & (yf == 1)).sum()) for t in np.unique(tf[yf == 1])})
    if 'past_support' not in record:
        if baseline.experiment.stopped():
            return
        record['past_support'] = old.past_support(train)
        expected_fields = {name: prior['past_support']['fields'][name] for name in train.feature_names}
        if record['past_support']['fields'] != expected_fields:
            raise ValueError('Same frozen native past split support differs')
        record['stage'] = 'context_only_support_completed'
        v3.old.write_json(REPORT, record)
        print(json.dumps({'non_score_positive_past_splits': record['past_support']['positive_gain_splits'],
                          'b_reused_without_refit': b}), flush=True)
    if not record['past_support']['tree_fit_supported']:
        record.update(stage='blocked_context_only_past_support', seconds=round(time.monotonic() - started, 3))
        v3.old.write_json(REPORT, record)
        return
    completed = record['completed_rounds']
    if type(completed) is not int or not 0 <= completed <= 50 or len(record['round_loss']) != completed:
        raise ValueError('Invalid context-only round/checkpoint coverage')
    if completed:
        model = adapter.restore(CHECKPOINT, record['checkpoint_sha256'], sig, record['scalar_sha256'],
            saved, record['processor_sha256'], selection, record['selection_sha256'], completed)
    else:
        if CHECKPOINT.exists():
            raise ValueError('Unrecorded context-only checkpoint; preserve for review')
        model = None
    while completed < 50:
        if baseline.experiment.stopped():
            return
        if not record['tree_component_started']:
            record.update(stage='context_only_fit_started', tree_component_started=True,
                          actual_research_candidate_fits=1)
            v3.old.write_json(REPORT, record)
        losses = {}
        model = xgb.train(dict(plan['parameters']), train, num_boost_round=1, xgb_model=model,
                          evals=[(train, 'past_fit')], evals_result=losses, verbose_eval=False)
        completed += 1
        proof = adapter.validate_model(model, selection, completed)
        model.set_attr(**adapter.attrs(sig, record['scalar_sha256'], record['processor_sha256'], record['selection_sha256']))
        source.save_model(model, CHECKPOINT)
        record['round_loss'].append(float(losses['past_fit']['logloss'][-1]))
        record.update(stage='checkpointed_context_only', completed_rounds=completed, tree_bound=proof,
            checkpoint_path=CHECKPOINT.relative_to(v3.ROOT).as_posix(), checkpoint_sha256=v3.old.digest(CHECKPOINT),
            eligible_past_tree_row_uses=completed * len(yf))
        v3.old.write_json(REPORT, record)
        if completed == 1 or completed % 10 == 0:
            print(json.dumps({'round': completed, 'past_weighted_logloss': record['round_loss'][-1],
                              'leaves': proof['leaves']}), flush=True)
    if baseline.experiment.stopped():
        return
    dev, du, ds = adapter.prepare(nd, ad, saved, selection, processor_sha=record['processor_sha256'], raw_margin=md, b=b)
    scores, dev_numeric = adapter.compose(model, dev, raw_margin=md, b=b)
    train_scores, train_numeric = adapter.compose(model, train, raw_margin=mf, b=b)
    for part, path, save in [('score', SCORES, lambda: v3.old.save_scores(SCORES, scores)),
                             ('artifact', ARTIFACT, lambda: source.save_model(model, ARTIFACT))]:
        if part + '_sha256' not in record:
            if path.exists():
                raise ValueError('Unrecorded final context-only output; preserve for review')
            save()
            record.update({part + '_path': path.relative_to(v3.ROOT).as_posix(), part + '_sha256': v3.old.digest(path)})
            v3.old.write_json(REPORT, record)
        elif v3.old.digest(path) != record[part + '_sha256']:
            raise ValueError('Recorded final context-only output changed')
    if not np.array_equal(scores, np.load(SCORES, allow_pickle=False)):
        raise ValueError('Full saved context-only scores differ')
    reloaded_processor = source.load_processor(v3.ROOT / record['processor_path'], record['processor_sha256'])
    replay_selection = v3.read(SELECTION)
    replay_dev, ru, rs = adapter.prepare(nd, ad, reloaded_processor, replay_selection,
        processor_sha=record['processor_sha256'], raw_margin=md, b=b)
    if ru != du or rs != ds:
        raise ValueError('Full processor/selection reload differs')
    for path, sha in ((CHECKPOINT, record['checkpoint_sha256']), (ARTIFACT, record['artifact_sha256'])):
        restored = adapter.restore(path, sha, sig, record['scalar_sha256'], reloaded_processor,
            record['processor_sha256'], replay_selection, record['selection_sha256'], 50)
        if not np.array_equal(scores, adapter.compose(restored, replay_dev, raw_margin=md, b=b)[0]):
            raise ValueError('Full checkpoint/artifact/processor/selection scores differ')
    zero_train = xgb.DMatrix(train.get_data(), base_margin=np.zeros_like(mf),
        feature_names=train.feature_names, feature_types=train.feature_types, nthread=8)
    zero_dev = xgb.DMatrix(dev.get_data(), base_margin=np.zeros_like(md),
        feature_names=dev.feature_names, feature_types=dev.feature_types, nthread=8)
    result = summarize(yf, tf, train_scores, model.predict(zero_train, output_margin=True).astype(np.float64),
        yd, td, scores, model.predict(zero_dev, output_margin=True).astype(np.float64), mf, md, b, weights, controls, plan['targets'])
    record.update(**result, stage='completed_context_only_first_fold', numeric_training=train_numeric,
        numeric_development=dev_numeric, development_unknown_categories=du,
        development_matrix_signature=ds, full_checkpoint_artifact_processor_selection_scores_exact=True,
        tree_component_completed=True, seconds=round(time.monotonic() - started, 3))
    v3.old.write_json(REPORT, record)
    print(json.dumps({k: record[k] for k in ('stage', 'tree_bound', 'ap', 'policy', 'diagnostic',
        'night_common_threshold_optimistic_bound', 'first_fold_target_existence', 'seconds')}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
