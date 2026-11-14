"""One scalar fit and a support-gated bounded context fit, with separate numerics."""
import json
import time

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from threadpoolctl import threadpool_limits
import scipy
import xgboost as xgb

import bank_peer_fusion_calibrated_protocol as protocol
import audit_bank_peer_fusion_offset_mechanism as mechanism
import verify_bank_peer_fusion_mlp as support
import verify_bank_peer_fusion_failure as direct

source, v3 = protocol.source, protocol.v3
baseline = source.baseline
REPORT = v3.ROOT / 'reports/bank_peer_fusion_context-xgb-calibrated50_2022Q1.json'
FOLDER = v3.ROOT / 'models/bank_window_candidates/peer-fusion/context-xgb-calibrated50/2022Q1'
SCALAR, PROCESSOR, CHECKPOINT, ARTIFACT = (FOLDER / name for name in
                                        ('scalar.json', 'preprocessor.npz', 'checkpoint.ubj', 'model.ubj'))
SCORES = v3.ROOT / 'data/.bank-peer-fusion-cache/context-xgb-calibrated50-2022Q1.npy'
TERMINAL = {'completed_calibrated_first_fold', 'blocked_calibrated_past_support'}


def scalar_fit(margin, labels, weights):
    if (not isinstance(margin, np.ndarray) or margin.dtype != np.float32 or margin.ndim != 1
            or not len(margin) or not np.isfinite(margin).all()
            or labels.shape != margin.shape or set(np.unique(labels)) != {0, 1}
            or weights.shape != margin.shape or weights.dtype != np.float32
            or not np.isfinite(weights).all() or (weights <= 0).any()):
        raise ValueError('Finite aligned past margins, both classes and native positive weights required')
    raw, y, w = margin.astype(np.float64), labels.astype(np.float64), weights.astype(np.float64)
    total = float(w.sum())
    def gradient(b):
        return float(np.dot(w, expit(raw + b) - y) / total)
    low, high = protocol.SOLVER['bracket']
    g_low, g_high = gradient(low), gradient(high)
    if not g_low < 0 < g_high:
        raise ValueError('No unique scalar root in fixed bracket; never expand')
    settings = {key: protocol.SOLVER[key] for key in ('xtol', 'rtol', 'maxiter')}
    b, result = brentq(gradient, low, high, full_output=True, disp=True, **settings)
    p = expit(raw + b)
    hessian = float(np.dot(w, p * (1 - p)) / total)
    residual = gradient(b)
    def loss(value):
        z = raw + value
        return float(np.dot(w, np.logaddexp(0., z) - y * z) / total)
    before, after = loss(0.), loss(b)
    if (not result.converged or not np.isfinite(b) or not low <= b <= high
            or not hessian > 0 or abs(residual) > protocol.SOLVER['normalized_gradient_tolerance']
            or after > before + 1e-12):
        raise ValueError('Scalar convex-root checks failed')
    return {'b': float(b), 'solver': dict(protocol.SOLVER), 'converged': True,
            'iterations': result.iterations, 'function_calls': result.function_calls,
            'bracket_gradient': [g_low, g_high], 'normalized_gradient': residual,
            'normalized_hessian': hessian, 'weighted_logloss_before': before,
            'weighted_logloss_after': after, 'fit_rows': len(y), 'fit_positives': int(y.sum()),
            'margin_sha256': v3.array_digest(margin), 'labels_sha256': v3.array_digest(labels),
            'native_weights_sha256': v3.array_digest(weights), 'scipy_version': scipy.__version__,
            'development_labels_used_for_fit': False}


def training_margin(raw, b):
    if (not isinstance(raw, np.ndarray) or raw.dtype != np.float32 or raw.ndim != 1
            or not len(raw) or not np.isfinite(raw).all() or not np.isfinite(b)
            or not protocol.SOLVER['bracket'][0] <= b <= protocol.SOLVER['bracket'][1]):
        raise ValueError('Explicit finite raw float32 margin and fixed-bracket scalar required')
    return (raw.astype(np.float64) + b).astype(np.float32)


def prepare(numeric, categories, processor, *, raw_margin, b, labels=None, weights=None):
    raw_matrix, unknown, encoded_sha = source.prepare(numeric, categories, processor,
        margin=raw_margin, labels=labels, weights=weights)
    calibrated = training_margin(raw_margin, b)
    # A fresh prediction cache is mandatory; never change the old raw matrix's margin.
    matrix = xgb.DMatrix(raw_matrix.get_data(), label=labels, weight=weights, base_margin=calibrated,
        feature_names=raw_matrix.feature_names, feature_types=raw_matrix.feature_types, nthread=8)
    if not np.array_equal(matrix.get_base_margin(), calibrated):
        raise ValueError('Calibrated native training margin differs')
    return matrix, unknown, encoded_sha


def past_support(matrix):
    p = mechanism.probabilities_before(None, matrix, 0)
    g, h = mechanism.derivatives(p, matrix.get_label(), matrix.get_weight())
    encoded = matrix.get_data().toarray()
    fields = {name: mechanism.column_splits(encoded[:, j], g, h)
              for j, name in enumerate(matrix.feature_names)}
    best = [item['best']['split_gain'] for item in fields.values() if item['best']]
    positive = sum(item['positive_gain_splits'] for item in fields.values())
    return {'fields': fields, 'eligible_splits': sum(item['eligible_splits'] for item in fields.values()),
            'positive_gain_splits': positive, 'maximum_split_gain': max(best) if best else None,
            'native_gradient_sum': float(g.sum(dtype=np.float64)),
            'native_hessian_sum': float(h.sum(dtype=np.float64)),
            'tree_fit_supported': positive > 0, 'not_exact_native_histogram_bins': True,
            'new_tree_models_fit_in_audit': 0}


def attrs(signature, scalar_sha, processor_sha):
    return {'calibrated_signature_sha256': source.fingerprint(signature),
            'calibrated_scalar_sha256': scalar_sha, 'calibrated_preprocessor_sha256': processor_sha,
            'calibrated_base_heads_sha256': source.fingerprint(signature['base_heads']),
            'calibrated_inference_version': '1'}


def restore(path, sha, signature, scalar_sha, processor, processor_sha, rounds):
    if v3.old.digest(path) != sha:
        raise ValueError('Calibrated checkpoint checksum differs')
    model = xgb.Booster(model_file=path)
    if any(model.attr(key) != value for key, value in attrs(signature, scalar_sha, processor_sha).items()):
        raise ValueError('Calibrated scalar/heads/processor/protocol binding differs')
    source.validate_model(model, processor, rounds)
    model.set_param(dict(source.protocol.PARAMETERS))
    return model


def compose(model, matrix, *, raw_margin, b):
    expected = training_margin(raw_margin, b)
    if expected.shape != (matrix.num_row(),) or not np.array_equal(matrix.get_base_margin(), expected):
        raise ValueError('Explicit raw/scalar/calibrated row alignment differs')
    zero = xgb.DMatrix(matrix.get_data(), base_margin=np.zeros_like(raw_margin),
        feature_names=matrix.feature_names, feature_types=matrix.feature_types, nthread=8)
    trees = model.predict(zero, output_margin=True).astype(np.float64)
    reference = mechanism.leaf_reference(model, zero)
    calibrated = raw_margin.astype(np.float64) + b
    combined = calibrated + trees
    scores = expit(combined)
    error = float(np.max(np.abs(trees - reference)))
    bound = float(np.max(np.abs(trees)))
    addition = float(np.max(np.abs((combined - calibrated) - trees)))
    if (not np.isfinite(scores).all() or not np.isfinite(trees).all()
            or bound > 1.00001 or np.max(np.abs(reference)) > 1.00001
            or error > 1e-5 or addition > 1e-5):
        raise ValueError('Separate float64 scalar/context contract failed')
    return scores, {'maximum_absolute_context': bound, 'tree_vs_leaf_sum_max_error': error,
                    'float64_addition_max_error': addition, 'scalar_separate_from_context_bound': True}


def verify_parts(record):
    parts = ['scalar', 'processor'] + (['checkpoint', 'artifact', 'score']
                                      if record['stage'] == 'completed_calibrated_first_fold' else [])
    for part in parts:
        if v3.old.digest(v3.ROOT / record[part + '_path']) != record[part + '_sha256']:
            raise ValueError('Completed calibrated output changed; no refit')


def diagnostic(labels, kinds, scores, controls, targets):
    result = baseline.experiment.peer.history.diagnostic(labels, kinds, scores, targets)
    comparison = {name: baseline.experiment.peer.history.diagnostic(labels, kinds, value, targets)
                  for name, value in controls.items()}
    def flags(value, policy):
        return value >= policy['threshold'] if policy['feasible'] else np.zeros(len(value), dtype=bool)
    actual = flags(scores, result['policy'])
    exchanges = {name: source.protocol.audit.exchanges(labels, kinds,
                 flags(value, comparison[name]['policy']), actual)[0] for name, value in controls.items()}
    parent = v3.read(v3.ROOT / 'reports/bank_peer_fusion_protocol.json')
    path = v3.ROOT / 'reports/bank_peer_fusion_support.json'
    frozen = v3.read(path)
    night = (labels == 1) & (kinds == b'7.0')
    if (v3.old.digest(path) != parent['support_audit_sha256']
            or len(labels) != frozen['first_fold_rows'] or int(labels.sum()) != frozen['first_fold_positives']
            or int(night.sum()) != 23 or any(u['fold']['observed_type7_positives'] for u in parent['development_folds'][1:])):
        raise ValueError('Frozen first-fold-only night support differs')
    bound = support.cohort_bound(labels, night, scores, frozen['fp_budget_global_optimistic'],
                                 frozen['required_night_detected'])
    direct.verify_night_bound(labels, scores, night, bound)
    return {**result, 'controls': comparison, 'same_fold_changes': exchanges,
            'night_common_threshold_optimistic_bound': bound,
            'later_fit_expansion_blocked_by_night_bound': bound['cannot_reach_required_even_with_all_other_folds_perfect'],
            'common_policy_selected': False, 'four_goals_verified': False}


def run():
    if baseline.experiment.stopped():
        return
    started = time.monotonic()
    plan = protocol.specification()
    _, nf, af, yf, tf, nd, ad, yd, td, controls, original_signature, processor = source.load_data()
    signature = {'protocol_sha256': v3.old.digest(protocol.OUTPUT),
                 'source_signature': original_signature, 'base_heads': original_signature['base_heads'],
                 'code_sha256': v3.old.digest(__file__), 'xgboost_version': xgb.__version__,
                 'scipy_version': scipy.__version__}
    record = v3.read(REPORT) if REPORT.exists() else {
        'stage': 'prepared_calibrated', 'signature': signature, 'completed_rounds': 0,
        'fit_rows': len(yf), 'fit_positives': int(yf.sum()), 'fit_sample_rate': 1.,
        'development_rows': len(yd), 'development_positives': int(yd.sum()),
        'parameters': dict(plan['parameters']), 'round_loss': [], 'actual_research_candidate_fits': 0,
        'scalar_component_completed': False, 'tree_component_started': False,
        'runtime_model_changed': False, 'independent_validation': False, 'operational_release_ready': False}
    v3.old.verify_resume(signature, record)
    if record['stage'] in TERMINAL:
        verify_parts(record)
        print(json.dumps({'stage': record['stage'], 'completed_candidate_not_repeated': True}), flush=True)
        return
    FOLDER.mkdir(parents=True, exist_ok=True)
    if 'processor_sha256' not in record:
        if any(path.exists() for path in (SCALAR, PROCESSOR, CHECKPOINT, ARTIFACT, SCORES)):
            raise ValueError('Unrecorded calibrated outputs exist; preserve for review')
        temporary = PROCESSOR.with_name('preprocessor.tmp.npz')
        np.savez(temporary, **source.export_processor(processor))
        temporary.replace(PROCESSOR)
        record.update(processor_path=PROCESSOR.relative_to(v3.ROOT).as_posix(), processor_sha256=v3.old.digest(PROCESSOR))
        v3.old.write_json(REPORT, record)
    elif not baseline.context.same_preprocessor(processor, source.load_processor(PROCESSOR, record['processor_sha256'])):
        raise ValueError('Calibrated past-only processor differs')
    mf, md = nf[:, 0].astype(np.float32), nd[:, 0].astype(np.float32)
    weights = baseline.linear.past_weights(yf, tf)
    native_weights = weights.astype(np.float32)
    scalar_signature = {'protocol_sha256': signature['protocol_sha256'],
                        'margin_sha256': v3.array_digest(mf), 'labels_sha256': v3.array_digest(yf),
                        'types_sha256': v3.array_digest(tf), 'native_weights_sha256': v3.array_digest(native_weights)}
    if 'scalar_sha256' not in record:
        if SCALAR.exists():
            raise ValueError('Unrecorded scalar fit exists; preserve for review')
        if baseline.experiment.stopped():
            return
        record.update(stage='scalar_fit_started', actual_research_candidate_fits=1)
        v3.old.write_json(REPORT, record)
        scalar = {**scalar_fit(mf, yf, native_weights), 'signature': scalar_signature}
        v3.old.write_json(SCALAR, scalar)
        record.update(stage='scalar_fit_completed', scalar_component_completed=True,
                      scalar_path=SCALAR.relative_to(v3.ROOT).as_posix(), scalar_sha256=v3.old.digest(SCALAR))
        v3.old.write_json(REPORT, record)
    else:
        if v3.old.digest(SCALAR) != record['scalar_sha256']:
            raise ValueError('Saved scalar differs; no recalibration')
        scalar = v3.read(SCALAR)
        if scalar['signature'] != scalar_signature:
            raise ValueError('Scalar source rows/weights/protocol differ')
    b = scalar['b']
    train, fu, fs = prepare(nf, af, processor, raw_margin=mf, b=b, labels=yf, weights=weights)
    matrix_signature = {'fit_encoded_sha256': fs, 'raw_fit_margin_sha256': v3.array_digest(mf),
                        'native_fit_margin_sha256': v3.array_digest(train.get_base_margin()),
                        'native_weights_sha256': v3.array_digest(train.get_weight()),
                        'labels_sha256': v3.array_digest(train.get_label())}
    if 'matrix_signature' in record and record['matrix_signature'] != matrix_signature:
        raise ValueError('Calibrated training rows/features/weights/margins differ')
    record.update(matrix_signature=matrix_signature, fit_unknown_categories=fu, encoded_features=123,
                  fit_positive_types={t.decode(): int(((tf == t) & (yf == 1)).sum()) for t in np.unique(tf[yf == 1])})
    if 'past_support' not in record:
        if baseline.experiment.stopped():
            return
        record['past_support'] = past_support(train)
        record['stage'] = 'past_support_completed'
        v3.old.write_json(REPORT, record)
        print(json.dumps({'b': b, 'positive_past_splits': record['past_support']['positive_gain_splits'],
                          'maximum_past_split_gain': record['past_support']['maximum_split_gain']}), flush=True)
    if not record['past_support']['tree_fit_supported']:
        record.update(stage='blocked_calibrated_past_support', tree_component_started=False,
                      seconds=round(time.monotonic() - started, 3))
        v3.old.write_json(REPORT, record)
        return
    completed = record['completed_rounds']
    if type(completed) is not int or not 0 <= completed <= 50 or len(record['round_loss']) != completed:
        raise ValueError('Invalid calibrated completed-round checkpoint')
    if completed:
        model = restore(CHECKPOINT, record['checkpoint_sha256'], signature, record['scalar_sha256'],
                        processor, record['processor_sha256'], completed)
    else:
        if CHECKPOINT.exists():
            raise ValueError('Unrecorded calibrated checkpoint exists; preserve for review')
        model = None
    while completed < 50:
        if baseline.experiment.stopped():
            return
        losses = {}
        model = xgb.train(dict(plan['parameters']), train, num_boost_round=1, xgb_model=model,
                          evals=[(train, 'past_fit')], evals_result=losses, verbose_eval=False)
        completed += 1
        proof = source.validate_model(model, processor, completed)
        model.set_attr(**attrs(signature, record['scalar_sha256'], record['processor_sha256']))
        source.save_model(model, CHECKPOINT)
        record['round_loss'].append(float(losses['past_fit']['logloss'][-1]))
        record.update(stage='checkpointed_calibrated', completed_rounds=completed,
                      tree_component_started=True, tree_bound=proof,
                      checkpoint_path=CHECKPOINT.relative_to(v3.ROOT).as_posix(), checkpoint_sha256=v3.old.digest(CHECKPOINT),
                      eligible_past_tree_row_uses=completed * len(yf))
        v3.old.write_json(REPORT, record)
        if completed == 1 or completed % 10 == 0:
            print(json.dumps({'round': completed, 'past_weighted_logloss': record['round_loss'][-1],
                              'leaves': proof['leaves']}), flush=True)
    if baseline.experiment.stopped():
        return
    dev, du, ds = prepare(nd, ad, processor, raw_margin=md, b=b)
    scores, dev_numeric = compose(model, dev, raw_margin=md, b=b)
    train_scores, train_numeric = compose(model, train, raw_margin=mf, b=b)
    for part, path, save in [('score', SCORES, lambda: v3.old.save_scores(SCORES, scores)),
                             ('artifact', ARTIFACT, lambda: source.save_model(model, ARTIFACT))]:
        if part + '_sha256' not in record:
            if path.exists():
                raise ValueError('Unrecorded final calibrated output exists; preserve for review')
            save()
            record.update({part + '_path': path.relative_to(v3.ROOT).as_posix(), part + '_sha256': v3.old.digest(path)})
            v3.old.write_json(REPORT, record)
        elif v3.old.digest(path) != record[part + '_sha256']:
            raise ValueError('Recorded calibrated final output differs')
    if not np.array_equal(scores, np.load(SCORES, allow_pickle=False)):
        raise ValueError('Full saved calibrated scores differ')
    saved_processor = source.load_processor(PROCESSOR, record['processor_sha256'])
    saved_dev, su, ss = prepare(nd, ad, saved_processor, raw_margin=md, b=b)
    if su != du or ss != ds:
        raise ValueError('Calibrated full processor reload differs')
    for path, sha in ((CHECKPOINT, record['checkpoint_sha256']), (ARTIFACT, record['artifact_sha256'])):
        replay = restore(path, sha, signature, record['scalar_sha256'], saved_processor, record['processor_sha256'], 50)
        if not np.array_equal(scores, compose(replay, saved_dev, raw_margin=md, b=b)[0]):
            raise ValueError('Full checkpoint/artifact/processor calibrated scores differ')
    from sklearn.metrics import average_precision_score
    record.update(**diagnostic(yd, td, scores, controls, plan['targets']),
                  stage='completed_calibrated_first_fold', numeric_development=dev_numeric,
                  numeric_training=train_numeric, development_unknown_categories=du,
                  development_encoded_sha256=ds, full_checkpoint_artifact_processor_scores_exact=True,
                  training_in_sample_ap=float(average_precision_score(yf, train_scores)),
                  scalar_b=b, tree_component_completed=True, seconds=round(time.monotonic() - started, 3))
    v3.old.write_json(REPORT, record)
    print(json.dumps({k: record[k] for k in ('stage', 'scalar_b', 'tree_bound', 'ap', 'policy',
                     'diagnostic', 'night_common_threshold_optimistic_bound', 'seconds')}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
