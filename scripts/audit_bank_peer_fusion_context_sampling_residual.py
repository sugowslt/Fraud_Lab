"""Trace saved sampling losses and native prefixes, never train or select a policy."""
import json
import math
import sqlite3
import time
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
import xgboost as xgb
import bank_peer_fusion_context_sampling_residual_protocol as protocol
import audit_bank_peer_fusion_relative_amount_residual as paired
import verify_bank_peer_fusion_relative_amount as encoding

candidate, v3 = protocol.candidate, protocol.v3
REPORT = v3.ROOT / 'reports/bank_peer_fusion_context_sampling_residual_audit.json'
ARRAYS = v3.ROOT / 'data/.bank-peer-fusion-cache/context128-node-half-residual-cases.npz'
previous = paired.previous
diagnostic = candidate.baseline.experiment.peer.history.diagnostic
direct_goal = candidate.previous.original.direct.direct_goal


def transitions_and_cases(y, kinds, scores, metrics, night_cut):
    flags = {name: previous.flags(value, metrics[name]) for name, value in scores.items()}
    stages = [flags['context128'], scores['node_half128'] >= metrics['context128']['policy']['threshold'], flags['node_half128']]
    code = stages[0].astype(np.uint8) * 4 + stages[1].astype(np.uint8) * 2 + stages[2].astype(np.uint8)
    masks = {'all_positive': y == 1, 'false_negative': (y == 1) & ~stages[2],
        'false_positive': (y == 0) & stages[2], 'night_cut_normal': (y == 0) & (scores['node_half128'] >= night_cut)}
    for name in ('context128', 'context122', 'history142'):
        masks.update({name + '_' + key: value for key, value in previous.exchange_masks(y, flags[name], stages[2]).items()})
    for name, before, after in (('score_only', stages[0], stages[1]), ('threshold_only', stages[1], stages[2])):
        masks.update({name + '_' + key: value for key, value in previous.exchange_masks(y, before, after).items()})
    return np.flatnonzero(np.logical_or.reduce(list(masks.values()))), masks, flags, code


def envelope(y, kinds, raw, b, targets):
    if y.shape != raw.shape or kinds.shape != y.shape or not np.isin(y, [0, 1]).all() or not np.isfinite(raw).all():
        raise ValueError('Aligned binary-label/finite-margin bound population required')
    center = raw.astype(np.float64) + b
    lower, upper = expit(center - 1.), expit(center + 1.)
    oracle = np.where(y == 1, upper, lower)
    curve = previous.summaries.ranked.ScoreCurve(y, oracle)
    recall = curve.tp / int(y.sum())
    precision = curve.tp / curve.alerts
    valid = (recall >= targets['recall']) & (curve.alerts / len(y) <= targets['maximum_alert_rate'])
    by_type = {}
    for kind in np.unique(kinds[y == 1]):
        mask = (y == 1) & (kinds == kind)
        hits = np.cumsum(mask[curve.order])[curve.ends]
        required = math.ceil(int(mask.sum()) * targets['each_observed_type_recall'])
        valid &= hits >= required
        positive = np.sort(oracle[mask])[::-1]
        cut = float(positive[required - 1])
        by_type[kind.decode()] = {'positives': int(mask.sum()), 'required': required,
            'minimum_normal_fp_in_optimistic_envelope_for_type_target': int(((y == 0) & (oracle >= cut)).sum()),
            'positives_including_all_exact_ties': int((mask & (oracle >= cut)).sum())}
    checked, eligible = direct_goal(y, kinds, oracle, targets)
    max_precision = float(precision[valid].max()) if valid.any() else None
    result = {'label_informed_mathematical_optimistic_bound_not_model': True,
        'bound_absolute_context': 1., 'raw_margin_b_center_sha256': v3.array_digest(center),
        'oracle_score_sha256': v3.array_digest(oracle), 'distinct_thresholds_checked': checked,
        'optimistic_thresholds_meeting_all_four_goals': eligible,
        'maximum_precision_while_recall_type_and_alert_goals_met': max_precision,
        'all_goals_mathematically_excluded_under_this_bound': eligible == 0,
        'per_type_necessary_fp': by_type, 'operational_policy_selected': False,
        'development_labels_used_for_diagnostic_only': True}
    return result, oracle


def load(plan):
    data = candidate.source.load_data()
    _, nf, af, yf, tf, nd, ad, yd, td, controls, original, processor = data
    current = v3.read(candidate.REPORT)
    old128, old122 = v3.read(candidate.previous.REPORT), v3.read(candidate.previous.original.REPORT)
    records = {'node_half128': current, 'context128': old128, 'context122': old122}
    candidate.verify_completed(current); candidate.previous.verify_completed(old128)
    candidate.previous.original.verify_parts(old122)
    for runner, record in ((candidate, current), (candidate.previous, old128), (candidate.previous.original, old122)):
        v3.old.verify_resume(runner.signature(original), record)
    saved = candidate.source.load_processor(v3.ROOT / current['processor_path'], current['processor_sha256'])
    if not candidate.baseline.context.same_preprocessor(processor, saved):
        raise ValueError('Frozen original processor changed')
    scales = candidate.previous.adapter.load_scale(v3.ROOT / current['amount_scale_path'], current['amount_scale_sha256'])
    past, development = candidate.load_amounts(current)
    selection = v3.read(v3.ROOT / current['selection_path'])
    old_selection = v3.read(candidate.previous.original.SELECTION)
    mf, md = nf[:, 0].astype(np.float32), nd[:, 0].astype(np.float32)
    weights = candidate.baseline.linear.past_weights(yf, tf).astype(np.float32)
    b = candidate.previous.original.source_scalar(current, mf, yf, tf, weights)
    train128, fu, fs = encoding.matrix(nf, af, past, saved, selection, scales, mf, b, yf, weights)
    dev128, du, ds = encoding.matrix(nd, ad, development, saved, selection, scales, md, b)
    fs.update(raw_fit_margin_sha256=v3.array_digest(mf), native_fit_margin_sha256=v3.array_digest(train128.get_base_margin()),
        native_weights_sha256=v3.array_digest(train128.get_weight()), labels_sha256=v3.array_digest(train128.get_label()))
    if (fs != current['matrix_signature'] or fs != old128['matrix_signature'] or ds != current['development_matrix_signature']
            or ds != old128['development_matrix_signature'] or fu != current['fit_unknown_categories'] or du != current['development_unknown_categories']):
        raise ValueError('Entire reused original128 input populations differ')
    train122, _, f122 = encoding.direct.matrix(nf, af, saved, old_selection, mf, b, yf, weights)
    dev122, _, d122 = encoding.direct.matrix(nd, ad, saved, old_selection, md, b)
    if d122 != old122['development_matrix_signature'] or any(f122[k] != old122['matrix_signature'][k] for k in f122):
        raise ValueError('Original122 paired populations differ')
    models = {}
    for name, adapter, selection_value in (('node_half128', candidate.adapter, selection),
            ('context128', candidate.previous.adapter, selection)):
        rec = records[name]
        models[name] = adapter.restore(v3.ROOT / rec['artifact_path'], rec['artifact_sha256'], rec['signature'],
            rec['scalar_sha256'], saved, rec['processor_sha256'], selection_value, rec['selection_sha256'], scales, rec['amount_scale_sha256'], 50)
    rec = old122
    models['context122'] = candidate.previous.original.adapter.restore(v3.ROOT / rec['artifact_path'], rec['artifact_sha256'],
        rec['signature'], rec['scalar_sha256'], saved, rec['processor_sha256'], old_selection, rec['selection_sha256'], 50)
    with np.load(paired.SOURCE_IDS, allow_pickle=False) as ids:
        source_ids = {key: ids[key].copy() for key in ids.files}
    if (set(source_ids) != {'past_oof_rowids', 'development_rowids'} or source_ids['past_oof_rowids'].shape != yf.shape
            or source_ids['development_rowids'].shape != yd.shape or any(a.dtype != np.int64 for a in source_ids.values())):
        raise ValueError('Exact signed ordered source IDs required')
    return {'data': data, 'records': records, 'models': models, 'processor': saved,
        'train': {'context122': train122, 'context128': train128, 'node_half128': train128},
        'dev': {'context122': dev122, 'context128': dev128, 'node_half128': dev128},
        'mf': mf, 'md': md, 'b': b, 'weights': weights, 'source_ids': source_ids,
        'past_amount': past, 'development_amount': development}


def prefix_outputs(model, matrix, raw, b, y, kinds, indices, targets):
    zero = xgb.DMatrix(matrix.get_data(), base_margin=np.zeros_like(raw),
        feature_names=matrix.feature_names, feature_types=matrix.feature_types, nthread=8)
    selected = np.zeros((len(indices), 51), dtype=np.float32)
    results = []
    for k in range(51):
        if candidate.baseline.experiment.stopped():
            raise InterruptedError('Stopped during no-fit native prefix audit')
        delta = np.zeros_like(raw) if k == 0 else model.predict(zero, output_margin=True, iteration_range=(0, k))
        if delta.dtype != np.float32 or delta.shape != raw.shape or np.max(np.abs(delta)) > .02 * k + 1e-5:
            raise ValueError('Every native prefix correction bound must hold')
        selected[:, k] = delta[indices]
        if k in protocol.PREFIXES:
            scores = expit(raw.astype(np.float64) + b + delta.astype(np.float64))
            metric = diagnostic(y, kinds, scores, targets)
            checked, eligible = direct_goal(y, kinds, scores, targets)
            results.append({'rounds': k, 'metrics': metric, 'distinct_thresholds_checked': checked,
                'thresholds_meeting_all_four_goals': eligible,
                'maximum_absolute_context': float(np.max(np.abs(delta))), 'model_or_policy_selected': False})
    return selected, results


def raw_cases(loaded, indices):
    _, _, _, _, _, nd, ad, yd, td, _, _, _ = loaded['data']
    old = v3.read(paired.REPORT)
    old_cases = {item['development_index']: item['source'] for item in old['cases']}
    source = old['source_mapping']
    completion = v3.read(v3.ROOT / source['peer_completion_path'])
    if (v3.old.digest(v3.ROOT / source['peer_completion_path']) != source['peer_completion_sha256']
            or completion['ordered_source_identity_sha256'] != source['full_ordered_source_identity_sha256']):
        raise ValueError('Previously verified full source order changed')
    con = sqlite3.connect(f'file:{(v3.ROOT / source["stage_path"]).as_posix()}?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    records, added = [], 0
    try:
        for i in indices:
            rowid = int(loaded['source_ids']['development_rowids'][i])
            row = con.execute('SELECT rowid,* FROM events WHERE rowid=?', (rowid,)).fetchone()
            if row is None or row['label'] != int(yd[i]) or row['anomaly_type'].encode() != td[i] or not '20220101' <= row['event_date'] <= '20220331':
                raise ValueError('Detailed original ordered row/date/label/type differs')
            item = {**dict(row), 'source_global_order_index': 92369 + len(loaded['data'][3]) + int(i), 'development_index': int(i)}
            if int(i) in old_cases:
                if item != old_cases[int(i)]:
                    raise ValueError('Previously verified detailed raw row differs')
            else:
                added += 1
            paired.legacy.core_fields(row, nd[i], ad[i], loaded['processor'])
            records.append({'development_index': int(i), 'source': item})
    finally:
        con.close()
    return records, {'previous_full_source_mapping_preserved': source,
        'full_source_rescanned': False, 'all_detailed_rows_queried_read_only': len(indices),
        'reused_previous_detailed_rows': len(indices) - added, 'new_detailed_rows': added,
        'source_ids_sha256': v3.old.digest(paired.SOURCE_IDS), 'independent_v1_v4_history_regeneration': False}


def verify_completed(record):
    if (record['protocol_sha256'] != v3.old.digest(protocol.OUTPUT)
            or record['audit_code_sha256'] != v3.old.digest(__file__)
            or record['candidate_record_sha256'] != v3.old.digest(candidate.REPORT)
            or record['case_arrays_sha256'] != v3.old.digest(ARRAYS)):
        raise ValueError('Completed sampling residual evidence changed')


def run():
    if candidate.baseline.experiment.stopped():
        return
    plan = protocol.specification()
    if REPORT.exists():
        verify_completed(v3.read(REPORT))
        print(json.dumps({'completed_audit_not_repeated': True, 'new_models_fit': 0})); return
    if ARRAYS.exists():
        raise ValueError('Unrecorded diagnostic arrays; preserve for review')
    start = time.monotonic(); loaded = load(plan)
    _, nf, af, yf, tf, nd, ad, yd, td, controls, _, _ = loaded['data']
    mf, md, b = loaded['mf'], loaded['md'], loaded['b']
    scores = {'history142': controls['history142'], 'scalar_only': expit(md.astype(np.float64) + b)}
    corrections, numeric, fit_numeric = {}, {}, {}
    for name, model in loaded['models'].items():
        scores[name], corrections[name], numeric[name] = encoding.direct.scores(model, loaded['dev'][name], md, b)
        _, _, fit_numeric[name] = encoding.direct.scores(model, loaded['train'][name], mf, b)
        rec = loaded['records'][name]
        if (not np.array_equal(scores[name], np.load(v3.ROOT / rec['score_path'], allow_pickle=False))
                or numeric[name] != rec['numeric_development'] or fit_numeric[name] != rec['numeric_training']):
            raise ValueError('Every entire saved past/development native score proof differs')
    metrics = {name: diagnostic(yd, td, values, plan['targets']) for name, values in scores.items()}
    cut = loaded['records']['node_half128']['night_common_threshold_optimistic_bound']['inclusive_threshold_for_required_diagnostic_only']
    indices, masks, flags, code = transitions_and_cases(yd, td, scores, metrics, cut)
    cases, source = raw_cases(loaded, indices)
    arrays = {'development_indices': indices, 'source_rowids': loaded['source_ids']['development_rowids'][indices],
        'labels': yd[indices], 'types': td[indices], 'numeric': nd[indices], 'categories': ad[indices],
        'relative_amount': loaded['development_amount'][indices], 'raw_margin': md[indices],
        'b': np.asarray([b]), 'transition_codes': code[indices],
        'encoded128': loaded['dev']['context128'].get_data().toarray()[indices]}
    all_prefixes, path_proofs = {}, {}
    fit_indices = np.flatnonzero(yf == 1)
    arrays.update(past_positive_indices=fit_indices, past_positive_labels=yf[fit_indices],
        past_positive_types=tf[fit_indices], past_positive_encoded128=loaded['train']['context128'].get_data().toarray()[fit_indices])
    for name, model in loaded['models'].items():
        dev = loaded['dev'][name]
        delta, evaluation = prefix_outputs(model, dev, md, b, yd, td, indices, plan['targets'])
        fit_delta, training = prefix_outputs(model, loaded['train'][name], mf, b, yf, tf, fit_indices, plan['targets'])
        all_prefixes[name] = {'development': evaluation, 'training_in_sample': training}
        trees = [json.loads(tree) for tree in model.get_dump(dump_format='json')]
        encoded = dev.get_data().toarray()[indices]
        packed = paired.legacy.packed_paths(trees, encoded, dev.feature_names)
        leafs = model.predict(dev, pred_leaf=True).astype(np.int64)[indices]
        if not np.array_equal(leafs, packed['manual_leaf_ids']):
            raise ValueError('Every native/manual detailed leaf must match')
        cumulative = np.column_stack((np.zeros(len(indices)), np.cumsum(packed['manual_leaf_values'], axis=1, dtype=np.float64)))
        maximum = float(np.max(np.abs(cumulative - delta.astype(np.float64))))
        if maximum > 1e-5:
            raise ValueError('All51 native/manual prefix context sums differ')
        path_proofs[name] = {'paths': len(indices) * 50, 'prefix_sums': len(indices) * 51,
            'maximum_native_manual_prefix_gap': maximum}
        arrays.update({name + '_prefix_correction': delta, name + '_past_positive_prefix_correction': fit_delta,
            name + '_native_leaf_ids': leafs, **{name + '_' + key: value for key, value in packed.items()}})
        print(json.dumps({'model': name, 'full_population_prefixes': list(protocol.PREFIXES),
            'cases': len(indices), 'new_models_fit': 0}), flush=True)
    for name, values in scores.items():
        normal = np.sort(values[yd == 0])
        arrays['scores_' + name] = values[indices]
        arrays['normal_at_or_above_' + name] = previous.negative_ranks(yd, values)[indices]
        arrays['normal_exact_score_ties_' + name] = np.searchsorted(normal, values[indices], side='right') - np.searchsorted(normal, values[indices], side='left')
    bound, oracle = envelope(yd, td, md, b, plan['targets'])
    arrays['label_informed_bound_oracle_scores'] = oracle
    arrays['label_informed_bound_normal_rank'] = previous.negative_ranks(yd, oracle)[indices]
    support = {'past': {kind.decode(): {'positive_rows': int(((yf == 1) & (tf == kind)).sum()),
            'native_weight_summary': previous.summary(loaded['weights'][(yf == 1) & (tf == kind)])} for kind in np.unique(td[yd == 1])},
        'development': {kind.decode(): int(((yd == 1) & (td == kind)).sum()) for kind in np.unique(td[yd == 1])},
        'eligible_past_rows': len(yf), 'all_eligible_past_used': True, 'warmup_preserved_without_fake_oof': 92369}
    for case in cases:
        i = case['development_index']; case['memberships'] = [name for name, mask in masks.items() if mask[i]]
    previous.save_npz(ARRAYS, arrays)
    result = {'stage': 'context_sampling_paired_prefix_bound_audit_completed', 'new_models_fit': 0,
        'protocol_sha256': v3.old.digest(protocol.OUTPUT), 'audit_code_sha256': v3.old.digest(__file__),
        'candidate_record_sha256': v3.old.digest(candidate.REPORT), 'case_arrays_sha256': v3.old.digest(ARRAYS),
        'case_count': len(indices), 'case_masks': {name: {'rows': int(mask.sum()),
            'positive_types': {k.decode(): int((mask & (yd == 1) & (td == k)).sum()) for k in np.unique(td[yd == 1])}} for name, mask in masks.items()},
        'cases': cases, 'source_mapping': source, 'score_metrics': metrics,
        'stage_transitions': paired.transitions(yd, td, code),
        'stage_thresholds': {'original128': metrics['context128']['policy']['threshold'], 'node_half128': metrics['node_half128']['policy']['threshold']},
        'native_prefix_metrics': all_prefixes, 'path_proofs': path_proofs,
        'numeric_training': fit_numeric, 'numeric_development': numeric,
        'past_label_support': support, 'mathematical_unit_bound_not_model': bound,
        'night_cut': {'threshold': cut, 'normal_rows': int(masks['night_cut_normal'].sum()),
            'positives_including_ties': int(((yd == 1) & (td == b'7.0') & (scores['node_half128'] >= cut)).sum())},
        'all_positives_included': int((yd[indices] == 1).sum()), 'all_native_prefixes_measured': True,
        'development_labels_diagnostic_only': True, 'development_selected_early_stop_model': False,
        'independent_fraud_validation': False, 'causal_ablation': False, 'model_or_policy_selected': False,
        'runtime_model_changed': False, 'operational_release_ready': False, 'seconds': round(time.monotonic() - start, 3)}
    v3.old.write_json(REPORT, result)
    print(json.dumps({'stage': result['stage'], 'case_count': len(indices),
        'stage_transitions': result['stage_transitions'], 'unit_bound_not_model': bound,
        'seconds': result['seconds'], 'new_models_fit': 0}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
