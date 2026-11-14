"""Measured head/input/prefix/error support; no fitting or policy adoption."""
import json
import math
import time
import numpy as np
from threadpoolctl import threadpool_limits
import xgboost as xgb
import bank_peer_fusion_standalone_residual_protocol as protocol
import verify_bank_peer_fusion_standalone as encoding
import audit_bank_peer_fusion_context_sampling_residual as raw

candidate, v3 = protocol.candidate, protocol.v3
REPORT = v3.ROOT / 'reports/bank_peer_fusion_standalone_residual_audit.json'
ARRAYS = v3.ROOT / 'data/.bank-peer-fusion-cache/standalone129-residual-cases.npz'
diagnostic = candidate.baseline.experiment.peer.history.diagnostic
direct_goal = candidate.previous.original.direct.direct_goal


def load():
    data = candidate.source.load_data()
    _, nf, af, yf, tf, nd, ad, yd, td, controls, original, processor = data
    record = v3.read(candidate.REPORT)
    candidate.verify_completed(record)
    v3.old.verify_resume(candidate.signature(original), record)
    saved = candidate.source.load_processor(v3.ROOT / record['processor_path'], record['processor_sha256'])
    if not candidate.baseline.context.same_preprocessor(saved, processor):
        raise ValueError('Original saved processor changed')
    with np.load(v3.ROOT / record['relative_arrays_path'], allow_pickle=False) as arrays:
        past, development = arrays['past_amount'].copy(), arrays['development_amount'].copy()
    scales = candidate.previous.adapter.load_scale(v3.ROOT / record['amount_scale_path'], record['amount_scale_sha256'])
    selection = v3.read(candidate.SELECTION)
    weights = candidate.baseline.linear.past_weights(yf, tf).astype(np.float32)
    train, fu, fs = encoding.matrix(nf, af, past, saved, selection['tree_feature_names'], scales, yf, weights)
    dev, du, ds = encoding.matrix(nd, ad, development, saved, selection['tree_feature_names'], scales)
    if (fs != record['matrix_signature'] or ds != record['development_matrix_signature']
            or fu != record['fit_unknown_categories'] or du != record['development_unknown_categories']):
        raise ValueError('Independent full saved129 encoding differs')
    model = candidate.adapter.restore(v3.ROOT / record['artifact_path'], record['artifact_sha256'], record['signature'],
        saved, record['processor_sha256'], selection, record['selection_sha256'], scales, record['amount_scale_sha256'], 800)
    with np.load(raw.paired.SOURCE_IDS, allow_pickle=False) as ids:
        source_ids = {key: ids[key].copy() for key in ids.files}
    if (source_ids['past_oof_rowids'].shape != yf.shape or source_ids['development_rowids'].shape != yd.shape
            or any(value.dtype != np.int64 for value in source_ids.values())):
        raise ValueError('Original ordered source IDs differ')
    return {'data': data, 'record': record, 'processor': saved, 'scales': scales, 'model': model,
        'train': train, 'dev': dev, 'source_ids': source_ids, 'past_amount': past, 'development_amount': development,
        'fit_unknown_categories': fu, 'development_unknown_categories': du}


def statistics(values):
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return {'rows': 0, 'mean': None, 'std': None, 'quantiles': None}
    if not np.isfinite(values).all():
        raise ValueError('Finite measured distribution required')
    return {'rows': len(values), 'mean': float(values.mean()), 'std': float(values.std()),
        'quantiles': [float(value) for value in np.quantile(values, [0, .01, .05, .5, .95, .99, 1])]}


def groups(y, types):
    return {'all': np.ones(len(y), bool), 'normal': y == 0, 'positive': y == 1,
        **{kind.decode(): (y == 1) & (types == kind) for kind in np.unique(types[y == 1])}}


def distributions(fit, dev, yf, tf, yd, td, names, used):
    fg, dg = groups(yf, tf), groups(yd, td)
    result = {}
    for name in sorted(used):
        j = names.index(name)
        outside = (dev[:, j] < fit[:, j].min()) | (dev[:, j] > fit[:, j].max())
        result[name] = {'past': {key: statistics(fit[mask, j]) for key, mask in fg.items()},
            'development': {key: statistics(dev[mask, j]) for key, mask in dg.items()},
            'development_outside_past_range': {key: int((outside & mask).sum()) for key, mask in dg.items()}}
    return result


def prefix_scores(model, matrix, k):
    if k not in protocol.PREFIXES:
        raise ValueError('Only predetermined native metric prefixes permitted')
    if k == 0:
        return np.full(matrix.num_row(), .5, np.float32)
    return model.predict(matrix, iteration_range=(0, k))


def prefix_metrics(model, matrix, y, types, indices, targets):
    result, selected = [], []
    for k in protocol.PREFIXES:
        if candidate.baseline.experiment.stopped():
            raise InterruptedError('STOP during no-fit standalone audit')
        scores = prefix_scores(model, matrix, k)
        metric = diagnostic(y, types, scores, targets)
        checked, eligible = direct_goal(y, types, scores, targets)
        result.append({'rounds': k, 'metrics': metric, 'score_sha256': v3.array_digest(scores),
            'distinct_thresholds_checked': checked, 'thresholds_meeting_all_four_goals': eligible})
        selected.append(scores[indices])
    return result, np.column_stack(selected).astype(np.float32)


def cases(y, types, scores, record, control_scores):
    actual = scores >= record['policy']['threshold']
    masks = {'all_positive': y == 1, 'standalone_fp': (y == 0) & actual}
    necessary = {}
    for kind in np.unique(types[y == 1]):
        positive = np.flatnonzero((y == 1) & (types == kind))
        required = math.ceil(len(positive) * .5)
        cut = float(np.sort(scores[positive])[::-1][required - 1])
        mask = (y == 0) & (scores >= cut)
        masks['type_' + kind.decode() + '_target_normal'] = mask
        necessary[kind.decode()] = {'positives': len(positive), 'required': required, 'inclusive_cut': cut,
            'minimum_normal_fp': int(mask.sum()), 'inclusive_type_detected': int((scores[positive] >= cut).sum())}
    exchanges = {}
    for name, values in control_scores.items():
        control = record['controls'][name]
        before = values >= control['policy']['threshold'] if control['policy']['feasible'] else np.zeros(len(y), bool)
        masks.update({name + '_' + key: mask for key, mask in raw.previous.exchange_masks(y, before, actual).items()})
        exchanges[name] = candidate.source.protocol.audit.exchanges(y, types, before, actual)[0]
    indices = np.flatnonzero(np.logical_or.reduce(list(masks.values())))
    return indices, masks, necessary, exchanges


def head_provenance():
    heads = candidate.protocol.learning()['original_base_heads']
    result = {}
    for name, head in heads.items():
        path = v3.ROOT / head['record_path']
        if v3.old.digest(path) != head['record_sha256']:
            raise ValueError('Original honest OOF/frozen development head record changed')
        block = v3.read(path)['signature']['block']
        if block['base_fit_end'] >= block['prediction_start']:
            raise ValueError('Head fit must precede prediction window')
        result[name] = {'record_path': head['record_path'], 'record_sha256': head['record_sha256'],
            'block': block, 'models': head['models'], 'strictly_past_fit': True}
    return {'heads': result, 'OOF_and_development_heads_are_distinct': True,
        'past_processor_and_amount_scaler_reused_without_fit': True,
        'different_head_causal_failure_proved': False}


def roots(model, fit, dev, yf, tf, yd, td, processor, scales):
    names = model.feature_names
    fg, dg = groups(yf, tf), groups(yd, td)
    result = {}
    for text in model.get_dump(dump_format='json'):
        node = json.loads(text)
        if 'split' not in node:
            continue
        name, cut = node['split'], np.float32(node['split_condition'])
        key = name + ':' + cut.tobytes().hex()
        if key in result:
            result[key]['trees'] += 1
            continue
        j = names.index(name)
        left_f, left_d = fit[:, j] < cut, dev[:, j] < cut
        decoded = raw.paired.feature_info(name, processor)
        natural_cut = None
        if j < 95:
            natural_cut = float(np.float64(cut) * processor['scale'][j] + processor['mean'][j])
        elif j >= 123:
            natural_cut = float(np.float64(cut) * scales['scale'][j - 123] + scales['mean'][j - 123])
        result[key] = {'feature': name, 'encoded_cut': float(cut), 'original_unit_cut': natural_cut,
            'decoded': decoded, 'trees': 1,
            'past_left': {key: int((left_f & mask).sum()) for key, mask in fg.items()},
            'development_left': {key: int((left_d & mask).sum()) for key, mask in dg.items()}}
    return result


def representative_indices(y, types, scores, record):
    selected = list(np.flatnonzero(y == 0)[np.argsort(-scores[y == 0], kind='stable')[:4]])
    for kind in np.unique(types[y == 1]):
        rows = np.flatnonzero((y == 1) & (types == kind))
        ordered = rows[np.argsort(-scores[rows], kind='stable')]
        selected.extend([int(ordered[0]), int(ordered[math.ceil(len(rows) * .5) - 1]), int(ordered[-1])])
    return np.unique(np.asarray(selected, np.int64))[:32]


def native_case_outputs(model, matrix, indices):
    selected = matrix.slice(indices.astype(np.int32))
    leaves = model.predict(selected, pred_leaf=True).astype(np.int32)
    margin = model.predict(selected, output_margin=True)
    if leaves.shape != (len(indices), 800) or margin.dtype != np.float32:
        raise ValueError('Exact800 selected native paths required')
    return leaves, margin


def verify_completed(record):
    if (record['protocol_sha256'] != v3.old.digest(protocol.OUTPUT)
            or record['audit_code_sha256'] != v3.old.digest(__file__)
            or record['candidate_record_sha256'] != v3.old.digest(candidate.REPORT)
            or record['case_arrays_sha256'] != v3.old.digest(ARRAYS)):
        raise ValueError('Completed standalone residual evidence changed')


def run():
    if candidate.baseline.experiment.stopped():
        return
    started = time.monotonic()
    plan = protocol.specification()
    if REPORT.exists():
        verify_completed(v3.read(REPORT))
        print(json.dumps({'completed_audit_not_repeated': True, 'new_models_fit': 0})); return
    loaded = load()
    _, nf, af, yf, tf, nd, ad, yd, td, controls, _, _ = loaded['data']
    model, train, dev, record = loaded['model'], loaded['train'], loaded['dev'], loaded['record']
    scores = np.load(candidate.SCORES, allow_pickle=False)
    if not np.array_equal(model.predict(dev), scores):
        raise ValueError('Saved standalone dev score differs')
    control_scores = {'history142': controls['history142'], 'context122': np.load(candidate.previous.original.SCORES, allow_pickle=False),
        'context128': np.load(candidate.previous.SCORES, allow_pickle=False), 'node_half128': np.load(candidate.sampling.SCORES, allow_pickle=False)}
    indices, masks, necessary, exchanges = cases(yd, td, scores, record, control_scores)
    fit_indices = np.flatnonzero(yf == 1)
    fit_values, dev_values = train.get_data().toarray(), dev.get_data().toarray()
    used = list(record['tree_bound']['split_features'])
    distribution = distributions(fit_values, dev_values, yf, tf, yd, td, model.feature_names, used)
    provenance = head_provenance()
    root = roots(model, fit_values, dev_values, yf, tf, yd, td, loaded['processor'], loaded['scales'])
    raw_rows, source = raw.raw_cases(loaded, indices)
    print(json.dumps({'phase': 'raw_and_distribution_complete', 'cases': len(indices), 'used_features': len(used), 'root_groups': len(root)}), flush=True)
    fm, fp = prefix_metrics(model, train, yf, tf, fit_indices, plan['targets'])
    dm, dp = prefix_metrics(model, dev, yd, td, indices, plan['targets'])
    if fm[-1]['metrics'] != record['past_diagnostic'] or dm[-1]['metrics']['diagnostic'] != record['diagnostic']:
        raise ValueError('Final800 prefix metrics differ')
    leaves, margin = native_case_outputs(model, dev, indices)
    fit_leaves, fit_margin = native_case_outputs(model, train, fit_indices)
    representative = representative_indices(yd, td, scores, record)
    small = dev.slice(representative.astype(np.int32))
    contributions = model.predict(small, pred_contribs=True)
    contrib_margin = model.predict(small, output_margin=True)
    gap = float(np.max(np.abs(contributions.sum(axis=1, dtype=np.float64) - contrib_margin.astype(np.float64))))
    if contributions.shape != (len(representative), 130) or not np.isfinite(contributions).all() or gap > 1e-4:
        raise ValueError('Bounded representative native SHAP additive margin differs')
    contribution_summary = []
    for j, i in enumerate(representative):
        important = np.argsort(-np.abs(contributions[j, :-1]), kind='stable')[:8]
        contribution_summary.append({'development_index': int(i), 'label': int(yd[i]), 'type': td[i].decode(),
            'margin': float(contrib_margin[j]), 'base_input_contribution': float(contributions[j, 0]),
            'relative_amount_contribution_sum': float(contributions[j, 123:129].sum(dtype=np.float64)),
            'bias': float(contributions[j, -1]),
            'top_features': [{'name': model.feature_names[k], 'contribution': float(contributions[j, k])} for k in important]})
    arrays = {'development_indices': indices, 'source_rowids': loaded['source_ids']['development_rowids'][indices],
        'labels': yd[indices], 'types': td[indices], 'numeric': nd[indices], 'categories': ad[indices],
        'relative_amount': loaded['development_amount'][indices], 'encoded129': dev_values[indices],
        'native800_leaves': leaves, 'native800_margin': margin, 'native_prefix_scores': dp,
        'past_positive_indices': fit_indices, 'past_positive_encoded129': fit_values[fit_indices],
        'past_positive_leaves': fit_leaves, 'past_positive_margin': fit_margin, 'past_positive_prefix_scores': fp,
        'representative_indices': representative, 'representative_contributions': contributions}
    if ARRAYS.exists():
        raise ValueError('Unrecorded audit arrays exist; preserve for review')
    raw.paired.legacy.save_npz(ARRAYS, arrays)
    for item in raw_rows:
        i = item['development_index']
        item['memberships'] = [name for name, mask in masks.items() if mask[i]]
        item['standalone_score'] = float(scores[i])
        item['control_scores'] = {name: float(value[i]) for name, value in control_scores.items()}
    result = {'stage': 'completed_standalone_no_fit_residual', 'new_models_fit': 0,
        'protocol_sha256': v3.old.digest(protocol.OUTPUT), 'audit_code_sha256': v3.old.digest(__file__),
        'candidate_record_sha256': v3.old.digest(candidate.REPORT), 'case_arrays_sha256': v3.old.digest(ARRAYS),
        'case_count': len(indices), 'all_positives_included': int(yd[indices].sum()),
        'case_masks': {name: {'rows': int(mask.sum()), 'positive_types': {kind.decode(): int((mask & (yd == 1) & (td == kind)).sum()) for kind in np.unique(td[yd == 1])}} for name, mask in masks.items()},
        'cases': raw_rows, 'source_mapping': source, 'head_provenance': provenance,
        'encoded_distributions': distribution, 'base_raw_logit_distributions': {
            'past': {name: statistics(nf[mask, 0]) for name, mask in groups(yf, tf).items()},
            'development': {name: statistics(nd[mask, 0]) for name, mask in groups(yd, td).items()}},
        'root_branch_support': root, 'fit_unknown_categories': loaded['fit_unknown_categories'],
        'development_unknown_categories': loaded['development_unknown_categories'],
        'native_prefix_metrics': {'past_in_sample': fm, 'development': dm},
        'per_type_necessary_fp': necessary, 'alert_exchanges': exchanges,
        'representative_contributions': contribution_summary, 'maximum_contribution_margin_gap': gap,
        'source_and_model_fitted_again': False, 'causal_failure_proved': False,
        'runtime_model_changed': False, 'model_or_prefix_selected': False, 'independent_fraud_validation': False,
        'operational_release_ready': False, 'seconds': round(time.monotonic() - started, 3)}
    v3.old.write_json(REPORT, result)
    print(json.dumps({'stage': result['stage'], 'cases': len(indices), 'new_models_fit': 0,
        'development_prefixes': [{'round': m['rounds'], 'ap': m['metrics']['ap'], 'precision': m['metrics']['diagnostic']['precision'],
            'recall': m['metrics']['diagnostic']['recall'], 'all_goal_thresholds': m['thresholds_meeting_all_four_goals']} for m in dm],
        'necessary_fp': necessary, 'seconds': result['seconds']}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
