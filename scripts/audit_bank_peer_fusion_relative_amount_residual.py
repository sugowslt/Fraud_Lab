"""Paired native paths and full-population score/threshold decomposition without fit."""
import hashlib
import json
import time
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
import xgboost as xgb
import bank_peer_fusion_relative_amount_residual_protocol as protocol
import verify_bank_peer_fusion_relative_amount as encoding
import audit_bank_peer_fusion_residual as legacy

candidate, v3, previous = protocol.candidate, protocol.v3, legacy.previous
REPORT = v3.ROOT / 'reports/bank_peer_fusion_relative_amount_residual_audit.json'
ARRAYS = v3.ROOT / 'data/.bank-peer-fusion-cache/context128-relative-amount-residual-cases.npz'
SOURCE_IDS = legacy.SOURCE_IDS


def stages_and_cases(y, types, scores, metrics, night_cut):
    flags = {name: previous.flags(value, metrics[name]) for name, value in scores.items()}
    stages = [flags['context122'], scores['context128'] >= metrics['context122']['policy']['threshold'], flags['context128']]
    code = stages[0].astype(np.uint8) * 4 + stages[1].astype(np.uint8) * 2 + stages[2].astype(np.uint8)
    masks = {'all_positive': y == 1, 'false_negative': (y == 1) & ~stages[2],
        'false_positive': (y == 0) & stages[2], 'night_cut_normal': (y == 0) & (scores['context128'] >= night_cut)}
    for name in ('context122', 'history142'):
        masks.update({name + '_' + key: mask for key, mask in previous.exchange_masks(y, flags[name], stages[2]).items()})
    for name, before, after in (('score_only', stages[0], stages[1]), ('threshold_only', stages[1], stages[2])):
        masks.update({name + '_' + key: mask for key, mask in previous.exchange_masks(y, before, after).items()})
    indices = np.flatnonzero(np.logical_or.reduce(list(masks.values())))
    return indices, masks, flags, code


def transitions(y, types, code):
    if y.shape != types.shape or y.shape != code.shape or not np.isin(y, [0, 1]).all() or not np.isin(code, range(8)).all():
        raise ValueError('Aligned binary labels and eight-stage membership codes required')
    groups = {'normal': y == 0, 'positive': y == 1}
    groups.update({k.decode(): (y == 1) & (types == k) for k in np.unique(types[y == 1])})
    return {name: {format(value, '03b'): int((mask & (code == value)).sum()) for value in range(8)}
            for name, mask in groups.items()}


def identity_key(kind, i, numeric, categories, amounts, encoded, margin, leaves):
    if kind == 'derived101_numeric_plus5_categories':
        return numeric[i].astype('<f8').tobytes() + amounts[i].astype('<f8').tobytes() + json.dumps(
            categories[i].tolist(), ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    if kind.startswith('native50'):
        key = leaves[i].astype('<i8').tobytes()
    elif kind == 'old122_tree_only':
        key = encoded[i, :122].astype('<f4').tobytes()
    elif kind in ('tree128_only', 'tree128_plus_raw_margin'):
        key = encoded[i].astype('<f4').tobytes()
    else:
        raise ValueError('Unknown128 input identity rule')
    if kind.endswith('plus_raw_margin'):
        key += margin[i:i + 1].astype('<f4').tobytes()
    return key


def overlaps(y, indices, kind, n, c, a, e, m, leaves):
    keys = [hashlib.sha256(identity_key(kind, int(i), n, c, a, e, m, leaves)).digest() for i in indices]
    wanted = {key: [0, []] for key in keys}
    for i in np.flatnonzero(y == 0):
        key = hashlib.sha256(identity_key(kind, int(i), n, c, a, e, m, leaves)).digest()
        if key in wanted:
            item = wanted[key]; item[0] += 1
            if len(item[1]) < 4:
                item[1].append(int(i))
    counts, examples = np.empty(len(indices), dtype=np.int64), np.full((len(indices), 3), -1, dtype=np.int64)
    for j, (i, key) in enumerate(zip(indices, keys, strict=True)):
        count, matches = wanted[key]
        counts[j] = count - int(y[i] == 0)
        matches = [value for value in matches if value != i][:3]
        examples[j, :len(matches)] = matches
    return counts, examples


def feature_info(name, processor):
    if name in protocol.candidate.protocol.support.NAMES:
        return {'kind': 'relative_amount_numeric', 'field': name, 'requires_closed_three_hour_bucket': True}
    return previous.feature_info(name, processor)


def structure(model, processor):
    trees = [json.loads(tree) for tree in model.get_dump(dump_format='json', with_stats=True)]
    roots, counts, leaves, bounded = {}, {}, 0, 0
    for tree in trees:
        root = tree.get('split', '<constant>'); roots[root] = roots.get(root, 0) + 1
        stack = [tree]
        while stack:
            node = stack.pop()
            if 'leaf' in node:
                leaves += 1; bounded += int(abs(abs(node['leaf']) - .02) <= 1e-7)
            else:
                name = node['split']; feature_info(name, processor)
                counts[name] = counts.get(name, 0) + 1; stack.extend(node['children'])
    return trees, {'trees': len(trees), 'leaves': leaves, 'leaves_at_declared_shrunk_bound': bounded,
        'root_features': roots, 'split_features': counts,
        'decoded_split_features': {name: feature_info(name, processor) for name in sorted(counts)}}


def relative_statistics(amounts, y, types, cold):
    groups = {'normal': y == 0, 'positive': y == 1}
    groups.update({k.decode(): (y == 1) & (types == k) for k in np.unique(types) if k != b''})
    return {name: {'rows': int(mask.sum()), 'features': {
        field: previous.summary(amounts[mask, j]) for j, field in enumerate(candidate.protocol.support.NAMES)},
        'cold_reference_rows': {field: int((mask & cold[:, j]).sum()) for j, field in enumerate(('recipient_all', 'recipient_hour', 'peer_all', 'peer_hour'))}}
        for name, mask in groups.items()}


def path_support(y, types, leaves, indices, limit_leaves):
    _, inverse = np.unique(leaves, axis=0, return_inverse=True)
    normal = np.bincount(inverse, weights=(y == 0).astype(np.int64)).astype(np.int64)
    positive = np.bincount(inverse, weights=(y == 1).astype(np.int64)).astype(np.int64)
    saturated = np.zeros(len(y), dtype=np.int16)
    for t, ids in enumerate(limit_leaves):
        saturated += np.isin(leaves[:, t], ids)
    counts = {'groups': len(normal), 'mixed_groups': int(((normal > 0) & (positive > 0)).sum()),
        'positive_only_groups': int(((normal == 0) & (positive > 0)).sum()),
        'positive_rows_with_normal_same_path': int(((y == 1) & (normal[inverse] > 0)).sum()),
        'positive_rows_in_mixed_groups': int(positive[(normal > 0) & (positive > 0)].sum()),
        'saturated_leaf_visits_by_type': {k.decode(): previous.summary(saturated[(y == 1) & (types == k)]) for k in np.unique(types[y == 1])}}
    return counts, normal[inverse][indices] - (y[indices] == 0), positive[inverse][indices], saturated[indices]


def past_signature_support(yf, tf, fit_leaves, yd, td, dev_leaves, indices):
    unique, inverse = np.unique(fit_leaves, axis=0, return_inverse=True)
    counts = np.bincount(inverse, weights=(yf == 1).astype(np.int64)).astype(np.int64)
    lookup = {row.tobytes(): int(count) for row, count in zip(unique, counts, strict=True)}
    observed = np.asarray([lookup.get(row.tobytes(), 0) for row in dev_leaves[indices]], dtype=np.int64)
    result = {kind.decode(): {'positives': int(((yd == 1) & (td == kind)).sum()),
        'no_past_positive_same_complete_path': int(((yd[indices] == 1) & (td[indices] == kind) & (observed == 0)).sum())}
        for kind in np.unique(td[yd == 1])}
    return result, observed


def root_support(trees, values, names, y, types, g, h, scales):
    result = []
    for t, tree in enumerate(trees):
        if 'split' not in tree: continue
        j = names.index(tree['split']); cut = np.float32(tree['split_condition'])
        left = values[:, j] < cut
        parts = {}
        for label, mask in (('left', left), ('right', ~left)):
            parts[label] = {'rows': int(mask.sum()), 'normal': int((mask & (y == 0)).sum()),
                'positive': int((mask & (y == 1)).sum()), 'positive_types': {k.decode(): int((mask & (y == 1) & (types == k)).sum()) for k in np.unique(types[y == 1])},
                'initial_gradient_sum': float(g[mask].sum(dtype=np.float64)), 'initial_hessian_sum': float(h[mask].sum(dtype=np.float64))}
        raw_cut = None
        if tree['split'] in candidate.protocol.support.NAMES:
            index = list(candidate.protocol.support.NAMES).index(tree['split'])
            raw_cut = float(cut * scales['scale'][index] + scales['mean'][index])
        result.append({'tree': t, 'feature': tree['split'], 'scaled_float32_cut': float(cut),
            'original_relative_feature_cut': raw_cut, 'initial_gradients_not_round_split_gain': True, **parts})
    return result


def initial_derivatives(matrix):
    initial = candidate.calibrated.mechanism.probabilities_before(None, matrix, 0)
    return candidate.calibrated.mechanism.derivatives(initial, matrix.get_label(), matrix.get_weight())


def load(plan=None):
    plan = protocol.specification() if plan is None else plan
    data = candidate.source.load_data()
    _, nf, af, yf, tf, nd, ad, yd, td, controls, original_sig, processor = data
    current, old = v3.read(candidate.REPORT), v3.read(candidate.original.REPORT)
    candidate.verify_completed(current); candidate.original.verify_parts(old)
    v3.old.verify_resume(candidate.signature(original_sig), current)
    v3.old.verify_resume(candidate.original.signature(original_sig), old)
    saved = candidate.source.load_processor(v3.ROOT / current['processor_path'], current['processor_sha256'])
    if not candidate.baseline.context.same_preprocessor(processor, saved):
        raise ValueError('Frozen past processor changed')
    scales = candidate.adapter.load_scale(candidate.SCALE, current['amount_scale_sha256'])
    selection = v3.read(candidate.SELECTION)
    candidate.adapter.validate_selection(selection, saved, current['processor_sha256'], current['amount_scale_sha256'])
    past, development = candidate.load_amounts()
    weights, mf, md = candidate.baseline.linear.past_weights(yf, tf).astype(np.float32), nf[:, 0].astype(np.float32), nd[:, 0].astype(np.float32)
    b = candidate.original.source_scalar(current, mf, yf, tf, weights)
    train, fu, fs = encoding.matrix(nf, af, past, saved, selection, scales, mf, b, yf, weights)
    dev, du, ds = encoding.matrix(nd, ad, development, saved, selection, scales, md, b)
    if (ds != current['development_matrix_signature'] or fu != current['fit_unknown_categories']
            or du != current['development_unknown_categories']
            or any(fs[key] != current['matrix_signature'][key] for key in fs)):
        raise ValueError('Entire independent128 input encoding differs')
    old_selection = v3.read(candidate.original.SELECTION)
    old_train, _, old_fs = legacy.native.matrix(nf, af, saved, old_selection, mf, b, yf, weights)
    old_dev, _, old_ds = legacy.native.matrix(nd, ad, saved, old_selection, md, b)
    if (old_ds != old['development_matrix_signature']
            or any(old_fs[key] != old['matrix_signature'][key] for key in old_fs)
            or not np.array_equal(train.get_base_margin(), old_train.get_base_margin())
            or not np.array_equal(train.get_label(), old_train.get_label())
            or not np.array_equal(train.get_weight(), old_train.get_weight())):
        raise ValueError('Paired122/128 encoding/labels/weights/offsets differ')
    models = {'context128': candidate.adapter.restore(candidate.ARTIFACT, current['artifact_sha256'], current['signature'],
        current['scalar_sha256'], saved, current['processor_sha256'], selection, current['selection_sha256'], scales, current['amount_scale_sha256'], 50),
        'context122': candidate.original.adapter.restore(candidate.original.ARTIFACT, old['artifact_sha256'], old['signature'],
        old['scalar_sha256'], saved, old['processor_sha256'], old_selection, old['selection_sha256'], 50)}
    return {'plan': plan, 'data': data, 'record': current, 'old_record': old, 'processor': saved,
        'past_amount': past, 'development_amount': development, 'scales': scales,
        'train': {'context128': train, 'context122': old_train}, 'dev': {'context128': dev, 'context122': old_dev},
        'models': models, 'mf': mf, 'md': md, 'weights': weights, 'b': b}


def verify_completed(record):
    if (record['protocol_sha256'] != v3.old.digest(protocol.OUTPUT)
            or record['audit_code_sha256'] != v3.old.digest(__file__)
            or record['candidate_record_sha256'] != v3.old.digest(candidate.REPORT)
            or v3.old.digest(ARRAYS) != record['case_arrays_sha256']):
        raise ValueError('Completed paired residual evidence changed')


def run():
    if candidate.baseline.experiment.stopped():
        return
    plan = protocol.specification()
    if REPORT.exists():
        verify_completed(v3.read(REPORT))
        print(json.dumps({'completed_audit_not_repeated': True, 'new_research_fits': 0})); return
    if ARRAYS.exists():
        raise ValueError('Unrecorded diagnostic arrays; preserve for review')
    start = time.monotonic(); loaded = load(plan)
    _, nf, af, yf, tf, nd, ad, yd, td, controls, _, processor = loaded['data']
    md, mf, b, weights = (loaded[key] for key in ('md', 'mf', 'b', 'weights'))
    scores = {'history142': controls['history142'], 'scalar_only': expit(md.astype(np.float64) + b)}
    corrections, training_corrections, numeric, fit_numeric = {}, {}, {}, {}
    for name, model in loaded['models'].items():
        scores[name], corrections[name], numeric[name] = legacy.native.scores(model, loaded['dev'][name], md, b)
        _, training_corrections[name], fit_numeric[name] = legacy.native.scores(model, loaded['train'][name], mf, b)
        path = candidate.SCORES if name == 'context128' else candidate.original.SCORES
        if not np.array_equal(scores[name], np.load(path, allow_pickle=False)):
            raise ValueError('All paired saved scores differ')
    metrics = {name: candidate.baseline.experiment.peer.history.diagnostic(yd, td, value, plan['targets']) for name, value in scores.items()}
    cut = loaded['record']['night_common_threshold_optimistic_bound']['inclusive_threshold_for_required_diagnostic_only']
    indices, masks, flags, code = stages_and_cases(yd, td, scores, metrics, cut)
    if int(masks['false_negative'].sum()) != 485 or int(masks['false_positive'].sum()) != 61 or int(masks['night_cut_normal'].sum()) != 506:
        raise ValueError('Frozen128 residual populations differ')
    fit_ids, dev_ids, raw, source = previous.source_order(yf, tf, yd, td, indices)
    with np.load(SOURCE_IDS, allow_pickle=False) as ids:
        if not np.array_equal(fit_ids, ids['past_oof_rowids']) or not np.array_equal(dev_ids, ids['development_rowids']):
            raise ValueError('Signed full source identities differ')
    for i in indices:
        legacy.core_fields(raw[int(i)], nd[i], ad[i], processor)
    arrays = {'development_indices': indices, 'source_rowids': dev_ids[indices],
        'numeric': nd[indices], 'categories': ad[indices], 'relative_amount': loaded['development_amount'][indices],
        'raw_margin': md[indices], 'b': np.asarray([b]), 'transition_codes': code[indices]}
    structural, path_summary, all_leaves, supports, contribution_groups, roots = {}, {}, {}, {}, {}, {}
    g, h = initial_derivatives(loaded['train']['context128'])
    for name, model in loaded['models'].items():
        dev, train = loaded['dev'][name], loaded['train'][name]
        encoded = dev.get_data().toarray().astype(np.float32)
        zero = xgb.DMatrix(dev.get_data(), base_margin=np.zeros_like(md), feature_names=dev.feature_names, feature_types=dev.feature_types, nthread=8)
        fit_zero = xgb.DMatrix(train.get_data(), base_margin=np.zeros_like(mf), feature_names=train.feature_names, feature_types=train.feature_types, nthread=8)
        leaves = model.predict(zero, pred_leaf=True).astype(np.int64); all_leaves[name] = leaves
        fit_leaves = model.predict(fit_zero, pred_leaf=True).astype(np.int64)
        trees, structural[name] = structure(model, processor)
        packed = legacy.packed_paths(trees, encoded[indices], dev.feature_names)
        if not np.array_equal(packed['manual_leaf_ids'], leaves[indices]):
            raise ValueError('Every paired native/manual leaf differs')
        contribution = model.predict(zero.slice(indices.astype(np.int32)), pred_contribs=True, approx_contribs=False)
        path_error = float(np.max(np.abs(packed['manual_leaf_values'].sum(axis=1, dtype=np.float64) - corrections[name][indices])))
        contribution_error = float(np.max(np.abs(contribution.sum(axis=1, dtype=np.float64) - corrections[name][indices])))
        if max(path_error, contribution_error) > plan['numeric_tolerance']:
            raise ValueError('Paired native path/contribution bounds differ')
        path_summary[name] = {'paths': len(indices) * 50, 'manual_leaf_sum_max_error': path_error, 'native_contribution_sum_max_error': contribution_error}
        part = {'encoded': encoded[indices], 'native_leaf_ids': leaves[indices], 'context': corrections[name][indices],
            'native_feature_contributions': contribution, **packed}
        arrays.update({name + '_' + key: value for key, value in part.items()})
        bounded_ids = []
        for tree in trees:
            stack, ids = [tree], []
            while stack:
                node = stack.pop()
                if 'leaf' in node:
                    if abs(abs(node['leaf']) - .02) <= 1e-7: ids.append(node['nodeid'])
                else: stack.extend(node['children'])
            bounded_ids.append(ids)
        support, matches, positive_matches, saturated = path_support(yd, td, leaves, indices, bounded_ids)
        past_support, _, _, _ = path_support(yf, tf, fit_leaves, np.arange(len(yf)), bounded_ids)
        supports[name] = {'development': support, 'past': past_support}
        historical, historical_counts = past_signature_support(yf, tf, fit_leaves, yd, td, leaves, indices)
        supports[name]['development_past_positive_path_support'] = historical
        arrays[name + '_past_same_path_positive'] = historical_counts
        roots[name] = root_support(trees, train.get_data().toarray(), train.feature_names, yf, tf, g, h, loaded['scales'])
        arrays.update({name + '_same_path_normal': matches, name + '_same_path_positive': positive_matches,
                       name + '_saturated_leaf_visits': saturated})
        contribution_groups[name] = legacy.contribution_summary(contribution, dev.feature_names, yd, td, indices, masks)
    overlaps_summary = {}
    full_encoded = loaded['dev']['context128'].get_data().toarray().astype(np.float32)
    for kind in plan['identity_rules']:
        counts, examples = overlaps(yd, indices, kind, nd, ad, loaded['development_amount'], full_encoded, md, all_leaves['context128'])
        arrays['overlap_' + kind], arrays['examples_' + kind] = counts, examples
        groups = {**masks, **{k.decode(): (yd == 1) & (td == k) for k in np.unique(td[yd == 1])}}
        overlaps_summary[kind] = {name: {'rows': int(mask[indices].sum()), 'with_distinct_normal_match': int((counts[mask[indices]] > 0).sum())}
            for name, mask in groups.items()}
    for name, value in scores.items():
        normal = np.sort(value[yd == 0])
        arrays['scores_' + name] = value[indices]
        arrays['normal_at_or_above_' + name] = previous.negative_ranks(yd, value)[indices]
        arrays['normal_exact_score_ties_' + name] = np.searchsorted(normal, value[indices], side='right') - np.searchsorted(normal, value[indices], side='left')
    cold_indices = [processor['numeric_names'].index(name) for name in (
        'v5_recipient_all_windows_cold', 'v5_recipient_same_hour_windows_cold', 'v5_peer_all_windows_cold', 'v5_peer_same_hour_windows_cold')]
    relative = {'past': relative_statistics(loaded['past_amount'], yf, tf, nf[:, cold_indices] != 0),
                'development': relative_statistics(loaded['development_amount'], yd, td, nd[:, cold_indices] != 0)}
    counts = {name: {'rows': int(mask.sum()), 'positive_types': {k.decode(): int((mask & (td == k)).sum()) for k in np.unique(td[yd == 1])}} for name, mask in masks.items()}
    goals = {}
    for name, value in scores.items():
        checked, eligible = candidate.original.direct.direct_goal(yd, td, value, plan['targets'])
        goals[name] = {'distinct_thresholds_checked': checked, 'eligible_thresholds': eligible}
    previous.save_npz(ARRAYS, arrays)
    result = {'stage': 'paired_relative_amount_residual_audit_completed', 'new_research_fits': 0,
        'protocol_sha256': v3.old.digest(protocol.OUTPUT), 'audit_code_sha256': v3.old.digest(__file__),
        'candidate_record_sha256': v3.old.digest(candidate.REPORT), 'case_arrays_sha256': v3.old.digest(ARRAYS),
        'source_ids_sha256': v3.old.digest(SOURCE_IDS), 'case_count': len(indices), 'case_masks': counts,
        'cases': [{'development_index': int(i), 'source': raw[int(i)], 'memberships': [name for name, mask in masks.items() if mask[i]]} for i in indices],
        'source_mapping': source, 'score_metrics': metrics, 'stage_transitions': transitions(yd, td, code),
        'stage_thresholds': {'old122_p90': metrics['context122']['policy']['threshold'], 'new128_p90': metrics['context128']['policy']['threshold']},
        'tree_structure': structural, 'paired_path_proofs': path_summary, 'native_contribution_groups': contribution_groups,
        'exact_overlap': overlaps_summary, 'full_path_support': supports, 'relative_amount_statistics': relative,
        'past_root_support': roots,
        'numeric_training': fit_numeric, 'numeric_development': numeric,
        'past_positive_types': {k.decode(): int(((yf == 1) & (tf == k)).sum()) for k in np.unique(td[yd == 1])},
        'development_positive_types': {k.decode(): int(((yd == 1) & (td == k)).sum()) for k in np.unique(td[yd == 1])},
        'night_cut': {'threshold': cut, 'normal_rows': int(masks['night_cut_normal'].sum()),
            'night_detected': int(((yd == 1) & (td == b'7.0') & (scores['context128'] >= cut)).sum())},
        'all_subtype_coverage_bounds': {name: previous.summaries.subtype_evidence(yd, td, value, plan['targets'], 550) for name, value in scores.items()},
        'first_fold_target_existence': goals, 'all_original_core_categories_and_amounts_checked': True,
        'relative_arrays_previously_independently_replayed_preserved': True, 'independent_v1_v4_history_regeneration': False,
        'causal_feature_ablation': False, 'independent_fraud_validation': False, 'runtime_model_changed': False,
        'common_policy_selected': False, 'operational_release_ready': False, 'seconds': round(time.monotonic() - start, 3)}
    v3.old.write_json(REPORT, result)
    print(json.dumps({'stage': result['stage'], 'case_count': result['case_count'], 'transitions': result['stage_transitions'],
        'night_cut': result['night_cut'], 'seconds': result['seconds'], 'new_research_fits': 0}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
