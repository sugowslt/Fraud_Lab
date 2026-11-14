"""Connect every residual to raw rows, native paths and exact input/leaf overlaps."""
from datetime import datetime
import hashlib
import json
import time
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
import xgboost as xgb

import bank_peer_fusion_residual_protocol as protocol
import audit_bank_peer_fusion_calibrated as previous
import verify_bank_peer_fusion_context_only as native

candidate, v3 = protocol.candidate, protocol.v3
REPORT = v3.ROOT / 'reports/bank_peer_fusion_residual_audit.json'
ARRAYS = v3.ROOT / 'data/.bank-peer-fusion-cache/context122-residual-cases.npz'
SOURCE_IDS = ARRAYS.with_name('context122-residual-source-ids.npz')
FUND_MEANINGS = {'0': '일반', '1': '급여', '3': '기타', '4': '타행 자동이체'}


def cases(labels, kinds, scores, metrics, night_cut):
    flags = {name: previous.flags(value, metrics[name]) for name, value in scores.items()}
    current = flags['context122']
    masks = {'false_negative': (labels == 1) & ~current,
             'false_positive': (labels == 0) & current,
             'night_cut_normal': (labels == 0) & (scores['context122'] >= night_cut)}
    for control in ('history142', 'calibrated123'):
        masks.update({control + '_' + key: value for key, value in
                      previous.exchange_masks(labels, flags[control], current).items()})
    mask = np.logical_or.reduce(list(masks.values()))
    return np.flatnonzero(mask), masks, flags


def identity_key(kind, index, numeric, categories, encoded, margin, leaves):
    if kind == 'raw95_numeric_plus5_categories':
        return numeric[index].astype('<f8').tobytes() + json.dumps(categories[index].tolist(),
            separators=(',', ':'), ensure_ascii=False).encode('utf-8')
    if kind == 'selected122_plus_raw_margin':
        return encoded[index].astype('<f4').tobytes() + margin[index:index + 1].astype('<f4').tobytes()
    if kind == 'selected122_tree_only':
        return encoded[index].astype('<f4').tobytes()
    if kind == 'native50_leaves_only':
        return leaves[index].astype('<i8').tobytes()
    if kind == 'native50_leaves_plus_raw_margin':
        return leaves[index].astype('<i8').tobytes() + margin[index:index + 1].astype('<f4').tobytes()
    raise ValueError('Unknown input identity definition')


def overlaps(labels, indices, kind, numeric, categories, encoded, margin, leaves):
    keys = [hashlib.sha256(identity_key(kind, int(i), numeric, categories, encoded, margin, leaves)).digest()
            for i in indices]
    wanted = {key: [0, []] for key in keys}
    for i in np.flatnonzero(labels == 0):
        key = hashlib.sha256(identity_key(kind, int(i), numeric, categories, encoded, margin, leaves)).digest()
        if key in wanted:
            value = wanted[key]
            value[0] += 1
            if len(value[1]) < 4:
                value[1].append(int(i))
    counts = np.empty(len(indices), dtype=np.int64)
    examples = np.full((len(indices), 3), -1, dtype=np.int64)
    for j, (index, key) in enumerate(zip(indices, keys, strict=True)):
        count, matches = wanted[key]
        counts[j] = count - int(labels[index] == 0)
        filtered = [i for i in matches if i != index][:3]
        examples[j, :len(filtered)] = filtered
    return counts, examples


def packed_paths(trees, encoded, names):
    n, rounds = len(encoded), len(trees)
    shape = (n, rounds, 3)
    result = {'path_lengths': np.zeros((n, rounds), dtype=np.int8),
        'path_nodes': np.full(shape, -1, dtype=np.int32),
        'path_features': np.full(shape, -1, dtype=np.int16),
        'path_values': np.zeros(shape, dtype=np.float32), 'path_cuts': np.zeros(shape, dtype=np.float32),
        'path_children': np.full(shape, -1, dtype=np.int32),
        'manual_leaf_ids': np.zeros((n, rounds), dtype=np.int64),
        'manual_leaf_values': np.zeros((n, rounds), dtype=np.float32)}
    columns = {name: i for i, name in enumerate(names)}
    for j, values in enumerate(encoded):
        ids, leaf_values, records = previous.traverse(trees, values, names)
        result['manual_leaf_ids'][j] = ids
        result['manual_leaf_values'][j] = leaf_values
        for t, path in enumerate(records):
            decisions = path['decisions']
            if len(decisions) > 3:
                raise ValueError('Frozen depth3 path exceeded')
            result['path_lengths'][j, t] = len(decisions)
            for k, decision in enumerate(decisions):
                result['path_nodes'][j, t, k] = decision['nodeid']
                result['path_features'][j, t, k] = columns[decision['feature']]
                result['path_values'][j, t, k] = decision['encoded_value']
                result['path_cuts'][j, t, k] = decision['encoded_cut']
                result['path_children'][j, t, k] = decision['child']
    return result


def core_fields(row, numeric, categories, processor):
    expected = [str(row['hour']), row['fund'], row['channel'],
                str(int(row['sender_bank'] == row['recipient_bank'])),
                str(datetime.strptime(row['event_date'], '%Y%m%d').weekday())]
    if categories.tolist() != expected:
        raise ValueError('Direct original time/fund/channel/institution/weekday differs')
    if not np.isfinite(row['amount']) or row['amount'] < 0:
        raise ValueError('Finite nonnegative original amount required')
    amount_columns = [name for name in processor['numeric_names'] if 'amount' in name]
    if 'amount_log' in amount_columns:
        value = numeric[processor['numeric_names'].index('amount_log')]
        if abs(float(value) - float(np.log1p(row['amount']))) > 1e-5:
            raise ValueError('Direct original amount log differs')
    return {'all_five_source_categories_compared': True, 'source_amount_validated': True,
            'direct_amount_context_columns': amount_columns,
            'source_amount_compared_to_context': 'amount_log' in amount_columns}


def categorical_statistics(categories, labels, kinds, weights, correction, gradient=None, hessian=None):
    groups = {'normal': labels == 0, 'positive': labels == 1}
    groups.update({k.decode(): (labels == 1) & (kinds == k) for k in np.unique(kinds[labels == 1])})
    result = {}
    for j, name in enumerate(v3.read(candidate.adapter.declared.OUTPUT)['category_names']):
        result[name] = {}
        for code in np.unique(categories[:, j]):
            field = categories[:, j] == code
            points = {}
            for group, mask in groups.items():
                chosen = field & mask
                count = int(chosen.sum())
                points[group] = {'rows': count, 'weight_sum': float(weights[chosen].sum(dtype=np.float64)),
                    'context': previous.summary(correction[chosen]) if count else None}
                if gradient is not None:
                    points[group].update(gradient_sum=float(gradient[chosen].sum(dtype=np.float64)),
                                         hessian_sum=float(hessian[chosen].sum(dtype=np.float64)))
            result[name][str(code)] = points
    return result


def contribution_summary(contributions, names, labels, kinds, indices, masks):
    groups = {'all_detailed': np.ones(len(indices), dtype=bool)}
    groups.update({name: mask[indices] for name, mask in masks.items()})
    groups.update({k.decode(): (labels[indices] == 1) & (kinds[indices] == k)
                   for k in np.unique(kinds[labels == 1])})
    result = {}
    for name, mask in groups.items():
        if mask.any():
            means = contributions[mask].mean(axis=0, dtype=np.float64)
            result[name] = {'rows': int(mask.sum()),
                'mean_feature_contributions': dict(zip(names + ['<bias>'], map(float, means), strict=True))}
    return result


def load(plan=None):
    plan = protocol.specification() if plan is None else plan
    data = candidate.source.load_data()
    _, nf, af, yf, tf, nd, ad, yd, td, controls, original, processor = data
    record = v3.read(candidate.REPORT)
    candidate.v3.old.verify_resume(candidate.signature(original), record)
    candidate.verify_parts(record)
    saved = candidate.source.load_processor(v3.ROOT / record['processor_path'], record['processor_sha256'])
    if not candidate.baseline.context.same_preprocessor(processor, saved):
        raise ValueError('Original full past preprocessing changed')
    selection = v3.read(candidate.SELECTION)
    candidate.adapter.validate_selection(selection, saved, record['processor_sha256'])
    mf, md = nf[:, 0].astype(np.float32), nd[:, 0].astype(np.float32)
    weights = candidate.baseline.linear.past_weights(yf, tf).astype(np.float32)
    b = candidate.source_scalar(record, mf, yf, tf, weights)
    train, fu, fs = native.matrix(nf, af, saved, selection, mf, b, yf, weights)
    dev, du, ds = native.matrix(nd, ad, saved, selection, md, b)
    if (fs['full_encoded_sha256'] != record['matrix_signature']['full_encoded_sha256']
            or fs['selected_encoded_sha256'] != record['matrix_signature']['selected_encoded_sha256']
            or ds != record['development_matrix_signature'] or fu != record['fit_unknown_categories']
            or du != record['development_unknown_categories']):
        raise ValueError('Entire original/selected encoded source differs')
    model = candidate.adapter.restore(candidate.ARTIFACT, record['artifact_sha256'], record['signature'],
        record['scalar_sha256'], saved, record['processor_sha256'], selection, record['selection_sha256'], 50)
    return plan, data, record, model, train, dev, mf, md, weights, b


def verify_completed(record):
    if (record['protocol_sha256'] != v3.old.digest(protocol.OUTPUT)
            or record['audit_code_sha256'] != v3.old.digest(__file__)
            or record['candidate_record_sha256'] != v3.old.digest(candidate.REPORT)):
        raise ValueError('Completed residual bindings changed')
    for name in ('case_arrays', 'source_ids'):
        if v3.old.digest(v3.ROOT / record[name + '_path']) != record[name + '_sha256']:
            raise ValueError('Completed residual arrays changed')


def run():
    if candidate.baseline.experiment.stopped():
        return
    plan = protocol.specification()
    if REPORT.exists():
        saved = v3.read(REPORT)
        verify_completed(saved)
        print(json.dumps({'completed_audit_not_repeated': True, 'new_research_fits': 0}), flush=True)
        return
    started = time.monotonic()
    plan, data, record, model, train, dev, mf, md, weights, b = load(plan)
    _, nf, af, yf, tf, nd, ad, yd, td, controls, original, processor = data
    fit_scores, fit_delta, fit_numeric = native.scores(model, train, mf, b)
    current, delta, numeric = native.scores(model, dev, md, b)
    if not np.array_equal(current, np.load(candidate.SCORES, allow_pickle=False)):
        raise ValueError('All saved candidate scores differ')
    scores = {'history142': controls['history142'],
              'scalar_only': expit(md.astype(np.float64) + b),
              'calibrated123': np.load(candidate.old.SCORES, allow_pickle=False), 'context122': current}
    metrics = {name: candidate.baseline.experiment.peer.history.diagnostic(yd, td, values, plan['targets'])
               for name, values in scores.items()}
    cut = record['night_common_threshold_optimistic_bound']['inclusive_threshold_for_required_diagnostic_only']
    indices, masks, flags = cases(yd, td, scores, metrics, cut)
    if (int(masks['false_negative'].sum()) != 449 or int(masks['false_positive'].sum()) != 65
            or int(masks['night_cut_normal'].sum()) != 575):
        raise ValueError('Frozen complete residual/night populations differ')
    fit_ids, dev_ids, raw_cases, source = previous.source_order(yf, tf, yd, td, indices)
    with np.load(previous.SOURCE_IDS, allow_pickle=False) as old_ids:
        if (not np.array_equal(fit_ids, old_ids['past_oof_rowids'])
                or not np.array_equal(dev_ids, old_ids['development_rowids'])):
            raise ValueError('Signed previous source identity arrays differ')
    core_evidence = None
    for i in indices:
        core_evidence = core_fields(raw_cases[int(i)], nd[i], ad[i], processor)
    zero_dev = xgb.DMatrix(dev.get_data(), base_margin=np.zeros_like(md),
        feature_names=dev.feature_names, feature_types=dev.feature_types, nthread=8)
    all_leaves = model.predict(zero_dev, pred_leaf=True).astype(np.int64)
    encoded = dev.get_data().toarray().astype(np.float32)
    trees, structure = previous.tree_structure(model, processor)
    packed = packed_paths(trees, encoded[indices], dev.feature_names)
    if not np.array_equal(packed['manual_leaf_ids'], all_leaves[indices]):
        raise ValueError('Every manual path/native leaf differs')
    path_error = float(np.max(np.abs(packed['manual_leaf_values'].sum(axis=1, dtype=np.float64) - delta[indices])))
    case_matrix = zero_dev.slice(indices.astype(np.int32))
    contributions = model.predict(case_matrix, pred_contribs=True, approx_contribs=False)
    contrib_error = float(np.max(np.abs(contributions.sum(axis=1, dtype=np.float64) - delta[indices])))
    if max(path_error, contrib_error) > plan['numeric_tolerance']:
        raise ValueError('Native/manual/contribution sum exceeds unchanged tolerance')
    arrays = {'development_indices': indices, 'source_rowids': dev_ids[indices],
        'numeric': nd[indices], 'categories': ad[indices], 'encoded_selected122': encoded[indices],
        'raw_margin': md[indices], 'b': np.asarray([b]), 'context': delta[indices],
        'native_leaf_ids': all_leaves[indices], 'native_feature_contributions': contributions, **packed}
    overlap_summary = {}
    for kind in plan['identity_rules']:
        counts, examples = overlaps(yd, indices, kind, nd, ad, encoded, md, all_leaves)
        arrays['overlap_' + kind] = counts
        arrays['examples_' + kind] = examples
        group = {}
        for label, mask in {**masks, 'night_positive': (yd == 1) & (td == b'7.0'),
                            'concurrent_positive': (yd == 1) & (td == b'4.0')}.items():
            chosen = mask[indices]
            if chosen.any():
                group[label] = {'rows': int(chosen.sum()), 'with_distinct_normal_match': int((counts[chosen] > 0).sum()),
                    'normal_match_counts': previous.summary(counts[chosen])}
        overlap_summary[kind] = group
    for name, value in scores.items():
        arrays['scores_' + name] = value[indices]
        arrays['normal_at_or_above_' + name] = previous.negative_ranks(yd, value)[indices]
        normal = np.sort(value[yd == 0])
        arrays['normal_exact_score_ties_' + name] = (np.searchsorted(normal, value[indices], side='right')
                                                    - np.searchsorted(normal, value[indices], side='left'))
    p = candidate.old.mechanism.probabilities_before(None, train, 0)
    g, h = candidate.old.mechanism.derivatives(p, train.get_label(), train.get_weight())
    distribution = {'past': categorical_statistics(af, yf, tf, weights, fit_delta, g, h),
                    'development': categorical_statistics(ad, yd, td, np.ones(len(yd)), delta)}
    root_decoded = {name: {**previous.feature_info(name, processor), 'root_count': count}
                    for name, count in structure['root_features'].items()}
    for item in root_decoded.values():
        if item.get('field') == 'fund_code':
            item['project_code_meaning'] = FUND_MEANINGS.get(item['value'])
    mask_counts = {name: {'rows': int(mask.sum()),
        'positive_types': {k.decode(): int((mask & (td == k)).sum()) for k in np.unique(td[yd == 1])}}
                   for name, mask in masks.items()}
    goal_checks = {}
    for name, values in scores.items():
        total, eligible = candidate.direct.direct_goal(yd, td, values, plan['targets'])
        goal_checks[name] = {'distinct_thresholds_checked': total, 'eligible_thresholds': eligible}
    previous.save_npz(ARRAYS, arrays)
    previous.save_npz(SOURCE_IDS, {'past_oof_rowids': fit_ids, 'development_rowids': dev_ids})
    output = {'stage': 'context122_residual_audit_completed', 'new_research_fits': 0,
        'protocol_sha256': v3.old.digest(protocol.OUTPUT), 'audit_code_sha256': v3.old.digest(__file__),
        'candidate_record_sha256': v3.old.digest(candidate.REPORT),
        'case_arrays_path': ARRAYS.relative_to(v3.ROOT).as_posix(), 'case_arrays_sha256': v3.old.digest(ARRAYS),
        'source_ids_path': SOURCE_IDS.relative_to(v3.ROOT).as_posix(), 'source_ids_sha256': v3.old.digest(SOURCE_IDS),
        'cases': [{'development_index': int(i), 'source': raw_cases[int(i)],
                   'memberships': [name for name, mask in masks.items() if mask[i]]} for i in indices],
        'case_count': len(indices), 'case_masks': mask_counts, 'score_metrics': metrics,
        'past_positive_types': {k.decode(): int(((yf == 1) & (tf == k)).sum()) for k in np.unique(td[yd == 1])},
        'development_positive_types': {k.decode(): int(((yd == 1) & (td == k)).sum()) for k in np.unique(td[yd == 1])},
        'tree_structure': structure, 'decoded_roots': root_decoded, 'source_mapping': source,
        'direct_detailed_core_fields_checked': True, 'all_manual_native_leaf_ids_exact': True,
        'core_field_evidence': core_evidence,
        'manual_leaf_sum_max_error': path_error, 'native_contribution_sum_max_error': contrib_error,
        'native_paths_checked': len(indices) * 50, 'numeric_training': fit_numeric, 'numeric_development': numeric,
        'exact_overlap': overlap_summary, 'categorical_distribution': distribution,
        'native_contribution_groups': contribution_summary(contributions, dev.feature_names, yd, td, indices, masks),
        'night_cut': {'threshold': cut, 'normal_rows': int(masks['night_cut_normal'].sum()),
            'night_detected': int(((yd == 1) & (td == b'7.0') & (current >= cut)).sum()),
            'all_type_detected': {k.decode(): int(((yd == 1) & (td == k) & (current >= cut)).sum())
                                  for k in np.unique(td[yd == 1])},
            'normal_categories': categorical_statistics(ad[masks['night_cut_normal']], yd[masks['night_cut_normal']],
                td[masks['night_cut_normal']], np.ones(int(masks['night_cut_normal'].sum())), delta[masks['night_cut_normal']])},
        'all_subtype_coverage_bounds': {name: previous.summaries.subtype_evidence(yd, td, value, plan['targets'], 550)
                                       for name, value in scores.items()},
        'first_fold_target_existence': goal_checks, 'independent_features_regenerated': False,
        'independent_fraud_validation': False, 'causal_feature_ablation': False,
        'runtime_model_changed': False, 'common_policy_selected': False, 'operational_release_ready': False,
        'seconds': round(time.monotonic() - started, 3)}
    v3.old.write_json(REPORT, output)
    print(json.dumps({'case_count': len(indices), 'native_paths': len(indices) * 50,
        'decoded_roots': root_decoded, 'night_cut': {k: output['night_cut'][k] for k in ('normal_rows', 'night_detected')},
        'exact_complete_input_overlap': overlap_summary['selected122_plus_raw_margin'],
        'manual_leaf_sum_max_error': path_error, 'contribution_sum_max_error': contrib_error,
        'new_research_fits': 0, 'seconds': output['seconds']}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
