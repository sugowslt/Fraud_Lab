"""Trace saved contextual ranking losses without fitting or altering a model."""
from collections import defaultdict
import hashlib
import itertools
import json
import math
import sqlite3
import time

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

import bank_peer_fusion_calibrated_diagnostic_protocol as protocol
import audit_bank_peer_fusion_failure as summaries
import select_bank_capacity_policy as goal

candidate, v3 = protocol.candidate, protocol.v3
REPORT = v3.ROOT / 'reports/bank_peer_fusion_calibrated_ranking_audit.json'
CASE_ARRAYS = v3.ROOT / 'data/.bank-peer-fusion-cache/calibrated50-ranking-cases.npz'
SOURCE_IDS = CASE_ARRAYS.with_name('calibrated50-ranking-source-ids.npz')


def summary(values):
    a = np.asarray(values)
    if not len(a):
        return {'rows': 0}
    if a.ndim != 1 or not np.isfinite(a).all():
        raise ValueError('Finite one-dimensional diagnostic values required')
    return {'rows': len(a), 'quantiles_0_25_50_75_100': np.quantile(a, [0., .25, .5, .75, 1.]).tolist(),
            'mean': float(a.mean())}


def flags(scores, diagnostic):
    p = diagnostic['policy']
    return scores >= p['threshold'] if p['feasible'] else np.zeros(len(scores), dtype=bool)


def negative_ranks(labels, scores):
    if (labels.ndim != 1 or scores.shape != labels.shape or not np.isin(labels, [0, 1]).all()
            or not np.isfinite(scores).all()):
        raise ValueError('Aligned finite inclusive ranks required')
    normal = np.sort(scores[labels == 0])
    return len(normal) - np.searchsorted(normal, scores, side='left')


def exchange_masks(labels, before, after):
    if (labels.shape != before.shape or labels.shape != after.shape or before.dtype != bool
            or after.dtype != bool or not np.isin(labels, [0, 1]).all()):
        raise ValueError('Aligned binary exchange required')
    return {'lost_positive': (labels == 1) & before & ~after,
            'recovered_positive': (labels == 1) & ~before & after,
            'new_false_positive': (labels == 0) & ~before & after,
            'removed_false_positive': (labels == 0) & before & ~after}


def ordered_daily(rows):
    """The existing cache groups each day's rows by first-seen institution/sender."""
    for _, daily in itertools.groupby(rows, key=lambda r: r['event_date']):
        grouped = defaultdict(list)
        for row in daily:
            grouped[(row['sender_bank'], row['sender'])].append(row)
        for sender_rows in grouped.values():
            yield from sender_rows


def source_order(yf, tf, yd, td, case_indices):
    builder = candidate.baseline.experiment.peer.builder
    meta = v3.read(builder.CACHE / 'complete.json')
    stage = candidate.v3.old.base.CACHE / 'stage.sqlite'
    if not stage.is_file():
        raise ValueError('Existing normalized source cache required; no implicit rebuild')
    con = sqlite3.connect(f'file:{stage.as_posix()}?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    fit_ids, dev_ids, cases = [], [], {}
    case_indices = set(int(i) for i in case_indices)
    identity = hashlib.sha256()
    fit_index = dev_index = total = warmup = 0
    try:
        rows = con.execute('SELECT rowid,* FROM events WHERE event_date<=? ORDER BY event_date,rowid', ('20231231',))
        for row in ordered_daily(rows):
            rowid, day = int(row['rowid']), row['event_date']
            identity.update(np.asarray([rowid], dtype='<i8').tobytes())
            if day < '20211001':
                warmup += 1
            elif day < '20220101':
                if (fit_index >= len(yf) or row['label'] != int(yf[fit_index])
                        or row['anomaly_type'].encode() != tf[fit_index]):
                    raise ValueError('Exact past source label/type ordering differs')
                fit_ids.append(rowid)
                fit_index += 1
            elif day <= '20220331':
                if (dev_index >= len(yd) or row['label'] != int(yd[dev_index])
                        or row['anomaly_type'].encode() != td[dev_index]):
                    raise ValueError('Exact development source label/type ordering differs')
                dev_ids.append(rowid)
                if dev_index in case_indices:
                    cases[dev_index] = {**dict(row), 'source_global_order_index': total,
                                        'development_index': dev_index}
                dev_index += 1
            total += 1
    finally:
        con.close()
    if (identity.hexdigest() != meta['ordered_source_identity_sha256'] or total != meta['rows']
            or fit_index != len(yf) or dev_index != len(yd) or warmup != 92369
            or set(cases) != case_indices):
        raise ValueError('Full source order, prefix populations or changed cases differ')
    return np.asarray(fit_ids, dtype=np.int64), np.asarray(dev_ids, dtype=np.int64), cases, {
        'stage_path': stage.relative_to(v3.ROOT).as_posix(),
        'peer_completion_path': (builder.CACHE / 'complete.json').relative_to(v3.ROOT).as_posix(),
        'peer_completion_sha256': v3.old.digest(builder.CACHE / 'complete.json'),
        'full_ordered_source_identity_sha256': identity.hexdigest(), 'full_past_source_rows': total,
        'past_oof_rows': fit_index, 'first_development_rows': dev_index,
        'warmup_rows_preserved': warmup, 'source_read_end': '20231231', 'read_only_sqlite': True,
        'not_original_csv_line_numbers': True}


def feature_info(name, processor):
    if name in processor['numeric_names']:
        return {'kind': 'numeric', 'field': name}
    for field, vocabulary in zip(processor['category_names'], processor['vocabularies'], strict=True):
        prefix = field + '__onehot_'
        if name.startswith(prefix):
            i = int(name[len(prefix):])
            if 0 <= i < len(vocabulary):
                return {'kind': 'category_onehot', 'field': field, 'value': str(vocabulary[i])}
    raise ValueError('Unbound encoded tree feature')


def tree_structure(model, processor):
    trees = [json.loads(t) for t in model.get_dump(dump_format='json', with_stats=True)]
    feature_counts, roots = defaultdict(int), defaultdict(int)
    leaves = splits = 0
    for tree in trees:
        if 'split' in tree:
            roots[tree['split']] += 1
        stack = [tree]
        while stack:
            node = stack.pop()
            if 'leaf' in node:
                leaves += 1
            else:
                feature_info(node['split'], processor)
                splits += 1
                feature_counts[node['split']] += 1
                stack.extend(node['children'])
    return trees, {'trees': len(trees), 'leaves': leaves, 'split_nodes': splits,
        'root_features': dict(sorted(roots.items())), 'split_features': dict(sorted(feature_counts.items())),
        'decoded_split_features': {name: feature_info(name, processor) for name in sorted(feature_counts)}}


def traverse(trees, values, names):
    if (values.dtype != np.float32 or values.shape != (len(names),) or not np.isfinite(values).all()
            or len(set(names)) != len(names)):
        raise ValueError('Explicit finite dense float32 named tree row required')
    indices = {name: i for i, name in enumerate(names)}
    path_records, leaf_ids, leaf_values = [], [], []
    for tree in trees:
        node, path = tree, []
        while 'leaf' not in node:
            name = node['split']
            threshold = float(np.float32(node['split_condition']))
            value = float(values[indices[name]])
            child = node['yes'] if value < threshold else node['no']
            path.append({'nodeid': node['nodeid'], 'feature': name, 'encoded_value': value,
                         'encoded_cut': threshold, 'child': child})
            children = {n['nodeid']: n for n in node['children']}
            if child not in children:
                raise ValueError('Tree decision child is missing')
            node = children[child]
        leaf_ids.append(int(node['nodeid']))
        leaf_values.append(float(np.float32(node['leaf'])))
        path_records.append({'tree': len(path_records), 'decisions': path,
                             'leaf_id': leaf_ids[-1], 'leaf_value': leaf_values[-1]})
    return np.asarray(leaf_ids, dtype=np.int64), np.asarray(leaf_values, dtype=np.float64), path_records


def population(labels, kinds, raw, b, correction, original, targets, weights=None):
    stage_scores = {'original_history142': original, 'float32_margin_only': expit(raw.astype(np.float64)),
                    'scalar_only': expit(raw.astype(np.float64) + b),
                    'full_context': expit(raw.astype(np.float64) + b + correction)}
    order = np.argsort(raw, kind='stable')
    scalar_inversions = int((np.diff(stage_scores['scalar_only'][order]) < 0).sum())
    if scalar_inversions:
        raise ValueError('Constant intercept changed clipped-margin order')
    metrics = {name: candidate.baseline.experiment.peer.history.diagnostic(labels, kinds, scores, targets)
               for name, scores in stage_scores.items()}
    ranks = {name: negative_ranks(labels, scores) for name, scores in stage_scores.items()}
    groups = {'normal': labels == 0, 'positive': labels == 1}
    groups.update({kind.decode(): (labels == 1) & (kinds == kind) for kind in np.unique(kinds[labels == 1])})
    summaries_by_group = {}
    for name, mask in groups.items():
        if not mask.any():
            continue
        before, after = raw.astype(np.float64)[mask] + b, raw.astype(np.float64)[mask] + b + correction[mask]
        yy = labels[mask].astype(np.float64)
        loss_before, loss_after = np.logaddexp(0., before) - yy * before, np.logaddexp(0., after) - yy * after
        row = {'rows': int(mask.sum()), 'context_correction': summary(correction[mask]),
               'negative_context_rows': int((correction[mask] < -1e-5).sum()),
               'positive_context_rows': int((correction[mask] > 1e-5).sum()),
               'unweighted_loss_scalar': float(loss_before.mean()), 'unweighted_loss_full': float(loss_after.mean()),
               'negative_ranks_by_stage': {s: summary(r[mask]) for s, r in ranks.items()},
               'normal_rank_worsened_by_context': int((ranks['full_context'][mask] > ranks['scalar_only'][mask]).sum()),
               'normal_rank_improved_by_context': int((ranks['full_context'][mask] < ranks['scalar_only'][mask]).sum())}
        if weights is not None:
            ww = weights[mask].astype(np.float64)
            row.update(weight_sum=float(ww.sum()),
                       weighted_loss_scalar=float(np.dot(ww, loss_before) / ww.sum()),
                       weighted_loss_full=float(np.dot(ww, loss_after) / ww.sum()))
        summaries_by_group[name] = row
    scalar_flags = flags(stage_scores['scalar_only'], metrics['scalar_only'])
    transformed_flags = stage_scores['full_context'] >= metrics['scalar_only']['policy']['threshold'] \
        if metrics['scalar_only']['policy']['feasible'] else np.zeros(len(labels), dtype=bool)
    full_flags = flags(stage_scores['full_context'], metrics['full_context'])
    decomposition = {name: {key: int(mask.sum()) for key, mask in exchange_masks(labels, a, z).items()}
        for name, a, z in [('score_change_at_scalar_threshold', scalar_flags, transformed_flags),
                           ('threshold_change_on_full_scores', transformed_flags, full_flags),
                           ('net_scalar_to_full', scalar_flags, full_flags)]}
    return stage_scores, ranks, {'metrics': metrics, 'groups': summaries_by_group,
        'score_ties': {name: {'unique_values': int(len(np.unique(scores))),
                             'rows_in_nonunique_values': int(sum(n for n in np.unique(scores, return_counts=True)[1] if n > 1))}
                       for name, scores in stage_scores.items()},
        'maximum_original_vs_margin_probability_difference': float(np.max(np.abs(original - stage_scores['float32_margin_only']))),
        'scalar_adjacent_order_inversions': scalar_inversions,
        'margin_scalar_diagnostic_flags_equal': bool(np.array_equal(flags(stage_scores['float32_margin_only'], metrics['float32_margin_only']), scalar_flags)),
        'threshold_decomposition_diagnostic_not_causal': decomposition}


def load():
    plan = protocol.specification()
    data = candidate.source.load_data()
    _, nf, af, yf, tf, nd, ad, yd, td, controls, original, processor = data
    record = v3.read(candidate.REPORT)
    expected = {'protocol_sha256': v3.old.digest(candidate.protocol.OUTPUT), 'source_signature': original,
                'base_heads': original['base_heads'], 'code_sha256': v3.old.digest(candidate.__file__),
                'xgboost_version': candidate.xgb.__version__, 'scipy_version': candidate.scipy.__version__}
    v3.old.verify_resume(expected, record)
    candidate.verify_parts(record)
    saved = candidate.source.load_processor(candidate.PROCESSOR, record['processor_sha256'])
    if not candidate.baseline.context.same_preprocessor(saved, processor):
        raise ValueError('Unchanged original past preprocessing required')
    b = v3.read(candidate.SCALAR)['b']
    weights = candidate.baseline.linear.past_weights(yf, tf).astype(np.float32)
    mf, md = nf[:, 0].astype(np.float32), nd[:, 0].astype(np.float32)
    train, fu, fs = candidate.prepare(nf, af, processor, raw_margin=mf, b=b, labels=yf, weights=weights)
    dev, du, ds = candidate.prepare(nd, ad, processor, raw_margin=md, b=b)
    if (fs != record['matrix_signature']['fit_encoded_sha256'] or ds != record['development_encoded_sha256']
            or fu != record['fit_unknown_categories'] or du != record['development_unknown_categories']):
        raise ValueError('Signed original matrix and row alignment differ')
    model = candidate.restore(candidate.CHECKPOINT, record['checkpoint_sha256'], expected,
        record['scalar_sha256'], processor, record['processor_sha256'], 50)
    return plan, data, record, model, train, dev, mf, md, weights, b


def tree_outputs(model, matrix):
    csr = matrix.get_data()
    if csr.nnz != matrix.num_row() * matrix.num_col():
        raise ValueError('Explicit dense encoded values required for manual-path audit; no missing-as-zero substitution')
    zero = candidate.xgb.DMatrix(csr, base_margin=np.zeros(matrix.num_row(), dtype=np.float32),
                                 feature_names=matrix.feature_names, feature_types=matrix.feature_types, nthread=8)
    delta = model.predict(zero, output_margin=True).astype(np.float64)
    leaf = model.predict(zero, pred_leaf=True)
    if leaf.shape != (matrix.num_row(), 50) or not np.isfinite(leaf).all() or not (leaf == np.floor(leaf)).all():
        raise ValueError('Exact all50 native leaf IDs required')
    return zero, delta, leaf.astype(np.int64)


def save_npz(path, arrays):
    if path.exists():
        raise ValueError('Preserve existing audit arrays; no overwrite')
    if any(np.asarray(a).dtype.kind == 'O' for a in arrays.values()):
        raise ValueError('Pickle-free audit arrays required')
    temporary = path.with_name(path.stem + '.tmp.npz')
    np.savez(temporary, **arrays)
    temporary.replace(path)


def run():
    if candidate.baseline.experiment.stopped():
        return
    if REPORT.exists():
        raise ValueError('Preserve completed no-fit audit; use verifier')
    started = time.monotonic()
    plan, data, record, model, train, dev, mf, md, weights, b = load()
    _, nf, af, yf, tf, nd, ad, yd, td, controls, signature, processor = data
    zero_fit, fit_delta, fit_leaves = tree_outputs(model, train)
    zero_dev, dev_delta, dev_leaves = tree_outputs(model, dev)
    from_fit = signature['base_heads']['past_oof']['models']['history142']
    original_fit = np.load(v3.ROOT / from_fit['score_path'], allow_pickle=False)
    if original_fit.shape != yf.shape:
        raise ValueError('Original past OOF probability source differs')
    fit_scores, fit_ranks, fit_report = population(yf, tf, mf, b, fit_delta, original_fit, plan['targets'], weights)
    dev_scores, dev_ranks, dev_report = population(yd, td, md, b, dev_delta, controls['history142'], plan['targets'])
    saved_scores = np.load(candidate.SCORES, allow_pickle=False)
    if (not np.array_equal(dev_scores['full_context'], saved_scores)
            or any(dev_report['metrics']['full_context'][key] != record[key] for key in ('ap', 'policy', 'diagnostic'))):
        raise ValueError('Saved full candidate predictions and diagnostic differ')
    old_flags = flags(dev_scores['original_history142'], dev_report['metrics']['original_history142'])
    full_flags = flags(saved_scores, dev_report['metrics']['full_context'])
    masks = exchange_masks(yd, old_flags, full_flags)
    indices = np.flatnonzero(np.logical_or.reduce(list(masks.values())))
    trees, structure = tree_structure(model, processor)
    print(json.dumps({'changed_alert_cases': len(indices), 'tree_split_features': structure['split_features'],
                      'new_models_fit': 0}), flush=True)
    if candidate.baseline.experiment.stopped():
        return
    fit_ids, dev_ids, source_cases, source_evidence = source_order(yf, tf, yd, td, indices)
    case_matrix = zero_dev.slice(indices.astype(np.int32))
    case_values = case_matrix.get_data().toarray().astype(np.float32)
    contributions = model.predict(case_matrix, pred_contribs=True, approx_contribs=False)
    if contributions.shape != (len(indices), 124) or not np.isfinite(contributions).all():
        raise ValueError('Exact native feature contribution schema differs')
    contrib_error = float(np.max(np.abs(contributions.sum(axis=1, dtype=np.float64) - dev_delta[indices]), initial=0))
    if contrib_error > plan['numeric_tolerance']:
        raise ValueError('Native contributions do not reconstruct context output')
    cases, path_gap = [], 0.
    for j, index in enumerate(indices):
        leaf_ids, leaves, paths = traverse(trees, case_values[j], dev.feature_names)
        if not np.array_equal(leaf_ids, dev_leaves[index]):
            raise ValueError('Every manual tree path must equal native leaf IDs')
        path_gap = max(path_gap, abs(float(leaves.sum()) - dev_delta[index]))
        groups = [name for name, mask in masks.items() if mask[index]]
        attribution = sorted(zip(dev.feature_names, contributions[j, :-1].astype(np.float64), strict=True),
                             key=lambda pair: (-abs(pair[1]), pair[0]))
        scalar_policy = dev_report['metrics']['scalar_only']['policy']
        scalar_alert = flags(dev_scores['scalar_only'], dev_report['metrics']['scalar_only'])[index]
        crossed = bool(scalar_policy['feasible'] and saved_scores[index] >= scalar_policy['threshold'])
        cases.append({'development_index': int(index), 'source': source_cases[int(index)], 'exchange': groups,
            'type': td[index].decode(), 'label': int(yd[index]),
            'scores': {name: float(values[index]) for name, values in dev_scores.items()},
            'normal_rows_at_or_above': {name: int(values[index]) for name, values in dev_ranks.items()},
            'raw_margin': float(md[index]), 'b': b, 'context_output': float(dev_delta[index]),
            'alerts': {'original': bool(old_flags[index]), 'scalar': bool(scalar_alert),
                       'full_at_scalar_threshold': crossed, 'full_at_own_threshold': bool(full_flags[index])},
            'native_contribution_bias': float(contributions[j, -1]),
            'native_largest_feature_contributions': [{'feature': name, 'value': float(value),
                **feature_info(name, processor)} for name, value in attribution[:10]],
            'all50_manual_tree_paths': paths})
    if path_gap > plan['numeric_tolerance']:
        raise ValueError('Manual float32 leaf sum exceeds native context tolerance')
    subtype_bounds = {name: summaries.subtype_evidence(yd, td, value, plan['targets'], 550)
                      for name, value in dev_scores.items()}
    feasibility = {}
    for name, value in dev_scores.items():
        check = goal.eligible_policy(yd, td, value, plan['targets'])
        feasibility[name] = {'distinct_thresholds_checked': check['distinct_thresholds_checked'],
                             'eligible_thresholds': check['eligible_thresholds'],
                             'first_fold_four_targets_feasible': check['selected'] is not None,
                             'common_policy_selected': False, 'not_pooled_independent_validation': True}
    exchanges = {key: {'rows': int(mask.sum()),
                 'positive_types': {t.decode(): int((mask & (td == t)).sum()) for t in np.unique(td[yd == 1])}}
                 for key, mask in masks.items()}
    for key, value in exchanges.items():
        if value != record['same_fold_changes']['history142'][key]:
            raise ValueError('Every original lost/recovered/false-positive case must agree')
    save_npz(SOURCE_IDS, {'past_oof_rowids': fit_ids, 'development_rowids': dev_ids})
    save_npz(CASE_ARRAYS, {'development_indices': indices, 'source_rowids': dev_ids[indices],
        'numeric': nd[indices], 'categories': ad[indices], 'encoded': case_values,
        'raw_margin': md[indices], 'b': np.asarray([b]), 'context': dev_delta[indices],
        'native_leaf_ids': dev_leaves[indices], 'native_feature_contributions': contributions})
    output = {'stage': 'calibrated_ranking_path_audit_completed', 'protocol_sha256': v3.old.digest(protocol.OUTPUT),
        'audit_code_sha256': v3.old.digest(__file__), 'candidate_record_sha256': v3.old.digest(candidate.REPORT),
        'candidate_signature': record['signature'], 'new_models_fit': 0,
        'past_population': fit_report, 'development_population': dev_report,
        'tree_structure': structure, 'source_mapping': source_evidence, 'cases': cases,
        'alert_exchanges_from_original': exchanges, 'all_subtype_coverage_bounds': subtype_bounds,
        'first_fold_target_existence': feasibility,
        'manual_native_leaf_ids_exact': True, 'manual_leaf_sum_max_error': path_gap,
        'native_contribution_sum_max_error': contrib_error,
        'case_arrays_path': CASE_ARRAYS.relative_to(v3.ROOT).as_posix(), 'case_arrays_sha256': v3.old.digest(CASE_ARRAYS),
        'source_ids_path': SOURCE_IDS.relative_to(v3.ROOT).as_posix(), 'source_ids_sha256': v3.old.digest(SOURCE_IDS),
        'all_changed_alert_rows_included': True, 'future_training_labels_used': False,
        'runtime_model_changed': False, 'common_policy_selected': False,
        'independent_features_regenerated': False, 'independent_fraud_validation': False,
        'operational_release_ready': False, 'seconds': round(time.monotonic() - started, 3)}
    v3.old.write_json(REPORT, output)
    print(json.dumps({'stage': output['stage'], 'seconds': output['seconds'], 'cases': len(cases),
        'tree_structure': structure, 'alert_exchanges': exchanges,
        'threshold_decomposition': dev_report['threshold_decomposition_diagnostic_not_causal'],
        'full_first_fold_four_targets_feasible': feasibility['full_context']['first_fold_four_targets_feasible'],
        'manual_leaf_sum_max_error': path_gap, 'native_contribution_sum_max_error': contrib_error}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
