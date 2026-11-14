"""Direct raw-row, native-path and byte-key verification without learning."""
import json
import sqlite3
import numpy as np
from threadpoolctl import threadpool_limits
import xgboost as xgb

import audit_bank_peer_fusion_residual as audit

v3, candidate, previous = audit.v3, audit.candidate, audit.previous
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_residual_verification.json'


def independent_key(kind, i, numeric, categories, encoded, margin, leaves):
    if kind.startswith('raw95'):
        return np.asarray(numeric[i], dtype='<f8').tobytes() + json.dumps(
            list(categories[i]), ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    values = leaves[i] if kind.startswith('native50') else encoded[i]
    key = np.asarray(values, dtype='<i8' if kind.startswith('native50') else '<f4').tobytes()
    if kind in ('selected122_plus_raw_margin', 'native50_leaves_plus_raw_margin'):
        key += np.asarray([margin[i]], dtype='<f4').tobytes()
    return key


def direct_overlaps(labels, indices, kind, numeric, categories, encoded, margin, leaves):
    wanted = {independent_key(kind, int(i), numeric, categories, encoded, margin, leaves): [0, []]
              for i in indices}
    for i, label in enumerate(labels):
        if label == 0:
            key = independent_key(kind, i, numeric, categories, encoded, margin, leaves)
            value = wanted.get(key)
            if value is not None:
                value[0] += 1
                if len(value[1]) < 4:
                    value[1].append(i)
    counts, examples = [], np.full((len(indices), 3), -1, dtype=np.int64)
    for j, i in enumerate(indices):
        count, matches = wanted[independent_key(kind, int(i), numeric, categories, encoded, margin, leaves)]
        counts.append(count - int(labels[i] == 0))
        matches = [m for m in matches if m != i][:3]
        examples[j, :len(matches)] = matches
    return np.asarray(counts, dtype=np.int64), examples


def verify_paths(trees, values, names, arrays):
    lookup = {name: i for i, name in enumerate(names)}
    maximum_gap, checked = 0., 0
    for j, row in enumerate(values):
        total = 0.
        for t, tree in enumerate(trees):
            node, depth = tree, 0
            while 'leaf' not in node:
                if depth >= 3:
                    raise ValueError('Manual path exceeds frozen depth')
                feature = lookup[node['split']]
                cut = np.float32(node['split_condition'])
                child = node['yes'] if row[feature] < cut else node['no']
                expected = (node['nodeid'], feature, row[feature], cut, child)
                stored = tuple(arrays[key][j, t, depth] for key in
                    ('path_nodes', 'path_features', 'path_values', 'path_cuts', 'path_children'))
                if expected != stored:
                    raise ValueError('Every saved selected split value/cut/child must match')
                node = next(c for c in node['children'] if c['nodeid'] == child)
                depth += 1
            if (arrays['path_lengths'][j, t] != depth or arrays['manual_leaf_ids'][j, t] != node['nodeid']
                    or arrays['native_leaf_ids'][j, t] != node['nodeid']
                    or arrays['manual_leaf_values'][j, t] != np.float32(node['leaf'])):
                raise ValueError('Native/manual leaf or path length differs')
            for key in ('path_nodes', 'path_features', 'path_children'):
                if np.any(arrays[key][j, t, depth:] != -1):
                    raise ValueError('Unused path identifiers must be padded explicitly')
            for key in ('path_values', 'path_cuts'):
                if np.any(arrays[key][j, t, depth:] != 0.):
                    raise ValueError('Unused path floats must be padded explicitly')
            total += float(np.float32(node['leaf']))
            checked += 1
        maximum_gap = max(maximum_gap, abs(total - arrays['context'][j]))
    if maximum_gap > 1e-5:
        raise ValueError('Direct manual/native leaf sum differs')
    return checked, maximum_gap


def main():
    if candidate.baseline.experiment.stopped():
        return
    plan, data, record, model, train, dev, mf, md, weights, b = audit.load()
    _, nf, af, yf, tf, nd, ad, yd, td, controls, original, processor = data
    saved = v3.read(audit.REPORT)
    audit.verify_completed(saved)
    if saved['new_research_fits'] != 0:
        raise ValueError('No research fits allowed in residual diagnosis')
    with np.load(audit.ARRAYS, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    with np.load(audit.SOURCE_IDS, allow_pickle=False) as archive:
        source_ids = {name: archive[name] for name in archive.files}
    with np.load(previous.SOURCE_IDS, allow_pickle=False) as archive:
        if any(not np.array_equal(source_ids[name], archive[name]) for name in source_ids):
            raise ValueError('Exact full original past/development row IDs differ')
    current, delta, numeric = audit.native.scores(model, dev, md, b)
    fit_scores, fit_delta, fit_numeric = audit.native.scores(model, train, mf, b)
    scores = {'history142': controls['history142'],
        'scalar_only': audit.expit(md.astype(np.float64) + b),
        'calibrated123': np.load(candidate.old.SCORES, allow_pickle=False), 'context122': current}
    metrics = {name: candidate.baseline.experiment.peer.history.diagnostic(yd, td, value, plan['targets'])
               for name, value in scores.items()}
    cut = record['night_common_threshold_optimistic_bound']['inclusive_threshold_for_required_diagnostic_only']
    indices, masks, flags = audit.cases(yd, td, scores, metrics, cut)
    if (not np.array_equal(indices, arrays['development_indices']) or len(indices) != saved['case_count']
            or metrics != saved['score_metrics'] or numeric != saved['numeric_development']
            or fit_numeric != saved['numeric_training']):
        raise ValueError('Every residual case, score population and numeric proof differs')
    if (saved['past_positive_types'] != {k.decode(): int(((yf == 1) & (tf == k)).sum()) for k in np.unique(td[yd == 1])}
            or saved['development_positive_types'] != {k.decode(): int(((yd == 1) & (td == k)).sum()) for k in np.unique(td[yd == 1])}):
        raise ValueError('All observed types and absent past positives must remain explicit')
    for name, mask in masks.items():
        expected = {'rows': int(mask.sum()), 'positive_types': {
            k.decode(): int((mask & (td == k)).sum()) for k in np.unique(td[yd == 1])}}
        if expected != saved['case_masks'][name]:
            raise ValueError('All-type residual/exchange/night-normal membership differs')
    zero_dev = xgb.DMatrix(dev.get_data(), base_margin=np.zeros_like(md),
        feature_names=dev.feature_names, feature_types=dev.feature_types, nthread=8)
    leaves = model.predict(zero_dev, pred_leaf=True).astype(np.int64)
    encoded = dev.get_data().toarray().astype(np.float32)
    expected = {'source_rowids': source_ids['development_rowids'][indices], 'numeric': nd[indices],
        'categories': ad[indices], 'encoded_selected122': encoded[indices], 'raw_margin': md[indices],
        'b': np.asarray([b]), 'context': delta[indices], 'native_leaf_ids': leaves[indices],
        'native_feature_contributions': model.predict(zero_dev.slice(indices.astype(np.int32)),
                                                       pred_contribs=True, approx_contribs=False)}
    if any(not np.array_equal(arrays[key], value) for key, value in expected.items()):
        raise ValueError('All raw/encoded/margin/leaf/contribution case arrays differ')
    source = saved['source_mapping']
    completion = v3.read(v3.ROOT / source['peer_completion_path'])
    if (v3.old.digest(v3.ROOT / source['peer_completion_path']) != source['peer_completion_sha256']
            or completion['rows'] != source['full_past_source_rows']
            or completion['ordered_source_identity_sha256'] != source['full_ordered_source_identity_sha256']):
        raise ValueError('Full signed original source order differs')
    con = sqlite3.connect(f'file:{(v3.ROOT / source["stage_path"]).as_posix()}?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    try:
        for j, case in enumerate(saved['cases']):
            i = int(indices[j])
            row = con.execute('SELECT rowid,* FROM events WHERE rowid=?', (int(arrays['source_rowids'][j]),)).fetchone()
            if row is None:
                raise ValueError('Original residual source row missing')
            expected_row = {**dict(row), 'source_global_order_index': 92369 + len(yf) + i, 'development_index': i}
            if (case['source'] != expected_row or row['label'] != int(yd[i])
                    or row['anomaly_type'].encode() != td[i]
                    or case['memberships'] != [name for name, mask in masks.items() if mask[i]]):
                raise ValueError('Original residual row/date/label/type/membership differs')
            if audit.core_fields(dict(row), nd[i], ad[i], processor) != saved['core_field_evidence']:
                raise ValueError('Actual amount-free context/core-field verification scope differs')
    finally:
        con.close()
    trees, structure = previous.tree_structure(model, processor)
    if structure != saved['tree_structure']:
        raise ValueError('Every actual tree and decoded feature differs')
    path_count, path_error = verify_paths(trees, encoded[indices], dev.feature_names, arrays)
    contrib_error = float(np.max(np.abs(arrays['native_feature_contributions'].sum(axis=1, dtype=np.float64) - delta[indices])))
    if path_count != saved['native_paths_checked'] or max(path_error, contrib_error) > plan['numeric_tolerance']:
        raise ValueError('Direct full path/contribution proof differs')
    for kind in plan['identity_rules']:
        counts, examples = direct_overlaps(yd, indices, kind, nd, ad, encoded, md, leaves)
        if (not np.array_equal(counts, arrays['overlap_' + kind])
                or not np.array_equal(examples, arrays['examples_' + kind])):
            raise ValueError('Independent exact byte-key normal overlap differs')
    rank_checks = 0
    for name, value in scores.items():
        if not np.array_equal(arrays['scores_' + name], value[indices]):
            raise ValueError('Every saved comparator case score differs')
        normal = value[yd == 0]
        cache = {}
        for j, i in enumerate(indices):
            threshold = value[i]
            if threshold not in cache:
                cache[threshold] = (int(np.count_nonzero(normal >= threshold)), int(np.count_nonzero(normal == threshold)))
            rank, ties = cache[threshold]
            if rank != arrays['normal_at_or_above_' + name][j] or ties != arrays['normal_exact_score_ties_' + name][j]:
                raise ValueError('Direct whole-tie normal rank differs')
            rank_checks += 1
        checked, eligible = candidate.direct.direct_goal(yd, td, value, plan['targets'])
        if saved['first_fold_target_existence'][name] != {'distinct_thresholds_checked': checked, 'eligible_thresholds': eligible}:
            raise ValueError('Direct all four original targets differ')
        if saved['all_subtype_coverage_bounds'][name] != previous.summaries.subtype_evidence(yd, td, value, plan['targets'], 550):
            raise ValueError('All inclusive subtype coverage and budget points differ')
    p = candidate.old.mechanism.probabilities_before(None, train, 0)
    g, h = candidate.old.mechanism.derivatives(p, train.get_label(), train.get_weight())
    distributions = {'past': audit.categorical_statistics(af, yf, tf, weights, fit_delta, g, h),
        'development': audit.categorical_statistics(ad, yd, td, np.ones(len(yd)), delta)}
    if distributions != saved['categorical_distribution']:
        raise ValueError('Whole past/development categorical populations differ')
    groups = audit.contribution_summary(arrays['native_feature_contributions'], dev.feature_names, yd, td, indices, masks)
    if groups != saved['native_contribution_groups']:
        raise ValueError('All residual contribution groups differ')
    night_rows = masks['night_cut_normal']
    if (int(night_rows.sum()) != 575 or int(((yd == 1) & (td == b'7.0') & (current >= cut)).sum()) != saved['night_cut']['night_detected']
            or saved['night_cut']['normal_categories'] != audit.categorical_statistics(ad[night_rows], yd[night_rows], td[night_rows],
                np.ones(int(night_rows.sum())), delta[night_rows])):
        raise ValueError('Every normal at night cut and night coverage differs')
    output = {'stage': 'context122_residual_directly_verified', 'new_research_fits': 0,
        'audit_sha256': v3.old.digest(audit.REPORT), 'protocol_sha256': v3.old.digest(audit.protocol.OUTPUT),
        'verification_code_sha256': v3.old.digest(__file__), 'original_case_rows_verified': len(indices),
        'native_manual_tree_paths_verified': path_count, 'direct_case_rank_tie_checks': rank_checks,
        'exact_identity_definitions_independently_checked': len(plan['identity_rules']),
        'direct_original_core_fields_checked': True, 'manual_leaf_sum_max_error': path_error,
        'native_contribution_sum_max_error': contrib_error, 'all_residuals_types_four_goals_night_checked': True,
        'independent_features_regenerated': False, 'independent_fraud_validation': False,
        'runtime_model_changed': False, 'common_policy_selected': False, 'operational_release_ready': False}
    if OUTPUT.exists():
        if v3.read(OUTPUT) != output:
            raise ValueError('Preserve completed residual verification')
    else:
        v3.old.write_json(OUTPUT, output)
    print(json.dumps(output), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
