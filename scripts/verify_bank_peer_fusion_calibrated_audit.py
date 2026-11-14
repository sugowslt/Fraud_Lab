"""Direct replay of no-fit score, case, path and inclusive coverage evidence."""
import json
import sqlite3

import numpy as np
from threadpoolctl import threadpool_limits

import audit_bank_peer_fusion_calibrated as audit

candidate, v3 = audit.candidate, audit.v3
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_calibrated_ranking_verification.json'


def direct_goal(labels, kinds, scores, targets):
    curve = audit.summaries.ranked.ScoreCurve(labels, scores)
    valid = ((curve.tp / curve.alerts >= targets['precision'])
             & (curve.tp / int(labels.sum()) >= targets['recall'])
             & (curve.alerts / len(labels) <= targets['maximum_alert_rate']))
    for kind in np.unique(kinds[labels == 1]):
        mask = (labels == 1) & (kinds == kind)
        hits = np.cumsum(mask[curve.order])[curve.ends]
        valid &= hits / int(mask.sum()) >= targets['each_observed_type_recall']
    return len(curve.ends), int(valid.sum())


def main():
    if candidate.baseline.experiment.stopped():
        return
    plan, data, record, model, train, dev, mf, md, weights, b = audit.load()
    stored = v3.read(audit.REPORT)
    if (stored['stage'] != 'calibrated_ranking_path_audit_completed' or stored['new_models_fit'] != 0
            or stored['protocol_sha256'] != v3.old.digest(audit.protocol.OUTPUT)
            or stored['audit_code_sha256'] != v3.old.digest(audit.__file__)
            or stored['candidate_record_sha256'] != v3.old.digest(candidate.REPORT)
            or stored['candidate_signature'] != record['signature']):
        raise ValueError('Frozen no-fit source and saved audit signatures differ')
    for path, field in ((audit.CASE_ARRAYS, 'case_arrays'), (audit.SOURCE_IDS, 'source_ids')):
        if v3.old.digest(path) != stored[field + '_sha256']:
            raise ValueError('Saved audit arrays changed')
    _, nf, af, yf, tf, nd, ad, yd, td, controls, signature, processor = data
    fit_original = np.load(v3.ROOT / signature['base_heads']['past_oof']['models']['history142']['score_path'], allow_pickle=False)
    zero_fit, fit_delta, _ = audit.tree_outputs(model, train)
    zero_dev, dev_delta, dev_leaves = audit.tree_outputs(model, dev)
    _, _, past = audit.population(yf, tf, mf, b, fit_delta, fit_original, plan['targets'], weights)
    scores, ranks, development = audit.population(yd, td, md, b, dev_delta, controls['history142'], plan['targets'])
    if past != stored['past_population'] or development != stored['development_population']:
        raise ValueError('All score stages, population summaries and threshold decomposition differ')
    if not np.array_equal(scores['full_context'], np.load(candidate.SCORES, allow_pickle=False)):
        raise ValueError('Full saved candidate scores differ')
    with np.load(audit.CASE_ARRAYS, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    with np.load(audit.SOURCE_IDS, allow_pickle=False) as archive:
        ids = {key: archive[key] for key in archive.files}
    if (set(ids) != {'past_oof_rowids', 'development_rowids'}
            or ids['past_oof_rowids'].shape != yf.shape or ids['development_rowids'].shape != yd.shape
            or any(a.dtype != np.int64 or (a <= 0).any() for a in ids.values())
            or len(np.unique(np.concatenate(list(ids.values())))) != len(yf) + len(yd)):
        raise ValueError('Exact unique original source identity populations required')
    old = audit.flags(scores['original_history142'], development['metrics']['original_history142'])
    full = audit.flags(scores['full_context'], development['metrics']['full_context'])
    masks = {'lost_positive': (yd == 1) & old & ~full, 'recovered_positive': (yd == 1) & ~old & full,
             'new_false_positive': (yd == 0) & ~old & full, 'removed_false_positive': (yd == 0) & old & ~full}
    indices = np.flatnonzero(np.logical_or.reduce(list(masks.values())))
    if not np.array_equal(indices, arrays['development_indices']) or [c['development_index'] for c in stored['cases']] != indices.tolist():
        raise ValueError('Every changed positive and normal alert must be included')
    encoded = zero_dev.slice(indices.astype(np.int32)).get_data().toarray().astype(np.float32)
    expected_arrays = {'development_indices': indices, 'source_rowids': ids['development_rowids'][indices],
        'numeric': nd[indices], 'categories': ad[indices], 'encoded': encoded,
        'raw_margin': md[indices], 'b': np.asarray([b]), 'context': dev_delta[indices],
        'native_leaf_ids': dev_leaves[indices],
        'native_feature_contributions': model.predict(zero_dev.slice(indices.astype(np.int32)), pred_contribs=True, approx_contribs=False)}
    if set(arrays) != set(expected_arrays) or any(not np.array_equal(arrays[k], a) for k, a in expected_arrays.items()):
        raise ValueError('All raw/context/encoded/leaf/contribution case arrays must match')
    trees, structure = audit.tree_structure(model, processor)
    if structure != stored['tree_structure']:
        raise ValueError('Actual every-tree split structure or decoded features differ')
    source = stored['source_mapping']
    completion = v3.read(v3.ROOT / source['peer_completion_path'])
    if (v3.old.digest(v3.ROOT / source['peer_completion_path']) != source['peer_completion_sha256']
            or completion['ordered_source_identity_sha256'] != source['full_ordered_source_identity_sha256']
            or completion['rows'] != source['full_past_source_rows']):
        raise ValueError('Signed full original source order evidence changed')
    con = sqlite3.connect(f'file:{(v3.ROOT / source["stage_path"]).as_posix()}?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    maximum_path_error = 0.
    checked_paths = 0
    try:
        for j, case in enumerate(stored['cases']):
            i = case['development_index']
            row = con.execute('SELECT rowid,* FROM events WHERE rowid=?', (int(arrays['source_rowids'][j]),)).fetchone()
            if row is None:
                raise ValueError('Original changed source row missing')
            expected_row = {**dict(row), 'source_global_order_index': 92369 + len(yf) + i, 'development_index': i}
            if (expected_row != case['source'] or int(row['label']) != int(yd[i])
                    or row['anomaly_type'].encode() != td[i] or not '20220101' <= row['event_date'] <= '20220331'):
                raise ValueError('Direct original row/date/type/identity differs')
            leaf_ids, leaves, paths = audit.traverse(trees, encoded[j], dev.feature_names)
            if not np.array_equal(leaf_ids, dev_leaves[i]) or paths != case['all50_manual_tree_paths']:
                raise ValueError('Every saved manual path and native leaf ID differs')
            maximum_path_error = max(maximum_path_error, abs(float(leaves.sum()) - dev_delta[i]))
            checked_paths += len(paths)
            if case['exchange'] != [key for key, mask in masks.items() if mask[i]]:
                raise ValueError('Direct changed-row membership differs')
            for name, values in scores.items():
                if (case['scores'][name] != float(values[i])
                        or case['normal_rows_at_or_above'][name] != int(((yd == 0) & (values >= values[i])).sum())):
                    raise ValueError('Direct case score or whole-tie normal rank differs')
    finally:
        con.close()
    if maximum_path_error > plan['numeric_tolerance']:
        raise ValueError('Independent case tree-sum error exceeds frozen tolerance')
    for key, mask in masks.items():
        counts = stored['alert_exchanges_from_original'][key]
        if counts['rows'] != int(mask.sum()) or counts['positive_types'] != {
                t.decode(): int((mask & (td == t)).sum()) for t in np.unique(td[yd == 1])}:
            raise ValueError('Direct all-type positive and normal alert exchange differs')
    coverage_points = 0
    for name, values in scores.items():
        actual_count, eligible = direct_goal(yd, td, values, plan['targets'])
        expected = stored['first_fold_target_existence'][name]
        if actual_count != expected['distinct_thresholds_checked'] or eligible != expected['eligible_thresholds']:
            raise ValueError('Direct four simultaneous target existence differs')
        policy = development['metrics'][name]['policy']
        alerts = audit.flags(values, development['metrics'][name])
        direct_confusion = {'tp': int(((yd == 1) & alerts).sum()), 'fp': int(((yd == 0) & alerts).sum()),
                            'fn': int(((yd == 1) & ~alerts).sum()), 'tn': int(((yd == 0) & ~alerts).sum())}
        if direct_confusion != development['metrics'][name]['diagnostic']['confusion']:
            raise ValueError('Every score-stage direct confusion differs')
        for kind, evidence in stored['all_subtype_coverage_bounds'][name].items():
            cohort = (yd == 1) & (td == kind.encode())
            coverage = evidence['first_fold_half_coverage']
            for field in ('minimum_alert_point', 'maximum_precision_with_coverage_and_alert_budget'):
                point = coverage[field]
                if point is not None:
                    candidate.direct.direct_point(yd, values, point, cohort)
                    coverage_points += 1
            if kind == '7.0':
                candidate.direct.verify_night_bound(yd, values, cohort, evidence['pooled_night_optimistic_bound'])
    output = {'stage': 'calibrated_ranking_audit_direct_counts_verified', 'new_models_fit': 0,
        'audit_sha256': v3.old.digest(audit.REPORT), 'protocol_sha256': v3.old.digest(audit.protocol.OUTPUT),
        'verification_code_sha256': v3.old.digest(__file__), 'score_stages_verified': len(scores),
        'original_changed_source_rows_verified': len(indices), 'manual_native_tree_paths_verified': checked_paths,
        'maximum_manual_leaf_sum_error': maximum_path_error, 'inclusive_coverage_points_verified': coverage_points,
        'all_observed_types_and_four_goals_checked': True, 'direct_whole_tie_normal_ranks_checked': True,
        'all_raw_encoded_source_case_arrays_exact': True, 'no_completed_models_refit': True,
        'runtime_model_changed': False, 'common_policy_selected': False,
        'independent_features_regenerated': False, 'independent_fraud_validation': False,
        'operational_release_ready': False}
    if OUTPUT.exists():
        if v3.read(OUTPUT) != output:
            raise ValueError('Preserve completed calibrated ranking verification')
    else:
        v3.old.write_json(OUTPUT, output)
    print(json.dumps(output), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
