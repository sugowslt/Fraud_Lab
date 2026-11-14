"""Direct paired paths, source rows, inclusive ranks, identity and transition verification."""
import json
from collections import Counter
import sqlite3
import numpy as np
from threadpoolctl import threadpool_limits
import xgboost as xgb
import audit_bank_peer_fusion_relative_amount_residual as audit
import verify_bank_peer_fusion_residual as paths

candidate, v3, previous = audit.candidate, audit.v3, audit.previous
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_relative_amount_residual_verification.json'


def key(kind, i, n, c, a, e, margin, leaves):
    if kind == 'derived101_numeric_plus5_categories':
        return np.asarray(n[i], dtype='<f8').tobytes() + np.asarray(a[i], dtype='<f8').tobytes() + json.dumps(
            list(c[i]), separators=(',', ':'), ensure_ascii=False).encode()
    if kind == 'old122_tree_only': return np.asarray(e[i, :122], dtype='<f4').tobytes()
    if kind in ('native50_leaves_only', 'native50_leaves_plus_raw_margin'):
        result = np.asarray(leaves[i], dtype='<i8').tobytes()
    elif kind in ('tree128_only', 'tree128_plus_raw_margin'):
        result = np.asarray(e[i], dtype='<f4').tobytes()
    else: raise ValueError('Unknown independent identity')
    if kind in ('tree128_plus_raw_margin', 'native50_leaves_plus_raw_margin'):
        result += np.asarray([margin[i]], dtype='<f4').tobytes()
    return result


def direct_overlaps(y, indices, kind, n, c, a, e, margin, leaves):
    wanted = {key(kind, int(i), n, c, a, e, margin, leaves): [0, []] for i in indices}
    for i, label in enumerate(y):
        if label != 0: continue
        value = wanted.get(key(kind, i, n, c, a, e, margin, leaves))
        if value is not None:
            value[0] += 1
            if len(value[1]) < 4: value[1].append(i)
    counts, examples = [], np.full((len(indices), 3), -1, dtype=np.int64)
    for j, i in enumerate(indices):
        count, matches = wanted[key(kind, int(i), n, c, a, e, margin, leaves)]
        counts.append(count - int(y[i] == 0))
        matches = [m for m in matches if m != i][:3]
        examples[j, :len(matches)] = matches
    return np.asarray(counts, dtype=np.int64), examples


def direct_transitions(y, kinds, old_flags, score_flags, new_flags):
    groups = {'normal': y == 0, 'positive': y == 1}
    groups.update({kind.decode(): (y == 1) & (kinds == kind) for kind in np.unique(kinds[y == 1])})
    result = {}
    for name, mask in groups.items():
        result[name] = {}
        for before in (False, True):
            for middle in (False, True):
                for after in (False, True):
                    code = ''.join(str(int(value)) for value in (before, middle, after))
                    result[name][code] = int(np.count_nonzero(mask & (old_flags == before) & (score_flags == middle) & (new_flags == after)))
    return result


def main():
    if candidate.baseline.experiment.stopped(): return
    loaded = audit.load(); plan = loaded['plan']
    saved = v3.read(audit.REPORT); audit.verify_completed(saved)
    if saved['new_research_fits'] != 0: raise ValueError('No new fit permitted')
    _, nf, af, yf, tf, nd, ad, yd, td, controls, _, processor = loaded['data']
    md, mf, b, weights = (loaded[name] for name in ('md', 'mf', 'b', 'weights'))
    with np.load(audit.ARRAYS, allow_pickle=False) as source:
        arrays = {name: source[name].copy() for name in source.files}
    scores = {'history142': controls['history142'], 'scalar_only': audit.expit(md.astype(np.float64) + b)}
    deltas, fit_deltas, numeric, fit_numeric, leaves, fit_leaves = {}, {}, {}, {}, {}, {}
    zeros = {}
    for name, model in loaded['models'].items():
        dev, train = loaded['dev'][name], loaded['train'][name]
        scores[name], deltas[name], numeric[name] = audit.legacy.native.scores(model, dev, md, b)
        _, fit_deltas[name], fit_numeric[name] = audit.legacy.native.scores(model, train, mf, b)
        zeros[name] = xgb.DMatrix(dev.get_data(), base_margin=np.zeros_like(md), feature_names=dev.feature_names, feature_types=dev.feature_types, nthread=8)
        zero_fit = xgb.DMatrix(train.get_data(), base_margin=np.zeros_like(mf), feature_names=train.feature_names, feature_types=train.feature_types, nthread=8)
        leaves[name] = model.predict(zeros[name], pred_leaf=True).astype(np.int64)
        fit_leaves[name] = model.predict(zero_fit, pred_leaf=True).astype(np.int64)
        path = candidate.SCORES if name == 'context128' else candidate.original.SCORES
        if not np.array_equal(scores[name], np.load(path, allow_pickle=False)): raise ValueError('Full paired scores differ')
    metrics = {name: candidate.baseline.experiment.peer.history.diagnostic(yd, td, value, plan['targets']) for name, value in scores.items()}
    cut = saved['night_cut']['threshold']
    indices, masks, flags, code = audit.stages_and_cases(yd, td, scores, metrics, cut)
    if (not np.array_equal(indices, arrays['development_indices']) or len(indices) != saved['case_count']
            or metrics != saved['score_metrics'] or numeric != saved['numeric_development'] or fit_numeric != saved['numeric_training']):
        raise ValueError('Entire residual population and scores differ')
    direct = direct_transitions(yd, td, flags['context122'], scores['context128'] >= metrics['context122']['policy']['threshold'], flags['context128'])
    if direct != saved['stage_transitions'] or not np.array_equal(code[indices], arrays['transition_codes']):
        raise ValueError('All eight disjoint score/threshold memberships differ')
    if (sum(direct['positive'].values()) != 1034 or sum(direct['normal'].values()) != len(yd) - 1034):
        raise ValueError('Exhaustive transition populations differ')
    for name, mask in masks.items():
        observed = {'rows': int(mask.sum()), 'positive_types': {kind.decode(): int((mask & (td == kind)).sum()) for kind in np.unique(td[yd == 1])}}
        if observed != saved['case_masks'][name]: raise ValueError('Every case membership differs')
    with np.load(audit.SOURCE_IDS, allow_pickle=False) as source:
        dev_ids = source['development_rowids'].copy()
    expected = {'source_rowids': dev_ids[indices], 'numeric': nd[indices], 'categories': ad[indices],
        'relative_amount': loaded['development_amount'][indices], 'raw_margin': md[indices], 'b': np.asarray([b])}
    if any(not np.array_equal(arrays[key], value) for key, value in expected.items()): raise ValueError('All raw/relative/offset case inputs differ')
    source = saved['source_mapping']; completion = v3.read(v3.ROOT / source['peer_completion_path'])
    if (v3.old.digest(v3.ROOT / source['peer_completion_path']) != source['peer_completion_sha256']
            or completion['rows'] != source['full_past_source_rows']
            or completion['ordered_source_identity_sha256'] != source['full_ordered_source_identity_sha256']):
        raise ValueError('Full signed source order differs')
    con = sqlite3.connect(f'file:{(v3.ROOT / source["stage_path"]).as_posix()}?mode=ro', uri=True); con.row_factory = sqlite3.Row
    try:
        for j, case in enumerate(saved['cases']):
            i = int(indices[j]); row = con.execute('SELECT rowid,* FROM events WHERE rowid=?', (int(arrays['source_rowids'][j]),)).fetchone()
            if row is None: raise ValueError('Original case row missing')
            expected_row = {**dict(row), 'source_global_order_index': 92369 + len(yf) + i, 'development_index': i}
            if (case['source'] != expected_row or row['label'] != int(yd[i]) or row['anomaly_type'].encode() != td[i]
                    or case['memberships'] != [name for name, mask in masks.items() if mask[i]]):
                raise ValueError('Direct raw source/date/label/type/memberships differ')
            audit.legacy.core_fields(dict(row), nd[i], ad[i], processor)
    finally: con.close()
    total_paths, path_errors, contribution_errors = 0, {}, {}
    for name, model in loaded['models'].items():
        encoded = loaded['dev'][name].get_data().toarray().astype(np.float32)
        prefix = name + '_'
        part = {key[len(prefix):]: value for key, value in arrays.items() if key.startswith(prefix)}
        expected = {'encoded': encoded[indices], 'context': deltas[name][indices], 'native_leaf_ids': leaves[name][indices],
            'native_feature_contributions': model.predict(zeros[name].slice(indices.astype(np.int32)), pred_contribs=True, approx_contribs=False)}
        if any(not np.array_equal(part[key], value) for key, value in expected.items()): raise ValueError('Paired native case arrays differ')
        trees, structure = audit.structure(model, processor)
        if structure != saved['tree_structure'][name]: raise ValueError('Every actual paired tree differs')
        checked, gap = paths.verify_paths(trees, encoded[indices], loaded['dev'][name].feature_names, part)
        contribution_gap = float(np.max(np.abs(part['native_feature_contributions'].sum(axis=1, dtype=np.float64) - deltas[name][indices])))
        if (checked != saved['paired_path_proofs'][name]['paths'] or gap > 1e-5 or contribution_gap > 1e-5):
            raise ValueError('Every paired split/leaf/contribution proof differs')
        total_paths += checked; path_errors[name] = gap; contribution_errors[name] = contribution_gap
        historical = {}
        for row, label in zip(fit_leaves[name], yf, strict=True):
            if label == 1: historical[row.tobytes()] = historical.get(row.tobytes(), 0) + 1
        counts = np.asarray([historical.get(row.tobytes(), 0) for row in leaves[name][indices]], dtype=np.int64)
        if not np.array_equal(counts, part['past_same_path_positive']): raise ValueError('Independent past positive path support differs')
        normal = Counter(row.tobytes() for row in leaves[name][yd == 0])
        positive = Counter(row.tobytes() for row in leaves[name][yd == 1])
        normal_counts = [normal[row.tobytes()] - int(label == 0) for row, label in zip(leaves[name][indices], yd[indices], strict=True)]
        positive_counts = [positive[row.tobytes()] for row in leaves[name][indices]]
        if (not np.array_equal(normal_counts, part['same_path_normal']) or not np.array_equal(positive_counts, part['same_path_positive'])):
            raise ValueError('Direct complete native-path populations differ')
        # Each detailed row's leaf value is an independent saturation reference.
        saturation = (np.abs(np.abs(part['manual_leaf_values']) - .02) <= 1e-7).sum(axis=1)
        if not np.array_equal(saturation, part['saturated_leaf_visits']): raise ValueError('Actual per-row output saturation differs')
        for population, labels, kinds, native_leaves in (('past', yf, tf, fit_leaves[name]), ('development', yd, td, leaves[name])):
            nc = Counter(row.tobytes() for row in native_leaves[labels == 0])
            pc = Counter(row.tobytes() for row in native_leaves[labels == 1])
            expected_support = {'groups': len(nc.keys() | pc.keys()),
                'mixed_groups': len(nc.keys() & pc.keys()), 'positive_only_groups': len(pc.keys() - nc.keys()),
                'positive_rows_with_normal_same_path': sum(pc[k] for k in nc.keys() & pc.keys()),
                'positive_rows_in_mixed_groups': sum(pc[k] for k in nc.keys() & pc.keys())}
            stored = saved['full_path_support'][name][population]
            if any(stored[key] != value for key, value in expected_support.items()): raise ValueError('Independent all-population native path support differs')
        historical_summary = {kind.decode(): {'positives': int(((yd == 1) & (td == kind)).sum()),
            'no_past_positive_same_complete_path': int(((yd[indices] == 1) & (td[indices] == kind) & (counts == 0)).sum())} for kind in np.unique(td[yd == 1])}
        if historical_summary != saved['full_path_support'][name]['development_past_positive_path_support']:
            raise ValueError('Every type past-path support differs')
        groups = audit.legacy.contribution_summary(part['native_feature_contributions'], loaded['dev'][name].feature_names, yd, td, indices, masks)
        if groups != saved['native_contribution_groups'][name]: raise ValueError('All-type paired contribution groups differ')
    full = loaded['dev']['context128'].get_data().toarray().astype(np.float32)
    for kind in plan['identity_rules']:
        counts, examples = direct_overlaps(yd, indices, kind, nd, ad, loaded['development_amount'], full, md, leaves['context128'])
        if not np.array_equal(counts, arrays['overlap_' + kind]) or not np.array_equal(examples, arrays['examples_' + kind]):
            raise ValueError('Independent full byte-identity overlaps differ')
    rank_checks = 0
    for name, value in scores.items():
        if not np.array_equal(arrays['scores_' + name], value[indices]): raise ValueError('Every comparator score differs')
        normal = value[yd == 0]; cache = {}
        for j, i in enumerate(indices):
            threshold = value[i]
            if threshold not in cache: cache[threshold] = (int((normal >= threshold).sum()), int((normal == threshold).sum()))
            rank, ties = cache[threshold]
            if rank != arrays['normal_at_or_above_' + name][j] or ties != arrays['normal_exact_score_ties_' + name][j]:
                raise ValueError('Direct inclusive normal rank/ties differ')
            rank_checks += 1
        checked, eligible = candidate.original.direct.direct_goal(yd, td, value, plan['targets'])
        if saved['first_fold_target_existence'][name] != {'distinct_thresholds_checked': checked, 'eligible_thresholds': eligible}:
            raise ValueError('All four original goals differ')
        if saved['all_subtype_coverage_bounds'][name] != previous.summaries.subtype_evidence(yd, td, value, plan['targets'], 550):
            raise ValueError('Every subtype bound differs')
    if int(masks['night_cut_normal'].sum()) != 506 or int(((yd == 1) & (td == b'7.0') & (scores['context128'] >= cut)).sum()) != saved['night_cut']['night_detected']:
        raise ValueError('Current128 night condition differs')
    cold_names = ('v5_recipient_all_windows_cold', 'v5_recipient_same_hour_windows_cold', 'v5_peer_all_windows_cold', 'v5_peer_same_hour_windows_cold')
    cols = [processor['numeric_names'].index(field) for field in cold_names]
    relative = {'past': audit.relative_statistics(loaded['past_amount'], yf, tf, nf[:, cols] != 0),
        'development': audit.relative_statistics(loaded['development_amount'], yd, td, nd[:, cols] != 0)}
    if relative != saved['relative_amount_statistics']: raise ValueError('All-past/development relative/type/cold statistics differ')
    initial = candidate.calibrated.mechanism.probabilities_before(None, loaded['train']['context128'], 0)
    g, h = candidate.calibrated.mechanism.derivatives(initial, loaded['train']['context128'].get_label(), loaded['train']['context128'].get_weight())
    for name, model in loaded['models'].items():
        trees, _ = audit.structure(model, processor)
        root = audit.root_support(trees, loaded['train'][name].get_data().toarray(), loaded['train'][name].feature_names, yf, tf, g, h, loaded['scales'])
        if root != saved['past_root_support'][name]: raise ValueError('Every root support/decoded cutoff differs')
    result = {'stage': 'paired_relative_amount_residual_directly_verified', 'new_research_fits': 0,
        'audit_sha256': v3.old.digest(audit.REPORT), 'protocol_sha256': v3.old.digest(audit.protocol.OUTPUT),
        'verification_code_sha256': v3.old.digest(__file__), 'original_case_rows_verified': len(indices),
        'both_native_manual_tree_paths_verified': total_paths, 'direct_rank_tie_checks': rank_checks,
        'identity_definitions_checked': len(plan['identity_rules']), 'stage_transitions_verified': True,
        'all_types_and_goals_and_night_checked': True, 'paired_past_positive_path_support_checked': True,
        'manual_leaf_sum_max_errors': path_errors, 'native_contribution_sum_max_errors': contribution_errors,
        'independent_fraud_validation': False, 'causal_feature_ablation': False,
        'runtime_model_changed': False, 'common_policy_selected': False, 'operational_release_ready': False}
    if OUTPUT.exists():
        if v3.read(OUTPUT) != result: raise ValueError('Preserve completed paired verification')
    else: v3.old.write_json(OUTPUT, result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8): main()
