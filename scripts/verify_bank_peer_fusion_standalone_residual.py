"""Independently verify raw rows, full prefixes/ties and selected800 tree paths."""
import json
import math
import sqlite3
import numpy as np
from threadpoolctl import threadpool_limits
import xgboost as xgb
import audit_bank_peer_fusion_standalone_residual as audit
import verify_bank_peer_fusion_context_sampling_residual as curves

v3 = audit.v3
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_standalone_residual_verification.json'


def direct_ap(y, scores):
    order = np.argsort(-scores, kind='stable')
    ends = np.flatnonzero(np.r_[scores[order][1:] != scores[order][:-1], True])
    tp = np.cumsum(y[order], dtype=np.int64)[ends]
    delta = np.diff(np.r_[0, tp])
    return float(np.sum((tp / (ends + 1)) * (delta / int(y.sum())), dtype=np.float64))


def manual_paths(model, values, native_ids, margins):
    lookup = {name: j for j, name in enumerate(model.feature_names)}
    total, absolute = np.zeros(len(values)), np.zeros(len(values))
    trees = [json.loads(tree) for tree in model.get_dump(dump_format='json')]
    for t, tree in enumerate(trees):
        ids, leaves = np.empty(len(values), np.int32), np.empty(len(values), np.float32)
        stack = [(tree, np.arange(len(values)))]
        while stack:
            node, rows = stack.pop()
            if 'leaf' in node:
                ids[rows], leaves[rows] = node['nodeid'], np.float32(node['leaf'])
            else:
                left = values[rows, lookup[node['split']]] < np.float32(node['split_condition'])
                children = {child['nodeid']: child for child in node['children']}
                stack.extend([(children[node['yes']], rows[left]), (children[node['no']], rows[~left])])
        if not np.array_equal(ids, native_ids[:, t]):
            raise ValueError('Every selected native/manual leaf must match')
        total += leaves.astype(np.float64); absolute += np.abs(leaves.astype(np.float64))
    gamma = len(trees) * 2. ** -24 / (1. - len(trees) * 2. ** -24)
    gaps = np.abs(total - margins.astype(np.float64))
    if (gaps > gamma * absolute).any():
        raise ValueError('Per-row800 float32 forward-error bound exceeded')
    return {'paths_checked': len(values) * len(trees), 'maximum_manual_native_margin_gap': float(gaps.max()),
        'maximum_per_row_error_bound': float((gamma * absolute).max()), 'all_per_row_bounds_passed': True}


def main():
    if audit.candidate.baseline.experiment.stopped():
        return
    plan = audit.protocol.specification()
    record = v3.read(audit.REPORT)
    audit.verify_completed(record)
    if record['new_models_fit'] != 0 or record['all_positives_included'] != 1034:
        raise ValueError('No fitting and every positive required')
    loaded = audit.load()
    _, nf, af, yf, tf, nd, ad, yd, td, controls, _, _ = loaded['data']
    model, train, dev = loaded['model'], loaded['train'], loaded['dev']
    scores = model.predict(dev)
    control_scores = {'history142': controls['history142'], 'context122': np.load(audit.candidate.previous.original.SCORES, allow_pickle=False),
        'context128': np.load(audit.candidate.previous.SCORES, allow_pickle=False),
        'node_half128': np.load(audit.candidate.sampling.SCORES, allow_pickle=False)}
    indices, masks, needed, exchanges = audit.cases(yd, td, scores, loaded['record'], control_scores)
    if needed != record['per_type_necessary_fp'] or exchanges != record['alert_exchanges']:
        raise ValueError('Necessary normal ranks/exchanges differ')
    for kind, item in needed.items():
        positive = np.sort(scores[(yd == 1) & (td == kind.encode())])[::-1]
        cut = positive[math.ceil(len(positive) * .5) - 1]
        if float(cut) != item['inclusive_cut'] or int(((yd == 0) & (scores >= cut)).sum()) != item['minimum_normal_fp']:
            raise ValueError('Direct every-type inclusive necessary normal ranks differ')
    with np.load(audit.ARRAYS, allow_pickle=False) as source:
        arrays = {key: source[key].copy() for key in source.files}
    fit_indices = np.flatnonzero(yf == 1)
    fv, dv = train.get_data().toarray(), dev.get_data().toarray()
    for name, expected in (('development_indices', indices), ('source_rowids', loaded['source_ids']['development_rowids'][indices]),
            ('labels', yd[indices]), ('types', td[indices]), ('numeric', nd[indices]), ('categories', ad[indices]),
            ('relative_amount', loaded['development_amount'][indices]), ('encoded129', dv[indices]),
            ('past_positive_indices', fit_indices), ('past_positive_encoded129', fv[fit_indices])):
        if not np.array_equal(arrays[name], expected):
            raise ValueError('Exact independently encoded case/source values differ: ' + name)
    source = record['source_mapping']['previous_full_source_mapping_preserved']
    con = sqlite3.connect(f'file:{(v3.ROOT / source["stage_path"]).as_posix()}?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    try:
        for j, item in enumerate(record['cases']):
            i = int(indices[j])
            row = con.execute('SELECT rowid,* FROM events WHERE rowid=?', (int(arrays['source_rowids'][j]),)).fetchone()
            expected = {**dict(row), 'source_global_order_index': 92369 + len(yf) + i, 'development_index': i}
            if (expected != item['source'] or item['memberships'] != [name for name, mask in masks.items() if mask[i]]
                    or row['label'] != int(yd[i]) or row['anomaly_type'].encode() != td[i]
                    or item['standalone_score'] != float(scores[i])
                    or item['control_scores'] != {name: float(value[i]) for name, value in control_scores.items()}):
                raise ValueError('Direct raw identity/label/time/membership/score differs')
            audit.raw.paired.legacy.core_fields(row, nd[i], ad[i], loaded['processor'])
    finally:
        con.close()
    if len(record['cases']) != len(indices):
        raise ValueError('All raw cases required')
    for name, item in record['case_masks'].items():
        mask = masks[name]
        expected = {'rows': int(mask.sum()), 'positive_types': {kind.decode(): int((mask & (yd == 1) & (td == kind)).sum()) for kind in np.unique(td[yd == 1])}}
        if expected != item:
            raise ValueError('Case membership counts differ')
    distribution_checks = 0
    for name, result in record['encoded_distributions'].items():
        j = model.feature_names.index(name)
        outside = (dv[:, j] < np.min(fv[:, j])) | (dv[:, j] > np.max(fv[:, j]))
        for population, values, y, types in (('past', fv, yf, tf), ('development', dv, yd, td)):
            for kind, stats in result[population].items():
                mask = np.ones(len(y), bool) if kind == 'all' else y == (0 if kind == 'normal' else 1)
                if kind not in ('all', 'normal', 'positive'):
                    mask &= types == kind.encode()
                selected = values[mask, j].astype(np.float64)
                if (stats['rows'] != len(selected) or abs(stats['mean'] - float(np.mean(selected))) > 1e-12
                        or abs(stats['std'] - float(np.std(selected))) > 1e-12
                        or not np.allclose(stats['quantiles'], np.percentile(selected, [0, 1, 5, 50, 95, 99, 100]), rtol=0, atol=1e-12)):
                    raise ValueError('Independent measured distribution differs')
                if population == 'development' and result['development_outside_past_range'][kind] != int((mask & outside).sum()):
                    raise ValueError('Outside past range count differs')
                distribution_checks += 1
    if audit.head_provenance() != record['head_provenance'] or audit.roots(model, fv, dv, yf, tf, yd, td, loaded['processor'], loaded['scales']) != record['root_branch_support']:
        raise ValueError('Frozen head timing and native root routes differ')
    for name, values, y, types in (('past', nf, yf, tf), ('development', nd, yd, td)):
        for kind, mask in audit.groups(y, types).items():
            if audit.statistics(values[mask, 0]) != record['base_raw_logit_distributions'][name][kind]:
                raise ValueError('Original raw base-score distribution differs')
    rank_checks = 0
    for name, matrix, y, types, selected, key in (
            ('past_in_sample', train, yf, tf, fit_indices, 'past_positive_prefix_scores'),
            ('development', dev, yd, td, indices, 'native_prefix_scores')):
        for j, stored in enumerate(record['native_prefix_metrics'][name]):
            k = stored['rounds']
            predicted = np.full(len(y), .5, np.float32) if k == 0 else model.predict(matrix, iteration_range=(0, k))
            if v3.array_digest(predicted) != stored['score_sha256'] or not np.array_equal(predicted[selected], arrays[key][:, j]):
                raise ValueError('Every full native prefix score differs')
            checked, eligible, _ = curves.direct_curve(y, types, predicted, plan['targets'])
            if checked != stored['distinct_thresholds_checked'] or eligible != stored['thresholds_meeting_all_four_goals'] or abs(direct_ap(y, predicted) - stored['metrics']['ap']) > 1e-12:
                raise ValueError('Independent full exact-tie goals/AP differ')
            if audit.diagnostic(y, types, predicted, plan['targets']) != stored['metrics']:
                raise ValueError('Every native prefix confusion/type metric differs')
            rank_checks += checked
    paths = {}
    for name, matrix, selected, values, ids, margin in (
            ('past_positive', train, fit_indices, arrays['past_positive_encoded129'], arrays['past_positive_leaves'], arrays['past_positive_margin']),
            ('development_cases', dev, indices, arrays['encoded129'], arrays['native800_leaves'], arrays['native800_margin'])):
        small = matrix.slice(selected.astype(np.int32))
        if not np.array_equal(model.predict(small, pred_leaf=True).astype(np.int32), ids) or not np.array_equal(model.predict(small, output_margin=True), margin):
            raise ValueError('Saved every selected native output differs')
        paths[name] = manual_paths(model, values, ids, margin)
    representatives = audit.representative_indices(yd, td, scores, loaded['record'])
    small = dev.slice(representatives.astype(np.int32))
    contribution = model.predict(small, pred_contribs=True)
    gap = float(np.max(np.abs(contribution.sum(axis=1, dtype=np.float64) - model.predict(small, output_margin=True))))
    if (not np.array_equal(representatives, arrays['representative_indices']) or not np.array_equal(contribution, arrays['representative_contributions'])
            or gap != record['maximum_contribution_margin_gap'] or gap > plan['contribution_margin_absolute_tolerance']):
        raise ValueError('Representative native additive contributions differ')
    for j, i in enumerate(representatives):
        stored = record['representative_contributions'][j]
        important = np.argsort(-np.abs(contribution[j, :-1]), kind='stable')[:8]
        if (stored['development_index'] != int(i) or stored['label'] != int(yd[i]) or stored['type'] != td[i].decode()
                or stored['base_input_contribution'] != float(contribution[j, 0])
                or stored['relative_amount_contribution_sum'] != float(contribution[j, 123:129].sum(dtype=np.float64))
                or stored['bias'] != float(contribution[j, -1])
                or stored['top_features'] != [{'name': model.feature_names[k], 'contribution': float(contribution[j, k])} for k in important]):
            raise ValueError('Decoded representative contribution report differs')
    result = {'stage': 'standalone_no_fit_residual_verified', 'new_models_fit': 0,
        'record_sha256': v3.old.digest(audit.REPORT), 'verification_code_sha256': v3.old.digest(__file__),
        'raw_rows_verified': len(indices), 'positive_rows_verified': int(yd[indices].sum()),
        'distribution_population_checks': distribution_checks, 'prefix_exact_tie_threshold_checks': rank_checks,
        'manual_native_paths': paths, 'representative_native_contribution_rows': len(representatives),
        'maximum_contribution_margin_gap': gap, 'all_native_prefixes_independently_checked': list(audit.protocol.PREFIXES),
        'causal_failure_proved': False, 'model_or_policy_selected': False, 'independent_fraud_validation': False,
        'runtime_model_changed': False, 'operational_release_ready': False}
    if OUTPUT.exists():
        if v3.read(OUTPUT) != result:
            raise ValueError('Preserve completed residual verification')
    else:
        v3.old.write_json(OUTPUT, result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
