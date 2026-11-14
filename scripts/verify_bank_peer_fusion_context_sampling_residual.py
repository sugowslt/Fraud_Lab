"""Direct no-fit verification of raw cases, prefix scores, ranks and oracle bound."""
import json
import math
import sqlite3
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
import xgboost as xgb
import audit_bank_peer_fusion_context_sampling_residual as audit
import verify_bank_peer_fusion_residual as manual

v3 = audit.v3
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_context_sampling_residual_verification.json'


def direct_curve(y, kinds, scores, targets):
    order = np.argsort(-scores, kind='stable')
    ends = np.flatnonzero(np.r_[scores[order][1:] != scores[order][:-1], True])
    alerts = ends + 1
    tp = np.cumsum(y[order])[ends]
    recall_valid = (tp / int(y.sum()) >= targets['recall']) & (alerts / len(y) <= targets['maximum_alert_rate'])
    for kind in np.unique(kinds[y == 1]):
        mask = (y == 1) & (kinds == kind)
        recall_valid &= np.cumsum(mask[order])[ends] >= math.ceil(int(mask.sum()) * targets['each_observed_type_recall'])
    precision = tp / alerts
    valid = recall_valid & (precision >= targets['precision'])
    return len(ends), int(valid.sum()), float(precision[recall_valid].max()) if recall_valid.any() else None


def main():
    if audit.candidate.baseline.experiment.stopped():
        return
    plan = audit.protocol.specification()
    saved = v3.read(audit.REPORT)
    audit.verify_completed(saved)
    if saved['new_models_fit'] != 0 or saved['stage'] != 'context_sampling_paired_prefix_bound_audit_completed':
        raise ValueError('Completed no-fit audit required')
    loaded = audit.load(plan)
    _, _, _, yf, tf, nd, ad, yd, td, controls, _, _ = loaded['data']
    md, mf, b = loaded['md'], loaded['mf'], loaded['b']
    with np.load(audit.ARRAYS, allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    if any(value.dtype.hasobject for value in arrays.values()):
        raise ValueError('Nonpickle diagnostic arrays required')
    scores = {'history142': controls['history142'], 'scalar_only': expit(md.astype(np.float64) + b)}
    for name, model in loaded['models'].items():
        values, _, numeric = audit.encoding.direct.scores(model, loaded['dev'][name], md, b)
        if numeric != saved['numeric_development'][name] or not np.array_equal(values,
                np.load(v3.ROOT / loaded['records'][name]['score_path'], allow_pickle=False)):
            raise ValueError('Independent saved model/native full scores differ')
        scores[name] = values
    metrics = {name: audit.diagnostic(yd, td, value, plan['targets']) for name, value in scores.items()}
    if metrics != saved['score_metrics']:
        raise ValueError('Independent all-type full score metrics differ')
    flags = {name: value >= metrics[name]['policy']['threshold'] if metrics[name]['policy']['feasible']
        else np.zeros(len(yd), dtype=bool) for name, value in scores.items()}
    stage = (flags['context128'], scores['node_half128'] >= metrics['context128']['policy']['threshold'], flags['node_half128'])
    code = np.asarray([int(a) * 4 + int(b_) * 2 + int(c) for a, b_, c in zip(*stage, strict=True)], dtype=np.uint8)
    masks = {'all_positive': yd == 1, 'false_negative': (yd == 1) & ~stage[2], 'false_positive': (yd == 0) & stage[2],
        'night_cut_normal': (yd == 0) & (scores['node_half128'] >= saved['night_cut']['threshold'])}
    def changes(before, after):
        return {'lost_positive': (yd == 1) & before & ~after, 'recovered_positive': (yd == 1) & ~before & after,
            'new_false_positive': (yd == 0) & ~before & after, 'removed_false_positive': (yd == 0) & before & ~after}
    for name in ('context128', 'context122', 'history142'):
        masks.update({name + '_' + key: value for key, value in changes(flags[name], stage[2]).items()})
    for name, before, after in (('score_only', stage[0], stage[1]), ('threshold_only', stage[1], stage[2])):
        masks.update({name + '_' + key: value for key, value in changes(before, after).items()})
    indices = np.flatnonzero(np.logical_or.reduce(list(masks.values())))
    groups = {'normal': yd == 0, 'positive': yd == 1,
        **{kind.decode(): (yd == 1) & (td == kind) for kind in np.unique(td[yd == 1])}}
    transitions = {name: {format(k, '03b'): int((mask & (code == k)).sum()) for k in range(8)} for name, mask in groups.items()}
    if (transitions != saved['stage_transitions'] or indices.tolist() != [item['development_index'] for item in saved['cases']]
            or not np.array_equal(indices, arrays['development_indices']) or not np.array_equal(code[indices], arrays['transition_codes'])):
        raise ValueError('Independent complete cases and disjoint all-type stage transitions differ')
    for name, mask in masks.items():
        expected = {'rows': int(mask.sum()), 'positive_types': {k.decode(): int((mask & (yd == 1) & (td == k)).sum()) for k in np.unique(td[yd == 1])}}
        if expected != saved['case_masks'][name]:
            raise ValueError('Independent whole case-group membership differs')
    fit_indices = np.flatnonzero(yf == 1)
    for key, expected in (('source_rowids', loaded['source_ids']['development_rowids'][indices]),
            ('raw_margin', md[indices]), ('labels', yd[indices]), ('types', td[indices]),
            ('numeric', nd[indices]), ('categories', ad[indices]), ('relative_amount', loaded['development_amount'][indices]),
            ('encoded128', loaded['dev']['context128'].get_data().toarray()[indices]),
            ('past_positive_indices', fit_indices), ('past_positive_labels', yf[fit_indices]), ('past_positive_types', tf[fit_indices]),
            ('past_positive_encoded128', loaded['train']['context128'].get_data().toarray()[fit_indices])):
        if not np.array_equal(arrays[key], expected):
            raise ValueError('Independent full selected raw/encoded/bound-source values differ: ' + key)
    source = saved['source_mapping']['previous_full_source_mapping_preserved']
    con = sqlite3.connect(f'file:{(v3.ROOT / source["stage_path"]).as_posix()}?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    try:
        for j, item in enumerate(saved['cases']):
            i = item['development_index']
            row = con.execute('SELECT rowid,* FROM events WHERE rowid=?', (int(arrays['source_rowids'][j]),)).fetchone()
            if row is None:
                raise ValueError('Raw source row missing')
            expected = {**dict(row), 'source_global_order_index': 92369 + len(yf) + i, 'development_index': i}
            if (expected != item['source'] or item['memberships'] != [name for name, mask in masks.items() if mask[i]]
                    or row['label'] != int(yd[i]) or row['anomaly_type'].encode() != td[i]):
                raise ValueError('Independent detailed source row or memberships differ')
            audit.paired.legacy.core_fields(row, nd[i], ad[i], loaded['processor'])
    finally:
        con.close()
    paths, sums, worst = 0, 0, 0.
    for name, model in loaded['models'].items():
        native_prefix_cases = []
        for group, matrix, raw, y, types, selected in (
                ('development', loaded['dev'][name], md, yd, td, indices),
                ('training_in_sample', loaded['train'][name], mf, yf, tf, fit_indices)):
            subset = matrix.slice(selected.astype(np.int32))
            zero = xgb.DMatrix(subset.get_data(), base_margin=np.zeros(len(selected), dtype=np.float32),
                feature_names=matrix.feature_names, feature_types=matrix.feature_types, nthread=8)
            prefixes = np.zeros((len(selected), 51), dtype=np.float32)
            for k in range(1, 51):
                prefixes[:, k] = model.predict(zero, output_margin=True, iteration_range=(0, k))
            key = name + ('_prefix_correction' if group == 'development' else '_past_positive_prefix_correction')
            if not np.array_equal(prefixes, arrays[key]):
                raise ValueError('Independent every native case prefix differs')
            if group == 'development':
                native_prefix_cases = prefixes
            full_zero = xgb.DMatrix(matrix.get_data(), base_margin=np.zeros_like(raw),
                feature_names=matrix.feature_names, feature_types=matrix.feature_types, nthread=8)
            for stored in saved['native_prefix_metrics'][name][group]:
                k = stored['rounds']
                delta = np.zeros_like(raw) if k == 0 else model.predict(full_zero, output_margin=True, iteration_range=(0, k))
                values = expit(raw.astype(np.float64) + b + delta.astype(np.float64))
                checked, eligible, _ = direct_curve(y, types, values, plan['targets'])
                if (stored['metrics'] != audit.diagnostic(y, types, values, plan['targets'])
                        or stored['distinct_thresholds_checked'] != checked or stored['thresholds_meeting_all_four_goals'] != eligible
                        or stored['maximum_absolute_context'] != float(np.max(np.abs(delta)))):
                    raise ValueError('Independent full population prefix metrics/targets/bounds differ')
        trees = [json.loads(tree) for tree in model.get_dump(dump_format='json')]
        parts = {key[len(name) + 1:]: value for key, value in arrays.items() if key.startswith(name + '_')}
        parts['context'] = native_prefix_cases[:, 50]
        checked, gap = manual.verify_paths(trees, loaded['dev'][name].get_data().toarray()[indices], model.feature_names, parts)
        paths += checked
        cumulative = np.column_stack((np.zeros(len(indices)), np.cumsum(parts['manual_leaf_values'], axis=1, dtype=np.float64)))
        error = float(np.max(np.abs(cumulative - native_prefix_cases.astype(np.float64))))
        if error > 1e-5 or error != saved['path_proofs'][name]['maximum_native_manual_prefix_gap']:
            raise ValueError('Independent all51 prefix manual/native context sums differ')
        sums += len(indices) * 51; worst = max(worst, gap, error)
    rank_checks = 0
    for name, values in scores.items():
        normal = np.sort(values[yd == 0])
        expected = len(normal) - np.searchsorted(normal, values[indices], side='left')
        ties = np.searchsorted(normal, values[indices], side='right') - np.searchsorted(normal, values[indices], side='left')
        if (not np.array_equal(values[indices], arrays['scores_' + name])
                or not np.array_equal(expected, arrays['normal_at_or_above_' + name])
                or not np.array_equal(ties, arrays['normal_exact_score_ties_' + name])):
            raise ValueError('Independent all detailed scores/inclusive normal ranks/ties differ')
        rank_checks += len(indices)
    oracle = expit(md.astype(np.float64) + b + np.where(yd == 1, 1., -1.))
    bound = saved['mathematical_unit_bound_not_model']
    checked, eligible, maximum = direct_curve(yd, td, oracle, plan['targets'])
    if (not np.array_equal(oracle, arrays['label_informed_bound_oracle_scores'])
            or v3.array_digest(oracle) != bound['oracle_score_sha256']
            or checked != bound['distinct_thresholds_checked'] or eligible != bound['optimistic_thresholds_meeting_all_four_goals']
            or maximum != bound['maximum_precision_while_recall_type_and_alert_goals_met']
            or (eligible == 0) != bound['all_goals_mathematically_excluded_under_this_bound']):
        raise ValueError('Independent label-informed mathematical bound differs')
    normal = np.sort(oracle[yd == 0])
    ranks = len(normal) - np.searchsorted(normal, oracle[indices], side='left')
    if not np.array_equal(ranks, arrays['label_informed_bound_normal_rank']):
        raise ValueError('Independent bound inclusive rank differs')
    for kind in np.unique(td[yd == 1]):
        mask = (yd == 1) & (td == kind)
        expected = bound['per_type_necessary_fp'][kind.decode()]
        required = math.ceil(int(mask.sum()) * plan['targets']['each_observed_type_recall'])
        cut = float(np.sort(oracle[mask])[::-1][required - 1])
        if (expected['required'] != required or expected['minimum_normal_fp_in_optimistic_envelope_for_type_target'] != len(normal) - int(np.searchsorted(normal, cut, side='left'))
                or expected['positives_including_all_exact_ties'] != int((mask & (oracle >= cut)).sum())
                or saved['past_label_support']['past'][kind.decode()]['positive_rows'] != int(((yf == 1) & (tf == kind)).sum())):
            raise ValueError('Independent every-type past support and bound FP/tie count differs')
    output = {'stage': 'sampling_residual_native_prefix_raw_bound_verified', 'new_models_fit': 0,
        'record_sha256': v3.old.digest(audit.REPORT), 'protocol_sha256': v3.old.digest(audit.protocol.OUTPUT),
        'verification_code_sha256': v3.old.digest(__file__), 'raw_cases_verified': len(indices),
        'native_manual_paths_verified': paths, 'all51_prefix_sums_verified': sums,
        'rank_and_tie_checks': rank_checks, 'maximum_manual_native_context_gap': worst,
        'all_full_population_prefixes_verified': True, 'all_eight_stage_types_verified': True,
        'oracle_bound_verified_not_actual_model_performance': True,
        'model_or_policy_selected': False, 'independent_fraud_validation': False,
        'runtime_model_changed': False, 'operational_release_ready': False}
    if OUTPUT.exists():
        if v3.read(OUTPUT) != output:
            raise ValueError('Preserve completed sampling residual verification')
    else:
        v3.old.write_json(OUTPUT, output)
    print(json.dumps(output), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
