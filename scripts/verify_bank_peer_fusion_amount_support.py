"""Replay all source with production features and independently sum every saved best cut."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
import audit_bank_peer_fusion_amount_support as audit

v3 = audit.v3
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_amount_support_verification.json'


def bounded_gain(g, h):
    weight = float(np.clip(-g / (h + 10.), -1., 1.))
    return -(2. * g * weight + (h + 10.) * weight * weight), weight


def check_cut(values, g, h, point):
    unique, groups = np.unique(values, return_inverse=True)
    gradient = np.bincount(groups, weights=g.astype(np.float64))
    hessian = np.bincount(groups, weights=h.astype(np.float64))
    left_g, left_h = np.cumsum(gradient)[:-1], np.cumsum(hessian)[:-1]
    right_g, right_h = gradient.sum() - left_g, hessian.sum() - left_h
    valid = (left_h >= 10.) & (right_h >= 10.)
    if point['distinct_thresholds'] != len(unique) - 1 or point['eligible_splits'] != int(valid.sum()):
        raise ValueError('Independent complete-tie child support counts differ')
    parent_gain, _ = bounded_gain(float(gradient.sum()), float(hessian.sum()))
    lw = np.clip(-left_g[valid] / (left_h[valid] + 10.), -1., 1.)
    rw = np.clip(-right_g[valid] / (right_h[valid] + 10.), -1., 1.)
    gains = -(2 * left_g[valid] * lw + (left_h[valid] + 10.) * lw * lw)
    gains -= 2 * right_g[valid] * rw + (right_h[valid] + 10.) * rw * rw
    gains -= parent_gain
    positives = int((gains > 1e-5).sum())
    maximum = float(gains.max()) if len(gains) else None
    if positives != point['positive_gain_splits']:
        raise ValueError('Independent exhaustive positive-gain count differs')
    best = point['best']
    if best is None:
        if point['eligible_splits'] or point['positive_gain_splits']:
            raise ValueError('A supported split requires a recorded best cut')
        return 0
    cut = best['threshold_right_inclusive']
    left = values < cut
    lg, lh = float(g[left].sum(dtype=np.float64)), float(h[left].sum(dtype=np.float64))
    rg, rh = float(g[~left].sum(dtype=np.float64)), float(h[~left].sum(dtype=np.float64))
    parent, _ = bounded_gain(lg + rg, lh + rh)
    gain_left, lw = bounded_gain(lg, lh)
    gain_right, rw = bounded_gain(rg, rh)
    actual = {'left_rows': int(left.sum()), 'left_gradient': lg, 'left_hessian': lh,
              'right_gradient': rg, 'right_hessian': rh, 'left_weight': lw, 'right_weight': rw,
              'split_gain': gain_left + gain_right - parent}
    if lh < 10. or rh < 10. or not left.any() or left.all():
        raise ValueError('Recorded cut violates actual child support')
    if any(abs(float(actual[key]) - float(best[key])) > 1e-5 for key in actual):
        raise ValueError('Direct bounded native-gradient sums differ')
    if abs(float(best['split_gain']) - maximum) > 1e-5:
        raise ValueError('Independent best full-tie split gain differs')
    return 1


def main():
    plan = audit.protocol.specification()
    record, contract = v3.read(audit.REPORT), v3.read(audit.CONTRACT)
    if (record['protocol_sha256'] != v3.old.digest(audit.protocol.OUTPUT)
            or record['audit_code_sha256'] != v3.old.digest(audit.__file__)
            or record['arrays_sha256'] != v3.old.digest(audit.ARRAYS)
            or record['contract_sha256'] != v3.old.digest(audit.CONTRACT)
            or record['old_candidate_record_sha256'] != v3.old.digest(audit.candidate.REPORT)):
        raise ValueError('Measured support artifact binding differs')
    data, old, model, train, dev, mf, md, weights, b = audit.load()
    _, nf, af, yf, tf, nd, ad, yd, td, controls, original, processor = data
    past, development, fit_ids, dev_ids, replay = audit.source_replay(plan, yf, tf, yd, td, production=True)
    with np.load(audit.ARRAYS, allow_pickle=False) as saved:
        expected_keys = {'past_amount', 'development_amount', 'mean', 'scale', 'past_rowids',
                         'development_rowids', 'past_leaf_groups'}
        if set(saved.files) != expected_keys or any(saved[k].dtype.hasobject for k in saved.files):
            raise ValueError('Exact nonpickle measured amount arrays required')
        for key, values in (('past_amount', past), ('development_amount', development),
                            ('past_rowids', fit_ids), ('development_rowids', dev_ids)):
            if not np.array_equal(saved[key], values):
                raise ValueError('Independent entire original source replay differs')
        mean, scale = past.astype(np.float64).mean(axis=0), past.astype(np.float64).std(axis=0)
        scale[scale <= 1e-12] = 1.
        if not np.array_equal(mean, saved['mean']) or not np.array_equal(scale, saved['scale']):
            raise ValueError('All-past-only six-column scaling differs')
        old_fit, old_dev = train.get_data().toarray(), dev.get_data().toarray()
        fit = np.concatenate((old_fit, ((past.astype(np.float64) - mean) / scale).astype(np.float32)), axis=1)
        development_encoded = np.concatenate((old_dev, ((development.astype(np.float64) - mean) / scale).astype(np.float32)), axis=1)
        if (fit.shape != (307971, 128) or development_encoded.shape != (385429, 128)
                or v3.array_digest(fit) != record['past_encoded_sha256']
                or v3.array_digest(development_encoded) != record['development_encoded_sha256']
                or not np.array_equal(fit[:, :122], old_fit)
                or not np.array_equal(development_encoded[:, :122], old_dev)):
            raise ValueError('Actual128 full native encoding or frozen122 values differ')
        if (contract['tree_feature_names'] != train.feature_names + list(audit.protocol.NAMES)
                or contract['tree_feature_count'] != 128 or contract['expanded_full_input_feature_count'] != 129
                or contract['original_processor_sha256'] != old['processor_sha256']
                or contract['original_selection_sha256'] != old['selection_sha256']
                or contract['original_scalar_sha256'] != old['scalar_sha256']
                or contract['parameters'] != plan['parameters'] or contract['rounds'] != 50
                or contract['targets'] != plan['targets'] or contract['new_research_fits'] != 0):
            raise ValueError('Preserved old model/processor/scalar and expanded contract differ')
        groups = saved['past_leaf_groups'].copy()
    if audit.stats(past) != record['past_stats'] or audit.stats(development) != record['development_stats']:
        raise ValueError('Whole measured numeric summary differs')
    leaves = model.predict(train, pred_leaf=True).astype(np.int32)
    signatures, inverse = np.unique(leaves, axis=0, return_inverse=True)
    if not np.array_equal(groups, inverse) or len(signatures) != record['native50_leaf_signatures']:
        raise ValueError('Actual complete50 native leaf signatures differ')
    checked = 0
    values = fit[:, 122:]
    for rounds, name in ((0, 'before_fit'), (50, 'after_saved50')):
        p = audit.mechanism.probabilities_before(model, train, rounds)
        g = ((p - train.get_label()) * train.get_weight()).astype(np.float32)
        h = (np.maximum(p * (np.float32(1.) - p), np.float32(1e-16)) * train.get_weight()).astype(np.float32)
        for j, field in enumerate(audit.protocol.NAMES):
            checked += check_cut(values[:, j], g, h, record['stages'][name][field])
        if rounds == 50:
            final_g, final_h = g, h
    mixed_ids = set()
    mixed_positive = 0
    for group in record['mixed_leaf_groups']:
        group_id = group['leaf_signature_group']
        selected = inverse == group_id
        if (group_id in mixed_ids or group['rows'] != int(selected.sum())
                or group['positives'] != int(yf[selected].sum())
                or not 0 < group['positives'] < group['rows']):
            raise ValueError('Mixed native-leaf group membership differs')
        mixed_ids.add(group_id)
        local = values[selected]
        varying = [name for j, name in enumerate(audit.protocol.NAMES) if np.any(local[:, j] != local[0, j])]
        if varying != group['varying_new_fields']:
            raise ValueError('Measured within-leaf input variation differs')
        for j, field in enumerate(audit.protocol.NAMES):
            point = group['support'][field]
            checked += check_cut(local[:, j], final_g[selected], final_h[selected], point)
            mixed_positive += point['positive_gain_splits']
    expected_ids = {i for i in range(len(signatures)) if 0 < int(yf[inverse == i].sum()) < int((inverse == i).sum())}
    root_positive = sum(p['positive_gain_splits'] for p in record['stages']['before_fit'].values())
    if (mixed_ids != expected_ids or mixed_positive != record['mixed_leaf_positive_gain_splits']
            or root_positive != record['before_fit_positive_gain_splits']):
        raise ValueError('All mixed groups or measured support totals differ')
    gate = root_positive > 0 and mixed_positive > 0 and any(g['varying_new_fields'] for g in record['mixed_leaf_groups'])
    if gate != record['candidate_supported_by_measured_past'] or gate != contract['candidate_declared_for_one_next_unit_fit']:
        raise ValueError('Measured declaration gate differs')
    original_replay = dict(replay, production_replay=False)
    if original_replay != record['source_replay']:
        raise ValueError('Complete independent source populations differ')
    output = {'stage': 'measured_relative_amount_support_verified', 'new_research_fits': 0,
        'audit_sha256': v3.old.digest(audit.REPORT), 'protocol_sha256': v3.old.digest(audit.protocol.OUTPUT),
        'verification_code_sha256': v3.old.digest(__file__), 'source_rows_replayed': replay['source_rows'],
        'six_values_checked': replay['source_rows'] * 6, 'all_float32_source_values_exact': True,
        'past_rows': len(past), 'development_rows': len(development), 'native_tree_feature_count': 128,
        'direct_saved_best_split_checks': checked, 'all_mixed_native_leaf_groups': len(mixed_ids),
        'candidate_supported_by_measured_past': bool(gate), 'new_model_performance_measured': False,
        'predicted_performance_reported': False, 'independent_fraud_validation': False, 'runtime_model_changed': False}
    if OUTPUT.exists():
        if v3.read(OUTPUT) != output:
            raise ValueError('Preserve completed measured support verification')
    else:
        v3.old.write_json(OUTPUT, output)
    print(json.dumps(output), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
