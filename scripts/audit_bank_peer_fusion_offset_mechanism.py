"""Inspect past-only root gains and replay a separately declared numeric formula."""
import json
import time

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
import xgboost as xgb

import bank_peer_fusion_offset_diagnostic_protocol as protocol
import audit_bank_peer_fusion_offset_failure as rejected

candidate, v3, baseline = rejected.candidate, rejected.v3, rejected.baseline
REPORT = v3.ROOT / 'reports/bank_peer_fusion_offset_mechanism.json'
SCORES = candidate.SCORES.with_name('context-xgb-offset50-2022Q1-composed64.npy')


def gain(gradient, hessian, limit=1., regularization=10.):
    g, h = np.asarray(gradient, dtype=np.float64), np.asarray(hessian, dtype=np.float64)
    if (g.shape != h.shape or not np.isfinite(g).all() or not np.isfinite(h).all() or (h <= 0).any()
            or not np.isfinite(limit) or not np.isfinite(regularization) or limit < 0 or regularization < 0):
        raise ValueError('Finite aligned positive Hessian sums required')
    weight = -g / (h + regularization)
    if limit:
        weight = np.clip(weight, -limit, limit)
    return -(2 * g * weight + (h + regularization) * weight * weight), weight


def derivatives(probability, labels, weights):
    if (probability.dtype != np.float32 or labels.dtype != np.float32 or weights.dtype != np.float32
            or probability.shape != labels.shape or weights.shape != labels.shape
            or not np.isfinite(probability).all() or not np.isfinite(weights).all()
            or (weights <= 0).any() or not np.isin(labels, [0., 1.]).all()
            or (probability < 0).any() or (probability > 1).any()):
        raise ValueError('Aligned native logistic probabilities/labels/weights required')
    return ((probability - labels) * weights).astype(np.float32), (
        np.maximum(probability * (np.float32(1.) - probability), np.float32(1e-16)) * weights).astype(np.float32)


def column_splits(values, gradients, hessians):
    if (values.ndim != 1 or values.shape != gradients.shape or values.shape != hessians.shape
            or not len(values) or not np.isfinite(values).all() or not np.isfinite(gradients).all()
            or not np.isfinite(hessians).all() or (hessians <= 0).any()):
        raise ValueError('Aligned finite past split inputs required')
    order = np.argsort(values, kind='stable')
    sorted_values = values[order]
    ends = np.flatnonzero(sorted_values[1:] > sorted_values[:-1]) + 1
    cumulative_g = np.cumsum(gradients[order], dtype=np.float64)
    cumulative_h = np.cumsum(hessians[order], dtype=np.float64)
    lg, lh = cumulative_g[ends - 1], cumulative_h[ends - 1]
    rg, rh = cumulative_g[-1] - lg, cumulative_h[-1] - lh
    valid = (lh >= 10.) & (rh >= 10.)
    lg, lh, rg, rh, ends = lg[valid], lh[valid], rg[valid], rh[valid], ends[valid]
    parent, parent_weight = gain(cumulative_g[-1], cumulative_h[-1])
    free_parent, _ = gain(cumulative_g[-1], cumulative_h[-1], 0.)
    if not len(ends):
        return {'distinct_thresholds': int(len(valid)), 'eligible_splits': 0, 'best': None,
                'both_children_same_saturated_weight': 0, 'positive_gain_splits': 0,
                'maximum_unrestricted_gain': None}
    left, lw = gain(lg, lh)
    right, rw = gain(rg, rh)
    delta = left + right - parent
    free_left, _ = gain(lg, lh, 0.)
    free_right, _ = gain(rg, rh, 0.)
    best = int(np.argmax(delta))
    same = (abs(float(parent_weight)) == 1.) & (lw == parent_weight) & (rw == parent_weight)
    return {'distinct_thresholds': int(len(valid)), 'eligible_splits': len(ends),
            'both_children_same_saturated_weight': int(same.sum()),
            'positive_gain_splits': int((delta > 1e-5).sum()),
            'maximum_unrestricted_gain': float((free_left + free_right - free_parent).max()),
            'best': {'threshold_right_inclusive': float(sorted_values[ends[best]]),
                     'left_rows': int(ends[best]), 'left_gradient': float(lg[best]), 'left_hessian': float(lh[best]),
                     'right_gradient': float(rg[best]), 'right_hessian': float(rh[best]),
                     'left_weight': float(lw[best]), 'right_weight': float(rw[best]),
                     'split_gain': float(delta[best])}}


def probabilities_before(model, matrix, completed):
    if completed == 0:
        initial = xgb.Booster(params={'objective': 'binary:logistic', 'base_score': .5, 'nthread': 8}, cache=[matrix])
        if initial.num_boosted_rounds() != 0:
            raise ValueError('Unfitted initial-margin predictor required')
        return initial.predict(matrix)
    return model.predict(matrix, iteration_range=(0, completed))


def past_snapshots(model, matrix, labels, kinds):
    values = matrix.get_data().toarray()
    weights = matrix.get_weight()
    output = {}
    for completed in protocol.SNAPSHOTS:
        probabilities = probabilities_before(model, matrix, completed)
        g, h = derivatives(probabilities, matrix.get_label(), weights)
        total_g, total_h = float(g.sum(dtype=np.float64)), float(h.sum(dtype=np.float64))
        root_gain, root_weight = gain(total_g, total_h)
        groups = {}
        for name, mask in [('normal', labels == 0), ('positive', labels == 1)] + [
                (kind.decode(), (labels == 1) & (kinds == kind)) for kind in np.unique(kinds[labels == 1])]:
            groups[name] = {'rows': int(mask.sum()), 'weight_sum': float(weights[mask].sum(dtype=np.float64)),
                            'gradient_sum': float(g[mask].sum(dtype=np.float64)),
                            'hessian_sum': float(h[mask].sum(dtype=np.float64)),
                            'native_probability_quantiles': np.quantile(probabilities[mask], [0., .25, .5, .75, 1.]).tolist()}
        fields = {name: column_splits(values[:, j], g, h) for j, name in enumerate(matrix.feature_names)}
        bests = [value['best']['split_gain'] for value in fields.values() if value['best']]
        free = [value['maximum_unrestricted_gain'] for value in fields.values() if value['best']]
        output[str(completed)] = {'before_round': completed + 1, 'gradient_sum': total_g, 'hessian_sum': total_h,
                                 'unclipped_root_weight': -total_g / (total_h + 10.), 'clipped_root_weight': float(root_weight),
                                 'root_gain': float(root_gain), 'groups': groups, 'fields': fields,
                                 'eligible_splits': sum(value['eligible_splits'] for value in fields.values()),
                                 'both_children_same_saturated_weight': sum(value['both_children_same_saturated_weight'] for value in fields.values()),
                                 'positive_gain_splits': sum(value['positive_gain_splits'] for value in fields.values()),
                                 'maximum_split_gain': max(bests) if bests else None,
                                 'maximum_unrestricted_gain': max(free) if free else None}
        print(json.dumps({'past_before_round': completed + 1, 'root_weight': float(root_weight),
                          'best_split_gain': output[str(completed)]['maximum_split_gain'],
                          'positive_gain_splits': output[str(completed)]['positive_gain_splits']}), flush=True)
    return output


def leaf_reference(model, matrix):
    indices = model.predict(matrix, pred_leaf=True, strict_shape=False)
    if indices.ndim != 2 or indices.shape != (matrix.num_row(), model.num_boosted_rounds()):
        raise ValueError('One native leaf ID per row/tree required')
    total = np.zeros(matrix.num_row(), dtype=np.float64)
    for j, tree in enumerate(model.get_dump(dump_format='json')):
        nodes, leaves = [json.loads(tree)], {}
        while nodes:
            node = nodes.pop()
            if 'leaf' in node:
                leaves[node['nodeid']] = float(np.float32(node['leaf']))
            nodes.extend(node.get('children', []))
        ids = indices[:, j].astype(np.int64)
        if not np.array_equal(ids, indices[:, j]) or not np.isin(ids, list(leaves)).all():
            raise ValueError('Native prediction returned an unknown leaf ID')
        for node, leaf in leaves.items():
            total[ids == node] += leaf
    return total


def compose(model, matrix, *, margin):
    if (not isinstance(margin, np.ndarray) or margin.dtype != np.float32 or margin.shape != (matrix.num_row(),)
            or not np.isfinite(margin).all() or not np.array_equal(matrix.get_base_margin(), margin)):
        raise ValueError('Explicit aligned native float32 base margin required for new composition')
    zero = xgb.DMatrix(matrix.get_data(), base_margin=np.zeros_like(margin),
                       feature_names=matrix.feature_names, feature_types=matrix.feature_types, nthread=8)
    trees = model.predict(zero, output_margin=True).astype(np.float64)
    reference = leaf_reference(model, zero)
    combined = margin.astype(np.float64) + trees
    scores = expit(combined)
    error = float(np.max(np.abs(trees - reference)))
    bound = float(np.max(np.abs(combined - margin)))
    if (not np.isfinite(scores).all() or not np.isfinite(trees).all() or bound > 1.00001
            or np.max(np.abs(reference)) > 1.00001 or error > 1e-5):
        raise ValueError('New float64 composition still must satisfy frozen correction/tolerance limits')
    return scores, {'tree_only_vs_float64_leaf_sum_max_error': error,
                    'maximum_absolute_composed_correction': bound,
                    'base_margin_addition_max_error': float(np.max(np.abs((combined - margin) - trees))),
                    'numeric_contract_passed': True, 'inference_contract_version': 1}


def run():
    if baseline.experiment.stopped():
        return
    started = time.monotonic()
    plan = protocol.specification()
    data, record, model, train, dev, mf, md = rejected.load()
    if record['checkpoint_sha256'] != plan['source_checkpoint_sha256']:
        raise ValueError('Only the separately declared existing checkpoint may be inspected')
    snapshots = past_snapshots(model, train, data[3], data[4])
    past_head = data[10]['base_heads']['past_oof']['models']['history142']
    original_past = np.load(v3.ROOT / past_head['score_path'], allow_pickle=False)
    candidate_plan = v3.read(candidate.protocol.OUTPUT)
    epsilon = candidate_plan['base_margin']['clip_epsilon']
    clip = {name: {'rows': int(mask.sum()), 'at_or_below_clip_epsilon': int((original_past[mask] <= epsilon).sum()),
                   'at_or_above_upper_clip': int((original_past[mask] >= 1 - epsilon).sum())}
            for name, mask in [('normal', data[3] == 0), ('positive', data[3] == 1)]}
    scores, numerical = compose(model, dev, margin=md)
    _, past_numerical = compose(model, train, margin=mf)
    native = np.load(rejected.SCORES, allow_pickle=False)
    old_report = v3.read(rejected.REPORT)
    if v3.old.digest(rejected.SCORES) != old_report['score_sha256'] or not np.array_equal(native, model.predict(dev)):
        raise ValueError('Preserved rejected native scores must still match')
    metrics = baseline.experiment.peer.history.diagnostic(data[7], data[8], scores, candidate_plan['targets'])
    def flags(values, policy):
        return values >= policy['threshold'] if policy['feasible'] else np.zeros(len(values), dtype=bool)
    changes, _ = candidate.protocol.audit.exchanges(data[7], data[8], flags(native, old_report['policy']), flags(scores, metrics['policy']))
    restored_processor = candidate.load_processor(candidate.PROCESSOR, record['processor_sha256'])
    restored_dev, _, _ = candidate.prepare(data[5], data[6], restored_processor, margin=md)
    restored_model = candidate.restore(candidate.CHECKPOINT, record['checkpoint_sha256'], data[10], restored_processor,
                                       record['processor_sha256'], 50)
    replay, replay_numerical = compose(restored_model, restored_dev, margin=md)
    if not np.array_equal(scores, replay) or numerical != replay_numerical:
        raise ValueError('Full new-composition checkpoint/processor reload predictions differ')
    if SCORES.exists():
        if not np.array_equal(scores, np.load(SCORES, allow_pickle=False)):
            raise ValueError('Preserve existing separately composed scores')
    else:
        v3.old.save_scores(SCORES, scores)
    output = {'stage': 'offset_past_mechanism_and_separate_numerics_audited', 'new_models_fit': 0,
              'protocol_sha256': v3.old.digest(protocol.OUTPUT), 'audit_code_sha256': v3.old.digest(__file__),
              'candidate_signature': data[10], 'candidate_record_sha256': v3.old.digest(candidate.REPORT),
              'rejection_report_sha256': v3.old.digest(rejected.REPORT), 'fit_rows': len(data[3]),
              'development_rows': len(data[7]), 'past_base_probability_clip_counts': clip,
              'past_root_snapshots': snapshots, 'all50_original_trees_constant': True,
              'new_formula_development': numerical, 'new_formula_training': past_numerical,
              'old_numeric_failure_preserved': True, 'candidate_remains_rejected': True,
              'maximum_score_difference_from_native': float(np.max(np.abs(scores - native))),
              'new_composition_full_reload_exact': True, **metrics,
              'diagnostic_detection_changes_vs_rejected_native': changes,
              'original_native_score_sha256': old_report['score_sha256'],
              'score_path': SCORES.relative_to(v3.ROOT).as_posix(), 'score_sha256': v3.old.digest(SCORES),
              'scope': plan['split_limit'], 'root_derivatives_are_past_only': True,
              'new_unrestricted_fit_or_setting_selected': False, 'common_policy_selected': False,
              'runtime_model_changed': False, 'independent_features_regenerated': False,
              'independent_fraud_validation': False, 'operational_release_ready': False}
    if REPORT.exists():
        if any(v3.read(REPORT).get(key) != value for key, value in output.items()):
            raise ValueError('Preserve completed no-fit mechanism audit')
    else:
        output['seconds'] = round(time.monotonic() - started, 3)
        v3.old.write_json(REPORT, output)
    print(json.dumps({key: output[key] for key in ('stage', 'new_models_fit', 'ap', 'diagnostic',
                     'new_formula_development', 'maximum_score_difference_from_native')}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
