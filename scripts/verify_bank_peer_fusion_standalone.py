"""Independent129 reconstruction, full native outputs and all-positive800 paths."""
import json
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
import xgboost as xgb
import experiment_bank_peer_fusion_standalone as candidate

v3 = candidate.v3
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_standalone129_2022Q1_verification.json'


def matrix(numeric, categories, amounts, processor, names, scales, labels=None, weights=None):
    parts = [(numeric - processor['mean']) / processor['scale']]
    unknown = {}
    for j, (name, vocabulary) in enumerate(zip(processor['category_names'], processor['vocabularies'], strict=True)):
        encoded = (categories[:, j, None] == vocabulary[None, :]).astype(np.float64)
        unknown[name] = int((encoded.sum(axis=1) == 0).sum())
        parts.append(encoded)
    full = np.column_stack(parts).astype(np.float32)
    relative = ((amounts.astype(np.float64) - scales['mean']) / scales['scale']).astype(np.float32)
    values = np.column_stack((full, relative)).astype(np.float32)
    if values.shape != (len(numeric), 129) or not np.isfinite(values).all():
        raise ValueError('Independent full129 input differs')
    result = xgb.DMatrix(values, label=labels, weight=weights, feature_names=names, feature_types=['q'] * 129, nthread=8)
    return result, unknown, {'original_full_encoded_sha256': v3.array_digest(full),
        'expanded_encoded_sha256': v3.array_digest(values), 'scaled_amount_sha256': v3.array_digest(relative),
        'native_margin_sha256': v3.array_digest(result.get_base_margin()),
        'native_weights_sha256': v3.array_digest(result.get_weight()), 'labels_sha256': v3.array_digest(result.get_label())}


def manual_paths(model, matrix, labels):
    positive = np.flatnonzero(labels == 1)
    values = matrix.get_data().toarray()[positive]
    small = xgb.DMatrix(values, feature_names=model.feature_names, feature_types=['q'] * 129, nthread=8)
    native_ids = model.predict(small, pred_leaf=True).astype(np.int64)
    native_margin = model.predict(small, output_margin=True).astype(np.float64)
    trees = [json.loads(tree) for tree in model.get_dump(dump_format='json')]
    lookup = {name: j for j, name in enumerate(model.feature_names)}
    total, absolute = np.zeros(len(positive)), np.zeros(len(positive))
    for t, tree in enumerate(trees):
        ids, leaves = np.empty(len(positive), np.int64), np.empty(len(positive), np.float32)
        def traverse(node, rows):
            if 'leaf' in node:
                ids[rows], leaves[rows] = node['nodeid'], np.float32(node['leaf'])
                return
            left = values[rows, lookup[node['split']]] < np.float32(node['split_condition'])
            children = {child['nodeid']: child for child in node['children']}
            traverse(children[node['yes']], rows[left]); traverse(children[node['no']], rows[~left])
        traverse(tree, np.arange(len(positive)))
        if not np.array_equal(ids, native_ids[:, t]):
            raise ValueError('Every positive native/manual leaf must match')
        total += leaves.astype(np.float64); absolute += np.abs(leaves.astype(np.float64))
    gamma = len(trees) * 2. ** -24 / (1. - len(trees) * 2. ** -24)
    gaps, bounds = np.abs(total - native_margin), gamma * absolute
    if (gaps > bounds).any():
        raise ValueError('800-round native sum violates declared float32 forward-error bound')
    return {'positive_rows': len(positive), 'paths_checked': len(positive) * len(trees),
        'maximum_manual_native_margin_gap': float(gaps.max()),
        'maximum_per_row_forward_error_bound': float(bounds.max()),
        'all_per_row_bounds_passed': True, 'manual_native_leaf_ids_exact': True}


def main():
    if candidate.baseline.experiment.stopped():
        return
    plan = candidate.protocol.specification()
    record = v3.read(candidate.REPORT)
    candidate.verify_completed(record)
    if (len(record['round_training_seconds']) != 800 or record['eligible_past_tree_row_uses'] != 307971 * 800
            or record['new_base_normal_scalar_scaler_fits'] != 0 or not record['native_initial_margin_zero_full_past']):
        raise ValueError('Exactly one all-past800 independent fit and no other fits required')
    _, nf, af, yf, tf, nd, ad, yd, td, controls, original, processor = candidate.source.load_data()
    v3.old.verify_resume(candidate.signature(original), record)
    saved = candidate.source.load_processor(v3.ROOT / record['processor_path'], record['processor_sha256'])
    if not candidate.baseline.context.same_preprocessor(saved, processor):
        raise ValueError('Original processor changed')
    with np.load(v3.ROOT / record['relative_arrays_path'], allow_pickle=False) as arrays:
        past, development = arrays['past_amount'].copy(), arrays['development_amount'].copy()
        with np.load(candidate.previous.support.residual.SOURCE_IDS, allow_pickle=False) as ids:
            if not np.array_equal(arrays['past_rowids'], ids['past_oof_rowids']) or not np.array_equal(arrays['development_rowids'], ids['development_rowids']):
                raise ValueError('Independent ordered original rowIDs differ')
        with np.load(v3.ROOT / record['amount_scale_path'], allow_pickle=False) as scale:
            scales = {key: scale[key].copy() for key in scale.files}
            if (not np.array_equal(scales['mean'], arrays['mean']) or not np.array_equal(scales['scale'], arrays['scale'])
                    or scales['fit_values_sha256'].item() != v3.array_digest(past)):
                raise ValueError('Independent frozen relative scaler provenance differs')
    selection = v3.read(candidate.SELECTION)
    names = saved['numeric_names'] + [f'{name}__onehot_{j}' for name, vocabulary in
        zip(saved['category_names'], saved['vocabularies'], strict=True) for j in range(len(vocabulary))]
    names += list(candidate.previous.protocol.support.NAMES)
    if names != selection['tree_feature_names'] or names[0] != 'history142_logit':
        raise ValueError('Independent learnable base input/schema differs')
    weights = candidate.baseline.linear.past_weights(yf, tf).astype(np.float32)
    train, fu, fs = matrix(nf, af, past, saved, names, scales, yf, weights)
    dev, du, ds = matrix(nd, ad, development, saved, names, scales)
    if fs != record['matrix_signature'] or ds != record['development_matrix_signature'] or fu != record['fit_unknown_categories'] or du != record['development_unknown_categories']:
        raise ValueError('Full independent129 encoding/weights/labels differs')
    past_scores, scores = np.load(candidate.PAST_SCORES, allow_pickle=False), np.load(candidate.SCORES, allow_pickle=False)
    for part in ('checkpoint', 'artifact'):
        model = xgb.Booster(model_file=v3.ROOT / record[part + '_path'])
        attrs = candidate.adapter.attrs(record['signature'], record['processor_sha256'], record['selection_sha256'], record['amount_scale_sha256'])
        if any(model.attr(key) != value for key, value in attrs.items()):
            raise ValueError('Independent model/source bindings differ')
        config = json.loads(model.attr('standalone_training_config_json'))
        if candidate.source.fingerprint(config) != model.attr('standalone_training_config_sha256') or model.attr('standalone_completed_rounds') != '800':
            raise ValueError('Independent saved config/round binding differs')
        model.load_config(json.dumps(config))
        if candidate.adapter.validate_model(model, selection, 800) != record['tree_bound']:
            raise ValueError('Full native parameter/tree contract differs')
        if not np.array_equal(model.predict(train), past_scores) or not np.array_equal(model.predict(dev), scores):
            raise ValueError('Entire saved past/dev predictions are not bit exact')
        for matrix_value, expected in ((train, record['numeric_training']), (dev, record['numeric_development'])):
            margin, predicted = model.predict(matrix_value, output_margin=True), model.predict(matrix_value)
            gap = float(np.max(np.abs(predicted.astype(np.float64) - expit(margin.astype(np.float64)))))
            if gap > 2e-7 or v3.array_digest(margin) != expected['margin_sha256'] or v3.array_digest(predicted) != expected['score_sha256']:
                raise ValueError('Independent native margin/probability differs')
    summary = candidate.summarize(yf, tf, past_scores, yd, td, scores, controls, plan['targets'])
    if any(record[key] != value for key, value in summary.items()):
        raise ValueError('All controls/types/goals/AP/P90/night/exchanges differ')
    policy = record['policy']; threshold = policy['threshold']
    flags = scores >= threshold if policy['feasible'] else np.zeros(len(scores), bool)
    confusion = {'tp': int(((yd == 1) & flags).sum()), 'fp': int(((yd == 0) & flags).sum()),
        'fn': int(((yd == 1) & ~flags).sum()), 'tn': int(((yd == 0) & ~flags).sum())}
    if confusion != record['diagnostic']['confusion']:
        raise ValueError('Direct inclusive confusion differs')
    for kind in np.unique(td[yd == 1]):
        mask = (yd == 1) & (td == kind)
        expected = record['diagnostic']['subtypes'][kind.decode()]
        if expected['detected'] != int((mask & flags).sum()) or expected['positives'] != int(mask.sum()):
            raise ValueError('Direct every-type detection differs')
    _, counts = np.unique(scores, return_counts=True)
    tied = scores == threshold
    output = {'stage': 'standalone_full_saved_outputs_verified', 'new_models_fit': 0,
        'record_sha256': v3.old.digest(candidate.REPORT), 'protocol_sha256': v3.old.digest(candidate.protocol.OUTPUT),
        'verification_code_sha256': v3.old.digest(__file__), 'full129_inputs_exact': True,
        'full_saved_native_predictions_bit_exact': True, 'scalar_b_added': False, 'native_base_margin_empty': True,
        'confusion': confusion, 'past_manual_paths': manual_paths(model, train, yf),
        'development_manual_paths': manual_paths(model, dev, yd), 'distinct_thresholds': len(counts),
        'tie_groups': int((counts > 1).sum()), 'maximum_exact_tie_size': int(counts.max()),
        'inclusive_policy_tie': {'rows': int(tied.sum()), 'positive': int((tied & (yd == 1)).sum()), 'normal': int((tied & (yd == 0)).sum())},
        'all_types_controls_goals_and_night_checked': True, 'runtime_model_changed': False,
        'independent_fraud_validation': False, 'operational_release_ready': False}
    if OUTPUT.exists():
        if v3.read(OUTPUT) != output:
            raise ValueError('Preserve completed standalone verification')
    else:
        v3.old.write_json(OUTPUT, output)
    print(json.dumps(output), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
