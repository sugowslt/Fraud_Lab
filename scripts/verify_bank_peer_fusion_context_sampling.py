"""Independently replay full sampling inputs/scores/paths/ties without training."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
import xgboost as xgb
import experiment_bank_peer_fusion_context_sampling as candidate
import verify_bank_peer_fusion_relative_amount as encoding

v3 = candidate.v3
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_context-xgb-node-half128_2022Q1_verification.json'


def independent_paths(model, train, dev, yf, tf, yd, td):
    past = model.predict(train, pred_leaf=True).astype(np.int64)
    development = model.predict(dev, pred_leaf=True).astype(np.int64)
    def population(leaves, y):
        _, inverse = np.unique(leaves, axis=0, return_inverse=True)
        normal = np.bincount(inverse[y == 0], minlength=int(inverse.max()) + 1)
        positive = np.bincount(inverse[y == 1], minlength=len(normal))
        mixed = (normal > 0) & (positive > 0)
        return {'groups': len(normal), 'mixed_groups': int(mixed.sum()),
            'positive_only_groups': int(((normal == 0) & (positive > 0)).sum()),
            'positive_rows_with_normal_same_path': int((normal[inverse[y == 1]] > 0).sum()),
            'positive_rows_in_mixed_groups': int(positive[mixed].sum())}
    positive_past = {row.tobytes() for row in past[yf == 1]}
    support = {kind.decode(): {'positives': int(((yd == 1) & (td == kind)).sum()),
        'no_past_positive_same_complete_path': sum(row.tobytes() not in positive_past
            for row in development[(yd == 1) & (td == kind)])} for kind in np.unique(td[yd == 1])}
    result = {'past': population(past, yf), 'development': population(development, yd),
        'development_type_past_support': support, 'past_native_leaf_sha256': v3.array_digest(past),
        'development_native_leaf_sha256': v3.array_digest(development)}
    # Independently traverse every tree for ALL past and development positives.
    trees = [json.loads(tree) for tree in model.get_dump(dump_format='json')]
    checked, maximum_gap = 0, 0.
    names = model.feature_names
    lookup = {name: j for j, name in enumerate(names)}
    for matrix, y, leaves in ((train, yf, past), (dev, yd, development)):
        indices = np.flatnonzero(y == 1)
        values = matrix.get_data().toarray()[indices]
        positive = xgb.DMatrix(values, feature_names=names, feature_types=['q'] * 128,
            base_margin=np.zeros(len(indices), dtype=np.float32), nthread=8)
        delta = model.predict(positive, output_margin=True)
        for j, i in enumerate(indices):
            total = 0.
            for t, tree in enumerate(trees):
                node = tree
                while 'split' in node:
                    cut = np.float32(node['split_condition'])
                    child = node['yes'] if values[j, lookup[node['split']]] < cut else node['no']
                    node = next(c for c in node['children'] if c['nodeid'] == child)
                if node['nodeid'] != leaves[i, t]:
                    raise ValueError('Every positive native/manual leaf must match')
                total += float(np.float32(node['leaf'])); checked += 1
            maximum_gap = max(maximum_gap, abs(total - float(delta[j])))
    if maximum_gap > 1e-5:
        raise ValueError('Manual positive context sum differs')
    return result, checked, maximum_gap


def main():
    if candidate.baseline.experiment.stopped():
        return
    plan = candidate.protocol.specification()
    record = v3.read(candidate.REPORT)
    candidate.verify_completed(record)
    if (record['stage'] != candidate.TERMINAL or record['completed_rounds'] != 50
            or len(record['round_loss']) != 50 or len(record['round_seconds']) != 50
            or record['eligible_past_tree_row_uses'] != 307971 * 50
            or record['actual_research_candidate_fits'] != 1 or record['scalar_component_fits'] != 0
            or record['base_or_normal_component_fits'] != 0 or record['parameters'] != plan['parameters']):
        raise ValueError('Exactly one complete all-past50 fit and no other fits required')
    _, nf, af, yf, tf, nd, ad, yd, td, controls, original, processor = candidate.source.load_data()
    sig = candidate.signature(original)
    v3.old.verify_resume(sig, record)
    saved = candidate.source.load_processor(v3.ROOT / record['processor_path'], record['processor_sha256'])
    if not candidate.baseline.context.same_preprocessor(processor, saved):
        raise ValueError('Original processor changed')
    # Read the immutable original scaler and arrays directly; do not fit a new scaler.
    with np.load(v3.ROOT / record['relative_arrays_path'], allow_pickle=False) as source:
        past, development = source['past_amount'].copy(), source['development_amount'].copy()
        with np.load(candidate.previous.support.residual.SOURCE_IDS, allow_pickle=False) as ids:
            if (not np.array_equal(source['past_rowids'], ids['past_oof_rowids'])
                    or not np.array_equal(source['development_rowids'], ids['development_rowids'])):
                raise ValueError('Independent ordered original row IDs differ')
        with np.load(v3.ROOT / record['amount_scale_path'], allow_pickle=False) as scale:
            scales = {key: scale[key].copy() for key in scale.files}
            if (not np.array_equal(scales['mean'], source['mean'])
                    or not np.array_equal(scales['scale'], source['scale'])
                    or scales['fit_values_sha256'].item() != v3.array_digest(past)):
                raise ValueError('Independent reused scaler/input provenance differs')
    selection = v3.read(v3.ROOT / record['selection_path'])
    mf, md = nf[:, 0].astype(np.float32), nd[:, 0].astype(np.float32)
    weights = candidate.baseline.linear.past_weights(yf, tf).astype(np.float32)
    b = candidate.previous.original.source_scalar(record, mf, yf, tf, weights)
    train, fu, fs = encoding.matrix(nf, af, past, saved, selection, scales, mf, b, yf, weights)
    dev, du, ds = encoding.matrix(nd, ad, development, saved, selection, scales, md, b)
    fs.update(raw_fit_margin_sha256=v3.array_digest(mf),
        native_fit_margin_sha256=v3.array_digest(train.get_base_margin()),
        native_weights_sha256=v3.array_digest(train.get_weight()), labels_sha256=v3.array_digest(train.get_label()))
    prior = v3.read(candidate.previous.REPORT)
    if (fs != record['matrix_signature'] or fs != prior['matrix_signature'] or fu != record['fit_unknown_categories']
            or ds != record['development_matrix_signature'] or ds != prior['development_matrix_signature']
            or du != record['development_unknown_categories']):
        raise ValueError('Independent entire original128 inputs/margins/weights/labels differ')
    stored = np.load(candidate.SCORES, allow_pickle=False)
    for part in ('checkpoint', 'artifact'):
        model = xgb.Booster(model_file=v3.ROOT / record[part + '_path'])
        expected = candidate.adapter.attrs(sig, record['scalar_sha256'], record['processor_sha256'],
            record['selection_sha256'], record['amount_scale_sha256'])
        if any(model.attr(key) != value for key, value in expected.items()):
            raise ValueError('Independent saved sampling/scaler/parameter attrs differ')
        signed_params = json.loads(model.attr('sampling_parameters_json'))
        if signed_params != plan['parameters'] or signed_params != record['parameters']:
            raise ValueError('Saved new sampling parameters differ')
        # Read the native config independently, including its exact saved RNG state.
        config = model.attr('sampling_training_config_json')
        native_saved = json.loads(config)
        if (candidate.source.fingerprint(native_saved) != model.attr('sampling_training_config_sha256')
                or model.attr('sampling_completed_rounds') != '50'
                or not native_saved['learner']['generic_param'].get('rng_state')
                or native_saved['learner']['generic_param']['seed_per_iteration'] != '0'):
            raise ValueError('Independent exact native RNG/config binding differs')
        model.load_config(config)
        if candidate.adapter.validate_model(model, selection, 50) != record['tree_bound']:
            raise ValueError('Entire native parameter/tree/leaf bounds differ')
        native = json.loads(model.save_config())['learner']['gradient_booster']['tree_train_param']
        if (float(native['colsample_bynode']) != .5 or any(float(native[k]) != 1.
                for k in ('subsample', 'colsample_bytree', 'colsample_bylevel'))):
            raise ValueError('Independent restored native sampling policy differs')
        scores, delta, numeric = encoding.direct.scores(model, dev, md, b)
        fit_scores, fit_delta, fit_numeric = encoding.direct.scores(model, train, mf, b)
        if (not np.array_equal(stored, scores) or numeric != record['numeric_development']
                or fit_numeric != record['numeric_training']):
            raise ValueError('Independent full saved outputs differ')
    result = candidate.summarize(yf, tf, fit_scores, fit_delta, yd, td, scores, delta,
        mf, md, b, weights, controls, plan['targets'])
    if any(record[k] != value for k, value in result.items()):
        raise ValueError('All-type/full control exchanges/AP/P90/four goals/night differ')
    threshold = record['policy']['threshold']
    flags = scores >= threshold if record['policy']['feasible'] else np.zeros(len(yd), dtype=bool)
    confusion = {'tp': int(((yd == 1) & flags).sum()), 'fp': int(((yd == 0) & flags).sum()),
        'fn': int(((yd == 1) & ~flags).sum()), 'tn': int(((yd == 0) & ~flags).sum())}
    if confusion != record['diagnostic']['confusion']:
        raise ValueError('Direct inclusive confusion differs')
    for kind in np.unique(td[yd == 1]):
        mask = (yd == 1) & (td == kind)
        subtype = record['diagnostic']['subtypes'][kind.decode()]
        if subtype['positives'] != int(mask.sum()) or subtype['detected'] != int((mask & flags).sum()):
            raise ValueError('Direct every-type positive/detected count differs')
    path_result, checked, gap = independent_paths(model, train, dev, yf, tf, yd, td)
    if path_result != record['path_statistics']:
        raise ValueError('Independent full native path diversity/support differs')
    unique, counts = np.unique(scores, return_counts=True)
    tied = scores == threshold
    output = {'stage': 'context_sampling_full_saved_outputs_verified', 'new_models_fit': 0,
        'record_sha256': v3.old.digest(candidate.REPORT), 'protocol_sha256': v3.old.digest(candidate.protocol.OUTPUT),
        'verification_code_sha256': v3.old.digest(__file__), 'all_original128_inputs_exact': True,
        'all_saved_checkpoint_artifact_scores_exact': True, 'restored_native_bynode_half': True,
        'native_rng_config_restored_and_bound': True,
        'all_types_controls_goals_and_night_checked': True, 'confusion': confusion,
        'all_positive_native_manual_paths_checked': checked, 'maximum_manual_context_gap': gap,
        'path_statistics': path_result, 'distinct_score_thresholds': len(unique),
        'tie_groups': int((counts > 1).sum()), 'maximum_exact_tie_size': int(counts.max()),
        'inclusive_policy_tie': {'rows': int(tied.sum()), 'positive': int((tied & (yd == 1)).sum()),
            'normal': int((tied & (yd == 0)).sum())},
        'runtime_model_changed': False, 'common_policy_selected': False,
        'independent_fraud_validation': False, 'operational_release_ready': False}
    if OUTPUT.exists():
        if v3.read(OUTPUT) != output:
            raise ValueError('Preserve completed sampling verification')
    else:
        v3.old.write_json(OUTPUT, output)
    print(json.dumps(output), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
