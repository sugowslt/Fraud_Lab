"""Strict128 model and six-scaler binding; original123/122 contracts stay exact."""
import json
import numpy as np
import xgboost as xgb
import bank_peer_fusion_relative_amount_execution_protocol as protocol
import bank_peer_fusion_amount_adapter as extension

original = protocol.support.candidate
source, v3, calibrated = original.source, original.v3, original.old


def scale_arrays(past):
    mean, scale = extension.fit_scale(past)
    return {'format_version': np.asarray(1, dtype=np.int32), 'mean': mean, 'scale': scale,
        'names': np.asarray(protocol.support.NAMES, dtype='<U80'),
        'fit_values_sha256': np.asarray(v3.array_digest(past), dtype='<U64'),
        'source_arrays_sha256': np.asarray(protocol.learning()['relative_arrays_sha256'], dtype='<U64')}


def validate_scale(arrays):
    keys = {'format_version', 'mean', 'scale', 'names', 'fit_values_sha256', 'source_arrays_sha256'}
    if (set(arrays) != keys or any(not isinstance(value, np.ndarray) or value.dtype.hasobject for value in arrays.values())
            or arrays['format_version'].dtype != np.int32 or arrays['format_version'].shape != ()
            or arrays['format_version'].item() != 1 or arrays['names'].dtype.kind != 'U'
            or arrays['names'].tolist() != list(protocol.support.NAMES)
            or arrays['mean'].dtype != np.float64 or arrays['scale'].dtype != np.float64
            or arrays['mean'].shape != (6,) or arrays['scale'].shape != (6,)
            or not np.isfinite(arrays['mean']).all() or not np.isfinite(arrays['scale']).all()
            or (arrays['scale'] <= 0).any()
            or any(arrays[key].shape != () or arrays[key].dtype.kind != 'U' or len(arrays[key].item()) != 64
                   for key in ('fit_values_sha256', 'source_arrays_sha256'))
            or arrays['source_arrays_sha256'].item() != protocol.learning()['relative_arrays_sha256']):
        raise ValueError('Strict version1 float64 six-scaler/source binding required')
    return arrays['mean'], arrays['scale']


def load_scale(path, sha):
    if v3.old.digest(path) != sha:
        raise ValueError('Relative scaler checksum differs')
    with np.load(path, allow_pickle=False) as saved:
        result = {key: saved[key].copy() for key in saved.files}
    validate_scale(result)
    return result


def manifest(processor, processor_sha, scale_sha):
    old = original.adapter.manifest(processor, processor_sha)
    names = old['tree_feature_names'] + list(protocol.support.NAMES)
    plan = protocol.learning()
    if names != plan['tree_feature_names']:
        raise ValueError('Exact original122 plus declared6 feature order required')
    return {'format_version': 1, 'learning_protocol_sha256': v3.old.digest(protocol.LEARNING),
        'original_selection': old, 'processor_sha256': processor_sha, 'amount_scale_sha256': scale_sha,
        'relative_source_arrays_sha256': plan['relative_arrays_sha256'],
        'original_full_input_feature_count': 123, 'expanded_full_input_feature_count': 129,
        'tree_feature_names': names, 'tree_feature_count': 128,
        'mandatory_base_margin_preserved': True, 'frozen_scalar_preserved': True}


def validate_selection(selection, processor, processor_sha, scale_sha):
    if selection != manifest(processor, processor_sha, scale_sha):
        raise ValueError('Exact128 selection/processor/six-scaler binding required')


def prepare(numeric, categories, amounts, processor, selection, scales, *, processor_sha,
            scale_sha, raw_margin, b, labels=None, weights=None):
    validate_selection(selection, processor, processor_sha, scale_sha)
    mean, scale = validate_scale(scales)
    old, unknown, proof = original.adapter.prepare(numeric, categories, processor,
        selection['original_selection'], processor_sha=processor_sha, raw_margin=raw_margin,
        b=b, labels=labels, weights=weights)
    matrix = extension.extend(old, amounts, mean, scale)
    return matrix, unknown, {'original_full_encoded_sha256': proof['full_encoded_sha256'],
        'original_selected_encoded_sha256': proof['selected_encoded_sha256'],
        'expanded_encoded_sha256': v3.array_digest(matrix.get_data().toarray()),
        'scaled_amount_sha256': v3.array_digest(extension.scaled(amounts, mean, scale))}


def validate_model(model, selection, completed):
    if type(completed) is not int or not 1 <= completed <= 50:
        raise ValueError('Completed128 rounds must be within declared50')
    plan = protocol.learning()
    names = selection['tree_feature_names']
    config = json.loads(model.save_config())['learner']
    trees = model.get_dump(dump_format='json')
    if (names != plan['tree_feature_names'] or selection['tree_feature_count'] != 128
            or model.num_features() != 128 or model.feature_names != names or model.feature_types != ['q'] * 128
            or model.num_boosted_rounds() != completed or len(trees) != completed
            or config['objective']['name'] != 'binary:logistic'
            or config['gradient_booster']['name'] != 'gbtree'):
        raise ValueError('Strict128 binary one-tree-per-round model required')
    limit = plan['parameters']['eta'] * plan['parameters']['max_delta_step']
    maxima, roots, features, count = [], {}, {}, 0
    for dumped in trees:
        tree = json.loads(dumped)
        root = tree.get('split', '<constant>'); roots[root] = roots.get(root, 0) + 1
        stack, maximum = [(tree, 0)], 0.
        while stack:
            node, depth = stack.pop()
            if depth > plan['parameters']['max_depth']:
                raise ValueError('Relative amount tree exceeds declared depth')
            if 'leaf' in node:
                leaf = float(node['leaf'])
                if not np.isfinite(leaf) or abs(leaf) > limit + 1e-7:
                    raise ValueError('Relative amount shrunk leaf exceeds declared bound')
                maximum = max(maximum, abs(leaf)); count += 1
            else:
                name = node['split']
                if (name not in names or name == 'history142_logit'
                        or not np.isfinite(node['split_condition']) or len(node.get('children', [])) != 2):
                    raise ValueError('Unknown/excluded128 split')
                features[name] = features.get(name, 0) + 1
                stack.extend((child, depth + 1) for child in node['children'])
        maxima.append(maximum)
    bound = float(sum(maxima))
    if bound > completed * limit + 1e-5:
        raise ValueError('Relative amount context exceeds total output bound')
    return {'trees': len(trees), 'leaves': count, 'root_features': roots, 'split_features': features,
        'maximum_absolute_shrunk_leaf': max(maxima), 'sum_tree_absolute_bounds': bound,
        'declared_absolute_bound': completed * limit, 'excluded_base_score_splits': 0,
        'relative_amount_split_count': sum(features.get(name, 0) for name in protocol.support.NAMES)}


def attrs(signature, scalar_sha, processor_sha, selection_sha, scale_sha):
    return {'relative_amount_format_version': '1', 'relative_amount_signature_sha256': source.fingerprint(signature),
        'relative_amount_scalar_sha256': scalar_sha, 'relative_amount_processor_sha256': processor_sha,
        'relative_amount_selection_sha256': selection_sha, 'relative_amount_scale_sha256': scale_sha,
        'relative_amount_base_heads_sha256': source.fingerprint(signature['base_heads'])}


def restore(path, sha, signature, scalar_sha, processor, processor_sha, selection, selection_sha,
            scales, scale_sha, rounds):
    validate_scale(scales)
    validate_selection(selection, processor, processor_sha, scale_sha)
    if v3.old.digest(path) != sha:
        raise ValueError('Relative amount model checksum differs')
    model = xgb.Booster(model_file=path)
    expected = attrs(signature, scalar_sha, processor_sha, selection_sha, scale_sha)
    if any(model.attr(key) != value for key, value in expected.items()):
        raise ValueError('Exact128 model/scaler/processor/source/base-head binding required')
    validate_model(model, selection, rounds)
    model.set_param(dict(protocol.learning()['parameters']))
    return model


def compose(model, matrix, *, raw_margin, b):
    if (matrix.num_col() != 128 or matrix.feature_names != protocol.learning()['tree_feature_names']
            or model.num_features() != 128 or model.feature_names != matrix.feature_names):
        raise ValueError('Explicit strict128 model and input required')
    return calibrated.compose(model, matrix, raw_margin=raw_margin, b=b)
