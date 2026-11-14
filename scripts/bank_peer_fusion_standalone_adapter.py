"""Separate strict129 encoding, native initial margin0 and800-round bindings."""
import json
import numpy as np
from scipy.special import expit
import xgboost as xgb
import bank_peer_fusion_standalone_protocol as protocol

previous, v3 = protocol.previous, protocol.v3
source = previous.source


def manifest(processor, processor_sha, scale_sha):
    names = source.feature_names(processor) + list(previous.protocol.support.NAMES)
    if names != protocol.learning()['tree_feature_names']:
        raise ValueError('Exact original full123 plus relative6 names required')
    return {'format_version': 1, 'learning_sha256': v3.old.digest(protocol.LEARNING),
        'processor_sha256': processor_sha, 'amount_scale_sha256': scale_sha,
        'relative_source_arrays_sha256': protocol.learning()['relative_arrays_sha256'],
        'tree_feature_names': names, 'tree_feature_count': 129,
        'native_base_margin_empty': True, 'scalar_b_added': False}


def validate_selection(selection, processor, processor_sha, scale_sha):
    if selection != manifest(processor, processor_sha, scale_sha):
        raise ValueError('Exact independent129 schema/source/processor/scaler binding required')


def prepare(numeric, categories, amounts, processor, selection, scales, *, processor_sha,
            scale_sha, labels=None, weights=None):
    validate_selection(selection, processor, processor_sha, scale_sha)
    mean, scale = previous.adapter.validate_scale(scales)
    full, unknown, full_sha = source.prepare(numeric, categories, processor,
        margin=numeric[:, 0].astype(np.float32), labels=labels, weights=weights)
    relative = previous.adapter.extension.scaled(amounts, mean, scale)
    values = np.column_stack((full.get_data().toarray(), relative)).astype(np.float32)
    if values.shape != (len(numeric), 129) or not np.isfinite(values).all():
        raise ValueError('Aligned finite independent129 full input required')
    matrix = xgb.DMatrix(values, label=labels, weight=weights,
        feature_names=selection['tree_feature_names'], feature_types=['q'] * 129, nthread=8)
    if matrix.get_base_margin().size:
        raise ValueError('Mandatory base offset is forbidden for independent model')
    return matrix, unknown, {'original_full_encoded_sha256': full_sha,
        'expanded_encoded_sha256': v3.array_digest(values),
        'scaled_amount_sha256': v3.array_digest(relative),
        'native_margin_sha256': v3.array_digest(matrix.get_base_margin()),
        'native_weights_sha256': v3.array_digest(matrix.get_weight()),
        'labels_sha256': v3.array_digest(matrix.get_label())}


def validate_parameters(model):
    learner = json.loads(model.save_config())['learner']
    booster, generic = learner['gradient_booster'], learner['generic_param']
    actual = dict(booster['tree_train_param'])
    actual.update(objective=learner['objective']['name'], booster=booster['name'],
        tree_method=booster['gbtree_train_param']['tree_method'], device=generic['device'],
        seed=generic['seed'], nthread=generic['nthread'], validate_parameters=generic['validate_parameters'],
        num_parallel_tree=booster['gbtree_model_param']['num_parallel_tree'],
        base_score=json.loads(learner['learner_model_param']['base_score'])[0],
        scale_pos_weight=learner['objective']['reg_loss_param']['scale_pos_weight'],
        eval_metric=[metric['name'] for metric in learner['metrics']])
    normalized = {}
    for key, expected in protocol.learning()['parameters'].items():
        observed = actual[key]
        if isinstance(expected, str):
            expected = [expected] if key == 'eval_metric' else expected
            if observed != expected:
                raise ValueError('Native independent parameter differs: ' + key)
            normalized[key] = observed
        else:
            if abs(float(observed) - float(expected)) > 1e-8 * max(1., abs(float(expected))):
                raise ValueError('Native independent parameter differs: ' + key)
            normalized[key] = float(observed)
    return normalized


def validate_model(model, selection, completed):
    names = protocol.learning()['tree_feature_names']
    if (type(completed) is not int or not 1 <= completed <= 800
            or selection['tree_feature_count'] != 129 or selection['tree_feature_names'] != names
            or model.num_features() != 129 or model.feature_names != names
            or model.feature_types != ['q'] * 129 or model.num_boosted_rounds() != completed):
        raise ValueError('Strict129 one-tree-per-round model within800 required')
    parameters = validate_parameters(model)
    trees = model.get_dump(dump_format='json')
    if len(trees) != completed:
        raise ValueError('Exactly one native tree per global round required')
    roots, features, maxima, leaves = {}, {}, [], 0
    for dumped in trees:
        tree = json.loads(dumped)
        root = tree.get('split', '<constant>'); roots[root] = roots.get(root, 0) + 1
        stack, maximum = [(tree, 0)], 0.
        while stack:
            node, depth = stack.pop()
            if depth > 3:
                raise ValueError('Independent tree exceeds depth3')
            if 'leaf' in node:
                value = float(np.float32(node['leaf']))
                if not np.isfinite(value) or abs(value) > .02 + 1e-7:
                    raise ValueError('Independent shrunk leaf exceeds .02 bound')
                maximum = max(maximum, abs(value)); leaves += 1
            else:
                name = node['split']
                if name not in names or not np.isfinite(node['split_condition']) or len(node['children']) != 2:
                    raise ValueError('Invalid independent129 split')
                features[name] = features.get(name, 0) + 1
                stack.extend((child, depth + 1) for child in node['children'])
        maxima.append(maximum)
    return {'trees': completed, 'leaves': leaves, 'root_features': roots, 'split_features': features,
        'maximum_absolute_shrunk_leaf': float(max(maxima)), 'sum_tree_absolute_bounds': float(sum(maxima)),
        'declared_absolute_bound': completed * .02, 'native_parameters': parameters,
        'base_score_split_count': features.get('history142_logit', 0),
        'relative_amount_split_count': sum(features.get(name, 0) for name in previous.protocol.support.NAMES)}


def attrs(signature, processor_sha, selection_sha, scale_sha):
    return {'standalone_format_version': '1', 'standalone_signature_sha256': source.fingerprint(signature),
        'standalone_parameters_json': json.dumps(protocol.learning()['parameters'], sort_keys=True),
        'standalone_processor_sha256': processor_sha, 'standalone_selection_sha256': selection_sha,
        'standalone_scale_sha256': scale_sha, 'standalone_base_heads_sha256': source.fingerprint(signature['base_heads']),
        'standalone_empty_base_margin': 'true', 'standalone_scalar_b_added': 'false'}


def save_training_state(model):
    config = model.save_config()
    model.set_attr(standalone_training_config_json=config,
        standalone_training_config_sha256=source.fingerprint(json.loads(config)),
        standalone_completed_rounds=str(model.num_boosted_rounds()))


def restore(path, sha, signature, processor, processor_sha, selection, selection_sha, scales, scale_sha, rounds):
    validate_selection(selection, processor, processor_sha, scale_sha)
    previous.adapter.validate_scale(scales)
    if v3.old.digest(path) != sha:
        raise ValueError('Independent model checksum differs')
    model = xgb.Booster(model_file=path)
    if any(model.attr(k) != value for k, value in attrs(signature, processor_sha, selection_sha, scale_sha).items()):
        raise ValueError('Independent model source/parameter binding differs')
    config = model.attr('standalone_training_config_json')
    saved = json.loads(config)
    learner = saved['learner']
    if (source.fingerprint(saved) != model.attr('standalone_training_config_sha256')
            or model.attr('standalone_completed_rounds') != str(rounds)
            or int(learner['gradient_booster']['gbtree_model_param']['num_trees']) != rounds
            or not learner['generic_param'].get('rng_state')
            or learner['generic_param']['seed_per_iteration'] != '0'):
        raise ValueError('Independent native config/RNG/round binding differs')
    model.load_config(config)
    validate_model(model, selection, rounds)
    return model


def scores(model, matrix):
    if (matrix.num_col() != 129 or matrix.feature_names != protocol.learning()['tree_feature_names']
            or matrix.get_base_margin().size or model.num_features() != 129):
        raise ValueError('Explicit strict129 input with EMPTY base margin required')
    values = model.predict(matrix)
    margin = model.predict(matrix, output_margin=True)
    gap = float(np.max(np.abs(values.astype(np.float64) - expit(margin.astype(np.float64)))))
    if (values.dtype != np.float32 or not np.isfinite(values).all()
            or ((values < 0) | (values > 1)).any() or gap > 2e-7):
        raise ValueError('Independent native probability/margin contract differs')
    return values, {'margin_sha256': v3.array_digest(margin), 'score_sha256': v3.array_digest(values),
        'minimum_margin': float(margin.min()), 'maximum_margin': float(margin.max()),
        'maximum_native_probability_sigmoid_gap': gap}
