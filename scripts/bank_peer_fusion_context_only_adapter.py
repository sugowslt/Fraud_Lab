"""Strict122 tree input; preserve the original123 schema and mandatory base offset."""
import json
import numpy as np
import xgboost as xgb

import bank_peer_fusion_context_only_protocol as declared

old, v3 = declared.candidate, declared.v3
source = old.source
DECLARED_SHA = 'e168905560ff27a2ee846424bdb5a5054e014ee9a2c85511a534c6eac116550d'


def manifest(processor, processor_sha):
    if v3.old.digest(declared.OUTPUT) != DECLARED_SHA:
        raise ValueError('Frozen context-only declaration changed')
    plan = v3.read(declared.OUTPUT)
    source.validate_processor(source.export_processor(processor))
    names = source.feature_names(processor)
    selected = declared.allowed_features(names)
    if names != plan['all_encoded_feature_names'] or selected != plan['tree_feature_names']:
        raise ValueError('Exact original and selected feature order required')
    return {'format_version': 1, 'declaration_sha256': DECLARED_SHA,
        'processor_sha256': processor_sha, 'all_encoded_feature_names': names,
        'tree_feature_names': selected, 'tree_column_indices': list(range(1, 123)),
        'original_feature_count': 123, 'tree_feature_count': 122,
        'mandatory_base_margin_preserved': True, 'frozen_scalar_preserved': True}


def validate_selection(selection, processor, processor_sha):
    if selection != manifest(processor, processor_sha):
        raise ValueError('Exact version1 selection/processor/schema binding required')


def prepare(numeric, categories, processor, selection, *, processor_sha, raw_margin,
            b, labels=None, weights=None):
    validate_selection(selection, processor, processor_sha)
    full, unknown, full_sha = old.prepare(numeric, categories, processor, raw_margin=raw_margin,
        b=b, labels=labels, weights=weights)
    values = full.get_data().toarray()[:, selection['tree_column_indices']].astype(np.float32)
    matrix = xgb.DMatrix(values, label=labels, weight=weights,
        base_margin=old.training_margin(raw_margin, b),
        feature_names=selection['tree_feature_names'], feature_types=['q'] * 122, nthread=8)
    if not np.array_equal(matrix.get_base_margin(), full.get_base_margin()):
        raise ValueError('Selected tree input must preserve every original calibrated margin')
    return matrix, unknown, {'full_encoded_sha256': full_sha,
                            'selected_encoded_sha256': v3.array_digest(values)}


def validate_model(model, selection, completed):
    if type(completed) is not int or not 1 <= completed <= 50:
        raise ValueError('Recorded completed rounds must be within frozen50')
    names = selection['tree_feature_names']
    plan = v3.read(declared.OUTPUT)
    if names != plan['tree_feature_names'] or selection['tree_column_indices'] != list(range(1, 123)):
        raise ValueError('Frozen selected122 feature order required')
    config = json.loads(model.save_config())['learner']
    trees = model.get_dump(dump_format='json')
    if (model.num_boosted_rounds() != completed or len(trees) != completed
            or model.num_features() != 122 or model.feature_names != names
            or model.feature_types != ['q'] * 122
            or config['objective']['name'] != 'binary:logistic'
            or config['gradient_booster']['name'] != 'gbtree'):
        raise ValueError('Strict binary122 single-tree-per-round model required')
    limit = plan['parameters']['eta'] * plan['parameters']['max_delta_step']
    maxima, leaf_count, roots, features = [], 0, {}, {}
    for dumped in trees:
        tree = json.loads(dumped)
        root = tree.get('split', '<constant>')
        roots[root] = roots.get(root, 0) + 1
        stack, maximum = [(tree, 0)], 0.
        while stack:
            node, depth = stack.pop()
            if depth > plan['parameters']['max_depth']:
                raise ValueError('Context-only tree exceeds frozen depth')
            if 'leaf' in node:
                leaf = float(node['leaf'])
                if not np.isfinite(leaf) or abs(leaf) > limit + 1e-7:
                    raise ValueError('Context-only shrunk leaf exceeds fixed bound')
                maximum = max(maximum, abs(leaf))
                leaf_count += 1
            else:
                name = node['split']
                if (name not in names or name == 'history142_logit'
                        or not np.isfinite(node['split_condition']) or len(node.get('children', [])) != 2):
                    raise ValueError('Invalid or excluded context-only split')
                features[name] = features.get(name, 0) + 1
                stack.extend((child, depth + 1) for child in node['children'])
        maxima.append(maximum)
    total = float(sum(maxima))
    if total > completed * limit + 1e-5:
        raise ValueError('Context-only absolute correction exceeds fixed bound')
    return {'trees': len(trees), 'leaves': leaf_count, 'maximum_absolute_shrunk_leaf': max(maxima),
        'sum_tree_absolute_bounds': total, 'declared_absolute_bound': completed * limit,
        'root_features': roots, 'split_features': features, 'excluded_supervised_split_count': 0}


def attrs(signature, scalar_sha, processor_sha, selection_sha):
    return {'context_only_format_version': '1',
        'context_only_signature_sha256': source.fingerprint(signature),
        'context_only_scalar_sha256': scalar_sha, 'context_only_processor_sha256': processor_sha,
        'context_only_selection_sha256': selection_sha,
        'context_only_base_heads_sha256': source.fingerprint(signature['base_heads'])}


def restore(path, sha, signature, scalar_sha, processor, processor_sha, selection, selection_sha, rounds):
    validate_selection(selection, processor, processor_sha)
    if v3.old.digest(path) != sha:
        raise ValueError('Context-only checkpoint checksum differs')
    model = xgb.Booster(model_file=path)
    expected = attrs(signature, scalar_sha, processor_sha, selection_sha)
    if any(model.attr(k) != value for k, value in expected.items()):
        raise ValueError('Context-only source/scalar/processor/selection/model version differs')
    validate_model(model, selection, rounds)
    model.set_param(dict(v3.read(declared.OUTPUT)['parameters']))
    return model


def compose(model, matrix, *, raw_margin, b):
    if (matrix.num_col() != 122 or matrix.feature_names != v3.read(declared.OUTPUT)['tree_feature_names']
            or 'history142_logit' in matrix.feature_names):
        raise ValueError('Explicit strict122 input required for context-only prediction')
    return old.compose(model, matrix, raw_margin=raw_margin, b=b)
