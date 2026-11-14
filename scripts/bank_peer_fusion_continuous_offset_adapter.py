"""Strict800 validation and rowwise floating-point bounds; no legacy monkey-patching."""
import json
import numpy as np
from scipy.special import expit
import xgboost as xgb
import bank_peer_fusion_continuous_offset_bound as bound


def validate_model(model, names, completed, parameters):
    if type(completed) is not int or not 1 <= completed <= 800 or len(names) != 128:
        raise ValueError('Strict128 model, at most800 completed rounds required')
    config = json.loads(model.save_config())['learner']
    generic = config['generic_param']
    booster = config['gradient_booster']
    native = booster['tree_train_param']
    if (model.num_boosted_rounds() != completed or model.num_features() != 128
            or model.feature_names != names or model.feature_types != ['q'] * 128
            or config['objective']['name'] != 'binary:logistic' or booster['name'] != 'gbtree'
            or generic['device'] != 'cpu' or int(generic['seed']) != parameters['seed']
            or int(generic['nthread']) != parameters['nthread']
            or booster['gbtree_train_param']['tree_method'] != 'hist'):
        raise ValueError('Effective native model/configuration differs')
    aliases = {'lambda': 'lambda', 'alpha': 'alpha', 'gamma': 'gamma', 'eta': 'eta',
               'max_depth': 'max_depth', 'max_delta_step': 'max_delta_step',
               'min_child_weight': 'min_child_weight', 'subsample': 'subsample',
               'colsample_bytree': 'colsample_bytree', 'colsample_bylevel': 'colsample_bylevel',
               'colsample_bynode': 'colsample_bynode', 'max_bin': 'max_bin'}
    for key, native_key in aliases.items():
        if np.float32(float(native[native_key])) != np.float32(parameters[key]):
            raise ValueError('Native parameter changed: ' + key)
    dumps = model.get_dump(dump_format='json')
    if len(dumps) != completed:
        raise ValueError('Exactly one tree per round required')
    leaf_limit = float(np.nextafter(np.float32(parameters['eta'] * parameters['max_delta_step']), np.float32(np.inf)))
    roots, features, leaves, max_leaf = {}, {}, 0, 0.
    table = np.full((completed, 2 ** (parameters['max_depth'] + 1) - 1), np.nan)
    for index, dumped in enumerate(dumps):
        tree = json.loads(dumped)
        root = tree.get('split', '<constant>')
        roots[root] = roots.get(root, 0) + 1
        stack = [(tree, 0)]
        while stack:
            node, depth = stack.pop()
            if depth > parameters['max_depth']:
                raise ValueError('Tree depth exceeds declaration')
            if 'leaf' in node:
                value = float(np.float32(node['leaf']))
                if not np.isfinite(value) or abs(value) > leaf_limit:
                    raise ValueError('Strict shrunk leaf limit exceeded')
                table[index, node['nodeid']] = value
                max_leaf = max(max_leaf, abs(value)); leaves += 1
            else:
                name = node['split']
                if name not in names or name == 'history142_logit' or len(node['children']) != 2:
                    raise ValueError('Excluded/unknown split or nonbinary tree')
                features[name] = features.get(name, 0) + 1
                stack.extend((child, depth + 1) for child in node['children'])
    proof = {'trees': completed, 'leaves': leaves, 'root_features': roots,
             'split_features': features, 'maximum_absolute_shrunk_leaf': max_leaf,
             'configured_absolute_correction': completed * parameters['eta'] * parameters['max_delta_step']}
    return proof, table


def compose(model, matrix, raw, b, parameters, *, chunk_rows=4096, stop=None):
    completed = model.num_boosted_rounds()
    proof, table = validate_model(model, matrix.feature_names, completed, parameters)
    if raw.dtype != np.float32 or raw.shape != (matrix.num_row(),) or not np.isfinite(raw).all() or not np.isfinite(b):
        raise ValueError('Explicit finite binary32 raw margins required')
    center = raw.astype(np.float64) + b
    native_base = center.astype(np.float32)
    if not np.array_equal(matrix.get_base_margin(), native_base):
        raise ValueError('Explicit original base-margin alignment required')
    scores = np.empty(len(raw), dtype=np.float64)
    correction = np.empty_like(scores)
    numeric = {'rows': len(raw), 'rounds': completed, 'chunk_rows': chunk_rows,
               'gamma_float32': bound.gamma(completed), 'zero_margin_max_error': 0.,
               'zero_margin_max_row_bound': 0., 'native_margin_max_error': 0.,
               'native_margin_max_row_bound': 0., 'base_input_rounding_max_error': 0.,
               'float64_addition_max_error': 0., 'row_bound_failures': 0}
    data = matrix.get_data()
    for start in range(0, len(raw), chunk_rows):
        if stop is not None and stop():
            raise InterruptedError('STOP during chunked numeric verification')
        end = min(start + chunk_rows, len(raw))
        zero = xgb.DMatrix(data[start:end], base_margin=np.zeros(end - start, dtype=np.float32),
                          feature_names=matrix.feature_names, feature_types=matrix.feature_types, nthread=parameters['nthread'])
        leaf_ids = model.predict(zero, pred_leaf=True).reshape(end - start, completed).astype(np.int64)
        values = table[np.arange(completed)[None, :], leaf_ids]
        if not np.isfinite(values).all():
            raise ValueError('Native leaf id not bound to a declared leaf')
        reference = values.sum(axis=1, dtype=np.float64)
        absolute = np.abs(values).sum(axis=1, dtype=np.float64)
        u64 = np.finfo(np.float64).eps / 2
        reference_error = completed * u64 / (1 - completed * u64) * absolute
        tree = model.predict(zero, output_margin=True).astype(np.float64)
        zero_error = np.abs(tree - reference)
        zero_bound = bound.gamma(completed) * absolute + reference_error
        native = xgb.DMatrix(data[start:end], base_margin=native_base[start:end],
                            feature_names=matrix.feature_names, feature_types=matrix.feature_types, nthread=parameters['nthread'])
        total = model.predict(native, output_margin=True).astype(np.float64)
        base_error = np.abs(native_base[start:end].astype(np.float64) - center[start:end])
        native_error = np.abs(total - (center[start:end] + reference))
        native_bound = (bound.gamma(completed) * (np.abs(native_base[start:end].astype(np.float64)) + absolute)
                        + base_error + reference_error + 4*u64*(np.abs(center[start:end]) + absolute))
        if (zero_error > zero_bound).any() or (native_error > native_bound).any():
            raise ValueError('Per-row predeclared floating-point bound failed')
        combined = center[start:end] + tree
        addition = np.abs((combined - center[start:end]) - tree)
        if (addition > 4*u64*(np.abs(center[start:end]) + np.abs(tree))).any():
            raise ValueError('Binary64 composition error failed')
        scores[start:end], correction[start:end] = expit(combined), tree
        for key, array in (('zero_margin_max_error', zero_error), ('zero_margin_max_row_bound', zero_bound),
                           ('native_margin_max_error', native_error), ('native_margin_max_row_bound', native_bound),
                           ('base_input_rounding_max_error', base_error), ('float64_addition_max_error', addition)):
            numeric[key] = max(numeric[key], float(array.max()))
    return scores, correction, numeric, proof


def fit_rounds(model, train, parameters, completed, total, on_round, stop):
    if type(completed) is not int or not 0 <= completed <= total <= 800:
        raise ValueError('Valid global round range required')
    if (model is None) != (completed == 0) or (model is not None and model.num_boosted_rounds() != completed):
        raise ValueError('Checkpoint and global round count differ')
    while completed < total:
        if stop():
            return model, completed
        loss = {}
        model = xgb.train(dict(parameters), train, num_boost_round=1, xgb_model=model,
                          evals=[(train, 'past_fit')], evals_result=loss, verbose_eval=False)
        completed += 1
        on_round(model, completed, float(loss['past_fit']['logloss'][-1]))
    return model, completed


def positive_paths(model, matrix, labels):
    indices = np.flatnonzero(labels == 1)
    values = matrix.get_data()[indices].toarray().astype(np.float32)
    sample = xgb.DMatrix(values, feature_names=matrix.feature_names,
                        feature_types=matrix.feature_types, nthread=8)
    native = model.predict(sample, pred_leaf=True).reshape(len(indices), model.num_boosted_rounds()).astype(np.int16)
    manual = np.full_like(native, -1)
    columns = {name:index for index,name in enumerate(matrix.feature_names)}
    for tree_index, dumped in enumerate(model.get_dump(dump_format='json')):
        stack = [(json.loads(dumped), np.arange(len(indices)))]
        while stack:
            node, rows = stack.pop()
            if not len(rows):
                continue
            if 'leaf' in node:
                manual[rows, tree_index] = node['nodeid']
            else:
                selected = values[rows, columns[node['split']]]
                destination = np.where(np.isnan(selected), node['missing'],
                    np.where(selected < np.float32(node['split_condition']), node['yes'], node['no']))
                for child in node['children']:
                    stack.append((child, rows[destination == child['nodeid']]))
    if not np.array_equal(native, manual):
        raise ValueError('Every positive manual/native float32 path must match')
    return indices, native
