"""Bind sampling parameters separately without weakening the original128 adapter."""
import json
import numpy as np
import xgboost as xgb
import bank_peer_fusion_context_sampling_protocol as protocol

previous, v3 = protocol.previous, protocol.v3
original = previous.adapter
prepare, compose = original.prepare, original.compose


def validate_parameters(model):
    plan = protocol.learning()['parameters']
    learner = json.loads(model.save_config())['learner']
    booster = learner['gradient_booster']
    tree = booster['tree_train_param']
    actual = {key: tree[key] for key in ('eta', 'max_delta_step', 'max_depth', 'min_child_weight',
        'lambda', 'alpha', 'gamma', 'subsample', 'colsample_bytree', 'colsample_bylevel',
        'colsample_bynode', 'max_bin')}
    actual.update(objective=learner['objective']['name'], booster=booster['name'],
        tree_method=booster['gbtree_train_param']['tree_method'], device=learner['generic_param']['device'],
        seed=learner['generic_param']['seed'], nthread=learner['generic_param']['nthread'],
        validate_parameters=learner['generic_param']['validate_parameters'],
        num_parallel_tree=booster['gbtree_model_param']['num_parallel_tree'],
        base_score=json.loads(learner['learner_model_param']['base_score'])[0],
        scale_pos_weight=learner['objective']['reg_loss_param']['scale_pos_weight'],
        eval_metric=[metric['name'] for metric in learner['metrics']])
    normalized = {}
    for key, value in plan.items():
        observed = actual[key]
        if isinstance(value, str):
            expected = [value] if key == 'eval_metric' else value
            if observed != expected:
                raise ValueError('Native sampling parameter differs: ' + key)
            normalized[key] = expected
        else:
            # Native float parameters are serialized float32; integer and boolean values stay exact.
            if abs(float(observed) - float(value)) > 1e-8 * max(1., abs(float(value))):
                raise ValueError('Native sampling parameter differs: ' + key)
            normalized[key] = float(observed)
    return normalized


def validate_model(model, selection, completed):
    proof = original.validate_model(model, selection, completed)
    proof['native_parameters'] = validate_parameters(model)
    return proof


def attrs(signature, scalar_sha, processor_sha, selection_sha, scale_sha):
    return {'sampling_format_version': '1',
        'sampling_signature_sha256': previous.source.fingerprint(signature),
        'sampling_parameters_json': json.dumps(protocol.learning()['parameters'], sort_keys=True),
        'sampling_scalar_sha256': scalar_sha, 'sampling_processor_sha256': processor_sha,
        'sampling_selection_sha256': selection_sha, 'sampling_scale_sha256': scale_sha,
        'sampling_base_heads_sha256': previous.source.fingerprint(signature['base_heads'])}


def save_training_state(model):
    config = model.save_config()
    model.set_attr(sampling_training_config_json=config,
        sampling_training_config_sha256=previous.source.fingerprint(json.loads(config)),
        sampling_completed_rounds=str(model.num_boosted_rounds()))


def restore_training_state(model, rounds):
    config = model.attr('sampling_training_config_json')
    if not config or model.attr('sampling_completed_rounds') != str(rounds):
        raise ValueError('Saved sampling round and native RNG configuration required')
    try:
        saved = json.loads(config)
    except (TypeError, ValueError) as error:
        raise ValueError('Invalid native sampling training configuration') from error
    learner = saved['learner']
    if (previous.source.fingerprint(saved) != model.attr('sampling_training_config_sha256')
            or int(learner['gradient_booster']['gbtree_model_param']['num_trees']) != rounds
            or not learner['generic_param'].get('rng_state')
            or learner['generic_param']['seed_per_iteration'] != '0'):
        raise ValueError('Exact native RNG/configuration/round binding required')
    model.load_config(config)
    validate_parameters(model)


def restore(path, sha, signature, scalar_sha, processor, processor_sha, selection, selection_sha,
            scales, scale_sha, rounds):
    original.validate_scale(scales)
    original.validate_selection(selection, processor, processor_sha, scale_sha)
    if v3.old.digest(path) != sha:
        raise ValueError('Sampling model checksum differs')
    model = xgb.Booster(model_file=path)
    expected = attrs(signature, scalar_sha, processor_sha, selection_sha, scale_sha)
    if any(model.attr(key) != value for key, value in expected.items()):
        raise ValueError('Exact sampling parameter/source/scaler/model binding required')
    original.validate_model(model, selection, rounds)
    # Preserve the native RNG state too. Repeated xgb.train(1) resets its sequence;
    # native update with the saved config matches uninterrupted training exactly.
    restore_training_state(model, rounds)
    validate_model(model, selection, rounds)
    return model
