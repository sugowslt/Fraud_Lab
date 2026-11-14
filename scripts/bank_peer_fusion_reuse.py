"""Reuse only the frozen completed first-fold heads for a wider past block."""
import sqlite3

import numpy as np
import xgboost as xgb

import bank_peer_fusion_data as source

experiment, v3 = source.experiment, source.v3
START = '20220101'
NAMES = ('history142', 'peer-normal18')


def validate_records(plan, normal_plan, block, supervised, normal):
    unit = next(u for u in normal_plan['folds'] if u['fold']['id'] == '2022Q1')
    fold = unit['fold']
    base = supervised['signature']['base']
    peer = normal['signature']['peer_source']
    config = base['configuration']
    if (block['reused_supervised_fold'] != '2022Q1'
            or block['prediction_start'] != START or block['base_fit_end'] != fold['fit_end']
            or fold['development_start'] != START or fold['development_end'] > block['prediction_end']
            or base['fold'] != fold or peer['base']['fold'] != fold
            or supervised['stage'] != 'completed_window_history_unit'
            or normal['stage'] != 'completed_peer_normal_unit'
            or supervised['fit_rows'] != block['base_fit_rows']
            or normal['fit_rows'] != block['base_fit_rows']
            or unit['fit_rows'] != block['base_fit_rows']
            or normal['normal_fit_rows'] != block['base_fit_rows'] - block['base_fit_positives']
            or normal['normal_fit_rows'] != unit['normal_fit_rows']
            or supervised['development_rows'] != normal['development_rows']
            or supervised['development_rows'] > block['prediction_rows']
            or normal['development_positives'] != sum(peer['base']['population']['development_positive_types'].values())
            or sum(base['population']['fit_positive_types'].values()) != block['base_fit_positives']
            or supervised['fit_sample_rate'] != 1. or normal['normal_sample_rate'] != 1.
            or supervised['completed_rounds'] != plan['base_supervised']['rounds']
            or config['rounds'] != plan['base_supervised']['rounds']
            or config['parameters'] != plan['base_supervised']['parameters']
            or supervised['signature']['training_protocol_sha256'] != plan['base_supervised']['parameters_source_sha256']
            or normal['signature']['protocol_sha256'] != plan['normal_protocol_sha256']
            or normal['signature']['configuration'] != 'peer-normal18'
            or peer['control_record_sha256'] != block['supervised_record_sha256']
            or base['target_sha256'] != peer['base']['target_sha256']
            or base['target_sha256'] != unit['target_sha256']
            or supervised['signature']['feature_names'] != list(experiment.peer.history.FEATURE_NAMES)
            or peer['feature_names'] != list(experiment.peer.FEATURE_NAMES)
            or not supervised['serialized_predictions_verified']
            or not normal['serialized_predictions_verified']
            or not normal['initial_scores_from_fitted_memory']
            or not normal['independent_reload_full_predictions_verified']):
        raise ValueError('Completed full-past first-fold records differ from frozen reuse design')
    return unit


def validate_overlap(data, supervised, normal):
    xf, yf, tf, xd, yd, td, _, population = data
    count = supervised['development_rows']
    if (type(count) is not int or not 0 < count <= len(yd)
            or count != normal['development_rows'] or len(xf) != supervised['fit_rows']
            or int(yd[:count].sum()) != normal['development_positives']):
        raise ValueError('Original overlap prediction population differs')
    base = supervised['signature']['base']
    peer = normal['signature']['peer_source']
    target = v3.array_digest(yf, yd[:count], tf, td[:count])
    history_features = v3.array_digest(xf[:, :142], xd[:count, :142])
    peer_features = v3.array_digest(xf, xd[:count])
    fitted = experiment.extract(xf, 'peer-normal18')
    original = experiment.extract(xd[:count], 'peer-normal18')
    extracted = v3.array_digest(fitted[0], original[0], fitted[1], original[1], fitted[2], original[2])
    if (target != base['target_sha256'] or target != peer['base']['target_sha256']
            or history_features != base['feature_sha256'] or peer_features != peer['base']['feature_sha256']
            or extracted != normal['signature']['extracted_features_sha256']
            or base['population'] != peer['base']['population']):
        raise ValueError('Original first-fold features or row/target alignment changed')
    for key in ('category_vocabulary_from_fit_only', 'raw_category_mappings', 'fit_unknown_categories', 'fit_positive_types'):
        if population[key] != base['population'][key]:
            raise ValueError('Original fit-only category or label population changed')
    return {'rows': count, 'positives': int(yd[:count].sum()), 'target_sha256': target,
            'history_features_sha256': history_features, 'peer_features_sha256': peer_features,
            'normal_extracted_sha256': extracted}


def validate_original_scores(name, values, original):
    if (name not in NAMES or values.ndim != 1 or original.ndim != 1
            or not 0 < len(original) <= len(values) or not np.isfinite(values).all()
            or not np.isfinite(original).all() or (values < 0).any() or (original < 0).any()
            or name == 'history142' and ((values > 1).any() or (original > 1).any())
            or not np.array_equal(values[:len(original)], original)):
        raise ValueError('Wider predictions differ from original first-fold native scores')


def load_block():
    plan, normal_plan, history_plan, block, data, expected = source.load_block(START)
    fold = {'id': '2022Q1'}
    paths = {'history142': experiment.peer.history.record_path(fold)}
    ref = next(r for r in plan['normal_sources'] if r['fold'] == '2022Q1')
    paths['peer-normal18'] = v3.ROOT / ref['source_record']
    signed = {'history142': block['supervised_record_sha256'], 'peer-normal18': ref['existing_record_sha256']}
    records = {}
    for name in NAMES:
        if signed[name] is None or v3.old.digest(paths[name]) != signed[name]:
            raise ValueError('Frozen existing first-fold source record changed')
        records[name] = v3.read(paths[name])
        for part in ('artifact', 'score'):
            if v3.old.digest(v3.ROOT / records[name][part + '_path']) != records[name][part + '_sha256']:
                raise ValueError('Original first-fold artifact or scores changed')
    unit = validate_records(plan, normal_plan, block, records['history142'], records['peer-normal18'])
    for suffix, checksum in records['peer-normal18']['signature']['dependencies'].items():
        if v3.old.digest(v3.ROOT / 'scripts' / suffix.lstrip('/')) != checksum:
            raise ValueError('Original normal scoring dependency changed')
    meta = expected['source_cache_signature']
    if (records['history142']['signature']['history_preparation_signature'] != meta['signature']['parent_history']['signature']
            or records['history142']['signature']['history_sha256'] != meta['signature']['parent_history']['extra_sha256']
            or records['peer-normal18']['signature']['peer_source']['preparation_signature'] != meta['signature']
            or records['peer-normal18']['signature']['peer_source']['peer_sha256'] != meta['extra_sha256']):
        raise ValueError('Original completed feature preparations differ')
    overlap = validate_overlap(data, records['history142'], records['peer-normal18'])
    con = sqlite3.connect(f'file:{v3.old.base.CACHE / "stage.sqlite"}?mode=ro', uri=True)
    try:
        count = con.execute('SELECT COUNT(*) FROM events WHERE event_date>=? AND event_date<=?',
                            (START, unit['fold']['development_end'])).fetchone()[0]
    finally:
        con.close()
    if count != overlap['rows']:
        raise ValueError('Original overlap date boundary differs')
    expected.update(reuse_code_sha256=v3.old.digest(__file__), original_overlap=overlap,
        reused_sources={name: {'record_path': paths[name].relative_to(v3.ROOT).as_posix(),
            'record_sha256': signed[name], **{key: records[name][key] for key in
                ('artifact_path', 'artifact_sha256', 'score_path', 'score_sha256')}} for name in NAMES})
    return plan, normal_plan, history_plan, block, data, expected, records


def predict(name, data, record, plan, normal_plan, overlap):
    if name == 'history142':
        model = xgb.Booster(); model.load_model(v3.ROOT / record['artifact_path'])
        if model.num_boosted_rounds() != plan['base_supervised']['rounds'] or model.num_features() != 142:
            raise ValueError('Original reused classifier rounds or feature count differ')
        values = model.inplace_predict(data[3][:, :142])
        detail = {'rows': len(values)}
    elif name == 'peer-normal18':
        model = experiment.normal.PeerNormal.load(v3.ROOT / record['artifact_path'])
        if (model.configuration != name or model.fit_rows != len(data[1])
                or model.normal_rows != int((data[1] == 0).sum())
                or model.shrinkage != normal_plan['method']['shrinkage_normal_rows']
                or model.ridge != normal_plan['method']['covariance_diagonal_ridge']
                or {str(k): n for k, n in model.partition_counts.items()} != record['partition_normal_counts']
                or len(model.fallback.reference) != record['fallback_normal_rows']):
            raise ValueError('Original reused normal full-past population or parameters differ')
        values, detail = model.score(*experiment.extract(data[3], name))
        prefix, info = model.score(*experiment.extract(data[3][:overlap], name))
        if not np.array_equal(values[:overlap], prefix) or info != record['scoring']:
            raise ValueError('Original first-fold reference scoring populations differ')
    else:
        raise ValueError('Undeclared reused base head')
    if values.shape != data[4].shape:
        raise ValueError('Wider prediction score row count differs')
    original = np.load(v3.ROOT / record['score_path'], allow_pickle=False)
    if original.shape != (overlap,):
        raise ValueError('Original score overlap count differs')
    validate_original_scores(name, values, original)
    return values, detail
