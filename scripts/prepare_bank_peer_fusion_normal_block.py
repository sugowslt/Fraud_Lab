"""One missing past-normal head and a signed future prediction block at a time."""
import argparse
import gc
import json
import sqlite3
import time

import numpy as np
import xgboost as xgb
from threadpoolctl import threadpool_limits

import bank_peer_fusion_data as source
import bank_peer_fusion_reuse as reuse
import prepare_bank_peer_fusion_warmup as warmup

experiment, v3 = source.experiment, source.v3
STARTS = ('20221001', '20230401')
CACHE = v3.ROOT / 'data/.bank-peer-fusion-cache'


def record_path(start):
    if start not in STARTS:
        raise ValueError('Undeclared missing-normal prediction block')
    return v3.ROOT / 'reports' / f'bank_peer_fusion_normal_{start}.json'


def validate_supervised(plan, block, data, record):
    xf, yf, tf, xd, yd, td, _, population = data
    base = record['signature']['base']
    fold, config = base['fold'], base['configuration']
    count = record['development_rows']
    if (record['stage'] != 'completed_window_history_unit' or record['fit_sample_rate'] != 1.
            or not record['serialized_predictions_verified'] or record['fit_rows'] != len(yf)
            or len(yf) != block['base_fit_rows'] or int(yf.sum()) != block['base_fit_positives']
            or fold['id'] != block['reused_supervised_fold'] or fold['fit_end'] != block['base_fit_end']
            or fold['development_start'] != block['prediction_start']
            or fold['development_end'] > block['prediction_end']
            or type(count) is not int or not 0 < count <= len(yd)
            or record['completed_rounds'] != plan['base_supervised']['rounds']
            or config['rounds'] != plan['base_supervised']['rounds']
            or config['parameters'] != plan['base_supervised']['parameters']
            or record['signature']['training_protocol_sha256'] != plan['base_supervised']['parameters_source_sha256']
            or record['signature']['feature_names'] != list(experiment.peer.history.FEATURE_NAMES)):
        raise ValueError('Existing full-past supervised model differs from declared block')
    target = v3.array_digest(yf, yd[:count], tf, td[:count])
    features = v3.array_digest(xf[:, :142], xd[:count, :142])
    if target != base['target_sha256'] or features != base['feature_sha256']:
        raise ValueError('Original supervised overlap input or label order differs')
    for key in ('category_vocabulary_from_fit_only', 'raw_category_mappings', 'fit_unknown_categories', 'fit_positive_types'):
        if population[key] != base['population'][key]:
            raise ValueError('Original supervised past vocabulary or label population differs')
    return {'rows': count, 'positives': int(yd[:count].sum()),
            'target_sha256': target, 'feature_sha256': features, 'end': fold['development_end']}


def load_block(start):
    record_path(start)
    plan, normal_plan, history_plan, block, data, expected = source.load_block(start)
    path = experiment.peer.history.record_path({'id': block['reused_supervised_fold']})
    if v3.old.digest(path) != block['supervised_record_sha256']:
        raise ValueError('Frozen existing supervisor record changed')
    supervised = v3.read(path)
    for part in ('artifact', 'score'):
        if v3.old.digest(v3.ROOT / supervised[part + '_path']) != supervised[part + '_sha256']:
            raise ValueError('Existing supervised artifact or scores changed')
    overlap = validate_supervised(plan, block, data, supervised)
    meta = expected['source_cache_signature']['signature']['parent_history']
    if (supervised['signature']['history_preparation_signature'] != meta['signature']
            or supervised['signature']['history_sha256'] != meta['extra_sha256']):
        raise ValueError('Original supervised history preparation differs')
    con = sqlite3.connect(f'file:{v3.old.base.CACHE / "stage.sqlite"}?mode=ro', uri=True)
    try:
        count = con.execute('SELECT COUNT(*) FROM events WHERE event_date>=? AND event_date<=?',
                            (start, overlap['end'])).fetchone()[0]
    finally:
        con.close()
    if count != overlap['rows']:
        raise ValueError('Original supervised overlap date population differs')
    expected.update(runner_code_sha256=v3.old.digest(__file__),
        score_storage_code_sha256=v3.old.digest(warmup.__file__),
        exact_overlap_code_sha256=v3.old.digest(reuse.__file__),
        normal_code_sha256=v3.old.digest(experiment.normal.__file__), original_overlap=overlap,
        reused_supervised={'record_path': path.relative_to(v3.ROOT).as_posix(),
            'record_sha256': block['supervised_record_sha256'],
            **{key: supervised[key] for key in ('artifact_path', 'artifact_sha256', 'score_path', 'score_sha256')}})
    return plan, normal_plan, history_plan, block, data, expected, supervised


def predict_supervised(data, record, plan, overlap):
    model = xgb.Booster(); model.load_model(v3.ROOT / record['artifact_path'])
    if model.num_boosted_rounds() != plan['base_supervised']['rounds'] or model.num_features() != 142:
        raise ValueError('Existing classifier round count or feature count differs')
    values = model.inplace_predict(data[3][:, :142])
    original = np.load(v3.ROOT / record['score_path'], allow_pickle=False)
    if values.shape != data[4].shape or original.shape != (overlap['rows'],):
        raise ValueError('Existing classifier prediction population differs')
    reuse.validate_original_scores('history142', values, original)
    return values


def verify_normal_population(model, data, head, normal_plan):
    if (model.configuration != 'peer-normal18' or model.fit_rows != len(data[1])
            or model.normal_rows != int((data[1] == 0).sum())
            or model.normal_rows != head['normal_fit_rows']
            or model.shrinkage != normal_plan['method']['shrinkage_normal_rows']
            or model.ridge != normal_plan['method']['covariance_diagonal_ridge']
            or {str(k): n for k, n in model.partition_counts.items()} != head['partition_normal_counts']
            or sum(model.partition_counts.values()) != model.normal_rows
            or len(model.fallback.reference) != model.normal_rows
            or sum(model.context_counts.values()) != model.normal_rows):
        raise ValueError('Full-past normal fitted population or parameters differ')


def persist_scores(head, values, path):
    if 'score_sha256' not in head and path.exists():
        raise ValueError('Unrecorded prediction file exists; preserve it for explicit review')
    warmup.score_check(head, values, path)


def run(start):
    started = time.monotonic()
    if experiment.stopped():
        print(json.dumps({'stage': 'stopped_before_normal_fusion_block'}), flush=True); return
    plan, normal_plan, _, block, data, expected, supervised = load_block(start)
    path = record_path(start)
    output = v3.ROOT / 'models/bank_window_candidates/peer-fusion-normal' / block['reused_supervised_fold']
    output.mkdir(parents=True, exist_ok=True); CACHE.mkdir(exist_ok=True)
    record = v3.read(path) if path.exists() else {
        'stage': 'prepared_normal_fusion_block', 'signature': expected,
        'fit_rows': len(data[1]), 'fit_positives': int(data[1].sum()),
        'normal_fit_rows': int((data[1] == 0).sum()), 'fit_sample_rate': 1., 'normal_sample_rate': 1.,
        'prediction_rows': len(data[4]), 'prediction_positives': int(data[4].sum()), 'models': {},
        'meta_models_fit': 0, 'runtime_model_changed': False, 'operational_release_ready': False,
        'evaluation_limit': 'Inputs to learned fusion, not repeated common-OR selection or independent fraud performance.'}
    v3.old.verify_resume(expected, record)
    v3.old.write_json(path, record)
    if experiment.stopped(): return
    head = record['models'].setdefault('history142', {'configuration': 'history142', 'stage': 'prepared'})
    values = predict_supervised(data, supervised, plan, expected['original_overlap'])
    persist_scores(head, values, CACHE / f'{start}-history142.npy')
    head.update(stage='completed', original_overlap_exact=True, saved_scores_verified=True,
                predictions_from_existing_artifact=True, source_artifact_sha256=supervised['artifact_sha256'])
    v3.old.write_json(path, record)
    print(json.dumps({'stage': 'normal_fusion_supervised_overlap_exact', 'block': start,
                      'rows': expected['original_overlap']['rows']}), flush=True)
    del values; gc.collect()
    if experiment.stopped(): return
    head = record['models'].setdefault('peer-normal18', {'configuration': 'peer-normal18', 'stage': 'prepared'})
    artifact, scores = output / 'model.npz', CACHE / f'{start}-peer-normal18.npy'
    v3.old.write_json(path, record)
    if 'artifact_sha256' not in head:
        if artifact.exists():
            raise ValueError('Unrecorded normal model exists; preserve it for explicit review')
        def progress(event):
            if experiment.stopped(): raise InterruptedError('Stopped before complete normal reference fit')
            print(json.dumps({'block': start, **event}), flush=True)
        try:
            print(json.dumps({'stage': 'normal_fusion_fit_started', 'block': start,
                'fit_rows': len(data[1]), 'normal_rows': int((data[1] == 0).sum())}), flush=True)
            fit_started = time.monotonic()
            model = experiment.normal.PeerNormal('peer-normal18',
                normal_plan['method']['shrinkage_normal_rows'], normal_plan['method']['covariance_diagonal_ridge'])
            model.fit(*experiment.extract(data[0], 'peer-normal18'), data[1], progress)
            fit_seconds = round(time.monotonic() - fit_started, 3)
            # Complete the fitted-object prediction checkpoint before any reload.
            values, info = model.score(*experiment.extract(data[3], 'peer-normal18'))
            persist_scores(head, values, scores)
            model.save(artifact)
            head.update(stage='fitted', fit_seconds=fit_seconds,
                artifact_path=artifact.relative_to(v3.ROOT).as_posix(), artifact_sha256=v3.old.digest(artifact),
                normal_fit_rows=model.normal_rows,
                partition_normal_counts={str(k): n for k, n in model.partition_counts.items()},
                scoring=info, initial_scores_from_fitted_memory=True)
            v3.old.write_json(path, record)
            del model, values; gc.collect()
        except InterruptedError:
            head['stage'] = 'stopped_before_complete_fit'; v3.old.write_json(path, record); return
    if experiment.stopped(): return
    if v3.old.digest(artifact) != head['artifact_sha256']:
        raise ValueError('Saved full-past normal artifact changed')
    model = experiment.normal.PeerNormal.load(artifact)
    verify_normal_population(model, data, head, normal_plan)
    values, info = model.score(*experiment.extract(data[3], 'peer-normal18'))
    persist_scores(head, values, scores)
    if info != head['scoring']: raise ValueError('Original normal scoring populations differ after reload')
    head.update(stage='completed', serialized_predictions_verified=True)
    record.update(stage='completed_normal_fusion_block', new_normal_fits=1, reused_supervised_fits=0,
                  seconds=round(time.monotonic() - started, 3))
    v3.old.write_json(path, record)
    print(json.dumps({'stage': record['stage'], 'block': start, 'normal_fit_rows': model.normal_rows,
        'prediction_rows': len(data[4]), 'new_normal_fits': 1, 'seconds': record['seconds']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--block', required=True, choices=STARTS)
    with threadpool_limits(limits=8):
        run(parser.parse_args().block)
