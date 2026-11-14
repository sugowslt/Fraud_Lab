"""Prepare the frozen final development heads without changing signed OOF workers."""
import gc
import json
import time

import numpy as np
from threadpoolctl import threadpool_limits

import prepare_bank_peer_fusion_normal_block as shared

source, experiment, v3 = shared.source, shared.experiment, shared.v3
FOLD = '2023Q4'
START = '20231001'
REPORT = v3.ROOT / 'reports/bank_peer_fusion_normal_20231001.json'
OUTPUT = v3.ROOT / 'models/bank_window_candidates/peer-fusion-normal/2023Q4'


def final_specification(plan, normal_plan):
    outer = next(u for u in plan['development_folds'] if u['fold']['id'] == FOLD)
    unit = next(u for u in normal_plan['folds'] if u['fold']['id'] == FOLD)
    fold, coverage = outer['fold'], outer['coverage']
    if (fold != unit['fold'] or fold['fit_end'] != '20230930'
            or fold['development_start'] != START or fold['development_end'] != '20231231'
            or outer['target_sha256'] != unit['target_sha256']
            or coverage['prediction_blocks'] != [b['prediction_start'] for b in plan['temporal_prediction_blocks']]
            or coverage['meta_rows'] + coverage['warmup_rows_kept_in_base_and_history'] != unit['fit_rows']
            or coverage['meta_positives'] + coverage['warmup_positives_kept_in_base']
            != unit['positive_rows_not_used_to_fit_normal_reference']
            or unit['normal_fit_rows'] + unit['positive_rows_not_used_to_fit_normal_reference'] != unit['fit_rows']):
        raise ValueError('Final frozen time boundary or full-past coverage differs')
    return outer, unit


def load_block():
    plan, normal_plan, _ = source.specification()
    _, peer_plan, _, control = experiment.specification()
    outer, unit = final_specification(plan, normal_plan)
    fold = outer['fold']
    folders = (experiment.peer.builder.CACHE, experiment.peer.history.history.CACHE,
               v3.CACHE, v3.old.window.CACHE, v3.old.graph.CACHE)
    if any(not (folder / 'complete.json').is_file() for folder in folders):
        raise ValueError('Completed caches required; no implicit final feature rebuild')
    paths = {'history142': experiment.peer.history.record_path(fold),
             'peer194': experiment.peer.record_path(fold)}
    for name, field in (('history142', 'classifier142_record_sha256'), ('peer194', 'classifier194_record_sha256')):
        if v3.old.digest(paths[name]) != unit[field]:
            raise ValueError('Frozen final supervised record changed')
    meta = experiment.peer.builder.prepare()
    if meta['extra_sha256'] != normal_plan['peer_cache_sha256']:
        raise ValueError('Frozen final peer cache changed')
    data, supervised = experiment.peer.dataset(fold, meta, control)
    peer_record = v3.read(paths['peer194'])
    peer_signature = experiment.peer.signature(fold, meta, data, peer_plan, supervised)
    v3.old.verify_resume(peer_signature, peer_record)
    if (peer_record['stage'] != 'completed_peer_context_unit'
            or not peer_record['serialized_predictions_verified'] or peer_record['fit_sample_rate'] != 1.):
        raise ValueError('Completed full-past final peer control required')
    for record in (supervised, peer_record):
        for part in ('artifact', 'score'):
            if v3.old.digest(v3.ROOT / record[part + '_path']) != record[part + '_sha256']:
                raise ValueError('Frozen final supervised artifact or scores changed')
    block = {'prediction_start': START, 'prediction_end': fold['development_end'],
             'base_fit_end': fold['fit_end'], 'base_fit_rows': unit['fit_rows'],
             'base_fit_positives': unit['positive_rows_not_used_to_fit_normal_reference'],
             'prediction_rows': supervised['development_rows'], 'prediction_positives': int(data[4].sum()),
             'reused_supervised_fold': FOLD, 'supervised_record_sha256': unit['classifier142_record_sha256']}
    source.validate_population(block, data)
    overlap = shared.validate_supervised(plan, block, data, supervised)
    target = v3.array_digest(data[1], data[4], data[2], data[5])
    if (target != unit['target_sha256'] or overlap['rows'] != len(data[4])
            or overlap['end'] != fold['development_end']
            or int((data[1] == 0).sum()) != unit['normal_fit_rows']):
        raise ValueError('Final original targets or full-past normal population differ')
    expected = {'protocol_sha256': source.PROTOCOL_SHA256, 'block': block,
        'final_development_unit': outer, 'normal_protocol_sha256': v3.old.digest(experiment.PLAN),
        'source_cache_signature': meta, 'source_population': data[7],
        'feature_sha256': v3.array_digest(data[0], data[3]), 'target_sha256': target,
        'feature_names': list(experiment.peer.FEATURE_NAMES),
        'runner_code_sha256': v3.old.digest(__file__),
        'shared_runner_sha256': v3.old.digest(shared.__file__),
        'shared_data_sha256': v3.old.digest(source.__file__),
        'score_storage_code_sha256': v3.old.digest(shared.warmup.__file__),
        'exact_overlap_code_sha256': v3.old.digest(shared.reuse.__file__),
        'normal_code_sha256': v3.old.digest(experiment.normal.__file__),
        'original_overlap': overlap,
        'peer_control_record_sha256': unit['classifier194_record_sha256'],
        'reused_supervised': {'record_path': paths['history142'].relative_to(v3.ROOT).as_posix(),
            'record_sha256': unit['classifier142_record_sha256'],
            **{k: supervised[k] for k in ('artifact_path', 'artifact_sha256', 'score_path', 'score_sha256')}},
        'environment': {'numpy': np.__version__, 'xgboost': __import__('xgboost').__version__,
                        'scipy': __import__('scipy').__version__, 'sklearn': __import__('sklearn').__version__}}
    return plan, normal_plan, block, data, expected, supervised


def run():
    started = time.monotonic()
    if experiment.stopped():
        print(json.dumps({'stage': 'stopped_before_final_fusion_heads'}), flush=True); return
    plan, normal_plan, block, data, expected, supervised = load_block()
    OUTPUT.mkdir(parents=True, exist_ok=True); shared.CACHE.mkdir(exist_ok=True)
    record = v3.read(REPORT) if REPORT.exists() else {
        'stage': 'prepared_final_fusion_heads', 'signature': expected,
        'fit_rows': len(data[1]), 'fit_positives': int(data[1].sum()),
        'normal_fit_rows': int((data[1] == 0).sum()), 'fit_sample_rate': 1., 'normal_sample_rate': 1.,
        'prediction_rows': len(data[4]), 'prediction_positives': int(data[4].sum()), 'models': {},
        'meta_models_fit': 0, 'runtime_model_changed': False, 'operational_release_ready': False,
        'evaluation_limit': 'Final development base inputs, not honest OOF rows or independent fraud validation.'}
    v3.old.verify_resume(expected, record)
    v3.old.write_json(REPORT, record)
    if experiment.stopped(): return
    head = record['models'].setdefault('history142', {'configuration': 'history142', 'stage': 'prepared'})
    values = shared.predict_supervised(data, supervised, plan, expected['original_overlap'])
    shared.persist_scores(head, values, shared.CACHE / f'{START}-history142.npy')
    head.update(stage='completed', original_overlap_exact=True, saved_scores_verified=True,
                predictions_from_existing_artifact=True, source_artifact_sha256=supervised['artifact_sha256'])
    v3.old.write_json(REPORT, record)
    print(json.dumps({'stage': 'final_fusion_supervised_exact', 'rows': len(values)}), flush=True)
    del values; gc.collect()
    if experiment.stopped(): return
    head = record['models'].setdefault('peer-normal18', {'configuration': 'peer-normal18', 'stage': 'prepared'})
    artifact, scores = OUTPUT / 'model.npz', shared.CACHE / f'{START}-peer-normal18.npy'
    v3.old.write_json(REPORT, record)
    fitted_now = False
    if 'artifact_sha256' not in head:
        if artifact.exists():
            raise ValueError('Unrecorded final normal model exists; preserve it for explicit review')
        def progress(event):
            if experiment.stopped(): raise InterruptedError('Stopped before complete final normal fit')
            print(json.dumps({'fold': FOLD, **event}), flush=True)
        try:
            fit_started = time.monotonic()
            model = experiment.normal.PeerNormal('peer-normal18',
                normal_plan['method']['shrinkage_normal_rows'], normal_plan['method']['covariance_diagonal_ridge'])
            model.fit(*experiment.extract(data[0], 'peer-normal18'), data[1], progress)
            fit_seconds = round(time.monotonic() - fit_started, 3)
            values, info = model.score(*experiment.extract(data[3], 'peer-normal18'))
            shared.persist_scores(head, values, scores)
            model.save(artifact)
            head.update(stage='fitted', fit_seconds=fit_seconds,
                artifact_path=artifact.relative_to(v3.ROOT).as_posix(), artifact_sha256=v3.old.digest(artifact),
                normal_fit_rows=model.normal_rows,
                partition_normal_counts={str(k): n for k, n in model.partition_counts.items()},
                scoring=info, initial_scores_from_fitted_memory=True)
            v3.old.write_json(REPORT, record)
            fitted_now = True
            del model, values; gc.collect()
        except InterruptedError:
            head['stage'] = 'stopped_before_complete_fit'; v3.old.write_json(REPORT, record); return
    if experiment.stopped(): return
    if v3.old.digest(artifact) != head['artifact_sha256']:
        raise ValueError('Saved final normal artifact changed')
    model = experiment.normal.PeerNormal.load(artifact)
    shared.verify_normal_population(model, data, head, normal_plan)
    values, info = model.score(*experiment.extract(data[3], 'peer-normal18'))
    shared.persist_scores(head, values, scores)
    if info != head['scoring']: raise ValueError('Final normal populations differ after reload')
    head.update(stage='completed', serialized_predictions_verified=True)
    # A replay retains the original preparation duration and fit evidence.
    if record['stage'] != 'completed_final_fusion_heads':
        record.update(stage='completed_final_fusion_heads', new_normal_fits=1, reused_supervised_fits=0,
                      seconds=round(time.monotonic() - started, 3))
        v3.old.write_json(REPORT, record)
    print(json.dumps({'stage': record['stage'], 'normal_fit_rows': model.normal_rows,
        'prediction_rows': len(data[4]), 'new_normal_fits_this_execution': int(fitted_now),
        'seconds_this_execution': round(time.monotonic() - started, 3)}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
