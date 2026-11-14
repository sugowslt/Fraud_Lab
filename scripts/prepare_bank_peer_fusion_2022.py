"""Persist wider first-fold native predictions without training any model."""
import gc
import json
import time

import numpy as np
from threadpoolctl import threadpool_limits

import bank_peer_fusion_reuse as reuse

v3, experiment = reuse.v3, reuse.experiment
REPORT = v3.ROOT / 'reports/bank_peer_fusion_2022Q1Q3.json'
CACHE = v3.ROOT / 'data/.bank-peer-fusion-cache'


def run():
    started = time.monotonic()
    if experiment.stopped():
        print(json.dumps({'stage': 'stopped_before_fusion_2022_predictions'}), flush=True); return
    plan, normal_plan, _, block, data, expected, sources = reuse.load_block()
    expected['runner_code_sha256'] = v3.old.digest(__file__)
    record = v3.read(REPORT) if REPORT.exists() else {
        'stage': 'prepared_reused_fusion_predictions', 'signature': expected,
        'fit_rows_of_reused_models': len(data[1]), 'prediction_rows': len(data[4]),
        'prediction_positives': int(data[4].sum()), 'models': {},
        'new_models_fit': 0, 'meta_models_fit': 0, 'runtime_model_changed': False,
        'operational_release_ready': False,
        'evaluation_limit': 'Strictly past OOF inputs, not a selected policy or independent fraud performance.'}
    v3.old.verify_resume(expected, record)
    CACHE.mkdir(exist_ok=True)
    v3.old.write_json(REPORT, record)
    for name in reuse.NAMES:
        if experiment.stopped(): return
        head = record['models'].setdefault(name, {'stage': 'prepared', 'configuration': name})
        scores = CACHE / ('2022Q1Q3-' + name + '.npy')
        print(json.dumps({'stage': 'reused_fusion_predict_started', 'configuration': name,
                          'rows': len(data[4]), 'new_models_fit': 0}), flush=True)
        values, detail = reuse.predict(name, data, sources[name], plan, normal_plan,
                                       expected['original_overlap']['rows'])
        if 'score_sha256' not in head:
            if scores.exists():
                raise ValueError('Unrecorded wider score artifact exists; preserve it for explicit review')
            v3.old.save_scores(scores, values)
            head.update(score_path=scores.relative_to(v3.ROOT).as_posix(), score_sha256=v3.old.digest(scores))
        if (v3.old.digest(scores) != head['score_sha256']
                or not np.array_equal(values, np.load(scores, allow_pickle=False))):
            raise ValueError('Persisted wider OOF predictions changed or differ from native scores')
        head.update(stage='completed', scoring=detail, original_overlap_exact=True,
                    saved_scores_verified=True, source_record_sha256=expected['reused_sources'][name]['record_sha256'],
                    source_artifact_sha256=sources[name]['artifact_sha256'], predictions_from_existing_artifact=True)
        v3.old.write_json(REPORT, record)
        print(json.dumps({'stage': 'reused_fusion_head_completed', 'configuration': name,
                          'overlap_rows_exact': expected['original_overlap']['rows']}), flush=True)
        del values; gc.collect()
    record.update(stage='completed_reused_fusion_predictions', seconds=round(time.monotonic() - started, 3))
    v3.old.write_json(REPORT, record)
    print(json.dumps({'stage': record['stage'], 'prediction_rows': record['prediction_rows'],
                      'prediction_positives': record['prediction_positives'], 'new_models_fit': 0,
                      'seconds': record['seconds']}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
