"""Replay one learned-fusion normal block without fitting any model."""
import argparse
import gc
import json

import numpy as np
from threadpoolctl import threadpool_limits

import prepare_bank_peer_fusion_normal_block as prepared

v3, experiment = prepared.v3, prepared.experiment


def main(start):
    plan, normal_plan, _, block, data, expected, supervised = prepared.load_block(start)
    path = prepared.record_path(start)
    record = v3.read(path)
    v3.old.verify_resume(expected, record)
    if (record['stage'] != 'completed_normal_fusion_block'
            or set(record['models']) != {'history142', 'peer-normal18'}
            or record['new_normal_fits'] != 1 or record['reused_supervised_fits'] != 0):
        raise ValueError('Completed one-normal/one-reused-classifier prediction block required')
    head = record['models']['history142']
    if head['stage'] != 'completed' or not head['original_overlap_exact']:
        raise ValueError('Verified existing supervised overlap required')
    values = prepared.predict_supervised(data, supervised, plan, expected['original_overlap'])
    if (v3.old.digest(v3.ROOT / head['score_path']) != head['score_sha256']
            or not np.array_equal(values, np.load(v3.ROOT / head['score_path'], allow_pickle=False))):
        raise ValueError('Separate supervised full prediction replay differs')
    del values; gc.collect()
    head = record['models']['peer-normal18']
    if (head['stage'] != 'completed' or not head['initial_scores_from_fitted_memory']
            or not head['serialized_predictions_verified']
            or v3.old.digest(v3.ROOT / head['artifact_path']) != head['artifact_sha256']):
        raise ValueError('Original fitted-object and serialized normal evidence required')
    model = experiment.normal.PeerNormal.load(v3.ROOT / head['artifact_path'])
    prepared.verify_normal_population(model, data, head, normal_plan)
    values, info = model.score(*experiment.extract(data[3], 'peer-normal18'))
    if (v3.old.digest(v3.ROOT / head['score_path']) != head['score_sha256']
            or not np.array_equal(values, np.load(v3.ROOT / head['score_path'], allow_pickle=False))
            or info != head['scoring']):
        raise ValueError('Separate normal full prediction or scoring populations differ')
    overlap = expected['original_overlap']
    report = {'stage': 'normal_fusion_block_full_reload_verified', 'block': start,
        'verification_code_sha256': v3.old.digest(__file__), 'record_sha256': v3.old.digest(path),
        'signature': expected, 'fit_rows': len(data[1]), 'fit_positives': int(data[1].sum()),
        'normal_fit_rows': model.normal_rows, 'source_verified_rows': data[7]['verified_rows'],
        'prediction_rows': len(data[4]), 'prediction_positives': int(data[4].sum()),
        'original_supervised_overlap_rows': overlap['rows'], 'original_supervised_overlap_positives': overlap['positives'],
        'native_full_predictions_exact': True, 'original_supervised_overlap_exact': True,
        'new_models_fit': 0, 'meta_models_fit': 0, 'runtime_model_changed': False,
        'operational_release_ready': False,
        'limits': 'Original source row/target replay and every native prediction are verified using shared signed feature caches and the same scoring implementation. Not independent feature regeneration, new policy or independent fraud validation.'}
    output = v3.ROOT / 'reports' / f'bank_peer_fusion_normal_{start}_verification.json'
    v3.old.write_json(output, report)
    print(json.dumps({k: v for k, v in report.items() if k not in ('signature', 'limits')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--block', required=True, choices=prepared.STARTS)
    with threadpool_limits(limits=8):
        main(parser.parse_args().block)
