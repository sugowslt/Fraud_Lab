"""Read-only source and full native replay of final fusion base-score inputs."""
import gc
import json

import numpy as np
from threadpoolctl import threadpool_limits

import prepare_bank_peer_fusion_final as prepared

v3, experiment, shared = prepared.v3, prepared.experiment, prepared.shared
REPORT = v3.ROOT / 'reports/bank_peer_fusion_normal_20231001_verification.json'


def main():
    plan, normal_plan, _, data, expected, supervised = prepared.load_block()
    record = v3.read(prepared.REPORT)
    v3.old.verify_resume(expected, record)
    if (record['stage'] != 'completed_final_fusion_heads'
            or set(record['models']) != {'history142', 'peer-normal18'}
            or record['new_normal_fits'] != 1 or record['reused_supervised_fits'] != 0
            or record['meta_models_fit'] != 0):
        raise ValueError('Completed final development base heads required')
    head = record['models']['history142']
    if head['stage'] != 'completed' or not head['original_overlap_exact']:
        raise ValueError('Original final supervised predictions required')
    values = shared.predict_supervised(data, supervised, plan, expected['original_overlap'])
    if (v3.old.digest(v3.ROOT / head['score_path']) != head['score_sha256']
            or not np.array_equal(values, np.load(v3.ROOT / head['score_path'], allow_pickle=False))):
        raise ValueError('Separate final supervised prediction replay differs')
    del values; gc.collect()
    head = record['models']['peer-normal18']
    if (head['stage'] != 'completed' or not head['initial_scores_from_fitted_memory']
            or not head['serialized_predictions_verified']
            or v3.old.digest(v3.ROOT / head['artifact_path']) != head['artifact_sha256']):
        raise ValueError('Original fitted-object final normal evidence required')
    model = experiment.normal.PeerNormal.load(v3.ROOT / head['artifact_path'])
    shared.verify_normal_population(model, data, head, normal_plan)
    values, info = model.score(*experiment.extract(data[3], 'peer-normal18'))
    if (v3.old.digest(v3.ROOT / head['score_path']) != head['score_sha256']
            or not np.array_equal(values, np.load(v3.ROOT / head['score_path'], allow_pickle=False))
            or info != head['scoring']):
        raise ValueError('Separate final normal prediction or populations differ')
    report = {'stage': 'final_fusion_heads_full_reload_verified',
        'verification_code_sha256': v3.old.digest(__file__), 'record_sha256': v3.old.digest(prepared.REPORT),
        'signature': expected, 'fit_rows': len(data[1]), 'fit_positives': int(data[1].sum()),
        'normal_fit_rows': model.normal_rows, 'source_verified_rows': data[7]['verified_rows'],
        'prediction_rows': len(data[4]), 'prediction_positives': int(data[4].sum()),
        'native_full_predictions_exact': True, 'original_supervised_predictions_exact': True,
        'new_models_fit': 0, 'meta_models_fit': 0, 'runtime_model_changed': False,
        'operational_release_ready': False,
        'limits': 'Repeated development inputs, not independent evaluation or new policy performance. Shared signed feature caches and scoring implementation; no independent feature regeneration.'}
    v3.old.write_json(REPORT, report)
    print(json.dumps({k: value for k, value in report.items() if k not in ('signature', 'limits')}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
