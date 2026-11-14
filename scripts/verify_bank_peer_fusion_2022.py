"""Separately replay original row labels, existing artifacts and wider scores."""
import gc
import json

import numpy as np
from threadpoolctl import threadpool_limits

import prepare_bank_peer_fusion_2022 as prepared

reuse, v3 = prepared.reuse, prepared.v3
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_2022Q1Q3_verification.json'


def main():
    plan, normal_plan, _, block, data, expected, sources = reuse.load_block()
    expected['runner_code_sha256'] = v3.old.digest(prepared.__file__)
    record = v3.read(prepared.REPORT)
    v3.old.verify_resume(expected, record)
    if (record['stage'] != 'completed_reused_fusion_predictions'
            or set(record['models']) != set(reuse.NAMES) or record['new_models_fit'] != 0):
        raise ValueError('Completed two-head reused OOF predictions required')
    for name in reuse.NAMES:
        head = record['models'][name]
        if (head['stage'] != 'completed' or not head['original_overlap_exact'] or not head['saved_scores_verified']
                or head['source_record_sha256'] != expected['reused_sources'][name]['record_sha256']
                or head['source_artifact_sha256'] != sources[name]['artifact_sha256']
                or v3.old.digest(v3.ROOT / head['score_path']) != head['score_sha256']):
            raise ValueError('Persisted reused head or score evidence differs')
        values, detail = reuse.predict(name, data, sources[name], plan, normal_plan,
                                       expected['original_overlap']['rows'])
        if (not np.array_equal(values, np.load(v3.ROOT / head['score_path'], allow_pickle=False))
                or detail != head['scoring']):
            raise ValueError('Separate wider native prediction replay differs')
        del values; gc.collect()
    overlap = expected['original_overlap']
    report = {'stage': 'reused_fusion_full_reload_verified', 'verification_code_sha256': v3.old.digest(__file__),
        'record_sha256': v3.old.digest(prepared.REPORT), 'signature': expected,
        'fit_rows_of_reused_models': len(data[1]), 'fit_positives': int(data[1].sum()),
        'normal_fit_rows': int((data[1] == 0).sum()), 'source_verified_rows': data[7]['verified_rows'],
        'prediction_rows': len(data[4]), 'prediction_positives': int(data[4].sum()),
        'original_overlap_rows': overlap['rows'], 'original_overlap_positives': overlap['positives'],
        'new_prediction_rows': len(data[4]) - overlap['rows'],
        'new_prediction_positives': int(data[4].sum()) - overlap['positives'],
        'native_full_predictions_exact': True, 'original_overlap_exact': True,
        'new_models_fit': 0, 'meta_models_fit': 0, 'runtime_model_changed': False, 'operational_release_ready': False,
        'limits': 'Every original row/target and wider prediction is replayed with the shared signed feature caches and same scoring implementation. No refit, independent feature rebuild, new policy or independent fraud validation.'}
    v3.old.write_json(OUTPUT, report)
    print(json.dumps({k: v for k, v in report.items() if k not in ('signature', 'limits')}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
