"""Separate source-target replay and native full prediction reload; no fits."""
import json

import numpy as np
import xgboost as xgb
from threadpoolctl import threadpool_limits

import prepare_bank_peer_fusion_warmup as warmup

source, experiment, v3 = warmup.source, warmup.experiment, warmup.v3
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_warmup_2021Q4_verification.json'


def main():
    plan, normal_plan, _, block, data, expected = source.load_block(warmup.START)
    expected.update(runner_code_sha256=v3.old.digest(warmup.__file__),
                    checkpoint_restore_code_sha256=v3.old.digest(experiment.peer.history.__file__),
                    normal_code_sha256=v3.old.digest(experiment.normal.__file__))
    record = v3.read(warmup.REPORT)
    v3.old.verify_resume(expected, record)
    if record['stage'] != 'completed_fusion_warmup':
        raise ValueError('Completed warmup required for separate verification')
    for name, head in record['models'].items():
        if head['stage'] != 'completed' or not head['serialized_predictions_verified']:
            raise ValueError('Completed verified warmup head required')
        for item in ('artifact', 'score'):
            if v3.old.digest(v3.ROOT / head[item + '_path']) != head[item + '_sha256']:
                raise ValueError('Warmup evidence checksum differs')
        if name == 'history142':
            model = xgb.Booster(); model.load_model(v3.ROOT / head['artifact_path'])
            if model.num_boosted_rounds() != plan['base_supervised']['rounds']:
                raise ValueError('Independent classifier round count differs')
            values = model.inplace_predict(data[3][:, :142])
        elif name == 'peer-normal18':
            model = experiment.normal.PeerNormal.load(v3.ROOT / head['artifact_path'])
            if (model.fit_rows != len(data[1]) or model.normal_rows != int((data[1] == 0).sum())
                    or model.shrinkage != normal_plan['method']['shrinkage_normal_rows']
                    or model.ridge != normal_plan['method']['covariance_diagonal_ridge']):
                raise ValueError('Independent normal population/parameters differ')
            values, info = model.score(*experiment.extract(data[3], name))
            if info != head['scoring']: raise ValueError('Independent normal scoring populations differ')
        else:
            raise ValueError('Undeclared warmup head')
        if not np.array_equal(values, np.load(v3.ROOT / head['score_path'], allow_pickle=False)):
            raise ValueError('Independent full OOF predictions differ')
    if set(record['models']) != {'history142', 'peer-normal18'}:
        raise ValueError('Both original base heads required')
    report = {'stage': 'fusion_warmup_full_reload_verified', 'verification_code_sha256': v3.old.digest(__file__),
              'record_sha256': v3.old.digest(warmup.REPORT), 'signature': expected,
              'fit_rows': len(data[1]), 'fit_positives': int(data[1].sum()),
              'normal_fit_rows': int((data[1] == 0).sum()), 'prediction_rows': len(data[4]),
              'prediction_positives': int(data[4].sum()), 'native_full_predictions_exact': True,
              'new_models_fit': 0, 'runtime_model_changed': False, 'operational_release_ready': False,
              'limits': 'Original SQLite row/target order and every saved prediction are replayed using the shared signed feature caches. Not independently rebuilt features, policy selection or new fraud validation.'}
    v3.old.write_json(OUTPUT, report)
    print(json.dumps({k: v for k, v in report.items() if k not in ('signature', 'limits')}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
