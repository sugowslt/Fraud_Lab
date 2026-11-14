"""Two checkpointed base fits for the first honest fusion prediction block."""
import gc
import json
import time

import numpy as np
import xgboost as xgb
from threadpoolctl import threadpool_limits

import bank_peer_fusion_data as source

experiment, v3 = source.experiment, source.v3
START = '20211001'
REPORT = v3.ROOT / 'reports/bank_peer_fusion_warmup_2021Q4.json'
OUTPUT = v3.ROOT / 'models/bank_window_candidates/peer-fusion-warmup/2021Q4'
CACHE = v3.ROOT / 'data/.bank-peer-fusion-cache'


def stopped():
    return experiment.stopped()


class Checkpoint(xgb.callback.TrainingCallback):
    def __init__(self, record, path, artifact, total, interval, stop_check=stopped):
        self.record, self.path, self.artifact = record, path, artifact
        self.total, self.interval, self.stop_check = total, interval, stop_check

    def after_iteration(self, model, epoch, evals_log):
        head = self.record['models']['history142']
        completed, stop = model.num_boosted_rounds(), self.stop_check()
        if completed % self.interval == 0 or completed == self.total or stop:
            temporary = self.artifact.with_name('checkpoint.tmp.ubj')
            model.save_model(temporary); temporary.replace(self.artifact)
            head.update(stage='checkpointed', completed_rounds=completed,
                        checkpoint_sha256=v3.old.digest(self.artifact))
            v3.old.write_json(self.path, self.record)
            print(json.dumps({'stage': 'fusion_warmup_checkpoint', 'rounds': completed,
                              'total_rounds': self.total, 'stop_requested': stop}), flush=True)
        return stop


def score_check(head, values, path):
    if (values.ndim != 1 or not np.isfinite(values).all() or np.any(values < 0)
            or head['configuration'] == 'history142' and np.any(values > 1)):
        raise ValueError('Invalid original OOF predictions')
    if 'score_sha256' not in head:
        v3.old.save_scores(path, values)
        head.update(score_path=path.relative_to(v3.ROOT).as_posix(), score_sha256=v3.old.digest(path))
    stored = np.load(path, allow_pickle=False)
    if v3.old.digest(path) != head['score_sha256'] or not np.array_equal(values, stored):
        raise ValueError('Stored OOF scores changed or differ from native prediction')


def run():
    started = time.monotonic()
    if stopped():
        print(json.dumps({'stage': 'stopped_before_fusion_warmup'}), flush=True)
        return
    plan, normal_plan, history_plan, block, data, expected = source.load_block(START)
    expected.update(runner_code_sha256=v3.old.digest(__file__),
                    checkpoint_restore_code_sha256=v3.old.digest(experiment.peer.history.__file__),
                    normal_code_sha256=v3.old.digest(experiment.normal.__file__))
    xf, yf, tf, xd, yd, td, _, population = data
    OUTPUT.mkdir(parents=True, exist_ok=True); CACHE.mkdir(exist_ok=True)
    record = v3.read(REPORT) if REPORT.exists() else {
        'stage': 'prepared_fusion_warmup', 'signature': expected, 'fit_rows': len(yf), 'fit_positives': int(yf.sum()),
        'prediction_rows': len(yd), 'prediction_positives': int(yd.sum()), 'models': {},
        'fit_sample_rate': 1., 'runtime_model_changed': False, 'operational_release_ready': False,
        'evaluation_limit': 'OOF training inputs, not a selected policy or independent fraud performance.'}
    v3.old.verify_resume(expected, record)
    head = record['models'].setdefault('history142', {'configuration': 'history142',
        'stage': 'prepared', 'completed_rounds': 0, 'training_segments': [],
        'fit_rows': len(yf), 'fit_positives': int(yf.sum())})
    v3.old.write_json(REPORT, record)
    artifact, checkpoint = OUTPUT / 'history142.ubj', OUTPUT / 'checkpoint.ubj'
    scores = CACHE / '2021Q4-history142.npy'
    if 'artifact_sha256' not in head:
        model = experiment.peer.history.restore_checkpoint(head, checkpoint, plan['base_supervised']['rounds'])
        completed = head['completed_rounds']
        trained_here = completed < plan['base_supervised']['rounds']
        if trained_here:
            if stopped(): return
            matrix = xgb.QuantileDMatrix(xf[:, :142], label=yf,
                max_bin=plan['base_supervised']['parameters']['max_bin'],
                feature_types=['c' if i in (2, 3) else 'q' for i in range(142)],
                enable_categorical=True, nthread=8)
            print(json.dumps({'stage': 'fusion_warmup142_fit_started', 'rows': len(yf),
                              'positives': int(yf.sum()), 'start_round': completed}), flush=True)
            fit_started = time.monotonic()
            model = xgb.train(plan['base_supervised']['parameters'], matrix,
                num_boost_round=plan['base_supervised']['rounds'] - completed, xgb_model=model,
                callbacks=[Checkpoint(record, REPORT, checkpoint, plan['base_supervised']['rounds'],
                                      history_plan['checkpoint_round_interval'])])
            head['training_segments'].append({'start_round': completed, 'end_round': model.num_boosted_rounds(),
                                             'seconds': round(time.monotonic() - fit_started, 3)})
            del matrix
        head['completed_rounds'] = model.num_boosted_rounds()
        if head['completed_rounds'] != plan['base_supervised']['rounds'] or stopped():
            head['stage'] = 'paused_training'; v3.old.write_json(REPORT, record); return
        initial = model.inplace_predict(xd[:, :142])
        score_check(head, initial, scores)
        model.save_model(artifact)
        head.update(stage='fitted', artifact_path=artifact.relative_to(v3.ROOT).as_posix(),
                    artifact_sha256=v3.old.digest(artifact), initial_scores_from_fitted_memory=trained_here)
        v3.old.write_json(REPORT, record)
    if v3.old.digest(artifact) != head['artifact_sha256']:
        raise ValueError('Warmup classifier artifact changed')
    model = xgb.Booster(); model.load_model(artifact)
    if model.num_boosted_rounds() != plan['base_supervised']['rounds']:
        raise ValueError('Warmup classifier rounds differ')
    score_check(head, model.inplace_predict(xd[:, :142]), scores)
    head.update(stage='completed', serialized_predictions_verified=True)
    v3.old.write_json(REPORT, record)
    del model; gc.collect()
    if stopped(): return
    head = record['models'].setdefault('peer-normal18', {'configuration': 'peer-normal18', 'stage': 'prepared'})
    v3.old.write_json(REPORT, record)
    artifact, scores = OUTPUT / 'peer-normal18.npz', CACHE / '2021Q4-peer-normal18.npy'
    f, cf, af = experiment.extract(xf, 'peer-normal18')
    d, cd, ad = experiment.extract(xd, 'peer-normal18')
    if 'artifact_sha256' not in head:
        def progress(event):
            if stopped(): raise InterruptedError('Stopped before complete normal fit')
            print(json.dumps(event), flush=True)
        try:
            fit_started = time.monotonic()
            model = experiment.normal.PeerNormal('peer-normal18',
                normal_plan['method']['shrinkage_normal_rows'], normal_plan['method']['covariance_diagonal_ridge'])
            model.fit(f, cf, af, yf, progress)
            fit_seconds = round(time.monotonic() - fit_started, 3)
            values, info = model.score(d, cd, ad)
            score_check(head, values, scores)
            model.save(artifact)
            head.update(stage='fitted', artifact_path=artifact.relative_to(v3.ROOT).as_posix(),
                        artifact_sha256=v3.old.digest(artifact), initial_scores_from_fitted_memory=True,
                        fit_seconds=fit_seconds, normal_fit_rows=model.normal_rows,
                        partition_normal_counts={str(k): n for k, n in model.partition_counts.items()}, scoring=info)
            v3.old.write_json(REPORT, record)
        except InterruptedError:
            head['stage'] = 'stopped_before_complete_fit'; v3.old.write_json(REPORT, record); return
    if v3.old.digest(artifact) != head['artifact_sha256']:
        raise ValueError('Warmup normal artifact changed')
    model = experiment.normal.PeerNormal.load(artifact)
    if (model.fit_rows != len(yf) or model.normal_rows != int((yf == 0).sum())
            or model.configuration != 'peer-normal18'
            or {str(k): n for k, n in model.partition_counts.items()} != head['partition_normal_counts']):
        raise ValueError('Warmup normal serialized fit population differs')
    values, info = model.score(d, cd, ad)
    score_check(head, values, scores)
    if info != head['scoring']: raise ValueError('Normal replay state differs')
    head.update(stage='completed', serialized_predictions_verified=True)
    record.update(stage='completed_fusion_warmup', seconds=round(time.monotonic() - started, 3),
                  new_base_fits=2, meta_models_fit=0, original_target_sha256=expected['target_sha256'])
    v3.old.write_json(REPORT, record)
    print(json.dumps({'stage': record['stage'], 'fit_rows': len(yf), 'normal_rows': model.normal_rows,
                      'prediction_rows': len(yd), 'seconds': record['seconds']}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
