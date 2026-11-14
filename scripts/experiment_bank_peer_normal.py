"""One signed past-only peer-normal fold at a time; no pooled promotion."""
import argparse
import gc
import json
import time

import numpy as np
import scipy
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import bank_peer_normal as normal
import bank_joint_policy as joint
import experiment_bank_peer_context as peer

v3 = peer.v3
PLAN = v3.ROOT / 'reports/bank_peer_normal_protocol.json'
FROZEN_PROTOCOL_SHA256 = '4d6d6f2419c518c8a0ca5727f44c5970f1b14e6ab1fecabbd87b3b23992799b3'
CACHE = v3.ROOT / 'data/.bank-peer-normal-cache'


def specification():
    peer_plan, parent, control = peer.specification()
    plan = v3.read(PLAN)
    if (v3.old.digest(PLAN) != FROZEN_PROTOCOL_SHA256
            or plan['peer_input_protocol_sha256'] != v3.old.digest(peer.PLAN)
            or plan['peer_feature_code_sha256'] != v3.old.digest(peer.builder.features.__file__)
            or plan['copula_reference_code_sha256'] != v3.old.digest(normal.numeric.__file__)
            or plan['targets'] != peer_plan['targets']
            or [unit['fold'] for unit in plan['folds']] != parent['selection_folds']
            or plan['method']['availability_flags'] != list(normal.AVAILABILITY)
            or plan['method']['local_context'] != list(normal.CONTEXT)):
        raise ValueError('Frozen peer normal protocol changed')
    for config in plan['configurations']:
        if config['feature_names'] != list(normal.CONFIGURATIONS[config['id']]):
            raise ValueError('Frozen peer normal features differ')
    for field, name in (('error_audit_sha256', 'bank_peer_context_error_audit.json'),
                        ('error_verification_sha256', 'bank_peer_context_error_verification.json')):
        if plan[field] != v3.old.digest(v3.ROOT / 'reports' / name):
            raise ValueError('Frozen design evidence changed')
    return plan, peer_plan, parent, control


def extract(matrix, configuration):
    if matrix.ndim != 2 or matrix.shape[1] != 194:
        raise ValueError('Signed194 row-aligned inputs required')
    fields = normal.CONFIGURATIONS[configuration]
    return tuple(matrix[:, [peer.FEATURE_NAMES.index(f) for f in names]]
                 for names in (fields, normal.CONTEXT, normal.AVAILABILITY))


def record_path(configuration, fold):
    return v3.ROOT / 'reports' / f"bank_peer_normal_{configuration}_{fold['id']}.json"


def stopped():
    return peer.STOP.exists() and v3.read(peer.STOP).get('stop') is True


def outcome(y, kinds, supervised, novelty, search, targets):
    result = {}
    for field in ('selected', 'diagnostic'):
        policy = search[field]
        if policy is None:
            result[field] = None
            continue
        flags = joint.flags(supervised, novelty, policy)
        measured = v3.old.evaluate(y, kinds, flags)
        joint.verify_counts(y, kinds, flags, measured, targets if field == 'selected' else None)
        if measured['confusion']['tp'] != policy['tp'] or measured['confusion']['fp'] != policy['fp']:
            raise ValueError('Local joint search and direct counts differ')
        result[field] = {'policy': policy, 'evaluation': measured}
    return result


def run(configuration, fold_id):
    started = time.monotonic()
    if stopped():
        print(json.dumps({'stage': 'stopped_before_peer_normal_fit'}), flush=True)
        return
    plan, peer_plan, parent, control = specification()
    unit = next(u for u in plan['folds'] if u['fold']['id'] == fold_id)
    fold = unit['fold']
    meta = peer.builder.prepare()
    if meta['extra_sha256'] != plan['peer_cache_sha256']:
        raise ValueError('Frozen peer cache changed')
    data, control142 = peer.dataset(fold, meta, control)
    control194 = v3.read(peer.record_path(fold))
    peer_source = peer.signature(fold, meta, data, peer_plan, control142)
    v3.old.verify_resume(peer_source, control194)
    if (control194['stage'] != 'completed_peer_context_unit'
            or control194['serialized_predictions_verified'] is not True
            or control194['fit_sample_rate'] != 1.0):
        raise ValueError('Completed full-past194 control required')
    for path, key in ((peer.record_path(fold), 'classifier194_record_sha256'),
                      (peer.history.record_path(fold), 'classifier142_record_sha256')):
        if v3.old.digest(path) != unit[key]:
            raise ValueError('Frozen supervised record changed')
    for record in (control194, control142):
        for item in ('artifact', 'score'):
            if v3.old.digest(v3.ROOT / record[item + '_path']) != record[item + '_sha256']:
                raise ValueError('Frozen supervised artifact or score changed')
    xf, cf, af = extract(data[0], configuration)
    xd, cd, ad = extract(data[3], configuration)
    yf, yd, td = data[1], data[4], data[5]
    if (len(yf) != unit['fit_rows'] or int((yf == 0).sum()) != unit['normal_fit_rows']
            or peer_source['base']['target_sha256'] != unit['target_sha256']):
        raise ValueError('All original pre-boundary normal rows required')
    dependencies = [__file__, normal.__file__, normal.numeric.__file__,
                    __import__('bank_normal_profile').__file__, joint.__file__]
    expected = {'protocol_sha256': v3.old.digest(PLAN), 'configuration': configuration,
                'peer_source': peer_source,
                'extracted_features_sha256': v3.array_digest(xf, xd, cf, cd, af, ad),
                'dependencies': {str(p).split('scripts')[-1].replace('\\', '/'): v3.old.digest(p) for p in dependencies},
                'numpy_version': np.__version__, 'scipy_version': scipy.__version__,
                'scikit_learn_version': __import__('sklearn').__version__}
    del data
    gc.collect()
    output = v3.ROOT / 'models/bank_window_candidates' / configuration / fold_id
    output.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    artifact = output / 'model.npz'
    score_path = CACHE / f'{configuration}-{fold_id}.npy'
    path = record_path(configuration, fold)
    record = v3.read(path) if path.exists() else {
        'stage': 'prepared_peer_normal_unit', 'signature': expected, 'fit_rows': len(yf),
        'normal_fit_rows': int((yf == 0).sum()), 'normal_sample_rate': 1.0,
        'development_rows': len(yd), 'development_positives': int(yd.sum()),
        'runtime_model_changed': False, 'operational_release_ready': False}
    v3.old.verify_resume(expected, record)
    v3.old.write_json(path, record)

    def progress(event):
        print(json.dumps({'fold': fold_id, 'configuration': configuration, **event}), flush=True)
        if stopped():
            raise InterruptedError('Requested stop before next peer-normal fit step')

    if 'artifact_sha256' not in record:
        try:
            fit_start = time.monotonic()
            model = normal.PeerNormal(configuration, plan['method']['shrinkage_normal_rows'],
                                      plan['method']['covariance_diagonal_ridge']).fit(xf, cf, af, yf, progress)
            model.save(artifact)
            record.update(stage='fitted_peer_normal_unit', artifact_path=artifact.relative_to(v3.ROOT).as_posix(),
                          artifact_sha256=v3.old.digest(artifact), fit_seconds=round(time.monotonic() - fit_start, 3),
                          partition_normal_counts={str(p): n for p, n in model.partition_counts.items()},
                          fallback_normal_rows=len(model.fallback.reference))
            v3.old.write_json(path, record)
            if stopped():
                print(json.dumps({'stage': 'stopped_after_saved_peer_normal_fit', 'fold': fold_id}), flush=True)
                return
            # Preserve predictions made by the original fitted object before reloading its artifact.
            initial, initial_info = model.score(xd, cd, ad)
            v3.old.save_scores(score_path, initial)
            record.update(stage='scored_peer_normal_unit', score_path=score_path.relative_to(v3.ROOT).as_posix(),
                          score_sha256=v3.old.digest(score_path), scoring=initial_info,
                          initial_scores_from_fitted_memory=True)
            v3.old.write_json(path, record)
            del model
        except InterruptedError:
            record.update(stage='stopped_before_complete_peer_normal_fit')
            v3.old.write_json(path, record)
            print(json.dumps({'stage': record['stage'], 'fold': fold_id}), flush=True)
            return
    if v3.old.digest(artifact) != record['artifact_sha256']:
        raise ValueError('Peer normal artifact changed')
    if stopped():
        print(json.dumps({'stage': 'stopped_after_saved_peer_normal_fit', 'fold': fold_id}), flush=True)
        return
    model = normal.PeerNormal.load(artifact)
    if (model.configuration != configuration or model.fit_rows != len(yf)
            or model.normal_rows != int((yf == 0).sum())
            or model.shrinkage != plan['method']['shrinkage_normal_rows']
            or model.ridge != plan['method']['covariance_diagonal_ridge']
            or {str(p): n for p, n in model.partition_counts.items()} != record['partition_normal_counts']
            or len(model.fallback.reference) != record['fallback_normal_rows']):
        raise ValueError('Serialized peer normal population or configuration differs')
    actual, info = model.score(xd, cd, ad)
    if 'score_sha256' not in record:
        v3.old.save_scores(score_path, actual)
        record.update(stage='scored_peer_normal_unit', score_path=score_path.relative_to(v3.ROOT).as_posix(),
                      score_sha256=v3.old.digest(score_path), scoring=info,
                      initial_scores_from_fitted_memory=False)
        v3.old.write_json(path, record)
    if (v3.old.digest(score_path) != record['score_sha256'] or info != record['scoring']
            or not np.array_equal(actual, np.load(score_path, allow_pickle=False))):
        raise ValueError('Serialized peer normal development score differs')
    # Replay every development row from a separate reload, not just the saved score array.
    replay, replay_info = normal.PeerNormal.load(artifact).score(xd, cd, ad)
    if not np.array_equal(actual, replay) or info != replay_info:
        raise ValueError('Second peer normal artifact replay differs')
    cohorts = {'cold_positive': (yd == 1) & (cd[:, 2] == 1),
               'night_positive': (yd == 1) & (td == b'7.0')}
    cohort_info = {}
    for name, mask in cohorts.items():
        values, detail = model.score(xd[mask], cd[mask], ad[mask])
        if not np.array_equal(values, actual[mask]):
            raise ValueError('Subset and full scoring differ')
        cohort_info[name] = detail
    novelty_cuts = [None, *(-np.log(t) for t in plan['selection']['novelty_tail_levels'])]
    comparisons = {}
    for name, baseline in (('history142', control142), ('peer194', control194)):
        supervised = np.load(v3.ROOT / baseline['score_path'], allow_pickle=False)
        if supervised.shape != yd.shape:
            raise ValueError('Supervised development scores differ')
        search = joint.search(yd, td, supervised, actual, novelty_cuts, plan['targets'])
        measured = outcome(yd, td, supervised, actual, search, plan['targets'])
        own = peer.history.diagnostic(yd, td, supervised, plan['targets'])
        detail = measured['diagnostic']
        change = None
        if detail:
            alerts = joint.flags(supervised, actual, detail['policy'])
            original = (supervised >= own['policy']['threshold'] if own['policy']['feasible']
                        else np.zeros(len(yd), dtype=bool))
            change = {'gained_true_alerts': int(((yd == 1) & alerts & ~original).sum()),
                      'lost_true_alerts': int(((yd == 1) & original & ~alerts).sum()),
                      'added_false_alerts': int(((yd == 0) & alerts & ~original).sum()),
                      'removed_false_alerts': int(((yd == 0) & original & ~alerts).sum()),
                      'cold_detected': int((cohorts['cold_positive'] & alerts).sum())}
        comparisons[name] = {'control_diagnostic': own, 'local_search': search,
                             'local_outcomes': measured, 'changes_vs_control_local': change}
    standalone = joint.search(yd, td, np.zeros(len(yd)), actual, novelty_cuts, plan['targets'])
    record.update(stage='completed_peer_normal_unit', serialized_predictions_verified=True,
                  independent_reload_full_predictions_verified=True,
                  normal_ap=float(average_precision_score(yd, actual)),
                  normal_standalone_local=outcome(yd, td, np.zeros(len(yd)), actual, standalone, plan['targets']),
                  hard_cohort_scoring=cohort_info, local_comparisons=comparisons,
                  pooled_policy_selected=None, pooled_targets_verified=False,
                  evaluation_limit='First/local fold diagnostic uses previously viewed synthetic development labels. Not pooled policy selection, fresh independent validation or real-fraud performance.',
                  seconds=round(time.monotonic() - started, 3))
    v3.old.write_json(path, record)
    print(json.dumps({'stage': record['stage'], 'configuration': configuration, 'fold': fold_id,
                      'normal_fit_rows': model.normal_rows, 'normal_ap': record['normal_ap'],
                      'scoring': info, 'local_comparisons': {
                          k: {'outcomes': c['local_outcomes'], 'changes': c['changes_vs_control_local']}
                          for k, c in comparisons.items()}, 'seconds': record['seconds']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--configuration', choices=list(normal.CONFIGURATIONS), default='peer-normal18')
    parser.add_argument('--fold', required=True, choices=['2022Q1', '2022Q4', '2023Q2', '2023Q4'])
    args = parser.parse_args()
    with threadpool_limits(limits=8):
        run(args.configuration, args.fold)
