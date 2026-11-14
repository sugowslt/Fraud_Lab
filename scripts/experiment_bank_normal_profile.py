"""Full-past normal learning and verified joint policy; research artifacts only."""
from __future__ import annotations

import argparse
import gc
import json
import time
import numpy as np
from sklearn.metrics import average_precision_score

import experiment_bank_context_v3 as v3
import experiment_bank_context_v3_fine_bins as fine
import bank_normal_profile as profile
import bank_joint_policy as joint

PLAN = v3.ROOT / 'reports' / 'bank_normal_profile_protocol.json'
CACHE = v3.CACHE / 'normal-profile'
ARTIFACTS = v3.ROOT / 'models' / 'bank_window_candidates' / 'normal-profile'


def specification():
    plan, parent, base = v3.read(PLAN), v3.read(v3.old.PROTOCOL), v3.read(v3.PLAN)
    if (plan['context_protocol_sha256'] != v3.old.digest(v3.PLAN)
            or plan['parent_protocol_sha256'] != v3.old.digest(v3.old.PROTOCOL)
            or plan['folds'] != [f['id'] for f in parent['selection_folds']]
            or plan['targets'] != base['targets'] or plan['features'] != list(profile.FEATURES)
            or plan['context'] != list(profile.CONTEXT) or plan['shrinkage_normal_rows'] != 500
            or plan['runtime_model_changed'] or plan['operational_release_ready']):
        raise ValueError('Frozen normal-profile protocol mismatch')
    return plan, parent


def extract(matrix):
    return (matrix[:, [v3.FEATURE_NAMES.index(n) for n in profile.FEATURES]],
            matrix[:, [v3.FEATURE_NAMES.index(n) for n in profile.CONTEXT]])


def signature(fold, data, meta, baseline):
    dependencies = [__file__, profile.__file__, joint.__file__, v3.__file__, v3.features.__file__,
                    fine.__file__, v3.old.__file__, v3.old.base.__file__, v3.old.graph.__file__,
                    v3.old.window.__file__, v3.eligible_policy.__code__.co_filename]
    return {'plan_sha256': v3.old.digest(PLAN),
            'dependencies': {str(p).split('scripts')[-1].replace('\\', '/'): v3.old.digest(p) for p in dependencies},
            'stage_sqlite_sha256': v3.old.digest(v3.old.base.CACHE / 'stage.sqlite'),
            'cache': meta['signature'], 'extra_sha256': meta['extra_sha256'], 'fold': fold,
            'feature_sha256': v3.array_digest(data[0], data[3]),
            'target_sha256': v3.array_digest(data[1], data[4], data[2], data[5]),
            'population': data[7], 'baseline_signature': baseline['signature'],
            'baseline_artifact_sha256': baseline['artifact_sha256'], 'baseline_score_sha256': baseline['score_sha256'],
            'numpy_version': np.__version__}


def baseline_record(fold, data, meta):
    _, _, config = fine.specification()
    record = v3.read(fine.report_path(fold))
    v3.old.verify_resume(fine.signature(fold, config, meta, data), record)
    if (record['stage'] != 'completed_fine_unit' or not record['serialized_predictions_verified']
            or record['fit_sample_rate'] != 1.0):
        raise ValueError('Completed full-past fine baseline required')
    for field in ('artifact', 'score'):
        if v3.old.digest(v3.ROOT / record[field + '_path']) != record[field + '_sha256']:
            raise ValueError('Baseline artifact changed')
    score = np.load(v3.ROOT / record['score_path'], allow_pickle=False)
    if score.shape != data[4].shape or not np.isfinite(score).all() or not ((score >= 0) & (score <= 1)).all():
        raise ValueError('Invalid baseline score population')
    return record, score


def report_path(fold):
    return v3.ROOT / 'reports' / f"bank_normal_profile_{fold['id']}.json"


def run(fold_id):
    started = time.monotonic()
    plan, parent = specification()
    fold = next(f for f in parent['selection_folds'] if f['id'] == fold_id)
    meta = v3.prepare()
    data = v3.dataset(fold, meta)
    baseline, _ = baseline_record(fold, data, meta)
    expected = signature(fold, data, meta, baseline)
    xf, cf = extract(data[0]); xd, cd = extract(data[3]); y = data[1]
    fit_rows, dev_rows, normal_rows = len(y), len(data[4]), int((y == 0).sum())
    del data
    gc.collect()
    output = ARTIFACTS / fold_id
    output.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
    artifact, saved_score = output / 'profile.npz', CACHE / f'{fold_id}.npy'
    path = report_path(fold)
    record = v3.read(path) if path.exists() else {'stage': 'prepared', 'signature': expected,
             'fit_rows': fit_rows, 'normal_fit_rows': normal_rows, 'normal_sample_rate': 1.0,
             'development_rows': dev_rows, 'runtime_model_changed': False, 'operational_release_ready': False}
    v3.old.verify_resume(expected, record)
    v3.old.write_json(path, record)
    if 'artifact_sha256' not in record:
        print(json.dumps({'stage': 'normal_profile_fit_started', 'fold': fold_id, 'all_past_rows': fit_rows,
                          'all_normal_rows': normal_rows, 'features': len(profile.FEATURES)}), flush=True)
        model = profile.NormalProfile(plan['shrinkage_normal_rows']).fit(xf, cf, y)
        initial, diagnostics = model.score(xd, cd)
        model.save(artifact); v3.old.save_scores(saved_score, initial)
        record.update(stage='fitted', artifact_path=artifact.relative_to(v3.ROOT).as_posix(),
                      artifact_sha256=v3.old.digest(artifact), score_path=saved_score.relative_to(v3.ROOT).as_posix(),
                      score_sha256=v3.old.digest(saved_score), context_groups=len(model.groups), scoring=diagnostics)
        v3.old.write_json(path, record)
        del model, initial
    if v3.old.digest(artifact) != record['artifact_sha256'] or v3.old.digest(saved_score) != record['score_sha256']:
        raise ValueError('Normal profile artifact changed')
    model = profile.NormalProfile.load(artifact)
    actual, diagnostics = model.score(xd, cd)
    if (model.fit_rows != fit_rows or model.normal_rows != normal_rows
            or not np.array_equal(actual, np.load(saved_score, allow_pickle=False)) or diagnostics != record['scoring']):
        raise ValueError('Reloaded normal profile predictions/population differ')
    record.update(stage='completed_normal_profile_unit', serialized_predictions_verified=True,
                  seconds=round(time.monotonic() - started, 3))
    v3.old.write_json(path, record)
    print(json.dumps({'stage': record['stage'], 'fold': fold_id, 'normal_rows': normal_rows,
                      'groups': record['context_groups'], 'scoring': diagnostics, 'seconds': record['seconds']}), flush=True)


def evaluated(y, t, s, n, policy, masks, offsets):
    if policy is None:
        return None
    flags = joint.flags(s, n, policy)
    result = v3.old.evaluate(y, t, flags)
    joint.verify_counts(y, t, flags, result)
    return {'pooled': result, 'folds': {k: v3.old.evaluate(y[a:b], t[a:b], flags[a:b]) for k, (a, b) in offsets.items()},
            'cohorts': {k: v3.old.evaluate(y[m], t[m], flags[m]) for k, m in masks.items() if m.any()}}


def select():
    started = time.monotonic()
    plan, parent = specification(); meta = v3.prepare()
    labels, kinds, money, cold, pairs, supervised, novelty, evidence = [], [], [], [], [], [], [], []
    offsets, offset = {}, 0
    for fold in parent['selection_folds']:
        data = v3.dataset(fold, meta)
        baseline, base_score = baseline_record(fold, data, meta)
        record = v3.read(report_path(fold))
        v3.old.verify_resume(signature(fold, data, meta, baseline), record)
        if record['stage'] != 'completed_normal_profile_unit' or not record['serialized_predictions_verified']:
            raise ValueError('All four serialized profiles required before joint selection')
        for field in ('artifact', 'score'):
            if v3.old.digest(v3.ROOT / record[field + '_path']) != record[field + '_sha256']:
                raise ValueError('Normal selection evidence changed')
        values, contexts = extract(data[3])
        model = profile.NormalProfile.load(v3.ROOT / record['artifact_path'])
        actual, scoring = model.score(values, contexts)
        if not np.array_equal(actual, np.load(v3.ROOT / record['score_path'], allow_pickle=False)) or scoring != record['scoring']:
            raise ValueError('Normal selection serialized replay differs')
        labels.append(data[4]); kinds.append(data[5]); money.append(data[6])
        cold.append(data[3][:, v3.FEATURE_NAMES.index('v3_sender_cold_start')] == 1)
        pairs.append(data[3][:, v3.FEATURE_NAMES.index('v3_pair_cold_start')] == 1)
        supervised.append(base_score); novelty.append(actual)
        evidence.append({'fold': fold['id'], 'signature': record['signature'], 'normal_rows': model.normal_rows,
                         'artifact_sha256': record['artifact_sha256'], 'score_sha256': record['score_sha256'],
                         'exact_serialized_replay': True})
        offsets[fold['id']] = [offset, offset + len(data[4])]; offset += len(data[4])
        print(json.dumps({'stage': 'normal_profile_fold_verified', 'fold': fold['id']}), flush=True)
        del data, model, values, contexts
        gc.collect()
    y, t, s, n, amounts = map(np.concatenate, (labels, kinds, supervised, novelty, money))
    sender_cold, pair_cold = np.concatenate(cold), np.concatenate(pairs)
    masks = {'sender_cold': sender_cold, 'sender_history': ~sender_cold,
             'new_pair': pair_cold, 'existing_pair': ~pair_cold,
             'amount_below_2m': amounts < 2_000_000,
             'amount_2m_to_10m': (amounts >= 2_000_000) & (amounts < 10_000_000),
             'amount_at_least_10m': amounts >= 10_000_000}
    cuts = [None, *map(float, -np.log(plan['novelty_tail_levels']))]
    search = joint.search(y, t, s, n, cuts, plan['targets'])
    baseline_policy = v3.read(v3.ROOT / 'reports' / 'bank_context_v3_fine_selection.json')['policy']
    control = {'supervised_threshold': baseline_policy['threshold'], 'novelty_threshold': None}
    base_result = evaluated(y, t, s, n, control, masks, offsets)
    diagnostic = evaluated(y, t, s, n, search['diagnostic'], masks, offsets)
    selected = evaluated(y, t, s, n, search['selected'], masks, offsets)
    if selected is not None:
        joint.verify_counts(y, t, joint.flags(s, n, search['selected']), selected['pooled'], plan['targets'])
    base_flags = joint.flags(s, n, control)
    diag_flags = joint.flags(s, n, search['diagnostic']) if diagnostic else np.zeros(len(y), dtype=bool)
    novelty_policy = v3.old.precision_policy(y, n, plan['targets']['precision'], plan['targets']['maximum_alert_rate'])
    novelty_only = {'supervised_threshold': None,
                    'novelty_threshold': novelty_policy['threshold']} if novelty_policy['feasible'] else None
    report = {'stage': 'normal_profile_joint_selection_completed', 'plan_sha256': v3.old.digest(PLAN),
              'selection_code_sha256': v3.old.digest(__file__), 'models_verified': 4, 'evidence': evidence,
              'rows': len(y), 'positives': int(y.sum()), 'search': search, 'selected_policy': search['selected'],
              'measured_research_targets_passed': selected is not None, 'selected_evaluation': selected,
              'baseline_policy': control, 'baseline': base_result, 'diagnostic': diagnostic,
              'novelty_only_policy': novelty_policy, 'novelty_only': evaluated(y, t, s, n, novelty_only, masks, offsets),
              'novelty_ranking_average_precision': float(average_precision_score(y, n)),
              'diagnostic_changes_vs_baseline': {
                  'added_tp': int((diag_flags & ~base_flags & (y == 1)).sum()),
                  'added_fp': int((diag_flags & ~base_flags & (y == 0)).sum()),
                  'removed_tp': int((~diag_flags & base_flags & (y == 1)).sum()),
                  'removed_fp': int((~diag_flags & base_flags & (y == 0)).sum())},
              'evaluation_limit': plan['evaluation_limit'], 'runtime_model_changed': False,
              'operational_release_ready': False, 'seconds': round(time.monotonic() - started, 3)}
    v3.old.write_json(v3.ROOT / 'reports' / 'bank_normal_profile_selection.json', report)
    print(json.dumps({'stage': report['stage'], 'selected_policy': report['selected_policy'],
                      'diagnostic_policy': search['diagnostic'],
                      'diagnostic': diagnostic['pooled'] if diagnostic else None,
                      'changes': report['diagnostic_changes_vs_baseline'], 'seconds': report['seconds']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--fold'); parser.add_argument('--select', action='store_true')
    args = parser.parse_args()
    select() if args.select else run(args.fold)
