"""Full-normal nonlinear boundaries with independently frozen development policies."""
import argparse
import gc
import json
import time
import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import experiment_bank_normal_profile as empirical
import experiment_bank_deep_context as deep
import bank_kernel_normal as kernel
import bank_gated_policy as gated
import bank_joint_policy as joint

v3 = empirical.v3
PLAN = v3.ROOT / 'reports' / 'bank_kernel_protocol.json'
CACHE = v3.CACHE / 'kernel'


def specification():
    plan, parent = v3.read(PLAN), v3.read(v3.old.PROTOCOL)
    if (plan['parent_protocol_sha256'] != v3.old.digest(v3.old.PROTOCOL)
            or plan['context_protocol_sha256'] != v3.old.digest(v3.PLAN)
            or plan['targets'] != v3.read(v3.PLAN)['targets']
            or plan['folds'] != [f['id'] for f in parent['selection_folds']]
            or plan['features'] != list(empirical.profile.FEATURES)):
        raise ValueError('Frozen kernel source/feature/target contract changed')
    return plan, parent


def signature(fold, data, meta, baseline, plan):
    return {'source': empirical.signature(fold, data, meta, baseline),
            'plan_sha256': v3.old.digest(PLAN), 'experiment_code_sha256': v3.old.digest(__file__),
            'kernel_code_sha256': v3.old.digest(kernel.__file__),
            'parameters': plan['model_parameters'],
            'rank_transform_code_sha256': v3.old.digest(__import__('bank_copula_normal').__file__),
            'scipy_version': __import__('scipy').__version__, 'sklearn_version': __import__('sklearn').__version__}


def record_path(fold):
    return v3.ROOT / 'reports' / f"bank_kernel_{fold['id']}.json"


def run(fold_id):
    if deep.STOP.exists() and v3.read(deep.STOP).get('stop') is True:
        print(json.dumps({'stage': 'stopped_before_kernel_fit'}), flush=True); return
    started = time.monotonic(); plan, parent = specification(); meta = v3.prepare()
    fold = next(f for f in parent['selection_folds'] if f['id'] == fold_id)
    data = v3.dataset(fold, meta); baseline, _ = empirical.baseline_record(fold, data, meta)
    expected = signature(fold, data, meta, baseline, plan)
    # Extract from aligned original feature rows, never the separately sorted NPZ columns.
    xf, cf = empirical.extract(data[0]); xd, cd = empirical.extract(data[3]); yf = data[1]
    fit_rows, normal_rows, dev_rows = len(yf), int((yf == 0).sum()), len(data[4])
    del data; gc.collect()
    output = v3.ROOT / 'models' / 'bank_window_candidates' / 'kernel' / fold_id
    output.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
    artifact, score_path = output / 'model.npz', CACHE / f'{fold_id}.npy'; path = record_path(fold)
    record = v3.read(path) if path.exists() else {'stage': 'prepared', 'signature': expected, 'fit_rows': fit_rows,
             'normal_fit_rows': normal_rows, 'normal_sample_rate': 1.0, 'development_rows': dev_rows,
             'runtime_model_changed': False, 'operational_release_ready': False}
    v3.old.verify_resume(expected, record)
    v3.old.write_json(path, record)
    if 'artifact_sha256' not in record:
        print(json.dumps({'stage': 'kernel_fit_started', 'fold': fold_id, 'normal_rows': normal_rows}), flush=True)
        model = kernel.KernelNormal(**plan['model_parameters']).fit(xf, cf, yf)
        initial, info = model.score(xd, cd)
        model.save(artifact); v3.old.save_scores(score_path, initial)
        record.update(stage='fitted', artifact_path=artifact.relative_to(v3.ROOT).as_posix(),
                      artifact_sha256=v3.old.digest(artifact), score_path=score_path.relative_to(v3.ROOT).as_posix(),
                      score_sha256=v3.old.digest(score_path), scoring=info)
        v3.old.write_json(path, record); del model, initial
    if v3.old.digest(artifact) != record['artifact_sha256'] or v3.old.digest(score_path) != record['score_sha256']:
        raise ValueError('Copula artifact changed')
    model = kernel.KernelNormal.load(artifact); actual, info = model.score(xd, cd)
    if (model.fit_rows != fit_rows or model.normal_rows != normal_rows or info != record['scoring']
            or model.parameters != plan['model_parameters']
            or not np.array_equal(actual, np.load(score_path, allow_pickle=False))):
        raise ValueError('Copula serialized predictions or population differ')
    record.update(stage='completed_kernel_unit', serialized_predictions_verified=True,
                  seconds=round(time.monotonic() - started, 3))
    v3.old.write_json(path, record)
    print(json.dumps({'stage': record['stage'], 'fold': fold_id, 'normal_rows': normal_rows,
                      'scoring': info, 'seconds': record['seconds']}), flush=True)


def select():
    started = time.monotonic(); plan, parent = specification(); meta = v3.prepare()
    yparts, tparts, nparts, money, cold, pair, evidence = [], [], [], [], [], [], []
    scores = {'fine': [], 'deep': []}; offsets, offset = {}, 0
    deep_plan, _ = deep.specification()
    for fold in parent['selection_folds']:
        data = v3.dataset(fold, meta); baseline, fs = empirical.baseline_record(fold, data, meta)
        record = v3.read(record_path(fold)); v3.old.verify_resume(signature(fold, data, meta, baseline, plan), record)
        drecord = v3.read(deep.record_path(fold)); v3.old.verify_resume(deep.signature(fold, meta, data, deep_plan), drecord)
        if record['stage'] != 'completed_kernel_unit' or drecord['stage'] != 'completed_deep_context_unit':
            raise ValueError('All kernel/deep units required for common selection')
        for r in (record, drecord):
            if not r['serialized_predictions_verified']: raise ValueError('Unverified model')
            for field in ('artifact', 'score'):
                if v3.old.digest(v3.ROOT / r[field + '_path']) != r[field + '_sha256']:
                    raise ValueError('Copula selection evidence changed')
        values, context = empirical.extract(data[3])
        model = kernel.KernelNormal.load(v3.ROOT / record['artifact_path']); actual, info = model.score(values, context)
        if (info != record['scoring'] or model.normal_rows != int((data[1] == 0).sum())
                or model.fit_rows != len(data[1]) or model.parameters != plan['model_parameters']
                or not np.array_equal(actual, np.load(v3.ROOT / record['score_path']))):
            raise ValueError('Copula selection serialized replay differs')
        ds = np.load(v3.ROOT / drecord['score_path'])
        if ds.shape != data[4].shape: raise ValueError('Deep selection population differs')
        scores['fine'].append(fs); scores['deep'].append(ds); nparts.append(actual)
        yparts.append(data[4]); tparts.append(data[5]); money.append(data[6])
        cold.append(data[3][:, 86] == 1); pair.append(data[3][:, 87] == 1)
        offsets[fold['id']] = [offset, offset + len(data[4])]; offset += len(data[4])
        evidence.append({'fold': fold['id'], 'kernel_signature': record['signature'],
                         'kernel_score_sha256': record['score_sha256'], 'deep_score_sha256': drecord['score_sha256'],
                         'fine_score_sha256': baseline['score_sha256'], 'serialized_replay_verified': True})
        print(json.dumps({'stage': 'kernel_selection_fold_verified', 'fold': fold['id']}), flush=True)
        del data, model; gc.collect()
    y, t, n, m = map(np.concatenate, (yparts, tparts, nparts, money)); is_cold, new_pair = np.concatenate(cold), np.concatenate(pair)
    masks = {'sender_cold': is_cold, 'sender_history': ~is_cold, 'new_pair': new_pair, 'existing_pair': ~new_pair,
             'amount_below_2m': m < 2_000_000, 'amount_2m_to_10m': (m >= 2_000_000) & (m < 10_000_000),
             'amount_at_least_10m': m >= 10_000_000}
    results, eligible = {}, []
    cuts = list(map(float, -np.log(plan['novelty_tail_levels'])))
    pooled_scores = {key: np.concatenate(parts) for key, parts in scores.items()}
    pooled_scores['mean'] = (pooled_scores['fine'].astype(np.float64) + pooled_scores['deep']) / 2
    for configuration in plan['supervised_controls']:
        s = pooled_scores[configuration]
        search = gated.search(y, t, s, n, cuts, plan['gate_thresholds'], plan['targets'])
        def evaluate(policy, check=False):
            if policy is None: return None
            flag = gated.flags(s, n, policy); metrics = v3.old.evaluate(y, t, flag)
            joint.verify_counts(y, t, flag, metrics, plan['targets'] if check else None)
            if metrics['confusion']['tp'] != policy['tp'] or metrics['confusion']['fp'] != policy['fp']:
                raise ValueError('Copula policy prefix and direct Boolean counts disagree')
            return {'pooled': metrics, 'folds': {k: v3.old.evaluate(y[a:b], t[a:b], flag[a:b]) for k,(a,b) in offsets.items()},
                    'cohorts': {k: v3.old.evaluate(y[mask], t[mask], flag[mask]) for k,mask in masks.items() if mask.any()}}
        selected, diagnostic = evaluate(search['selected'], True), evaluate(search['diagnostic'])
        results[configuration] = {'search': search, 'selected_evaluation': selected, 'diagnostic': diagnostic}
        if search['selected']: eligible.append({'configuration': configuration, **search['selected']})
        print(json.dumps({'stage': 'kernel_common_policy_checked', 'configuration': configuration,
                          'selected': search['selected'], 'diagnostic': diagnostic['pooled'] if diagnostic else None}), flush=True)
    chosen = min(eligible, key=lambda p: (-p['tp'], p['fp'], p['configuration'])) if eligible else None
    policy = v3.old.precision_policy(y, n, plan['targets']['precision'], plan['targets']['maximum_alert_rate'])
    standalone = v3.old.evaluate(y, t, n >= policy['threshold']) if policy['feasible'] else None
    report = {'stage': 'kernel_pooled_selection_completed', 'plan_sha256': v3.old.digest(PLAN),
              'code_sha256': v3.old.digest(__file__), 'policy_code_sha256': v3.old.digest(gated.__file__),
              'evidence': evidence, 'rows': len(y), 'positives': int(y.sum()), 'configurations': results,
              'selected_policy': chosen, 'measured_research_targets_passed': chosen is not None,
              'normality_ranking_ap': float(average_precision_score(y, n)), 'standalone_policy': policy,
              'standalone_diagnostic': standalone, 'operational_release_ready': False, 'runtime_model_changed': False,
              'evaluation_limit': plan['evaluation_limit'], 'seconds': round(time.monotonic()-started, 3)}
    v3.old.write_json(v3.ROOT / 'reports' / 'bank_kernel_selection.json', report)
    print(json.dumps({'stage': report['stage'], 'selected_policy': chosen}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--fold'); parser.add_argument('--select', action='store_true')
    args = parser.parse_args()
    try:
        with threadpool_limits(limits=8): select() if args.select else run(args.fold)
    except KeyboardInterrupt:
        print(json.dumps({'stage': 'kernel_interrupted', 'fold': args.fold,
                          'note': 'Preserve completed artifacts; incomplete fit restarts from its verified source.'}), flush=True)
        raise SystemExit(130)
