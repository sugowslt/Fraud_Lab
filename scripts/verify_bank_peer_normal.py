"""Recount a saved peer-normal fold against original temporal labels; no fit."""
import argparse
import json
import math
import sqlite3

import numpy as np
from sklearn.metrics import average_precision_score

import experiment_bank_peer_normal as experiment

v3 = experiment.v3


def require(condition, message):
    if not condition:
        raise ValueError(message)


def recount(y, kinds, flags, reported):
    require(reported['rows'] == len(y) and reported['positives'] == int(y.sum()), 'Reported population differs')
    positive = y == 1
    counts = {'tp': int((positive & flags).sum()), 'fp': int((~positive & flags).sum()),
              'fn': int((positive & ~flags).sum()), 'tn': int((~positive & ~flags).sum())}
    require(counts == reported['confusion'], 'Reported confusion differs')
    n = int(flags.sum())
    np.testing.assert_allclose([reported['precision'], reported['recall'], reported['alert_rate']],
                               [counts['tp'] / n if n else 0., counts['tp'] / y.sum(), n / len(y)], atol=1e-12, rtol=0)
    require(set(reported['subtypes']) == {t.decode() for t in np.unique(kinds[positive])}, 'Observed types differ')
    for kind, detail in reported['subtypes'].items():
        mask = positive & (kinds == kind.encode())
        require((detail['positives'], detail['detected']) == (int(mask.sum()), int((mask & flags).sum())), 'Subtype counts differ')


def main(configuration, fold_id):
    plan, _, _, _ = experiment.specification()
    unit = next(u for u in plan['folds'] if u['fold']['id'] == fold_id)
    fold = unit['fold']
    path = experiment.record_path(configuration, fold)
    record = v3.read(path)
    require(record['stage'] == 'completed_peer_normal_unit' and record['normal_sample_rate'] == 1., 'Completed full-normal fold required')
    require(record['signature']['protocol_sha256'] == v3.old.digest(experiment.PLAN), 'Protocol signature changed')
    for suffix, expected in record['signature']['dependencies'].items():
        require(v3.old.digest(v3.ROOT / 'scripts' / suffix.lstrip('/')) == expected, 'Signed dependency changed')
    require(record['initial_scores_from_fitted_memory'] and record['serialized_predictions_verified']
            and record['independent_reload_full_predictions_verified'], 'Original and reloaded prediction evidence required')
    require(record['runtime_model_changed'] is False and record['pooled_targets_verified'] is False
            and record['pooled_policy_selected'] is None, 'Local research boundary changed')
    y0, t0 = [np.concatenate([np.load(v3.old.graph.CACHE / f'{name}_{s}.npy', allow_pickle=False)
                             for s in ('fit', 'tune')]) for name in ('y', 'type')]
    prior = np.concatenate([np.load(v3.old.window.CACHE / f'x_{s}.npy', mmap_mode='r')[:, 23]
                            for s in ('fit', 'tune')])
    con = sqlite3.connect(f'file:{v3.old.base.CACHE / "stage.sqlite"}?mode=ro', uri=True)
    try:
        a = con.execute('SELECT COUNT(*) FROM events WHERE event_date<?', (fold['development_start'],)).fetchone()[0]
        b = con.execute('SELECT COUNT(*) FROM events WHERE event_date<=?', (fold['development_end'],)).fetchone()[0]
    finally:
        con.close()
    require(a == unit['fit_rows'] == record['fit_rows'] and b - a == record['development_rows'], 'Original temporal population differs')
    require(int((y0[:a] == 0).sum()) == unit['normal_fit_rows'] == record['normal_fit_rows'], 'Original full-normal training count differs')
    require(v3.array_digest(y0[:a], y0[a:b], t0[:a], t0[a:b]) == unit['target_sha256'], 'Original temporal target signature differs')
    y, kinds = y0[a:b], t0[a:b]
    for item in ('artifact', 'score'):
        require(v3.old.digest(v3.ROOT / record[item + '_path']) == record[item + '_sha256'], 'Saved normal artifact or score changed')
    model = experiment.normal.PeerNormal.load(v3.ROOT / record['artifact_path'])
    require(model.configuration == configuration and model.fit_rows == a, 'Saved normal configuration differs')
    require(model.normal_rows == unit['normal_fit_rows'] == sum(model.partition_counts.values())
            == sum(model.context_counts.values()) == len(model.fallback.reference), 'Saved fitted normal population differs')
    score = np.load(v3.ROOT / record['score_path'], allow_pickle=False)
    require(score.shape == y.shape and np.isfinite(score).all() and (score >= 0).all(), 'Invalid novelty score population')
    np.testing.assert_allclose(average_precision_score(y, score), record['normal_ap'], rtol=0, atol=1e-12)
    cold = (y == 1) & (prior[a:b] == 0)
    night = (y == 1) & (kinds == b'7.0')
    require(int(cold.sum()) == record['hard_cohort_scoring']['cold_positive']['rows'], 'Original cold cohort differs')
    checked = 0
    for name, baseline_fn in (('history142', experiment.peer.history.record_path), ('peer194', experiment.peer.record_path)):
        baseline = v3.read(baseline_fn(fold))
        require(v3.old.digest(v3.ROOT / baseline['score_path']) == baseline['score_sha256'], 'Supervised scores changed')
        supervised = np.load(v3.ROOT / baseline['score_path'], allow_pickle=False)
        comparisons = record['local_comparisons'][name]
        for reported in comparisons['local_outcomes'].values():
            if reported is None:
                continue
            policy = reported['policy']
            flags = np.zeros(len(y), dtype=bool)
            if policy['supervised_threshold'] is not None: flags |= supervised >= policy['supervised_threshold']
            if policy['novelty_threshold'] is not None: flags |= score >= policy['novelty_threshold']
            recount(y, kinds, flags, reported['evaluation'])
            checked += 1
        own = comparisons['control_diagnostic']
        original = supervised >= own['policy']['threshold'] if own['policy']['feasible'] else np.zeros(len(y), dtype=bool)
        recount(y, kinds, original, own['diagnostic'])
    # Recount all declared standalone novelty cuts without a policy-search helper.
    standalone_cuts = [-np.log(t) for t in plan['selection']['novelty_tail_levels']]
    standalone = []
    for cut in standalone_cuts:
        flags = score >= cut
        n, tp = int(flags.sum()), int(((y == 1) & flags).sum())
        standalone.append({'threshold': float(cut), 'tp': tp, 'fp': n - tp,
                           'precision': tp / n if n else None, 'night_detected': int((night & flags).sum())})
    if record['normal_standalone_local']['diagnostic'] is None:
        require(not any(p['precision'] is not None and p['precision'] >= plan['targets']['precision']
                        and (p['tp'] + p['fp']) / len(y) <= plan['targets']['maximum_alert_rate'] for p in standalone), 'Missing feasible standalone diagnostic')
    # Assess the raw novelty ranking independently of the finite policy grid.
    thresholds, inverse = np.unique(score, return_inverse=True)
    cumulative = lambda weights: np.cumsum(np.bincount(inverse, weights=weights, minlength=len(thresholds))[::-1])[::-1]
    alerts, tp, hits = cumulative(np.ones(len(y))), cumulative(y), cumulative(night)
    required = math.ceil(night.sum() * plan['targets']['each_observed_type_recall'])
    eligible = (hits >= required) & (alerts / len(y) <= plan['targets']['maximum_alert_rate'])
    maximum_precision = float(np.max(tp[eligible] / alerts[eligible])) if required and eligible.any() else None
    coverage = np.flatnonzero(hits >= required)
    minimum_alerts = int(alerts[coverage[-1]]) if required and len(coverage) else (0 if not required else None)
    result = {'stage': 'peer_normal_local_counts_verified', 'configuration': configuration, 'fold': fold_id,
              'record_sha256': v3.old.digest(path), 'verification_code_sha256': v3.old.digest(__file__),
              'fit_rows': a, 'normal_fit_rows': int((y0[:a] == 0).sum()), 'development_rows': len(y),
              'development_positives': int(y.sum()), 'cold_positives': int(cold.sum()), 'night_positives': int(night.sum()),
              'direct_union_confusion_checks': checked, 'standalone_declared_cut_counts': standalone,
              'night_raw_novelty_ranking': {'required_detected': required, 'minimum_alerts': minimum_alerts,
                                           'maximum_precision_under_alert_budget': maximum_precision},
              'new_models_fit': 0, 'runtime_model_changed': False, 'pooled_targets_verified': False,
              'limits': 'Original cached targets and saved scores are reused. Does not independently refit or reimplement feature generation; full original-to-reloaded prediction evidence comes from the signed experiment record. One local fold, not independent or pooled validation.'}
    output = v3.ROOT / 'reports' / f'bank_peer_normal_{configuration}_{fold_id}_verification.json'
    v3.old.write_json(output, result)
    print(json.dumps({k: v for k, v in result.items() if k != 'standalone_declared_cut_counts'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--configuration', choices=list(experiment.normal.CONFIGURATIONS), default='peer-normal18')
    parser.add_argument('--fold', required=True, choices=['2022Q1', '2022Q4', '2023Q2', '2023Q4'])
    args = parser.parse_args()
    main(args.configuration, args.fold)
