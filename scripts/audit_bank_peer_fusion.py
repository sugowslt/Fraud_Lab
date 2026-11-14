"""Exact cohort support bound for AND rectangles; no training or promotion."""
import json
import math
import sqlite3

import numpy as np

import audit_bank_peer_normal_pair as paired

experiment = paired.experiment
v3 = experiment.v3
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_support.json'


def rectangle_bound(labels, cohort, supervised, novelty, fp_budget):
    """Maximize cohort coverage for all inclusive two-score AND thresholds.

    Any nonempty cohort rectangle can be tightened to the minimum score of
    its covered cohort on each axis, retaining coverage and removing alerts.
    Thus cohort coordinate pairs suffice for an exact maximum, without a
    full score Cartesian grid. This is label-guided support, not a policy.
    """
    y, c, s, n = map(np.asarray, (labels, cohort, supervised, novelty))
    if (y.ndim != 1 or not len(y) or c.shape != y.shape or c.dtype != bool
            or not np.isin(y, [0, 1]).all() or np.any(c & (y != 1))
            or any(a.shape != y.shape or a.dtype.kind not in 'iuf'
                   or not np.isfinite(a).all() or np.any(a < 0) for a in (s, n))
            or type(fp_budget) is not int or fp_budget < 0):
        raise ValueError('Invalid AND cohort support inputs')
    best, checked = None, 0
    cuts = np.unique(s[c])
    for nc in np.unique(n[c]):
        negatives = np.sort(s[(y == 0) & (n >= nc)])
        false = len(negatives) - np.searchsorted(negatives, cuts, side='left')
        hits = ((s[c, None] >= cuts) & (n[c, None] >= nc)).sum(axis=0)
        checked += len(cuts)
        for index in np.flatnonzero(false <= fp_budget):
            candidate = {'supervised_threshold': float(cuts[index]),
                         'novelty_threshold': float(nc),
                         'cohort_detected': int(hits[index]), 'fp': int(false[index])}
            if (best is None or (-candidate['cohort_detected'], candidate['fp'])
                    < (-best['cohort_detected'], best['fp'])):
                best = candidate
    return {'maximum_cohort_detected': best['cohort_detected'] if best else 0,
            'coordinate_rectangles_checked': checked, 'diagnostic_rectangle': best}


def main():
    plan, _, _, _ = experiment.specification()
    pair_path = paired.OUTPUT
    pair = v3.read(pair_path)
    if (pair['code_sha256'] != v3.old.digest(paired.__file__)
            or pair['protocol_sha256'] != v3.old.digest(experiment.PLAN)
            or pair['supervised_selection_sha256'] != v3.old.digest(experiment.peer.REPORT)):
        raise ValueError('Frozen paired evidence changed')
    unit = plan['folds'][0]
    y, t = [np.concatenate([np.load(v3.old.graph.CACHE / f'{name}_{split}.npy', allow_pickle=False)
                           for split in ('fit', 'tune')]) for name in ('y', 'type')]
    con = sqlite3.connect(f'file:{v3.old.base.CACHE / "stage.sqlite"}?mode=ro', uri=True)
    try:
        a, b = [con.execute(f'SELECT COUNT(*) FROM events WHERE event_date{op}?', (date,)).fetchone()[0]
                for op, date in (('<', unit['fold']['development_start']), ('<=', unit['fold']['development_end']))]
        if v3.array_digest(y[:a], y[a:b], t[:a], t[a:b]) != unit['target_sha256']:
            raise ValueError('Original first-fold temporal labels changed')
        months = con.execute("SELECT substr(event_date,1,6),COUNT(*),SUM(label) FROM events "
                             "WHERE event_date<'20220101' GROUP BY substr(event_date,1,6)").fetchall()
        early_types = con.execute("SELECT anomaly_type,COUNT(*) FROM events WHERE event_date<'20220101' "
                                  "AND label=1 GROUP BY anomaly_type").fetchall()
        if sum(row[1] for row in months) != a or sum(row[2] for row in months) != int(y[:a].sum()):
            raise ValueError('Original month counts and cached targets differ')
        blocks = []
        for start, end in (('20211001', '20211231'), ('20220101', '20220930'),
                           ('20221001', '20230331'), ('20230401', '20230930')):
            rows = con.execute('SELECT COUNT(*),SUM(label) FROM events WHERE event_date>=? AND event_date<=?',
                               (start, end)).fetchone()
            fit = con.execute('SELECT COUNT(*),SUM(label) FROM events WHERE event_date<?', (start,)).fetchone()
            blocks.append({'prediction_start': start, 'prediction_end': end,
                           'base_fit_rows': fit[0], 'base_fit_positives': fit[1],
                           'prediction_rows': rows[0], 'prediction_positives': rows[1]})
    finally:
        con.close()
    labels, kinds = y[a:b], t[a:b]
    cohort = (labels == 1) & (kinds == b'7.0')
    if int(cohort.sum()) != pair['night_positives']:
        raise ValueError('Night cohort differs from paired audit')
    budget = pair['common_or_bound']['maximum_fp_even_with_all_positives_detected']
    required = math.ceil(int(cohort.sum()) * plan['targets']['each_observed_type_recall'])
    scores, evidence = {}, {}
    for name, path, expected in (
        ('history142', experiment.peer.history.record_path(unit['fold']), unit['classifier142_record_sha256']),
        ('peer194', experiment.peer.record_path(unit['fold']), unit['classifier194_record_sha256']),
        *[(config, experiment.record_path(config, unit['fold']), row['record_sha256'])
          for config, row in pair['normal_first_fold'].items()]):
        if v3.old.digest(path) != expected:
            raise ValueError('Frozen score record changed')
        record = v3.read(path)
        for item in ('artifact', 'score'):
            if v3.old.digest(v3.ROOT / record[item + '_path']) != record[item + '_sha256']:
                raise ValueError('Frozen artifact or score changed')
        scores[name] = np.load(v3.ROOT / record['score_path'], allow_pickle=False)
        evidence[name] = {'record_sha256': expected, 'score_sha256': record['score_sha256']}
    bounds = {}
    for supervised in ('history142', 'peer194'):
        for normal in experiment.normal.CONFIGURATIONS:
            s, n = scores[supervised], scores[normal]
            result = rectangle_bound(labels, cohort, s, n, budget)
            diagnostic = result['diagnostic_rectangle']
            if diagnostic:
                flags = (s >= diagnostic['supervised_threshold']) & (n >= diagnostic['novelty_threshold'])
                if (int((flags & cohort).sum()) != result['maximum_cohort_detected']
                        or int((flags & (labels == 0)).sum()) != diagnostic['fp']):
                    raise ValueError('Direct AND support counts differ')
                result['direct_first_fold_metrics'] = v3.old.evaluate(labels, kinds, flags)
            base_max = pair['common_or_bound']['branch_upper_sets'][supervised]['night_detected_upper_bound']
            result['baseline_or_one_and_branch_optimistic_night_bound'] = min(
                int(cohort.sum()), base_max + result['maximum_cohort_detected'])
            result['cannot_reach_night_goal_even_before_other_fold_false_alerts'] = (
                result['baseline_or_one_and_branch_optimistic_night_bound'] < required)
            bounds[f'{supervised}+{normal}'] = result
    report = {'stage': 'peer_fusion_support_audit_completed', 'code_sha256': v3.old.digest(__file__),
              'paired_audit_sha256': v3.old.digest(pair_path), 'target_sha256': unit['target_sha256'],
              'first_fold_rows': len(labels), 'first_fold_positives': int(labels.sum()),
              'fp_budget_global_optimistic': budget, 'required_night_detected': required,
              'score_evidence': evidence, 'and_support_bounds': bounds,
              'initial_month_counts': months, 'initial_positive_type_counts': early_types,
              'temporal_prediction_blocks': blocks, 'new_models_fit': 0,
              'runtime_model_changed': False, 'operational_release_ready': False,
              'limits': 'All night labels occur in first fold. Exact AND night bound uses previously viewed synthetic labels and an optimistic global FP cap applied only to first-fold normals. Diagnostic coordinates are not a selected policy or independent evaluation. Initial September has no earlier labels to train an out-of-time predictor; preserve these rows in every later base fit and history, but never fabricate their OOF scores.'}
    v3.old.write_json(OUTPUT, report)
    print(json.dumps({'stage': report['stage'], 'night_bounds': {
        k: {'and': r['maximum_cohort_detected'], 'base_or_and': r['baseline_or_one_and_branch_optimistic_night_bound']}
        for k, r in bounds.items()}, 'temporal_prediction_blocks': blocks}), flush=True)


if __name__ == '__main__':
    main()
