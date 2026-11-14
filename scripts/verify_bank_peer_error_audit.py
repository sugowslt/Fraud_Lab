"""Recount peer error-audit ranks without its ScoreCurve or native model replay."""
import json
import math
import sqlite3

import numpy as np

import experiment_bank_peer_context as experiment

v3 = experiment.v3
REPORT = v3.ROOT / 'reports/bank_peer_context_error_audit.json'
OUTPUT = v3.ROOT / 'reports/bank_peer_context_error_verification.json'


def counts(y, score, threshold):
    flag = score >= threshold if threshold is not None else np.zeros(len(y), dtype=bool)
    return int(flag.sum()), int(((y == 1) & flag).sum()), int(((y == 0) & flag).sum())


def verify_point(y, score, point):
    alerts, tp, fp = counts(y, score, point['threshold'])
    assert (alerts, tp, fp, int(y.sum()) - tp) == tuple(point[k] for k in ('alerts', 'tp', 'fp', 'fn'))
    actual = [tp / alerts if alerts else 0., tp / y.sum(), alerts / len(y)]
    expected = [point['precision'] or 0., point['recall'], point['alert_rate']]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def main():
    plan, parent, _ = experiment.specification()
    audit = v3.read(REPORT)
    assert audit['stage'] == 'peer_error_past_audit_completed'
    assert audit['code_sha256'] == v3.old.digest(v3.ROOT / 'scripts/audit_bank_peer_errors.py')
    assert audit['selection_sha256'] == v3.old.digest(experiment.REPORT)
    assert audit['verification_sha256'] == v3.old.digest(v3.ROOT / 'reports/bank_peer_context_training_verification.json')
    y0, t0 = [np.concatenate([np.load(v3.old.graph.CACHE / f'{name}_{s}.npy', allow_pickle=False)
                             for s in ('fit', 'tune')]) for name in ('y', 'type')]
    prior = np.concatenate([np.load(v3.old.window.CACHE / f'x_{s}.npy', mmap_mode='r')[:, 23]
                            for s in ('fit', 'tune')])
    con = sqlite3.connect(f'file:{v3.old.base.CACHE / "stage.sqlite"}?mode=ro', uri=True)
    ids, new, old = [], [], []
    try:
        for fold, evidence in zip(parent['selection_folds'], audit['evidence'], strict=True):
            assert fold['development_end'] < '20240101' and fold['id'] == evidence['fold']
            a = con.execute('SELECT COUNT(*) FROM events WHERE event_date<?', (fold['development_start'],)).fetchone()[0]
            b = con.execute('SELECT COUNT(*) FROM events WHERE event_date<=?', (fold['development_end'],)).fetchone()[0]
            assert v3.array_digest(y0[:a], y0[a:b], t0[:a], t0[a:b]) == evidence['target_sha256']
            for fn, key, destination in ((experiment.record_path, 'record_sha256', new),
                                         (experiment.history.record_path, 'control_record_sha256', old)):
                path = fn(fold)
                assert v3.old.digest(path) == evidence[key]
                record = v3.read(path)
                score_path = v3.ROOT / record['score_path']
                assert v3.old.digest(score_path) == record['score_sha256']
                values = np.load(score_path, allow_pickle=False)
                assert values.shape == (b - a,) and np.isfinite(values).all()
                assert np.logical_and(values >= 0, values <= 1).all()
                destination.append(values)
            ids.append(np.arange(a, b))
    finally:
        con.close()
    idx = np.concatenate(ids)
    y, t = y0[idx], t0[idx]
    assert len(idx) == len(np.unique(idx)) == audit['rows'] and int(y.sum()) == audit['positives']
    cases = {'night': (y == 1) & (t == b'7.0'), 'cold': (y == 1) & (prior[idx] == 0)}
    checked, maxima = 0, {}
    for model, score in (('new194', np.concatenate(new)), ('old142', np.concatenate(old))):
        point = audit['matched_budget_outcomes'][model]
        verify_point(y, score, point)
        assert point['alerts'] <= audit['matched_control_alert_budget']
        lower = score[score < point['threshold']]
        if len(lower):
            assert int((score >= lower.max()).sum()) > audit['matched_control_alert_budget']
        for kind, mask in cases.items():
            entry = audit['hard_case_score_collisions'][kind][model]
            assert int(mask.sum()) == entry['positives']
            outcomes = [counts(y, score, float(s)) for s in score[mask]]
            for field, values in (
                ('normal_rows_at_or_above_positive_score', [p[2] for p in outcomes]),
                ('precision_at_positive_inclusion', [p[1] / p[0] for p in outcomes]),
                ('minimum_alerts_at_positive_inclusion', [p[0] for p in outcomes]),
            ):
                expected = entry[field]
                np.testing.assert_allclose([min(values), np.median(values), max(values), np.mean(values)],
                                           [expected[k] for k in ('min', 'median', 'max', 'mean')], rtol=0, atol=1e-12)
            checked += len(outcomes)
        # Ascending distinct-score bin sums are independent of ScoreCurve's descending row-prefix implementation.
        thresholds, inverse = np.unique(score, return_inverse=True)
        reverse_sum = lambda weights: np.cumsum(np.bincount(inverse, weights=weights, minlength=len(thresholds))[::-1])[::-1]
        alerts, tp, night = reverse_sum(np.ones(len(y))), reverse_sum(y), reverse_sum(cases['night'])
        required = math.ceil(cases['night'].sum() * plan['targets']['each_observed_type_recall'])
        feasible = (night >= required) & (alerts / len(y) <= plan['targets']['maximum_alert_rate'])
        best = audit['hard_case_score_collisions']['night'][model]['required_type_coverage']['maximum_precision_with_coverage_and_alert_budget']
        assert feasible.any() and best is not None
        maxima[model] = float(np.max(tp[feasible] / alerts[feasible]))
        np.testing.assert_allclose(maxima[model], best['precision'], rtol=0, atol=1e-12)
        verify_point(y, score, best)
        assert int((cases['night'] & (score >= best['threshold'])).sum()) == best['cohort_detected']
    result = {'stage': 'peer_error_rank_counts_verified', 'audit_sha256': v3.old.digest(REPORT),
              'code_sha256': v3.old.digest(__file__), 'rows': len(y), 'positives': int(y.sum()),
              'direct_hard_case_threshold_checks': checked, 'matched_budgets_verified': True,
              'night_maximum_precision_verified': maxima, 'new_models_fit': 0,
              'runtime_model_changed': False, 'operational_release_ready': False,
              'limits': 'Uses original cached targets and saved model scores. Does not independently reproduce native TreeSHAP, feature generation or training; no new independent evaluation population.'}
    v3.old.write_json(OUTPUT, result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
