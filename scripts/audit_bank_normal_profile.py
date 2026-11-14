"""Explain normal-tail tradeoffs from verified scores, without refitting or selection."""
import json
import math
import sqlite3
import numpy as np
import experiment_bank_context_v3 as v3
import experiment_bank_normal_profile as experiment


def head_counts(y, kinds, score, threshold):
    alert = score >= threshold
    result = v3.old.evaluate(y, kinds, alert)
    return {'threshold': float(threshold), 'tp': result['confusion']['tp'], 'fp': result['confusion']['fp'],
            'precision': result['precision'], 'recall': result['recall'], 'alert_rate': result['alert_rate'],
            'type_detected': {k: row['detected'] for k, row in result['subtypes'].items()}}


def main():
    plan, parent = experiment.specification()
    selection = v3.read(v3.ROOT / 'reports' / 'bank_normal_profile_selection.json')
    if selection['plan_sha256'] != v3.old.digest(experiment.PLAN):
        raise ValueError('Normal audit selection protocol changed')
    raw_y = np.concatenate([np.load(v3.old.graph.CACHE / f'y_{part}.npy') for part in ('fit', 'tune')])
    raw_t = np.concatenate([np.load(v3.old.graph.CACHE / f'type_{part}.npy') for part in ('fit', 'tune')])
    labels, kinds, novelty, supervised = [], [], [], []
    con = sqlite3.connect(f'file:{v3.old.base.CACHE / "stage.sqlite"}?mode=ro', uri=True)
    for fold in parent['selection_folds']:
        a = con.execute('SELECT COUNT(*) FROM events WHERE event_date<?', (fold['development_start'],)).fetchone()[0]
        b = con.execute('SELECT COUNT(*) FROM events WHERE event_date<=?', (fold['development_end'],)).fetchone()[0]
        record = v3.read(experiment.report_path(fold))
        evidence = next(e for e in selection['evidence'] if e['fold'] == fold['id'])
        if record['signature'] != evidence['signature']:
            raise ValueError('Normal audit population signature changed')
        for field in ('artifact', 'score'):
            if v3.old.digest(v3.ROOT / record[field + '_path']) != evidence[field + '_sha256']:
                raise ValueError('Normal audit artifact changed')
        base = v3.read(experiment.fine.report_path(fold))
        if (base['score_sha256'] != record['signature']['baseline_score_sha256']
                or v3.old.digest(v3.ROOT / base['score_path']) != base['score_sha256']):
            raise ValueError('Normal audit baseline changed')
        n, s = np.load(v3.ROOT / record['score_path']), np.load(v3.ROOT / base['score_path'])
        if n.shape != (b-a,) or s.shape != n.shape or not np.isfinite(n).all() or not np.isfinite(s).all():
            raise ValueError('Normal audit score population differs')
        labels.append(raw_y[a:b]); kinds.append(raw_t[a:b]); novelty.append(n); supervised.append(s)
    con.close()
    y, t, n, s = map(np.concatenate, (labels, kinds, novelty, supervised))
    if len(y) != selection['rows'] or int(y.sum()) != selection['positives']:
        raise ValueError('Normal audit target population differs')
    # Even perfect recall cannot afford more FP than all positives*(1-P)/P.
    maximum_fp = math.floor(int(y.sum()) * (1 - plan['targets']['precision']) / plan['targets']['precision'] + 1e-10)
    thresholds = []
    for tail in plan['novelty_tail_levels']:
        entry = head_counts(y, t, n, -math.log(tail))
        entry.update(tail_level=tail, fp_already_exceeds_absolute_precision_budget=entry['fp'] > maximum_fp)
        thresholds.append(entry)
    half_recall = {}
    for kind in np.unique(t[y == 1]):
        mask = (y == 1) & (t == kind)
        needed = math.ceil(mask.sum() * plan['targets']['each_observed_type_recall'])
        half_recall[kind.decode('ascii')] = {
            'positives': int(mask.sum()), 'needed_type_detections': needed,
            'novelty_alone': head_counts(y, t, n, np.sort(n[mask])[::-1][needed-1]),
            'supervised_alone': head_counts(y, t, s, np.sort(s[mask])[::-1][needed-1])}
    report = {'stage': 'normal_profile_tradeoff_audit_completed', 'plan_sha256': v3.old.digest(experiment.PLAN),
              'selection_sha256': v3.old.digest(v3.ROOT / 'reports' / 'bank_normal_profile_selection.json'),
              'audit_code_sha256': v3.old.digest(__file__), 'rows': len(y), 'positives': int(y.sum()),
              'absolute_maximum_fp_at_target_precision_even_if_all_positives_detected': maximum_fp,
              'novelty_grid': thresholds, 'single_head_type_half_recall': half_recall,
              'note': 'Single-head tradeoffs are diagnostics, not proof that every other model or OR threshold is impossible.',
              'runtime_model_changed': False, 'operational_release_ready': False}
    v3.old.write_json(v3.ROOT / 'reports' / 'bank_normal_profile_error_audit.json', report)
    print(json.dumps({'stage': report['stage'], 'absolute_maximum_fp': maximum_fp,
                      'type7': half_recall.get('7.0'),
                      'grid_exceeding_budget': sum(e['fp_already_exceeds_absolute_precision_budget'] for e in thresholds)}), flush=True)


if __name__ == '__main__': main()
