"""Paired normal-score audit and an optimistic common-OR feasibility bound."""
import json
import math
import sqlite3

import numpy as np

import experiment_bank_peer_normal as experiment

v3 = experiment.v3
OUTPUT = v3.ROOT / 'reports/bank_peer_normal_first_pair_audit.json'


def maximal_flags(labels, scores, fp_budget):
    """Largest threshold flag set allowed by a false-alert budget; ties stay whole.

    Excluding the (budget+1)th highest normal score and all its ties is necessary.
    Every inclusive score threshold with FP<=budget is a subset of this set.
    This is an audit upper bound, not a selected operating policy.
    """
    y, s = np.asarray(labels), np.asarray(scores)
    if (y.ndim != 1 or not len(y) or s.shape != y.shape or s.dtype.kind not in 'iuf'
            or not np.isin(y, [0, 1]).all() or not np.isfinite(s).all() or np.any(s < 0)
            or type(fp_budget) is not int or fp_budget < 0):
        raise ValueError('Invalid false-alert upper-bound inputs')
    negatives = s[y == 0]
    if len(negatives) <= fp_budget:
        return np.ones(len(y), dtype=bool), None
    position = len(negatives) - fp_budget - 1
    boundary = float(np.partition(negatives, position)[position])
    return s > boundary, boundary


def main():
    plan, _, _, _ = experiment.specification()
    selection = v3.read(experiment.peer.REPORT)
    previous_verification = v3.read(v3.ROOT / 'reports/bank_peer_context_training_verification.json')
    if previous_verification['selection_report_sha256'] != v3.old.digest(experiment.peer.REPORT):
        raise ValueError('Verified supervised selection evidence changed')
    labels, types = [np.concatenate([np.load(v3.old.graph.CACHE / f'{name}_{split}.npy', allow_pickle=False)
                                    for split in ('fit', 'tune')]) for name in ('y', 'type')]
    yp, tp, scores, sizes, evidence = [], [], {'history142': [], 'peer194': []}, [], []
    con = sqlite3.connect(f'file:{v3.old.base.CACHE / "stage.sqlite"}?mode=ro', uri=True)
    try:
        for unit in plan['folds']:
            fold = unit['fold']
            a = con.execute('SELECT COUNT(*) FROM events WHERE event_date<?', (fold['development_start'],)).fetchone()[0]
            b = con.execute('SELECT COUNT(*) FROM events WHERE event_date<=?', (fold['development_end'],)).fetchone()[0]
            if v3.array_digest(labels[:a], labels[a:b], types[:a], types[a:b]) != unit['target_sha256']:
                raise ValueError('Original temporal target identity differs')
            yp.append(labels[a:b]); tp.append(types[a:b]); sizes.append(b - a)
            for name, fn, key in (('history142', experiment.peer.history.record_path, 'classifier142_record_sha256'),
                                  ('peer194', experiment.peer.record_path, 'classifier194_record_sha256')):
                path = fn(fold)
                if v3.old.digest(path) != unit[key]:
                    raise ValueError('Frozen classifier record changed')
                record = v3.read(path)
                for item in ('artifact', 'score'):
                    if v3.old.digest(v3.ROOT / record[item + '_path']) != record[item + '_sha256']:
                        raise ValueError('Frozen classifier artifact or score changed')
                values = np.load(v3.ROOT / record['score_path'], allow_pickle=False)
                if values.shape != (b - a,):
                    raise ValueError('Original classifier score shape differs')
                scores[name].append(values)
            evidence.append({'fold': fold['id'], 'target_sha256': unit['target_sha256']})
    finally:
        con.close()
    y, kinds = np.concatenate(yp), np.concatenate(tp)
    night = (y == 1) & (kinds == b'7.0')
    first = sizes[0]
    if (len(y) != selection['rows'] or int(y.sum()) != selection['positives']
            or int(night.sum()) != 23 or night[first:].any()):
        raise ValueError('Verified pooled population or first-fold-only night cohort differs')
    precision = plan['targets']['precision']
    cap = math.floor(int(y.sum()) * (1 - precision) / precision)
    required = math.ceil(night.sum() * plan['targets']['each_observed_type_recall'])
    flags, bounds, normal_records, source = {}, {}, {}, None
    for name, chunks in scores.items():
        flags[name], boundary = maximal_flags(y, np.concatenate(chunks), cap)
        bounds[name] = {'population': 'full_pooled', 'strict_normal_boundary': boundary,
                        'fp_in_upper_set': int(((y == 0) & flags[name]).sum()),
                        'night_detected_upper_bound': int((night & flags[name]).sum())}
    for configuration in experiment.normal.CONFIGURATIONS:
        path = experiment.record_path(configuration, plan['folds'][0]['fold'])
        record = v3.read(path)
        verification_path = v3.ROOT / 'reports' / f'bank_peer_normal_{configuration}_2022Q1_verification.json'
        verification = v3.read(verification_path)
        if (record['stage'] != 'completed_peer_normal_unit' or record['development_rows'] != first
                or verification['record_sha256'] != v3.old.digest(path)
                or verification['verification_code_sha256'] != v3.old.digest(v3.ROOT / 'scripts/verify_bank_peer_normal.py')):
            raise ValueError('Completed verified paired normal fold required')
        if source is not None and record['signature']['peer_source'] != source:
            raise ValueError('Paired original inputs or targets differ')
        source = record['signature']['peer_source']
        for item in ('artifact', 'score'):
            if v3.old.digest(v3.ROOT / record[item + '_path']) != record[item + '_sha256']:
                raise ValueError('Paired normal artifact or score changed')
        values = np.load(v3.ROOT / record['score_path'], allow_pickle=False)
        flags[configuration], boundary = maximal_flags(y[:first], values, cap)
        bounds[configuration] = {'population': 'first_fold_only_lower_bound_on_pooled_false_alerts',
                                'strict_normal_boundary': boundary,
                                'fp_in_upper_set': int(((y[:first] == 0) & flags[configuration]).sum()),
                                'night_detected_upper_bound': int((night[:first] & flags[configuration]).sum())}
        normal_records[configuration] = {'record_sha256': v3.old.digest(path), 'verification_sha256': v3.old.digest(verification_path),
                                         'normal_ap': record['normal_ap'], 'normal_fit_rows': record['normal_fit_rows'],
                                         'fit_seconds': record['fit_seconds'], 'local_outcomes': record['local_comparisons'],
                                         'night_raw_novelty_ranking': verification['night_raw_novelty_ranking']}
    combined = {}
    for supervised in scores:
        for configuration in normal_records:
            union = flags[supervised][:first] | flags[configuration]
            combined[f'{supervised}+{configuration}'] = int((union & night[:first]).sum())
    result = {'stage': 'paired_normal_first_fold_and_common_or_bound_completed',
              'code_sha256': v3.old.digest(__file__), 'protocol_sha256': v3.old.digest(experiment.PLAN),
              'supervised_selection_sha256': v3.old.digest(experiment.peer.REPORT), 'temporal_evidence': evidence,
              'pooled_rows': len(y), 'pooled_positives': int(y.sum()), 'night_positives': int(night.sum()),
              'normal_first_fold': normal_records,
              'common_or_bound': {'precision_target': precision, 'maximum_fp_even_with_all_positives_detected': cap,
                                  'required_night_detected': required, 'branch_upper_sets': bounds,
                                  'optimistic_union_night_detected': combined,
                                  'every_declared_pair_cannot_reach_night_target': all(n < required for n in combined.values()),
                                  'reason': 'P>=0.9 requires FP<=TP/9<=4951/9. Every OR branch must itself respect the550 FP upper budget. Its night detections are bounded by the largest tie-preserving flag set with this budget. All23 night labels occur in the first fold, whose normal scores are already fixed. Future normal fits in other folds cannot add night labels or increase the4951 TP upper cap.'},
              'new_models_fit': 0, 'runtime_model_changed': False, 'operational_release_ready': False,
              'limits': 'Only these fixed classifier scores, fixed first-fold normal scores and common scalar OR thresholds. Not a bound for AND or learned fusion, per-fold score calibration, other models, independent data or real-world fraud. Normal-only paired AP uses the same previously viewed synthetic development labels.'}
    v3.old.write_json(OUTPUT, result)
    print(json.dumps({'stage': result['stage'], 'normal_ap': {k: r['normal_ap'] for k, r in normal_records.items()},
                      'common_or_bound': result['common_or_bound']}), flush=True)


if __name__ == '__main__':
    main()
