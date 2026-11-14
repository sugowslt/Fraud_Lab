"""One full-past-fit subtype-05 hypothesis; no runtime promotion.

The specialist sees the same strict-hour 36 inputs as the general model. Labels
define its training target and development policy only, never history or input.
"""

import json
import math
import os
import time
from collections import Counter

import numpy as np
import skops.io as sio
from sklearn.ensemble import HistGradientBoostingClassifier

from card_context_features import CardHourHistoryState, HOUR_CONTEXT_FEATURE_NAMES
from card_experiment_diagnostics import metrics_with_intervals
from experiment_card_history import CONTEXT_NAMES, stream_split
from experiment_card_retraining import MODEL_CONFIGS, paths, scores_report, threshold_for_rate
from model_artifact import TRUSTED_TYPES
from train_card_baseline import CATEGORICAL, ROOT


SPECIALIST_RATES = (.0001, .00025, .0005, .001, .002, .005, .01, .02, .03)


def subtype_target(labels, types):
    labels = np.asarray(labels)
    if len(labels) != len(types) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Invalid subtype training supervision")
    return ((labels == 1) & (np.asarray(types) == "05")).astype(np.uint8)


def select_specialist_threshold(labels, types, general_scores, general_threshold, specialist_scores):
    """Only call with held-out 2023Q4 development supervision.

    Maximize subtype-05 detections subject to explicitly bounded extra alerts.
    Scores from the two objectives are not averaged into a fake probability.
    """
    labels = np.asarray(labels)
    general_scores, specialist_scores = np.asarray(general_scores), np.asarray(specialist_scores)
    if any(len(values) != len(labels) for values in (types, general_scores, specialist_scores)):
        raise ValueError("Development arrays must have equal lengths")
    if not np.isfinite(general_scores).all() or not np.isfinite(specialist_scores).all():
        raise ValueError("Development scores must be finite")
    target = subtype_target(labels, types).astype(bool)
    normal = labels == 0
    base = general_scores >= general_threshold
    base_point = metrics_with_intervals(labels, base.astype(float), .5)
    precision_floor = max(.90, base_point['precision'] - .02)
    points = []
    selected, selected_key = None, (int(np.count_nonzero(base & target)), base_point['confusion']['tp'], -base_point['confusion']['fp'])
    for rate in SPECIALIST_RATES:
        threshold = threshold_for_rate(specialist_scores, rate)
        alerts = base | (specialist_scores >= threshold)
        increment = alerts & ~base
        increment_count = int(np.count_nonzero(increment))
        increment_tp = int(np.count_nonzero(increment & (labels == 1)))
        extra_fp = int(np.count_nonzero(increment & normal))
        point = metrics_with_intervals(labels, alerts.astype(float), .5)
        point.update(threshold=threshold, specialist_development_rate=rate,
                     subtype_05_detected=int(np.count_nonzero(alerts & target)),
                     additional_alerts=increment_count, additional_normal_false_alerts=extra_fp,
                     incremental_precision=increment_tp / increment_count if increment_count else None)
        point['eligible'] = bool(point['precision'] >= precision_floor and point['alert_rate'] <= .03
                                 and extra_fp <= .001 * int(np.count_nonzero(normal))
                                 and increment_count > 0 and point['incremental_precision'] >= .5)
        points.append(point)
        key = (point['subtype_05_detected'], point['confusion']['tp'], -point['confusion']['fp'])
        # A specialist must increase subtype detections, not just other types.
        if point['eligible'] and key[0] > int(np.count_nonzero(base & target)) and key > selected_key:
            selected, selected_key = point, key
    return {
        'baseline': base_point, 'baseline_subtype_05_detected': int(np.count_nonzero(base & target)),
        'policy': {'minimum_combined_precision': precision_floor, 'maximum_total_development_alert_rate': .03,
                   'maximum_added_false_alert_rate_among_normal': .001, 'minimum_incremental_precision': .5,
                   'objective': 'Increase subtype05 detection; retain baseline if no eligible improvement.'},
        'candidates': points, 'selected': selected,
    }


def operating_report(labels, types, general_scores, general_threshold, specialist_scores, specialist_threshold):
    labels = np.asarray(labels)
    general = general_scores >= general_threshold
    alerts = general if specialist_threshold is None else general | (specialist_scores >= specialist_threshold)
    point = metrics_with_intervals(labels, alerts.astype(float), .5)
    point['subtypes'] = {
        kind: {'positives': int(np.count_nonzero((labels == 1) & (np.asarray(types) == kind))),
               'detected': int(np.count_nonzero(alerts & (labels == 1) & (np.asarray(types) == kind)))}
        for kind in sorted(set(types) - {'(none)', ''})
    }
    point['additional_alerts_over_general'] = int(np.count_nonzero(alerts & ~general))
    point['additional_normal_false_alerts_over_general'] = int(np.count_nonzero(alerts & ~general & (labels == 0)))
    return point


def main():
    start = time.perf_counter()
    print(json.dumps({'pid': os.getpid(), 'experiment': 'card_specialist05'}), flush=True)
    report_path = ROOT / 'reports' / 'card_specialist_experiment.json'
    base_report_path = ROOT / 'reports' / 'card_history_pooled_hour_experiment.json'
    base_report = json.loads(base_report_path.read_text(encoding='utf-8'))
    base_result = base_report['candidates'][base_report['development_recommendation']]
    base_path = ROOT / base_result['artifact_path']
    unexpected = set(sio.get_untrusted_types(file=base_path)) - set(TRUSTED_TYPES)
    if unexpected:
        raise ValueError(f'Unexpected general-model artifact types: {sorted(unexpected)}')
    base_artifact = sio.load(base_path, trusted=TRUSTED_TYPES)
    names = CONTEXT_NAMES + HOUR_CONTEXT_FEATURE_NAMES
    if tuple(base_artifact['feature_names']) != names:
        raise ValueError('General-model feature contract differs from strict-hour36')
    state = CardHourHistoryState()
    mappings = {name: {} for name in CATEGORICAL}
    fit_files = paths('training', lambda p: p <= (2023, 3)) + paths('validation', lambda p: p <= (2023, 3))
    dev_files = paths('training', lambda p: p == (2023, 4)) + paths('validation', lambda p: p == (2023, 4))
    official_files = paths('validation', lambda p: p[0] == 2024)
    eval_files = official_files + paths('training', lambda p: p[0] == 2024)
    audits = {'fit': {}, 'development': {}, 'evaluation': {}}
    x_fit, y_fit, fit_types, _ = stream_split(fit_files, mappings, state, fit=True, keep_metadata=True, duplicate_audit=audits['fit'])
    x_dev, y_dev, dev_types, _ = stream_split(dev_files, mappings, state, fit=False, keep_metadata=True, duplicate_audit=audits['development'])
    flags = []
    x_eval, y_eval, eval_types, _ = stream_split(eval_files, mappings, state, fit=False, keep_metadata=True,
        duplicate_audit=audits['evaluation'], target_files=set(official_files), target_flags=flags)
    if mappings != base_artifact['mappings']:
        raise ValueError('Fit-only categorical mapping differs from the general model')
    target_fit, target_dev, target_eval = (subtype_target(y, t) for y, t in ((y_fit, fit_types), (y_dev, dev_types), (y_eval, eval_types)))
    if not np.count_nonzero(target_fit):
        raise ValueError('No subtype05 fit examples')
    weight = math.sqrt(float(np.count_nonzero(target_fit == 0)) / float(np.count_nonzero(target_fit)))
    model = HistGradientBoostingClassifier(**MODEL_CONFIGS['expressive'], early_stopping=False, random_state=42,
        categorical_features=[i for i, name in enumerate(names) if name in CATEGORICAL], class_weight={0: 1., 1: weight})
    model.fit(x_fit, target_fit)
    dev_scores = model.predict_proba(x_dev)[:, 1]
    general_dev = base_artifact['model'].predict_proba(x_dev)[:, 1]
    general_threshold = base_result['operating_points'][base_result['development_selected_alert_rate']]['threshold']
    decision = select_specialist_threshold(y_dev, dev_types, general_dev, general_threshold, dev_scores)
    chosen = decision['selected']['threshold'] if decision['selected'] else None
    # Development selection is complete before any 2024 predictions are made.
    eval_scores = model.predict_proba(x_eval)[:, 1]
    general_eval = base_artifact['model'].predict_proba(x_eval)[:, 1]
    official = np.asarray(flags, dtype=bool)
    official_types = [typ for typ, include in zip(eval_types, flags) if include]
    report = {
        'scope': 'One subtype05 cost-sensitive objective hypothesis on strict-hour36 inputs; offline research only.',
        'split': base_report['split'], 'source_partition_pooling': True, 'duplicate_audit': audits,
        'rows': {'fit': len(y_fit), 'development': len(y_dev), 'official_2024': int(np.count_nonzero(official)), 'all_2024': len(y_eval)},
        'fit_subtype_counts': dict(Counter(kind for label, kind in zip(y_fit, fit_types) if label == 1)),
        'feature_names': names, 'general_model_artifact': str(base_path.relative_to(ROOT)),
        'training': {'configuration': MODEL_CONFIGS['expressive'], 'target': 'label1 AND subtype05; all other fit rows are negative',
                     'positive_loss_weight': weight, 'sample_rate': 1., 'supervision_policy': 'Types and labels never enter inputs or raw history.'},
        'specialist_development': scores_report(target_dev, dev_scores),
        'specialist_all_2024': scores_report(target_eval, eval_scores),
        'development_combination': decision,
        'combined_official_2024': operating_report(y_eval[official], official_types, general_eval[official], general_threshold, eval_scores[official], chosen),
        'combined_all_2024': operating_report(y_eval, eval_types, general_eval, general_threshold, eval_scores, chosen),
        'score_interpretation': 'General and subtype05 rank scores remain separate; weighted specialist scores are not calibrated probabilities.',
        'retrospective_warning': '2024 has been repeatedly inspected; this is exploratory retrospective evaluation, not a new blind holdout.',
        'release_ready': False, 'elapsed_seconds': time.perf_counter() - start,
    }
    candidate_dir = ROOT / 'models' / 'card_specialist_candidates'
    candidate_dir.mkdir(parents=True, exist_ok=True)
    candidate_path = candidate_dir / 'strict_hour36_subtype05.skops'
    sio.dump({'model': model, 'mappings': mappings, 'feature_names': names, 'release_ready': False,
              'specialist_threshold': chosen, 'general_threshold': general_threshold}, candidate_path)
    report['specialist_artifact_path'] = str(candidate_path.relative_to(ROOT))
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'completed': True, 'chosen_specialist_threshold': chosen, 'development_ap': report['specialist_development']['average_precision'],
                      'all_2024_ap': report['specialist_all_2024']['average_precision'], 'elapsed_seconds': report['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
