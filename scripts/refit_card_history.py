"""Refit frozen strict-hour architecture on every pre-2024 source row.

The existing 2023Q4-selected operating thresholds are never reselected on2024.
This separates honest model selection from the final all-past candidate fit.
"""

import json
import os
import time

import numpy as np
import skops.io as sio
from sklearn.ensemble import HistGradientBoostingClassifier

from card_context_features import CardHourHistoryState, HOUR_CONTEXT_FEATURE_NAMES
from card_experiment_diagnostics import metrics_with_intervals, observed_vector_conflicts, subtype_cohorts
from experiment_card_history import CONTEXT_NAMES, stream_split
from experiment_card_retraining import paths, scores_report
from experiment_card_specialist import operating_report, subtype_target
from train_card_baseline import CATEGORICAL, ROOT


def main():
    started = time.perf_counter()
    print(json.dumps({'pid': os.getpid(), 'experiment': 'card_final_all_past_refit'}), flush=True)
    baseline = json.loads((ROOT / 'reports' / 'card_history_pooled_hour_experiment.json').read_text(encoding='utf-8'))
    selected = baseline['candidates'][baseline['development_recommendation']]
    frozen_configuration = selected['configuration']
    frozen_threshold = selected['operating_points'][selected['development_selected_alert_rate']]['threshold']
    names = CONTEXT_NAMES + HOUR_CONTEXT_FEATURE_NAMES
    if tuple(selected['feature_names']) != names:
        raise ValueError('Frozen selected configuration must use strict-hour36')
    specialist_report_path = ROOT / 'reports' / 'card_specialist_experiment.json'
    if not specialist_report_path.is_file():
        raise ValueError('Complete subtype05 hypothesis before final frozen architecture refit')
    specialist = json.loads(specialist_report_path.read_text(encoding='utf-8'))
    specialist_point = specialist['development_combination']['selected']
    state, mappings = CardHourHistoryState(), {name: {} for name in CATEGORICAL}
    fit_files = paths('training', lambda p: p[0] < 2024) + paths('validation', lambda p: p[0] < 2024)
    official_files = paths('validation', lambda p: p[0] == 2024)
    eval_files = official_files + paths('training', lambda p: p[0] == 2024)
    audits = {'all_past_fit': {}, 'all_2024': {}}
    x_fit, y_fit, fit_types, fit_quarters = stream_split(fit_files, mappings, state, fit=True, keep_metadata=True, duplicate_audit=audits['all_past_fit'])
    flags = []
    x_eval, y_eval, eval_types, _ = stream_split(eval_files, mappings, state, fit=False, keep_metadata=True,
        duplicate_audit=audits['all_2024'], target_files=set(official_files), target_flags=flags)
    official = np.asarray(flags, dtype=bool)
    official_types = [kind for kind, include in zip(eval_types, flags) if include]
    model = HistGradientBoostingClassifier(**frozen_configuration, early_stopping=False, random_state=42,
        categorical_features=[i for i, name in enumerate(names) if name in CATEGORICAL])
    model.fit(x_fit, y_fit)
    scores = model.predict_proba(x_eval)[:, 1]
    specialist_model, specialist_scores, specialist_threshold = None, np.zeros(len(y_eval)), None
    if specialist_point is not None:
        specialist_threshold = specialist_point['threshold']
        specialist_model = HistGradientBoostingClassifier(**specialist['training']['configuration'], early_stopping=False,
            random_state=42, categorical_features=[i for i, name in enumerate(names) if name in CATEGORICAL],
            class_weight={0: 1., 1: specialist['training']['positive_loss_weight']})
        specialist_model.fit(x_fit, subtype_target(y_fit, fit_types))
        specialist_scores = specialist_model.predict_proba(x_eval)[:, 1]
    report = {
        'scope': 'Frozen-architecture final research candidate using100% of pre2024 labels, not independently revalidated development performance.',
        'split': {'fit': 'Both training and validation partitions2021Q1-2023Q4; exact duplicates audited.',
                  'architecture_and_operating_threshold_origin': 'Previously selected solely with held-out2023Q4 before this refit.',
                  'retrospective_evaluation': 'Both2024 partitions completely excluded from fit and all threshold selection; all raw earlier-hour arrivals contribute state.'},
        'rows': {'fit': len(y_fit), 'official_2024': int(np.count_nonzero(official)), 'all_2024': len(y_eval)},
        'fit_includes_former_development_rows': int(sum(quarter == '2023-Q4' for quarter in fit_quarters)),
        'training_sample_rate': 1., 'duplicate_audit': audits, 'feature_names': names,
        'configuration': frozen_configuration, 'general_threshold': frozen_threshold, 'specialist_threshold': specialist_threshold,
        'general_official_2024': scores_report(y_eval[official], scores[official]),
        'general_all_2024': scores_report(y_eval, scores),
        'general_operating_official_2024': metrics_with_intervals(y_eval[official], scores[official], frozen_threshold),
        'general_operating_all_2024': metrics_with_intervals(y_eval, scores, frozen_threshold),
        'combined_official_2024': operating_report(y_eval[official], official_types, scores[official], frozen_threshold, specialist_scores[official], specialist_threshold),
        'combined_all_2024': operating_report(y_eval, eval_types, scores, frozen_threshold, specialist_scores, specialist_threshold),
        'all_2024_subtype_cohorts': subtype_cohorts(x_eval, y_eval, scores, frozen_threshold, eval_types, names, mappings),
        'all_2024_observed_input_conflicts': observed_vector_conflicts(x_eval, y_eval, eval_types),
        'threshold_drift_warning': 'Refitting changes score distributions. Thresholds remain frozen;2024 evidence cannot be used to choose replacement thresholds. A fresh untouched future labeled cohort is needed.',
        'retrospective_warning': 'Multiple prior2024 analyses make these exploratory retrospective estimates, not new blind confirmation.',
        'release_ready': False, 'runtime_warning': 'Durable card/merchant state and training-serving parity absent; no operational promotion.',
        'elapsed_seconds': time.perf_counter() - started,
    }
    candidate_dir = ROOT / 'models' / 'card_final_candidates'
    candidate_dir.mkdir(parents=True, exist_ok=True)
    path = candidate_dir / 'strict_hour36_all_pre2024.skops'
    sio.dump({'model': model, 'mappings': mappings, 'feature_names': names, 'threshold': frozen_threshold, 'release_ready': False}, path)
    report['artifact_path'] = path.relative_to(ROOT).as_posix()
    report['new_model_fits'] = 1
    if specialist_model is not None:
        specialist_path = candidate_dir / 'strict_hour36_subtype05_all_pre2024.skops'
        sio.dump({'model': specialist_model, 'mappings': mappings, 'feature_names': names, 'threshold': specialist_threshold, 'release_ready': False}, specialist_path)
        report['specialist_artifact_path'] = specialist_path.relative_to(ROOT).as_posix()
        report['new_model_fits'] += 1
    (ROOT / 'reports' / 'card_final_refit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'completed': True, 'fit_rows': len(y_fit), 'new_model_fits': report['new_model_fits'],
                      'all_2024_ap': report['general_all_2024']['average_precision'], 'elapsed_seconds': report['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
