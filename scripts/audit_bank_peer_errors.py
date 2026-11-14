"""Past-only score collisions and verified TreeSHAP; never fits or promotes."""
from __future__ import annotations

import gc
import json
import math
import time

import numpy as np
import xgboost as xgb
from threadpoolctl import threadpool_limits

import experiment_bank_peer_context as experiment

v3 = experiment.v3
REPORT = v3.ROOT / 'reports/bank_peer_context_error_audit.json'
GROUPS = {'legacy142': slice(0, 142), 'recipient_history22': slice(142, 164),
          'population_history22': slice(164, 186), 'current_peer8': slice(186, 194)}
FIELDS = ('amount_log', 'time_bucket', 'window_sender_count_log',
          'window_sender_distinct_recipients_log', 'window_recipient_count_log',
          'v3_sender_cold_start', 'v3_hour_surprisal',
          'v4_all_windows_count_log_zscore', 'v5_recipient_all_windows_cold',
          'v5_recipient_all_windows_count_log_zscore',
          'v5_recipient_same_hour_windows_cold', 'v5_peer_same_hour_windows_count_log_zscore',
          'v5_current_sender_count_percentile', 'v5_current_recipient_count_percentile')


def summary(values):
    values = np.asarray(values)
    if not len(values):
        return {'rows': 0}
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite audit summary')
    return {'rows': len(values), 'min': float(values.min()),
            'median': float(np.median(values)), 'max': float(values.max()),
            'mean': float(values.mean())}


class ScoreCurve:
    """All exact score ties stay together; no top-k tie breaking."""
    def __init__(self, labels, scores):
        self.y, self.s = np.asarray(labels), np.asarray(scores)
        if (self.y.ndim != 1 or self.s.shape != self.y.shape or not len(self.y)
                or not np.isin(self.y, [0, 1]).all() or not np.isfinite(self.s).all()
                or not ((self.s >= 0) & (self.s <= 1)).all() or not self.y.sum()):
            raise ValueError('Invalid score collision population')
        self.order = np.argsort(-self.s, kind='stable')
        ranked = self.s[self.order]
        self.ends = np.r_[np.flatnonzero(ranked[:-1] != ranked[1:]), len(ranked) - 1]
        self.thresholds = ranked[self.ends]
        self.alerts = self.ends + 1
        self.tp = np.cumsum(self.y[self.order] == 1)[self.ends]

    def point(self, index):
        alerts, tp = (int(a[index]) for a in (self.alerts, self.tp)) if index >= 0 else (0, 0)
        return {'threshold': float(self.thresholds[index]) if index >= 0 else None,
                'alerts': alerts, 'tp': tp, 'fp': alerts - tp, 'fn': int(self.y.sum()) - tp,
                'precision': tp / alerts if alerts else None, 'recall': tp / int(self.y.sum()),
                'alert_rate': alerts / len(self.y)}

    def at(self, threshold):
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError('Invalid collision threshold')
        return self.point(int(np.searchsorted(-self.thresholds, -threshold, side='right')) - 1)

    def budget(self, maximum_alerts):
        if type(maximum_alerts) is not int or not 0 <= maximum_alerts <= len(self.y):
            raise ValueError('Invalid exact alert-count budget')
        return self.point(int(np.searchsorted(self.alerts, maximum_alerts, side='right')) - 1)

    def coverage(self, cohort, minimum, alert_rate):
        cohort = np.asarray(cohort)
        if (cohort.dtype != bool or cohort.shape != self.y.shape
                or np.any(cohort & (self.y != 1)) or type(minimum) is not int
                or not 1 <= minimum <= int(cohort.sum()) or not 0 < alert_rate <= 1):
            raise ValueError('Invalid positive coverage request')
        hits = np.cumsum(cohort[self.order])[self.ends]
        first = int(np.flatnonzero(hits >= minimum)[0])
        feasible = np.flatnonzero((hits >= minimum) & (self.alerts / len(self.y) <= alert_rate))
        best = None
        if len(feasible):
            precision = self.tp[feasible] / self.alerts[feasible]
            tied = feasible[precision == precision.max()]
            index = int(tied[-1])
            best = {**self.point(index), 'cohort_detected': int(hits[index])}
        return {'cohort_positives': int(cohort.sum()), 'required_detected': minimum,
                'minimum_alert_point': {**self.point(first), 'cohort_detected': int(hits[first])},
                'maximum_precision_with_coverage_and_alert_budget': best}


def check_contributions(values, margins, scores, width):
    values, margins, scores = map(np.asarray, (values, margins, scores))
    if (values.shape != (len(scores), width + 1) or margins.shape != scores.shape
            or not all(np.isfinite(a).all() for a in (values, margins, scores))):
        raise ValueError('Invalid native contribution shape or values')
    error = np.abs(values.sum(axis=1, dtype=np.float64) - margins)
    if not np.allclose(values.sum(axis=1, dtype=np.float64), margins, atol=1e-4, rtol=1e-5):
        raise ValueError('Contributions do not reconstruct raw margin')
    sigmoid = 1. / (1. + np.exp(-margins.astype(np.float64)))
    if not np.allclose(sigmoid, scores, atol=1e-6, rtol=1e-6):
        raise ValueError('Raw margin does not reconstruct saved probability-like score')
    return float(error.max(initial=0))


def native(model, x, saved):
    if not np.array_equal(model.inplace_predict(x), saved):
        raise ValueError('Audit subset native prediction differs from saved output')
    matrix = xgb.DMatrix(x, feature_types=model.feature_types, enable_categorical=True, nthread=8)
    margin = model.predict(matrix, output_margin=True)
    values = model.predict(matrix, pred_contribs=True, approx_contribs=False)
    return values, check_contributions(values, margin, saved, x.shape[1])


def contribution_summary(values, names):
    matrix = values[:, :-1]
    groups = GROUPS if len(names) == 194 else {'legacy142': slice(0, 142)}
    amount = np.array(['amount' in name.lower() for name in names])
    absolute = np.abs(matrix).sum()
    top = np.argsort(-np.abs(matrix).mean(axis=0))[:8]
    return {'rows': len(values), 'mean_bias': float(values[:, -1].mean()),
            'group_signed_margin_mean': {k: float(matrix[:, indices].sum(axis=1).mean()) for k, indices in groups.items()},
            'group_absolute_feature_mean': {k: float(np.abs(matrix[:, indices]).sum(axis=1).mean()) for k, indices in groups.items()},
            'amount_derived_absolute_share': float(np.abs(matrix[:, amount]).sum() / absolute) if absolute else 0.,
            'top_absolute_features': [{'name': names[i], 'mean_absolute': float(np.abs(matrix[:, i]).mean()),
                                       'mean_signed': float(matrix[:, i].mean())} for i in top]}


def split_gain(model, names):
    weights = np.zeros(len(names), dtype=np.float64)
    for feature, value in model.get_score(importance_type='total_gain').items():
        index = int(feature.removeprefix('f'))
        weights[index] = value
    total = weights.sum()
    groups = GROUPS if len(names) == 194 else {'legacy142': slice(0, 142)}
    return {'amount_derived_share': float(sum(v for v, n in zip(weights, names) if 'amount' in n.lower()) / total),
            'group_shares': {key: float(weights[part].sum() / total) for key, part in groups.items()},
            'features_used': int((weights > 0).sum())}


def aggregate_contributions(folds):
    result = {}
    for cohort in ('gained_positive', 'lost_positive', 'cold_missed_positive', 'night_positive'):
        rows = [f['cohorts'][cohort] for f in folds.values() if f['cohorts'][cohort]['rows']]
        count = sum(c['rows'] for c in rows)
        mean = lambda getter: sum(c['rows'] * getter(c) for c in rows) / count
        groups = {name: mean(lambda c: c['new_contributions']['group_signed_margin_mean'][name]) for name in GROUPS}
        new_bias = mean(lambda c: c['new_contributions']['mean_bias'])
        old_bias = mean(lambda c: c['old_contributions']['mean_bias'])
        old_legacy = mean(lambda c: c['old_contributions']['group_signed_margin_mean']['legacy142'])
        result[cohort] = {'rows': count, 'new_group_signed_margin_means': groups,
                         'new_bias_mean': new_bias, 'old_bias_mean': old_bias,
                         'old_legacy_mean': old_legacy,
                         'new_raw_margin_mean': new_bias + sum(groups.values()),
                         'old_raw_margin_mean': old_bias + old_legacy,
                         'new_amount_derived_absolute_share': mean(lambda c: c['new_contributions']['amount_derived_absolute_share']),
                         'old_amount_derived_absolute_share': mean(lambda c: c['old_contributions']['amount_derived_absolute_share'])}
    return result


def main():
    started = time.monotonic()
    plan, parent, control = experiment.specification()
    selection = v3.read(experiment.REPORT)
    verified = v3.read(v3.ROOT / 'reports/bank_peer_context_training_verification.json')
    if (verified['selection_report_sha256'] != v3.old.digest(experiment.REPORT)
            or selection['code_sha256'] != v3.old.digest(experiment.__file__)
            or selection['plan_sha256'] != v3.old.digest(experiment.PLAN)):
        raise ValueError('Verified selection evidence changed')
    meta = experiment.builder.prepare()
    labels, kinds, scores, old_scores, cold_masks = [], [], [], [], []
    fold_reports, evidence = {}, []
    for fold in parent['selection_folds']:
        print(json.dumps({'stage': 'peer_error_input_verification_started', 'fold': fold['id']}), flush=True)
        data, baseline = experiment.dataset(fold, meta, control)
        record = v3.read(experiment.record_path(fold))
        v3.old.verify_resume(experiment.signature(fold, meta, data, plan, baseline), record)
        if record['stage'] != 'completed_peer_context_unit' or record['completed_rounds'] != plan['rounds']:
            raise ValueError('Completed signed194 unit required')
        for unit in (record, baseline):
            for item in ('artifact', 'score'):
                if v3.old.digest(v3.ROOT / unit[item + '_path']) != unit[item + '_sha256']:
                    raise ValueError('Saved audit evidence changed')
        x, y, t = data[3:6]
        score, old = (np.load(v3.ROOT / unit['score_path'], allow_pickle=False) for unit in (record, baseline))
        flag, old_flag = score >= selection['policy']['threshold'], old >= selection['history_control']['policy']['threshold']
        cold = x[:, experiment.FEATURE_NAMES.index('v3_sender_cold_start')] == 1
        cohorts = {'gained_positive': (y == 1) & flag & ~old_flag,
                   'lost_positive': (y == 1) & old_flag & ~flag,
                   'added_false_alert': (y == 0) & flag & ~old_flag,
                   'removed_false_alert': (y == 0) & old_flag & ~flag,
                   'cold_positive': (y == 1) & cold,
                   'cold_missed_positive': (y == 1) & cold & ~flag,
                   'night_positive': (y == 1) & (t == b'7.0')}
        mask = np.logical_or.reduce(list(cohorts.values()))
        indices = np.flatnonzero(mask)
        models = []
        for width, unit in ((194, record), (142, baseline)):
            model = xgb.Booster(); model.load_model(v3.ROOT / unit['artifact_path'])
            model.set_param({'nthread': 8})
            if model.num_features() != width or model.num_boosted_rounds() != plan['rounds']:
                raise ValueError('Unexpected audit model structure')
            models.append(model)
        values, error = native(models[0], x[indices], score[indices])
        old_values, old_error = native(models[1], x[indices, :142], old[indices])
        results = {}
        for name, cohort in cohorts.items():
            if not cohort.any():
                results[name] = {'rows': 0}; continue
            subset = cohort[indices]
            results[name] = {'rows': int(cohort.sum()), 'types': v3.old.type_counts(y[cohort], t[cohort]),
                             'new_score': summary(score[cohort]), 'old_score': summary(old[cohort]),
                             'hour_counts': {str(int(h)): int((cohort & (x[:, 1] == h)).sum()) for h in np.unique(x[cohort, 1])},
                             'features': {f: summary(x[cohort, experiment.FEATURE_NAMES.index(f)]) for f in FIELDS},
                             'new_contributions': contribution_summary(values[subset], experiment.FEATURE_NAMES),
                             'old_contributions': contribution_summary(old_values[subset], experiment.history.FEATURE_NAMES)}
        fold_reports[fold['id']] = {'fit_rows': len(data[1]), 'development_rows': len(y),
                                    'fit_positive_types': v3.old.type_counts(data[1], data[2]), 'cohorts': results,
                                    'new_local_diagnostic': record['diagnostic'], 'old_local_diagnostic': baseline['diagnostic'],
                                    'new_local_threshold': record['policy']['threshold'], 'old_local_threshold': baseline['policy']['threshold'],
                                    'new_common_diagnostic': v3.old.evaluate(y, t, flag),
                                    'old_common_diagnostic': v3.old.evaluate(y, t, old_flag),
                                    'native_replayed_rows': len(indices), 'native_predictions_exact': True,
                                    'maximum_margin_reconstruction_error': error, 'old_maximum_margin_reconstruction_error': old_error,
                                    'new_split_gain': split_gain(models[0], experiment.FEATURE_NAMES),
                                    'old_split_gain': split_gain(models[1], experiment.history.FEATURE_NAMES)}
        labels.append(y); kinds.append(t); scores.append(score); old_scores.append(old); cold_masks.append(cold)
        evidence.append({'fold': fold['id'], 'record_sha256': v3.old.digest(experiment.record_path(fold)),
                         'control_record_sha256': v3.old.digest(experiment.history.record_path(fold)),
                         'target_sha256': record['signature']['base']['target_sha256'],
                         'feature_sha256': record['signature']['base']['feature_sha256']})
        print(json.dumps({'stage': 'peer_error_fold_completed', 'fold': fold['id'], 'native_rows': len(indices),
                          'gained': results['gained_positive']['rows'], 'lost': results['lost_positive']['rows']}), flush=True)
        del data, x, models, values, old_values
        gc.collect()
    y, t, score, old, cold = map(np.concatenate, (labels, kinds, scores, old_scores, cold_masks))
    if len(y) != selection['rows'] or int(y.sum()) != selection['positives']:
        raise ValueError('Pooled original audit population differs')
    curves = {'new194': ScoreCurve(y, score), 'old142': ScoreCurve(y, old)}
    hard = {'night': (y == 1) & (t == b'7.0'), 'cold': (y == 1) & cold}
    collision = {}
    for name, cohort in hard.items():
        collision[name] = {}
        for model, curve in curves.items():
            points = [curve.at(s) for s in curve.s[cohort]]
            item = {'positives': int(cohort.sum()), 'score': summary(curve.s[cohort]),
                    'normal_rows_at_or_above_positive_score': summary([p['fp'] for p in points]),
                    'precision_at_positive_inclusion': summary([p['precision'] for p in points]),
                    'minimum_alerts_at_positive_inclusion': summary([p['alerts'] for p in points])}
            if name == 'night':
                item['required_type_coverage'] = curve.coverage(cohort, math.ceil(cohort.sum() * plan['targets']['each_observed_type_recall']), plan['targets']['maximum_alert_rate'])
            collision[name][model] = item
    budget = selection['history_control']['diagnostic']['alert_count']
    matched = {name: curve.budget(budget) for name, curve in curves.items()}
    result = {'stage': 'peer_error_past_audit_completed', 'code_sha256': v3.old.digest(__file__),
              'selection_sha256': v3.old.digest(experiment.REPORT),
              'verification_sha256': v3.old.digest(v3.ROOT / 'reports/bank_peer_context_training_verification.json'),
              'evidence': evidence, 'rows': len(y), 'positives': int(y.sum()), 'folds': fold_reports,
              'aggregate_contributions': aggregate_contributions(fold_reports),
              'new_common_threshold': selection['policy']['threshold'],
              'old_common_threshold': selection['history_control']['policy']['threshold'],
              'cohort_counts': {name: sum(f['cohorts'][name]['rows'] for f in fold_reports.values()) for name in results},
              'matched_control_alert_budget': budget, 'matched_budget_outcomes': matched,
              'hard_case_score_collisions': collision, 'new_models_fit': 0,
              'runtime_model_changed': False, 'operational_release_ready': False,
              'seconds': round(time.monotonic() - started, 3),
              'contribution_documentation': 'https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.Booster.predict',
              'limits': 'Reused past development labels, not independent performance validation. Grouped native TreeSHAP contributions sum to raw margins, not probabilities or causal effects. Amount-derived attribution overlaps semantic groups and is reported as a separate projection. No retraining ablation, overfitting proof, raw account exports, new policy promotion or2024 selection.'}
    expected_changes = selection['changes_vs_control']
    for key, cohort in (('additional_true_alerts', 'gained_positive'), ('lost_true_alerts', 'lost_positive'),
                        ('additional_false_alerts', 'added_false_alert'), ('removed_false_alerts', 'removed_false_alert')):
        if result['cohort_counts'][cohort] != expected_changes[key]:
            raise ValueError('Disagreement cohorts differ from verified original counts')
    v3.old.write_json(REPORT, result)
    print(json.dumps({'stage': result['stage'], 'cohort_counts': result['cohort_counts'],
                      'matched_budget_outcomes': matched, 'hard_case_score_collisions': collision}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
