"""No-fit rank/context audit; oracle bounds are never deployable scores."""
import json
import time

import numpy as np
from threadpoolctl import threadpool_limits

import experiment_bank_peer_fusion_relative as relative
import audit_bank_peer_fusion_failure as summaries

v3, baseline = relative.v3, relative.baseline
PRIOR = v3.ROOT / 'data/work-state/stage27-peer-fusion-relative-progress-20261008.json'
PRIOR_SHA256 = '26be7213318469d8e1c034e36a80c046f6c64fc9182d24384104520f1fe43fd4'
REPORT = v3.ROOT / 'reports/bank_peer_fusion_preserving_audit.json'
DELTA = 1.
FIELDS = ('window_sender_count_log', 'window_sender_distinct_recipients_log',
          'window_recipient_count_log', 'v3_sender_cold_start', 'v3_hour_surprisal',
          'v4_all_windows_count_log_zscore', 'v4_same_hour_windows_count_log_zscore',
          'v5_peer_same_hour_windows_count_log_zscore', 'v5_current_sender_count_percentile',
          'v5_current_sender_parties_percentile', 'v5_recipient_all_windows_cold',
          'v5_recipient_all_windows_count_log_zscore')


def bounded_support(labels, cohort, margin, delta, budget, required):
    """Optimistic bound for ANY row correction in [-delta,delta].

    An impossible oracle raises every positive and lowers every negative.
    At the highest cut permitting required positives, its FP is minimal.
    Ties remain inclusive. Passing is only permission to investigate.
    """
    if (labels.ndim != 1 or not len(labels) or cohort.shape != labels.shape or cohort.dtype != bool
            or margin.shape != labels.shape or not np.isfinite(margin).all()
            or not np.isin(labels, [0, 1]).all() or np.any(cohort & (labels != 1))
            or not np.isfinite(delta) or delta < 0 or type(budget) is not int or budget < 0
            or type(required) is not int or not 0 < required <= int(cohort.sum())):
        raise ValueError('Aligned finite bounded-margin diagnostic required')
    normal = np.sort(margin[labels == 0] - delta)
    positive = np.sort(margin[cohort] + delta)
    cuts = np.unique(positive)
    false = len(normal) - np.searchsorted(normal, cuts, side='left')
    hits = len(positive) - np.searchsorted(positive, cuts, side='left')
    eligible = false <= budget
    cut = float(positive[-required])
    return {'correction_absolute_bound': float(delta), 'cohort_positives': len(positive),
            'required_detected': required, 'optimistic_fp_budget': budget,
            'oracle_maximum_cohort_detected': int(hits[eligible].max()) if eligible.any() else 0,
            'oracle_minimum_fp_for_required': int(len(normal) - np.searchsorted(normal, cut, side='left')),
            'oracle_margin_cut_diagnostic_only': cut,
            'oracle_can_support_required': bool(eligible.any() and hits[eligible].max() >= required),
            'unavailable_true_labels_used_only_for_optimistic_bound': True,
            'learnable_correction_or_policy_proven': False}


def flags(scores, result):
    policy = result['policy']
    return scores >= policy['threshold'] if policy['feasible'] else np.zeros(len(scores), dtype=bool)


def exchanges(labels, kinds, old, new):
    if (labels.ndim != 1 or kinds.shape != labels.shape or old.shape != labels.shape
            or new.shape != labels.shape or old.dtype != bool or new.dtype != bool
            or not np.isin(labels, [0, 1]).all()):
        raise ValueError('Aligned binary detection exchange required')
    masks = {'lost_positive': (labels == 1) & old & ~new,
             'recovered_positive': (labels == 1) & ~old & new,
             'retained_positive': (labels == 1) & old & new,
             'new_false_positive': (labels == 0) & ~old & new,
             'removed_false_positive': (labels == 0) & old & ~new}
    return {name: {'rows': int(mask.sum()),
                   'positive_types': {kind.decode(): int((mask & (kinds == kind)).sum())
                                      for kind in np.unique(kinds[labels == 1])}}
            for name, mask in masks.items()}, masks


def context(matrix, categories, mask, names, category_names):
    if matrix.shape[0] != len(mask) or categories.shape != (len(mask), len(category_names)):
        raise ValueError('Aligned contextual cohort required')
    return {'rows': int(mask.sum()),
            'numeric': {field: summaries.distribution(matrix[mask, names.index(field)]) for field in FIELDS},
            'categories': {name: dict(zip(*[values.tolist() for values in np.unique(categories[mask, i], return_counts=True)], strict=True))
                           for i, name in enumerate(category_names)}}


def load():
    if v3.old.digest(PRIOR) != PRIOR_SHA256:
        raise ValueError('Prior completed relative comparison changed')
    prior = v3.read(PRIOR)
    for name, sha in prior['files_sha256'].items():
        if name not in relative.protocol.prior_design.MUTABLE and v3.old.digest(v3.ROOT / name) != sha:
            raise ValueError(f'Previous immutable evidence changed: {name}')
    plan, nf, af, yf, tf, nd, ad, yd, td, scores, source, processor = relative.load_data()
    record = v3.read(relative.REPORT)
    v3.old.verify_resume(source, record)
    replay_path = relative.REPORT.with_name('bank_peer_fusion_context-mlp32x16-relative_2022Q1_verification.json')
    replay = v3.read(replay_path)
    if (record['stage'] != 'completed_relative_context_mlp_first_fold'
            or replay['record_sha256'] != v3.old.digest(relative.REPORT)
            or not replay['full_scores_exact'] or replay['new_models_fit'] != 0
            or v3.old.digest(relative.SCORES) != record['score_sha256']):
        raise ValueError('Completed signed relative model/score replay required')
    scores[plan['configuration']] = np.load(relative.SCORES, allow_pickle=False)
    if any(values.shape != yd.shape or not np.isfinite(values).all()
           or (values < 0).any() or (values > 1).any() for values in scores.values()):
        raise ValueError('Same finite probability-like comparison scores required')
    names = plan['numeric_names']
    if not set(FIELDS).issubset(names) or names[:2] != ['history142_logit', 'peer_normal18_novelty']:
        raise ValueError('Declared retained context and original score names required')
    parent = v3.read(v3.ROOT / 'reports/bank_peer_fusion_protocol.json')
    support_path = v3.ROOT / 'reports/bank_peer_fusion_support.json'
    support = v3.read(support_path)
    epsilon = parent['meta_features']['supervised_clip_epsilon']
    p = np.clip(scores['history142'].astype(np.float64), epsilon, 1 - epsilon)
    if (not np.array_equal(np.log(p) - np.log1p(-p), nd[:, 0])
            or v3.old.digest(support_path) != plan['support_audit_sha256']
            or len(yd) != support['first_fold_rows'] or int(yd.sum()) != support['first_fold_positives']
            or any(unit['fold']['observed_type7_positives'] for unit in parent['development_folds'][1:])):
        raise ValueError('Original clipped score anchor or support population differs')
    signature = {'prior_state_sha256': PRIOR_SHA256, 'audit_code_sha256': v3.old.digest(__file__),
                 'input_signature': source, 'relative_record_sha256': v3.old.digest(relative.REPORT),
                 'relative_replay_sha256': v3.old.digest(replay_path),
                 'support_report_sha256': v3.old.digest(support_path),
                 'retained_features_sha256': v3.array_digest(nf, nd),
                 'score_arrays_sha256': {name: v3.array_digest(values) for name, values in scores.items()},
                 'future_statistics_used_for_training': False}
    return plan, nf, af, yf, tf, nd, ad, yd, td, scores, record, support, signature


def run():
    if baseline.experiment.stopped():
        return
    if REPORT.exists():
        raise ValueError('Preserve completed preserving audit; use verifier')
    started = time.monotonic()
    plan, nf, af, yf, tf, nd, ad, yd, td, scores, record, support, signature = load()
    results = {name: baseline.experiment.peer.history.diagnostic(yd, td, value, plan['targets'])
               for name, value in scores.items()}
    for name, result in results.items():
        expected = record if name == plan['configuration'] else record['controls'][name]
        if any(result[key] != expected[key] for key in result):
            raise ValueError('Stored same-fold metrics differ')
    anchor = flags(scores['history142'], results['history142'])
    comparisons = {}
    for name, values in scores.items():
        if name == 'history142':
            continue
        counts, masks = exchanges(yd, td, anchor, flags(values, results[name]))
        normal = np.sort(values[yd == 0])
        comparisons[name] = {'at_each_candidate_p90_diagnostic_only': counts,
            'context': {label: context(nd, ad, mask, plan['numeric_names'], plan['category_names']) for label, mask in masks.items()},
            'normal_rank_for_lost_positives': summaries.distribution(
                len(normal) - np.searchsorted(normal, values[masks['lost_positive']], side='left'))}
    cohorts = {'past_normal': context(nf, af, yf == 0, plan['numeric_names'], plan['category_names']),
               'development_normal': context(nd, ad, yd == 0, plan['numeric_names'], plan['category_names'])}
    for kind in (b'4.0', b'5.0', b'7.0'):
        cohorts['past_type_' + kind.decode()] = context(nf, af, (yf == 1) & (tf == kind), plan['numeric_names'], plan['category_names'])
        cohorts['development_type_' + kind.decode()] = context(nd, ad, (yd == 1) & (td == kind), plan['numeric_names'], plan['category_names'])
    night = (yd == 1) & (td == b'7.0')
    bounds = {str(delta): bounded_support(yd, night, nd[:, 0], delta,
                 support['fp_budget_global_optimistic'], support['required_night_detected']) for delta in (0., DELTA)}
    output = {'stage': 'preserving_score_context_audit_completed', 'signature': signature,
              'rows': len(yd), 'positives': int(yd.sum()), 'fit_rows': len(yf), 'fit_positives': int(yf.sum()),
              'targets': plan['targets'], 'candidates': results, 'exchanges_from_history142': comparisons,
              'context_by_cohort': cohorts, 'bounded_correction_night_oracles': bounds,
              'reused_and_support': support['and_support_bounds'],
              'planned_correction_absolute_bound': DELTA,
              'protected_rank_margin_gap_strictly_greater_than': 2 * DELTA,
              'small_gap_rank_changes_and_old_alert_losses_still_possible': True,
              'bounded_candidate_investigation_not_ruled_out_by_night_oracle': bounds[str(DELTA)]['oracle_can_support_required'],
              'new_models_fit': 0, 'new_policy_selected': False, 'runtime_model_changed': False,
              'independent_features_regenerated': False, 'independent_fraud_validation': False,
              'seconds': round(time.monotonic() - started, 3),
              'limits': 'Viewed synthetic first fold; oracle uses unavailable true labels to bound possibility only. It is not a trainable correction, candidate performance, common-policy selection or proof of causal failure. Rank guarantee applies to clipped base margins and bounded corrections, not every original score pair or alert.'}
    v3.old.write_json(REPORT, output)
    print(json.dumps({'stage': output['stage'], 'seconds': output['seconds'], 'new_models_fit': 0,
                      'night_oracles': bounds, 'report_sha256': v3.old.digest(REPORT)}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
