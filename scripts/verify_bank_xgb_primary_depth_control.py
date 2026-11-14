"""Independent source, past selection, native prefix and alert verification; no fit."""
import json
import time

import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import bank_xgb_primary_depth_control as control
import bank_xgb_primary_temporal as primary
import verify_bank_xgb_primary_temporal as original_verifier
from select_bank_mechanism_policy import array_digest


def independent_goal_search(y, kinds, scores, targets):
    order = np.argsort(-scores, kind='stable')
    ranked = scores[order]
    ends = np.r_[np.flatnonzero(ranked[:-1] != ranked[1:]), len(y) - 1]
    count = ends + 1
    positive = y == 1
    tp = np.cumsum(positive[order])[ends]
    fp = count - tp
    valid = ((tp / count >= targets['precision']) & (tp / positive.sum() >= targets['recall'])
             & (count / len(y) <= targets['maximum_alert_rate']))
    for kind in np.unique(kinds[positive]):
        mask = positive & (kinds == kind)
        valid &= np.cumsum(mask[order])[ends] / mask.sum() >= targets['each_observed_type_recall']
    allowed = np.flatnonzero(valid)
    selected = None
    if len(allowed):
        best = min(allowed, key=lambda k: (-int(tp[k]), int(fp[k]), -float(ranked[ends[k]])))
        selected = {'threshold': float(ranked[ends[best]]), 'tp': int(tp[best]), 'fp': int(fp[best])}
    return {'distinct_thresholds_checked': len(ends), 'eligible_thresholds': len(allowed), 'selected': selected}


def independent_exchange(y, baseline, candidate):
    masks = {'lost_tp': (y == 1) & baseline & ~candidate,
             'new_tp': (y == 1) & ~baseline & candidate,
             'removed_fp': (y == 0) & baseline & ~candidate,
             'new_fp': (y == 0) & ~baseline & candidate}
    return {name: int(np.count_nonzero(mask)) for name, mask in masks.items()}


def verify_source_model(model, labels, identity):
    config = json.loads(model.save_config())['learner']
    bias = float(json.loads(config['learner_model_param']['base_score'])[0])
    trees = model.get_dump(dump_format='json', with_stats=True)
    def depth(node):
        return 0 if 'leaf' in node else 1 + max(depth(n) for n in node['children'])
    maximum = max(depth(json.loads(t)) for t in trees)
    if (model.num_features() != 142 or len(trees) != 800 or model.num_boosted_rounds() != 800
            or model.feature_types != identity['feature_types'] or maximum != identity['actual_max_depth']
            or config['objective']['name'] != 'binary:logistic' or config['gradient_booster']['name'] != 'gbtree'
            or maximum > 6 or bias != identity['actual_base_score']
            or not np.isclose(bias, labels.mean(), rtol=2e-6, atol=1e-9)
            or control.tree_hash(model) != identity['tree_dump_sha256']):
        raise ValueError('Independent immutable native source identity differs')
    return trees, config['learner_model_param']['base_score']


def main():
    if primary.stopped():
        control.emit(stage='stopped_before_depth_control_verification')
        return
    start = time.monotonic()
    plan = control.specification()
    report = control.read(control.REPORT)
    selection = control.read(control.SELECTION)
    if (report['plan_sha256'] != control.digest(control.PLAN)
            or report['selection_sha256'] != control.digest(control.SELECTION)
            or selection['plan_sha256'] != control.digest(control.PLAN) or selection['development_rows_used'] != 0
            or report['new_models_fit'] != 0 or report['research_fits_total'] != 61
            or report['runtime_model_changed'] is not False or report['operational_release_ready'] is not False):
        raise ValueError('Research identity/selection/count/readiness differs')
    # This is the input check for the new prefix-reuse contract, not a refit or
    # a repeat invocation of the completed27-43 verification entry point.
    blocks, source = original_verifier.reconstruct(control.read(primary.PLAN))
    inner = xgb.Booster()
    inner.load_model(control.ROOT / plan['reuse']['inner']['artifact_path'])
    full = xgb.Booster()
    full.load_model(control.ROOT / plan['reuse']['full']['artifact_path'])
    verify_source_model(inner, blocks['inner-fit'][1], plan['reuse']['inner']['native_identity'])
    full_trees, full_bias = verify_source_model(full, blocks['full-fit'][1], plan['reuse']['full']['native_identity'])
    x, y, kinds = blocks['inner-validation']
    if not np.array_equal(inner.inplace_predict(x), np.load(control.ROOT / plan['reuse']['inner']['score_path'], allow_pickle=False)):
        raise ValueError('Original800 warmup native predictions differ')
    ap = {}
    for rounds in control.PREFIXES:
        score = inner.inplace_predict(x, iteration_range=(0, rounds))
        path = control.CACHE / f'past-{rounds}-scores.npy'
        measured = selection['prefixes'][str(rounds)]
        if control.digest(path) != measured['score_sha256'] or not np.array_equal(score, np.load(path, allow_pickle=False)):
            raise ValueError('Independent depth6 past prefix scores differ')
        original_verifier.check_measured(y, kinds, score, measured, plan['targets'], selected=True)
        ap[rounds] = float(average_precision_score(y, score))
    chosen = min(ap, key=lambda k: (-ap[k], k))
    rounds_list = sorted({200, chosen})
    cuts = {str(r): original_verifier.independent_cut(y, inner.inplace_predict(x, iteration_range=(0, r)),
                                                      plan['targets']['precision'], plan['targets']['maximum_alert_rate'])
            for r in rounds_list}
    if (selection['selected_rounds'] != chosen or report['selected_rounds'] != chosen
            or selection['comparison_rounds'] != rounds_list or report['comparison_rounds'] != rounds_list
            or selection['frozen_thresholds'] != cuts or set(report['comparisons']) != set(cuts)):
        raise ValueError('Independent past round/cut selection or deduplication differs')
    x, y, kinds = blocks['development']
    original_scores = full.inplace_predict(x)
    original_record = control.read(primary.REPORT)
    if not np.array_equal(original_scores, np.load(control.ROOT / plan['reuse']['full']['score_path'], allow_pickle=False)):
        raise ValueError('Original800 full-past native prediction differs')
    old_flag = original_verifier.check_measured(y, kinds, original_scores, report['depth6_800_reference'], plan['targets'], selected=True)
    shallow_scores = np.load(control.ROOT / original_record['score_path'], allow_pickle=False)
    if (report['depth3_200_reference'] != original_record['development_p90_diagnostic']
            or report['depth6_800_reference'] != original_record['original142_control']):
        raise ValueError('Recorded prior comparison changed')
    shallow_flag = original_verifier.check_measured(y, kinds, shallow_scores, report['depth3_200_reference'], plan['targets'], selected=True)
    verified = {}
    for rounds in rounds_list:
        if primary.stopped():
            control.emit(stage='stopped_before_depth_control_prefix_verification', rounds=rounds)
            return
        item = report['comparisons'][str(rounds)]
        artifact = item['artifact']
        if control.digest(control.ROOT / artifact['artifact_path']) != artifact['artifact_sha256']:
            raise ValueError('Serialized prefix artifact changed')
        model = xgb.Booster()
        model.load_model(control.ROOT / artifact['artifact_path'])
        if (model.get_dump(dump_format='json', with_stats=True) != full_trees[:rounds]
                or model.num_features() != 142 or model.num_boosted_rounds() != rounds
                or model.feature_types != full.feature_types
                or json.loads(model.save_config())['learner']['learner_model_param']['base_score'] != full_bias
                or control.tree_hash(model) != artifact['tree_dump_sha256']):
            raise ValueError('Independent prefix original trees/order/stats/bias differ')
        fit_score = model.inplace_predict(blocks['full-fit'][0])
        score = model.inplace_predict(x)
        if (not np.array_equal(fit_score, full.inplace_predict(blocks['full-fit'][0], iteration_range=(0, rounds)))
                or not np.array_equal(score, full.inplace_predict(x, iteration_range=(0, rounds)))
                or array_digest(fit_score) != artifact['fit_predictions_sha256']
                or artifact['serialized_all_fit_rows_verified'] != 400340
                or artifact['serialized_all_development_rows_verified'] != 385429
                or artifact['new_models_fit'] != 0 or not artifact['first_original_trees_unchanged']
                or control.digest(control.ROOT / item['score_path']) != item['score_sha256']
                or not np.array_equal(score, np.load(control.ROOT / item['score_path'], allow_pickle=False))):
            raise ValueError('Independent complete fit/development prefix predictions differ')
        if item['frozen_past_cut_evaluation']['policy']['threshold'] != cuts[str(rounds)]:
            raise ValueError('Frozen past cut changed for final full-past model')
        original_verifier.check_measured(y, kinds, score, item['frozen_past_cut_evaluation'], plan['targets'], selected=False)
        flags = original_verifier.check_measured(y, kinds, score, item['development_p90_diagnostic'], plan['targets'], selected=True)
        search = independent_goal_search(y, kinds, score, plan['targets'])
        if (search != item['all_goal_threshold_search']
                or (search['selected'] is not None) != item['research_targets_passed']
                or item['frozen_policy_targets_passed'] != item['frozen_past_cut_evaluation']['all_goals_passed']
                or independent_exchange(y, old_flag, flags) != item['diagnostic_exchange_vs_original800']
                or independent_exchange(y, shallow_flag, flags) != item['diagnostic_exchange_vs_depth3_200']):
            raise ValueError('Independent goals or exchange counts differ')
        for name, feature in (('no_sender_history', 'sender_all_count_log'),
                              ('new_sender_recipient_pair', 'recipient_all_count_log')):
            mask = (y == 1) & (x[:, primary.NAMES.index(feature)] == 0)
            expected = {'positives': int(mask.sum()), 'detected': int((mask & flags).sum())}
            if expected != item['diagnostic_hard_cases'][name]:
                raise ValueError('Independent hard-case counts differ')
        roles = [name for name, r in (('same200_round_depth_control', 200), ('depth6_past_ap_selected', chosen)) if r == rounds]
        if item['roles'] != roles:
            raise ValueError('Predeclared comparison roles differ')
        verified[str(rounds)] = {'goals': search, 'fit_rows': len(fit_score), 'development_rows': len(score),
                                 'first_original_trees_verified': rounds,
                                 'confusion': item['development_p90_diagnostic']['diagnostic']['confusion']}
    result = {'stage': '27-44_depth6_reuse_independently_verified',
              'plan_sha256': control.digest(control.PLAN), 'selection_sha256': control.digest(control.SELECTION),
              'report_sha256': control.digest(control.REPORT), 'code_sha256': control.digest(__file__),
              'source': source, 'selected_rounds': chosen, 'comparison_rounds': rounds_list,
              'verified_comparisons': verified, 'past_prefixes_replayed': list(control.PREFIXES),
              'new_models_fit': 0, 'research_fits_total': 61,
              'runtime_model_changed': False, 'operational_release_ready': False,
              'seconds': round(time.monotonic() - start, 3), 'evaluation_limit': plan['evaluation_limit']}
    control.write(control.VERIFICATION, result)
    control.emit(**{k: v for k, v in result.items() if k != 'source'})


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
