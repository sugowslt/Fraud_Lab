"""27-49: immutable saved-score transfer diagnostics. No fit, prediction or cut adoption."""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np

import bank_xgb_type3_weighted as source
from select_bank_mechanism_policy import array_digest

ROOT, primary = source.ROOT, source.primary
read, write, digest, emit = source.read, source.write, source.digest, source.emit
PRIOR = ROOT/'data/work-state/stage27-xgb-type3-weighted-progress-20261011.json'
DESIGN = ROOT/'data/work-state/stage27-xgb-type3-policy-transfer-audit-next-20261011.md'
PLAN = ROOT/'reports/bank_xgb_policy_transfer_protocol.json'
REPORT = ROOT/'reports/bank_xgb_policy_transfer_audit.json'
CACHE = ROOT/'data/.bank-xgb-policy-transfer-cache'
PAUSE = ROOT/'data/work-state/stage27-xgb-policy-transfer-pause.json'
BLOCKS = ('november-validation', 'december-validation', 'full-fit', 'development')
QUANTILES = (.05, .25, .5, .75, .95)
CATEGORIES = {2: '자금구분', 3: '매체구분'}


def stopped():
    own = read(PAUSE)['stop'] if PAUSE.exists() else False
    if not isinstance(own, bool):
        raise ValueError('Policy transfer pause must be boolean')
    return primary.stopped() or own


def validate(y, kinds, scores=None):
    if y.ndim != 1 or kinds.shape != y.shape or not len(y) or not np.isin(y, [0, 1]).all():
        raise ValueError('Aligned, nonempty binary labels required')
    if scores is not None and (scores.shape != y.shape or not np.isfinite(scores).all()
                               or (scores < 0).any() or (scores > 1).any()):
        raise ValueError('Aligned finite probabilities required')


def partitions(scores, fixed, diagnostic):
    scores = np.asarray(scores)
    if (scores.ndim != 1 or not np.isfinite(scores).all() or (scores < 0).any()
            or (scores > 1).any() or not 0 <= diagnostic <= fixed <= 1):
        raise ValueError('Finite probabilities and ordered frozen cuts required')
    # Every original row gets exactly one code. Ties at either cut are included.
    return np.where(scores >= fixed, 2, np.where(scores >= diagnostic, 1, 0)).astype(np.uint8)


def support(y, kinds):
    return {str(k): int(((y == 1) & (kinds.astype(str) == k)).sum())
            for k in sorted(np.unique(kinds[y == 1]).astype(str))}


def metrics(y, kinds, flag):
    validate(y, kinds)
    if flag.shape != y.shape or flag.dtype != bool:
        raise ValueError('Aligned boolean alerts required')
    pos = y == 1
    tp, fp = int((pos & flag).sum()), int((~pos & flag).sum())
    positives, alerts = int(pos.sum()), int(flag.sum())
    return {'rows': len(y), 'positives': positives, 'alerts': alerts,
            'tp': tp, 'fp': fp, 'fn': positives-tp, 'tn': len(y)-positives-fp,
            'precision': tp/alerts if alerts else None,
            'recall': tp/positives if positives else None, 'alert_rate': alerts/len(y),
            'subtypes': {k: {'positives': n, 'detected': int((pos & flag & (kinds.astype(str) == k)).sum())}
                         for k, n in support(y, kinds).items()}}


def numeric_stats(values):
    values = np.asarray(values, np.float64)
    finite = values[np.isfinite(values)]
    return {'rows': len(values), 'finite': len(finite), 'nan': int(np.isnan(values).sum()),
            'positive_infinity': int(np.isposinf(values).sum()), 'negative_infinity': int(np.isneginf(values).sum()),
            'zero': int((finite == 0).sum()), 'mean': float(finite.mean()) if len(finite) else None,
            'std': float(finite.std(ddof=0)) if len(finite) else None,
            'min': float(finite.min()) if len(finite) else None, 'max': float(finite.max()) if len(finite) else None,
            'quantiles': np.quantile(finite, QUANTILES, method='linear').tolist() if len(finite) else None}


def nominal_stats(values, mapping):
    values = np.asarray(values)
    inverse = {float(code): raw for raw, code in mapping.items()}
    if len(inverse) != len(mapping):
        raise ValueError('Category map must be one-to-one')
    finite = values[np.isfinite(values)]
    if np.isinf(values).any() or any(float(v) not in inverse for v in np.unique(finite)):
        raise ValueError('Undeclared nominal category')
    return {'rows': len(values), 'missing': int(np.isnan(values).sum()),
            'raw_code_counts': {raw: int((finite == code).sum()) for code, raw in sorted(inverse.items())}}


def distribution(x, maps):
    return {str(i): nominal_stats(x[:, i], maps[CATEGORIES[i]]) if i in CATEGORIES else numeric_stats(x[:, i])
            for i in range(x.shape[1])}


def effects(later, earlier):
    result = {}
    for key in later:
        a, b = later[key], earlier[key]
        if 'raw_code_counts' in a:
            total_a, total_b = a['rows']-a['missing'], b['rows']-b['missing']
            raw = sorted(set(a['raw_code_counts']) | set(b['raw_code_counts']))
            delta = {k: a['raw_code_counts'].get(k, 0)/total_a-b['raw_code_counts'].get(k, 0)/total_b
                     for k in raw} if total_a and total_b else None
            result[key] = {'raw_frequency_difference': delta,
                           'total_variation': sum(abs(v) for v in delta.values())/2 if delta is not None else None}
        else:
            scale = math.sqrt((a['std']**2+b['std']**2)/2) if a['finite'] and b['finite'] else None
            delta = a['mean']-b['mean'] if scale is not None else None
            result[key] = {'mean_difference': delta, 'smd': delta/scale if scale else None,
                           'reason': 'defined' if scale else ('empty' if scale is None else 'zero_variance')}
    return result


def ranking_bound(y, scores, precision, budget, recall):
    validate(y, np.zeros(y.shape, dtype='S1'), scores)
    if not 0 < precision <= 1 or not 0 <= budget <= 1 or not 0 <= recall <= 1:
        raise ValueError('Invalid diagnostic targets')
    order = np.argsort(-scores, kind='stable')
    values = scores[order]
    ends = np.r_[np.flatnonzero(values[:-1] != values[1:]), len(y)-1]
    alerts = ends+1
    tp = np.cumsum(y[order], dtype=np.int64)[ends]
    valid = (tp/alerts >= precision) & (alerts/len(y) <= budget)
    maximum = int(tp[valid].max()) if valid.any() else 0
    required = math.ceil(int(y.sum())*recall)
    return {'unique_score_groups': len(ends), 'valid_precision_budget_groups': int(valid.sum()),
            'maximum_tp': maximum, 'maximum_recall': maximum/int(y.sum()) if y.sum() else None,
            'required_tp': required, 'tp_shortfall': max(0, required-maximum)}


def prepare():
    if stopped():
        raise RuntimeError('STOP before policy transfer freeze')
    if PLAN.exists():
        specification()
        emit(stage='completed_policy_transfer_prepare_not_repeated', new_research_fits=0)
        return
    prior, p = read(PRIOR), read(source.PLAN)
    primary.guard(prior['files_sha256'])
    selection, future = read(source.SELECTION), read(source.REPORT)
    groups = read(ROOT/'reports/bank_xgb_weighted_loss_protocol.json')['feature_groups']
    rolling = read(source.rolling.PLAN)
    maps = {block: rolling['preprocessors'][block.split('-')[0]]['raw_category_mappings']
            if block.endswith('-validation') else p['final_preprocessor']['raw_category_mappings'] for block in BLOCKS}
    if any(m != maps['development'] for m in maps.values()):
        raise ValueError('Pooling requires explicitly identical verified categorical vocabularies')
    models = {}
    for w in ('1', '8'):
        model = future['results'][w]
        periods = {}
        for fold in ('november', 'december'):
            path = source.previous.CACHE/f'w1-{fold}-800-scores.npy' if w == '1' else source.CACHE/f'w8-{fold}-scores.npy'
            saved = selection['candidates'][w]['periods'][fold]
            if digest(path) != saved['score_sha256']:
                raise ValueError('Saved past score signature differs')
            periods[fold] = {'score_path': path.relative_to(ROOT).as_posix(), 'score_sha256': saved['score_sha256'],
                             'existing_period_cut': saved['policy']['threshold'], 'reference_metrics': saved['diagnostic'], 'ap': saved['ap']}
        fixed = model['frozen_past_cut_evaluation']['policy']['threshold']
        diagnostic = model['development_p90_diagnostic']['policy']['threshold']
        if not 0 <= diagnostic <= fixed <= 1:
            raise ValueError('Existing future cuts unexpectedly reversed')
        models[w] = {'past': periods, 'artifact': model['artifact'], 'score_path': model['score_path'],
                     'score_sha256': model['score_sha256'], 'fixed_cut': fixed, 'diagnostic_cut': diagnostic,
                     'existing_future_results': {k: model[k] for k in ('frozen_past_cut_evaluation', 'development_p90_diagnostic')}}
    files = dict(prior['files_sha256'])
    for path in (PRIOR, DESIGN, Path(__file__), ROOT/'scripts/verify_bank_xgb_policy_transfer.py', ROOT/'tests/test_bank_xgb_policy_transfer.py'):
        files[path.relative_to(ROOT).as_posix()] = digest(path)
    guard = primary.guard(files)
    CACHE.mkdir(exist_ok=True)
    write(PLAN, {'stage': '27-49_frozen_saved_score_diagnostic', 'files_sha256': files, 'initial_guard': guard,
                 'models': models, 'populations': {b: p['populations'][b] for b in BLOCKS}, 'category_maps': maps,
                 'feature_names': p['feature_names'], 'feature_groups': groups, 'targets': p['targets'],
                 'numeric_contract': {'quantiles': list(QUANTILES), 'method': 'linear', 'std_ddof': 0, 'verification_atol': 1e-12, 'verification_rtol': 1e-12},
                 'partition_contract': {'0': 'score < existing development diagnostic cut', '1': 'diagnostic <= score < fixed past cut', '2': 'score >= fixed past cut'},
                 'history_contract': {'no_history_index': 23, 'new_pair_index': 29, 'comparison': 'exact zero'},
                 'cohorts': ['all', 'positive', 'type1_positive', 'type5_positive', 'no_history_positive', 'new_pair_positive'],
                 'maximum_new_research_fits': 0, 'research_fits_total': 74, 'runtime_model_changed': False,
                 'constraints': ['No training, native replay, SQL reconstruction, SHAP, new cut/weight/round/feature selection or promotion.',
                                 'Use all original rows and existing verified blocks; no row-level month inference.',
                                 'No ordinal statistics on nominal codes2/3; map to verified raw code frequencies.',
                                 'Future labels already seen: diagnostic observed bound, not independent holdout, causal proof or real-fraud generalization.']})
    emit(stage='policy_transfer_protocol_frozen', guarded_files=len(files), new_research_fits=0)


def specification():
    plan = read(PLAN)
    primary.guard(plan['files_sha256'])
    if plan['maximum_new_research_fits'] != 0 or plan['research_fits_total'] != 74 or plan['runtime_model_changed']:
        raise ValueError('No-fit contract changed')
    if stopped():
        raise RuntimeError('STOP before saved-score diagnostic')
    return plan


def load(plan):
    blocks = {}
    for name in BLOCKS:
        x, y, kinds = source.inputs(name)
        validate(y, kinds)
        p = plan['populations'][name]
        if (x.shape != (len(y), 142) or x.dtype != np.float32 or p['rows'] != len(y)
                or p['positives'] != int(y.sum()) or p['positive_types'] != support(y, kinds)
                or array_digest(x) != p['feature_sha256'] or array_digest(y, kinds) != p['target_sha256']):
            raise ValueError(f'Immutable input binding differs: {name}')
        blocks[name] = (x, y, kinds)
    scores = {}
    for w, model in plan['models'].items():
        for block, info in [('development', model), *[(fold+'-validation', item) for fold, item in model['past'].items()]]:
            if digest(ROOT/info['score_path']) != info['score_sha256']:
                raise ValueError('Saved score file changed')
            value = np.load(ROOT/info['score_path'], allow_pickle=False)
            validate(blocks[block][1], blocks[block][2], value)
            scores[w, block] = value
    return blocks, scores


def cohort_masks(x, y, kinds):
    pos = y == 1
    return {'all': np.ones(len(y), bool), 'positive': pos, 'type1_positive': pos & (kinds == b'1.0'),
            'type5_positive': pos & (kinds == b'5.0'), 'no_history_positive': pos & (x[:, 23] == 0),
            'new_pair_positive': pos & (x[:, 29] == 0)}


def audit():
    started = time.perf_counter()
    plan = specification()
    if REPORT.exists():
        result = read(REPORT)
        if result['protocol_sha256'] != digest(PLAN):
            raise ValueError('Preserve completed diagnostic: protocol changed')
        primary.guard(result['artifacts_sha256'])
        emit(stage='completed_policy_transfer_audit_not_repeated', new_research_fits=0)
        return
    blocks, scores = load(plan)
    maps = plan['category_maps']['development']
    pooled = tuple(np.concatenate((blocks['november-validation'][i], blocks['december-validation'][i])) for i in range(3))
    populations = {**blocks, 'pooled-past-validation': pooled}
    distributions, files = {}, {}
    for name, (x, y, kinds) in populations.items():
        if stopped():
            raise RuntimeError('STOP between distribution blocks')
        masks = cohort_masks(x, y, kinds)
        distributions[name] = {key: distribution(x[mask], maps) for key, mask in masks.items()}
        emit(stage='policy_transfer_distribution', block=name, rows=len(y))
    shifts = {cohort: effects(distributions['development'][cohort], distributions['pooled-past-validation'][cohort])
              for cohort in plan['cohorts']}
    x, y, kinds = blocks['development']
    models = {}
    for w, model in plan['models'].items():
        if stopped():
            raise RuntimeError('STOP between model diagnostics')
        score = scores[w, 'development']
        code = partitions(score, model['fixed_cut'], model['diagnostic_cut'])
        path = CACHE/f'w{w}-all-original-partition.npy'
        primary.save_array(path, code)
        files[path.relative_to(ROOT).as_posix()] = digest(path)
        summaries = {}
        for value, name in ((0, 'below_both'), (1, 'between_cuts'), (2, 'above_both')):
            mask = code == value
            summaries[name] = {'rows': int(mask.sum()), 'positives': int(y[mask].sum()), 'negatives': int((y[mask] == 0).sum()),
                               'positive_types': support(y[mask], kinds[mask]),
                               'no_history_positive': int((mask & (y == 1) & (x[:, 23] == 0)).sum()),
                               'new_pair_positive': int((mask & (y == 1) & (x[:, 29] == 0)).sum()),
                               'score_stats': numeric_stats(score[mask])}
        past = {}
        for fold, info in model['past'].items():
            _, py, pk = blocks[fold+'-validation']; ps = scores[w, fold+'-validation']
            past[fold] = {'pooled_fixed_cut': metrics(py, pk, ps >= model['fixed_cut']),
                          'existing_period_cut': metrics(py, pk, ps >= info['existing_period_cut']),
                          'positive_score_stats': numeric_stats(ps[py == 1]), 'normal_score_stats': numeric_stats(ps[py == 0]), 'ap': info['ap']}
        contexts, comparisons = {}, {}
        for cohort, mask in cohort_masks(x, y, kinds).items():
            if cohort == 'all':
                continue
            contexts[cohort] = {}
            for policy, flag in (('fixed', code == 2), ('diagnostic', code >= 1)):
                contexts[cohort][policy] = {}
                for detected, status in ((True, 'detected'), (False, 'missed')):
                    ids = np.flatnonzero(mask & (flag if detected else ~flag)).astype('<i8')
                    path = CACHE/f'w{w}-{cohort}-{policy}-{status}-ids.npy'
                    primary.save_array(path, ids); files[path.relative_to(ROOT).as_posix()] = digest(path)
                    contexts[cohort][policy][status] = {'rows': len(ids), 'index_path': path.relative_to(ROOT).as_posix(),
                                                       'distribution': distribution(x[ids], maps)}
                comparisons[f'{cohort}-{policy}-missed_minus_detected'] = effects(
                    contexts[cohort][policy]['missed']['distribution'], contexts[cohort][policy]['detected']['distribution'])
        ledger = {}
        full_support, future_support = support(blocks['full-fit'][1], blocks['full-fit'][2]), support(y, kinds)
        for kind, count in future_support.items():
            required = math.ceil(count*plan['targets']['each_observed_type_recall'])
            fixed_tp = int(((y == 1) & (kinds == kind.encode()) & (code == 2)).sum())
            diag_tp = int(((y == 1) & (kinds == kind.encode()) & (code >= 1)).sum())
            ledger[kind] = {'past_fit_positives': full_support.get(kind, 0), 'future_positives': count,
                            'required_tp': required, 'fixed_tp': fixed_tp, 'diagnostic_tp': diag_tp,
                            'fixed_shortfall': max(0, required-fixed_tp), 'diagnostic_shortfall': max(0, required-diag_tp),
                            'past_positive_share': full_support.get(kind, 0)/int(blocks['full-fit'][1].sum()),
                            'future_positive_share': count/int(y.sum())}
        models[w] = {'fixed_cut': model['fixed_cut'], 'diagnostic_cut': model['diagnostic_cut'],
                     'partition_path': (CACHE/f'w{w}-all-original-partition.npy').relative_to(ROOT).as_posix(),
                     'partition_dtype': str(code.dtype), 'partition_shape': list(code.shape), 'partitions': summaries,
                     'fixed': metrics(y, kinds, code == 2), 'diagnostic': metrics(y, kinds, code >= 1),
                     'past_periods': past, 'positive_score_stats': numeric_stats(score[y == 1]),
                     'normal_score_stats': numeric_stats(score[y == 0]), 'contexts': contexts, 'context_effects': comparisons,
                     'subtype_support': ledger, 'ranking_bound': ranking_bound(y, score, plan['targets']['precision'],
                         plan['targets']['maximum_alert_rate'], plan['targets']['recall'])}
        emit(stage='policy_transfer_model_complete', model=w, between_cuts=summaries['between_cuts'], bound=models[w]['ranking_bound'])
    primary.guard(files)
    primary.guard(plan['files_sha256'])
    write(REPORT, {'stage': '27-49_saved_score_diagnostic_complete', 'protocol_sha256': digest(PLAN), 'artifacts_sha256': files,
                   'distributions': distributions, 'future_minus_pooled_past': shifts, 'models': models,
                   'new_research_fits': 0, 'research_fits_total': 74, 'new_native_replays': 0, 'runtime_model_changed': False,
                   'goal_met': False, 'operational_release_ready': False, 'seconds': round(time.perf_counter()-started, 3)})
    emit(stage='policy_transfer_audit_complete', seconds=round(time.perf_counter()-started, 3), new_research_fits=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'audit'))
    args = parser.parse_args()
    prepare() if args.action == 'prepare' else audit()
