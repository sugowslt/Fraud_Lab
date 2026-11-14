"""No-fit follow-up: measure effective native depth and later past support."""
import json
import sqlite3

import numpy as np
import xgboost as xgb

import bank_xgb_primary_depth_control as control
import bank_xgb_primary_temporal as primary


def inspect(path):
    model = xgb.Booster()
    model.load_model(path)
    def depth(node):
        return 0 if 'leaf' in node else 1 + max(depth(c) for c in node['children'])
    values = [depth(json.loads(t)) for t in model.get_dump(dump_format='json', with_stats=True)]
    return model, {'rounds': len(values), 'actual_max_depth': max(values),
                   'depth_histogram': {str(d): values.count(d) for d in sorted(set(values))},
                   'tree_dump_sha256': control.tree_hash(model)}


def main():
    if primary.stopped():
        control.emit(stage='stopped_before_depth_identity_audit')
        return
    plan = control.specification()
    inner_record = control.read(control.ROOT / 'reports/bank_xgb_primary_temporal_inner_fit.json')
    final_record = control.read(control.ROOT / 'reports/bank_xgb_primary_temporal_final_fit.json')
    inner6, profile6 = inspect(control.ROOT / plan['reuse']['inner']['artifact_path'])
    inner3, profile3 = inspect(control.ROOT / inner_record['artifact_path'])
    _, full6 = inspect(control.ROOT / plan['reuse']['full']['artifact_path'])
    _, final3 = inspect(control.ROOT / final_record['artifact_path'])
    score_match = {}
    for r in control.PREFIXES:
        deep = np.load(control.CACHE / f'past-{r}-scores.npy', allow_pickle=False)
        shallow = np.load(primary.CACHE / f'inner-validation-{r}-scores.npy', allow_pickle=False)
        if deep.shape != shallow.shape:
            raise ValueError('Past candidate comparison population differs')
        score_match[str(r)] = {'rows': len(deep), 'exact_equal': bool(np.array_equal(deep, shallow)),
                               'different_rows': int((deep != shallow).sum()),
                               'maximum_absolute_difference': float(np.max(np.abs(deep.astype(np.float64) - shallow)))}
    con = sqlite3.connect(f'file:{primary.original.v3.old.base.CACHE / "stage.sqlite"}?mode=ro', uri=True)
    support = {}
    try:
        for name, start, end in (('before20211101', None, '20211101'),
                                 ('2021November', '20211101', '20211201'),
                                 ('before20211201', None, '20211201'),
                                 ('2021December', '20211201', '20220101')):
            where = 'event_date<?' if start is None else 'event_date>=? AND event_date<?'
            parameters = (end,) if start is None else (start, end)
            rows = con.execute('SELECT label,anomaly_type,COUNT(*) FROM events WHERE ' + where +
                               ' GROUP BY label,anomaly_type', parameters).fetchall()
            support[name] = {'rows': sum(r[2] for r in rows),
                             'positives': sum(r[2] for r in rows if r[0] == 1),
                             'positive_types': {r[1]: r[2] for r in rows if r[0] == 1}}
    finally:
        con.close()
    report = {'stage': '27-44_effective_depth_and_later_past_support_measured',
              'plan_sha256': control.digest(control.PLAN), 'code_sha256': control.digest(__file__),
              'past_depth6_configured': profile6, 'past_depth3_configured': profile3,
              'past_trees_with_statistics_exactly_equal': inner6.get_dump(dump_format='json', with_stats=True) == inner3.get_dump(dump_format='json', with_stats=True),
              'past_prefix_predictions': score_match, 'full_depth6_model': full6,
              'full_depth3_200_model': final3, 'later_past_source_support': support,
              'new_models_fit': 0, 'research_fits_total': 61,
              'runtime_model_changed': False, 'operational_release_ready': False,
              'interpretation_limit': 'Actual past model identity and time-split support are measured; no causal claim that rarity alone forced shallow trees, no model score or future outcome is obtained for new splits.'}
    path = control.ROOT / 'reports/bank_xgb_primary_depth_control_identity.json'
    control.write(path, report)
    control.emit(stage=report['stage'], past_trees_exactly_equal=report['past_trees_with_statistics_exactly_equal'],
                 past_prefix_predictions=score_match, later_past_source_support=support, new_models_fit=0)


if __name__ == '__main__':
    main()
