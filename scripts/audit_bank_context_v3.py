"""Past development error analysis; no fitting, future rows or account export."""
from __future__ import annotations
import json
import sqlite3
from pathlib import Path
import numpy as np
import experiment_bank_context_v3 as v3


def summary(values):
    return {'count': len(values), 'quantiles': dict(zip(['min', 'p25', 'median', 'p75', 'max'],
            np.quantile(values, [0, .25, .5, .75, 1]).tolist()))} if len(values) else {'count': 0}


def main():
    meta = v3.prepare()
    plan, parent = v3.read(v3.PLAN), v3.read(v3.old.PROTOCOL)
    y = np.concatenate([np.load(v3.old.graph.CACHE / f'y_{n}.npy') for n in ('fit', 'tune')])
    types = np.concatenate([np.load(v3.old.graph.CACHE / f'type_{n}.npy') for n in ('fit', 'tune')])
    extra = np.load(v3.CACHE / 'extra.npy', mmap_mode='r')
    con = sqlite3.connect(f'file:{v3.old.base.CACHE / "stage.sqlite"}?mode=ro', uri=True)
    prior = v3.read(v3.ROOT / 'reports' / 'bank_capacity_policy_selection.json')
    threshold = prior['configurations']['1']['precision_constrained_diagnostic_policy']['threshold']
    records, pools, source_evidence = {}, [], []
    for fold in parent['selection_folds']:
        a = con.execute('SELECT COUNT(*) FROM events WHERE event_date<?', (fold['development_start'],)).fetchone()[0]
        b = con.execute('SELECT COUNT(*) FROM events WHERE event_date<=?', (fold['development_end'],)).fetchone()[0]
        path = v3.ROOT / f"data/.bank-capacity-cache/{fold['id']}-config1/development.npy"
        old_report = v3.read(v3.ROOT / 'reports' / f"bank_capacity_{fold['id']}_config1.json")
        if v3.old.digest(path) != old_report['score_sha256']:
            raise ValueError('Past diagnostic scores changed')
        scores = np.load(path)
        if len(scores) != b-a:
            raise ValueError('Past diagnostic boundary mismatch')
        xf, yf, tf, xd, yd, td, money, population = v3.old.prepare_fold(fold, v3.old.window.prepare(True))
        if not np.array_equal(y[a:b], yd) or not np.array_equal(types[a:b], td):
            raise ValueError('Past diagnostic original source alignment mismatch')
        source_evidence.append(population)
        scores = scores.astype(np.float64)
        cold = (y[a:b] == 1) & (xd[:, 23] == 0)
        positive = y[a:b] == 1
        records[fold['id']] = {'unseen_training_types': population['unseen_positive_types'],
                              'cold_start_positives': int(cold.sum()), 'cold_start_detected': int((cold & (scores >= threshold)).sum()),
                              'cold_start_scores': summary(scores[cold]),
                              'cold_start_types': v3.old.type_counts(y[a:b][cold], types[a:b][cold]),
                              'cold_start_amount': summary(money[cold]),
                              'cold_start_graph_inflow_90d_log': summary(xd[:, 44][cold]),
                              'low_amount_positive_count': int((positive & (money < 2_000_000)).sum()),
                              'missed_pattern_log_amount_std': summary(extra[a:b, 3][positive & (types[a:b] == b'1.0') & (scores < threshold)]),
                              'detected_pattern_log_amount_std': summary(extra[a:b, 3][positive & (types[a:b] == b'1.0') & (scores >= threshold)])}
        pools.append((a, b))
        del xf, yf, tf, xd
    con.close()
    report = {'stage': 'context_v3_past_error_audit_completed', 'plan_sha256': v3.old.digest(v3.PLAN),
              'feature_code_sha256': v3.old.digest(v3.features.__file__), 'cache_sha256': meta['extra_sha256'],
              'rows': sum(b-a for a,b in pools), 'positives': sum(int(y[a:b].sum()) for a,b in pools),
              'old_common_threshold': threshold, 'folds': records, 'original_source_alignment_verified': source_evidence,
              'causal_claim': False, 'limitations': plan['ground_truth_limits'], 'runtime_model_changed': False}
    v3.old.write_json(v3.ROOT / 'reports' / 'bank_context_v3_error_audit.json', report)
    print(json.dumps({k: report[k] for k in ('stage', 'rows', 'positives', 'folds')}), flush=True)


if __name__ == '__main__':
    main()
