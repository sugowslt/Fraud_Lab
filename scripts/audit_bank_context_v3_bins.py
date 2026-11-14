"""Measure past training quantization before declaring a finer-bin experiment."""
import json
import numpy as np
import xgboost as xgb
from threadpoolctl import threadpool_limits
import experiment_bank_context_v3 as v3


def main():
    meta = v3.prepare()
    fold = v3.read(v3.old.PROTOCOL)['selection_folds'][0]
    xf, yf, tf, xd, yd, td, _, population = v3.dataset(fold, meta)
    types = ['c' if i in (2, 3) else 'q' for i in range(len(v3.FEATURE_NAMES))]
    fields = ('amount_log', 'amount_to_90d_mean', 'window_sender_amount_log',
              'v3_amount_log_zscore', 'v3_hour_surprisal')
    fields = [name for name in fields if name in v3.FEATURE_NAMES]
    results = {}
    for bins in (256, 2048):
        matrix = xgb.QuantileDMatrix(xf, label=yf, max_bin=bins, feature_types=types,
                                    enable_categorical=True, nthread=8)
        ptr, cuts = matrix.get_quantile_cut()
        result = {}
        for name in fields:
            index = v3.FEATURE_NAMES.index(name)
            edges = cuts[ptr[index]:ptr[index + 1]]
            result[name] = {'cut_count': len(edges),
                            'positive_occupied_bins': len(np.unique(np.searchsorted(edges, xf[yf == 1, index], side='right')))}
            if name == 'amount_log':
                result[name]['upper_bounds_above_2m_including_terminal_bound'] = int((edges > np.log1p(2_000_000)).sum())
        results[str(bins)] = result
        del matrix
    # Existing candidate scores on unseen types remain diagnostics, not new labels.
    unseen = {}
    for config in ('hgb-context', 'xgb-weight1', 'xgb-weight3'):
        record = v3.read(v3.ROOT / 'reports' / f"bank_context_v3_{fold['id']}_{config}.json")
        path = v3.ROOT / record['score_path']
        if v3.old.digest(path) != record['score_sha256']:
            raise ValueError('Context score digest changed')
        score = np.load(path)
        mask = (yd == 1) & (td == b'7.0')
        unseen[config] = {'type7_count': int(mask.sum()), 'score_quantiles': np.quantile(score[mask], [0, .5, 1]).tolist(),
                          'diagnostic_threshold': record['precision_policy']['threshold']}
    report = {'stage': 'past_context_quantization_audit_completed', 'fold': fold, 'fit_rows': len(yf),
              'fit_sample_rate': 1.0, 'plan_sha256': v3.old.digest(v3.PLAN),
              'code_sha256': v3.old.digest(__file__), 'feature_sha256': v3.array_digest(xf, xd),
              'quantization': results, 'unseen_type7_diagnostics': unseen,
              'claim': 'Observed bin resolution only; finer bins do not guarantee better discrimination.',
              'runtime_model_changed': False}
    v3.old.write_json(v3.ROOT / 'reports' / 'bank_context_v3_bins_audit.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
