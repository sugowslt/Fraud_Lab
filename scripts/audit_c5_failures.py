"""Read-only error analysis on fit/development/calibration; never read evaluation."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
from calibrate_c5_colab import PROTOCOL, select_threshold, summarize
from colab_data_bundle import sha

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {'card': 'card-00eb163e01214ad9', 'bank': 'bank-f58b8e6c8f50ba93'}


def distribution(values):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return {'rows': len(values), 'missing': int(len(values)-len(finite)),
            'quantiles_0_10_50_90_100': np.quantile(finite, [0, .1, .5, .9, 1]).tolist() if len(finite) else None}


def reach_targets(y, scores, types):
    """Most selective inclusive threshold reaching recall goals; not a release rule."""
    limits = [('overall_80', y == 1, .8)]
    limits += [(f'type_{t}_50', (y == 1) & (types == t), .5) for t in np.unique(types[y == 1])]
    result = {}
    for name, mask, target in limits:
        rank = int(np.ceil(int(mask.sum())*target))
        threshold = float(np.sort(scores[mask])[::-1][rank-1])
        result[name] = summarize(y, scores, types, threshold)
    return result


def tied_scores(y, scores):
    values, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    positives = np.bincount(inverse, weights=y, minlength=len(values)).astype(np.int64)
    order = np.argsort(-counts, kind='stable')[:10]
    return {'unique': len(values), 'rows_in_non_singleton_groups': int(counts[counts > 1].sum()),
            'largest_groups': [{'score': float(values[i]), 'rows': int(counts[i]),
                                'positive': int(positives[i]), 'negative': int(counts[i]-positives[i])} for i in order]}


def feature_collisions(numbers, categories, y):
    # Canonical transformed inputs: normalize signed zeros, include missing masks.
    values = np.array(numbers, dtype=np.float32, copy=True)
    values[values == 0] = 0
    if not np.isfinite(values).all():
        raise ValueError('Transformed input must be finite')
    bytes_per_row = np.concatenate((np.ascontiguousarray(values).view(np.uint8),
                                   np.ascontiguousarray(categories, dtype=np.int64).view(np.uint8)), axis=1)
    packed = bytes_per_row.view(np.dtype((np.void, bytes_per_row.shape[1]))).ravel()
    _, inverse, counts = np.unique(packed, return_inverse=True, return_counts=True)
    pos = np.bincount(inverse, weights=y, minlength=len(counts)).astype(np.int64)
    mixed = (pos > 0) & (pos < counts)
    return {'unique_inputs': len(counts), 'mixed_label_groups': int(mixed.sum()),
            'positive_rows_in_mixed_groups': int(pos[mixed].sum()),
            'negative_rows_in_mixed_groups': int((counts-pos)[mixed].sum())}


def load_split(root, contract, split, receipts):
    if split not in ('fit', 'development', 'calibration'):
        raise ValueError('Evaluation split is forbidden in this audit')
    result = {}
    for key, item in contract['splits'][split]['files'].items():
        path = root/split/item['file']
        if path.stat().st_size != item['bytes']:
            raise ValueError('Array size mismatch')
        # Full label/order integrity; cal features used for model-input collision checks.
        if key in ('y', 'subtype', 'tick') or split == 'calibration':
            if sha(path) != item['sha256']:
                raise ValueError('Array SHA-256 mismatch')
            receipts[str(path.relative_to(ROOT))] = item['sha256']
        result[key] = np.memmap(path, mode='r', dtype=item['dtype'], shape=tuple(item['shape']))
    return result


def feature_group(arrays, mask, pre):
    idx = np.flatnonzero(mask)
    if not len(idx):
        return {'rows': 0}
    x = np.asarray(arrays['x_num'][idx])
    cats = np.asarray(arrays['x_cat'][idx])
    median = np.full(x.shape[1], np.nan)
    has_value = np.isfinite(x).any(axis=0)
    median[has_value] = np.nanmedian(x[:, has_value], axis=0)
    cold = {n: float(np.mean(x[:, i] == 1)) for i, n in enumerate(pre.numerical_names) if n.endswith('_cold')}
    return {'rows': len(idx), 'numerical_missing_rate': float(np.isnan(x).mean()),
            'categorical_unknown_rate': float((cats == 0).mean()),
            'categorical_missing_rate': float((cats == 1).mean()), 'cold_history_rates': cold,
            'numeric_medians': {n: None if not np.isfinite(median[i]) else float(median[i]) for i, n in enumerate(pre.numerical_names)},
            'categorical_counts': {n: {str(int(v)): int(c) for v, c in zip(*np.unique(cats[:, i], return_counts=True))}
                                   for i, n in enumerate(pre.categorical_names)}}


def run(output):
    from tabular_preprocessing import TabularPreprocessor
    output = Path(output)
    if output.exists():
        raise FileExistsError('Use a new audit output file')
    report = {'version': 'fraud-c5-failure-audit-v1', 'new_fits': 0, 'evaluation_labels_used': False,
              'independent_validation': False, 'calibration_reused_for_diagnostics': True,
              'release_ready': False, 'sources_sha256': {}, 'domains': {}}
    caldir = ROOT/'data/work-state/colab-c5-20261016/downloads/calibration-9d39681209a6411f'
    devdir = ROOT/'data/work-state/colab-c4-20261016/downloads/comparison-bd56f5ca3adfc63b'
    for domain, source in SOURCES.items():
        source = ROOT/'data/work-state/colab-c3-20261015/downloads'/source
        contract = json.loads((source/'bundle.json').read_text(encoding='utf-8'))
        pre = TabularPreprocessor.load(source/'preprocessing.json')
        arrays = {s: load_split(ROOT/'data/colab-training-v2-20261015'/domain/'retained', contract, s, report['sources_sha256'])
                  for s in ('fit', 'development', 'calibration')}
        groups, metrics, support = {}, {}, {}
        for split, a in arrays.items():
            support[split] = {'rows': len(a['y']), 'positives': int(a['y'].sum()),
                             'positive_subtypes': {str(int(t)): int(np.sum((a['y'] == 1) & (a['subtype'] == t))) for t in np.unique(a['subtype'][a['y'] == 1])}}
            expected = contract['splits'][split]
            if support[split] != {k: expected[k] for k in support[split]}:
                raise ValueError('Split counts differ from frozen contract')
            for t in np.unique(a['subtype'][a['y'] == 1]):
                groups[f'{split}_type_{t}'] = feature_group(a, (a['y'] == 1) & (a['subtype'] == t), pre)
        for split, path in [('development', devdir/(domain+'-predictions.npz')),
                            ('calibration', caldir/(domain+'-calibration-predictions.npz'))]:
            report['sources_sha256'][str(path.relative_to(ROOT))] = sha(path)
            a = arrays[split]
            with np.load(path, allow_pickle=False) as data:
                np.testing.assert_array_equal(data['y'], a['y']);np.testing.assert_array_equal(data['tick'], a['tick'])
                if 'subtype' in data:
                    np.testing.assert_array_equal(data['subtype'], a['subtype'])
                model_scores = {'tabm': data['tabm'].astype(np.float64), 'catboost': data['catboost']}
                weight = {'card': .6, 'bank': .7}[domain]
                model_scores['mix'] = weight*model_scores['tabm']+(1-weight)*model_scores['catboost']
            metrics[split] = {}
            for model, scores in model_scores.items():
                result = select_threshold(a['y'], scores, a['subtype'], domain)
                diagnostic = result['diagnostic_precision_constrained']
                metrics[split][model] = {'selection': result, 'scores_by_type': {
                    str(int(t)): distribution(scores[(a['y'] == 1) & (a['subtype'] == t)]) for t in np.unique(a['subtype'][a['y'] == 1])},
                    'normal_scores': distribution(scores[a['y'] == 0]),
                    'reach_recall_goals': reach_targets(a['y'], scores, a['subtype']), 'ties': tied_scores(a['y'], scores)}
                if split == 'calibration' and model == 'tabm' and diagnostic:
                    alert = scores >= diagnostic['threshold']
                    for name, mask in [('false_positive', alert & (a['y'] == 0)), ('missed_positive', ~alert & (a['y'] == 1))]:
                        groups[f'calibration_{name}'] = feature_group(a, mask, pre)
                    for t in np.unique(a['subtype'][a['y'] == 1]):
                        for name, decision in [('detected', alert), ('missed', ~alert)]:
                            groups[f'calibration_type_{t}_{name}'] = feature_group(a, (a['y'] == 1) & (a['subtype'] == t) & decision, pre)
                    # Local row references only, no account/card identifiers.
                    top = np.argsort(-scores, kind='stable')
                    metrics[split][model]['top_false_positive_rows'] = [{'index': int(i), 'tick': int(a['tick'][i]), 'score': float(scores[i])}
                        for i in top[(a['y'][top] == 0) & alert[top]][:30]]
        a = arrays['calibration'];numbers, cats = pre.transform_encoded(a['x_num'], a['x_cat'])
        collisions = feature_collisions(numbers, cats, a['y'])
        report['domains'][domain] = {'support': support, 'metrics': metrics, 'feature_groups': groups,
                                      'calibration_input_collisions': collisions}
        print('FAILURE_AUDIT_DOMAIN', domain, json.dumps({'support': support, 'input_collisions': collisions}), flush=True)
    report['sources_sha256']['scripts/audit_c5_failures.py'] = sha(Path(__file__))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print('FAILURE_AUDIT_SAVED', str(output), sha(output), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser();parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
