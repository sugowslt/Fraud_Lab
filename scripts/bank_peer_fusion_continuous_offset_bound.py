"""Predeclared, label-informed feasibility envelope; never a fitted model/policy."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
LEARNING = ROOT / 'reports/bank_peer_fusion_continuous_offset_learning_protocol.json'
PRIOR = ROOT / 'data/work-state/stage27-standalone-residual-progress-20261010.json'
PRIOR_SHA = 'f1ebe561fa599ce2620b7d6231d80c83e32a624d7dbc7c8271dd0361e2a67d90'
PROTOCOL = ROOT / 'reports/bank_peer_fusion_continuous_offset_bound_protocol.json'
REPORT = ROOT / 'reports/bank_peer_fusion_continuous_offset_bound.json'
SCORES = ROOT / 'data/.bank-peer-fusion-cache/continuous-offset800-optimistic.npy'


def digest(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def stopped():
    value = read(ROOT / 'data/work-state/stage27-stop-training.json')['stop']
    if type(value) is not bool:
        raise ValueError('Boolean STOP required')
    return value


def gamma(rounds):
    u = np.finfo(np.float32).eps / 2
    if type(rounds) is not int or rounds <= 0 or rounds * u >= 1:
        raise ValueError('Positive supported round count required')
    return float(rounds * u / (1 - rounds * u))


def envelope(labels, kinds, raw, b, targets, rounds=800, leaf_limit=.02):
    if (labels.ndim != 1 or raw.dtype != np.float32 or raw.shape != labels.shape
            or kinds.shape != labels.shape or not np.isin(labels, [0, 1]).all()
            or not (labels == 1).any() or not (labels == 0).any()
            or not np.isfinite(raw).all() or not np.isfinite(b)
            or not np.isfinite(leaf_limit) or leaf_limit <= 0
            or any(not 0 < value <= 1 for value in targets.values())):
        raise ValueError('Aligned finite binary population and valid targets required')
    configured = rounds * leaf_limit
    # Include binary32 accumulation and conservative leaf-rounding error.
    magnitude = np.nextafter(configured * (1 + gamma(rounds)) * (1 + np.finfo(np.float32).eps), np.inf)
    center = raw.astype(np.float64) + b
    oracle = expit(center + np.where(labels == 1, magnitude, -magnitude))
    order = np.argsort(-oracle, kind='stable')
    sorted_scores = oracle[order]
    ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(labels) - 1]
    tp = np.cumsum(labels[order], dtype=np.int64)[ends]
    alerts = ends + 1
    fp = alerts - tp
    coverage = ((tp / int(labels.sum()) >= targets['recall'])
                & (alerts / len(labels) <= targets['maximum_alert_rate']))
    per_type = {}
    normal = np.sort(oracle[labels == 0])
    for kind in np.unique(kinds[labels == 1]):
        cohort = (labels == 1) & (kinds == kind)
        required = math.ceil(int(cohort.sum()) * targets['each_observed_type_recall'])
        hits = np.cumsum(cohort[order], dtype=np.int64)[ends]
        coverage &= hits >= required
        cut = float(np.sort(oracle[cohort])[-required])
        name = kind.decode() if isinstance(kind, bytes) else str(kind)
        per_type[name] = {'positives': int(cohort.sum()), 'required': required,
            'minimum_normal_fp': int(len(normal) - np.searchsorted(normal, cut, side='left')),
            'positive_hits_including_all_ties': int((cohort & (oracle >= cut)).sum())}
    eligible = coverage & (tp / alerts >= targets['precision'])
    return {'rows': len(labels), 'positives': int(labels.sum()), 'rounds': rounds,
        'configured_absolute_correction': configured,
        'conservative_numeric_envelope': float(magnitude), 'gamma_float32': gamma(rounds),
        'distinct_thresholds_checked': len(ends), 'eligible_thresholds': int(eligible.sum()),
        'all_goals_excluded_under_this_envelope': not bool(eligible.any()),
        'maximum_precision_with_other_three_goals': float((tp / alerts)[coverage].max()) if coverage.any() else None,
        'per_type_necessary_fp': per_type, 'label_informed_bound_not_model': True,
        'policy_selected': False, 'performance_measured': False}, oracle


def expected():
    if digest(PRIOR) != PRIOR_SHA:
        raise ValueError('Prior completed state changed')
    plan = read(LEARNING)
    if (plan['rounds'] != 800 or plan['old_rounds'] != 50 or plan['tree_feature_count'] != 128
            or plan['fit_performed'] or plan['new_research_fits_planned'] != 1):
        raise ValueError('Original single128/800 declaration required')
    for item in plan['existing_bindings'].values():
        if digest(ROOT / item['path']) != item['sha256']:
            raise ValueError('Frozen input binding changed: ' + item['path'])
    return {'id': 'continuous-offset800-prefit-envelope-v1', 'prior_state_sha256': PRIOR_SHA,
        'learning_sha256': digest(LEARNING), 'code_sha256': digest(__file__),
        'test_sha256': digest(ROOT / 'tests/test_bank_peer_fusion_continuous_offset_bound.py'),
        'rounds': 800, 'leaf_limit': .02, 'frozen_scalar_b': plan['frozen_scalar_b'],
        'targets': plan['targets'], 'existing_bindings': plan['existing_bindings'],
        'rules': ['All development rows; inclusive ties; no policy selection',
                  'Independent label-favourable corrections give a necessary bound, not achievable model performance',
                  'Include binary32 forward-error envelope; skip fit if no threshold meets all four goals'],
        'new_models_fit': 0}


def specification():
    plan = expected()
    if read(PROTOCOL) != plan:
        raise ValueError('Frozen pre-measurement envelope protocol required')
    return plan


def population():
    import experiment_bank_peer_fusion_relative_amount as old
    data = old.source.load_data()
    _, nf, af, yf, tf, nd, ad, yd, td, controls, signature, processor = data
    plan = read(LEARNING)
    if len(yf) != plan['past_oof_rows'] or int(yf.sum()) != plan['past_positive_rows']:
        raise ValueError('Full original past population required')
    if len(yd) != plan['development_rows'] or int(yd.sum()) != plan['development_positive_rows']:
        raise ValueError('Full original development population required')
    scalar = read(ROOT / plan['existing_bindings']['scalar']['path'])
    if scalar['b'] != plan['frozen_scalar_b']:
        raise ValueError('Original scalar changed')
    return yd, td, nd[:, 0].astype(np.float32), scalar['b'], signature


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('declare', 'measure', 'verify'))
    action = parser.parse_args().action
    if stopped():
        raise InterruptedError('STOP active before envelope action')
    if action == 'declare':
        plan = expected()
        if PROTOCOL.exists() and read(PROTOCOL) != plan:
            raise ValueError('Preserve existing frozen envelope protocol')
        if not PROTOCOL.exists():
            write(PROTOCOL, plan)
        print(json.dumps({'declared': True, 'new_models_fit': 0}))
        return
    plan = specification()
    if action == 'measure' and REPORT.exists():
        saved = read(REPORT)
        if saved['protocol_sha256'] != digest(PROTOCOL) or digest(SCORES) != saved['oracle_sha256']:
            raise ValueError('Completed envelope binding changed')
        print(json.dumps({'completed_bound_not_repeated': True, 'eligible_thresholds': saved['result']['eligible_thresholds']}))
        return
    start = time.monotonic()
    y, kinds, raw, b, source = population()
    result, oracle = envelope(y, kinds, raw, b, plan['targets'])
    if stopped():
        raise InterruptedError('STOP active after population verification')
    if action == 'verify':
        saved = read(REPORT)
        if saved['protocol_sha256'] != digest(PROTOCOL) or saved['result'] != result or saved['source_signature'] != source:
            raise ValueError('Reconstructed full envelope differs')
        if digest(SCORES) != saved['oracle_sha256'] or not np.array_equal(np.load(SCORES, allow_pickle=False), oracle):
            raise ValueError('Saved full envelope scores differ')
        # Independent score-bound checks for every subtype and exact threshold.
        normal = oracle[y == 0]
        for kind in np.unique(kinds[y == 1]):
            name = kind.decode()
            cohort = (y == 1) & (kinds == kind)
            cut = np.sort(oracle[cohort])[-result['per_type_necessary_fp'][name]['required']]
            if int((normal >= cut).sum()) != result['per_type_necessary_fp'][name]['minimum_normal_fp']:
                raise ValueError('Direct subtype necessary FP differs')
        print(json.dumps({'verified_all_rows': len(y), 'eligible_thresholds': result['eligible_thresholds'], 'new_models_fit': 0}))
        return
    if SCORES.exists():
        raise ValueError('Unrecorded oracle output; preserve for review')
    np.save(SCORES, oracle, allow_pickle=False)
    write(REPORT, {'protocol_sha256': digest(PROTOCOL), 'source_signature': source, 'result': result,
        'oracle_path': SCORES.relative_to(ROOT).as_posix(), 'oracle_sha256': digest(SCORES),
        'seconds': time.monotonic() - start, 'new_models_fit': 0, 'independent_fraud_validation': False})
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
