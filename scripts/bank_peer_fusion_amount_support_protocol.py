"""Freeze measured relative-amount support and full source replay before analysis."""
import json
import bank_peer_fusion_residual_protocol as prior_protocol

v3 = prior_protocol.v3
candidate = prior_protocol.candidate
PRIOR = v3.ROOT / 'data/work-state/stage27-peer-fusion-residual-progress-20261009.json'
PRIOR_SHA = '3b589547c589bf2c0a8812e25ffac665e0868d4c936ee8f686d9841105826f93'
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_amount_support_protocol.json'
MUTABLE = prior_protocol.MUTABLE
NAMES = tuple(f'v5_{scope}_amount_log_zscore' for scope in (
    'recipient_all_windows', 'recipient_same_hour_windows', 'peer_all_windows', 'peer_same_hour_windows')) + (
    'v5_current_sender_amount_percentile', 'v5_current_recipient_amount_percentile')
CODE = ('scripts/bank_peer_fusion_amount_support_protocol.py',
        'scripts/bank_peer_fusion_amount_adapter.py', 'scripts/audit_bank_peer_fusion_amount_support.py',
        'scripts/verify_bank_peer_fusion_amount_support.py', 'tests/test_bank_peer_fusion_amount_support.py')


def expected():
    if v3.old.digest(PRIOR) != PRIOR_SHA:
        raise ValueError('Previous completed measured audit changed')
    state = v3.read(PRIOR)
    for name, sha in state['files_sha256'].items():
        if name not in MUTABLE and v3.old.digest(v3.ROOT / name) != sha:
            raise ValueError('Prior immutable evidence changed: ' + name)
    source = candidate.baseline.experiment.peer.builder
    meta = v3.read(source.CACHE / 'complete.json')
    indices = [list(source.features.FEATURE_NAMES).index(name) for name in NAMES]
    old = v3.read(candidate.adapter.declared.OUTPUT)
    if len(set(indices)) != 6 or set(NAMES) & set(old['all_original_numeric_names']):
        raise ValueError('Exactly six previously omitted unique relative amount columns required')
    return {'id': 'bank-relative-amount-support-six-20261009-v1',
        'prior_state_sha256': PRIOR_SHA, 'new_research_fits': 0,
        'code_sha256': {name: v3.old.digest(v3.ROOT / name) for name in CODE},
        'new_names': list(NAMES), 'peer_extension_column_indices': indices,
        'cold_column_indices': [list(source.features.FEATURE_NAMES).index(f'v5_{scope}_cold')
            for scope in ('recipient_all_windows', 'recipient_same_hour_windows', 'peer_all_windows', 'peer_same_hour_windows')],
        'peer_cache_sha256': meta['extra_sha256'],
        'peer_completion_sha256': v3.old.digest(source.CACHE / 'complete.json'),
        'complete_source_identity_sha256': meta['ordered_source_identity_sha256'],
        'source_read_end': '20220331', 'warmup_rows': 92369,
        'past_oof_rows': 307971, 'development_rows': 385429,
        'source_replay': 'Every original normalized row from the beginning through first development end; independent six-column Welford/midrank implementation versus signed float32 cache; preserve day/first-seen-sender alignment and all labels/type/rowids; verifier separately replays original production52-feature implementation',
        'availability': 'Closed three-hour bucket; snapshot strictly before updating past references, current peer percentiles require all bucket peers; not single incoming transaction inference',
        'scaling': 'New6 mean/std fitted only on all past OOF; scale<=1e-12 becomes1; original95 numeric/categorical123 preprocessing unchanged; append6 float32 columns after selected122',
        'support': 'Direct native weighted logistic gradient/Hessian before fitting and after saved50 rounds; exhaustive distinct complete-tie splits on all6 columns and each mixed-label complete50-leaf signature; Hessian>=10 each child, lambda10, max_delta_step1; independent direct sums at every saved best cut',
        'support_tolerance': 1e-5, 'replay': 'Exact float32 cache equality, no sampled rows',
        'candidate_declaration_gate': 'Every source/cache/old input/margin/weight match, actual128 width, mixed-leaf variation plus positive past split support; no promised performance improvement, no model fit in this unit',
        'parameters': old['parameters'], 'rounds': old['rounds'], 'targets': old['targets'],
        'native_histogram_bins_reproduced': False,
        'past_context_model_fit_changed': False, 'future_labels_in_support_or_scaling': False,
        'predicted_performance_reported': False, 'independent_fraud_validation': False,
        'runtime_model_changed': False, 'operational_release_ready': False}


def specification():
    plan = v3.read(OUTPUT)
    if plan != expected():
        raise ValueError('Frozen amount-support scope changed')
    return plan


def main():
    if candidate.baseline.experiment.stopped():
        raise InterruptedError('Stop requested before declaration')
    plan = expected()
    if OUTPUT.exists():
        if v3.read(OUTPUT) != plan:
            raise ValueError('Preserve original amount-support protocol')
    else:
        v3.old.write_json(OUTPUT, plan)
    print(json.dumps({'protocol_sha256': v3.old.digest(OUTPUT), 'new_research_fits': 0}))


if __name__ == '__main__':
    main()
