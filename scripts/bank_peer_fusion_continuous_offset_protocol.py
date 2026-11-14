"""Freeze a separate single128/800 execution contract; old50/129 files stay unchanged."""
import json
import bank_peer_fusion_continuous_offset_bound as bound

ROOT = bound.ROOT
LEARNING = bound.LEARNING
OUTPUT = ROOT / 'reports/bank_peer_fusion_continuous_offset_execution_protocol.json'
CODE = ('scripts/bank_peer_fusion_continuous_offset_protocol.py',
        'scripts/bank_peer_fusion_continuous_offset_adapter.py',
        'scripts/experiment_bank_peer_fusion_continuous_offset.py',
        'scripts/verify_bank_peer_fusion_continuous_offset.py',
        'tests/test_bank_peer_fusion_continuous_offset.py')
MUTABLE = {'docs/model-validation.md', 'data/work-state/resume-20261007.md',
           'data/work-state/remaining-phases.md'}


def declaration():
    if bound.digest(bound.PRIOR) != bound.PRIOR_SHA:
        raise ValueError('Previous completion state changed')
    prior = bound.read(bound.PRIOR)
    if bound.digest(LEARNING) != prior['files_sha256'][LEARNING.relative_to(ROOT).as_posix()]:
        raise ValueError('Frozen learning declaration changed')
    return bound.read(LEARNING)


def expected():
    plan = declaration()
    bound.specification()
    for name, sha in bound.read(bound.PRIOR)['files_sha256'].items():
        if name not in MUTABLE and bound.digest(ROOT / name) != sha:
            raise ValueError('Previous immutable evidence changed: ' + name)
    measured = bound.read(bound.REPORT)
    if (measured['protocol_sha256'] != bound.digest(bound.PROTOCOL)
            or bound.digest(bound.SCORES) != measured['oracle_sha256']
            or measured['result']['rows'] != plan['development_rows']
            or measured['result']['all_goals_excluded_under_this_envelope']):
        raise ValueError('Verified unblocked pre-fit envelope required')
    original = ROOT / 'reports/bank_peer_fusion_context-xgb-relative-amount128_2022Q1.json'
    if bound.digest(original) != plan['original128_record_sha256']:
        raise ValueError('Original128/50 control changed')
    old = bound.read(ROOT / 'reports/bank_peer_fusion_relative_amount_learning_protocol.json')
    if (old['parameters'] != plan['parameters'] or old['tree_feature_names'] != plan['tree_feature_names']
            or plan['rounds'] != 800 or plan['old_rounds'] != 50 or plan['tree_feature_count'] != 128):
        raise ValueError('Only declared round budget may change')
    return {'id': 'continuous-offset128-single800-execution-v1',
        'learning_sha256': bound.digest(LEARNING), 'bound_protocol_sha256': bound.digest(bound.PROTOCOL),
        'bound_report_sha256': bound.digest(bound.REPORT), 'prior_state_sha256': bound.PRIOR_SHA,
        'code_sha256': {name: bound.digest(ROOT / name) for name in CODE},
        'parameters': plan['parameters'], 'tree_feature_names': plan['tree_feature_names'],
        'rounds': 800, 'old_rounds': 50, 'targets': plan['targets'],
        'planned_new_candidate_fits': 1, 'new_base_normal_scalar_scaler_fits': 0,
        'numeric_contract': {'reference': 'Exact binary32 leaf values summed in binary64',
            'zero_margin_error': 'gamma_n * per_row_sum_abs_leaves + binary64_reference_roundoff',
            'native_margin_error': 'gamma_n*(abs(binary32_base)+sum_abs_leaves) + base_input_rounding + binary64_reference_roundoff',
            'float64_composition': 'Original raw binary32 margin converted to binary64 + original b + native zero-base correction',
            'no_old_numeric_contract_relaxation': True, 'leaf_limit': .02},
        'diagnostic_prefixes': plan['diagnostic_prefixes'], 'no_evaluation_label_stopping_or_prefix_selection': True,
        'no_automatic_fold_expansion_or_runtime_adoption': True}


def specification():
    value = expected()
    if not OUTPUT.exists() or bound.read(OUTPUT) != value:
        raise ValueError('Exact frozen implementation/numeric contract required before fit')
    return value


def main():
    if bound.stopped():
        raise InterruptedError('STOP before execution declaration')
    value = expected()
    if OUTPUT.exists() and bound.read(OUTPUT) != value:
        raise ValueError('Preserve frozen execution protocol')
    if not OUTPUT.exists():
        bound.write(OUTPUT, value)
    print(json.dumps({'execution_code_frozen': True, 'new_models_fit': 0,
                      'protocol_sha256': bound.digest(OUTPUT)}))


if __name__ == '__main__':
    main()
