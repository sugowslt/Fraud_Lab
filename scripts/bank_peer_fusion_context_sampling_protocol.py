"""Freeze one all-past strict128 node-column-sampling comparison before fitting."""
import json
import experiment_bank_peer_fusion_relative_amount as previous

v3 = previous.v3
PRIOR = v3.ROOT / 'data/work-state/stage27-relative-amount-residual-progress-20261009.json'
PRIOR_SHA = '62cf6ecf6861e9fccbb8d2c8d1478affe7231f5314ec854d0e00f6be33b160a5'
LEARNING = v3.ROOT / 'reports/bank_peer_fusion_context_sampling_learning_protocol.json'
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_context_sampling_execution_protocol.json'
MUTABLE = previous.protocol.MUTABLE
CODE = ('scripts/bank_peer_fusion_context_sampling_adapter.py',
        'scripts/experiment_bank_peer_fusion_context_sampling.py',
        'scripts/verify_bank_peer_fusion_context_sampling.py',
        'tests/test_bank_peer_fusion_context_sampling.py')


def learning():
    if v3.old.digest(PRIOR) != PRIOR_SHA:
        raise ValueError('Completed paired residual state changed')
    state = v3.read(PRIOR)
    if v3.old.digest(LEARNING) != state['files_sha256'][LEARNING.relative_to(v3.ROOT).as_posix()]:
        raise ValueError('Frozen single-factor learning declaration changed')
    return v3.read(LEARNING)


def expected():
    plan = learning()
    for name, sha in v3.read(PRIOR)['files_sha256'].items():
        if name not in MUTABLE and v3.old.digest(v3.ROOT / name) != sha:
            raise ValueError('Prior immutable evidence changed: ' + name)
    old = v3.read(previous.REPORT)
    previous.verify_completed(old)
    changes = {k: v for k, v in plan['parameters'].items() if old['parameters'].get(k) != v}
    if (set(plan['parameters']) != set(old['parameters']) or changes != {'colsample_bynode': .5}
            or plan['rounds'] != 50 or plan['planned_research_candidate_fits'] != 1
            or plan['planned_scalar_fits'] != 0 or plan['planned_base_or_normal_fits'] != 0
            or plan['fit_performed'] or plan['past_oof_rows'] != 307971
            or plan['past_positives'] != 609 or plan['tree_feature_count'] != 128
            or plan['scalar_b'] != old['scalar_b']):
        raise ValueError('Exactly one all-past fit changing only bynode to0.5 required')
    for part in ('processor', 'amount_scale', 'selection', 'scalar'):
        if old[part + '_sha256'] != plan['original_' + part + '_sha256']:
            raise ValueError('Original preprocessing/scalar binding differs')
    return {'id': 'strict128-bynode-half-single50-execution-20261009-v1',
        'prior_state_sha256': PRIOR_SHA, 'learning_sha256': v3.old.digest(LEARNING),
        'execution_code_sha256': v3.old.digest(__file__),
        'code_sha256': {name: v3.old.digest(v3.ROOT / name) for name in CODE},
        'declaration': plan, 'parameters': plan['parameters'], 'targets': plan['targets'],
        'rounds': 50, 'planned_research_fits': 1, 'new_base_normal_scalar_fits': 0,
        'reuse_original128_inputs_and_scaler': True, 'no_automatic_expansion_or_adoption': True}


def specification():
    result = expected()
    if not OUTPUT.exists() or v3.read(OUTPUT) != result:
        raise ValueError('Exact implementation-bound sampling protocol required before fit')
    return result


if __name__ == '__main__':
    if not previous.baseline.experiment.stopped():
        result = expected()
        if OUTPUT.exists():
            if v3.read(OUTPUT) != result:
                raise ValueError('Preserve completed sampling execution protocol')
        else:
            v3.old.write_json(OUTPUT, result)
        print(json.dumps({'protocol_sha256': v3.old.digest(OUTPUT), 'new_research_fits': 0}))
