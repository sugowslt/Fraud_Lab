"""Freeze one independent129 all-past800 fit; preserve old offset contracts."""
from functools import lru_cache
import json
import experiment_bank_peer_fusion_relative_amount as previous

v3 = previous.v3
PRIOR = v3.ROOT / 'data/work-state/stage27-context-sampling-residual-progress-20261009.json'
PRIOR_SHA = 'c2e2d2c1587af1c28bb2ea507b2177409b6e7137fc6579c1f71b3f41ff3789aa'
LEARNING = v3.ROOT / 'reports/bank_peer_fusion_standalone_learning_protocol.json'
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_standalone_execution_protocol.json'
MUTABLE = previous.protocol.MUTABLE
CODE = ('scripts/bank_peer_fusion_standalone_adapter.py',
        'scripts/experiment_bank_peer_fusion_standalone.py',
        'scripts/verify_bank_peer_fusion_standalone.py',
        'tests/test_bank_peer_fusion_standalone.py')


@lru_cache(maxsize=1)
def learning():
    if v3.old.digest(PRIOR) != PRIOR_SHA:
        raise ValueError('Completed stage38 state changed')
    state = v3.read(PRIOR)
    if v3.old.digest(LEARNING) != state['files_sha256'][LEARNING.relative_to(v3.ROOT).as_posix()]:
        raise ValueError('Frozen standalone learning declaration changed')
    return v3.read(LEARNING)


def expected():
    plan = learning()
    for name, sha in v3.read(PRIOR)['files_sha256'].items():
        if name not in MUTABLE and v3.old.digest(v3.ROOT / name) != sha:
            raise ValueError('Prior immutable evidence changed: ' + name)
    old = v3.read(previous.REPORT)
    previous.verify_completed(old)
    if (plan['parameters'] != old['parameters'] or plan['rounds'] != 800
            or plan['tree_feature_count'] != 129 or plan['planned_new_research_fits'] != 1
            or plan['new_base_normal_scalar_scaler_fits'] != 0 or plan['fit_performed']
            or plan['frozen_scalar_b_applied_to_new_score']
            or plan['tree_feature_names'][0] != 'history142_logit'):
        raise ValueError('Exactly one independent129 all-past800 fit required')
    return {'id': 'strict129-independent800-execution-20261009-v1',
        'prior_state_sha256': PRIOR_SHA, 'learning_sha256': v3.old.digest(LEARNING),
        'execution_code_sha256': v3.old.digest(__file__),
        'code_sha256': {name: v3.old.digest(v3.ROOT / name) for name in CODE},
        'declaration': plan, 'parameters': plan['parameters'], 'targets': plan['targets'],
        'rounds': 800, 'planned_research_fits': 1, 'new_base_normal_scalar_scaler_fits': 0,
        'native_base_margin_empty': True, 'scalar_b_added': False,
        'checkpoint_every_rounds': 20, 'checkpoint_on_stop': True,
        'numeric_contract': {'native_reload_scores': 'bit exact, full populations',
            'manual_margin_error_bound': 'gamma_n * sum(abs(float32 leaves)); u=2**-24; n=rounds',
            'manual_paths': 'all past and development positives, all800 trees',
            'native_probability_vs_float64_sigmoid_absolute_tolerance': 2e-7},
        'no_automatic_expansion_or_adoption': True}


def specification():
    result = expected()
    if not OUTPUT.exists() or v3.read(OUTPUT) != result:
        raise ValueError('Exact implementation-bound standalone protocol required before fit')
    return result


if __name__ == '__main__':
    if not previous.baseline.experiment.stopped():
        result = expected()
        if OUTPUT.exists():
            if v3.read(OUTPUT) != result:
                raise ValueError('Preserve standalone execution protocol')
        else:
            v3.old.write_json(OUTPUT, result)
        print(json.dumps({'protocol_sha256': v3.old.digest(OUTPUT), 'new_research_fits': 0}))
