"""Bind the declared one128-input fit to implementation before any training."""
import json
import bank_peer_fusion_amount_support_protocol as support

v3 = support.v3
PRIOR = v3.ROOT / 'data/work-state/stage27-peer-fusion-amount-support-progress-20261009.json'
PRIOR_SHA = 'c80c93b6d2c9a07003e3dae7bc67be4047a5159de6356e0c2842da5982f905de'
LEARNING = v3.ROOT / 'reports/bank_peer_fusion_relative_amount_learning_protocol.json'
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_relative_amount_execution_protocol.json'
MUTABLE = support.MUTABLE
CODE = ('scripts/bank_peer_fusion_relative_amount_adapter.py',
        'scripts/experiment_bank_peer_fusion_relative_amount.py',
        'scripts/verify_bank_peer_fusion_relative_amount.py', 'tests/test_bank_peer_fusion_relative_amount.py')


def learning():
    if v3.old.digest(PRIOR) != PRIOR_SHA:
        raise ValueError('Completed measured amount support changed')
    state = v3.read(PRIOR)
    name = LEARNING.relative_to(v3.ROOT).as_posix()
    if v3.old.digest(LEARNING) != state['files_sha256'][name]:
        raise ValueError('Frozen one-candidate learning declaration changed')
    return v3.read(LEARNING)


def expected():
    plan = learning()
    for name, sha in v3.read(PRIOR)['files_sha256'].items():
        if name not in MUTABLE and v3.old.digest(v3.ROOT / name) != sha:
            raise ValueError('Prior immutable evidence changed: ' + name)
    if (plan['tree_feature_count'] != 128 or plan['planned_research_candidate_fits'] != 1
            or plan['new_names'] != list(support.NAMES) or plan['fit_performed']
            or plan['rounds'] != 50 or plan['planned_scalar_fits'] != 0):
        raise ValueError('Exactly one new128 fit, same50 and frozen scalar required')
    return {'execution_id': 'context128-relative-amount-single50-20261009-v1',
        'prior_state_sha256': PRIOR_SHA, 'declaration_sha256': v3.old.digest(LEARNING),
        'execution_code_sha256': v3.old.digest(__file__),
        'code_sha256': {name: v3.old.digest(v3.ROOT / name) for name in CODE},
        'declaration': plan, 'parameters': plan['parameters'], 'targets': plan['targets'],
        'rounds': 50, 'planned_new_research_fits': 1, 'new_scalar_fits': 0,
        'no_automatic_expansion_or_runtime_adoption': True}


def specification():
    plan = expected()
    if not OUTPUT.exists() or v3.read(OUTPUT) != plan:
        raise ValueError('Exact pre-fit128 implementation-bound protocol required')
    return plan


def main():
    if support.candidate.baseline.experiment.stopped():
        raise InterruptedError('Stopped before implementation declaration')
    plan = expected()
    if OUTPUT.exists():
        if v3.read(OUTPUT) != plan:
            raise ValueError('Preserve frozen execution protocol')
    else:
        v3.old.write_json(OUTPUT, plan)
    print(json.dumps({'protocol_sha256': v3.old.digest(OUTPUT), 'planned_fits': 1,
                      'new_fits_in_declaration': 0, 'tree_features': 128}))


if __name__ == '__main__':
    main()
