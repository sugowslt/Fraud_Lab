"""Bind the declared single ablation to its implementation before any tree fit."""
import json
import bank_peer_fusion_context_only_protocol as declared

v3 = declared.v3
PRIOR = v3.ROOT / 'data/work-state/stage27-peer-fusion-calibrated-audit-progress-20261009.json'
PRIOR_SHA = 'a1929e13add5c25872da89507655a68c447b522e2b52a753043044b688d159dd'
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_context_only_execution_protocol.json'
MUTABLE = declared.candidate.protocol.MUTABLE
CODE = ['scripts/bank_peer_fusion_context_only_adapter.py',
        'scripts/experiment_bank_peer_fusion_context_only.py',
        'scripts/verify_bank_peer_fusion_context_only.py',
        'tests/test_bank_peer_fusion_context_only.py']


def expected():
    if v3.old.digest(PRIOR) != PRIOR_SHA:
        raise ValueError('Completed no-fit audit state changed')
    prior = v3.read(PRIOR)
    for name, sha in prior['files_sha256'].items():
        if name not in MUTABLE and v3.old.digest(v3.ROOT / name) != sha:
            raise ValueError('Prior immutable evidence changed: ' + name)
    plan = declared.specification()
    return {'execution_id': 'bank-context-only-single50-20261009',
        'prior_state_sha256': PRIOR_SHA, 'design_code_sha256': v3.old.digest(__file__),
        'declaration_sha256': v3.old.digest(declared.OUTPUT),
        'code_sha256': {name: v3.old.digest(v3.ROOT / name) for name in CODE},
        'parameters': plan['parameters'], 'targets': plan['targets'],
        'rounds': 50, 'planned_new_research_fits': 1, 'new_scalar_fits': 0,
        'all_original_inputs_retained': True, 'original_width': 123, 'selected_width': 122,
        'eligible_past_oof_rate': 1., 'declaration': plan,
        'no_automatic_expansion_or_runtime_adoption': True}


def specification():
    plan = expected()
    if not OUTPUT.exists() or v3.read(OUTPUT) != plan:
        raise ValueError('Exact pre-fit implementation-bound protocol required')
    return plan


def main():
    if declared.candidate.baseline.experiment.stopped():
        return
    plan = expected()
    if OUTPUT.exists():
        if v3.read(OUTPUT) != plan:
            raise ValueError('Preserve frozen execution protocol')
    else:
        v3.old.write_json(OUTPUT, plan)
    print(json.dumps({'protocol_sha256': v3.old.digest(OUTPUT), 'planned_fits': 1,
                      'new_fits_in_declaration': 0, 'tree_features': 122}), flush=True)


if __name__ == '__main__':
    main()
