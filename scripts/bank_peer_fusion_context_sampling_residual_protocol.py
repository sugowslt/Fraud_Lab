"""Freeze a no-fit score/threshold/prefix and bounded-support audit."""
import json
import experiment_bank_peer_fusion_context_sampling as candidate
import verify_bank_peer_fusion_context_sampling as verification

v3 = candidate.v3
PRIOR = v3.ROOT / 'data/work-state/stage27-context-sampling-progress-20261009.json'
PRIOR_SHA = 'c40801a7108e0d680f42cbef93cda19bec506edf964da58db14114079f2c43a8'
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_context_sampling_residual_protocol.json'
MUTABLE = candidate.protocol.MUTABLE
CODE = ('scripts/audit_bank_peer_fusion_context_sampling_residual.py',
        'scripts/verify_bank_peer_fusion_context_sampling_residual.py',
        'tests/test_bank_peer_fusion_context_sampling_residual.py')
PREFIXES = (0, 1, 10, 20, 30, 40, 50)


def expected():
    if v3.old.digest(PRIOR) != PRIOR_SHA:
        raise ValueError('Completed sampling state changed')
    for name, sha in v3.read(PRIOR)['files_sha256'].items():
        if name not in MUTABLE and v3.old.digest(v3.ROOT / name) != sha:
            raise ValueError('Prior immutable evidence changed: ' + name)
    record, verified = v3.read(candidate.REPORT), v3.read(verification.OUTPUT)
    candidate.verify_completed(record)
    if (record['stage'] != candidate.TERMINAL or verified['record_sha256'] != v3.old.digest(candidate.REPORT)
            or verified['verification_code_sha256'] != v3.old.digest(verification.__file__)
            or verified['new_models_fit'] != 0):
        raise ValueError('Completed single sampling fit and independent verification required')
    return {'id': 'sampling128-no-fit-paired-prefix-bound-support-20261009-v1',
        'prior_state_sha256': PRIOR_SHA, 'protocol_code_sha256': v3.old.digest(__file__),
        'code_sha256': {name: v3.old.digest(v3.ROOT / name) for name in CODE},
        'candidate_record_sha256': v3.old.digest(candidate.REPORT),
        'candidate_verification_sha256': v3.old.digest(verification.OUTPUT),
        'targets': candidate.protocol.learning()['targets'], 'new_models_fit': 0,
        'models': ['context122', 'context128', 'node_half128'],
        'full_population_metric_prefixes': list(PREFIXES), 'all_case_native_prefixes': list(range(51)),
        'past_rows': 307971, 'past_positive_rows': 609, 'development_rows': 385429,
        'development_positive_rows': 1034, 'warmup_rows_preserved': 92369,
        'case_rule': 'Union ALL1034 positives, all node-half FN/FP, all positive/normal alert exchanges with128/122/history142, score-only/threshold-only exchanges versus128, and all normals at node-half inclusive night12 cut',
        'transition_rule': 'Disjoint eight codes: original128 at original128 cut, new score at original128 cut, new score at new cut; every observed type and normal',
        'source_rule': 'Reuse previously verified full ordered source ids; query every detailed raw row read-only by rowid; do not claim new full-source/v1-v4 regeneration',
        'prefix_rule': 'Native zero-margin iteration_range(0,k), explicit zero correction for k0; case values all51 and full metrics at predefined seven points; no trained early-stop or development-selected model',
        'bound_rule': 'Label-informed oracle envelope of ACTUAL frozen raw margin+b with positives+1 and normals-1; mathematical optimistic necessary bound only, not a trained score, operational policy, measured model accuracy or improvement forecast',
        'numeric_tolerance': 1e-5, 'absolute_context_bound': 1.,
        'independent_fraud_validation': False, 'model_or_policy_selected': False,
        'runtime_model_changed': False, 'operational_release_ready': False}


def specification():
    result = expected()
    if not OUTPUT.exists() or v3.read(OUTPUT) != result:
        raise ValueError('Exact frozen no-fit sampling residual protocol required')
    return result


if __name__ == '__main__':
    if not candidate.baseline.experiment.stopped():
        result = expected()
        if OUTPUT.exists():
            if v3.read(OUTPUT) != result:
                raise ValueError('Preserve sampling residual declaration')
        else:
            v3.old.write_json(OUTPUT, result)
        print(json.dumps({'protocol_sha256': v3.old.digest(OUTPUT), 'new_models_fit': 0}))
