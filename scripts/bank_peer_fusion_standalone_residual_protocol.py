"""Freeze a no-fit independent129 distribution, prefix and raw-case audit."""
import json
import experiment_bank_peer_fusion_standalone as candidate
import verify_bank_peer_fusion_standalone as verification

v3 = candidate.v3
PRIOR = v3.ROOT / 'data/work-state/stage27-standalone-progress-20261009.json'
PRIOR_SHA = 'd6f20bee351d899f44ffd2ac5deaa618001e2579b03a9c29130d453cd860aa8a'
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_standalone_residual_protocol.json'
MUTABLE = candidate.protocol.MUTABLE
CODE = ('scripts/audit_bank_peer_fusion_standalone_residual.py',
        'scripts/verify_bank_peer_fusion_standalone_residual.py',
        'tests/test_bank_peer_fusion_standalone_residual.py')
PREFIXES = (0, 1, 50, 100, 200, 400, 600, 800)


def expected():
    if v3.old.digest(PRIOR) != PRIOR_SHA:
        raise ValueError('Completed standalone state changed')
    for name, sha in v3.read(PRIOR)['files_sha256'].items():
        if name not in MUTABLE and v3.old.digest(v3.ROOT / name) != sha:
            raise ValueError('Prior immutable evidence changed: ' + name)
    candidate.verify_completed(v3.read(candidate.REPORT))
    verified = v3.read(verification.OUTPUT)
    if verified['record_sha256'] != v3.old.digest(candidate.REPORT) or verified['new_models_fit'] != 0:
        raise ValueError('Verified complete standalone candidate required')
    return {'id': 'standalone129-no-fit-distribution-prefix-raw-support-20261009-v1',
        'prior_state_sha256': PRIOR_SHA, 'protocol_code_sha256': v3.old.digest(__file__),
        'code_sha256': {name: v3.old.digest(v3.ROOT / name) for name in CODE},
        'candidate_record_sha256': v3.old.digest(candidate.REPORT),
        'candidate_verification_sha256': v3.old.digest(verification.OUTPUT),
        'targets': candidate.protocol.learning()['targets'], 'new_models_fit': 0,
        'full_population_metric_prefixes': list(PREFIXES), 'past_rows': 307971, 'past_positives': 609,
        'development_rows': 385429, 'development_positives': 1034,
        'case_rule': 'Union all positives; all standalone and128/122/history alert exchanges; all normals at inclusive50percent recall cut for each observed positive type',
        'source_rule': 'Ordered signed rowids and raw SQLite read-only lookup for EVERY selected row; no new full-source/history-feature regeneration',
        'distributions': 'Every used split input, all/normal/positive/every observed positive type; range outside original past; original raw base logit separately',
        'prefix_rule': 'k0 explicitly constant native probability0.5, not iteration_range(0,0); full saved native predictions at eight predetermined points; no fitting or selecting a prefix model',
        'contribution_rule': 'At most32 deterministic representative dev rows; native exact TreeSHAP additive margin check only, not causal attribution',
        'contribution_margin_absolute_tolerance': 1e-4,
        'manual_path_rule': 'Every selected dev case and every past positive over800 native trees; per-row gamma800*sum(abs(float32 leaves)) forward-error bound',
        'independent_fraud_validation': False, 'model_or_policy_selected': False,
        'runtime_model_changed': False, 'operational_release_ready': False}


def specification():
    result = expected()
    if not OUTPUT.exists() or v3.read(OUTPUT) != result:
        raise ValueError('Exact frozen no-fit standalone residual protocol required')
    return result


if __name__ == '__main__':
    if not candidate.baseline.experiment.stopped():
        result = expected()
        if OUTPUT.exists():
            if v3.read(OUTPUT) != result:
                raise ValueError('Preserve standalone residual declaration')
        else:
            v3.old.write_json(OUTPUT, result)
        print(json.dumps({'protocol_sha256': v3.old.digest(OUTPUT), 'new_models_fit': 0}))
