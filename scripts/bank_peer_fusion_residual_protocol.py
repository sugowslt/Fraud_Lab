"""Predeclare a full residual and night-budget audit, with no new model fit."""
import json
import experiment_bank_peer_fusion_context_only as candidate
import verify_bank_peer_fusion_context_only as replay

v3 = candidate.v3
PRIOR = v3.ROOT / 'data/work-state/stage27-peer-fusion-context-only-progress-20261009.json'
PRIOR_SHA = 'c51cca3ba82640bf2e64d47226b26ae92d3315c505d50e039c857c86aa1bc301'
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_residual_protocol.json'
MUTABLE = candidate.protocol.MUTABLE
CODE = ['scripts/audit_bank_peer_fusion_residual.py',
        'scripts/verify_bank_peer_fusion_residual.py', 'tests/test_bank_peer_fusion_residual.py']
FAILED = v3.ROOT / 'reports/bank_peer_fusion_residual_protocol_v1_failed.json'
FAILED_SHA = '39c86f16ab5d2dc097e12c91a634d41ed8fee7140ab1af992b395caee726e9cd'
ARCHIVE = v3.ROOT / 'data/work-state/stage27-peer-fusion-residual-failed-v1-20261009/manifest.json'
ARCHIVE_SHA = 'f2b6c923af3e16744ac58b0ea9e70aeec190f0c30a36920d8610796e86c3df41'


def expected():
    if v3.old.digest(FAILED) != FAILED_SHA or v3.old.digest(ARCHIVE) != ARCHIVE_SHA:
        raise ValueError('Preserved failed diagnostic evidence changed')
    for item in v3.read(ARCHIVE)['files']:
        if v3.old.digest(v3.ROOT / item['archive_path']) != item['sha256']:
            raise ValueError('Failed attempt archive bytes changed')
    if v3.old.digest(PRIOR) != PRIOR_SHA:
        raise ValueError('Completed context-only state changed')
    state = v3.read(PRIOR)
    for name, sha in state['files_sha256'].items():
        if name not in MUTABLE and v3.old.digest(v3.ROOT / name) != sha:
            raise ValueError('Prior immutable evidence changed: ' + name)
    # The signed prior state already covers the frozen execution protocol and implementation.
    plan = v3.read(candidate.protocol.OUTPUT)
    record, verified = v3.read(candidate.REPORT), v3.read(replay.OUTPUT)
    if (record['stage'] != 'completed_context_only_first_fold'
            or verified['record_sha256'] != v3.old.digest(candidate.REPORT)
            or verified['verification_code_sha256'] != v3.old.digest(replay.__file__)
            or verified['new_models_fit'] != 0):
        raise ValueError('Completed saved candidate and independent replay required')
    candidate.verify_parts(record)
    return {'protocol_id': 'bank-context122-all-residual-no-fit-20261009-v2',
        'failed_v1_protocol_sha256': FAILED_SHA, 'failed_v1_archive_sha256': ARCHIVE_SHA,
        'prior_state_sha256': PRIOR_SHA, 'design_code_sha256': v3.old.digest(__file__),
        'code_sha256': {p: v3.old.digest(v3.ROOT / p) for p in CODE},
        'candidate_record_sha256': v3.old.digest(candidate.REPORT),
        'candidate_verification_sha256': v3.old.digest(replay.OUTPUT),
        'execution_protocol_sha256': v3.old.digest(candidate.protocol.OUTPUT),
        'targets': plan['targets'], 'new_research_fits': 0, 'new_scalar_fits': 0,
        'past_oof_rows': 307971, 'past_oof_positives': 609,
        'development_rows': 385429, 'development_positives': 1034,
        'detailed_case_rule': 'Union of all current FN449/FP65, all four positive/normal exchanges versus original history142 and previous calibrated123, and every normal row at the frozen minimum night12 cut; no example selection',
        'paths': 'All50 native leaves and manual float32 split paths plus exact native contributions for every detailed row; compact path arrays, not truncated paths',
        'identity_rules': ['raw95_numeric_plus5_categories', 'selected122_plus_raw_margin',
                           'selected122_tree_only', 'native50_leaves_only', 'native50_leaves_plus_raw_margin'],
        'normal_overlap': 'Exact binary identity against all development normals; exclude self for normal cases; SHA screening followed by independent byte-key verification',
        'ties': 'Inclusive >=; full exact ties, no top-k or row-order tie breaking',
        'distribution': 'All five categories by normal/all positive/every observed type in full past and development; past native weighted gradient/hessian, current correction; decoded root vocabulary',
        'source': 'Read-only existing normalized past source through20231231; verify full ordered identity and all fit/development labels/types; directly compare all five categories; validate source amounts and preserve them, but context95 has no direct amount column to independently compare; no historical-feature regeneration',
        'amount_schema': 'Context numeric95 has no amount-named columns; money reaches the correction through the mandatory frozen base score; preserved source amounts are not reconstructed amount features',
        'raw95_identity_definition': 'Unscaled derived context95 and raw category5, not the original transaction columns or original CSV records',
        'night': 'Every normal at recorded night12 cut and all23 night positives; recheck original pooled optimistic550 necessary condition, not a first-fold generalization of other types',
        'numeric_tolerance': 1e-5, 'context_absolute_bound': 1.,
        'independent_fraud_validation': False, 'runtime_model_changed': False,
        'causal_feature_ablation': False, 'operational_release_ready': False}


def specification():
    plan = expected()
    if not OUTPUT.exists() or v3.read(OUTPUT) != plan:
        raise ValueError('Exact predeclared no-fit residual scope required')
    return plan


def main():
    if candidate.baseline.experiment.stopped():
        return
    plan = expected()
    if OUTPUT.exists():
        if v3.read(OUTPUT) != plan:
            raise ValueError('Preserve declared residual protocol')
    else:
        v3.old.write_json(OUTPUT, plan)
    print(json.dumps({'protocol_sha256': v3.old.digest(OUTPUT), 'new_research_fits': 0,
                      'all_residuals_and_night_normals_included': True}), flush=True)


if __name__ == '__main__':
    main()
