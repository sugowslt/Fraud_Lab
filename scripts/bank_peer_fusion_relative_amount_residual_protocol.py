"""Freeze a no-fit paired122/128 residual audit before reading diagnostic outcomes."""
import json
import experiment_bank_peer_fusion_relative_amount as candidate
import verify_bank_peer_fusion_relative_amount as verification

v3 = candidate.v3
PRIOR = v3.ROOT / 'data/work-state/stage27-peer-fusion-relative-amount-progress-20261009.json'
PRIOR_SHA = '3355dc74b2b3da589782c07da7e8de037af8b1e23591d0f5d02fd19d1471ef1e'
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_relative_amount_residual_protocol_v2.json'
FAILED = v3.ROOT / 'reports/bank_peer_fusion_relative_amount_residual_protocol.json'
FAILED_SHA = '37bb2f5e9f98e66d4f3e28623be74184481c3b065b1f8615d8bdcb1b1675b544'
ARCHIVE = v3.ROOT / 'data/work-state/stage27-relative-amount-residual-failed-v1-20261009/manifest.json'
ARCHIVE_SHA = '5f539d74abe46582c83633859a6c0bbd4358598393661c5b0be323466916db1e'
MUTABLE = candidate.protocol.MUTABLE
CODE = ('scripts/audit_bank_peer_fusion_relative_amount_residual.py',
        'scripts/verify_bank_peer_fusion_relative_amount_residual.py',
        'tests/test_bank_peer_fusion_relative_amount_residual.py')
IDENTITIES = ('derived101_numeric_plus5_categories', 'tree128_plus_raw_margin', 'tree128_only',
              'native50_leaves_only', 'native50_leaves_plus_raw_margin', 'old122_tree_only')


def expected():
    if v3.old.digest(FAILED) != FAILED_SHA or v3.old.digest(ARCHIVE) != ARCHIVE_SHA:
        raise ValueError('Preserved failed paired-audit evidence changed')
    for item in v3.read(ARCHIVE)['files']:
        if v3.old.digest(v3.ROOT / item['archive_path']) != item['sha256']:
            raise ValueError('Failed audit archive changed')
    if v3.old.digest(PRIOR) != PRIOR_SHA:
        raise ValueError('Completed128 fit state changed')
    prior = v3.read(PRIOR)
    for name, sha in prior['files_sha256'].items():
        if name not in MUTABLE and v3.old.digest(v3.ROOT / name) != sha:
            raise ValueError('Prior immutable evidence changed: ' + name)
    record, verified = v3.read(candidate.REPORT), v3.read(verification.OUTPUT)
    candidate.verify_completed(record)
    if (record['stage'] != 'completed_relative_amount_first_fold'
            or verified['record_sha256'] != v3.old.digest(candidate.REPORT)
            or verified['verification_code_sha256'] != v3.old.digest(verification.__file__)
            or verified['new_models_fit'] != 0):
        raise ValueError('Completed128 candidate and saved output verification required')
    return {'id': 'paired122-128-relative-amount-no-fit-residual-20261009-v2',
        'failed_v1_protocol_sha256': FAILED_SHA, 'failed_v1_archive_sha256': ARCHIVE_SHA,
        'prior_state_sha256': PRIOR_SHA, 'design_code_sha256': v3.old.digest(__file__),
        'code_sha256': {name: v3.old.digest(v3.ROOT / name) for name in CODE},
        'candidate_record_sha256': v3.old.digest(candidate.REPORT),
        'candidate_verification_sha256': v3.old.digest(verification.OUTPUT),
        'targets': candidate.protocol.learning()['targets'],
        'new_research_fits': 0, 'new_scalar_fits': 0, 'past_oof_rows': 307971,
        'past_positives': 609, 'development_rows': 385429, 'development_positives': 1034,
        'case_rule': 'Union of ALL1034 positives, FN485/FP61, every positive/normal exchange versus122/history142, both score-only and threshold-only exchanges, and every normal at the128 inclusive night12 cut; no chosen examples',
        'score_stages': ['old122_at_old122_p90', 'new128_at_old122_p90', 'new128_at_new128_p90'],
        'transition_rule': 'All eight boolean stage memberships, partition each positive type and normals; do not add stage losses as net loss',
        'paths': 'Both122 and128, all50 native/manual float32 paths and native contributions for all detailed rows',
        'identity_rules': list(IDENTITIES),
        'support': 'All-past relative6/type/cold statistics; full50-leaf signature groups with mixed labels and no-past-positive support; each actual root descendant leaf support; descriptive initial gradients, not a reproduction of training-round histogram gains',
        'source': 'Full normalized ordered source and all OOF/dev labels/types; detailed SQLite raw rows/categories/amounts; frozen independently replayed relative6 arrays, not a new regeneration of v1-v4 histories',
        'ties': 'Inclusive>=, every exact tie, no top-k tie breaking',
        'night': 'Recompute128 requirement and550 optimistic pooled budget; do not copy122575-FP exclusion to128 or call the bound a measured common policy',
        'numeric_tolerance': 1e-5, 'context_absolute_bound': 1.,
        'official_api_reference': 'https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.Booster.predict',
        'official_docs_version': '3.4.2', 'actual_runtime_version': candidate.xgb.__version__,
        'causal_feature_ablation': False, 'independent_fraud_validation': False,
        'runtime_model_changed': False, 'common_policy_selected': False, 'operational_release_ready': False}


def specification():
    plan = expected()
    if not OUTPUT.exists() or v3.read(OUTPUT) != plan:
        raise ValueError('Exact predeclared paired no-fit audit required')
    return plan


if __name__ == '__main__':
    if not candidate.baseline.experiment.stopped():
        plan = expected()
        if OUTPUT.exists():
            if v3.read(OUTPUT) != plan:
                raise ValueError('Preserve frozen paired residual declaration')
        else:
            v3.old.write_json(OUTPUT, plan)
        print(json.dumps({'protocol_sha256': v3.old.digest(OUTPUT), 'new_research_fits': 0}))
