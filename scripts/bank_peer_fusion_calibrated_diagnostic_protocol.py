"""Predeclare a no-fit ranking, tree-path and source-row audit."""
import json

import experiment_bank_peer_fusion_calibrated as candidate
import verify_bank_peer_fusion_calibrated as replay

v3 = candidate.v3
PRIOR = v3.ROOT / 'data/work-state/stage27-peer-fusion-calibrated-progress-20261008.json'
PRIOR_SHA256 = 'b66c71e9c8def70dd406b528fd63f33bde25967d6d3f8ae349fcdbf24e79bcb6'
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_calibrated_diagnostic_protocol.json'
AUDIT = v3.ROOT / 'scripts/audit_bank_peer_fusion_calibrated.py'


def expected():
    if v3.old.digest(PRIOR) != PRIOR_SHA256:
        raise ValueError('Prior calibrated completion changed')
    state = v3.read(PRIOR)
    for name, sha in state['files_sha256'].items():
        if name not in candidate.protocol.MUTABLE and v3.old.digest(v3.ROOT / name) != sha:
            raise ValueError('Prior immutable evidence changed: ' + name)
    record, verified = v3.read(candidate.REPORT), v3.read(replay.OUTPUT)
    if (record['stage'] != 'completed_calibrated_first_fold' or record['completed_rounds'] != 50
            or verified['record_sha256'] != v3.old.digest(candidate.REPORT)
            or verified['verification_code_sha256'] != v3.old.digest(replay.__file__)
            or not verified['full_saved_checkpoint_artifact_processor_scores_exact']):
        raise ValueError('Completed saved calibrated candidate and replay required')
    original = candidate.protocol.specification()
    return {'protocol_id': 'bank-peer-fusion-calibrated-ranking-path-no-fit-20261009',
            'prior_state_sha256': PRIOR_SHA256, 'design_code_sha256': v3.old.digest(__file__),
            'audit_code_sha256': v3.old.digest(AUDIT), 'planned_new_fits': 0,
            'candidate_record_sha256': v3.old.digest(candidate.REPORT),
            'candidate_verification_sha256': v3.old.digest(replay.OUTPUT),
            'source_protocol_sha256': v3.old.digest(candidate.protocol.OUTPUT),
            'targets': original['targets'], 'outer': original['outer'],
            'score_stages': ['original_history142', 'float32_margin_only', 'scalar_only', 'full_context'],
            'score_formula': 'Original saved probability; expit(float64(original_float32_margin)); plus saved b; plus saved native zero-margin tree output',
            'populations': {'past_oof_rows': 307971, 'past_oof_positives': 609,
                            'development_rows': 385429, 'development_positives': 1034},
            'tie_policy': 'All exact ties remain together, inclusive >=; no row-order or top-k tie breaking',
            'rank_evidence': 'Count normal rows at or above each positive, all stages; scalar monotonicity and clipping/rounding ties separately checked',
            'threshold_evidence': 'Compare each P90/alert2 diagnostic and full-context at transformed scalar-only diagnostic threshold; contextual score change versus threshold movement is a mathematical decomposition, not a causal ablation',
            'tree_evidence': 'All50 trees/nodes, native leaf IDs and float32 stored leaves summed in float64; manually traverse every changed-alert row; native exact feature contributions for changed rows only',
            'source_evidence': 'Read-only normalized stage.sqlite through20231231; reproduce chronological day and first-seen institution/sender grouping; verify complete ordered-rowid hash against signed peer cache; align eligible past and first-fold rows',
            'source_identity_not_original_csv_line_number': True,
            'case_scope': 'Every lost/recovered positive and new/removed false positive from original versus full candidate; no cherry picking',
            'past_loss_evidence': 'Original native type-balanced weights; weighted/unweighted logistic loss and correction per normal/positive/all observed subtype; training loss is not generalization',
            'goal_evidence': 'Same first-fold all-four-target threshold existence only; all subtype half-coverage and night original pooled optimistic550 bound; no operating/common policy selected',
            'numeric_tolerance': 1e-5, 'context_absolute_bound': 1.,
            'inference_formula_version': 1, 'old_models_protocols_or_scores_modified': False,
            'independent_features_regenerated': False, 'independent_fraud_validation': False,
            'new_research_fit_count': 0, 'runtime_model_changed': False,
            'operational_release_ready': False,
            'official_sources': {'native_prediction': 'https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.Booster.predict'},
            'observed_docs_version': '3.4.2 stable', 'actual_library_version_must_match_saved_candidate': True}


def specification():
    plan = expected()
    if not OUTPUT.exists() or v3.read(OUTPUT) != plan:
        raise ValueError('Exact predeclared calibrated no-fit diagnostic required')
    return plan


def main():
    if candidate.baseline.experiment.stopped():
        return
    plan = expected()
    if OUTPUT.exists():
        if v3.read(OUTPUT) != plan:
            raise ValueError('Preserve declared calibrated diagnostic protocol')
    else:
        v3.old.write_json(OUTPUT, plan)
    print(json.dumps({'protocol_sha256': v3.old.digest(OUTPUT), 'planned_new_fits': 0}), flush=True)


if __name__ == '__main__':
    main()
