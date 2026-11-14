"""Declare one bounded XGBoost offset fit after a no-fit support audit."""
import json
import audit_bank_peer_fusion_preserving as audit
import verify_bank_peer_fusion_preserving as replay

v3 = audit.v3
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_offset_protocol.json'
PARAMETERS = {'objective': 'binary:logistic', 'booster': 'gbtree', 'tree_method': 'hist',
              'device': 'cpu', 'eta': .02, 'max_delta_step': 1., 'max_depth': 3,
              'min_child_weight': 10., 'lambda': 10., 'alpha': 0., 'gamma': 0.,
              'subsample': 1., 'colsample_bytree': 1., 'colsample_bylevel': 1.,
              'colsample_bynode': 1., 'num_parallel_tree': 1, 'max_bin': 256,
              'seed': 42, 'nthread': 8, 'base_score': .5, 'scale_pos_weight': 1.,
              'eval_metric': 'logloss', 'validate_parameters': True}
ROUNDS = 50
SOURCES = {'base_margin': 'https://xgboost.readthedocs.io/en/stable/tutorials/intercept.html',
           'eta_max_delta_step': 'https://xgboost.readthedocs.io/en/stable/parameter.html'}


def design(parent, relative, report, verification):
    outer = parent['development_folds'][0]
    bound = report['bounded_correction_night_oracles']['1.0']
    if (outer['fold']['id'] != '2022Q1' or outer['fold']['fit_end'] != '20211231'
            or outer['fold']['development_start'] != '20220101' or outer['fold']['development_end'] != '20220331'
            or relative['outer'] != outer or relative['targets'] != parent['targets']
            or report['stage'] != 'preserving_score_context_audit_completed' or report['new_models_fit'] != 0
            or report['targets'] != parent['targets'] or report['fit_rows'] != outer['coverage']['meta_rows']
            or report['fit_positives'] != outer['coverage']['meta_positives']
            or not report['bounded_candidate_investigation_not_ruled_out_by_night_oracle']
            or not bound['oracle_can_support_required'] or bound['correction_absolute_bound'] != 1.
            or verification['stage'] != 'preserving_audit_direct_counts_verified'
            or verification['new_models_fit'] != 0 or not verification['same_source_rows_targets_scores_verified']):
        raise ValueError('Signed same-boundary support audit required; oracle never proves learnability')
    return {'protocol_id': 'bank-peer-fusion-bounded-offset-first-fold-20261008',
            'configuration': 'context-xgb-offset50', 'planned_new_fits': 1, 'outer': outer,
            'targets': parent['targets'], 'numeric_names': relative['numeric_names'],
            'category_names': relative['category_names'], 'encoded_features': 123,
            'source_relative_protocol_sha256': v3.old.digest(audit.relative.protocol.OUTPUT),
            'source_input_signature': report['signature']['input_signature'],
            'sample_rate_of_eligible_past_oof_rows': 1., 'rounds': ROUNDS,
            'parameters': dict(PARAMETERS), 'weights': parent['meta_training']['weights'],
            'base_margin': {'field': 'history142_logit', 'clip_epsilon': parent['meta_features']['supervised_clip_epsilon'],
                            'fit_source': 'Strictly past out-of-time history142 predictions; never in-sample or future-trained substitutes',
                            'development_source': 'Original frozen history142 first-fold score',
                            'native_dtype': 'float32 DMatrix base_margin for fit and EVERY prediction',
                            'saved_booster_does_not_store_row_specific_margin': True},
            'preprocessor': 'Same retained95 original past mean/scale and28 one-hot vocabulary; no future-statistic fit',
            'formula': 'sigmoid(clipped_history142_logit + F_trees(retained_context_and_base_scores))',
            'absolute_correction_bound': ROUNDS * PARAMETERS['eta'] * PARAMETERS['max_delta_step'],
            'numeric_tolerance': 1e-5,
            'rank_guarantee': 'Only clipped base-margin gaps strictly greater than2*(1+1e-5) cannot reverse; closer ranks and old alerts may change',
            'learning_hypothesis': 'Keep history142 as fixed offset; shallow bounded trees learn nonlinear past contextual corrections instead of replacing the entire ranking',
            'not_an_input_only_causal_ablation': True,
            'unseen_first_fit_positive_types': ['4.0', '7.0'],
            'future_training_labels_statistics_or_2024_selection': False,
            'early_stopping_on_future': False, 'new_oracle_scores_used_for_learning': False,
            'warmup_rows_kept_in_base_and_history_not_fabricated_oof': 92369,
            'controls': list(report['candidates']),
            'evaluation': 'Same viewed first-fold labels/all subtypes; P90/alert2 diagnostic, lost/recovered detections, exact inclusive night bound; no operating policy selected',
            'expansion_gate': 'Do not expand if ACTUAL saved candidate scores need first-fold night FP above original pooled optimistic550; passing this necessary condition alone never proves four goals',
            'artifacts': {'booster': 'UBJ with complete first50 trees, checkpoint every completed round and STOP checks',
                          'preprocessor': 'Numeric npz allow_pickle=False with retained names/vocabulary and source hashes',
                          'margin_contract': 'Require explicit aligned finite base margin; bind both base heads, processor and correction file versions',
                          'verification': 'Inspect every shrunk leaf and sum bounds; native original/checkpoint/reload full scores exact; prove base_margin contribution and sigmoid/margin agreement within1e-5'},
            'official_documentation': SOURCES, 'observed_docs_version': '3.4.2 stable',
            'local_library_support_requires_fixture_and_actual_model_verification': True,
            'next_unit': '27-28: implement isolated first candidate, fit once, save/reload and test; never refit completed heads',
            'independent_validation': False, 'runtime_model_changed': False, 'operational_release_ready': False}


def expected():
    if v3.old.digest(audit.PRIOR) != audit.PRIOR_SHA256:
        raise ValueError('Previous relative completion changed')
    prior = v3.read(audit.PRIOR)
    for name, sha in prior['files_sha256'].items():
        if name not in audit.relative.protocol.prior_design.MUTABLE and v3.old.digest(v3.ROOT / name) != sha:
            raise ValueError('Previous immutable source changed: ' + name)
    report, verification = v3.read(audit.REPORT), v3.read(replay.OUTPUT)
    if (verification['audit_sha256'] != v3.old.digest(audit.REPORT)
            or report['signature']['audit_code_sha256'] != v3.old.digest(audit.__file__)
            or verification['verification_code_sha256'] != v3.old.digest(replay.__file__)):
        raise ValueError('Audit/verification source and file digests must match')
    parent_path = v3.ROOT / 'reports/bank_peer_fusion_protocol.json'
    if v3.old.digest(parent_path) != audit.baseline.linear.source.PROTOCOL_SHA256:
        raise ValueError('Original fusion design changed')
    result = design(v3.read(parent_path), audit.relative.protocol.specification(), report, verification)
    result.update(design_code_sha256=v3.old.digest(__file__), prior_state_sha256=audit.PRIOR_SHA256,
                  audit_sha256=v3.old.digest(audit.REPORT), verification_sha256=v3.old.digest(replay.OUTPUT),
                  parent_protocol_sha256=v3.old.digest(parent_path))
    return result


def specification():
    plan = expected()
    if not OUTPUT.exists() or v3.read(OUTPUT) != plan:
        raise ValueError('Exact frozen bounded-offset protocol required')
    return plan


def main():
    if audit.baseline.experiment.stopped():
        return
    plan = expected()
    if OUTPUT.exists():
        if v3.read(OUTPUT) != plan:
            raise ValueError('Preserve completed offset protocol; no overwrite')
    else:
        v3.old.write_json(OUTPUT, plan)
    print(json.dumps({'protocol_sha256': v3.old.digest(OUTPUT), 'planned_new_fits': 1,
                      'absolute_correction_bound': plan['absolute_correction_bound'],
                      'next_unit': plan['next_unit']}), flush=True)


if __name__ == '__main__':
    main()
