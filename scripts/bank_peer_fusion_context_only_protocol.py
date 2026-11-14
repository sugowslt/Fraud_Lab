"""Declare one controlled ablation: fixed supervised offset, no duplicate split input."""
import json

import bank_peer_fusion_calibrated_diagnostic_protocol as prior
import audit_bank_peer_fusion_calibrated as audit
import verify_bank_peer_fusion_calibrated_audit as direct
import verify_bank_peer_fusion_calibrated_thresholds as thresholds

candidate, v3 = prior.candidate, prior.v3
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_context_only_protocol.json'


def allowed_features(names):
    if (len(names) != 123 or len(set(names)) != 123 or names[0] != 'history142_logit'
            or names[1] != 'peer_normal18_novelty'):
        raise ValueError('Original ordered123 input schema and both score sources required')
    return names[1:]


def expected():
    diagnostic = prior.specification()
    original = candidate.protocol.specification()
    report, verified, cut = v3.read(audit.REPORT), v3.read(direct.OUTPUT), v3.read(thresholds.OUTPUT)
    if (report['stage'] != 'calibrated_ranking_path_audit_completed' or report['new_models_fit'] != 0
            or report['protocol_sha256'] != v3.old.digest(prior.OUTPUT)
            or verified['audit_sha256'] != v3.old.digest(audit.REPORT)
            or verified['verification_code_sha256'] != v3.old.digest(direct.__file__)
            or cut['audit_sha256'] != v3.old.digest(audit.REPORT)
            or cut['verification_code_sha256'] != v3.old.digest(thresholds.__file__)
            or cut['case_verification_sha256'] != v3.old.digest(direct.OUTPUT)
            or report['tree_structure']['root_features'] != {'history142_logit': 50}
            or not cut['base_scalar_all_alert_flags_exact']):
        raise ValueError('Signed actual all-tree ranking/threshold diagnosis required')
    record = v3.read(candidate.REPORT)
    processor = candidate.source.load_processor(candidate.PROCESSOR, record['processor_sha256'])
    full_names = candidate.source.feature_names(processor)
    selected = allowed_features(full_names)
    supported = sum(record['past_support']['fields'][name]['positive_gain_splits'] for name in selected)
    if supported <= 0:
        raise ValueError('No existing past split support outside supervised score; do not fit')
    return {'protocol_id': 'bank-peer-fusion-fixed-offset-context-only-ablation-20261009',
        'configuration': 'context-xgb-no-base-split50', 'design_code_sha256': v3.old.digest(__file__),
        'source_diagnostic_protocol_sha256': v3.old.digest(prior.OUTPUT),
        'source_calibrated_protocol_sha256': v3.old.digest(candidate.protocol.OUTPUT),
        'audit_sha256': v3.old.digest(audit.REPORT), 'verification_sha256': v3.old.digest(direct.OUTPUT),
        'threshold_verification_sha256': v3.old.digest(thresholds.OUTPUT),
        'source_candidate_record_sha256': v3.old.digest(candidate.REPORT),
        'source_scalar_path': record['scalar_path'], 'source_scalar_sha256': record['scalar_sha256'],
        'source_processor_path': record['processor_path'], 'source_processor_sha256': record['processor_sha256'],
        'outer': original['outer'], 'targets': original['targets'],
        'all_original_numeric_names': original['numeric_names'],
        'category_names': original['category_names'], 'all_encoded_feature_names': full_names,
        'tree_feature_names': selected, 'tree_column_indices': list(range(1, 123)),
        'tree_feature_count': 122, 'original_input_feature_count': 123,
        'supervised_score_retained_as_mandatory_offset': True,
        'normal_novelty_and_all_other_context_inputs_retained': True,
        'hypothesis': 'All50 roots repeatedly re-split the fixed supervised score; exclude its duplicate split input to test context correction while retaining the complete supervised score in the offset',
        'input_ablation_not_proven_cause_or_performance_improvement': True,
        'parameters': dict(original['parameters']), 'rounds': 50,
        'eligible_past_oof_row_rate': 1., 'original_native_type_balanced_weights': True,
        'reuse_frozen_scalar_without_refit': True, 'scalar_component_new_fits': 0,
        'planned_research_candidate_fits': 1, 'tree_component_new_fits': 1,
        'existing_past_positive_non_score_splits': supported,
        'before_tree_fit': 'Confirm same123 original inputs/raw margin/scalar/native weights and encode exactly selected122 columns; recalculate native past split support, no tree fit if unsupported',
        'new_adapter_contract': 'Original95 numeric/5 categories and frozen processor remain required; a new versioned column-selection adapter and strict122-feature model validator are mandatory; do not loosen original123 validator',
        'inference_formula': original['inference_formula'], 'inference_formula_version': 1,
        'numeric_tolerance': 1e-5, 'context_absolute_bound': 1.,
        'checkpoint': 'Every completed round; bind original inputs/margin/heads/scalar/processor/selection manifest/new model version; completed model must not fit again',
        'comparison': 'Same viewed first-fold population, original/scalar/full123 controls, all types, every positive/normal alert change and all four original goals; no future fit/early stopping/tuning',
        'expansion_gate': 'No automatic later-fold expansion or runtime adoption; original night pooled optimistic550 necessary condition alone never proves targets',
        'unseen_first_fit_positive_types': ['4.0', '7.0'], 'warmup_rows_kept_not_fabricated_oof': 92369,
        'independent_fraud_validation': False, 'common_policy_selected': False,
        'runtime_model_changed': False, 'operational_release_ready': False,
        'learning_started_by_this_declaration': False, 'next_unit': '27-32, internal to large27'}


def specification():
    plan = expected()
    if not OUTPUT.exists() or v3.read(OUTPUT) != plan:
        raise ValueError('Exact predeclared fixed-offset context-only ablation required')
    return plan


def main():
    if candidate.baseline.experiment.stopped():
        return
    plan = expected()
    if OUTPUT.exists():
        if v3.read(OUTPUT) != plan:
            raise ValueError('Preserve declared context-only ablation')
    else:
        v3.old.write_json(OUTPUT, plan)
    print(json.dumps({'protocol_sha256': v3.old.digest(OUTPUT), 'tree_features': 122,
        'all_original_inputs_retained': True, 'planned_research_candidate_fits': 1, 'new_fits_in_declaration': 0}), flush=True)


if __name__ == '__main__':
    main()
