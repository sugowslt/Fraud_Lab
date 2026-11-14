"""Freeze no-fit split diagnostics and a separate numeric composition contract."""
import json

import experiment_bank_peer_fusion_offset as candidate

v3 = candidate.v3
PRIOR = v3.ROOT / 'data/work-state/stage27-peer-fusion-offset-progress-20261008.json'
PRIOR_SHA256 = '2316b2c492dcd3bc4ce7d3be610e0f580523269273181f76812dabdeed4295f2'
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_offset_diagnostic_protocol.json'
SNAPSHOTS = (0, 24, 49)
SOURCES = {
    'gain_and_clipping': 'https://raw.githubusercontent.com/dmlc/xgboost/v3.4.1/src/tree/param.h',
    'logistic_derivatives': 'https://raw.githubusercontent.com/dmlc/xgboost/v3.4.1/src/objective/regression_loss.h',
    'sample_weight_application': 'https://raw.githubusercontent.com/dmlc/xgboost/v3.4.1/src/objective/regression_obj.cu',
    'base_margin': 'https://xgboost.readthedocs.io/en/stable/tutorials/intercept.html'}


def expected():
    if v3.old.digest(PRIOR) != PRIOR_SHA256:
        raise ValueError('Previous rejected-offset completion changed')
    prior = v3.read(PRIOR)
    for name, sha in prior['files_sha256'].items():
        if name not in candidate.relative.protocol.prior_design.MUTABLE and v3.old.digest(v3.ROOT / name) != sha:
            raise ValueError('Previous immutable offset evidence changed: ' + name)
    if not prior['candidate_result']['candidate_rejected'] or prior['new_research_models_fit'] != 1:
        raise ValueError('Preserved actual rejection required')
    return {'protocol_id': 'bank-peer-fusion-offset-no-fit-mechanism-numerics-20261008',
            'prior_state_sha256': PRIOR_SHA256, 'protocol_code_sha256': v3.old.digest(__file__),
            'planned_new_fits': 0, 'past_root_snapshots_before_completed_trees': list(SNAPSHOTS),
            'candidate_record_sha256': v3.old.digest(candidate.REPORT),
            'source_checkpoint_sha256': prior['files_sha256'][candidate.CHECKPOINT.relative_to(v3.ROOT).as_posix()],
            'source_processor_sha256': prior['files_sha256'][candidate.PROCESSOR.relative_to(v3.ROOT).as_posix()],
            'fit_scope': 'All307971 eligible past OOF only, native float32 labels/weights/probabilities; no development-label split calculations',
            'split_scope': 'Every distinct finite float32 threshold of all123 encoded columns, ties together; valid children H>=10; float64 cumulative sums of native-rounded gradients/Hessians',
            'split_limit': 'Three declared snapshots only; diagnostic superset of histogram cuts, not exact replay of native bin construction/reduction or all50 rounds',
            'root_gain': 'w=clip(-G/(H+lambda),-max_delta_step,+max_delta_step); gain=-(2*G*w+(H+lambda)*w*w); split=left+right-parent',
            'unrestricted_reference': 'Same past derivatives/cuts with max_delta_step0 only as analytical loss reference; not a fitted model or new proposed setting',
            'same_saturated_child_proof': 'When parent and both children use the same clipped weight1, split gain=-lambda=-10; eta is applied after tree structure',
            'inference_contract_version': 1,
            'new_formula': 'sigmoid(float64(explicit_aligned_float32_base_margin)+float64(native_zero_margin_tree_output))',
            'margin_validation': 'Required explicit finite aligned native float32 history142_logit; validate row/version binding before constructing a separate internal zero-margin DMatrix',
            'numeric_tolerance': 1e-5, 'absolute_correction_bound': 1.,
            'leaf_reference': 'Native per-row leaf IDs with stored float32 leaf values summed in float64; verifies tree-only error and actual correction bound',
            'same_matrix_margin_mutation': False,
            'new_scores_separate_from_original_native_scores': True,
            'verification': 'Full original checkpoint/processor reload new-composition scores exact; retain native scores/failure; compare diagnostics/exchanges/bound without selecting policy',
            'new_numeric_contract_not_old_contract_success': True,
            'no_new_ranking_capacity_from_reusing_same_trees': True,
            'old_protocol_tolerance_or_source_changed': False,
            'independent_fraud_validation': False, 'common_policy_selected': False,
            'runtime_model_changed': False, 'operational_release_ready': False,
            'official_sources': SOURCES}


def specification():
    plan = expected()
    if not OUTPUT.exists() or v3.read(OUTPUT) != plan:
        raise ValueError('Exact no-fit mechanism/numerics protocol required')
    return plan


def main():
    if candidate.baseline.experiment.stopped():
        return
    plan = expected()
    if OUTPUT.exists():
        if v3.read(OUTPUT) != plan:
            raise ValueError('Preserve declared no-fit diagnostic protocol')
    else:
        v3.old.write_json(OUTPUT, plan)
    print(json.dumps({'protocol_sha256': v3.old.digest(OUTPUT), 'planned_new_fits': 0,
                      'past_snapshots': list(SNAPSHOTS), 'new_inference_contract_version': 1}), flush=True)


if __name__ == '__main__':
    main()
