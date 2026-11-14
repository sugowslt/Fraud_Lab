"""Freeze a past-only global intercept plus separately bounded context candidate."""
import json

import experiment_bank_peer_fusion_offset as source

v3 = source.v3
PRIOR = v3.ROOT / 'data/work-state/stage27-peer-fusion-offset-mechanism-progress-20261008.json'
PRIOR_SHA256 = 'c73e402483894299df9f5e9fcaf7bf5df9fdb9bdc33d6e680183ae8ac2da1e92'
MUTABLE = {'docs/model-validation.md', 'data/work-state/resume-20261007.md',
           'data/work-state/remaining-phases.md'}
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_calibrated_protocol.json'
RUNNER = v3.ROOT / 'scripts/experiment_bank_peer_fusion_calibrated.py'
SOLVER = {'bracket': [-32., 32.], 'xtol': 1e-10, 'rtol': 1e-12, 'maxiter': 100,
          'normalized_gradient_tolerance': 1e-10}


def expected():
    if v3.old.digest(PRIOR) != PRIOR_SHA256:
        raise ValueError('Previous mechanism completion changed')
    prior = v3.read(PRIOR)
    for name, sha in prior['files_sha256'].items():
        if name not in MUTABLE and v3.old.digest(v3.ROOT / name) != sha:
            raise ValueError('Previous immutable source changed: ' + name)
    old = source.protocol.specification()
    return {'protocol_id': 'bank-peer-fusion-global-intercept-bounded-context-20261008',
            'configuration': 'context-xgb-calibrated50', 'planned_research_candidate_fits': 1,
            'scalar_component_fits': 1, 'conditional_tree_component_fits': 1,
            'prior_state_sha256': PRIOR_SHA256, 'design_code_sha256': v3.old.digest(__file__),
            'runner_code_sha256': v3.old.digest(RUNNER),
            'source_protocol_sha256': v3.old.digest(source.protocol.OUTPUT),
            'outer': old['outer'], 'targets': old['targets'],
            'numeric_names': old['numeric_names'], 'category_names': old['category_names'],
            'encoded_features': 123, 'eligible_past_oof_row_rate': 1.,
            'warmup_rows_kept_not_fabricated_oof': 92369,
            'parameters': dict(source.protocol.PARAMETERS), 'rounds': 50,
            'solver': dict(SOLVER), 'scalar_objective': 'Past weighted binary logistic loss only',
            'scalar_inputs': 'Original aligned float32 history142 margin and original native float32 weights promoted to float64; labels from past OOF only',
            'scalar_uniqueness': 'Both binary classes and strictly positive weights; positive Hessian and normalized gradient residual checked at unique convex root',
            'no_bracket_expansion': True, 'no_future_label_tuning': True,
            'support_gate': 'Before tree fit, audit every finite float32 cut in all123 past features, whole ties, both Hessians>=10, clipped weights and lambda10; require gain>1e-5',
            'support_audit_is_not_exact_native_histogram': True,
            'training_margin': 'float32(float64(original_float32_margin)+b) in a NEW DMatrix, never mutation after prediction',
            'inference_formula_version': 1,
            'inference_formula': 'expit(float64(original_float32_margin)+float64(b)+float64(native_zero_margin_tree_output))',
            'context_absolute_bound': 1., 'numeric_tolerance': 1e-5,
            'scalar_separate_from_context_bound': True,
            'not_a_real_fraud_probability_calibration': True,
            'checkpoint': 'Scalar once, processor numeric npz, every completed UBJ round; bind source heads, rows, scalar, processor and protocol; no repeated completed fit',
            'evaluation': 'Same viewed first-fold labels, all subtypes, direct lost/recovered detections, inclusive night necessary bound; no operating policy selection',
            'expansion_gate': 'No automatic later-fold fit; block when actual night12 minimum FP exceeds original pooled optimistic550',
            'unseen_first_fit_positive_types': ['4.0', '7.0'],
            'independent_validation': False, 'runtime_model_changed': False,
            'operational_release_ready': False,
            'official_documentation': {
                'solver': 'https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.brentq.html',
                'margin': 'https://xgboost.readthedocs.io/en/stable/tutorials/intercept.html',
                'gain': 'https://github.com/dmlc/xgboost/blob/v3.4.1/src/tree/param.h'}}


def specification():
    plan = expected()
    if not OUTPUT.exists() or v3.read(OUTPUT) != plan:
        raise ValueError('Exact predeclared global-intercept context protocol required')
    return plan


def main():
    if source.baseline.experiment.stopped():
        return
    plan = expected()
    if OUTPUT.exists():
        if v3.read(OUTPUT) != plan:
            raise ValueError('Preserve declared calibrated protocol; no overwrite')
    else:
        v3.old.write_json(OUTPUT, plan)
    print(json.dumps({'protocol_sha256': v3.old.digest(OUTPUT),
                      'planned_research_candidate_fits': 1, 'tree_fit_requires_past_support': True}), flush=True)


if __name__ == '__main__':
    main()
