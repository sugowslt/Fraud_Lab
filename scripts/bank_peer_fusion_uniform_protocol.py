"""One new loss ablation; preserves the old frozen twelve-fit design."""
import json

import experiment_bank_peer_fusion_mlp as baseline

v3 = baseline.v3
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_uniform_protocol.json'
PRIOR = v3.ROOT / 'data/work-state/stage27-peer-fusion-failure-progress-20261008.json'
PRIOR_SHA256 = '71370893f4f658822064469ceb6f82cb6e93083ca2451a099b5ee134c754d4bf'
MUTABLE = {'docs/model-validation.md', 'data/work-state/resume-20261007.md',
           'data/work-state/remaining-phases.md'}


def uniform_training(original):
    return {**original, 'weights': 'All eligible OOF rows receive sample_weight=1; no class or subtype rebalance'}


def design(parent, control, audit):
    outer = parent['development_folds'][0]
    if (outer['fold']['id'] != '2022Q1' or outer['fold']['fit_end'] != '20211231'
            or outer['fold']['development_start'] != '20220101'
            or outer['fold']['development_end'] != '20220331'
            or control['stage'] != 'completed_context_mlp_first_fold'
            or control['configuration'] != 'context-mlp32x16'
            or control['completed_epochs'] != parent['meta_training']['epochs']
            or control['fit_sample_rate'] != 1. or control['encoded_features'] != 133
            or control['fit_rows'] != outer['coverage']['meta_rows']
            or control['fit_positives'] != outer['coverage']['meta_positives']
            or control['signature']['training'] != parent['meta_training']
            or audit['stage'] != 'first_fold_fusion_failure_audit_completed'
            or audit['input_signature'] != control['signature']
            or audit['targets'] != parent['targets']):
        raise ValueError('Completed same first-fold loss-ablation controls required')
    return {'protocol_id': 'bank-peer-fusion-row-uniform-first-fold-20261008',
            'configuration': 'context-mlp32x16-row-uniform', 'planned_new_fits': 1,
            'outer': outer, 'targets': parent['targets'], 'training': uniform_training(parent['meta_training']),
            'hidden_layer_sizes': [32, 16], 'encoded_features': 133,
            'meta_features': parent['meta_features'], 'fit_sample_rate': 1.,
            'row_weight': 1., 'changed_factor_only': 'sample_weight: past type/class balanced -> all ones',
            'fit_positive_types': control['fit_positive_types'],
            'unseen_fit_positive_types': audit['training_weight_evidence']['unseen_positive_types'],
            'source_mlp_signature': control['signature'],
            'controls': ['history142', 'score-linear', 'context-linear', 'context-mlp32x16'],
            'support_audit_sha256': parent['support_audit_sha256'],
            'expansion_gate': 'No later fits of this setting if saved first-fold night requires more than pooled optimistic550 FP; improvement alone is not common-policy selection',
            'no_new_future_training_or_label_information': True,
            'new_independent_validation': False, 'runtime_model_changed': False,
            'old_protocol_and_unexecuted_fits_preserved': True}


def expected():
    if v3.old.digest(PRIOR) != PRIOR_SHA256:
        raise ValueError('Prior no-fit completion record changed')
    state = v3.read(PRIOR)
    for name, sha in state['files_sha256'].items():
        if name not in MUTABLE and v3.old.digest(v3.ROOT / name) != sha:
            raise ValueError(f'Prior immutable evidence changed: {name}')
    parent_path = v3.ROOT / 'reports/bank_peer_fusion_protocol.json'
    if v3.old.digest(parent_path) != baseline.linear.source.PROTOCOL_SHA256:
        raise ValueError('Original fusion protocol changed')
    control = v3.read(baseline.REPORT)
    audit_path = v3.ROOT / 'reports/bank_peer_fusion_failure_audit.json'
    audit = v3.read(audit_path)
    result = design(v3.read(parent_path), control, audit)
    result.update(design_code_sha256=v3.old.digest(__file__), prior_state_sha256=PRIOR_SHA256,
                  parent_protocol_sha256=v3.old.digest(parent_path),
                  control_record_sha256=v3.old.digest(baseline.REPORT), audit_report_sha256=v3.old.digest(audit_path),
                  dependencies_sha256={name: v3.old.digest(v3.ROOT / name) for name in (
                      'scripts/experiment_bank_peer_fusion_mlp.py', 'scripts/experiment_bank_peer_fusion_context.py',
                      'scripts/experiment_bank_peer_fusion_linear.py', 'scripts/bank_peer_fusion_reuse.py',
                      'scripts/bank_peer_fusion_data.py', 'scripts/verify_bank_peer_fusion_mlp.py',
                      'scripts/experiment_bank_peer_fusion_uniform.py', 'scripts/verify_bank_peer_fusion_uniform.py')})
    return result


def specification():
    result = expected()
    if not OUTPUT.exists() or v3.read(OUTPUT) != result:
        raise ValueError('Exact frozen new uniform-row protocol required')
    return result


def main():
    if baseline.experiment.stopped():
        return
    result = expected()
    if OUTPUT.exists():
        if v3.read(OUTPUT) != result:
            raise ValueError('Preserve existing new protocol; do not overwrite')
    else:
        v3.old.write_json(OUTPUT, result)
    print(json.dumps({'protocol_sha256': v3.old.digest(OUTPUT), 'planned_new_fits': 1,
                      'changed_factor_only': result['changed_factor_only']}), flush=True)


if __name__ == '__main__':
    main()
