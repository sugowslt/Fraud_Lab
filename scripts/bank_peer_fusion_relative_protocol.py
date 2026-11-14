"""One first-fold input ablation; keeps original type-balanced training."""
import json

import bank_peer_fusion_uniform_protocol as prior_design
import experiment_bank_peer_fusion_uniform as uniform

baseline, v3 = prior_design.baseline, prior_design.v3
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_relative_protocol.json'
PRIOR = v3.ROOT / 'data/work-state/stage27-peer-fusion-uniform-progress-20261008.json'
PRIOR_SHA256 = '3815119d02b68bcaea34e9041382dfa9bfc4beeaad004d81a3a11d7725642995'
OMITTED = tuple(f'v5_{scope}_{suffix}' for scope in ('peer_all_windows', 'peer_same_hour_windows')
                for suffix in ('history_count_log', 'count_log_mean', 'count_log_std',
                               'parties_log_mean', 'parties_log_std'))


def selected_names(names):
    if len(names) != 105 or len(set(names)) != 105 or not set(OMITTED).issubset(names):
        raise ValueError('Original105 named numeric inputs and exactly ten declared fields required')
    retained = [name for name in names if name not in OMITTED]
    required = {f'v5_{scope}_{suffix}' for scope in ('peer_all_windows', 'peer_same_hour_windows')
                for suffix in ('cold', 'count_log_zscore', 'parties_log_zscore')}
    if len(retained) != 95 or not required.issubset(retained):
        raise ValueError('Retained relative deviations and absence flags required')
    return retained


def design(parent, control, audit):
    # Reuse only the already signed check of unchanged first-fold controls.
    prior_design.design(parent, control, audit)
    schema = control['signature']['input_preparation_signature']
    names = selected_names(schema['numeric_names'])
    if schema['category_names'] != parent['meta_features']['categorical_one_hot']:
        raise ValueError('Same original categorical inputs required')
    return {'protocol_id': 'bank-peer-fusion-relative-input-first-fold-20261008',
            'configuration': 'context-mlp32x16-relative', 'planned_new_fits': 1,
            'outer': parent['development_folds'][0], 'targets': parent['targets'],
            'training': parent['meta_training'], 'hidden_layer_sizes': [32, 16],
            'source_numeric_names': schema['numeric_names'], 'numeric_names': names,
            'category_names': schema['category_names'], 'omitted_numeric_names': list(OMITTED),
            'numeric_features': 95, 'encoded_features': 123, 'fit_sample_rate': 1.,
            'fit_positive_types': control['fit_positive_types'], 'unseen_fit_positive_types': ['4.0', '7.0'],
            'source_mlp_signature': control['signature'], 'support_audit_sha256': parent['support_audit_sha256'],
            'changed_factor': 'Only declared ten cumulative population levels omitted in this candidate; original type-balanced weights retained',
            'preprocessing': 'Compute same original past-only105 statistics, then select the retained95; preserve same past vocabularies',
            'numeric_export_version': 3, 'controls': ['history142', 'score-linear', 'context-linear',
                                                    'context-mlp32x16', 'context-mlp32x16-row-uniform'],
            'initialization_limit': 'Same seed and hidden widths; narrower input layer changes fan-in and random draws, so this is not a universal causal attribution',
            'expansion_gate': 'Do not fit this setting in later folds if fixed first-fold night needs more than pooled optimistic550 FP; first-fold improvement is not common-policy selection',
            'original_rows_history_full_caches_and_models_preserved': True,
            'future_statistics_or_labels_used_for_preprocessing': False,
            'independent_validation': False, 'runtime_model_changed': False}


def expected():
    if v3.old.digest(PRIOR) != PRIOR_SHA256:
        raise ValueError('Completed uniform ablation record changed')
    state = v3.read(PRIOR)
    for name, sha in state['files_sha256'].items():
        if name not in prior_design.MUTABLE and v3.old.digest(v3.ROOT / name) != sha:
            raise ValueError(f'Previous immutable evidence changed: {name}')
    parent_path = v3.ROOT / 'reports/bank_peer_fusion_protocol.json'
    if v3.old.digest(parent_path) != baseline.linear.source.PROTOCOL_SHA256:
        raise ValueError('Original frozen fusion design changed')
    control = v3.read(baseline.REPORT)
    audit_path = v3.ROOT / 'reports/bank_peer_fusion_failure_audit.json'
    result = design(v3.read(parent_path), control, v3.read(audit_path))
    result.update(design_code_sha256=v3.old.digest(__file__), prior_state_sha256=PRIOR_SHA256,
                  parent_protocol_sha256=v3.old.digest(parent_path),
                  weighted_control_record_sha256=v3.old.digest(baseline.REPORT),
                  uniform_control_record_sha256=v3.old.digest(uniform.REPORT),
                  audit_report_sha256=v3.old.digest(audit_path),
                  dependencies_sha256={name: v3.old.digest(v3.ROOT / name) for name in (
                      'scripts/experiment_bank_peer_fusion_mlp.py', 'scripts/experiment_bank_peer_fusion_context.py',
                      'scripts/experiment_bank_peer_fusion_linear.py', 'scripts/bank_peer_fusion_reuse.py',
                      'scripts/bank_peer_fusion_data.py', 'scripts/bank_peer_fusion_uniform_protocol.py',
                      'scripts/experiment_bank_peer_fusion_uniform.py', 'scripts/verify_bank_peer_fusion_mlp.py',
                      'scripts/experiment_bank_peer_fusion_relative.py', 'scripts/verify_bank_peer_fusion_relative.py')})
    return result


def specification():
    result = expected()
    if not OUTPUT.exists() or v3.read(OUTPUT) != result:
        raise ValueError('Exact new frozen relative-input protocol required')
    return result


def main():
    if baseline.experiment.stopped():
        return
    result = expected()
    if OUTPUT.exists():
        if v3.read(OUTPUT) != result:
            raise ValueError('Preserve completed protocol; do not overwrite')
    else:
        v3.old.write_json(OUTPUT, result)
    print(json.dumps({'protocol_sha256': v3.old.digest(OUTPUT), 'planned_new_fits': 1,
                      'numeric_features': 95, 'encoded_features': 123}), flush=True)


if __name__ == '__main__':
    main()
