"""Frozen learned-fusion design with contiguous past-only prediction blocks."""
from datetime import datetime, timedelta
import json

import audit_bank_peer_fusion as support

experiment = support.experiment
v3 = experiment.v3
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_protocol.json'
CATEGORICAL = ('time_bucket', 'fund_code', 'channel_code', 'same_institution', 'day_of_week')
CORE = CATEGORICAL + (
    'sender_7d_count_log', 'sender_30d_count_log', 'sender_90d_count_log',
    'sender_90d_distinct_recipients_log', 'recipient_90d_count_log',
    'recipient_bank_90d_count_log', 'same_channel_90d_share', 'same_fund_90d_share',
    'same_time_90d_share', 'days_since_sender', 'days_since_recipient',
    'sender_all_count_log', 'sender_all_distinct_recipients_log', 'recipient_all_count_log',
    'recipient_bank_all_count_log', 'same_channel_all_share', 'same_fund_all_share',
    'days_since_first_sender', 'days_since_last_sender_all', 'days_since_last_recipient_all',
    'window_sender_count_log', 'window_sender_distinct_recipients_log',
    'window_pair_count_log', 'window_sender_pair_share', 'window_recipient_count_log',
    'window_recipient_distinct_senders_log', 'window_reciprocal_count_log')


def context_names(names):
    """Avoid monetary aliases such as window mean/max and graph *Amount*."""
    names = tuple(names)
    if len(set(names)) != len(names) or not set(CORE).issubset(names):
        raise ValueError('Missing or duplicated signed context fields')
    return tuple(name for name in names if name in CORE or (
        name.startswith(('v3_', 'v4_', 'v5_')) and 'amount' not in name.casefold()
        and 'net_flow' not in name.casefold()))


def date(value):
    if not isinstance(value, str) or len(value) != 8 or not value.isdigit():
        raise ValueError('Temporal boundaries require YYYYMMDD')
    return datetime.strptime(value, '%Y%m%d').date()


def meta_coverage(blocks, outer, warmup_rows, warmup_positives):
    """Reject overlap, gaps, future scores and inconsistent full-past counts."""
    start, end = date(outer['development_start']), date(outer['fit_end'])
    if end + timedelta(days=1) != start or type(warmup_rows) is not int or warmup_rows <= 0:
        raise ValueError('Invalid outer or warmup boundary')
    if type(warmup_positives) is not int or not 0 <= warmup_positives <= warmup_rows:
        raise ValueError('Invalid warmup positive count')
    used, rows, positives, previous_end = [], 0, 0, None
    for block in blocks:
        a, b = date(block['prediction_start']), date(block['prediction_end'])
        fit_end = date(block['base_fit_end'])
        if (fit_end + timedelta(days=1) != a or b < a or b >= date('20240101')
                or previous_end is not None and previous_end + timedelta(days=1) != a):
            raise ValueError('OOF blocks overlap, have a gap or an invalid fit boundary')
        if (type(block['prediction_rows']) is not int or block['prediction_rows'] <= 0
                or type(block['prediction_positives']) is not int
                or not 0 <= block['prediction_positives'] <= block['prediction_rows']
                or block['base_fit_rows'] != warmup_rows + rows
                or block['base_fit_positives'] != warmup_positives + positives):
            raise ValueError('Full-past temporal block population mismatch')
        if a < start:
            if b >= start:
                raise ValueError('A meta training block includes outer evaluation dates')
            used.append(block)
        previous_end = b
        rows += block['prediction_rows']; positives += block['prediction_positives']
    if not used or date(used[-1]['prediction_end']) != end:
        raise ValueError('No complete past-only meta coverage to outer boundary')
    return {'prediction_blocks': [b['prediction_start'] for b in used],
            'meta_rows': sum(b['prediction_rows'] for b in used),
            'meta_positives': sum(b['prediction_positives'] for b in used),
            'warmup_rows_kept_in_base_and_history': warmup_rows,
            'warmup_positives_kept_in_base': warmup_positives}


def main():
    normal_plan, _, _, _ = experiment.specification()
    audit = v3.read(support.OUTPUT)
    if (audit['code_sha256'] != v3.old.digest(support.__file__)
            or audit['paired_audit_sha256'] != v3.old.digest(support.paired.OUTPUT)):
        raise ValueError('Verified support evidence changed')
    blocks = []
    ids = (None, '2022Q1', '2022Q4', '2023Q2')
    normal_sources = []
    for raw, source in zip(audit['temporal_prediction_blocks'], ids, strict=True):
        block = dict(raw)
        block.update(base_fit_end=(date(raw['prediction_start']) - timedelta(days=1)).strftime('%Y%m%d'),
                     reused_supervised_fold=source)
        if source:
            unit = next(u for u in normal_plan['folds'] if u['fold']['id'] == source)
            block['supervised_record_sha256'] = unit['classifier142_record_sha256']
        else:
            block['supervised_record_sha256'] = None
        blocks.append(block)
    warmup_rows, warmup_positives = audit['initial_month_counts'][0][1:]
    folds = []
    for unit in normal_plan['folds']:
        fold = dict(unit['fold'])
        coverage = meta_coverage(blocks, fold, warmup_rows, warmup_positives)
        if (coverage['meta_rows'] + warmup_rows != unit['fit_rows']
                or coverage['meta_positives'] + warmup_positives
                != unit['positive_rows_not_used_to_fit_normal_reference']):
            raise ValueError('OOF and warmup union differs from all available outer past')
        folds.append({'fold': fold, 'coverage': coverage, 'target_sha256': unit['target_sha256']})
        path = experiment.record_path('peer-normal18', fold)
        normal_sources.append({'fold': fold['id'], 'source_record': path.relative_to(v3.ROOT).as_posix(),
                               'existing_record_sha256': v3.old.digest(path) if path.exists() else None})
    names = context_names(experiment.peer.FEATURE_NAMES)
    history_plan = v3.read(experiment.peer.history.PLAN)
    dependencies = ('scripts/experiment_bank_peer_normal.py', 'scripts/bank_peer_normal.py',
                    'scripts/experiment_bank_peer_context.py', 'scripts/build_bank_peer_context.py',
                    'scripts/experiment_bank_window_history.py', 'scripts/bank_gated_policy.py',
                    'scripts/audit_bank_peer_fusion.py', 'scripts/audit_bank_peer_normal_pair.py')
    plan = {'protocol_id': 'bank-peer-learned-fusion-past-only-20261007',
            'design_code_sha256': v3.old.digest(__file__),
            'support_audit_sha256': v3.old.digest(support.OUTPUT),
            'normal_protocol_sha256': v3.old.digest(experiment.PLAN),
            'peer_protocol_sha256': v3.old.digest(experiment.peer.PLAN),
            'dependencies_sha256': {p: v3.old.digest(v3.ROOT / p) for p in dependencies},
            'targets': normal_plan['targets'], 'development_folds': folds,
            'temporal_prediction_blocks': blocks, 'normal_sources': normal_sources,
            'base_supervised': {'configuration': 'history142', 'algorithm': 'xgboost',
                                'rounds': history_plan['rounds'], 'parameters': history_plan['parameters'],
                                'parameters_source': experiment.peer.history.PLAN.relative_to(v3.ROOT).as_posix(),
                                'parameters_source_sha256': v3.old.digest(experiment.peer.history.PLAN),
                                'fit_sample_rate': 1., 'new_warmup_fit': True,
                                'reuse_completed_outer_models': True},
            'base_normal': {'configuration': 'peer-normal18', 'fit_sample_rate_of_normals': 1.,
                            'normal_only_fit': True, 'retain_positives_in_supervised_and_history': True,
                            'new_warmup_fit': True,
                            'remaining_three_outer_normal_fits_purpose': 'Inputs to learned fusion and strictly past OOF predictions; not the rejected common-OR experiment'},
            'meta_features': {'score_names': ['history142_logit', 'peer_normal18_novelty'],
                              'supervised_clip_epsilon': 1e-6, 'context_names': list(names),
                              'categorical_one_hot': list(CATEGORICAL),
                              'categorical_vocabulary_fit_on': 'meta_training_rows_only',
                              'unknown_category': 'all_zero_one_hot_and_count_in_report',
                              'numeric_scaler_fit_on': 'meta_training_rows_only',
                              'numeric_zero_std_scale': 1., 'keep_reference_absence_flags': True,
                              'raw_amount_inputs_in_meta': False,
                              'base_scores_still_depend_on_amount': True,
                              'never_features': ['label', 'anomaly_type', 'account_identifier', 'outer_future_statistics']},
            'configurations': [
                {'id': 'score-linear', 'hidden_layer_sizes': [], 'context': False},
                {'id': 'context-linear', 'hidden_layer_sizes': [], 'context': True},
                {'id': 'context-mlp32x16', 'hidden_layer_sizes': [32, 16], 'context': True}],
            'meta_training': {'implementation': 'MLPClassifier; an empty hidden layer tuple is the logistic control',
                              'epochs': 40, 'solver': 'adam', 'activation': 'relu', 'batch_size': 4096,
                              'learning_rate_init': .001, 'alpha': .001, 'random_state': 42,
                              'shuffle_within_past_training_only': True, 'early_stopping': False,
                              'tol': 0., 'n_iter_no_change': 41,
                              'sample_rate_of_eligible_oof_rows': 1.,
                              'weights': 'Normalize mean weight to1: negatives share half, observed positive subtypes equally share half; subtype is used only to create past training weights, never as a model input',
                              'warmup': '20210901-20210930 rows92369/positives91 remain in every later base fit and history. They have no earlier trained model and cannot receive honest OOF scores. Do not use in-sample or future-trained substitute scores.'},
            'evaluation': {'primary': 'Original four development populations and all observed subtypes',
                           'controls': ['frozen history142', 'frozen peer194', 'score-linear', 'context-linear'],
                           'policy': 'All distinct inclusive meta-score thresholds; one common threshold for all development folds per candidate; exact integer verification of all four targets; select null on failure',
                           'selection_labels_already_viewed': True, 'independent_validation': False,
                           'probability_calibration_proven': False, 'no_2024_training_or_selection': True},
            'artifacts': {'format': 'Numeric npz only; allow_pickle=False; finite weights, names, scaler and one-hot schema validated',
                          'replay': 'Compare original fitted predictions, exported NumPy forward pass, saved/reloaded forward pass on every development row',
                          'source_identity': 'Bind all original temporal row/target hashes and artifact/code/protocol hashes',
                          'pause': 'Check STOP between epochs/units and preserve optimizer state, permutation/RNG and completed epoch count before resuming; incomplete fit never counts as complete'},
            'stage27_next_unit': '27-16: implement OOF preparation and verify only the2021Q4 warmup block, including its two new base fits. Reuse existing outer models. Meta training is a later short unit.',
            'training_started_at_freeze': False, 'new_models_fit_at_freeze': 0,
            'runtime_model_changed': False, 'operational_release_ready': False,
            'limits': 'Finite exploration after viewed synthetic labels, not a guaranteed improvement or independent fraud validation. First outer past contains no night positives. No type-specific runtime rules or lower targets.'}
    if OUTPUT.exists():
        if v3.read(OUTPUT) != plan:
            raise ValueError('Frozen learned-fusion protocol changed; do not overwrite')
    else:
        v3.old.write_json(OUTPUT, plan)
    print(json.dumps({'stage': 'learned_fusion_protocol_frozen', 'context_fields': len(names),
                      'planned_meta_fits': 12, 'planned_new_base_supervised_fits': 1,
                      'planned_new_normal_fits': 4, 'meta_coverage': [u['coverage'] for u in folds],
                      'protocol_sha256': v3.old.digest(OUTPUT)}), flush=True)


if __name__ == '__main__':
    main()
