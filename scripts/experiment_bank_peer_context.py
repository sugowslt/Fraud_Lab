"""Checkpointed 194-input past-only learning against an immutable 142 control."""
from __future__ import annotations

import argparse
import gc
import json
import sqlite3
import time

import numpy as np
import xgboost as xgb
from threadpoolctl import threadpool_limits

import build_bank_peer_context as builder
import experiment_bank_window_history as history
from bank_joint_policy import verify_counts

v3, deep = history.v3, history.deep
PLAN, STOP, FEATURE_NAMES = builder.PLAN, history.STOP, builder.FEATURE_NAMES
REPORT = v3.ROOT / 'reports/bank_peer_context_selection.json'


def specification():
    plan, parent = builder.specification()
    _, old_parent, control = history.specification()
    v3.old.validate_boundaries(parent)
    if (parent != old_parent or plan['configuration_id'] != 'peer-context-194'
            or plan['parameters']['subsample'] != 1 or plan['parameters']['colsample_bytree'] != 1
            or plan['checkpoint_round_interval'] <= 0):
        raise ValueError('Frozen peer training population or full-data control changed')
    return plan, parent, control


def validate_cache(meta):
    parent = meta['signature']['parent_history']
    if (meta['rows'] != parent['rows'] or meta['shape'] != [parent['rows'], 52]
            or meta['ordered_source_identity_sha256'] != parent['ordered_source_identity_sha256']
            or meta['signature'] != builder.signature(parent)
            or meta['all_available_past_used'] is not True or meta['no_2024_rows_read'] is not True):
        raise ValueError('Peer complete-cache original identity differs')


def augment(data, extra, start, end):
    xf, yf, tf, xd, yd, td, amounts, population = data
    if (extra.ndim != 2 or extra.shape[1] != 52 or xf.shape != (len(yf), 142)
            or xd.shape != (len(yd), 142) or start != len(yf)
            or end - start != len(yd) or not 0 <= start <= end <= len(extra)
            or len(tf) != len(yf) or len(td) != len(yd)):
        raise ValueError('Peer/control temporal population mismatch')
    if not np.isfinite(extra[:start]).all() or not np.isfinite(extra[start:end]).all():
        raise ValueError('Nonfinite used peer extension')
    return (np.concatenate((xf, extra[:start]), axis=1), yf, tf,
            np.concatenate((xd, extra[start:end]), axis=1), yd, td, amounts, population)


def dataset(fold, meta, control):
    validate_cache(meta)
    parent_meta = meta['signature']['parent_history']
    data, fine_record = history.dataset(fold, parent_meta, control)
    control_record = v3.read(history.record_path(fold))
    control_plan = v3.read(history.PLAN)
    v3.old.verify_resume(history.signature(fold, parent_meta, data, control_plan, fine_record), control_record)
    if (control_record['stage'] != 'completed_window_history_unit'
            or control_record['completed_rounds'] != control_plan['rounds']
            or not control_record['serialized_predictions_verified'] or control_record['fit_sample_rate'] != 1.0):
        raise ValueError('Completed full-past 142 control required')
    for item in ('artifact', 'score'):
        if v3.old.digest(v3.ROOT / control_record[item + '_path']) != control_record[item + '_sha256']:
            raise ValueError('Frozen 142 control changed')
    con = sqlite3.connect(f'file:{v3.old.base.CACHE / "stage.sqlite"}?mode=ro', uri=True)
    try:
        start = con.execute('SELECT COUNT(*) FROM events WHERE event_date<?', (fold['development_start'],)).fetchone()[0]
        end = con.execute('SELECT COUNT(*) FROM events WHERE event_date<=?', (fold['development_end'],)).fetchone()[0]
    finally:
        con.close()
    extra = np.load(builder.CACHE / 'extra.npy', mmap_mode='r')
    if tuple(extra.shape) != tuple(meta['shape']):
        raise ValueError('Peer feature completion shape mismatch')
    return augment(data, extra, start, end), control_record


def signature(fold, meta, data, plan, control_record):
    xf, yf, tf, xd, yd, td, _, population = data
    config = {'id': plan['configuration_id'], 'algorithm': 'xgboost',
              'rounds': plan['rounds'], 'parameters': plan['parameters']}
    base_meta = meta['signature']['parent_history']['signature']['base_context']
    base = v3.unit_signature(fold, config, base_meta, xf, yf, tf, xd, yd, td, population)
    if (base['target_sha256'] != control_record['signature']['base']['target_sha256']
            or base['population'] != control_record['signature']['base']['population']):
        raise ValueError('Peer and 142 control original targets/population differ')
    return {'base': base, 'feature_names': list(FEATURE_NAMES),
            'protocol_sha256': v3.old.digest(PLAN), 'code_sha256': v3.old.digest(__file__),
            'preparation_signature': meta['signature'], 'peer_sha256': meta['extra_sha256'],
            'checkpoint_code_sha256': v3.old.digest(deep.__file__),
            'control_code_sha256': v3.old.digest(history.__file__),
            'control_record_sha256': v3.old.digest(history.record_path(fold))}


def record_path(fold):
    return v3.ROOT / 'reports' / f"bank_peer_context_{fold['id']}.json"


def run(fold_id):
    started = time.monotonic()
    plan, parent, control = specification()
    if STOP.exists() and v3.read(STOP).get('stop') is True:
        print(json.dumps({'stage': 'peer_stopped_before_fit'}), flush=True)
        return False
    fold = next(f for f in parent['selection_folds'] if f['id'] == fold_id)
    if not (builder.CACHE / 'complete.json').exists():
        raise ValueError('Verified prepared peer cache required; no implicit rebuild')
    meta = builder.prepare()
    data, control_record = dataset(fold, meta, control)
    expected = signature(fold, meta, data, plan, control_record)
    xf, yf, tf, xd, yd, td, _, _ = data
    output = v3.ROOT / 'models/bank_window_candidates/peer-context-194' / fold_id
    output.mkdir(parents=True, exist_ok=True)
    artifact, checkpoint = output / 'model.ubj', output / 'checkpoint.ubj'
    scores, path = builder.CACHE / f'{fold_id}-scores.npy', record_path(fold)
    record = v3.read(path) if path.exists() else {
        'stage': 'prepared', 'signature': expected, 'fit_rows': len(yf), 'development_rows': len(yd),
        'fit_sample_rate': 1.0, 'completed_rounds': 0, 'training_segments': [],
        'runtime_model_changed': False, 'operational_release_ready': False}
    v3.old.verify_resume(expected, record)
    if 'artifact_sha256' not in record:
        model = history.restore_checkpoint(record, checkpoint, plan['rounds'])
        completed = record['completed_rounds']
        if completed < plan['rounds']:
            if STOP.exists() and v3.read(STOP).get('stop') is True:
                v3.old.write_json(path, record)
                return False
            v3.old.write_json(path, record)
            print(json.dumps({'stage': 'peer_context_fit_started', 'fold': fold_id,
                              'rows': len(yf), 'features': xf.shape[1], 'start_round': completed}), flush=True)
            feature_types = ['c' if i in (2, 3) else 'q' for i in range(len(FEATURE_NAMES))]
            matrix = xgb.QuantileDMatrix(xf, label=yf, max_bin=plan['parameters']['max_bin'],
                                        feature_types=feature_types, enable_categorical=True, nthread=8)
            callback = deep.Checkpoint(record, path, checkpoint, plan['rounds'], plan['checkpoint_round_interval'])
            fit_started = time.monotonic()
            model = xgb.train(plan['parameters'], matrix, num_boost_round=plan['rounds'] - completed,
                              xgb_model=model, callbacks=[callback])
            record['training_segments'].append({'start_round': completed, 'end_round': model.num_boosted_rounds(),
                                               'seconds': round(time.monotonic() - fit_started, 3)})
            del matrix
        record['completed_rounds'] = model.num_boosted_rounds()
        if record['completed_rounds'] != plan['rounds']:
            record['stage'] = 'paused_training'
            v3.old.write_json(path, record)
            return False
        initial = model.inplace_predict(xd)
        model.save_model(artifact)
        v3.old.save_scores(scores, initial)
        record.update(stage='fitted', artifact_path=artifact.relative_to(v3.ROOT).as_posix(),
                      artifact_sha256=v3.old.digest(artifact), score_path=scores.relative_to(v3.ROOT).as_posix(),
                      score_sha256=v3.old.digest(scores))
        v3.old.write_json(path, record)
    if v3.old.digest(artifact) != record['artifact_sha256'] or v3.old.digest(scores) != record['score_sha256']:
        raise ValueError('Peer artifact or score checksum changed')
    model = xgb.Booster()
    model.load_model(artifact)
    actual = model.inplace_predict(xd)
    if model.num_boosted_rounds() != plan['rounds'] or not np.array_equal(actual, np.load(scores)):
        raise ValueError('Peer serialized predictions differ')
    measured = history.diagnostic(yd, td, actual, plan['targets'])
    record.update(stage='completed_peer_context_unit', **measured, serialized_predictions_verified=True,
                  seconds=round(time.monotonic() - started, 3))
    v3.old.write_json(path, record)
    print(json.dumps({'stage': record['stage'], 'fold': fold_id, 'ap': record['ap'],
                      'precision': record['diagnostic']['precision'], 'recall': record['diagnostic']['recall']}), flush=True)
    return True


def select():
    plan, parent, control = specification()
    meta = builder.prepare()
    labels, kinds, scores, controls, colds, evidence, offsets = [], [], [], [], [], [], {}
    offset = 0
    for fold in parent['selection_folds']:
        data, baseline = dataset(fold, meta, control)
        record = v3.read(record_path(fold))
        v3.old.verify_resume(signature(fold, meta, data, plan, baseline), record)
        if record['stage'] != 'completed_peer_context_unit' or not record['serialized_predictions_verified']:
            raise ValueError('Four completed peer units required')
        for item in ('artifact', 'score'):
            if v3.old.digest(v3.ROOT / record[item + '_path']) != record[item + '_sha256']:
                raise ValueError('Peer selection evidence changed')
        score, old_score = (np.load(v3.ROOT / unit['score_path']) for unit in (record, baseline))
        if any(s.shape != data[4].shape or not np.isfinite(s).all() or not ((s >= 0) & (s <= 1)).all() for s in (score, old_score)):
            raise ValueError('Peer/control score population or range differs')
        labels.append(data[4]); kinds.append(data[5]); scores.append(score); controls.append(old_score)
        colds.append(data[3][:, 86] == 1)
        offsets[fold['id']] = [offset, offset + len(score)]
        offset += len(score)
        evidence.append({'fold': fold['id'], 'signature': record['signature'],
                         'artifact_sha256': record['artifact_sha256'], 'score_sha256': record['score_sha256']})
        del data
        gc.collect()
    y, t, s, baseline, cold = map(np.concatenate, (labels, kinds, scores, controls, colds))
    measured, control_measured = (history.diagnostic(y, t, value, plan['targets']) for value in (s, baseline))
    search = v3.eligible_policy(y, t, s, plan['targets'])
    selected = v3.old.evaluate(y, t, s >= search['selected']['threshold']) if search['selected'] else None
    if selected:
        verify_counts(y, t, s >= search['selected']['threshold'], selected, plan['targets'])
    flag = s >= measured['policy']['threshold'] if measured['policy']['feasible'] else np.zeros(len(y), dtype=bool)
    baseline_flag = baseline >= control_measured['policy']['threshold'] if control_measured['policy']['feasible'] else np.zeros(len(y), dtype=bool)
    added, removed = flag & ~baseline_flag, baseline_flag & ~flag
    report = {'stage': 'peer_context_pooled_selection_completed', 'plan_sha256': v3.old.digest(PLAN),
              'code_sha256': v3.old.digest(__file__), 'evidence': evidence, 'rows': len(y), 'positives': int(y.sum()),
              **measured, 'history_control': control_measured, 'search': search, 'selected_policy': search['selected'],
              'selected_evaluation': selected,
              'cold_start_positives': int(((y == 1) & cold).sum()),
              'cold_start_detected': int(((y == 1) & cold & flag).sum()),
              'changes_vs_control': {'additional_true_alerts': int(((y == 1) & added).sum()),
                                     'lost_true_alerts': int(((y == 1) & removed).sum()),
                                     'additional_false_alerts': int(((y == 0) & added).sum()),
                                     'removed_false_alerts': int(((y == 0) & removed).sum())},
              'folds': {key: v3.old.evaluate(y[a:b], t[a:b], flag[a:b]) for key, (a, b) in offsets.items()},
              'measured_research_targets_passed': selected is not None, 'runtime_model_changed': False,
              'operational_release_ready': False, 'evaluation_limit': plan['evaluation_limit']}
    v3.old.write_json(REPORT, report)
    print(json.dumps({'stage': report['stage'], 'selected_policy': report['selected_policy'],
                      'diagnostic': measured['diagnostic'], 'control': control_measured['diagnostic'],
                      'cold_start_detected': report['cold_start_detected']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--fold')
    action.add_argument('--select', action='store_true')
    action.add_argument('--all', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=8):
        if args.select:
            select()
        elif args.all:
            for fold in specification()[1]['selection_folds']:
                if not run(fold['id']):
                    raise SystemExit(0)
                gc.collect()
            select()
        else:
            run(args.fold)
