"""27-52: frozen recent-inflow inputs, matched unweighted142/148 native fits."""
from __future__ import annotations
import argparse
import gc
import hashlib
import itertools
import json
import platform
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import bank_recent_inflow_features as features
import bank_xgb_balanced_types as parent
from bank_joint_policy import search as goal_search
from select_bank_mechanism_policy import array_digest

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/'data/.bank-recent-inflow-cache'
OUTPUT = ROOT/'models/bank_window_candidates/xgb-recent-inflow'
PLAN = ROOT/'reports/bank_recent_inflow_protocol.json'
FREEZE = ROOT/'reports/bank_recent_inflow_code_freeze.json'
SELECTION = ROOT/'reports/bank_recent_inflow_selection.json'
REPORT = ROOT/'reports/bank_recent_inflow_evaluation.json'
PAUSE = ROOT/'data/work-state/stage27-recent-inflow-pause.json'
read, write, digest, emit = parent.read, parent.write, parent.digest, parent.emit
BASE_NAMES = list(parent.primary.original.FEATURE_NAMES)
NAMES = BASE_NAMES + list(features.FEATURE_NAMES)
CODE_FILES = ['scripts/bank_recent_inflow_features.py', 'scripts/bank_xgb_recent_inflow.py',
              'scripts/verify_bank_recent_inflow.py', 'tests/test_bank_recent_inflow.py']


def stopped():
    for path in (ROOT/'data/work-state/stage27-stop-training.json', PAUSE):
        if path.exists():
            value = read(path)['stop']
            if not isinstance(value, bool): raise ValueError('STOP must be boolean')
            if value: return True
    return False


def require_running():
    if stopped(): raise RuntimeError('STOP: preserve committed state')


def guard(files):
    bad = [name for name, value in files.items() if digest(ROOT/name) != value]
    if bad: raise ValueError(f'Immutable evidence changed: {bad}')
    return len(files)


def save(path, array):
    tmp = path.with_suffix('.tmp.npy')
    with tmp.open('wb') as stream: np.save(stream, array, allow_pickle=False)
    tmp.replace(path)


def freeze():
    require_running()
    evidence = read(ROOT/'data/work-state/stage27-bank-observable-progress-20261012.json')
    payload = {'stage': '27-52_code_frozen_before_results', 'files_sha256':
        {name: digest(ROOT/name) for name in CODE_FILES}, 'parent_progress_sha256':
        digest(ROOT/'data/work-state/stage27-bank-observable-progress-20261012.json'),
        'design_sha256': digest(ROOT/'data/work-state/stage27-recent-inflow-learning-next-20261012.md'),
        'parent_signatures_verified': guard(evidence['files_sha256']),
        'prior_research_fits_total': 79, 'maximum_new_research_fits': 4,
        'new_research_fits': 0, 'environment': {'python': platform.python_version(),
          'numpy': np.__version__, 'xgboost': xgb.__version__}}
    if FREEZE.exists():
        if read(FREEZE) != payload: raise ValueError('Preserve existing code freeze')
    else: write(FREEZE, payload)
    emit(stage='recent_inflow_code_frozen', new_fits=0)


def raw_arrays():
    window = ROOT/'data/.bank-window-cache'
    graph = ROOT/'data/.bank-graph-cache'
    x = [np.load(window/f'x_{part}.npy', mmap_mode='r') for part in ('fit', 'tune')]
    y = np.concatenate([np.load(graph/f'y_{part}.npy', mmap_mode='r') for part in ('fit', 'tune')])
    kinds = np.concatenate([np.load(graph/f'type_{part}.npy', mmap_mode='r') for part in ('fit', 'tune')])
    return x, y, kinds


def prepare():
    require_running(); guard(read(FREEZE)['files_sha256'])
    if PLAN.exists():
        plan = specification(); emit(stage='completed_inputs_reused', new_fits=0); return plan
    started = time.monotonic(); CACHE.mkdir(exist_ok=True); OUTPUT.mkdir(parents=True, exist_ok=True)
    done = CACHE/'complete.json'
    if done.exists():
        metadata = read(done); guard(metadata['files_sha256'])
    else:
        base, y, kinds = raw_arrays(); count = 3002406
        if len(y) != count or len(kinds) != count: raise ValueError('Signed old target population differs')
        extension = [np.load(ROOT/f'data/{folder}/extra.npy', mmap_mode='r') for folder in
                     ('.bank-context-v3-cache', '.bank-window-history-cache')]
        x = np.lib.format.open_memmap(CACHE/'raw148.tmp.npy', mode='w+', dtype=np.float32, shape=(count, 148))
        old_count = len(base[0])
        for offset, old in ((0, base[0]), (old_count, base[1])):
            x[offset:offset+len(old), :86] = old
        x[:, 86:114] = extension[0]; x[:, 114:142] = extension[1]
        rowid = np.empty(count, np.int64); dates = np.empty(count, np.int32)
        hours = np.empty(count, np.uint8); senders = np.empty(count, np.int32); pairs = np.empty(count, np.int32)
        sender_codes, pair_codes = {}, {}
        con = sqlite3.connect(f'file:{(ROOT/"data/.bank-context-cache/stage.sqlite").as_posix()}?mode=ro', uri=True)
        con.execute('PRAGMA query_only=ON'); con.row_factory = sqlite3.Row
        cursor = con.execute('SELECT rowid,* FROM events WHERE event_date<=? ORDER BY event_date,rowid', ('20231231',))
        state, identity, index, windows = features.RecentInflowState(), hashlib.sha256(), 0, 0
        maps = read(ROOT/'data/.bank-context-cache/mappings.json')
        for day, daily in itertools.groupby(cursor, key=lambda row: row['event_date']):
            require_running(); rows = [dict(row) for row in daily]
            buckets, grouped, vectors = defaultdict(list), defaultdict(list), {}
            for row in rows:
                buckets[row['hour']].append(row); grouped[(row['sender_bank'], row['sender'])].append(row)
            for hour in sorted(buckets):
                bucket = buckets[hour]
                raw = [parent.primary.original.v3.old.base.row_event(row) for row in bucket]
                for row, vector in zip(bucket, state.consume_complete_bucket(raw, complete=True), strict=True):
                    vectors[row['rowid']] = vector
                windows += 1
            for group in grouped.values():
                for row in group:
                    if y[index] != row['label'] or kinds[index] != row['anomaly_type'].encode('ascii'):
                        raise ValueError('New feature target alignment differs')
                    raw5 = np.asarray([np.log1p(row['amount']), row['hour'], maps['자금구분'][row['fund']],
                              maps['매체구분'][row['channel']], row['sender_bank'] == row['recipient_bank']], np.float32)
                    if not np.array_equal(x[index, :5], raw5): raise ValueError('Reused raw source alignment differs')
                    sender = (row['sender_bank'], row['sender'])
                    pair = sender + (row['recipient_bank'], row['recipient'])
                    senders[index] = sender_codes.setdefault(sender, len(sender_codes))
                    pairs[index] = pair_codes.setdefault(pair, len(pair_codes))
                    rowid[index], dates[index], hours[index] = row['rowid'], int(day), row['hour']
                    x[index, 142:] = vectors[row['rowid']]; index += 1
            identity.update(rowid[index-len(rows):index].astype('<i8').tobytes())
            if day.endswith('01'): emit(stage='recent_inputs', date=day, rows=index)
        con.close()
        expected = read(ROOT/'data/.bank-window-history-cache/complete.json')['ordered_source_identity_sha256']
        if index != count or identity.hexdigest() != expected or not np.isfinite(x).all():
            raise ValueError('Incomplete/nonfinite/unscoped input matrix')
        x.flush(); del x; (CACHE/'raw148.tmp.npy').replace(CACHE/'raw148.npy')
        save(CACHE/'y.npy', y); save(CACHE/'type.npy', kinds)
        with (CACHE/'metadata.npz').open('wb') as stream:
            np.savez(stream, rowid=rowid, date=dates, hour=hours, sender=senders, pair=pairs)
        metadata = {'rows': count, 'ordered_source_identity_sha256': expected, 'complete_buckets': windows,
                    'no_2024_rows_read': True, 'old142_recomputed': False, 'files_sha256':
                    {p.relative_to(ROOT).as_posix(): digest(p) for p in CACHE.iterdir() if p.suffix in ('.npy', '.npz')}}
        write(done, metadata)
    support = read(ROOT/'reports/bank_recent_inflow_period_support.json')['periods']
    m = np.load(CACHE/'metadata.npz'); y = np.load(CACHE/'y.npy'); kinds = np.load(CACHE/'type.npy')
    pops, preprocessors = {}, {}
    raw = np.load(CACHE/'raw148.npy', mmap_mode='r')
    for name, period in support.items():
        mask = (m['date'] >= int(period['start'])) & (m['date'] <= int(period['end']))
        types = {key: int(((y == 1) & mask & (kinds == key.encode())).sum()) for key in period['positive_types']}
        if int(mask.sum()) != period['rows'] or int(y[mask].sum()) != period['positives'] or types != period['positive_types']:
            raise ValueError(f'Frozen original period differs: {name}')
        ids = np.flatnonzero(mask); pops[name] = {**period, 'begin': int(ids[0]), 'stop': int(ids[-1])+1,
                                                'target_sha256': array_digest(y[mask], kinds[mask])}
        if name in ('initial_fit', 'full_past_fit'):
            preprocessors[name] = {str(i): np.unique(raw[:pops[name]['stop'], i]).tolist() for i in (2, 3)}
    old = read(ROOT/'reports/bank_xgb_balanced_types_protocol.json')
    # Exact native-input fingerprints reject reuse of fits on different temporal populations.
    bindings = {}
    for name in ('initial_fit', 'full_past_fit'):
        for dim in (142, 148):
            x = transformed(raw[:pops[name]['stop'], :dim], preprocessors[name])
            bindings[f'{dim}-{name}'] = {'rows': len(x), 'features': dim, 'feature_sha256': array_digest(x),
                                       'target_sha256': pops[name]['target_sha256']}
            del x
    prior = read(ROOT/'data/work-state/stage27-bank-observable-progress-20261012.json')
    records, matches = [], []
    for name in prior['files_sha256']:
        if name.startswith('reports/') and name.endswith('_fit.json'):
            record = read(ROOT/name); signature = record.get('signature', {})
            population = signature.get('population', {})
            if record.get('completed_rounds') == 800 and 'artifact_sha256' in record:
                records.append(name)
                for key, binding in bindings.items():
                    if population.get('feature_sha256') == binding['feature_sha256'] and population.get('target_sha256') == binding['target_sha256']:
                        # A matching prior record needs explicit loss/weight/native identity before reuse.
                        matches.append({'fit_key': key, 'record': name})
    if matches: raise ValueError(f'Exact prior input match found; review loss/native config before fitting: {matches}')
    files = {**read(FREEZE)['files_sha256'], **metadata['files_sha256'], done.relative_to(ROOT).as_posix(): digest(done),
             FREEZE.relative_to(ROOT).as_posix(): digest(FREEZE)}
    plan = {'stage': '27-52_inputs_policy_frozen_before_fit', 'files_sha256': files, 'feature_names': NAMES,
        'populations': pops, 'preprocessors': preprocessors, 'fit_bindings': bindings, 'parameters': old['parameters'],
        'targets': old['targets'], 'rounds': 800, 'maximum_new_research_fits': 4, 'prior_research_fits_total': 79,
        'prior_fit_records_inspected': records, 'eligible_duplicate_fits': matches,
        'selection_rule': 'Two March halves common P90/alerts2%; min observed type recall, min recall, pooled AP, tie142.',
        'cut_rule': 'min observed type recall, min period recall, fewer alerts, higher cut; all score ties included.',
        'weights': 'unweighted; scale_pos_weight=1; no supplied weights/base margin/initial model',
        'environment': read(FREEZE)['environment'], 'input_metadata': metadata,
        'runtime_model_changed': False, 'operational_release_ready': False,
        'development_previously_inspected': True, 'seconds': round(time.monotonic()-started, 3)}
    write(PLAN, plan); emit(stage=plan['stage'], populations=pops)
    return plan


def specification():
    plan = read(PLAN); guard(plan['files_sha256']); require_running()
    if plan['feature_names'] != NAMES or plan['rounds'] != 800 or xgb.__version__ != plan['environment']['xgboost']:
        raise ValueError('Frozen input/native schema differs')
    return plan


def transformed(raw, vocabulary):
    result = np.array(raw, np.float32, copy=True, order='C')
    for key, values in vocabulary.items():
        i = int(key); original = result[:, i].copy(); result[:, i] = np.nan
        for code, value in enumerate(values): result[original == value, i] = code
    return result


def block(plan, name, dim):
    population = plan['populations'][name]; start, end = population['begin'], population['stop']
    raw = np.load(CACHE/'raw148.npy', mmap_mode='r')
    vocab = plan['preprocessors']['initial_fit' if name.startswith('initial') or name.startswith('calibration') else 'full_past_fit']
    x = transformed(raw[start:end, :dim], vocab)
    return x, np.load(CACHE/'y.npy', mmap_mode='r')[start:end], np.load(CACHE/'type.npy', mmap_mode='r')[start:end]


def native_identity(model, y, dim, parameters):
    cfg = json.loads(model.save_config()); parent.source.validate_config(cfg, parameters)
    learner = cfg['learner']; bias = float(json.loads(learner['learner_model_param']['base_score'])[0])
    trees = model.get_dump(dump_format='json', with_stats=True)
    def depth(node): return 0 if 'leaf' in node else 1+max(depth(child) for child in node['children'])
    maximum = max(depth(json.loads(tree)) for tree in trees)
    if (model.num_features() != dim or model.num_boosted_rounds() != 800 or len(trees) != 800 or maximum > 6
        or model.feature_types != ['c' if i in (2,3) else 'q' for i in range(dim)]
        or learner['learner_model_param']['boost_from_average'] != '1'
        or not np.isclose(bias, y.mean(), rtol=2e-6, atol=1e-9)):
        raise ValueError('Native features/rounds/depth/unweighted bias differs')
    return {'features': dim, 'rounds': 800, 'actual_max_depth': maximum, 'actual_base_score': bias,
            'tree_dump_sha256': hashlib.sha256(''.join(trees).encode()).hexdigest()}


class Checkpoint(xgb.callback.TrainingCallback):
    def __init__(self, record, path): self.record, self.path, self.start = record, path, time.monotonic()
    def after_iteration(self, model, epoch, evals_log):
        rounds, stop = model.num_boosted_rounds(), stopped()
        if rounds % 50 == 0 or rounds == 800 or stop:
            slot = 1 if self.record.get('checkpoint_path', '').endswith('slot0.ubj') else 0
            target = OUTPUT/f"{self.record['fit_id']}-slot{slot}.ubj"
            tmp = target.with_suffix('.tmp.ubj'); model.save_model(tmp); tmp.replace(target)
            self.record.update(stage='checkpointed', completed_rounds=rounds,
                checkpoint_path=target.relative_to(ROOT).as_posix(), checkpoint_sha256=digest(target))
            self.record['training_segments'][-1].update(end_round=rounds, seconds=round(time.monotonic()-self.start, 3))
            write(self.path, self.record); emit(stage='recent_checkpoint', fit=self.record['fit_id'], rounds=rounds, stop=stop)
        return stop


def fit(plan, dim, population, selection_sha=None):
    require_running(); fit_id = f'{dim}-{population}'; path = ROOT/f'reports/bank_recent_inflow_{fit_id}_fit.json'
    binding = plan['fit_bindings'][fit_id]
    signature = {'plan_sha256': digest(PLAN), 'fit_id': fit_id, 'population': binding,
                 'selection_sha256': selection_sha, 'weights': 'absent'}
    record = read(path) if path.exists() else {'signature': signature, 'fit_id': fit_id, 'fit_started': False,
        'completed_rounds': 0, 'training_segments': [], 'stage': 'prepared', 'new_research_fits': 0}
    if record['signature'] != signature: raise ValueError('Preserve fit signature')
    if record['stage'] == 'completed_fit':
        if digest(ROOT/record['artifact_path']) != record['artifact_sha256']: raise ValueError('Completed artifact changed')
        emit(stage='completed_fit_reused', fit=fit_id); return record
    x, y, kinds = block(plan, population, dim)
    if array_digest(x) != binding['feature_sha256'] or array_digest(y, kinds) != binding['target_sha256']:
        raise ValueError('Fit matrix differs from pre-result binding')
    rounds, model = record['completed_rounds'], None
    if rounds:
        checkpoint = ROOT/record['checkpoint_path']
        if digest(checkpoint) != record['checkpoint_sha256']: raise ValueError('Committed checkpoint changed')
        model = xgb.Booster(); model.load_model(checkpoint); model.set_param(plan['parameters'])
        if model.num_boosted_rounds() != rounds: raise ValueError('Checkpoint round differs')
    elif record['fit_started']: raise ValueError('Started fit has no committed checkpoint; do not repeat')
    if rounds < 800:
        matrix = xgb.QuantileDMatrix(x, label=y, max_bin=2048,
            feature_types=['c' if i in (2,3) else 'q' for i in range(dim)], enable_categorical=True, nthread=8)
        require_running(); record.update(fit_started=True, new_research_fits=1)
        record['training_segments'].append({'start_round': rounds, 'end_round': rounds, 'seconds': 0})
        write(path, record); emit(stage='recent_fit_started', fit=fit_id, rows=len(y), features=dim)
        model = xgb.train(plan['parameters'], matrix, num_boost_round=800-rounds, xgb_model=model,
                          callbacks=[Checkpoint(record, path)])
        del matrix
    if model.num_boosted_rounds() != 800:
        record['stage'] = 'paused_training'; write(path, record); return None
    identity = native_identity(model, y, dim, plan['parameters'])
    cfg_path = OUTPUT/f'{fit_id}-native-config.json'; write(cfg_path, json.loads(model.save_config()))
    before = model.inplace_predict(x); artifact = OUTPUT/f'{fit_id}.ubj'; model.save_model(artifact)
    restored = xgb.Booster(params={'nthread': 8}); restored.load_model(artifact)
    if not np.array_equal(before, restored.inplace_predict(x)): raise ValueError('Serialized all-fit scores differ')
    record.update(stage='completed_fit', completed_rounds=800, native_identity=identity,
        artifact_path=artifact.relative_to(ROOT).as_posix(), artifact_sha256=digest(artifact),
        native_config_path=cfg_path.relative_to(ROOT).as_posix(), native_config_sha256=digest(cfg_path),
        fit_prediction_sha256=array_digest(before), serialized_predictions_verified=True,
        fit_sample_rate=1.0, fit_rows=len(y), fit_positives=int(y.sum()))
    write(path, record); emit(stage='recent_fit_complete', fit=fit_id); return record


def predict(plan, record, name, dim):
    path = CACHE/f'{dim}-{name}-scores.npy'
    if path.exists(): return np.load(path, allow_pickle=False)
    require_running(); model = xgb.Booster(params={'nthread': 8}); model.load_model(ROOT/record['artifact_path'])
    p = plan['populations'][name]; raw = np.load(CACHE/'raw148.npy', mmap_mode='r')
    vocab = plan['preprocessors']['initial_fit' if name.startswith('calibration') else 'full_past_fit']
    score = np.empty(p['rows'], np.float32)
    for offset in range(p['begin'], p['stop'], 100000):
        require_running(); end = min(offset+100000, p['stop'])
        x = transformed(raw[offset:end, :dim], vocab)
        score[offset-p['begin']:end-p['begin']] = model.inplace_predict(x)
    save(path, score); return score


def measured(y, kinds, score, threshold, targets):
    return parent.primary.evaluate(y, kinds, score, targets, threshold=threshold)


def choose(candidates):
    keys = [key for key, value in candidates.items() if value['search']['threshold'] is not None]
    return max(keys, key=lambda key: (candidates[key]['search']['minimum_period_type_recall'],
        candidates[key]['search']['minimum_period_recall'], candidates[key]['ap'], -int(key))) if keys else None


def select():
    plan = specification()
    if SELECTION.exists():
        selection = read(SELECTION); guard(selection['files_sha256']); return selection
    candidates, files = {}, {}
    p = plan['populations']['calibration']; start, end = p['begin'], p['stop']
    y = np.load(CACHE/'y.npy')[start:end]; kinds = np.load(CACHE/'type.npy')[start:end]
    dates = np.load(CACHE/'metadata.npz')['date'][start:end]; period = (dates > 20220315).astype(np.uint8)
    for dim in (142, 148):
        require_running(); record = fit(plan, dim, 'initial_fit')
        if record is None: return
        scores = predict(plan, record, 'calibration', dim)
        search, grid = parent.period_search(y, kinds, scores, period, plan['targets'])
        grid_path = CACHE/f'{dim}-past-policy-grid.npz'
        with grid_path.open('wb') as stream: np.savez(stream, **grid)
        candidates[str(dim)] = {'search': search, 'ap': float(average_precision_score(y, scores)),
            'periods': {str(pid): measured(y[period==pid], kinds[period==pid], scores[period==pid], search['threshold'], plan['targets']) for pid in (0,1)},
            'unobserved_types': {str(pid): [code for code in ('1.0','2.0','3.0','4.0','5.0','7.0') if not np.any((period==pid)&(y==1)&(kinds==code.encode()))] for pid in (0,1)}}
        for path in (CACHE/f'{dim}-calibration-scores.npy', grid_path, ROOT/f'reports/bank_recent_inflow_{dim}-initial_fit_fit.json'):
            files[path.relative_to(ROOT).as_posix()] = digest(path)
        del scores, grid; gc.collect()
    result = {'stage': '27-52_past_model_and_cuts_frozen', 'plan_sha256': digest(PLAN),
              'candidates': candidates, 'selected_model': choose(candidates), 'files_sha256': files,
              'development_rows_used': 0, 'future_type7_support_rows': 4, 'future_type7_support_buckets': 1}
    write(SELECTION, result); emit(stage=result['stage'], selected=result['selected_model'], candidates=candidates)
    return result


def grouped(y, kinds, alert, metadata, mask=None):
    mask = np.ones(len(y), bool) if mask is None else mask
    result = {}
    for kind in np.unique(kinds[(y==1)&mask]):
        positive = (y==1)&mask&(kinds==kind); found = positive&alert
        result[kind.decode()] = {'positives': int(positive.sum()), 'detected': int(found.sum())}
        for key in ('sender', 'date'):
            result[kind.decode()][key+'_groups'] = int(len(np.unique(metadata[key][positive])))
            result[kind.decode()][key+'_groups_detected'] = int(len(np.unique(metadata[key][found])))
        buckets = metadata['date'].astype(np.int64)*24+metadata['hour']
        result[kind.decode()]['buckets'] = int(len(np.unique(buckets[positive])))
        result[kind.decode()]['buckets_detected'] = int(len(np.unique(buckets[found])))
    return result


def evaluate():
    plan = specification(); selection = read(SELECTION); guard(selection['files_sha256'])
    if selection['plan_sha256'] != digest(PLAN): raise ValueError('Selection changed')
    if REPORT.exists(): guard(read(REPORT)['files_sha256']); return read(REPORT)
    p = plan['populations']['development']; start, end = p['begin'], p['stop']
    all_y = np.load(CACHE/'y.npy'); y = all_y[start:end]; kinds = np.load(CACHE/'type.npy')[start:end]
    all_meta = dict(np.load(CACHE/'metadata.npz')); metadata = {key: v[start:end] for key,v in all_meta.items()}
    raw = np.load(CACHE/'raw148.npy', mmap_mode='r'); no_history = raw[start:end, 23] == 0
    cohorts = {'no_sender_history': no_history,
        'sender_absent_from_final_fit': ~np.isin(metadata['sender'], np.unique(all_meta['sender'][:start])),
        'pair_absent_from_final_fit': ~np.isin(metadata['pair'], np.unique(all_meta['pair'][:start]))}
    results, flags, files, skipped = {}, {}, {}, []
    for dim in (142,148):
        cut = selection['candidates'][str(dim)]['search']['threshold']
        if cut is None: skipped.append(dim); continue
        require_running(); record = fit(plan, dim, 'full_past_fit', digest(SELECTION))
        if record is None: return
        scores = predict(plan, record, 'development', dim); alert = scores >= cut; flags[str(dim)] = alert
        goal = goal_search(y, kinds, scores, np.zeros(len(y)), [None], plan['targets'])
        diagnostic_cut = goal['diagnostic']['supervised_threshold'] if goal['diagnostic'] else None
        periods = {}
        for quarter in np.unique(metadata['date']//10000*10+(metadata['date']//100%100-1)//3+1):
            mask = metadata['date']//10000*10+(metadata['date']//100%100-1)//3+1 == quarter
            periods[str(quarter)] = measured(y[mask], kinds[mask], scores[mask], cut, plan['targets'])
        results[str(dim)] = {'frozen_past_cut': cut,
            'frozen': measured(y, kinds, scores, cut, plan['targets']),
            'hindsight_development_p90_diagnostic': measured(y, kinds, scores, diagnostic_cut, plan['targets']),
            'all_goals_search': goal, 'grouped_types': grouped(y,kinds,alert,metadata), 'quarters': periods,
            'cohorts': {key: {'rows': int(mask.sum()), 'positives': int(y[mask].sum()),
                'alerts': int(alert[mask].sum()), 'tp': int(((y==1)&mask&alert).sum()),
                'types': grouped(y,kinds,alert,metadata,mask)} for key,mask in cohorts.items()}}
        for path in (CACHE/f'{dim}-development-scores.npy', ROOT/f'reports/bank_recent_inflow_{dim}-full_past_fit_fit.json'):
            files[path.relative_to(ROOT).as_posix()] = digest(path)
        files[record['artifact_path']] = record['artifact_sha256']; files[record['native_config_path']] = record['native_config_sha256']
        del scores; gc.collect()
    exchange = None
    if set(flags) == {'142','148'}:
        before, after = flags['142'], flags['148']
        masks = {'lost_tp': (y==1)&before&~after, 'new_tp': (y==1)&~before&after,
                 'removed_fp': (y==0)&before&~after, 'new_fp': (y==0)&~before&after}
        exchange = {key: {'rows': int(mask.sum()), 'by_type': {kind.decode(): int((mask&(kinds==kind)).sum()) for kind in np.unique(kinds[mask])}}
                    for key,mask in masks.items()}
    fit_records = list(ROOT.glob('reports/bank_recent_inflow_*_fit.json'))
    new = sum(read(path)['new_research_fits'] for path in fit_records)
    result = {'stage': '27-52_measured_development_comparison', 'plan_sha256': digest(PLAN),
        'selection_sha256': digest(SELECTION), 'results': results, 'selected_model': selection['selected_model'],
        'skipped_full_fits_no_past_feasible_cut': skipped, 'exchange': exchange, 'files_sha256': files,
        'new_research_fits': new, 'research_fits_total': 79+new,
        'frozen_policy_targets_passed': selection['selected_model'] is not None and results[selection['selected_model']]['frozen']['all_goals_passed'],
        'runtime_model_changed': False, 'operational_release_ready': False, 'future_type7_independent_events': 1,
        'limit': 'Previously inspected synthetic development; type7 four rows/one bucket, type5 calibration two rows.'}
    write(REPORT, result); emit(stage=result['stage'], selected=result['selected_model'], new_fits=new,
        goals=result['frozen_policy_targets_passed'])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['freeze','prepare','select','evaluate'])
    with threadpool_limits(limits=8): globals()[parser.parse_args().action]()
