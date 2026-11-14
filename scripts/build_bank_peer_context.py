"""Build signed 52-input extension of the existing 142-input past cache."""
import hashlib
import itertools
import json
import sqlite3
from collections import defaultdict

import numpy as np

import bank_peer_context_features as features
import bank_context_v2 as scoping
import experiment_bank_window_history as history

v3 = history.v3
PLAN = v3.ROOT / 'reports/bank_peer_context_protocol.json'
CACHE = v3.ROOT / 'data/.bank-peer-context-cache'
FEATURE_NAMES = history.FEATURE_NAMES + features.FEATURE_NAMES


def specification():
    plan = v3.read(PLAN)
    training, parent, _ = history.specification()
    if (plan['history_training_protocol_sha256'] != v3.old.digest(history.PLAN)
            or plan['audit_sha256'] != v3.old.digest(v3.ROOT / 'reports/bank_hard_context_audit.json')
            or plan['feature_names'] != list(FEATURE_NAMES) or len(FEATURE_NAMES) != 194
            or len(set(FEATURE_NAMES)) != 194
            or plan['extension_feature_names'] != list(features.FEATURE_NAMES)
            or plan['past_end'] != training['past_end'] or plan['past_end'] >= '20240101'
            or plan['targets'] != training['targets'] or plan['folds'] != training['folds']
            or plan['parameters'] != training['parameters'] or plan['rounds'] != training['rounds']
            or plan['checkpoint_round_interval'] != training['checkpoint_round_interval']
            or plan['fit_sample_rate'] != 1.0):
        raise ValueError('Frozen peer feature/learning/control contract changed')
    return plan, parent


def signature(meta):
    return {'plan_sha256': v3.old.digest(PLAN), 'builder_sha256': v3.old.digest(__file__),
            'feature_code_sha256': v3.old.digest(features.__file__),
            'normalization_code_sha256': v3.old.digest(v3.features.__file__),
            'scoping_code_sha256': v3.old.digest(scoping.__file__),
            'parent_history': meta}


def prepare():
    plan, _ = specification()
    if not (history.history.CACHE / 'complete.json').exists():
        raise ValueError('Existing verified parent history cache required')
    meta = history.history.prepare()
    expected = signature(meta)
    CACHE.mkdir(exist_ok=True)
    completed = CACHE / 'complete.json'
    if completed.exists():
        result = v3.read(completed)
        if result['signature'] != expected or v3.old.digest(CACHE / 'extra.npy') != result['extra_sha256']:
            raise ValueError('Completed peer cache differs; do not overwrite evidence')
        return result
    y = np.concatenate([np.load(v3.old.graph.CACHE / f'y_{part}.npy') for part in ('fit', 'tune')])
    kinds = np.concatenate([np.load(v3.old.graph.CACHE / f'type_{part}.npy') for part in ('fit', 'tune')])
    if len(y) != meta['rows'] or len(kinds) != len(y):
        raise ValueError('Parent original target population differs')
    matrix = np.lib.format.open_memmap(CACHE / 'extra.tmp.npy', mode='w+', dtype=np.float32,
                                      shape=(len(y), len(features.FEATURE_NAMES)))
    state, digest, index, windows = features.PeerContextState(), hashlib.sha256(), 0, 0
    con = sqlite3.connect(f'file:{v3.old.base.CACHE / "stage.sqlite"}?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    try:
        cursor = con.execute('SELECT rowid,* FROM events WHERE event_date<=? ORDER BY event_date,rowid', (plan['past_end'],))
        for day, daily in itertools.groupby(cursor, key=lambda row: row['event_date']):
            if history.STOP.exists() and v3.read(history.STOP).get('stop') is True:
                matrix.flush()
                v3.old.write_json(CACHE / 'interrupted.json', {'signature': expected, 'rows_written': index,
                                     'windows': windows, 'note': 'Incomplete temporary input only; no completion marker. Rebuild from the same verified source.'})
                raise InterruptedError('Peer preparation stopped safely before next date')
            rows = [dict(row) for row in daily]
            buckets, senders, extra = defaultdict(list), defaultdict(list), {}
            for row in rows:
                buckets[row['hour']].append(row)
                senders[(row['sender_bank'], row['sender'])].append(row)
            for hour in sorted(buckets):
                bucket = buckets[hour]
                raw = [v3.old.base.row_event(row) for row in bucket]
                vectors = state.snapshot(raw)
                for row, vector in zip(bucket, vectors, strict=True):
                    extra[row['rowid']] = vector
                state.add(raw)
                windows += 1
            for sender_rows in senders.values():
                for row in sender_rows:
                    if index >= len(y) or y[index] != row['label'] or kinds[index] != row['anomaly_type'].encode('ascii'):
                        raise ValueError('Peer original source target ordering mismatch')
                    matrix[index] = extra[row['rowid']]
                    digest.update(np.asarray([row['rowid']], dtype='<i8').tobytes())
                    index += 1
            if day.endswith('01'):
                print(json.dumps({'stage': 'peer_context_features', 'day': day, 'rows': index}), flush=True)
    finally:
        con.close()
    if (index != len(y) or digest.hexdigest() != meta['ordered_source_identity_sha256']
            or not np.isfinite(matrix).all() or windows != meta['complete_windows']):
        raise ValueError('Incomplete, nonfinite or misaligned peer input cache')
    matrix.flush()
    del matrix
    (CACHE / 'extra.tmp.npy').replace(CACHE / 'extra.npy')
    result = {'signature': expected, 'rows': index, 'shape': [index, len(features.FEATURE_NAMES)],
              'ordered_source_identity_sha256': digest.hexdigest(), 'extra_sha256': v3.old.digest(CACHE / 'extra.npy'),
              'complete_windows': windows, 'all_available_past_used': True, 'no_2024_rows_read': True,
              'training_started': False, 'runtime_model_changed': False, 'operational_release_ready': False}
    v3.old.write_json(completed, result)
    print(json.dumps({'stage': 'peer_context_prepared', 'rows': index, 'shape': result['shape'], 'windows': windows}), flush=True)
    return result


if __name__ == '__main__':
    try:
        prepare()
    except (KeyboardInterrupt, InterruptedError):
        print(json.dumps({'stage': 'peer_context_interrupted', 'training_started': False}), flush=True)
        raise SystemExit(130)
