"""Replay original past buckets against prepared inputs; report no model metric."""
import hashlib
import itertools
import json
import sqlite3
from collections import defaultdict

import numpy as np

import build_bank_peer_context as builder

v3 = builder.v3
REPORT = v3.ROOT / 'reports/bank_peer_context_verification.json'


def main():
    plan, parent = builder.specification()
    meta = v3.read(builder.CACHE / 'complete.json')
    prior_meta = builder.history.history.prepare()
    if (meta['signature'] != builder.signature(prior_meta) or meta['rows'] != prior_meta['rows']
            or meta['shape'] != [meta['rows'], 52] or meta['training_started'] is not False
            or meta['all_available_past_used'] is not True or meta['no_2024_rows_read'] is not True
            or v3.old.digest(builder.CACHE / 'extra.npy') != meta['extra_sha256']):
        raise ValueError('Peer completed input signature or population differs')
    matrix = np.load(builder.CACHE / 'extra.npy', mmap_mode='r')
    labels = np.concatenate([np.load(v3.old.graph.CACHE / f'y_{s}.npy') for s in ('fit', 'tune')])
    kinds = np.concatenate([np.load(v3.old.graph.CACHE / f'type_{s}.npy') for s in ('fit', 'tune')])
    cold = np.load(v3.CACHE / 'extra.npy', mmap_mode='r')[:, 0] == 1
    if len(labels) != len(matrix) or len(kinds) != len(matrix) or not np.isfinite(matrix).all():
        raise ValueError('Invalid peer target or finite feature population')
    state, digest, offset, windows, checked_windows, checked_rows = builder.features.PeerContextState(), hashlib.sha256(), 0, 0, 0, 0
    checked_hard = np.zeros(len(labels), dtype=bool)
    con = sqlite3.connect(f'file:{v3.old.base.CACHE / "stage.sqlite"}?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    try:
        cursor = con.execute('SELECT rowid,* FROM events WHERE event_date<=? ORDER BY event_date,rowid', (plan['past_end'],))
        for day, daily in itertools.groupby(cursor, key=lambda row: row['event_date']):
            if builder.history.STOP.exists() and v3.read(builder.history.STOP).get('stop') is True:
                raise InterruptedError('Peer replay stopped before next date; preserve prepared cache')
            rows = [dict(row) for row in daily]
            groups, buckets = defaultdict(list), defaultdict(list)
            for row in rows:
                groups[(row['sender_bank'], row['sender'])].append(row)
                buckets[row['hour']].append(row)
            positions = {}
            for group in groups.values():
                for row in group:
                    if (labels[offset] != row['label'] or kinds[offset] != row['anomaly_type'].encode('ascii')
                            or day >= '20240101'):
                        raise ValueError('Peer audit original target/time ordering mismatch')
                    positions[row['rowid']] = offset
                    digest.update(np.asarray([row['rowid']], dtype='<i8').tobytes())
                    offset += 1
            for hour in sorted(buckets):
                bucket = buckets[hour]
                idx = np.array([positions[row['rowid']] for row in bucket])
                hard = (labels[idx] == 1) & ((kinds[idx] == b'7.0') | cold[idx])
                raw = [v3.old.base.row_event(row) for row in bucket]
                # Fixed deterministic interval, plus every hard-case bucket.
                if windows % 97 == 0 or hard.any():
                    replay = np.asarray(state.snapshot(raw), dtype=np.float32)
                    if not np.array_equal(matrix[idx], replay):
                        raise ValueError('Original past replay differs from prepared peer inputs')
                    checked_windows += 1
                    checked_rows += len(idx)
                    checked_hard[idx[hard]] = True
                state.add(raw)
                windows += 1
            if day.endswith('0101'):
                print(json.dumps({'stage': 'peer_context_replay', 'day': day, 'rows': offset}), flush=True)
        if (offset != len(matrix) or windows != meta['complete_windows']
                or digest.hexdigest() != meta['ordered_source_identity_sha256']):
            raise ValueError('Peer replay ordered source identity differs')
        all_hard = (labels == 1) & ((kinds == b'7.0') | cold)
        if not np.all(checked_hard[all_hard]):
            raise ValueError('Not every past hard-case row was replayed')
        indices, folds = [], {}
        names = list(builder.features.FEATURE_NAMES)
        for fold in parent['selection_folds']:
            start = con.execute('SELECT COUNT(*) FROM events WHERE event_date<?', (fold['development_start'],)).fetchone()[0]
            end = con.execute('SELECT COUNT(*) FROM events WHERE event_date<=?', (fold['development_end'],)).fetchone()[0]
            if fold['development_end'] >= '20240101':
                raise ValueError('Future development rows excluded')
            idx = np.arange(start, end)
            indices.append(idx)
            cp, night = (labels[idx] == 1) & cold[idx], (labels[idx] == 1) & (kinds[idx] == b'7.0')
            available_peer = matrix[idx, names.index('v5_peer_all_windows_cold')] == 0
            available_recipient = matrix[idx, names.index('v5_recipient_all_windows_cold')] == 0
            hour_peer = matrix[idx, names.index('v5_peer_same_hour_windows_cold')] == 0
            folds[fold['id']] = {'development_rows': len(idx), 'cold_positives': int(cp.sum()),
                'cold_positives_with_population_reference': int((cp & available_peer).sum()),
                'cold_positives_with_recipient_reference': int((cp & available_recipient).sum()),
                'night_positives': int(night.sum()), 'night_positives_with_same_hour_population_reference': int((night & hour_peer).sum())}
    finally:
        con.close()
    idx = np.concatenate(indices)
    if len(np.unique(idx)) != len(idx):
        raise ValueError('Overlapping development input cohorts')
    result = {'stage': 'peer_context_input_replay_verified', 'protocol_sha256': v3.old.digest(builder.PLAN),
              'verification_code_sha256': v3.old.digest(__file__), 'cache_sha256': meta['extra_sha256'],
              'past_rows': len(matrix), 'features': len(builder.FEATURE_NAMES), 'extension_features': 52,
              'ordered_source_identity_sha256': digest.hexdigest(), 'complete_windows': windows,
              'replayed_windows': checked_windows, 'replayed_rows': checked_rows,
              'all_past_hard_case_rows_replayed': int(all_hard.sum()), 'development_rows': len(idx),
              'folds': folds, 'training_started': False, 'new_model_fits': 0,
              'runtime_model_changed': False, 'operational_release_ready': False,
              'evaluation_limit': 'Input integrity and availability verification only. Replay uses the same feature functions with hand-computed unit expectations; not an independent reimplementation or model performance validation. All source identities checked; fixed sampled buckets and all hard-case buckets replayed. No2024 rows in feature preparation or selection.'}
    v3.old.write_json(REPORT, result)
    print(json.dumps({key: result[key] for key in ('stage', 'past_rows', 'features', 'replayed_windows', 'replayed_rows', 'all_past_hard_case_rows_replayed')}), flush=True)


if __name__ == '__main__':
    main()
