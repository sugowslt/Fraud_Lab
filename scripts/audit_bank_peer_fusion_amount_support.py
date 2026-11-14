"""Measure six-column original-source replay and actual past split support; no fit."""
from collections import defaultdict
import hashlib
import itertools
import json
import math
import sqlite3
import time
from bisect import bisect_left, bisect_right

import numpy as np
from threadpoolctl import threadpool_limits
import bank_peer_fusion_amount_adapter as adapter
import bank_peer_fusion_amount_support_protocol as protocol
import audit_bank_peer_fusion_residual as residual
import audit_bank_peer_fusion_offset_mechanism as mechanism

v3, candidate = protocol.v3, protocol.candidate
REPORT = v3.ROOT / 'reports/bank_peer_fusion_amount_support.json'
ARRAYS = v3.ROOT / 'data/.bank-peer-fusion-cache/context128-relative-amount-inputs.npz'
CONTRACT = v3.ROOT / 'reports/bank_peer_fusion_relative_amount_contract.json'


class Moment:
    def __init__(self):
        self.n, self.mean, self.m2 = 0, 0., 0.

    def add(self, value):
        self.n += 1
        delta = value - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (value - self.mean)

    def compare(self, value):
        return (value - self.mean) / math.sqrt(max(0., self.m2 / self.n) + .25) if self.n else 0.


def midrank(ordered, value):
    if not ordered:
        raise ValueError('Complete nonempty peer distribution required')
    left, right = bisect_left(ordered, value), bisect_right(ordered, value)
    return (left + .5 * (right - left)) / len(ordered)


class Replay:
    """Independent amount-only state operating on normalized SQLite rows."""
    def __init__(self):
        self.recipient, self.recipient_hour, self.peer, self.peer_hour = {}, {}, Moment(), {}
        self.last_key, self.current_cold = None, {}

    def bucket(self, rows):
        if not 0 < len(rows) <= 20000:
            raise ValueError('Complete1..20000-row closed bucket required')
        keys = {(r['event_date'], int(r['hour'])) for r in rows}
        if len(keys) != 1:
            raise ValueError('One complete source bucket required')
        key = keys.pop()
        if self.last_key is not None and key <= self.last_key:
            raise ValueError('Past references require strictly increasing closed buckets')
        senders, recipients = defaultdict(list), defaultdict(list)
        for row in rows:
            if not math.isfinite(row['amount']) or row['amount'] < 0:
                raise ValueError('Finite nonnegative source amount required')
            senders[(row['sender_bank'], row['sender'])].append(row)
            recipients[(row['recipient_bank'], row['recipient'])].append(row)
        def aggregate(groups, side):
            other = ('recipient_bank', 'recipient') if side == 'sender' else ('sender_bank', 'sender')
            return {account: (math.log1p(len(items)), math.log1p(math.fsum(sorted(r['amount'] for r in items))),
                     math.log1p(len({(r[other[0]], r[other[1]]) for r in items})))
                    for account, items in groups.items()}
        sender_values, recipient_values = aggregate(senders, 'sender'), aggregate(recipients, 'recipient')
        so, ro = sorted(v[1] for v in sender_values.values()), sorted(v[1] for v in recipient_values.values())
        hour = key[1]
        result = {}
        for row in rows:
            s, r = (row['sender_bank'], row['sender']), (row['recipient_bank'], row['recipient'])
            sa, ra = sender_values[s][1], recipient_values[r][1]
            self.current_cold[int(row['rowid'])] = (
                int(self.recipient.get(r, Moment()).n == 0),
                int(self.recipient_hour.get((r, hour), Moment()).n == 0),
                int(self.peer.n == 0), int(self.peer_hour.get(hour, Moment()).n == 0))
            result[int(row['rowid'])] = (
                self.recipient.get(r, Moment()).compare(ra),
                self.recipient_hour.get((r, hour), Moment()).compare(ra),
                self.peer.compare(sa), self.peer_hour.get(hour, Moment()).compare(sa),
                midrank(so, sa), midrank(ro, ra))
        # Every reference update happens after every row's snapshot in this bucket.
        for account, values in recipient_values.items():
            self.recipient.setdefault(account, Moment()).add(values[1])
            self.recipient_hour.setdefault((account, hour), Moment()).add(values[1])
        for values in sorted(sender_values.values()):
            self.peer.add(values[1])
            self.peer_hour.setdefault(hour, Moment()).add(values[1])
        self.last_key = key
        return result


def source_replay(plan, yf, tf, yd, td, *, production=False):
    builder = candidate.baseline.experiment.peer.builder
    cache = np.load(builder.CACHE / 'extra.npy', mmap_mode='r', allow_pickle=False)
    if cache.dtype != np.float32 or cache.shape != (3002406, 52):
        raise ValueError('Signed float32 full52 peer cache required')
    cols = plan['peer_extension_column_indices']
    state = builder.features.PeerContextState() if production else Replay()
    rows_count, windows, warmup, fit_i, dev_i = 0, 0, 0, 0, 0
    fit, dev, fit_ids, dev_ids = [], [], [], []
    cold_counts = {name: np.zeros(4, dtype=np.int64) for name in ('warmup', 'past', 'development')}
    identity = hashlib.sha256()
    stage = v3.old.base.CACHE / 'stage.sqlite'
    if not stage.is_file():
        raise ValueError('Existing normalized source required; no rebuild')
    con = sqlite3.connect(f'file:{stage.as_posix()}?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    try:
        cursor = con.execute('SELECT rowid,* FROM events WHERE event_date<=? ORDER BY event_date,rowid',
                             (plan['source_read_end'],))
        for day, daily in itertools.groupby(cursor, key=lambda row: row['event_date']):
            if candidate.baseline.experiment.stopped():
                raise InterruptedError('Stopped before next source date; no completed audit saved')
            rows = [dict(row) for row in daily]
            buckets, senders, computed, cold = defaultdict(list), defaultdict(list), {}, {}
            for row in rows:
                buckets[int(row['hour'])].append(row)
                senders[(row['sender_bank'], row['sender'])].append(row)
            for hour in sorted(buckets):
                bucket = buckets[hour]
                if production:
                    raw = [v3.old.base.row_event(row) for row in bucket]
                    vectors = state.snapshot(raw)
                    computed.update((int(row['rowid']), tuple(vector[j] for j in cols))
                                    for row, vector in zip(bucket, vectors, strict=True))
                    cold.update((int(row['rowid']), tuple(vector[j] for j in plan['cold_column_indices']))
                                for row, vector in zip(bucket, vectors, strict=True))
                    state.add(raw)
                else:
                    computed.update(state.bucket(bucket))
                    cold.update(state.current_cold)
                windows += 1
            for items in senders.values():
                for row in items:
                    values = np.asarray(computed[int(row['rowid'])], dtype=np.float32)
                    if not np.array_equal(values, cache[rows_count, cols]):
                        raise ValueError('Actual source replay/cache6 mismatch at row ' + str(rows_count))
                    flags = np.asarray(cold[int(row['rowid'])], dtype=np.int64)
                    if not np.array_equal(flags, cache[rows_count, plan['cold_column_indices']]):
                        raise ValueError('Actual cold reference flags differ')
                    identity.update(np.asarray([row['rowid']], dtype='<i8').tobytes())
                    if day < '20211001':
                        warmup += 1
                        cold_counts['warmup'] += flags
                    elif day < '20220101':
                        if row['label'] != int(yf[fit_i]) or row['anomaly_type'].encode() != tf[fit_i]:
                            raise ValueError('Actual past target/type source alignment differs')
                        fit.append(values); fit_ids.append(row['rowid']); fit_i += 1
                        cold_counts['past'] += flags
                    else:
                        if row['label'] != int(yd[dev_i]) or row['anomaly_type'].encode() != td[dev_i]:
                            raise ValueError('Actual development target/type source alignment differs')
                        dev.append(values); dev_ids.append(row['rowid']); dev_i += 1
                        cold_counts['development'] += flags
                    rows_count += 1
            if day.endswith('01'):
                print(json.dumps({'stage': 'production_replay' if production else 'independent_six_replay',
                                  'day': day, 'rows': rows_count}), flush=True)
    finally:
        con.close()
    if (warmup != plan['warmup_rows'] or fit_i != len(yf) or dev_i != len(yd)
            or rows_count != warmup + len(yf) + len(yd)):
        raise ValueError('Full prefix source population differs')
    with np.load(residual.SOURCE_IDS, allow_pickle=False) as old:
        if (not np.array_equal(fit_ids, old['past_oof_rowids'])
                or not np.array_equal(dev_ids, old['development_rowids'])):
            raise ValueError('Every original signed source rowid differs')
    return np.asarray(fit), np.asarray(dev), np.asarray(fit_ids, dtype=np.int64), np.asarray(dev_ids, dtype=np.int64), {
        'source_rows': rows_count, 'warmup_rows': warmup, 'past_oof_rows': fit_i, 'development_rows': dev_i,
        'complete_buckets': windows, 'source_prefix_identity_sha256': identity.hexdigest(),
        'all_six_float32_source_values_exact': True, 'all_original_targets_types_rowids_exact': True,
        'references_updated_after_closed_bucket': True, 'production_replay': production,
        'all_four_cold_flags_exact': True,
        'cold_reference_transaction_counts_in_scope_order': {key: value.tolist() for key, value in cold_counts.items()}}


def stats(values):
    adapter.valid(values)
    return {name: {'rows': len(values), 'distinct': int(len(np.unique(values[:, j]))),
        'min': float(values[:, j].min()), 'max': float(values[:, j].max()),
        'mean': float(values[:, j].mean(dtype=np.float64)),
        'quantiles': list(map(float, np.quantile(values[:, j], [0, .25, .5, .75, 1])))}
        for j, name in enumerate(protocol.NAMES)}


def split_support(values, g, h):
    return {name: mechanism.column_splits(values[:, j], g, h) for j, name in enumerate(protocol.NAMES)}


def mixed_leaf_support(values, labels, inverse, g, h):
    groups = []
    for group in range(int(inverse.max()) + 1):
        chosen = inverse == group
        positives = int(labels[chosen].sum())
        if not 0 < positives < int(chosen.sum()):
            continue
        local = values[chosen]
        support = split_support(local, g[chosen], h[chosen])
        groups.append({'leaf_signature_group': group, 'rows': int(chosen.sum()), 'positives': positives,
            'normal': int(chosen.sum()) - positives,
            'varying_new_fields': [name for j, name in enumerate(protocol.NAMES) if np.any(local[:, j] != local[0, j])],
            'support': support})
    return groups


def load():
    # Reuse the already signed input/model loader, without re-running old audits or fits.
    _, data, record, model, train, dev, mf, md, weights, b = residual.load()
    return data, record, model, train, dev, mf, md, weights, b


def main():
    plan = protocol.specification()
    if candidate.baseline.experiment.stopped():
        raise InterruptedError('Stop requested before support audit')
    if REPORT.exists():
        record = v3.read(REPORT)
        if (record['protocol_sha256'] != v3.old.digest(protocol.OUTPUT)
                or record['audit_code_sha256'] != v3.old.digest(__file__)
                or v3.old.digest(ARRAYS) != record['arrays_sha256']
                or v3.old.digest(CONTRACT) != record['contract_sha256']):
            raise ValueError('Completed support evidence differs')
        print(json.dumps({'completed_support_not_repeated': True, 'new_research_fits': 0})); return
    if ARRAYS.exists() or CONTRACT.exists():
        raise ValueError('Preserve partial support outputs; no implicit overwrite')
    started = time.perf_counter()
    data, old, model, train, dev, mf, md, weights, b = load()
    _, nf, af, yf, tf, nd, ad, yd, td, controls, original, processor = data
    past, development, fit_ids, dev_ids, replay = source_replay(plan, yf, tf, yd, td)
    mean, scale = adapter.fit_scale(past)
    new_train, new_dev = adapter.extend(train, past, mean, scale), adapter.extend(dev, development, mean, scale)
    selected = new_train.get_data().toarray()[:, 122:]
    stages = {}
    for rounds, name in ((0, 'before_fit'), (50, 'after_saved50')):
        p = mechanism.probabilities_before(model, train, rounds)
        g, h = mechanism.derivatives(p, train.get_label(), train.get_weight())
        stages[name] = split_support(selected, g, h)
        if rounds == 50:
            final_g, final_h = g, h
    leaves = model.predict(train, pred_leaf=True).astype(np.int32)
    leaf_signatures, inverse = np.unique(leaves, axis=0, return_inverse=True)
    mixed = mixed_leaf_support(selected, yf, inverse, final_g, final_h)
    root_positive = sum(point['positive_gain_splits'] for point in stages['before_fit'].values())
    mixed_positive = sum(point['positive_gain_splits'] for group in mixed for point in group['support'].values())
    supported = root_positive > 0 and mixed_positive > 0 and any(group['varying_new_fields'] for group in mixed)
    arrays = {'past_amount': past, 'development_amount': development, 'mean': mean, 'scale': scale,
              'past_rowids': fit_ids, 'development_rowids': dev_ids, 'past_leaf_groups': inverse.astype(np.int32)}
    residual.previous.save_npz(ARRAYS, arrays)
    contract = {'format_version': 1, 'support_protocol_sha256': v3.old.digest(protocol.OUTPUT),
        'original_candidate_record_sha256': v3.old.digest(candidate.REPORT),
        'original_processor_sha256': old['processor_sha256'], 'original_selection_sha256': old['selection_sha256'],
        'original_scalar_sha256': old['scalar_sha256'], 'relative_arrays_path': ARRAYS.relative_to(v3.ROOT).as_posix(),
        'relative_arrays_sha256': v3.old.digest(ARRAYS), 'new_names': list(protocol.NAMES),
        'original_tree_feature_names': train.feature_names, 'tree_feature_names': new_train.feature_names,
        'original_tree_feature_count': train.num_col(), 'tree_feature_count': new_train.num_col(),
        'original_full_input_feature_count': 123, 'expanded_full_input_feature_count': 129,
        'past_scaling_mean': list(map(float, mean)), 'past_scaling_scale': list(map(float, scale)),
        'original_margin_labels_weights_preprocessing_unchanged': True,
        'closed_three_hour_bucket_required': True, 'eligible_past_oof_row_rate': 1.,
        'parameters': plan['parameters'], 'rounds': plan['rounds'], 'targets': plan['targets'],
        'candidate_declared_for_one_next_unit_fit': bool(supported), 'new_research_fits': 0,
        'predicted_performance_reported': False, 'independent_fraud_validation': False}
    v3.old.write_json(CONTRACT, contract)
    record = {'stage': 'completed_measured_relative_amount_support', 'new_research_fits': 0,
        'protocol_sha256': v3.old.digest(protocol.OUTPUT), 'audit_code_sha256': v3.old.digest(__file__),
        'arrays_sha256': v3.old.digest(ARRAYS), 'contract_sha256': v3.old.digest(CONTRACT),
        'old_candidate_record_sha256': v3.old.digest(candidate.REPORT), 'source_replay': replay,
        'past_stats': stats(past), 'development_stats': stats(development),
        'actual_tree_feature_count': new_train.num_col(), 'past_encoded_sha256': v3.array_digest(new_train.get_data().toarray()),
        'development_encoded_sha256': v3.array_digest(new_dev.get_data().toarray()),
        'stages': stages, 'native50_leaf_signatures': len(leaf_signatures), 'mixed_leaf_groups': mixed,
        'before_fit_positive_gain_splits': root_positive, 'mixed_leaf_positive_gain_splits': mixed_positive,
        'candidate_supported_by_measured_past': bool(supported),
        'native_histogram_bins_reproduced': False, 'predicted_performance_reported': False,
        'model_performance_measured_this_unit': False, 'old_model_performance_changed': False,
        'independent_fraud_validation': False, 'runtime_model_changed': False,
        'seconds': round(time.perf_counter() - started, 3)}
    v3.old.write_json(REPORT, record)
    print(json.dumps({k: record[k] for k in ('stage', 'new_research_fits', 'source_replay',
        'actual_tree_feature_count', 'before_fit_positive_gain_splits', 'mixed_leaf_positive_gain_splits',
        'candidate_supported_by_measured_past', 'seconds')}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
