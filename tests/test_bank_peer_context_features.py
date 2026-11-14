import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from bank_peer_context_features import FEATURE_NAMES, PeerContextState
from audit_bank_hard_context import exact_matches
from test_bank_context_v3_features import row


def named(state, rows):
    return [dict(zip(FEATURE_NAMES, vector, strict=True)) for vector in state.snapshot(rows)]


class PeerContextTest(unittest.TestCase):
    def test_empty_history_has_finite_declared_schema(self):
        vector = PeerContextState().snapshot([row()])[0]
        self.assertEqual(len(FEATURE_NAMES), 52)
        self.assertEqual(len(set(FEATURE_NAMES)), 52)
        self.assertEqual(len(vector), 52)
        self.assertTrue(all(math.isfinite(value) for value in vector))

    def test_new_sender_uses_other_accounts_history_and_recipient_history(self):
        state = PeerContextState()
        state.add([row(day='20220101', sender='old', recipient='receiver', amount=100)])
        new = named(state, [row(day='20220102', sender='new', recipient='receiver', amount=900)])[0]
        self.assertEqual(new['v5_peer_all_windows_cold'], 0)
        self.assertEqual(new['v5_recipient_all_windows_cold'], 0)
        self.assertAlmostEqual(new['v5_peer_all_windows_amount_log_mean'], math.log1p(100))
        self.assertGreater(new['v5_peer_all_windows_amount_log_zscore'], 0)

    def test_current_bucket_is_not_added_by_snapshot(self):
        state = PeerContextState()
        state.add([row(day='20220101')])
        current = [row(day='20220102'), row(day='20220102', sender='other', amount=999)]
        a = state.snapshot(current)
        self.assertEqual(a, state.snapshot(current))
        self.assertEqual(named(state, current)[0]['v5_peer_all_windows_history_count_log'], math.log1p(1))

    def test_order_and_account_renaming_do_not_change_features(self):
        earlier = [row(day='20220101', sender='x', recipient='a', amount=50),
                   row(day='20220101', sender='y', recipient='b', amount=200)]
        current = [row(day='20220102', sender='x', recipient='b', amount=100),
                   row(day='20220102', sender='y', recipient='a', amount=300)]
        state = PeerContextState(); state.add(earlier)
        reverse = PeerContextState(); reverse.add(earlier[::-1])
        self.assertEqual(state.snapshot(current), reverse.snapshot(current[::-1])[::-1])
        def rename(rows):
            return [{**r, '출금계좌일련번호': 'new-' + r['출금계좌일련번호'],
                     '입금계좌일련번호': 'new-' + r['입금계좌일련번호']} for r in rows]
        renamed = PeerContextState(); renamed.add(rename(earlier))
        self.assertEqual(state.snapshot(current), renamed.snapshot(rename(current)))

    def test_same_hour_reference_excludes_other_hours(self):
        state = PeerContextState()
        state.add([row(hour=0)])
        state.add([row(hour=3, amount=900)])
        current = named(state, [row(day='20220102', hour=0)])[0]
        self.assertEqual(current['v5_peer_all_windows_history_count_log'], math.log1p(2))
        self.assertEqual(current['v5_peer_same_hour_windows_history_count_log'], math.log1p(1))
        self.assertAlmostEqual(current['v5_peer_same_hour_windows_amount_log_mean'], math.log1p(100))

    def test_current_peer_midrank_handles_ties_and_high_activity(self):
        rows = [row(sender='a'), row(sender='b'), row(sender='c'), row(sender='c', recipient='d')]
        vectors = named(PeerContextState(), rows)
        self.assertAlmostEqual(vectors[0]['v5_current_sender_count_percentile'], 1/3)
        self.assertAlmostEqual(vectors[2]['v5_current_sender_count_percentile'], 5/6)

    def test_recipient_identifier_is_institution_scoped(self):
        state = PeerContextState(); state.add([row()])
        new = row(day='20220102'); new['입금금융회사일련번호'] = 'other'
        vector = named(state, [new])[0]
        self.assertEqual(vector['v5_recipient_all_windows_cold'], 1)
        self.assertEqual(vector['v5_peer_all_windows_cold'], 0)

    def test_labels_same_future_and_mixed_buckets_are_rejected(self):
        state = PeerContextState()
        for extra in ('label', 'anomaly_type', 'description'):
            bad = row(); bad[extra] = 1
            with self.assertRaises(ValueError): state.snapshot([bad])
        with self.assertRaises(ValueError): state.snapshot([row(), row(hour=3)])
        state.add([row(day='20220103')])
        with self.assertRaises(ValueError): state.snapshot([row(day='20220102')])
        with self.assertRaises(ValueError): state.add([row(day='20220103')])

    def test_references_keep_all_observed_history(self):
        state = PeerContextState()
        for day in range(1, 25):
            state.add([row(day=f'202201{day:02d}')])
        vector = named(state, [row(day='20220125')])[0]
        self.assertEqual(vector['v5_peer_all_windows_history_count_log'], math.log1p(24))
        self.assertEqual(vector['v5_recipient_all_windows_history_count_log'], math.log1p(24))

    def test_exact_audit_checks_omitted_filter_columns_and_equal_nan(self):
        x = np.zeros((3, 142), dtype=np.float32); x[:, 2] = np.nan; x[2, 141] = 1
        np.testing.assert_array_equal(exact_matches(x, x[0]), [0, 1])


if __name__ == '__main__':
    unittest.main()
