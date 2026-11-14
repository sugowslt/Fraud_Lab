import math
import sys
from pathlib import Path
import unittest

import numpy as np
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import bank_peer_fusion_amount_adapter as adapter
import audit_bank_peer_fusion_amount_support as audit
import verify_bank_peer_fusion_amount_support as verify


def rows(day, amounts=(10., 10., 30.)):
    return [{'rowid': i + 1, 'event_date': day, 'hour': 9, 'sender_bank': 'A', 'sender': str(i),
             'recipient_bank': 'B', 'recipient': str(i % 2), 'amount': amount,
             'fund': '0', 'channel': '2', 'label': 0, 'anomaly_type': '0.0'}
            for i, amount in enumerate(amounts)]


class AmountSupportTests(unittest.TestCase):
    def test_native_append_preserves_all_base_inputs(self):
        old = xgb.DMatrix(np.arange(244, dtype=np.float32).reshape(2, 122), label=[0, 1], weight=[1, 4],
            base_margin=[-.5, .5], feature_names=[f'f{i}' for i in range(122)], nthread=1)
        amounts = np.asarray([[0, 1, 2, 3, .5, .25], [2, 3, 4, 5, .75, .5]], dtype=np.float32)
        mean, scale = adapter.fit_scale(amounts)
        new = adapter.extend(old, amounts, mean, scale)
        self.assertEqual(new.num_col(), 128)
        np.testing.assert_array_equal(new.get_data().toarray()[:, :122], old.get_data().toarray())
        np.testing.assert_array_equal(new.get_weight(), old.get_weight())
        np.testing.assert_array_equal(new.get_base_margin(), old.get_base_margin())

    def test_invalid_relative_input_is_rejected(self):
        for value in (np.zeros((2, 5)), np.asarray([[0, 0, 0, 0, 1.1, .5]]),
                      np.asarray([[math.nan, 0, 0, 0, .5, .5]])):
            with self.assertRaises(ValueError):
                adapter.fit_scale(value)

    def test_past_scaling_never_uses_future(self):
        past = np.asarray([[1, 1, 1, 1, .5, .5], [3, 3, 3, 3, .5, .5]], dtype=np.float32)
        mean, scale = adapter.fit_scale(past)
        np.testing.assert_array_equal(mean, [2, 2, 2, 2, .5, .5])
        np.testing.assert_array_equal(scale, [1, 1, 1, 1, 1, 1])
        future = past.copy(); future[:, :4] += 100
        self.assertEqual(float(adapter.scaled(future, mean, scale)[0, 0]), 99.)

    def test_midrank_includes_complete_ties(self):
        self.assertEqual(audit.midrank([1, 1, 3], 1), 1 / 3)
        self.assertEqual(audit.midrank([1], 1), .5)
        with self.assertRaises(ValueError):
            audit.midrank([], 1)

    def test_cold_reference_and_strict_bucket_time(self):
        state = audit.Replay()
        result = state.bucket(rows('20210101'))
        np.testing.assert_array_equal(np.asarray(list(result.values()))[:, :4], 0.)
        with self.assertRaises(ValueError):
            state.bucket(rows('20210101'))
        with self.assertRaises(ValueError):
            audit.Replay().bucket(rows('20210101') + rows('20210102'))

    def test_independent_replay_matches_production_feature_definition(self):
        state, original = audit.Replay(), audit.candidate.baseline.experiment.peer.builder.features.PeerContextState()
        names = audit.candidate.baseline.experiment.peer.builder.features.FEATURE_NAMES
        columns = [names.index(n) for n in audit.protocol.NAMES]
        for day, amounts in (('20210101', (10., 10., 30.)), ('20210102', (20., 1., 30.)),
                             ('20210103', (20., 20., 20.))):
            events = rows(day, amounts)
            raw = [audit.v3.old.base.row_event(r) for r in events]
            expected = np.asarray(original.snapshot(raw), dtype=np.float32)[:, columns]
            result = state.bucket(events)
            np.testing.assert_array_equal(np.asarray([result[r['rowid']] for r in events], dtype=np.float32), expected)
            original.add(raw)

    def test_current_peer_order_does_not_change_relative_inputs(self):
        events = rows('20210101')
        a, b = audit.Replay().bucket(events), audit.Replay().bucket(list(reversed(events)))
        self.assertEqual(a, b)

    def test_direct_bound_split_sum_includes_ties(self):
        values = np.repeat(np.asarray([0, 1], dtype=np.float32), 40)
        gradients = np.repeat(np.asarray([-1, 1], dtype=np.float32), 40)
        hessians = np.ones(80, dtype=np.float32)
        point = audit.mechanism.column_splits(values, gradients, hessians)
        self.assertGreater(point['positive_gain_splits'], 0)
        self.assertEqual(verify.check_cut(values, gradients, hessians, point), 1)
        point['best']['left_rows'] += 1
        with self.assertRaises(ValueError):
            verify.check_cut(values, gradients, hessians, point)


if __name__ == '__main__':
    unittest.main()
