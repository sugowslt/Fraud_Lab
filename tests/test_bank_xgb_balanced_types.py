import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import bank_xgb_balanced_types as m
import verify_bank_xgb_balanced_types as independent
from select_bank_mechanism_policy import array_digest

TARGET = {'precision': .9, 'maximum_alert_rate': .5, 'recall': .8, 'each_observed_type_recall': .5}


class BalancedTypeTests(unittest.TestCase):
    def data(self):
        return np.array([0]*12+[1]*8, np.uint8), np.array([b'1.0']*12+[b'1.0']*6+[b'3.0', b'5.0'])

    def test_positive_balance_preserves_mass_and_normal_weight(self):
        y, kinds = self.data()
        for power in (.5, 1.):
            weights, ledger = m.balanced_weights(y, kinds, power)
            np.testing.assert_array_equal(weights[y == 0], np.ones(12))
            self.assertAlmostEqual(weights[y == 1].sum(dtype=np.float64), 8, places=6)
            np.testing.assert_allclose(weights, independent.independent_weights(y, kinds, power), rtol=1e-7, atol=1e-7)
            self.assertGreater(ledger['5.0']['native_float32_weight'], ledger['1.0']['native_float32_weight'])

    def test_inverse_power_equalizes_type_mass(self):
        y, kinds = self.data(); weights, _ = m.balanced_weights(y, kinds, 1.)
        mass = [weights[(y == 1) & (kinds == code)].sum(dtype=np.float64) for code in (b'1.0', b'3.0', b'5.0')]
        np.testing.assert_allclose(mass, [8/3]*3, rtol=1e-7)

    def test_normal_type_codes_do_not_affect_balance(self):
        y, kinds = self.data(); before = m.balanced_weights(y, kinds, .5)[0]
        kinds[y == 0] = b'7.0'
        np.testing.assert_array_equal(before, m.balanced_weights(y, kinds, .5)[0])

    def test_weights_reject_bad_labels_power_and_alignment(self):
        for y, kinds, power in ((np.array([2, 0]), np.array([b'1', b'2']), .5), (np.array([1, 1]), np.array([b'1', b'2']), .5),
                                (np.array([0, 1]), np.array([b'1']), .5), (np.array([0, 1]), np.array([b'1', b'2']), 3)):
            with self.assertRaises(ValueError): m.balanced_weights(y, kinds, power)

    def test_pooled_precision_cannot_hide_one_period_failure(self):
        # High cut: period0 has no alerts; low cut: period1P.5. PooledP.9 cannot qualify.
        y = np.array([1]*8+[1, 0], np.uint8); kinds = np.full(10, b'1.0'); score = np.array([.8]*8+[.9, .9]); period = np.array([0]*8+[1]*2)
        result, _ = m.period_search(y, kinds, score, period, {**TARGET, 'maximum_alert_rate': 1.})
        self.assertIsNone(result['threshold'])

    def test_ties_cannot_be_split_within_or_across_periods(self):
        y = np.array([1, 0, 1, 0], np.uint8); kinds = np.full(4, b'1.0'); score = np.array([.9, .9, .9, .2]); period = np.array([0, 0, 1, 1])
        result, _ = m.period_search(y, kinds, score, period, {**TARGET, 'maximum_alert_rate': 1.})
        self.assertIsNone(result['threshold'])

    def test_empty_alert_period_cannot_qualify(self):
        y = np.array([1, 0, 1, 0], np.uint8); kinds = np.full(4, b'1.0'); score = np.array([.8, .9, .7, .1]); period = np.array([0, 0, 1, 1])
        result, _ = m.period_search(y, kinds, score, period, TARGET)
        self.assertIsNone(result['threshold'])

    def test_each_period_budget_cannot_be_hidden_in_average(self):
        y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 1, 0], np.uint8); kinds = np.full(10, b'1.0')
        score = np.array([.9, .1, .1, .1, .1, .1, .1, .1, .9, .1]); period = np.array([0]*8+[1]*2)
        result, _ = m.period_search(y, kinds, score, period, {**TARGET, 'maximum_alert_rate': .3})
        self.assertIsNone(result['threshold'])

    def test_rare_type_and_period_minima_match_independent_grid(self):
        y = np.array([1, 1, 0, 0, 1, 1, 0, 0], np.uint8)
        kinds = np.array([b'1.0', b'5.0', b'0', b'0']*2); score = np.array([.9, .8, .1, .1, .95, .75, .1, .1]); period = np.array([0]*4+[1]*4)
        a, ag = m.period_search(y, kinds, score, period, TARGET); b, bg = independent.independent_search(y, kinds, score, period, TARGET)
        self.assertEqual(a, b); self.assertEqual(a['threshold'], .75); self.assertEqual(a['minimum_period_type_recall'], 1)
        for key in ag: np.testing.assert_array_equal(ag[key], bg[key])

    def test_common_search_rejects_unaligned_nan_or_missing_period(self):
        y = np.array([1, 0, 1, 0], np.uint8); kinds = np.full(4, b'1.0')
        for score, period in ((np.array([.8, np.nan, .9, .1]), np.array([0, 0, 1, 1])),
                              (np.array([.8, .1, .9, .1]), np.zeros(4)), (np.array([.8, .1]), np.array([0, 0, 1, 1]))):
            with self.assertRaises(ValueError): m.period_search(y, kinds, score, period, TARGET)

    def test_missing_positive_period_rejected(self):
        y = np.array([1, 0, 0, 0], np.uint8); kinds = np.full(4, b'1.0')
        with self.assertRaises(ValueError): m.period_search(y, kinds, np.array([.9, .1, .8, .2]), np.array([0, 0, 1, 1]), TARGET)

    def test_ascending_histogram_agrees_on_random_tie_grids(self):
        rng = np.random.default_rng(42)
        for _ in range(8):
            y = rng.integers(0, 2, size=40, dtype=np.uint8); y[0] = y[20] = 1
            kinds = rng.choice(np.array([b'1.0', b'3.0', b'5.0']), size=40); score = rng.integers(0, 10, size=40)/10
            period = np.repeat([0, 1], 20); target = {**TARGET, 'precision': .6, 'maximum_alert_rate': .8}
            a, ag = m.period_search(y, kinds, score, period, target); b, bg = independent.independent_search(y, kinds, score, period, target)
            self.assertEqual(a, b)
            for key in ag: np.testing.assert_array_equal(ag[key], bg[key])

    def test_candidate_order_and_smaller_power_tie(self):
        entry = {'search': {'threshold': .5, 'minimum_period_type_recall': .2, 'minimum_period_recall': .6}, 'ap': .8}
        candidates = {'p05': entry, 'p1': json.loads(json.dumps(entry))}
        self.assertEqual(m.choose(candidates), 'p05'); self.assertEqual(independent.independent_choice(candidates), 'p05')
        candidates['p1']['search']['minimum_period_type_recall'] = .3
        self.assertEqual(m.choose(candidates), 'p1')

    def test_no_feasible_candidate_has_no_full_fit_choice(self):
        c = {key: {'search': {'threshold': None}} for key in m.POWERS}
        self.assertIsNone(m.choose(c)); self.assertIsNone(independent.independent_choice(c))

    def test_own_pause_is_boolean_and_shared_stop_preserved(self):
        with patch.object(m, 'PAUSE') as pause, patch.object(m, 'read', return_value={'stop': 'false'}):
            pause.exists.return_value = True
            with self.assertRaises(ValueError): m.stopped()
        with patch.object(m, 'PAUSE') as pause, patch.object(m.primary, 'stopped', return_value=True):
            pause.exists.return_value = False
            self.assertTrue(m.stopped())

    def test_invalid_fit_block_rejected_before_loading(self):
        with patch.object(m, 'inputs') as load:
            with self.assertRaises(ValueError): m.fit({}, 'p1', 'development')
            load.assert_not_called()

    def test_stop_before_matrix_and_completed_fit_not_repeated(self):
        y, kinds = self.data(); x = np.zeros((len(y), 142), np.float32); weights, _ = m.balanced_weights(y, kinds, .5)
        plan = {'populations': {'november-fit': {'feature_sha256': array_digest(x), 'target_sha256': array_digest(y, kinds)}},
                'fit_weights': {'november-fit': {'p05': {'array_sha256': array_digest(weights)}}}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'reports').mkdir(); output = root/'models'; output.mkdir(); cache = root/'cache'; cache.mkdir()
            protocol = root/'plan.json'; protocol.write_text('{}')
            with patch.multiple(m, ROOT=root, OUTPUT=output, CACHE=cache, PLAN=protocol), patch.object(m, 'inputs', return_value=(x, y, kinds)), patch.object(m, 'stopped', return_value=True), patch.object(m.xgb, 'train') as train, patch.object(m.xgb, 'QuantileDMatrix') as matrix:
                self.assertIsNone(m.fit(plan, 'p05', 'november-fit'))
                path = root/'reports/bank_xgb_balanced_types_p05-november_fit.json'; record = m.read(path)
                self.assertEqual(record['new_research_fits'], 0)
                artifact = output/'p05-november.ubj'; artifact.write_bytes(b'unit-test-artifact')
                record['artifact_sha256'] = m.digest(artifact); m.write(path, record)
                self.assertEqual(m.fit(plan, 'p05', 'november-fit')['artifact_sha256'], m.digest(artifact))
                train.assert_not_called(); matrix.assert_not_called()

    def test_two_slot_checkpoint_preserves_committed_model_on_injected_write_failure(self):
        class FakeModel:
            rounds = 50
            def num_boosted_rounds(self): return self.rounds
            def save_model(self, path): Path(path).write_bytes(str(self.rounds).encode())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); output = root/'models'; output.mkdir(); path = root/'record.json'
            r = {'fit_id': 'unit', 'training_segments': [{'start_round': 0, 'end_round': 0, 'seconds': 0}]}
            with patch.multiple(m, ROOT=root, OUTPUT=output), patch.object(m, 'stopped', return_value=False):
                callback = m.Checkpoint(r, path); model = FakeModel(); callback.after_iteration(model, 49, {})
                committed = m.read(path); saved_sha = m.digest(root/committed['checkpoint_path']); model.rounds = 100
                with patch.object(m, 'write', side_effect=RuntimeError('injected unit-test atomic record failure')):
                    with self.assertRaises(RuntimeError): callback.after_iteration(model, 99, {})
                self.assertEqual(m.read(path), committed)
                self.assertEqual(m.digest(root/committed['checkpoint_path']), saved_sha)


if __name__ == '__main__':
    unittest.main()
