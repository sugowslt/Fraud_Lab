"""Leakage, selection and failure boundaries of the rolling raw142 experiment."""
import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import bank_xgb_primary_rolling as rolling
import verify_bank_xgb_primary_rolling as verification


class RollingContractTests(unittest.TestCase):
    def test_future_only_categories_do_not_enter_fit_vocabulary(self):
        x = np.zeros((3, 142), dtype=np.float32)
        x[:, 2], x[:, 3] = [10, 20, 99], [1, 1, 7]
        coded, maps = verification.recode(x, 2)
        self.assertEqual(maps, {'2': [10.0, 20.0], '3': [1.0]})
        self.assertTrue(np.isnan(coded[2, 2:4]).all())
        np.testing.assert_equal(x[:, 2], [10, 20, 99])

    def test_disjoint_past_dates(self):
        rolling.validate_dates(rolling.FOLDS)
        folds = copy.deepcopy(list(rolling.FOLDS))
        folds[1]['development_start'] = folds[0]['development_end']
        with self.assertRaises(ValueError):
            rolling.validate_dates(folds)

    def test_fit_cannot_include_validation(self):
        folds = copy.deepcopy(list(rolling.FOLDS))
        folds[0]['fit_end'] = folds[0]['development_start']
        with self.assertRaises(ValueError):
            rolling.validate_dates(folds)

    def test_future_development_cannot_enter_round_selection(self):
        folds = copy.deepcopy(list(rolling.FOLDS))
        folds[1]['development_end'] = '20220101'
        with self.assertRaises(ValueError):
            rolling.validate_dates(folds)

    def test_pool_keeps_input_order_and_labels(self):
        parts = [(np.array([1, 0]), np.array([b'1', b'0']), np.array([.9, .2])),
                 (np.array([0, 1]), np.array([b'0', b'2']), np.array([.1, .8]))]
        y, kinds, score = rolling.pool(parts)
        np.testing.assert_equal(y, [1, 0, 0, 1])
        np.testing.assert_equal(kinds, [b'1', b'0', b'0', b'2'])
        np.testing.assert_equal(score, [.9, .2, .1, .8])

    def test_pool_rejects_incomplete_or_misaligned_parts(self):
        part = (np.array([1]), np.array([b'1']), np.array([.9]))
        with self.assertRaises(ValueError):
            rolling.pool([part])
        with self.assertRaises(ValueError):
            rolling.pool([part, (np.array([1]), np.array([b'1']), np.array([.9, .8]))])

    def test_ap_tie_prefers_earlier_prefix(self):
        records = {str(k): {'ap': .8 if k in (100, 800) else .7} for k in rolling.PREFIXES}
        self.assertEqual(rolling.primary.choose_prefix(records), 100)

    def test_inclusive_ties_cannot_cherry_pick_positive(self):
        y, score = np.array([1, 0, 1]), np.array([.9, .9, .1])
        self.assertIsNone(verification.metrics.independent_cut(y, score, .9, 1.0))

    def test_selection_binds_cut_and_past_only_scope(self):
        records = {str(k): {'ap': .8 if k == 200 else .7, 'policy': {'threshold': .5}} for k in rolling.PREFIXES}
        value = {'plan_sha256': 'plan', 'development_rows_used': 0, 'selected_rounds': 200,
                 'frozen_threshold': .5, 'prefixes': records, 'fit_records_sha256': {}}
        with patch.object(rolling, 'digest', return_value='plan'):
            rolling.selection_contract(value)
            for field, change in (('frozen_threshold', .4), ('development_rows_used', 1), ('selected_rounds', 800)):
                changed = {**value, field: change}
                with self.assertRaises(ValueError):
                    rolling.selection_contract(changed)

    def test_pause_requires_boolean_and_respects_shared_stop(self):
        with patch.object(rolling.PAUSE.__class__, 'exists', return_value=True), patch.object(rolling, 'read', return_value={'stop': 'false'}):
            with self.assertRaises(ValueError):
                rolling.stopped()
        with patch.object(rolling.PAUSE.__class__, 'exists', return_value=False), patch.object(rolling.primary, 'stopped', return_value=True):
            self.assertTrue(rolling.stopped())

    def test_started_without_checkpoint_cannot_silently_refit(self):
        plan = {'populations': {'november-fit': {'rows': 1}}, 'feature_types': ['q']*142, 'parameters': {}}
        record = {'signature': {'plan_sha256': 'plan', 'fit_id': 'november', 'population': {'rows': 1}, 'rounds': 800},
                  'completed_rounds': 0, 'fit_started': True}
        with patch.object(rolling, 'inputs', return_value=(np.zeros((1,142)), np.array([1]), np.array([b'1']))), \
                patch.object(rolling, 'digest', return_value='plan'), patch.object(rolling, 'read', return_value=record), \
                patch.object(rolling.PLAN.__class__, 'exists', return_value=True), patch.object(rolling, 'stopped', return_value=False), \
                patch.object(rolling.xgb, 'QuantileDMatrix'), patch.object(rolling.xgb, 'train') as train:
            with self.assertRaises(ValueError):
                rolling.fit(plan, 'november')
            train.assert_not_called()

    def test_completed_artifact_change_cannot_trigger_refit(self):
        plan = {'populations': {'november-fit': {'rows': 1}}}
        record = {'signature': {'plan_sha256': 'plan', 'fit_id': 'november', 'population': {'rows': 1}, 'rounds': 800},
                  'artifact_sha256': 'different'}
        with patch.object(rolling, 'inputs', return_value=(np.zeros((1,142)), np.array([1]), np.array([b'1']))), \
                patch.object(rolling, 'digest', return_value='plan'), patch.object(rolling, 'read', return_value=record), \
                patch.object(rolling.PLAN.__class__, 'exists', return_value=True), patch.object(rolling.xgb, 'train') as train:
            with self.assertRaises(ValueError):
                rolling.fit(plan, 'november')
            train.assert_not_called()


if __name__ == '__main__':
    unittest.main()
