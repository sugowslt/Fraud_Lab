"""Protect no-fit temporal reuse, strict contracts, tie handling and stop guards."""
import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import bank_xgb_primary_depth_control as control
import verify_bank_xgb_primary_depth_control as verifier


class DepthControlTests(unittest.TestCase):
    def test_stop_prevents_any_source_read_for_each_action(self):
        with patch.object(control.primary, 'stopped', return_value=True), patch.object(control, 'read') as read, \
             patch.object(control.warm_source, 'load_block') as load, patch.object(control, 'emit'):
            control.prepare()
            control.select()
            control.evaluate()
            read.assert_not_called()
            load.assert_not_called()

    def test_same_round_and_past_selected_comparison_deduplicate(self):
        prefixes = {str(r): {'ap': .5, 'policy': {'threshold': .4}} for r in control.PREFIXES}
        prefixes['200']['ap'] = .9
        selection = {'plan_sha256': 'frozen', 'development_rows_used': 0, 'prefixes': prefixes,
                     'selected_rounds': 200, 'comparison_rounds': [200], 'frozen_thresholds': {'200': .4}}
        with patch.object(control, 'digest', return_value='frozen'):
            control.selection_contract(selection)
            wrong = copy.deepcopy(selection)
            wrong['comparison_rounds'] = [200, 200]
            with self.assertRaises(ValueError):
                control.selection_contract(wrong)

    def test_future_selection_or_changed_cut_rejected(self):
        prefixes = {str(r): {'ap': .5, 'policy': {'threshold': .4}} for r in control.PREFIXES}
        prefixes['800']['ap'] = .9
        selection = {'plan_sha256': 'frozen', 'development_rows_used': 0, 'prefixes': prefixes,
                     'selected_rounds': 800, 'comparison_rounds': [200, 800], 'frozen_thresholds': {'200': .4, '800': .4}}
        with patch.object(control, 'digest', return_value='frozen'):
            for field, value in (('development_rows_used', 1), ('selected_rounds', 200),
                                 ('frozen_thresholds', {'200': .5, '800': .4})):
                wrong = copy.deepcopy(selection)
                wrong[field] = value
                with self.assertRaises(ValueError):
                    control.selection_contract(wrong)

    def test_goal_search_never_splits_equal_score_ties(self):
        y = np.array([1, 0], dtype=np.uint8)
        kinds = np.array([b'1.0', b'0'], dtype='S16')
        scores = np.array([.9, .9], dtype=np.float32)
        targets = {'precision': .9, 'recall': .8, 'each_observed_type_recall': .5, 'maximum_alert_rate': 1.0}
        result = verifier.independent_goal_search(y, kinds, scores, targets)
        self.assertEqual(1, result['distinct_thresholds_checked'])
        self.assertIsNone(result['selected'])

    def test_unseen_observed_type_cannot_be_hidden_by_overall_success(self):
        y = np.array([1, 1, 1, 1, 1, 0], dtype=np.uint8)
        kinds = np.array([b'1.0'] * 4 + [b'7.0', b'0'], dtype='S16')
        scores = np.array([.9, .9, .9, .9, .1, .8])
        targets = {'precision': .9, 'recall': .8, 'each_observed_type_recall': .5, 'maximum_alert_rate': 1.0}
        self.assertEqual(0, verifier.independent_goal_search(y, kinds, scores, targets)['eligible_thresholds'])

    def test_alert_budget_is_checked_alongside_precision_and_recall(self):
        y = np.array([1, 1, 0, 0], dtype=np.uint8)
        kinds = np.array([b'1.0', b'3.0', b'0', b'0'], dtype='S16')
        scores = np.array([.9, .8, .2, .1])
        targets = {'precision': .9, 'recall': .8, 'each_observed_type_recall': .5, 'maximum_alert_rate': .25}
        self.assertIsNone(verifier.independent_goal_search(y, kinds, scores, targets)['selected'])
        targets['maximum_alert_rate'] = .5
        self.assertEqual({'threshold': .8, 'tp': 2, 'fp': 0}, verifier.independent_goal_search(y, kinds, scores, targets)['selected'])

    def test_exchange_counts_actual_lost_and_new_alerts(self):
        y = np.array([1, 1, 0, 0], dtype=np.uint8)
        old, new = np.array([True, False, True, False]), np.array([False, True, False, True])
        expected = {'lost_tp': 1, 'new_tp': 1, 'removed_fp': 1, 'new_fp': 1}
        self.assertEqual(expected, control.exchange(y, old, new))
        self.assertEqual(expected, verifier.independent_exchange(y, old, new))

    def test_null_threshold_means_no_alerts(self):
        flags = control.subset_flag(np.array([.9, .1]), {'policy': {'threshold': None}})
        self.assertFalse(flags.any())


if __name__ == '__main__':
    unittest.main()
