"""Protect temporal selection, inclusive ties, numeric contracts and safe resume."""
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import bank_xgb_primary_temporal as primary
import verify_bank_xgb_primary_temporal as verifier


class TemporalPrimaryTests(unittest.TestCase):
    def test_selects_past_ap_not_recall_and_ties_choose_smaller_rounds(self):
        records = {str(r): {'ap': .5, 'diagnostic': {'recall': 1.0}} for r in primary.PREFIXES}
        records['100']['ap'] = records['400']['ap'] = .9
        self.assertEqual(100, primary.choose_prefix(records))

    def test_missing_prefix_and_nonfinite_metric_rejected(self):
        records = {str(r): {'ap': .5} for r in primary.PREFIXES}
        with self.assertRaises(ValueError):
            primary.choose_prefix({k: v for k, v in records.items() if k != '800'})
        records['800']['ap'] = float('nan')
        with self.assertRaises(ValueError):
            primary.choose_prefix(records)

    def test_equal_score_ties_cannot_hide_false_positives(self):
        y = np.array([1, 0, 1, 0], dtype=np.uint8)
        scores = np.array([.9, .9, .5, .1], dtype=np.float32)
        self.assertIsNone(verifier.independent_cut(y, scores, .9, 1.0))
        self.assertEqual(float(scores[0]), verifier.independent_cut(y, scores, .5, .5))

    def test_frozen_cut_remains_frozen_even_when_diagnostic_changes(self):
        y = np.array([1, 0, 1, 0], dtype=np.uint8)
        t = np.array([b'1.0', b'0', b'3.0', b'0'], dtype='S16')
        targets = {'precision': .9, 'recall': .8, 'each_observed_type_recall': .5, 'maximum_alert_rate': 1.0}
        scores = np.array([.95, .8, .7, .1], dtype=np.float32)
        fixed = primary.evaluate(y, t, scores, targets, .75)
        diagnostic = primary.evaluate(y, t, scores, targets, select=True)
        self.assertEqual(.75, fixed['policy']['threshold'])
        self.assertEqual(1, fixed['diagnostic']['confusion']['fp'])
        self.assertNotEqual(fixed['policy']['threshold'], diagnostic['policy']['threshold'])
        self.assertFalse(fixed['all_goals_passed'])

    def test_null_cut_produces_no_alerts(self):
        y = np.array([1, 0], dtype=np.uint8)
        t = np.array([b'1.0', b'0'], dtype='S16')
        targets = {'precision': .9, 'recall': .8, 'each_observed_type_recall': .5, 'maximum_alert_rate': .02}
        r = primary.evaluate(y, t, np.array([.9, .1]), targets, None)
        self.assertEqual(0, r['diagnostic']['alert_count'])
        self.assertFalse(r['goal_checks']['precision'])

    def test_invalid_prediction_and_cut_rejected(self):
        y = np.array([1, 0], dtype=np.uint8)
        t = np.array([b'1.0', b'0'], dtype='S16')
        targets = {'precision': .9, 'recall': .8, 'each_observed_type_recall': .5, 'maximum_alert_rate': .02}
        for score in (np.array([np.nan, .1]), np.array([1.1, .1])):
            with self.assertRaises(ValueError):
                primary.evaluate(y, t, score, targets, .5)
        with self.assertRaises(ValueError):
            primary.evaluate(y, t, np.array([.9, .1]), targets, float('nan'))

    def test_temporal_population_cannot_be_silently_changed(self):
        con = sqlite3.connect(':memory:')
        con.execute('CREATE TABLE events(event_date TEXT)')
        con.executemany('INSERT INTO events VALUES(?)', [('20210930',), ('20211001',), ('20220101',)])
        with self.assertRaises(ValueError):
            primary.temporal_counts(con)
        con.close()

    def test_observed_type_failure_blocks_goals_despite_high_overall_recall(self):
        target = {'precision': .9, 'recall': .8, 'each_observed_type_recall': .5, 'maximum_alert_rate': .02}
        result = {'precision_defined': True, 'precision': .95, 'recall': .85, 'alert_rate': .01,
                  'subtypes': {'1.0': {'recall': 1.0}, '7.0': {'recall': 0.0}}}
        self.assertFalse(primary.goals(result, target)['each_observed_type_recall'])

    def test_stop_is_strict_boolean(self):
        with patch.object(primary, 'read', return_value={'stop': True}):
            self.assertTrue(primary.stopped())
        with patch.object(primary, 'read', return_value={'stop': 'false'}):
            with self.assertRaises(ValueError):
                primary.stopped()

    def test_changed_evidence_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'evidence.txt'
            path.write_text('old', encoding='utf-8')
            with patch.object(primary, 'ROOT', Path(directory)):
                signature = {'evidence.txt': primary.digest(path)}
                self.assertEqual([], primary.guard(signature)['mismatches'])
                path.write_text('changed', encoding='utf-8')
                with self.assertRaises(ValueError):
                    primary.guard(signature)

    def test_save_block_rejects_fractional_category(self):
        x = np.zeros((2, 142), dtype=np.float32)
        x[0, 2] = .5
        with self.assertRaises(ValueError):
            primary.save_block('invalid', (x, np.array([1, 0], dtype=np.uint8), np.array([b'1.0', b'0'])))


if __name__ == '__main__':
    unittest.main()
