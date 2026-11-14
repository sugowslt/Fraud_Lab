from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import audit_bank_peer_fusion_failure as audit
import verify_bank_peer_fusion_failure as verify


class FusionFailureAuditTests(unittest.TestCase):
    def test_ties_count_normal_collision_and_subtype_coverage_exactly(self):
        y = np.array([1, 1, 1, 0, 0, 0])
        kinds = np.array([b'7.0', b'7.0', b'7.0', b'0', b'0', b'0'])
        s = np.array([.9, .8, .7, .8, .75, .1])
        targets = {'each_observed_type_recall': .5, 'maximum_alert_rate': 1.}
        result = audit.subtype_evidence(y, kinds, s, targets, 0)['7.0']
        point = result['first_fold_half_coverage']['minimum_alert_point']
        self.assertEqual((point['tp'], point['fp'], point['cohort_detected']), (2, 1, 2))
        self.assertEqual(result['normal_rows_at_or_above_each_positive_score']['quantiles']['median'], 1.)
        verify.direct_point(y, s, point, y == 1)
        verify.verify_night_bound(y, s, y == 1, result['pooled_night_optimistic_bound'])
        with self.assertRaises(ValueError):
            verify.direct_point(y, s, {**point, 'fp': 0}, y == 1)

    def test_rare_type_gets_equal_total_mass_but_higher_per_row_weight(self):
        y = np.array([0] * 8 + [1] * 4)
        kinds = np.array([b'0'] * 8 + [b'2.0'] * 3 + [b'5.0'])
        result = audit.weight_evidence(y, kinds)
        self.assertAlmostEqual(result['groups']['normal']['weight_mass_fraction'], .5)
        self.assertAlmostEqual(result['groups']['2.0']['weight_mass_fraction'], .25)
        self.assertAlmostEqual(result['groups']['5.0']['weight_mass_fraction'], .25)
        self.assertEqual(result['groups']['5.0']['weight_per_row'] / result['groups']['2.0']['weight_per_row'], 3.)

    def test_normal_shift_excludes_positive_rows_and_keeps_constant_changes(self):
        past = np.array([[0., 1.], [2., 1.], [100., 99.]])
        future = np.array([[2., 1.], [4., 2.], [-100., -99.]])
        y = np.array([0, 0, 1])
        result = audit.shift_evidence(past, future, y, y, ['count', 'cold'])
        self.assertEqual(result['largest_normal_mean_shifts'][0]['normal_mean_shift_in_past_normal_std'], 2.)
        self.assertEqual(result['past_constant_numeric_fields'][0]['future_changed_rows'], 1)
        with self.assertRaises(ValueError):
            audit.shift_evidence(past, future, y, y[:-1], ['count', 'cold'])

    def test_empty_cohort_and_nonfinite_distribution(self):
        self.assertEqual(audit.distribution(np.array([])), {'rows': 0})
        with self.assertRaises(ValueError):
            audit.distribution(np.array([np.nan]))

    def test_stop_prevents_original_data_reads_in_audit_and_verifier(self):
        with patch.object(audit.mlp.experiment, 'stopped', return_value=True), patch.object(audit, 'load_evidence') as load:
            audit.run()
            verify.run()
        load.assert_not_called()

    def test_completed_audit_cannot_be_overwritten(self):
        with patch.object(audit.mlp.experiment, 'stopped', return_value=False), patch.object(audit, 'REPORT') as report:
            report.exists.return_value = True
            with patch.object(audit, 'load_evidence') as load, self.assertRaises(ValueError):
                audit.run()
        load.assert_not_called()


if __name__ == '__main__':
    unittest.main()
