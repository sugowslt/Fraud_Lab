from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import expit
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import audit_bank_peer_fusion_offset_mechanism as audit
import verify_bank_peer_fusion_offset_mechanism as replay
import test_bank_peer_fusion_offset as fixture


class OffsetMechanismTests(unittest.TestCase):
    def test_clipped_identical_children_have_negative_gain_even_when_free_gain_positive(self):
        parent, w = audit.gain(-1000., 40.)
        a, wa = audit.gain(-900., 20.)
        b, wb = audit.gain(-100., 20.)
        self.assertEqual(float(w), 1.)
        self.assertEqual(float(wa), float(wb))
        self.assertEqual(float(a + b - parent), -10.)
        free = audit.gain(-900., 20., 0.)[0] + audit.gain(-100., 20., 0.)[0] - audit.gain(-1000., 40., 0.)[0]
        self.assertGreater(float(free), 0.)

    def test_all_tied_threshold_rows_stay_together_and_min_hessian_enforced(self):
        x = np.array([0., 0., 1., 1.], dtype=np.float32)
        g = np.array([-450., -450., -50., -50.], dtype=np.float32)
        result = audit.column_splits(x, g, np.full(4, 10., dtype=np.float32))
        self.assertEqual(result['distinct_thresholds'], 1)
        self.assertEqual(result['eligible_splits'], 1)
        self.assertEqual(result['both_children_same_saturated_weight'], 1)
        self.assertEqual(result['positive_gain_splits'], 0)
        self.assertEqual(result['best']['left_rows'], 2)
        self.assertEqual(result['best']['split_gain'], -10.)
        self.assertEqual(audit.column_splits(x, g, np.full(4, 4., dtype=np.float32))['eligible_splits'], 0)

    def test_native_derivatives_keep_sample_weights_hessian_floor_and_reject_invalid(self):
        p, y, w = np.array([0., 1., .5], np.float32), np.array([1., 0., 1.], np.float32), np.array([2., 3., 4.], np.float32)
        g, h = audit.derivatives(p, y, w)
        self.assertTrue(np.array_equal(g, np.array([-2., 3., -2.], np.float32)))
        self.assertGreater(h[0], 0.)
        self.assertEqual(h[2], 1.)
        for invalid in (p.astype(np.float64), np.array([0., np.nan, .5], np.float32)):
            with self.assertRaises(ValueError):
                audit.derivatives(invalid, y, w)
        with self.assertRaises(ValueError):
            audit.gain(-1., 0.)

    def numeric_fixture(self):
        numeric, codes, _, processor, _, _, _ = fixture.BoundedOffsetTests().fixture()
        numeric[:, 0] = -13.815509557963773
        margin = numeric[:, 0].astype(np.float32)
        matrix, _, _ = audit.candidate.prepare(numeric, codes, processor, margin=margin, labels=np.ones(256))
        model = xgb.train(dict(audit.candidate.protocol.PARAMETERS), matrix, num_boost_round=50)
        return model, matrix, margin

    def test_new_formula_fixes_large_margin_addition_without_claiming_old_contract_passed(self):
        model, matrix, margin = self.numeric_fixture()
        _, old = audit.rejected.measure(model, matrix, margin)
        self.assertFalse(old['original_frozen_numeric_contract_passed'])
        scores, numerical = audit.compose(model, matrix, margin=margin)
        self.assertTrue(numerical['numeric_contract_passed'])
        self.assertLessEqual(numerical['maximum_absolute_composed_correction'], 1.00001)
        self.assertLessEqual(numerical['base_margin_addition_max_error'], 1e-5)
        self.assertTrue(np.allclose(scores, expit(margin.astype(np.float64) + audit.leaf_reference(model, matrix)), atol=1e-10))
        self.assertTrue(np.array_equal(matrix.get_base_margin(), margin))
        for bad in (None, margin[:-1], margin.astype(np.float64), np.zeros_like(margin)):
            with self.assertRaises(ValueError):
                audit.compose(model, matrix, margin=bad)

    def test_new_formula_saved_booster_reload_scores_exact(self):
        model, matrix, margin = self.numeric_fixture()
        before, proof = audit.compose(model, matrix, margin=margin)
        with tempfile.TemporaryDirectory(dir=audit.v3.ROOT / 'data/work-state') as folder:
            path = Path(folder) / 'existing.ubj'
            model.save_model(path)
            restored = xgb.Booster(model_file=path)
            after, replayed = audit.compose(restored, matrix, margin=margin)
        self.assertTrue(np.array_equal(before, after))
        self.assertEqual(proof, replayed)

    def test_zero_tree_predictor_does_not_fit_and_uses_explicit_margin(self):
        _, matrix, margin = self.numeric_fixture()
        with patch.object(audit.xgb, 'train', side_effect=AssertionError('No fit allowed')):
            scores = audit.probabilities_before(None, matrix, 0)
        self.assertTrue(np.allclose(scores, expit(margin), atol=1e-12, rtol=1e-6))

    def test_stop_prevents_declaration_source_reads_and_audit_or_verifier_work(self):
        with patch.object(audit.baseline.experiment, 'stopped', return_value=True), \
                patch.object(audit.protocol, 'expected') as expected, patch.object(audit.rejected, 'load') as load:
            audit.protocol.main()
            audit.run()
            replay.main()
        expected.assert_not_called()
        load.assert_not_called()


if __name__ == '__main__':
    unittest.main()
