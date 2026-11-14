from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import expit
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import audit_bank_peer_fusion_preserving as audit
import verify_bank_peer_fusion_preserving as replay
import bank_peer_fusion_offset_protocol as protocol


class PreservingFusionTests(unittest.TestCase):
    def test_bounded_support_matches_exhaustive_inclusive_oracle_with_ties(self):
        y = np.array([0, 0, 0, 1, 1, 1])
        margin = np.array([2., 1., 1., 1., 1., -2.])
        cohort = y == 1
        for delta in (0., .5, 1.):
            for budget in (0, 1, 2, 3):
                bound = audit.bounded_support(y, cohort, margin, delta, budget, 2)
                maximum, minimum = replay.direct_bound(y, cohort, margin, delta, budget, 2)
                self.assertEqual(bound['oracle_maximum_cohort_detected'], maximum)
                self.assertEqual(bound['oracle_minimum_fp_for_required'], minimum)
        zero = audit.bounded_support(y, cohort, margin, 0., 2, 2)
        self.assertEqual(zero['oracle_minimum_fp_for_required'], 3)
        self.assertEqual(zero['oracle_maximum_cohort_detected'], 0)

    def test_bound_rejects_invalid_alignment_and_nonpositive_cohort(self):
        y, mask, margin = np.array([0, 1]), np.array([False, True]), np.array([0., 1.])
        for labels, cohort, values, delta, budget, required in (
                (y, mask[:-1], margin, 1., 1, 1), (y, ~mask, margin, 1., 1, 1),
                (y, mask, np.array([0., np.nan]), 1., 1, 1), (y, mask, margin, -1., 1, 1),
                (y, mask, margin, 1., -1, 1), (y, mask, margin, 1., 1, 2)):
            with self.assertRaises(ValueError):
                audit.bounded_support(labels, cohort, values, delta, budget, required)

    def test_subtype_exchanges_do_not_hide_lost_or_false_detections(self):
        labels = np.array([1, 1, 1, 0, 0])
        kinds = np.array([b'3.0', b'7.0', b'3.0', b'0', b'0'])
        old = np.array([True, True, False, True, False])
        new = np.array([False, True, True, False, True])
        counts, _ = audit.exchanges(labels, kinds, old, new)
        self.assertEqual(counts['lost_positive']['positive_types'], {'3.0': 1, '7.0': 0})
        self.assertEqual(counts['recovered_positive']['rows'], 1)
        self.assertEqual(counts['new_false_positive']['rows'], 1)
        self.assertEqual(counts['removed_false_positive']['rows'], 1)

    def test_large_margin_gap_preserved_but_small_gap_may_reverse(self):
        base = np.array([4., 1., .5])
        corrected = base + np.array([-1., 1., 1.])
        self.assertGreater(corrected[0], corrected[1])
        small = np.array([1., .5]) + np.array([-1., 1.])
        self.assertLess(small[0], small[1])
        self.assertEqual(protocol.ROUNDS * protocol.PARAMETERS['eta'] * protocol.PARAMETERS['max_delta_step'], 1.)

    def test_local_xgboost_offset_leaf_bound_and_reload_without_source_fit(self):
        x = np.tile([[0., 1.], [1., 0.]], (128, 1))
        y = np.tile([0, 1], 128)
        margin = np.where(y == 1, -2., 2.).astype(np.float32)
        matrix = xgb.DMatrix(x, label=y, base_margin=margin, nthread=2)
        model = xgb.train({**protocol.PARAMETERS, 'nthread': 2}, matrix, num_boost_round=3)
        raw = model.predict(matrix, output_margin=True)
        residual = raw - margin
        self.assertTrue(np.max(np.abs(residual)) <= .06001)
        self.assertTrue(np.max(np.abs(residual)) > .01)
        self.assertTrue(np.allclose(expit(raw), model.predict(matrix), atol=1e-7))
        self.assertFalse(np.array_equal(model.predict(matrix), model.predict(xgb.DMatrix(x))))
        for tree in model.get_dump(dump_format='json'):
            import json
            nodes = [json.loads(tree)]
            while nodes:
                node = nodes.pop()
                if 'leaf' in node:
                    self.assertLessEqual(abs(node['leaf']), .0200001)
                nodes.extend(node.get('children', []))
        with tempfile.TemporaryDirectory(dir=audit.v3.ROOT / 'data/work-state') as folder:
            path = Path(folder) / 'model.ubj'
            model.save_model(path)
            restored = xgb.Booster(model_file=path)
            self.assertTrue(np.array_equal(restored.predict(matrix), model.predict(matrix)))
        # Only a256-row fixture; not a research model or independent evaluation.

    def test_stop_prevents_source_reads_audit_verification_and_declaration(self):
        with patch.object(audit.baseline.experiment, 'stopped', return_value=True), \
                patch.object(audit, 'load') as load, patch.object(protocol, 'expected') as expected:
            audit.run()
            replay.main()
            protocol.main()
        load.assert_not_called()
        expected.assert_not_called()

    def test_protocol_refuses_oracle_failure_or_future_boundary(self):
        parent = audit.v3.read(audit.v3.ROOT / 'reports/bank_peer_fusion_protocol.json')
        relative = audit.v3.read(audit.relative.protocol.OUTPUT)
        report = {'stage': 'preserving_score_context_audit_completed', 'new_models_fit': 0,
                  'targets': parent['targets'], 'fit_rows': 307971, 'fit_positives': 609,
                  'bounded_correction_night_oracles': {'1.0': {'oracle_can_support_required': True, 'correction_absolute_bound': 1.}},
                  'bounded_candidate_investigation_not_ruled_out_by_night_oracle': True,
                  'signature': {'input_signature': {'fixture': True}}, 'candidates': {'history142': {}}}
        verification = {'stage': 'preserving_audit_direct_counts_verified', 'new_models_fit': 0,
                        'same_source_rows_targets_scores_verified': True}
        untouched = deepcopy(parent)
        plan = protocol.design(parent, relative, report, verification)
        self.assertEqual(plan['weights'], parent['meta_training']['weights'])
        self.assertFalse(plan['new_oracle_scores_used_for_learning'])
        self.assertEqual(plan['planned_new_fits'], 1)
        self.assertEqual(parent, untouched)
        report['bounded_candidate_investigation_not_ruled_out_by_night_oracle'] = False
        with self.assertRaises(ValueError):
            protocol.design(parent, relative, report, verification)
        report['bounded_candidate_investigation_not_ruled_out_by_night_oracle'] = True
        parent['development_folds'][0]['fold']['fit_end'] = '20241231'
        with self.assertRaises(ValueError):
            protocol.design(parent, relative, report, verification)


if __name__ == '__main__':
    unittest.main()
