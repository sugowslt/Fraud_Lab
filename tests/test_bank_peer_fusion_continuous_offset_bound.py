import itertools
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.special import expit
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import bank_peer_fusion_continuous_offset_bound as bound


class ContinuousEnvelopeTests(unittest.TestCase):
    def setUp(self):
        self.targets = {'precision': .9, 'recall': .8,
                        'each_observed_type_recall': .5, 'maximum_alert_rate': 1.}

    def test_independent_vertex_enumeration_and_ties(self):
        y = np.asarray([0, 1, 0, 1, 0], dtype=np.int8)
        kinds = np.asarray([b'0', b'A', b'0', b'B', b'0'])
        for values in ([0, 0, 0, 0, 0], [10, -10, 10, -10, 10], [-2, -1, 0, 1, 2]):
            raw = np.asarray(values, dtype=np.float32)
            result, oracle = bound.envelope(y, kinds, raw, 0., self.targets, rounds=1, leaf_limit=1.)
            feasible = False
            for correction in itertools.product((-1., 1.), repeat=5):
                scores = expit(raw.astype(np.float64) + correction)
                for cut in np.unique(scores):
                    flags = scores >= cut
                    tp, alerts = int((flags & (y == 1)).sum()), int(flags.sum())
                    feasible |= (tp / alerts >= .9 and tp / 2 >= .8
                                 and all((flags & (kinds == kind)).any() for kind in (b'A', b'B')))
            self.assertEqual(result['eligible_thresholds'] > 0, feasible)
            self.assertEqual(result['distinct_thresholds_checked'], len(np.unique(oracle)))

    def test_saturated_scores_keep_inclusive_ties(self):
        y = np.asarray([0, 1, 1], dtype=np.int8)
        result, oracle = bound.envelope(y, np.asarray([b'0', b'A', b'B']),
                                       np.full(3, 100, dtype=np.float32), 0., self.targets)
        self.assertTrue(np.array_equal(oracle, np.ones(3)))
        self.assertEqual(result['eligible_thresholds'], 0)
        self.assertEqual(result['per_type_necessary_fp']['A']['minimum_normal_fp'], 1)

    def test_numeric_enclosure_and_invalid_rounds(self):
        y = np.asarray([0, 1], dtype=np.int8)
        result, _ = bound.envelope(y, np.asarray([b'0', b'A']), np.zeros(2, dtype=np.float32), 0., self.targets)
        self.assertEqual(result['configured_absolute_correction'], 16.)
        self.assertGreater(result['conservative_numeric_envelope'], 16.)
        for rounds in (0, -1, 800., 2**25):
            with self.assertRaises(ValueError):
                bound.gamma(rounds)

    def test_invalid_population_rejected(self):
        for raw in (np.asarray([0., np.nan], dtype=np.float32), np.zeros(2, dtype=np.float64)):
            with self.assertRaises(ValueError):
                bound.envelope(np.asarray([0, 1]), np.asarray([b'0', b'A']), raw, 0., self.targets)
        with self.assertRaises(ValueError):
            bound.envelope(np.asarray([1, 1]), np.asarray([b'A', b'A']), np.zeros(2, dtype=np.float32), 0., self.targets)


if __name__ == '__main__':
    unittest.main()
