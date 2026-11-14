import itertools
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from bank_gated_policy import flags, search


class GatedPolicyTest(unittest.TestCase):
    def test_search_matches_direct_brute_force_with_ties_and_disabled_heads(self):
        rng = np.random.default_rng(16)
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        types = np.array([b'', b'', b'', b'', b'1', b'1', b'7', b'7'])
        target = {'precision': .6, 'recall': .5, 'each_observed_type_recall': .5, 'maximum_alert_rate': .75}
        gates, novcuts = [0., .6], [.5, 1.5]
        for _ in range(12):
            s, n = rng.choice([.1, .5, .9], 8), rng.choice([0., 1., 2.], 8)
            actual = search(y, types, s, n, novcuts, gates, target)
            found, count = [], 0
            for gate in gates:
                for a, b in itertools.product([None, *np.unique(s)], ([None] if gate == 0 else []) + novcuts):
                    flag = flags(s, n, {'supervised_threshold': a, 'novelty_threshold': b, 'gate_threshold': gate})
                    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
                    if (tp+fp and tp/(tp+fp) >= .6 and tp/4 >= .5 and flag.mean() <= .75
                            and all((flag & (types == kind)).sum()/2 >= .5 for kind in (b'1', b'7'))):
                        found.append((-tp, fp)); count += 1
            self.assertEqual(actual['eligible_policies'], count)
            self.assertEqual(None if actual['selected'] is None else (-actual['selected']['tp'], actual['selected']['fp']),
                             min(found) if found else None)

    def test_low_supervised_score_blocks_novelty_alert(self):
        s, n = np.array([.01, .2, .9]), np.array([20., 20., 0.])
        actual = flags(s, n, {'supervised_threshold': .8, 'novelty_threshold': 10., 'gate_threshold': .1})
        np.testing.assert_array_equal(actual, [False, True, True])

    def test_zero_novelty_cut_rejected_before_zero_mask_encoding(self):
        with self.assertRaises(ValueError):
            search(np.array([1]), np.array([b'7']), np.array([.1]), np.array([0.]), [0.], [0.], {})


if __name__ == '__main__': unittest.main()
