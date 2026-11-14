import json
import unittest
import numpy as np
from tabm_goal_policy import weight_table, development_policy, advance_progress
from tabm_training_state import EpochCursor


class GoalPolicyTests(unittest.TestCase):
    def test_three_candidates_preserve_normal_weight_and_positive_mass(self):
        y = np.array([0]*80+[1]*20);t = np.array([0]*80+[1]*16+[3]*4)
        for candidate in 'ABC':
            w, report = weight_table(y, t, candidate)
            self.assertEqual(w[0], 1.)
            self.assertAlmostEqual(float(w[t[y == 1]].mean()), 1. if candidate == 'A' else 2., places=6)
        self.assertGreater(w[3], w[1])

    def test_subtype_multiplier_cap_precedes_normalization(self):
        y = np.array([0]*1000+[1]*101);t = np.array([0]*1000+[1]*100+[7])
        w, _ = weight_table(y, t, 'C')
        self.assertAlmostEqual(float(w[7]/w[1]), 4., places=6)

    def test_invalid_and_unlabelled_inputs_rejected(self):
        for y, t in [([0, 0], [0, 0]), ([0, 1], [0, 0]), ([0, 1], [0, -1])]:
            with self.assertRaises(ValueError):
                weight_table(np.array(y), np.array(t), 'C')

    def test_ties_cannot_select_only_positive_row(self):
        r = development_policy(np.array([1, 0, 0]), np.array([.8, .8, .1]), np.array([3, 0, 0]), 'bank')
        self.assertIsNone(r['selection']['diagnostic_precision_constrained'])
        self.assertEqual(r['key'][1:3], [0., 0.])

    def test_strict_goal_outranks_higher_ap(self):
        p = {'best_ap': .99, 'best_goal_key': [0, .3, .8, .99], 'bad_epochs': 4}
        r, ap, goal = advance_progress(p, {'selection': {'ap': .98}, 'key': [1, 1., .85, .98]}, 3)
        self.assertFalse(ap);self.assertTrue(goal);self.assertEqual(r['bad_epochs'], 0)
        self.assertEqual(p['bad_epochs'], 4)

    def test_serialized_resume_preserves_both_best_epochs_and_patience(self):
        records = [(.9, [0, .1, .2, .9]), (.89, [0, .2, .3, .89]), (.89, [0, .2, .3, .89])]
        def go(p, start, rows):
            for i, (ap, key) in enumerate(rows, start):
                p, _, _ = advance_progress(p, {'selection': {'ap': ap}, 'key': key}, i)
            return p
        expected = go({}, 1, records)
        restored = json.loads(json.dumps(go({}, 1, records[:2])))
        self.assertEqual(expected, go(restored, 3, records[2:]))
        self.assertEqual((expected['best_ap_epoch'], expected['best_goal_epoch'], expected['bad_epochs']), (1, 2, 1))

    def test_full_epoch_resume_keeps_tail_and_every_row(self):
        a = EpochCursor(103, 16, 7);seen = []
        for _ in range(3):
            ix = a.peek();seen.extend(ix);a.commit(len(ix))
        a = EpochCursor(**json.loads(json.dumps(a.state_dict())))
        while len(ix := a.peek()):
            seen.extend(ix);a.commit(len(ix))
        self.assertEqual(sorted(seen), list(range(103)))
        self.assertEqual(len(set(seen)), 103)


if __name__ == '__main__':
    unittest.main()
