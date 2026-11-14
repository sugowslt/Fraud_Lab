"""Normal-only learning, artifacts, and joint-policy semantics on small fixtures."""
import itertools
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from bank_normal_profile import NormalProfile, upper_tail
from bank_joint_policy import search, flags, verify_counts


class NormalProfileTest(unittest.TestCase):
    def fixture(self):
        values = np.repeat(np.arange(5, dtype=np.float32)[:, None], 8, axis=1)
        context = np.array([[0, 0, 0]] * 5, dtype=np.float32)
        return values, context, np.array([0, 0, 0, 0, 1])

    def test_only_normal_rows_all_used_and_no_target_input(self):
        values, context, labels = self.fixture()
        model = NormalProfile().fit(values, context, labels)
        self.assertEqual(model.fit_rows, 5); self.assertEqual(model.normal_rows, 4)
        self.assertEqual(len(model.global_reference), 4)
        self.assertEqual(model.global_reference[:, 0].tolist(), [0, 1, 2, 3])
        self.assertGreater(model.score(values[[4]], context[[4]])[0][0], 0)

    def test_inclusive_ties_constant_and_outside_support(self):
        self.assertEqual(upper_tail(np.array([1, 1, 1]), np.array([1])).item(), 1)
        self.assertEqual(upper_tail(np.array([1, 1, 1]), np.array([2])).item(), 0.25)

    def test_unknown_context_uses_global_and_cold_excludes_personal(self):
        values, context, labels = self.fixture(); model = NormalProfile().fit(values, context, labels)
        values = np.zeros((1, 8), dtype=np.float32); values[:, 5:] = 100
        context = np.array([[3, np.nan, 1]], dtype=np.float32)
        score, info = model.score(values, context)
        self.assertEqual(score.item(), 0); self.assertEqual(info['global_fallback_rows'], 1)

    def test_numeric_artifact_exact_round_trip_and_permutation(self):
        values, context, labels = self.fixture()
        first = NormalProfile().fit(values, context, labels)
        second = NormalProfile().fit(values[::-1], context[::-1], labels[::-1])
        np.testing.assert_array_equal(first.score(values, context)[0], second.score(values, context)[0])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'profile.npz'; first.save(path)
            np.testing.assert_array_equal(first.score(values, context)[0], NormalProfile.load(path).score(values, context)[0])

    def test_invalid_inputs_fail(self):
        values, context, labels = self.fixture(); values[0, 0] = np.nan
        with self.assertRaises(ValueError): NormalProfile().fit(values, context, labels)
        with self.assertRaises(ValueError): NormalProfile(shrinkage=0)

    def test_context_learns_normal_level_without_treating_codes_as_amounts(self):
        values = np.repeat(np.array([1, 2, 100, 101], dtype=np.float32)[:, None], 8, axis=1)
        context = np.array([[0, 0, 0], [0, 0, 0], [0, 2, 0], [0, 2, 0]])
        model = NormalProfile(shrinkage=1).fit(values, context, np.zeros(4))
        query = np.full((2, 8), 100, dtype=np.float32)
        low, high = model.score(query, np.array([[0, 0, 0], [0, 2, 0]]))[0]
        self.assertGreater(low, high)


class JointPolicyTest(unittest.TestCase):
    def test_exact_search_matches_brute_force_including_ties(self):
        rng = np.random.default_rng(42)
        for _ in range(15):
            y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
            t = np.array([b'', b'', b'', b'', b'1', b'1', b'7', b'7'])
            s, n = rng.choice([0.1, 0.5, 0.9], 8), rng.choice([0., 1., 2.], 8)
            target = {'precision': .6, 'recall': .5, 'each_observed_type_recall': .5, 'maximum_alert_rate': .75}
            cuts = [None, .5, 1.5]
            actual = search(y, t, s, n, cuts, target)
            valid, count = [], 0
            for a, b in itertools.product([None, *np.unique(s)], cuts):
                flag = flags(s, n, {'supervised_threshold': a, 'novelty_threshold': b})
                tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
                if (tp + fp and tp / (tp + fp) >= .6 and tp / 4 >= .5 and flag.mean() <= .75
                        and all((flag & (t == k)).sum() / 2 >= .5 for k in (b'1', b'7'))):
                    valid.append((-tp, fp)); count += 1
            self.assertEqual(actual['eligible_policies'], count)
            self.assertEqual(None if actual['selected'] is None else (-actual['selected']['tp'], actual['selected']['fp']),
                             min(valid) if valid else None)

    def test_missing_type_cannot_pass_count_verification(self):
        y = np.array([0, 1]); t = np.array([b'', b'7']); flag = np.array([False, True])
        report = {'rows': 2, 'confusion': {'tp': 1, 'fp': 0, 'fn': 0, 'tn': 1}, 'subtypes': {}}
        with self.assertRaisesRegex(ValueError, 'type set'): verify_counts(y, t, flag, report)

    def test_union_counts_overlap_once(self):
        y = np.array([0, 1, 1]); t = np.array([b'', b'1', b'7'])
        s, n = np.array([.1, .9, .8]), np.array([0, 2, 2])
        target = {'precision': 1., 'recall': 1., 'each_observed_type_recall': 1., 'maximum_alert_rate': 1.}
        result = search(y, t, s, n, [None, 1.], target)
        self.assertEqual(result['selected']['tp'], 2); self.assertEqual(result['selected']['fp'], 0)


if __name__ == '__main__': unittest.main()
