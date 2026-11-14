import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from card_feedback_sampling import CANDIDATES, CyclicSampler, SamplingCursor
from card_feedback_policy import TYPES, fixed_policy, select_policy


class FeedbackPreparationTests(unittest.TestCase):
    def sampler(self):
        labels = np.r_[np.zeros(73, dtype=int), np.ones(3, dtype=int)]
        strata = np.arange(73) % 7
        return labels, strata, CyclicSampler(labels, strata, seed=31, source_sha256='a' * 64)

    def test_every_positive_no_duplicates_and_full_circular_coverage(self):
        labels, _, sampler = self.sampler()
        for candidate in CANDIDATES:
            count = sampler.normal_count(candidate)
            seen = []
            for index in range(73):
                rows = sampler.order(candidate, index)
                self.assertEqual(len(rows), len(set(rows.tolist())))
                self.assertEqual(set(rows[labels[rows] == 1]), {73, 74, 75})
                seen.extend(rows[labels[rows] == 0])
            self.assertEqual(set(seen), set(range(73)))
            np.testing.assert_array_equal(np.bincount(seen, minlength=73), np.full(73, count))

    def test_inputs_and_returned_batches_cannot_change_sampling(self):
        labels, strata, sampler = self.sampler()
        before_labels, before_strata = labels.copy(), strata.copy()
        expected = sampler.order(CANDIDATES[1], 0)
        cursor = SamplingCursor(sampler, CANDIDATES[1], 7)
        batch = cursor.peek()
        batch[:] = -1
        order = cursor.order()
        with self.assertRaises(ValueError):
            order[:] = 0
        with self.assertRaises(ValueError):
            order.setflags(write=True)
        np.testing.assert_array_equal(cursor.peek(), expected[:7])
        np.testing.assert_array_equal(labels, before_labels)
        np.testing.assert_array_equal(strata, before_strata)
        labels[:] = 0
        strata[:] = 900
        np.testing.assert_array_equal(sampler.order(CANDIDATES[1], 0), expected)

    def test_exact_restore_at_each_committed_batch_and_pass_boundary(self):
        _, _, sampler = self.sampler()
        cursor = SamplingCursor(sampler, CANDIDATES[2], 7)
        for _ in range(3):
            while len(cursor.peek()):
                saved = copy.deepcopy(cursor.state_dict())
                restored = SamplingCursor(sampler, CANDIDATES[2], 7, saved)
                self.assertEqual(saved, restored.state_dict())
                np.testing.assert_array_equal(cursor.peek(), restored.peek())
                cursor.commit(len(cursor.peek()))
            saved = cursor.state_dict()
            restored = SamplingCursor(sampler, CANDIDATES[2], 7, saved)
            self.assertEqual(len(restored.peek()), 0)
            cursor.finish_pass()
            restored.finish_pass()
            self.assertEqual(cursor.state_dict(), restored.state_dict())

    def test_malformed_legacy_and_changed_contract_refused(self):
        _, _, sampler = self.sampler()
        cursor = SamplingCursor(sampler, CANDIDATES[1], 7)
        state = cursor.state_dict()
        cases = [{'epoch': 1}]
        for key, value in [('offset', 1), ('steps', 1), ('processed_rows', 1),
                           ('pass_index', True), ('sampler_sha256', 'b' * 64),
                           ('next_batch_sha256', 'b' * 64), ('version', 'legacy')]:
            cases.append(dict(state, **{key: value}))
        for bad in cases:
            with self.subTest(state=bad), self.assertRaises(ValueError):
                SamplingCursor(sampler, CANDIDATES[1], 7, bad)
        with self.assertRaises(ValueError):
            SamplingCursor(sampler, CANDIDATES[2], 7, state)
        with self.assertRaises(ValueError):
            cursor.finish_pass()
        with self.assertRaises(ValueError):
            cursor.commit(6)

    def test_complete_ties_cannot_be_split_to_fit_budget(self):
        types = np.array([3, 5, 9, 17, 0] + [0] * 95)
        scores = np.array([.9] * 5 + [.1] * 95)
        report = select_policy((types > 0).astype(int), scores, types, review_cap=.04)
        self.assertIsNone(report['selected'])
        self.assertEqual(report['minimum_workload_meeting_recall_goals']['alerts'], 5)
        self.assertEqual(report['extended_8pct_diagnostic']['selected']['alerts'], 5)

    def test_rare_type_goal_and_eight_percent_do_not_relax_six_percent(self):
        types = np.array([3] * 47 + [5, 9, 17] + [0] * 950)
        scores = np.r_[np.full(49, .9), .7, np.full(21, .8), np.full(929, .1)]
        labels = (types > 0).astype(int)
        aggregate = fixed_policy(labels, scores, types, .9)
        self.assertEqual(aggregate['recall'], .98)
        self.assertEqual(aggregate['type_recalls']['17'], 0)
        report = select_policy(labels, scores, types)
        self.assertEqual(report['status'], 'targets_not_met')
        self.assertIsNone(report['selected'])
        diagnostic = report['extended_8pct_diagnostic']
        self.assertTrue(diagnostic['diagnostic_only'])
        self.assertEqual(diagnostic['selected']['alerts'], 71)
        self.assertFalse(report['service_promotion_authorized'])

    def test_bruteforce_boundary_and_average_precision_oracle(self):
        rng = np.random.default_rng(42)
        for _ in range(25):
            types = np.array([3, 5, 9, 17, 3, 5] + [0] * 14)
            labels = (types > 0).astype(int)
            scores = rng.integers(0, 5, len(types)) / 4
            before = scores.copy()
            report = select_policy(labels, scores, types, overall_recall=.8, type_recall=.5, review_cap=.8)
            candidates, ap, previous_recall = [], 0., 0.
            for threshold in sorted(set(scores), reverse=True):
                alerts = scores >= threshold
                recall = np.sum(alerts & (labels == 1)) / labels.sum()
                precision = np.sum(alerts & (labels == 1)) / alerts.sum()
                ap += (recall - previous_recall) * precision
                previous_recall = recall
                rare_ok = all(np.mean(alerts[types == t]) >= .5 for t in TYPES)
                if recall >= .8 and rare_ok and alerts.mean() <= .8:
                    candidates.append(float(threshold))
            expected = candidates[0] if candidates else None
            selected = report['selected']
            self.assertEqual(None if selected is None else selected['threshold'], expected)
            self.assertAlmostEqual(report['average_precision'], ap)
            np.testing.assert_array_equal(scores, before)


if __name__ == '__main__':
    unittest.main()
