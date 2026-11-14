import unittest
import numpy as np
from tabm_training_state import EpochCursor, fit_piecewise_bins


class TrainingStateTests(unittest.TestCase):
    def test_every_row_once_including_partial_batch(self):
        for rows, batch in ((1, 8), (17, 4), (16, 4), (1003, 128)):
            cursor = EpochCursor(rows, batch, 91)
            seen = []
            while len(indices := cursor.peek()):
                seen.extend(indices.tolist())
                cursor.commit(len(indices))
            self.assertEqual(sorted(seen), list(range(rows)))
            self.assertEqual(cursor.processed_rows, rows)

    def test_resume_every_boundary_has_identical_remaining_order(self):
        cursor = EpochCursor(53, 8, 7)
        for _ in range(3):
            while len(indices := cursor.peek()):
                restored = EpochCursor(**cursor.state_dict())
                np.testing.assert_array_equal(restored.peek(), indices)
                cursor.commit(len(indices))
                restored.commit(len(indices))
                self.assertEqual(cursor.state_dict(), restored.state_dict())
            # The final-batch checkpoint must still evaluate this epoch first.
            restored = EpochCursor(**cursor.state_dict())
            self.assertEqual(restored.offset, restored.rows)
            self.assertEqual(len(restored.peek()), 0)
            cursor.finish_epoch()

    def test_failed_step_does_not_advance(self):
        cursor = EpochCursor(19, 8, 1)
        first = cursor.peek()
        np.testing.assert_array_equal(first, cursor.peek())
        self.assertEqual(cursor.steps, 0)
        with self.assertRaises(ValueError):
            cursor.commit(7)
        self.assertEqual(cursor.offset, 0)

    def test_incomplete_epoch_cannot_finish(self):
        with self.assertRaises(ValueError):
            EpochCursor(19, 8, 1).finish_epoch()

    def test_invalid_resume_counters_fail(self):
        for change in ({'offset': 1}, {'steps': 1}, {'processed_rows': 1}, {'epoch': 1},
                       {'rows': 0}, {'batch_size': 0}, {'seed': -1}):
            state = dict(rows=19, batch_size=8, seed=1)
            state.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                EpochCursor(**state)

    def test_epoch_shuffle_changes_reproducibly(self):
        a = EpochCursor(64, 64, 3)
        first = a.peek()
        a.commit(64)
        a.finish_epoch()
        self.assertFalse(np.array_equal(first, a.peek()))
        b = EpochCursor(64, 64, 3, epoch=1, steps=1, processed_rows=64)
        np.testing.assert_array_equal(a.peek(), b.peek())

    def test_bins_constant_missing_mask_and_extreme_values(self):
        x = np.array([[0, 0, 1e30], [0, 1, -1e30], [0, 0, 0]], dtype=np.float32)
        bins, constants = fit_piecewise_bins(x)
        self.assertEqual(constants, [0])
        self.assertEqual(bins[0], [-0.5, 0.5])
        for edges in bins:
            self.assertTrue(np.isfinite(edges).all())
            self.assertTrue((np.diff(edges) > 0).all())

    def test_bins_depend_only_on_supplied_fit_sample(self):
        sample = np.arange(60, dtype=np.float32).reshape(20, 3)
        before = sample.copy()
        expected = fit_piecewise_bins(sample)
        unrelated_later_split = np.full((10, 3), 1e20)
        unrelated_later_split[:] = -1e20
        self.assertEqual(expected, fit_piecewise_bins(sample))
        np.testing.assert_array_equal(sample, before)


if __name__ == '__main__':
    unittest.main()
