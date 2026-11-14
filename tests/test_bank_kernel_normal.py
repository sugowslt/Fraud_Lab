import contextlib
import io
import tempfile
import unittest
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from bank_kernel_normal import KernelNormal


class KernelNormalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(21)
        cls.values = rng.normal(size=(240, 8))
        cls.context = np.column_stack([np.arange(240) % 3, np.arange(240) % 2, np.arange(240) % 2])
        cls.labels = np.zeros(240, dtype=np.uint8)
        cls.params = dict(components=16, epochs=2)
        with contextlib.redirect_stdout(io.StringIO()):
            cls.model = KernelNormal(**cls.params).fit(cls.values, cls.context, cls.labels)

    def test_roundtrip_exact_and_full_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.npz'
            self.model.save(path)
            loaded = KernelNormal.load(path)
            expected, info = self.model.score(self.values, self.context)
            actual, actual_info = loaded.score(self.values, self.context)
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(actual_info, info)
            self.assertEqual(sum(int(m['observed_updates']) for m in loaded.models.values()), 240 * 2)

    def test_cold_history_dimensions_do_not_affect_decisions(self):
        values = self.values.copy()
        cold = self.context[:, 2] == 1
        values[np.ix_(cold, (5, 6, 7))] = 1e12
        expected, _ = self.model.score(self.values, self.context)
        actual, _ = self.model.score(values, self.context)
        np.testing.assert_array_equal(actual, expected)

    def test_positive_rows_are_not_normal_training(self):
        with contextlib.redirect_stdout(io.StringIO()):
            model = KernelNormal(**self.params).fit(
                np.vstack([self.values, np.full((1, 8), 1e9)]),
                np.vstack([self.context, self.context[:1]]), np.r_[self.labels, 1])
        self.assertEqual(model.fit_rows, 241)
        self.assertEqual(model.normal_rows, 240)
        np.testing.assert_array_equal(model.score(self.values, self.context)[0],
                                      self.model.score(self.values, self.context)[0])

    def test_missing_context_uses_global_reference(self):
        context = self.context.astype(float)
        context[:, :2] = np.nan
        score, info = self.model.score(self.values, context)
        self.assertTrue(np.isfinite(score).all())
        self.assertEqual(info['global_fallback_rows'], len(score))

    def test_untrained_cold_partition_is_rejected(self):
        warm = self.context[:, 2] == 0
        with contextlib.redirect_stdout(io.StringIO()):
            model = KernelNormal(**self.params).fit(self.values[warm], self.context[warm], self.labels[warm])
        with self.assertRaisesRegex(ValueError, 'No past normal rows'):
            model.score(self.values[~warm], self.context[~warm])

    def test_corrupted_update_count_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.npz'
            self.model.save(path)
            with np.load(path, allow_pickle=False) as data:
                arrays = {name: np.array(data[name]) for name in data.files}
            arrays['m0_observed_updates'] = np.array(0)
            np.savez(path, **arrays)
            with self.assertRaisesRegex(ValueError, 'numeric artifact'):
                KernelNormal.load(path)


if __name__ == '__main__':
    unittest.main()
