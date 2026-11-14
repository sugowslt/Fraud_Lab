from pathlib import Path
import json
import sys
import tempfile
import unittest
import numpy as np
import xgboost as xgb
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import bank_peer_fusion_continuous_offset_adapter as adapter
import bank_peer_fusion_continuous_offset_bound as bound


class ContinuousOffsetTests(unittest.TestCase):
    def setUp(self):
        self.params = dict(bound.read(bound.LEARNING)['parameters'])
        self.params['nthread'] = 1
        rng = np.random.default_rng(42)
        self.values = rng.normal(size=(80,128)).astype(np.float32)
        self.names = [f'context_{i}' for i in range(128)]
        self.raw = rng.normal(size=80).astype(np.float32)
        self.b = 7.665956011585118
        self.train = xgb.DMatrix(self.values, label=(self.values[:,0]>0).astype(np.float32),
            base_margin=(self.raw.astype(np.float64)+self.b).astype(np.float32),
            feature_names=self.names, feature_types=['q']*128, nthread=1)

    def fit(self, total, model=None, completed=0):
        return adapter.fit_rounds(model, self.train, self.params, completed, total,
                                  lambda *_: None, lambda: False)[0]

    def test_serialized_resume_and_global_rounds_exact(self):
        full = self.fit(12)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'checkpoint.ubj'
            self.fit(5).save_model(path)
            restored = xgb.Booster(model_file=path)
            restored.set_param(self.params)
            resumed = self.fit(12, restored, 5)
        self.assertEqual(full.get_dump(dump_format='json'), resumed.get_dump(dump_format='json'))
        self.assertTrue(np.array_equal(full.predict(self.train, output_margin=True), resumed.predict(self.train, output_margin=True)))
        adapter.validate_model(resumed, self.names, 12, self.params)

    def test_split_leaf_numeric_paths_and_resume(self):
        rng = np.random.default_rng(123)
        values = rng.normal(size=(400,128)).astype(np.float32)
        raw = (rng.normal(scale=.2,size=400)-self.b).astype(np.float32)
        matrix = xgb.DMatrix(values, label=(values[:,0]>0).astype(np.float32),
            base_margin=(raw.astype(np.float64)+self.b).astype(np.float32),
            feature_names=self.names, feature_types=['q']*128, nthread=1)
        full, _ = adapter.fit_rounds(None, matrix, self.params, 0, 7, lambda *_: None, lambda: False)
        part, _ = adapter.fit_rounds(None, matrix, self.params, 0, 3, lambda *_: None, lambda: False)
        restored = xgb.Booster(model_file=part.save_raw(raw_format='ubj')); restored.set_param(self.params)
        resumed, _ = adapter.fit_rounds(restored, matrix, self.params, 3, 7, lambda *_: None, lambda: False)
        self.assertEqual(full.get_dump(dump_format='json'), resumed.get_dump(dump_format='json'))
        scores, delta, numeric, proof = adapter.compose(full, matrix, raw, self.b, self.params, chunk_rows=23)
        self.assertGreater(sum(proof['split_features'].values()), 0)
        self.assertEqual(numeric['row_bound_failures'], 0)
        indices, paths = adapter.positive_paths(full, matrix, matrix.get_label())
        self.assertEqual(len(indices), int(matrix.get_label().sum()))
        self.assertEqual(paths.shape, (len(indices),7))

    def test_800_rowwise_numeric_bounds_and_chunk_invariance(self):
        model = self.fit(800)
        first = adapter.compose(model, self.train, self.raw, self.b, self.params, chunk_rows=17)
        second = adapter.compose(model, self.train, self.raw, self.b, self.params, chunk_rows=80)
        self.assertTrue(np.array_equal(first[0], second[0]))
        self.assertTrue(np.array_equal(first[1], second[1]))
        self.assertEqual(first[2]['row_bound_failures'], 0)
        self.assertEqual(first[3]['trees'], 800)

    def test_stop_checkpoint_and_completed_no_fit(self):
        seen = []
        model, count = adapter.fit_rounds(None, self.train, self.params, 0, 10,
            lambda m,n,l: seen.append(n), lambda: len(seen)>=3)
        self.assertEqual(count, 3)
        self.assertEqual(seen, [1,2,3])
        unchanged, count = adapter.fit_rounds(model, self.train, self.params, 3, 3,
                                              lambda *_: self.fail('Completed fit repeated'), lambda: False)
        self.assertIs(unchanged, model)
        self.assertEqual(count, 3)
        with self.assertRaises(ValueError):
            adapter.fit_rounds(model, self.train, self.params, 2, 10, lambda *_: None, lambda: False)

    def test_effective_native_params_and_margin_required(self):
        model = self.fit(2)
        changed = dict(self.params, seed=99)
        with self.assertRaises(ValueError):
            adapter.validate_model(model, self.names, 2, changed)
        with self.assertRaises(ValueError):
            adapter.compose(model, self.train, self.raw, self.b+1, self.params)
        with self.assertRaises(InterruptedError):
            adapter.compose(model, self.train, self.raw, self.b, self.params, stop=lambda: True)

    def test_two_slot_last_committed_checkpoint_survives_uncommitted_write(self):
        with tempfile.TemporaryDirectory() as folder:
            odd, even = Path(folder)/'odd.ubj', Path(folder)/'even.ubj'
            first = self.fit(1); first.save_model(odd)
            committed = {'round':1, 'path':str(odd), 'sha':bound.digest(odd)}
            self.fit(2, first, 1).save_model(even)
            self.assertEqual(bound.digest(Path(committed['path'])), committed['sha'])
            restored = xgb.Booster(model_file=committed['path']); restored.set_param(self.params)
            self.assertEqual(self.fit(3, restored, 1).get_dump(dump_format='json'), self.fit(3).get_dump(dump_format='json'))


if __name__ == '__main__':
    unittest.main()
