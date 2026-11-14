"""Past-population, score integrity and resumable two-head training contracts."""
from pathlib import Path
import copy
import sys
import tempfile
import unittest

import numpy as np
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import bank_peer_fusion_data as source
import prepare_bank_peer_fusion_warmup as warmup


class FusionWarmupTests(unittest.TestCase):
    def population(self):
        block = {'base_fit_rows': 3, 'base_fit_positives': 1,
                 'prediction_rows': 2, 'prediction_positives': 1}
        fit = np.zeros((3, 194), dtype=np.float32)
        later = np.zeros((2, 194), dtype=np.float32)
        later[0, 2:4] = np.nan
        data = (fit, np.array([0, 1, 0]), np.array(['normal', 'type', 'normal']),
                later, np.array([1, 0]), np.array(['type', 'normal']), {}, {'verified_rows': 5})
        return block, data

    def test_unseen_future_categories_are_missing_but_numeric_inputs_remain_finite(self):
        block, data = self.population()
        source.validate_population(block, data)
        for column, value in ((0, np.nan), (193, np.inf), (2, -.1), (3, .5), (2, np.inf)):
            bad = copy.deepcopy(data)
            bad[3][0, column] = value
            with self.assertRaises(ValueError): source.validate_population(block, bad)

    def test_missing_past_or_prediction_rows_labels_and_replay_counts_are_rejected(self):
        block, data = self.population()
        for index in (0, 1, 2, 3, 4, 5):
            bad = list(copy.deepcopy(data)); bad[index] = bad[index][:-1]
            with self.assertRaises(ValueError): source.validate_population(block, bad)
        for index in (1, 4):
            bad = copy.deepcopy(data); bad[index][0] = 2
            with self.assertRaises(ValueError): source.validate_population(block, bad)
        bad = copy.deepcopy(data); bad[7]['verified_rows'] -= 1
        with self.assertRaises(ValueError): source.validate_population(block, bad)
        bad = dict(block); bad['prediction_positives'] = 2
        with self.assertRaises(ValueError): source.validate_population(bad, data)

    def test_stop_checkpoint_preserves_other_head_and_resumes_exact_full_training(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(60, 3)).astype(np.float32)
        y = (x[:, 0] > 0).astype(np.uint8)
        params = {'objective': 'binary:logistic', 'tree_method': 'hist', 'max_depth': 2,
                  'max_bin': 32, 'eta': .1, 'seed': 42, 'nthread': 1}
        matrix = xgb.QuantileDMatrix(x, label=y, max_bin=32, nthread=1)
        full = xgb.train(params, matrix, num_boost_round=8)
        untouched = {'configuration': 'peer-normal18', 'stage': 'prepared', 'evidence': 'preserved'}
        record = {'signature': {'fixture': True}, 'models': {
            'history142': {'completed_rounds': 0}, 'peer-normal18': dict(untouched)}}
        with tempfile.TemporaryDirectory(dir=warmup.v3.ROOT / 'data/work-state') as directory:
            root = Path(directory); calls = [0]
            def stop():
                calls[0] += 1
                return calls[0] == 3
            partial = xgb.train(params, matrix, num_boost_round=8,
                callbacks=[warmup.Checkpoint(record, root / 'record.json', root / 'checkpoint.ubj',
                                              8, 4, stop)])
            self.assertEqual(partial.num_boosted_rounds(), 3)
            saved = warmup.v3.read(root / 'record.json')
            self.assertEqual(saved['models']['peer-normal18'], untouched)
            self.assertEqual(saved['signature'], {'fixture': True})
            restored = warmup.experiment.peer.history.restore_checkpoint(
                saved['models']['history142'], root / 'checkpoint.ubj', 8)
            resumed = xgb.train(params, matrix, num_boost_round=5, xgb_model=restored)
            np.testing.assert_array_equal(full.inplace_predict(x), resumed.inplace_predict(x))
            saved['models']['history142']['checkpoint_sha256'] = '0' * 64
            with self.assertRaises(ValueError):
                warmup.experiment.peer.history.restore_checkpoint(
                    saved['models']['history142'], root / 'checkpoint.ubj', 8)

    def test_saved_scores_require_exact_native_values_and_original_file_hash(self):
        with tempfile.TemporaryDirectory(dir=warmup.v3.ROOT / 'data/work-state') as directory:
            path = Path(directory) / 'scores.npy'
            original = np.array([.1, .2, .3], dtype=np.float32)
            head = {'configuration': 'history142'}
            warmup.score_check(head, original, path)
            warmup.score_check(head, original.copy(), path)
            changed = original.copy(); changed[0] = np.nextafter(changed[0], np.float32(1))
            with self.assertRaises(ValueError): warmup.score_check(head, changed, path)
            np.save(path, changed, allow_pickle=False)
            with self.assertRaises(ValueError): warmup.score_check(head, changed, path)

    def test_nonfinite_negative_or_invalid_classifier_scores_cannot_be_saved(self):
        with tempfile.TemporaryDirectory(dir=warmup.v3.ROOT / 'data/work-state') as directory:
            path = Path(directory) / 'scores.npy'
            for values in (np.array([np.nan]), np.array([np.inf]), np.array([-.01]),
                           np.array([1.01]), np.array([[.2]])):
                with self.assertRaises(ValueError):
                    warmup.score_check({'configuration': 'history142'}, values, path)
                self.assertFalse(path.exists())
            warmup.score_check({'configuration': 'peer-normal18'}, np.array([8.]), path)


if __name__ == '__main__':
    unittest.main()
