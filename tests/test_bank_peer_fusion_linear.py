from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import skops.io as sio
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import experiment_bank_peer_fusion_linear as linear


class LinearFusionTests(unittest.TestCase):
    def test_past_class_and_type_weight_mass_and_missing_type(self):
        y = np.array([0, 0, 0, 1, 1, 1])
        t = np.array([b'0', b'0', b'0', b'1', b'1', b'2'])
        w = linear.past_weights(y, t)
        self.assertAlmostEqual(w.mean(), 1.)
        self.assertAlmostEqual(w[y == 0].sum(), 3.)
        self.assertAlmostEqual(w[t == b'1'].sum(), 1.5)
        self.assertAlmostEqual(w[t == b'2'].sum(), 1.5)
        with self.assertRaises(ValueError): linear.past_weights(np.ones(6), t)

    def test_input_scores_reject_nonfinite_or_invalid_range(self):
        for p, n in (([float('nan')], [1]), ([1.1], [1]), ([.5], [-1]), ([.5], [1, 2])):
            with self.assertRaises(ValueError): linear.score_features(np.array(p), np.array(n), 1e-6)
        self.assertTrue(np.isfinite(linear.score_features(np.array([0., 1.]), np.array([0., 2.]), 1e-6)).all())

    def test_adam_and_rng_resume_matches_uninterrupted_next_epoch(self):
        x = np.arange(40, dtype=float).reshape(20, 2) / 40
        y = np.array([0, 1] * 10)
        m = MLPClassifier(hidden_layer_sizes=(), random_state=42, batch_size=8)
        m.partial_fit(x, y, classes=np.array([0, 1]))
        with tempfile.TemporaryDirectory(dir=linear.v3.ROOT / 'data/work-state') as folder:
            path = Path(folder) / 'model.skops'
            sio.dump({'classifier': m}, path)
            loaded = linear.load_bundle(path, linear.v3.old.digest(path))['classifier']
            m.partial_fit(x, y); loaded.partial_fit(x, y)
            self.assertTrue(np.array_equal(m.predict_proba(x), loaded.predict_proba(x)))
            self.assertEqual(m.t_, loaded.t_)


if __name__ == '__main__': unittest.main()
