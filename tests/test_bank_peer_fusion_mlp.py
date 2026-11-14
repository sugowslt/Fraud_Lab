from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import skops.io as sio
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import experiment_bank_peer_fusion_mlp as mlp
import verify_bank_peer_fusion_mlp as replay


class MLPFusionTests(unittest.TestCase):
    def bundle(self):
        numeric = np.arange(80, dtype=float).reshape(40, 2) / 80
        categories = np.array([['a'], ['b']] * 20)
        labels = np.array([0, 1] * 20)
        processor = mlp.context.fit_preprocessor(numeric, categories, ['score', 'cold'], ['channel'])
        features, _ = mlp.context.transform(numeric, categories, processor)
        model = MLPClassifier(hidden_layer_sizes=mlp.HIDDEN, activation='relu', random_state=42, batch_size=8)
        model.partial_fit(features, labels, classes=np.array([0, 1]))
        return {'classifier': model, 'processor': processor}, numeric, categories, features, labels

    def test_three_layer_native_export_reload_and_adam_resume_match_all_rows(self):
        bundle, numeric, categories, features, labels = self.bundle()
        with tempfile.TemporaryDirectory(dir=mlp.v3.ROOT / 'data/work-state') as folder:
            path = Path(folder) / 'checkpoint.skops'
            sio.dump(bundle, path)
            restored = mlp.linear.load_bundle(path, mlp.v3.old.digest(path))
            bundle['classifier'].partial_fit(features, labels)
            restored['classifier'].partial_fit(features, labels)
            self.assertTrue(np.array_equal(bundle['classifier'].predict_proba(features),
                                           restored['classifier'].predict_proba(features)))
            self.assertEqual(bundle['classifier'].t_, restored['classifier'].t_)
            export = Path(folder) / 'model.npz'
            np.savez(export, **mlp.export_arrays(bundle))
            arrays = mlp.load_export(export, mlp.v3.old.digest(export))
            predicted, unknown = mlp.exported_predict(numeric, categories, arrays)
            self.assertTrue(np.array_equal(predicted, bundle['classifier'].predict_proba(features)[:, 1]))
            self.assertEqual(unknown, {'channel': 0})
            self.assertTrue(mlp.context.same_preprocessor(bundle['processor'], mlp.validate_export(arrays)))
            future = np.array([['new']] * len(categories))
            scores, unknown = mlp.exported_predict(numeric, future, arrays)
            transformed, _ = mlp.context.transform(numeric, future, bundle['processor'])
            self.assertTrue(np.array_equal(scores, bundle['classifier'].predict_proba(transformed)[:, 1]))
            self.assertEqual(unknown, {'channel': len(categories)})

    def test_numeric_export_rejects_layer_shape_nonfinite_or_architecture_changes(self):
        bundle, *_ = self.bundle()
        arrays = mlp.export_arrays(bundle)
        for key, value in (('hidden_layer_sizes', np.array([16, 32])),
                           ('weight_1', np.zeros((31, 16))),
                           ('intercept_2', np.array([np.nan])),
                           ('scale', np.zeros_like(arrays['scale']))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                mlp.validate_export({**arrays, key: value})

    def test_stop_prevents_source_reads_and_training(self):
        with patch.object(mlp.experiment, 'stopped', return_value=True), patch.object(mlp, 'load_data') as load:
            mlp.run()
        load.assert_not_called()

    def test_inclusive_night_bound_keeps_tied_false_alerts(self):
        labels = np.array([1, 1, 1, 0, 0, 0])
        cohort = np.array([True, True, True, False, False, False])
        scores = np.array([.9, .8, .7, .8, .75, .1])
        bound = replay.cohort_bound(labels, cohort, scores, 0, 2)
        self.assertEqual(bound['maximum_cohort_detected_with_fp_budget'], 1)
        self.assertEqual(bound['minimum_first_fold_fp_for_required'], 1)
        self.assertTrue(bound['cannot_reach_required_even_with_all_other_folds_perfect'])
        possible = replay.cohort_bound(labels, cohort, scores, 1, 2)
        self.assertEqual(possible['maximum_cohort_detected_with_fp_budget'], 2)
        self.assertFalse(possible['cannot_reach_required_even_with_all_other_folds_perfect'])
        with self.assertRaises(ValueError):
            replay.cohort_bound(labels, np.ones(6, dtype=bool), scores, 1, 2)


if __name__ == '__main__':
    unittest.main()
