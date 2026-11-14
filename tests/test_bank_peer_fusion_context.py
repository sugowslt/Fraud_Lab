from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import skops.io as sio
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import experiment_bank_peer_fusion_context as context


class ContextFusionTests(unittest.TestCase):
    def test_same_raw_category_has_same_encoding_with_changed_local_ids(self):
        names = ['fund_code', 'channel_code', 'day_of_week']
        a = np.array([[0, 1, 2], [1, 0, 3], [np.nan, 0, 0]])
        b = np.array([[1, 0, 2], [0, 1, 3], [np.nan, 1, 0]])
        first = {'자금구분': {'3': 0, '4': 1}, '매체구분': {'7': 0, '2': 1}}
        second = {'자금구분': {'3': 1, '4': 0}, '매체구분': {'7': 1, '2': 0}}
        x = context.categorical_values(a, names, names, first)
        y = context.categorical_values(b, names, names, second)
        self.assertTrue(np.array_equal(x, y))
        self.assertEqual(x[2, 0], context.UNKNOWN)
        with self.assertRaises(ValueError):
            context.categorical_values(np.array([[9, 0, 0]]), names, names, first)

    def test_future_categories_and_values_do_not_change_past_preprocessing(self):
        past = np.array([[0., 1.], [2., 1.]])
        cats = np.array([['a'], ['b']])
        processor = context.fit_preprocessor(past, cats, ['value', 'reference_cold'], ['channel'])
        mean = processor['mean'].copy()
        future = np.array([[100., 0.]])
        transformed, unknown = context.transform(future, np.array([['future']]), processor)
        self.assertTrue(np.array_equal(processor['mean'], mean))
        self.assertEqual(processor['scale'][1], 1.)
        self.assertEqual(transformed[0, 0], 99.)
        self.assertEqual(transformed[0, 1], -1.)
        self.assertTrue(np.array_equal(transformed[0, 2:], [0., 0.]))
        self.assertEqual(unknown, {'channel': 1})
        with self.assertRaises(ValueError):
            context.fit_preprocessor(np.array([[np.inf, 1.]]), np.array([['a']]), ['value', 'cold'], ['channel'])

    def test_native_numeric_export_and_checkpoint_resume_match_all_rows(self):
        numeric = np.arange(60, dtype=float).reshape(30, 2) / 60
        categories = np.array([['a'], ['b'], ['c']] * 10)
        y = np.array([0, 1] * 15)
        processor = context.fit_preprocessor(numeric, categories, ['score', 'cold'], ['channel'])
        x, _ = context.transform(numeric, categories, processor)
        model = MLPClassifier(hidden_layer_sizes=(), random_state=42, batch_size=8)
        model.partial_fit(x, y, classes=np.array([0, 1]))
        bundle = {'classifier': model, 'processor': processor}
        with tempfile.TemporaryDirectory(dir=context.v3.ROOT / 'data/work-state') as folder:
            path = Path(folder) / 'checkpoint.skops'
            sio.dump(bundle, path)
            restored = context.linear.load_bundle(path, context.v3.old.digest(path))
            model.partial_fit(x, y)
            restored['classifier'].partial_fit(x, y)
            self.assertTrue(np.array_equal(model.predict_proba(x), restored['classifier'].predict_proba(x)))
            arrays = context.export_arrays(bundle)
            export = Path(folder) / 'model.npz'
            np.savez(export, **arrays)
            loaded = context.load_export(export, context.v3.old.digest(export))
            predicted, _ = context.exported_predict(numeric, categories, loaded)
            self.assertTrue(np.array_equal(predicted, model.predict_proba(x)[:, 1]))
            self.assertTrue(context.same_preprocessor(processor, context.validate_export(loaded)))
            bad = {**loaded, 'scale': np.array([0., 1.])}
            with self.assertRaises(ValueError):
                context.validate_export(bad)

    def test_stop_prevents_source_reads_and_training(self):
        with patch.object(context.experiment, 'stopped', return_value=True), patch.object(context, 'load_data') as load:
            context.run()
        load.assert_not_called()


if __name__ == '__main__':
    unittest.main()
