from copy import deepcopy
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import expit
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import experiment_bank_peer_fusion_offset as candidate
import verify_bank_peer_fusion_offset as replay
import audit_bank_peer_fusion_offset_failure as rejected
import verify_bank_peer_fusion_offset_failure as rejected_replay


class BoundedOffsetTests(unittest.TestCase):
    def fixture(self):
        names, categories, _ = candidate.schema()
        random = np.random.default_rng(42)
        numeric = random.normal(size=(256, 95))
        labels = np.tile([0, 1], 128)
        numeric[:, 0] = np.where(labels == 1, -2., 2.)
        numeric[:, 2] = labels
        vocabularies = [np.asarray([str(i) for i in range(size)]) for size in (6, 6, 6, 5, 5)]
        codes = np.column_stack([v[np.arange(256) % len(v)] for v in vocabularies])
        processor = candidate.baseline.context.fit_preprocessor(numeric, codes, names, categories)
        margin = numeric[:, 0].astype(np.float32)
        matrix, unknown, _ = candidate.prepare(numeric, codes, processor, margin=margin, labels=labels,
                                              weights=np.ones(256))
        return numeric, codes, labels, processor, margin, matrix, unknown

    def test_margin_mandatory_rejects_missing_other_rows_nonfinite_and_wrong_dtype(self):
        numeric, codes, _, processor, margin, _, _ = self.fixture()
        for bad in (None, margin[:-1], margin[::-1].copy(), margin.astype(np.float64),
                    np.full(256, np.nan, dtype=np.float32)):
            with self.subTest(margin=type(bad)), self.assertRaises(ValueError):
                candidate.prepare(numeric, codes, processor, margin=bad)
        with self.assertRaises(TypeError):
            candidate.prepare(numeric, codes, processor)

    def test_processor_format_schema_and_all_past_vocabulary_reloaded_without_pickle(self):
        _, _, _, processor, _, _, _ = self.fixture()
        valid = candidate.export_processor(processor)
        for change in ('version', 'name', 'width', 'zero_scale', 'nan', 'object', 'vocabulary'):
            arrays = {key: value.copy() for key, value in valid.items()}
            if change == 'version':
                arrays['format_version'][0] = 3
            elif change == 'name':
                arrays['numeric_names'][0] = 'other'
            elif change == 'width':
                arrays['vocabulary'] = arrays['vocabulary'][:-1]
            elif change == 'zero_scale':
                arrays['scale'][0] = 0
            elif change == 'nan':
                arrays['mean'][0] = np.nan
            elif change == 'object':
                arrays['mean'] = arrays['mean'].astype(object)
            else:
                arrays['vocabulary'][1] = arrays['vocabulary'][0]
            with self.subTest(change=change), self.assertRaises(ValueError):
                candidate.validate_processor(arrays)
        with tempfile.TemporaryDirectory(dir=candidate.v3.ROOT / 'data/work-state') as folder:
            path = Path(folder) / 'processor.npz'
            np.savez(path, **valid)
            restored = candidate.load_processor(path, candidate.v3.old.digest(path))
            self.assertTrue(candidate.baseline.context.same_preprocessor(processor, restored))

    def test_unknown_categories_reported_and_encode_zero_without_future_vocabulary(self):
        numeric, codes, _, processor, margin, _, known = self.fixture()
        before = deepcopy(processor)
        codes[0, :] = '?'  # A previously unseen category, no vocabulary/statistics update.
        matrix, unknown, _ = candidate.prepare(numeric, codes, processor, margin=margin)
        self.assertTrue(all(value == 0 for value in known.values()))
        self.assertTrue(all(value == 1 for value in unknown.values()))
        self.assertEqual(matrix.num_col(), 123)
        self.assertTrue(candidate.baseline.context.same_preprocessor(before, processor))
        encoded, _ = candidate.baseline.context.transform(numeric, codes, processor)
        self.assertTrue(np.array_equal(encoded[0, 95:], np.zeros(28)))

    def test_native_offset_leaf_sum_bounds_full_predictions_and_binding_refuse_tamper(self):
        _, _, _, processor, margin, matrix, _ = self.fixture()
        model = xgb.train(dict(candidate.protocol.PARAMETERS), matrix, num_boost_round=3)
        proof = candidate.validate_model(model, processor, 3)
        self.assertLessEqual(proof['sum_tree_absolute_bounds'], .06001)
        scores, actual = candidate.prediction_checks(model, matrix, margin)
        self.assertGreater(actual['maximum_absolute_margin_correction'], .01)
        zero = xgb.DMatrix(matrix.get_data(), base_margin=np.zeros_like(margin),
                           feature_names=matrix.feature_names, feature_types=matrix.feature_types, nthread=8)
        self.assertFalse(np.array_equal(scores, model.predict(zero)))
        with self.assertRaises(ValueError):
            candidate.prediction_checks(model, zero, margin)
        self.assertTrue(np.array_equal(matrix.get_base_margin(), margin))
        with self.assertRaises(ValueError):
            candidate.validate_model(model, processor, 2)
        signature = {'base_heads': {'fixture': True}, 'fixture': True}
        candidate.bind_model(model, signature, 'processor-sha')
        with tempfile.TemporaryDirectory(dir=candidate.v3.ROOT / 'data/work-state') as folder:
            path = Path(folder) / 'model.ubj'
            candidate.save_model(model, path)
            sha = candidate.v3.old.digest(path)
            restored = candidate.restore(path, sha, signature, processor, 'processor-sha', 3)
            self.assertTrue(np.array_equal(scores, restored.predict(matrix)))
            with self.assertRaises(ValueError):
                candidate.restore(path, sha, signature, processor, 'wrong-processor', 3)
            with self.assertRaises(ValueError):
                candidate.restore(path, sha, {**signature, 'base_heads': {'other': True}}, processor, 'processor-sha', 3)
        invalid = xgb.train({**candidate.protocol.PARAMETERS, 'eta': 1.}, matrix, num_boost_round=1)
        with self.assertRaises(ValueError):
            candidate.validate_model(invalid, processor, 1)

    def test_uninterrupted_and_every_round_ubj_continuation_exact(self):
        _, _, _, processor, _, matrix, _ = self.fixture()
        uninterrupted = xgb.train(dict(candidate.protocol.PARAMETERS), matrix, num_boost_round=5)
        model = None
        signature = {'base_heads': {'fixture': True}}
        with tempfile.TemporaryDirectory(dir=candidate.v3.ROOT / 'data/work-state') as folder:
            path = Path(folder) / 'checkpoint.ubj'
            for completed in range(1, 6):
                model = xgb.train(dict(candidate.protocol.PARAMETERS), matrix, num_boost_round=1, xgb_model=model)
                candidate.bind_model(model, signature, 'processor')
                candidate.save_model(model, path)
                model = candidate.restore(path, candidate.v3.old.digest(path), signature, processor, 'processor', completed)
        self.assertTrue(np.array_equal(model.predict(matrix), uninterrupted.predict(matrix)))
        self.assertEqual(model.get_dump(dump_format='json'), uninterrupted.get_dump(dump_format='json'))

    def test_stop_prevents_data_read_and_training_in_both_entrypoints(self):
        with patch.object(candidate.baseline.experiment, 'stopped', return_value=True), \
                patch.object(candidate, 'load_data') as load, patch.object(candidate.xgb, 'train') as train:
            candidate.run()
            replay.main()
        load.assert_not_called()
        train.assert_not_called()

    def test_large_clipped_logit_float32_accumulation_rejected_without_relaxing_bound(self):
        numeric, codes, _, processor, _, _, _ = self.fixture()
        numeric[:, 0] = -13.815509557963773
        margin = numeric[:, 0].astype(np.float32)
        matrix, _, _ = candidate.prepare(numeric, codes, processor, margin=margin, labels=np.ones(256))
        model = xgb.train(dict(candidate.protocol.PARAMETERS), matrix, num_boost_round=50)
        proof = candidate.validate_model(model, processor, 50)
        self.assertLessEqual(proof['sum_tree_absolute_bounds'], 1.)
        self.assertEqual(proof['leaves'], 50)
        with self.assertRaises(ValueError):
            candidate.prediction_checks(model, matrix, margin)
        scores, actual = rejected.measure(model, matrix, margin)
        self.assertFalse(actual['original_frozen_numeric_contract_passed'])
        self.assertGreater(actual['base_margin_addition_max_error'], 1e-5)
        self.assertEqual(actual['base_margin_addition_over_tolerance_rows'], 256)
        self.assertEqual(actual['zero_margin_tree_output_unique_values'], 1)
        self.assertTrue(np.array_equal(scores, model.predict(matrix)))
        self.assertTrue(np.array_equal(matrix.get_base_margin(), margin))

    def test_stop_also_prevents_rejection_audit_and_replay(self):
        with patch.object(candidate.baseline.experiment, 'stopped', return_value=True), \
                patch.object(rejected, 'load') as load:
            rejected.run()
            rejected_replay.main()
        load.assert_not_called()

    def test_runner_stops_after_saved_round_then_resumes_without_duplicate_rows(self):
        numeric, codes, labels, processor, margin, matrix, _ = self.fixture()
        plan = candidate.v3.read(candidate.protocol.OUTPUT)
        controls = {name: expit(margin) for name in plan['controls']}
        kinds = np.where(labels == 1, b'1.0', b'0.0')
        signature = {'base_heads': {'fixture': True}, 'fixture': True}
        source = (plan, numeric, codes, labels, kinds, numeric, codes, labels, kinds,
                  controls, signature, processor)
        with tempfile.TemporaryDirectory(dir=candidate.v3.ROOT / 'data/work-state') as folder:
            paths = {'REPORT': Path(folder) / 'record.json', 'CHECKPOINT': Path(folder) / 'checkpoint.ubj',
                     'ARTIFACT': Path(folder) / 'model.ubj', 'PROCESSOR': Path(folder) / 'processor.npz',
                     'SCORES': Path(folder) / 'scores.npy'}
            with patch.multiple(candidate, **paths), patch.object(candidate, 'load_data', return_value=source), \
                    patch.object(candidate.baseline.experiment, 'stopped', side_effect=[False, False, False, True]), \
                    redirect_stdout(io.StringIO()):
                candidate.run()
            paused = candidate.v3.read(paths['REPORT'])
            self.assertEqual(paused['completed_rounds'], 2)
            self.assertEqual(paused['eligible_past_row_uses'], 512)
            sha = candidate.v3.old.digest(paths['CHECKPOINT'])
            self.assertEqual(paused['checkpoint_sha256'], sha)
            self.assertFalse(paths['ARTIFACT'].exists())
            with patch.multiple(candidate, **paths), patch.object(candidate, 'load_data', return_value=source), \
                    patch.object(candidate.baseline.experiment, 'stopped', return_value=False), \
                    redirect_stdout(io.StringIO()):
                candidate.run()
            completed = candidate.v3.read(paths['REPORT'])
            self.assertEqual(completed['stage'], candidate.COMPLETED)
            self.assertEqual(completed['completed_rounds'], 50)
            self.assertEqual(completed['eligible_past_row_uses'], 50 * 256)
            weights = candidate.baseline.linear.past_weights(labels, kinds)
            matrix.set_weight(weights)
            uninterrupted = xgb.train(dict(candidate.protocol.PARAMETERS), matrix, num_boost_round=50)
            restored = candidate.restore(paths['ARTIFACT'], completed['artifact_sha256'], signature,
                                         processor, completed['processor_sha256'], 50)
            self.assertTrue(np.array_equal(uninterrupted.predict(matrix), restored.predict(matrix)))
            self.assertTrue(np.array_equal(np.load(paths['SCORES'], allow_pickle=False), restored.predict(matrix)))

    def test_completed_model_does_not_refit_or_write_outputs(self):
        signature = {'fixture': True}
        source = (None,) * 10 + (signature, None)
        record = {'stage': candidate.COMPLETED, 'signature': signature}
        for part in ('artifact', 'checkpoint', 'processor', 'score'):
            record[part + '_path'], record[part + '_sha256'] = 'fixture', 'sha'
        with patch.object(candidate.baseline.experiment, 'stopped', return_value=False), \
                patch.object(candidate, 'load_data', return_value=source), patch.object(candidate, 'REPORT') as report, \
                patch.object(candidate.v3, 'read', return_value=record), \
                patch.object(candidate.v3.old, 'digest', return_value='sha'), \
                patch.object(candidate.xgb, 'train') as train, patch.object(candidate, 'save_model') as save:
            report.exists.return_value = True
            candidate.run()
        train.assert_not_called()
        save.assert_not_called()


if __name__ == '__main__':
    unittest.main()
