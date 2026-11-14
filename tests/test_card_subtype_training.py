"""Numerical, data-isolation and continuation checks; synthetic fixtures only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import gc
import json
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    import torch
    import card_subtype_training as core
    from train_card_subtype import train
except ModuleNotFoundError:
    torch = None
from tabm_training_state import EpochCursor
from tabular_preprocessing import TabularPreprocessor


def write(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding='utf-8')


def fixture(root):
    bundle = root / 'bundle'
    bundle.mkdir()
    pre = TabularPreprocessor([f'n{i}' for i in range(134)], [f'c{i}' for i in range(15)])
    fit = np.random.default_rng(4).normal(size=(20, 134)).astype('<f4')
    fit[0, 0] = np.nan
    pre.fit(fit, np.full((20, 15), 'v', dtype=object))
    pre.save(bundle / 'preprocessing.json')
    contract = {'version': 'fraud-card-calendar-inputs-v1', 'domain': 'card',
                'numerical_names': pre.numerical_names, 'categorical_names': pre.categorical_names, 'splits': {}}
    populations = {}
    for split, rows, start in (('fit', 20, 100), ('development', 10, 200)):
        (bundle / split).mkdir()
        types = np.tile(np.asarray(core.SOURCE_TYPES, dtype='u1'), rows // 5)
        arrays = {'x_num': fit[:rows], 'x_cat': np.full((rows, 15), 2, dtype='<u4'),
                  'y': (types != 0).astype('u1'), 'subtype': types, 'tick': np.arange(start, start+rows, dtype='<i4')}
        files = {}
        for name, values in arrays.items():
            path = bundle / split / (name + '.bin')
            path.write_bytes(values.tobytes())
            files[name] = {'file': path.name, 'dtype': {'x_num': '<f4', 'x_cat': '<u4', 'tick': '<i4'}.get(name, 'u1'),
                           'shape': list(values.shape), 'bytes': path.stat().st_size, 'sha256': core.sha(path)}
        contract['splits'][split] = {'rows': rows, 'files': files}
        populations[split] = {'rows': rows, 'class_counts': {str(i): rows//5 for i in range(5)}}
    # Invalid external split paths must never be opened by the trainer.
    contract['splits']['calibration'] = {'files': {'forbidden': {'file': 'DO_NOT_OPEN'}}}
    contract['splits']['evaluation'] = {'files': {'forbidden': {'file': 'DO_NOT_OPEN'}}}
    write(bundle / 'bundle.json', contract)
    spec = {'k': 32, 'n_blocks': 1, 'd_block': 16, 'dropout': .1, 'd_embedding': 2,
            'n_num_features': 268, 'cat_cardinalities': pre.category_cardinalities,
            'bins': [[-2., 0., 2.] for _ in range(268)]}
    spec_path = root / 'model_spec.json'
    write(spec_path, spec)
    plan = {'version': core.PLAN_VERSION, 'synthetic_only': True, 'populations': populations,
            'bundle_sha256': core.sha(bundle / 'bundle.json'), 'preprocessing_sha256': core.sha(bundle / 'preprocessing.json'),
            'spec_sha256': core.sha(spec_path), 'class_weights': [1., 2., 4., 3., 2.5],
            'training_config': {'learning_rate': .002, 'weight_decay': .0003, 'batch_size': 4,
                                'seed': 41, 'max_epochs': 1, 'patience': 12, 'min_improvement': 1e-5},
            'baseline_development_floor': {'recall': .2, 'type_recalls': {str(t): .1 for t in core.SOURCE_TYPES[1:]}}}
    plan_path = root / 'plan.json'
    write(plan_path, plan)
    return bundle, spec_path, plan_path, plan


@unittest.skipIf(torch is None, 'Optional pinned CPU research runtime required')
class SubtypeContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)

    def test_target_mapping_and_binary_meaning_preserved(self):
        types = np.asarray([0, 3, 5, 9, 17], np.uint8)
        target = core.encode_targets((types > 0).astype(np.uint8), types)
        np.testing.assert_array_equal(target, np.arange(5))
        np.testing.assert_array_equal(target > 0, types > 0)

    def test_bad_or_label_inconsistent_targets_rejected(self):
        for labels, types in (([1], [99]), ([0], [3]), ([1], [0]), ([2], [5]), ([1.], [5]), ([True], [5])):
            with self.subTest(labels=labels, types=types), self.assertRaises(ValueError):
                core.encode_targets(labels, types)

    def test_loss_matches_weight_normalized_manual_branch_cross_entropy(self):
        logits = torch.arange(30, dtype=torch.float32).reshape(2, 3, 5) / 7
        target = torch.tensor([1, 4]);weight = torch.tensor([1., 16.])
        losses = -logits.log_softmax(-1)[torch.arange(2)[:, None], torch.arange(3)[None, :], target[:, None]].mean(1)
        expected = (losses * weight).sum() / weight.sum()
        torch.testing.assert_close(core.weighted_branch_loss(logits, target, weight), expected)
        self.assertNotAlmostEqual(float(expected), float((losses * weight).mean()))

    def test_bad_loss_weights_and_targets_rejected(self):
        for weights in (torch.tensor([0.]), torch.tensor([float('nan')]), torch.tensor([-1.])):
            with self.assertRaises(ValueError):
                core.weighted_branch_loss(torch.zeros(1, 32, 5), torch.tensor([0]), weights)
        with self.assertRaises(ValueError):
            core.weighted_branch_loss(torch.zeros(1, 32, 5), torch.tensor([5]), torch.ones(1))

    def test_average_probabilities_then_sum_anomaly_classes(self):
        logits = torch.tensor([[[8., 0., 0., 0., 0.], [-2., 1., 1., 1., 1.]]])
        actual = core.branch_probabilities(logits)
        torch.testing.assert_close(actual, logits.softmax(-1).mean(1))
        torch.testing.assert_close(actual[:, 1:].sum(1), 1-actual[:, 0])
        self.assertFalse(torch.allclose(actual, logits.mean(1).softmax(-1)))

    def test_anomaly_score_equivalence_extremes_and_no_FP32_overflow(self):
        torch.manual_seed(7)
        ordinary = torch.randn(20, 32, 5)
        torch.testing.assert_close(core.anomaly_scores(ordinary), core.branch_probabilities(ordinary)[:, 1:].sum(-1))
        extreme = torch.randn(10000, 32, 5)*10;extreme[:, :, 0] -= 100
        score = core.anomaly_scores(extreme)
        self.assertTrue(torch.isfinite(score).all());self.assertTrue(((score >= 0)&(score <= 1)).all())
        tiny = torch.tensor([[[30., -20., -20., -20., -20.]]])
        self.assertGreater(float(core.anomaly_scores(tiny)[0]), 0.)
        with self.assertRaises(FloatingPointError):core.anomaly_scores(torch.full((1, 32, 5), float('nan')))

    def test_no_optimizer_commit_or_RNG_change_on_nonfinite_loss(self):
        model = torch.nn.Linear(1, 5)
        class InvalidModel(torch.nn.Module):
            def __init__(self):
                super().__init__();self.layer = model
            def forward(self, x, c):
                return self.layer(torch.nn.functional.dropout(x, .5, training=True))[:, None, :]
        network = InvalidModel();optimizer = torch.optim.AdamW(network.parameters())
        before = core.cpu_copy(network.state_dict());rng = core.cpu_copy(core.rng_state())
        with self.assertRaises(FloatingPointError):
            core.optimize(network, optimizer, (torch.full((2, 1), float('nan')), torch.ones(2, 1), torch.tensor([0, 1]), torch.ones(2)))
        core.assert_same(before, network.state_dict());core.assert_same(rng, core.rng_state())
        self.assertFalse(optimizer.state)

    def test_full_actual_epoch_cursor_covers_every_row_once(self):
        cursor = EpochCursor(1359347, 1024, 20261015)
        seen = np.zeros(cursor.rows, np.uint8);sizes = []
        while len(indices := cursor.peek()):
            self.assertFalse(seen[indices].any());seen[indices] += 1;sizes.append(len(indices));cursor.commit(len(indices))
        self.assertTrue((seen == 1).all());self.assertEqual(len(sizes), 1328);self.assertEqual(sizes[-1], 499)

    def test_dataset_never_opens_calibration_or_evaluation(self):
        with TemporaryDirectory() as tmp:
            bundle, _, _, plan = fixture(Path(tmp));data = core.CardTrainingData(bundle, plan)
            self.assertEqual(set(data.parts), {'fit', 'development'})
            batch = data.batch('fit', [0, 1, 2, 3, 4], 'cpu')
            self.assertEqual(tuple(batch[0].shape), (5, 268));np.testing.assert_array_equal(batch[2].numpy(), np.arange(5))
            with self.assertRaises(ValueError):data.batch('evaluation', [0], 'cpu')
            del data;gc.collect()

    def test_tampered_input_and_reduced_financial_population_rejected(self):
        with TemporaryDirectory() as tmp:
            bundle, _, _, plan = fixture(Path(tmp));plan['synthetic_only'] = False
            with self.assertRaisesRegex(ValueError, 'Full retained'):core.CardTrainingData(bundle, plan)
            plan['synthetic_only'] = True
            (bundle / 'fit/y.bin').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'payload changed'):core.CardTrainingData(bundle, plan)

    def test_higher_AP_does_not_override_subtype_or_alert_budget_gate(self):
        y = np.asarray([0]*96+[1]*4, np.uint8);types = np.asarray([0]*96+[3, 5, 9, 17], np.uint8)
        floors = {'recall': 1., 'type_recalls': {str(t): 1. for t in (3, 5, 9, 17)}}
        scores = np.asarray([.01]*96+[.9, .8, .7, .6])
        good = core.development_policy(y, scores, types, floors)
        self.assertTrue(good['non_regression_gate_passed'])
        scores[-3] = .001
        bad = core.development_policy(y, scores, types, floors)
        self.assertFalse(bad['non_regression_gate_passed']);self.assertEqual(bad['operating_point']['type_recalls']['5'], 0.)
        tied = core.development_policy(y, np.ones(100)*.5, types, floors)
        self.assertIsNone(tied['operating_point'])

    def test_paired_initialization_keeps_backbone_and_only_changes_output(self):
        with TemporaryDirectory() as tmp:
            _, spec_path, _, _ = fixture(Path(tmp));spec = core.read_json(spec_path)
            model, initial = core.paired_initialization(spec, 41)
            self.assertEqual(initial['evidence']['changed_tensors'], ['tabm.output.bias', 'tabm.output.weight'])
            for k, tensor in initial['binary'].items():
                if k not in initial['evidence']['changed_tensors']:torch.testing.assert_close(tensor, model.state_dict()[k], rtol=0, atol=0)

    def test_interrupted_training_exactly_matches_continuous_training(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp);bundle, spec, plan_path, _ = fixture(root);plan_hash = core.sha(plan_path)
            a = train(bundle, spec, plan_path, plan_hash, root/'continuous', engineering_updates=4, max_seconds=120)
            train(bundle, spec, plan_path, plan_hash, root/'resumed', engineering_updates=2, max_seconds=120)
            b = train(bundle, spec, plan_path, plan_hash, root/'resumed', engineering_updates=2, max_seconds=120)
            left = core.load_checkpoint(root/'continuous', a['contract']);right = core.load_checkpoint(root/'resumed', b['contract'])
            for key in ('model', 'optimizer', 'scheduler', 'rng', 'cursor'):core.assert_same(left[key], right[key])
            self.assertEqual(b['cursor']['steps'], 4);self.assertEqual(len(b['progress']['resume_audits']), 2)
            self.assertTrue(all(x['loss_delta'] == 0 for x in b['progress']['resume_audits']))
            tampered = dict(b['contract'], execution_mode='full_training')
            with self.assertRaisesRegex(ValueError, 'differs'):core.load_checkpoint(root/'resumed', tampered)
            pointer = core.read_json(root/'resumed/latest.json');pointer['file'] = '../bad.pt';write(root/'resumed/latest.json', pointer)
            with self.assertRaisesRegex(ValueError, 'Unsafe'):core.load_checkpoint(root/'resumed', b['contract'])
            del left, right;gc.collect()

    def test_complete_epoch_includes_validation_and_terminal_cannot_resume(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp);bundle, spec, plan_path, _ = fixture(root);out = root/'complete'
            report = train(bundle, spec, plan_path, core.sha(plan_path), out, max_seconds=120)
            self.assertEqual(report['status'], 'completed_epoch_cap');self.assertEqual(report['cursor']['processed_rows'], 20)
            self.assertEqual(len(report['progress']['history']), 1);self.assertFalse(report['calibration_or_evaluation_arrays_opened'])
            self.assertFalse(report['deployment_ready'])
            with self.assertRaisesRegex(ValueError, 'Terminal'):train(bundle, spec, plan_path, core.sha(plan_path), out, max_seconds=120)

    def test_stop_request_preserves_zero_update_checkpoint(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp);bundle, spec, plan_path, _ = fixture(root);stop = threading.Event();stop.set()
            report = train(bundle, spec, plan_path, core.sha(plan_path), root/'stopped', stop_event=stop, max_seconds=120)
            self.assertEqual(report['status'], 'paused_stop_request');self.assertEqual(report['cursor']['steps'], 0)

    def test_last_fit_batch_pause_does_not_skip_pending_development(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp);bundle, spec, plan_path, _ = fixture(root);stop = threading.Event();calls = []
            optimize = core.optimize
            def stop_at_last_update(*args):
                result = optimize(*args);calls.append(1)
                # The first update is computed twice by the continuation audit.
                if len(calls) == 6:stop.set()
                return result
            with patch.object(core, 'optimize', side_effect=stop_at_last_update):
                paused = train(bundle, spec, plan_path, core.sha(plan_path), root/'pending', engineering_updates=5, max_seconds=120, stop_event=stop)
            self.assertEqual(paused['status'], 'paused_development_budget')
            self.assertEqual(paused['cursor']['processed_rows'], 20)
            self.assertEqual(paused['completed_fit_epochs'], 0);self.assertFalse(paused['progress']['history'])
            resumed = train(bundle, spec, plan_path, core.sha(plan_path), root/'pending', engineering_updates=1, max_seconds=120)
            self.assertEqual(resumed['status'], 'completed_epoch_cap')
            self.assertEqual(resumed['cursor']['steps'], 5);self.assertEqual(resumed['completed_fit_epochs'], 1)
            self.assertEqual(len(resumed['progress']['history']), 1)

    def test_failed_update_keeps_last_valid_checkpoint_uncommitted(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp);bundle, spec, plan_path, _ = fixture(root);out = root/'failure'
            with patch.object(core, 'optimize', side_effect=FloatingPointError('deliberate nonfinite control')):
                with self.assertRaisesRegex(FloatingPointError, 'deliberate'):
                    train(bundle, spec, plan_path, core.sha(plan_path), out, max_seconds=120)
            report = core.read_json(out/'training-report.json')
            saved = core.load_checkpoint(out, report['contract'])
            self.assertEqual(report['status'], 'failed');self.assertEqual(saved['cursor']['steps'], 0)
            self.assertTrue(core.read_json(out/'failure.json')['latest_pointer_preserved'])

    def test_changed_preserved_recovery_source_is_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp);bundle, spec, plan_path, _ = fixture(root);out = root/'source-control'
            train(bundle, spec, plan_path, core.sha(plan_path), out, engineering_updates=1, max_seconds=120)
            (out/'card_subtype_training.py').write_text('deliberate corrupted recovery source')
            with self.assertRaisesRegex(ValueError, 'Preserved recovery source changed'):
                train(bundle, spec, plan_path, core.sha(plan_path), out, engineering_updates=1, max_seconds=120)

    def test_default_CLI_is_disarmed(self):
        result = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve().parents[1]/'scripts/train_card_subtype.py')],
                                text=True, capture_output=True, check=True)
        self.assertIn('DISARMED', result.stdout)


if __name__ == '__main__':
    unittest.main()
