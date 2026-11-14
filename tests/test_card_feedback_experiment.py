from contextlib import redirect_stdout
import gc
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import card_feedback_experiment as runtime
import card_subtype_training as core
from card_feedback_sampling import CANDIDATES, fit_strata
from prepare_card_feedback import main as prepare_main, write_notebook
from train_card_feedback import main as train_main
from test_card_subtype_training import fixture, write


class SimulatedCrash(Exception):
    pass


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        self.temporary = TemporaryDirectory(prefix='feedback-test-', dir=Path(__file__).resolve().parents[1])
        self.root = Path(self.temporary.name)
        self.bundle, self.spec, self.plan, _ = fixture(self.root)
        self.feedback = self.root / 'feedback.json'
        write(self.feedback, {'version': 'card-feedback-retraining-plan-v1', 'test': 'synthetic only'})
        self.prepared = runtime.PreparedExperiment.prepare(self.plan, self.feedback, self.bundle,
            self.spec, self.root / 'prepared', synthetic=True, batch_size=4, evaluation_interval=2)

    def tearDown(self):
        gc.collect()
        self.temporary.cleanup()

    def open(self, name='run', *, resume=False, prepared=None):
        return (prepared or self.prepared).open_candidate(CANDIDATES[0], self.root / name,
                                                         self.bundle, resume=resume, arm=True)

    def snapshot(self, name):
        directory = self.root / name
        pointer = core.read_json(directory / 'latest.json')
        return torch.load(runtime.checked_file(directory, pointer), weights_only=True)

    def compare_runs(self, left, right):
        a, b = self.snapshot(left), self.snapshot(right)
        for key in ('model', 'optimizer', 'rng', 'cursor', 'phase'):
            core.assert_same(a[key], b[key])
        self.assertEqual(a['progress']['losses'], b['progress']['losses'])
        self.assertEqual(a['progress']['gradient_norms'], b['progress']['gradient_norms'])
        self.assertEqual(len(a['progress']['history']), len(b['progress']['history']))
        for first, second in zip(a['progress']['history'], b['progress']['history']):
            for key in ('update', 'model_fingerprint', 'policy'):
                self.assertEqual(first[key], second[key])
            manifests = [core.read_json(self.root / name / item['manifest']['file'])
                         for name, item in ((left, first), (right, second))]
            with np.load(self.root / left / manifests[0]['scores']['file']) as x, np.load(
                    self.root / right / manifests[1]['scores']['file']) as y:
                self.assertEqual(x.files, y.files)
                for key in x.files:
                    np.testing.assert_array_equal(x[key], y[key])

    def test_continuous_matches_interrupted_model_adam_rng_cursor_losses_and_history(self):
        with self.open('continuous') as run:
            result = run.run_segment(runtime.SegmentBudget(60, 9))
            self.assertEqual(result.evaluated_updates, (2, 4, 6, 8))
            self.assertEqual(result.total_updates, 9)
            self.assertEqual(result.segment_updates, 9)
        with self.open('resumed') as run:
            run.run_segment(runtime.SegmentBudget(60, 3))
        with self.open('resumed', resume=True) as run:
            result = run.run_segment(runtime.SegmentBudget(60, 6))
            self.assertEqual(result.total_updates, 9)
            self.assertEqual(result.segment_updates, 6)
            self.assertEqual(result.total_processed_rows, 36)
            self.assertEqual(result.segment_processed_rows, 24)
        self.compare_runs('continuous', 'resumed')

    def test_crashes_before_and_after_manifest_recover_exactly_once(self):
        with self.open('continuous') as run:
            run.run_segment(runtime.SegmentBudget(60, 7))
        for boundary in ('before_manifest', 'after_manifest'):
            with self.subTest(boundary=boundary):
                with self.open(boundary) as run:
                    def crash(point):
                        if point == boundary:
                            raise SimulatedCrash(point)
                    with patch.object(run, '_crash_point', side_effect=crash), self.assertRaises(SimulatedCrash):
                        run.run_segment(runtime.SegmentBudget(60, 7))
                saved = self.snapshot(boundary)
                self.assertEqual(saved['phase'], {'update': 2})
                self.assertEqual(saved['progress']['history'], [])
                with self.open(boundary, resume=True) as run:
                    if boundary == 'after_manifest':
                        original = run.data.batch
                        def no_first_development(split, indices, device):
                            if split == 'development' and run.cursor.steps == 2:
                                self.fail('Verified immutable evaluation should be reused')
                            return original(split, indices, device)
                        with patch.object(run.data, 'batch', side_effect=no_first_development):
                            run.run_segment(runtime.SegmentBudget(60, 5))
                    else:
                        run.run_segment(runtime.SegmentBudget(60, 5))
                self.compare_runs('continuous', boundary)

    def test_full_scores_align_with_all_source_rows_and_exact_pending_checkpoint(self):
        with self.open() as run:
            run.run_segment(runtime.SegmentBudget(60, 2))
            entry = run.progress['history'][0]
            manifest = core.read_json(self.root / 'run' / entry['manifest']['file'])
            self.assertEqual(manifest['pending_checkpoint'], entry['pending'])
            self.assertEqual(manifest['sources'], self.prepared.contract['sources'])
            self.assertEqual(manifest['preprocessing_sha256'], self.prepared.contract['data_plan']['preprocessing_sha256'])
            with np.load(self.root / 'run' / manifest['scores']['file']) as values:
                np.testing.assert_array_equal(values['row_ordinal'], np.arange(10))
                for name in ('y', 'subtype', 'tick'):
                    np.testing.assert_array_equal(values[name], run.data.parts['development'][name])
                self.assertEqual(values['probabilities'].shape, (10, 5))
                self.assertEqual(values['score'].dtype, np.float32)
            self.assertFalse(manifest['policy']['service_promotion_authorized'])

    def test_evaluation_artifact_paths_fit_nested_windows_output(self):
        output = self.root / ('nested-' + 'x' * (140 - len(str(self.root)) - 8))
        self.assertEqual(len(str(output)), 140)
        opened = []
        original = Path.open
        def record(path, *args, **kwargs):
            if path.parent == output and path.name.startswith('development-'):
                opened.append(path)
            return original(path, *args, **kwargs)
        with self.open(str(output)) as run, patch.object(Path, 'open', new=record):
            result = run.run_segment(runtime.SegmentBudget(60, 2))
            self.assertEqual(result.evaluated_updates, (2,))
            entry = run.progress['history'][0]
            manifest = core.read_json(output / entry['manifest']['file'])
            self.assertEqual(len(manifest['pending_checkpoint']['sha256']), 64)
            self.assertEqual(manifest['pending_checkpoint'], entry['pending'])
        self.assertTrue(any(path.suffix == '.partial' for path in opened))
        self.assertTrue(all(len(str(path)) < 260 for path in opened))
        self.assertTrue(all(len(path.name) <= 90 for path in opened))

    def test_stop_or_deadline_during_reused_manifest_verification_preserves_pending(self):
        with self.open('continuous') as run:
            run.run_segment(runtime.SegmentBudget(60, 3))
        for boundary in ('stop', 'deadline'):
            with self.subTest(boundary=boundary):
                with self.open(boundary) as run:
                    def crash(point):
                        if point == 'after_manifest':
                            raise SimulatedCrash(point)
                    with patch.object(run, '_crash_point', side_effect=crash), self.assertRaises(SimulatedCrash):
                        run.run_segment(runtime.SegmentBudget(60, 3))
                output = self.root / boundary
                before = (output / 'latest.json').read_bytes()
                state = {'stop': False, 'time': 0.}
                with self.open(boundary, resume=True) as run:
                    original = run._verify_evaluation
                    def verify(*args):
                        policy = original(*args)
                        state['stop'] = boundary == 'stop'
                        state['time'] = 2. if boundary == 'deadline' else 0.
                        return policy
                    with patch.object(run, '_verify_evaluation', side_effect=verify), patch.object(
                            core, 'optimize', side_effect=AssertionError('Pending evaluation must block fit')):
                        result = run.run_segment(runtime.SegmentBudget(1, 1),
                            stop=lambda: state['stop'], clock=lambda: state['time'])
                    self.assertEqual(result.status, 'paused_stop' if boundary == 'stop' else 'paused_budget')
                    self.assertEqual(result.segment_updates, 0)
                    self.assertEqual(result.evaluated_updates, ())
                    self.assertEqual(run.progress['history'], [])
                    self.assertIsInstance(run.phase, runtime.PendingEvaluation)
                    self.assertEqual((output / 'latest.json').read_bytes(), before)
                with self.open(boundary, resume=True) as run:
                    original = run.data.batch
                    def batch(split, indices, device):
                        if split == 'development':
                            self.fail('Complete evaluation must be reused')
                        return original(split, indices, device)
                    with patch.object(run.data, 'batch', side_effect=batch):
                        result = run.run_segment(runtime.SegmentBudget(60, 1))
                    self.assertEqual(result.total_updates, 3)
                    self.assertEqual(result.evaluated_updates, (2,))
                self.compare_runs('continuous', boundary)

    def test_evaluation_preserves_next_dropout_rng_and_optimizer_updates(self):
        other = runtime.PreparedExperiment.prepare(self.plan, self.feedback, self.bundle, self.spec,
            self.root / 'rare-evaluation', synthetic=True, batch_size=4, evaluation_interval=1000)
        with self.open('evaluated') as run:
            run.run_segment(runtime.SegmentBudget(60, 5))
        with self.open('unevaluated', prepared=other) as run:
            run.run_segment(runtime.SegmentBudget(60, 5))
        a, b = self.snapshot('evaluated'), self.snapshot('unevaluated')
        for name in ('model', 'optimizer', 'rng', 'cursor'):
            core.assert_same(a[name], b[name])
        self.assertEqual(a['progress']['losses'], b['progress']['losses'])

    def test_stop_during_evaluation_leaves_pending_and_blocks_further_fit(self):
        with self.open() as run:
            original = run.data.batch
            state = {'stop': False}
            def batch(split, indices, device):
                if split == 'development':
                    state['stop'] = True
                return original(split, indices, device)
            with patch.object(run.data, 'batch', side_effect=batch):
                report = run.run_segment(runtime.SegmentBudget(60, 9), stop=lambda: state['stop'])
            self.assertEqual(report.status, 'paused_stop')
            self.assertEqual(report.total_updates, 2)
            self.assertEqual(report.evaluated_updates, ())
            self.assertIsInstance(run.phase, runtime.PendingEvaluation)
        with self.open(resume=True) as run:
            result = run.run_segment(runtime.SegmentBudget(60, 0))
            self.assertEqual(result.total_updates, 2)
            self.assertEqual(result.evaluated_updates, (2,))

    def test_deadline_during_inference_leaves_pending_and_partial_scores_unpublished(self):
        state = {'time': 0.}
        with self.open() as run:
            original = run.data.batch
            def batch(split, indices, device):
                if split == 'development':
                    state['time'] = 2.
                return original(split, indices, device)
            with patch.object(run.data, 'batch', side_effect=batch):
                result = run.run_segment(runtime.SegmentBudget(1, 9), clock=lambda: state['time'])
            self.assertEqual(result.status, 'paused_budget')
            self.assertEqual(result.total_updates, 2)
            self.assertIsInstance(run.phase, runtime.PendingEvaluation)
            self.assertEqual(list((self.root / 'run').glob('development-*.json')), [])

    def test_segment_boundary_has_no_extra_evaluation_and_initial_stop_updates_nothing(self):
        with self.open() as run:
            result = run.run_segment(runtime.SegmentBudget(60, 1))
            self.assertEqual(result.evaluated_updates, ())
            result = run.run_segment(runtime.SegmentBudget(60, 1), stop=lambda: True)
            self.assertEqual(result.status, 'paused_stop')
            self.assertEqual(result.total_updates, 1)
        for seconds in (0, -1, 1201, float('inf'), float('nan'), True):
            with self.assertRaises(ValueError):
                runtime.SegmentBudget(seconds)

    def test_numerical_failure_preserves_last_valid_pointer_and_refuses_resume(self):
        with self.open() as run:
            before = (self.root / 'run/latest.json').read_bytes()
            original = run.optimizer.step
            def corrupt():
                original()
                with torch.no_grad():
                    next(run.model.parameters()).fill_(float('nan'))
            with patch.object(run.optimizer, 'step', side_effect=corrupt):
                result = run.run_segment(runtime.SegmentBudget(60, 2))
            self.assertEqual(result.status, 'numerical_failure')
            self.assertEqual((self.root / 'run/latest.json').read_bytes(), before)
            with self.assertRaisesRegex(ValueError, 'Failed'):
                run.run_segment(runtime.SegmentBudget(60, 1))
        with self.assertRaisesRegex(ValueError, 'Numerical failure'), self.open(resume=True):
            pass
        core.ensure_finite(self.snapshot('run')['model'])

    def test_writer_exclusion_release_and_closed_owner_refusal(self):
        with self.open() as run:
            with self.assertRaisesRegex(ValueError, 'Writer already claimed'), self.open(resume=True):
                pass
        self.assertFalse((self.root / 'run/writer.lock').exists())
        with self.assertRaisesRegex(ValueError, 'Writer context'):
            run.run_segment(runtime.SegmentBudget(60, 1))
        with self.open(resume=True):
            pass
        (self.root / 'run/writer.lock').write_text('{"token":"abandoned"}')
        with self.assertRaisesRegex(ValueError, 'never automatically break'), self.open(resume=True):
            pass
        self.assertTrue((self.root / 'run/writer.lock').exists())

    def test_all_candidates_have_identical_fresh_weights_rng_and_class_weights(self):
        snapshots = []
        for candidate in CANDIDATES:
            with self.prepared.open_candidate(candidate, self.root / candidate, self.bundle, arm=True) as run:
                snapshots.append(self.snapshot(candidate))
                np.testing.assert_array_equal(run.data.class_weights, [1., 2., 4., 3., 2.5])
                self.assertEqual(run.optimizer.param_groups[0]['lr'], .002)
                self.assertEqual(run.optimizer.param_groups[0]['weight_decay'], .0003)
        for saved in snapshots[1:]:
            for key in ('model', 'optimizer', 'rng'):
                core.assert_same(snapshots[0][key], saved[key])
        contract = self.prepared.contract
        self.assertNotIn('device', contract['libraries'])
        self.assertIsNone(contract['config']['early_stopping'])
        self.assertIsNone(contract['config']['scheduler'])

    def test_legacy_and_changed_environment_checkpoint_refused(self):
        with self.open():
            pass
        with self.assertRaisesRegex(ValueError, 'environment'), self.prepared.open_candidate(
                CANDIDATES[0], self.root / 'run', self.bundle, arm=True, resume=True, threads=1):
            pass
        pointer = core.read_json(self.root / 'run/latest.json')
        path = self.root / 'run' / pointer['file']
        saved = self.snapshot('run')
        saved['version'] = 'card-subtype-checkpoint-v1'
        runtime.save_torch(path, saved)
        core.atomic_json(self.root / 'run/latest.json', runtime.file_ref(path))
        with self.assertRaisesRegex(ValueError, 'Legacy'), self.open(resume=True):
            pass

    def test_tampered_preparation_sources_checkpoint_and_data_refused(self):
        source = self.prepared.root / 'sources/card_feedback_policy.py'
        original = source.read_bytes()
        source.write_bytes(original + b'\n')
        with self.assertRaisesRegex(ValueError, 'hash/size'):
            runtime.PreparedExperiment.read(self.prepared.root)
        source.write_bytes(original)
        with self.assertRaisesRegex(ValueError, 'expected SHA256'):
            runtime.PreparedExperiment.read(self.prepared.root, expected_sha256='0' * 64)
        with self.open():
            pass
        pointer = core.read_json(self.root / 'run/latest.json')
        path = self.root / 'run' / pointer['file']
        path.write_bytes(path.read_bytes() + b'tampered')
        with self.assertRaisesRegex(ValueError, 'hash/size'), self.open(resume=True):
            pass
        (self.bundle / 'fit/y.bin').write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError, 'payload changed'), self.open('bad-data'):
            pass

    def test_no_calibration_or_evaluation_data_is_ever_opened(self):
        original = np.memmap
        opened = []
        def recorded(path, *args, **kwargs):
            opened.append(str(path))
            self.assertNotIn('calibration', str(path))
            self.assertNotIn('/evaluation/', str(path).replace('\\', '/'))
            return original(path, *args, **kwargs)
        with patch.object(np, 'memmap', side_effect=recorded), self.open() as run:
            run.run_segment(runtime.SegmentBudget(60, 2))
        self.assertEqual(len(opened), 10)

    def test_runtime_default_disarmed_before_imports_or_data_access(self):
        with patch.object(runtime.PreparedExperiment, 'read', side_effect=AssertionError('Must not open')):
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(train_main(['--preparation', 'DO_NOT_OPEN']), 0)
        self.assertEqual(json.loads(output.getvalue())['status'], 'disarmed')
        with self.assertRaisesRegex(ValueError, 'disarmed'), self.prepared.open_candidate(
                CANDIDATES[0], self.root / 'disarmed', self.bundle):
            pass
        self.assertFalse((self.root / 'disarmed').exists())

    def test_prepare_cli_and_disarmed_notebook_execute_no_optimizer_steps(self):
        destination = self.root / 'cli-prepared'
        args = ['--data-plan', str(self.plan), '--feedback-plan', str(self.feedback),
                '--bundle', str(self.bundle), '--spec', str(self.spec), '--output', str(destination),
                '--synthetic', '--batch-size', '4', '--evaluation-interval', '2']
        with patch.object(core, 'optimize', side_effect=AssertionError('Preparation must not fit')):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(prepare_main(args), 0)
        notebook = core.read_json(destination / 'feedback-disarmed.ipynb')
        code_cells = [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']
        for cell in code_cells:
            self.assertIsNone(cell['execution_count'])
            self.assertEqual(cell['outputs'], [])
            source = ''.join(cell['source'])
            self.assertIn('RUN = False', source)
            with patch.object(subprocess, 'run', side_effect=AssertionError('Disarmed notebook launched')):
                with redirect_stdout(io.StringIO()):
                    exec(compile(source, '<notebook>', 'exec'), {})
        self.assertEqual(runtime.PreparedExperiment.read(destination).contract['mode'], 'synthetic')

    def test_incomplete_or_corrupted_score_artifact_cannot_advance_pending_state(self):
        with self.open() as run:
            with patch.object(run, '_crash_point', side_effect=lambda point:
                    (_ for _ in ()).throw(SimulatedCrash()) if point == 'after_manifest' else None):
                with self.assertRaises(SimulatedCrash):
                    run.run_segment(runtime.SegmentBudget(60, 2))
        manifest_path = next((self.root / 'run').glob('development-*.json'))
        manifest = core.read_json(manifest_path)
        score = self.root / 'run' / manifest['scores']['file']
        score.write_bytes(b'incomplete')
        before = (self.root / 'run/latest.json').read_bytes()
        with self.open(resume=True) as run:
            with self.assertRaisesRegex(ValueError, 'hash/size'):
                run.run_segment(runtime.SegmentBudget(60, 1))
        self.assertEqual((self.root / 'run/latest.json').read_bytes(), before)

    def test_portable_copied_sources_cli_runs_one_explicit_synthetic_segment(self):
        portable = self.root / 'relocated'
        shutil.copytree(self.prepared.root, portable)
        command = [sys.executable, str(portable / 'sources/train_card_feedback.py'), '--arm',
                   '--preparation', str(portable), '--expected-preparation-sha256', self.prepared.contract_sha256,
                   '--bundle', str(self.bundle), '--output', str(self.root / 'portable-run'),
                   '--candidate', CANDIDATES[0], '--device', 'cpu', '--updates', '1', '--seconds', '60']
        completed = subprocess.run(command, capture_output=True, text=True, timeout=60)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = json.loads(completed.stdout)
        self.assertEqual(result['total_updates'], 1)
        self.assertEqual(result['segment_updates'], 1)
        self.assertEqual(result['evaluated_updates'], [])
        self.assertIn('excludes preparation', result['timing_scope'])


class StrataBoundaryTests(unittest.TestCase):
    def test_fit_strata_calendar_missing_and_invalid_columns(self):
        from datetime import date
        ticks = np.asarray([date(2023, 1, 31).toordinal() * 24, date(2023, 2, 1).toordinal() * 24,
                            date(2023, 2, 1).toordinal() * 24 + 3], dtype=np.int64)
        groups, evidence = fit_strata(ticks, np.asarray([1., 1., np.nan]), np.asarray([2, 2, 2]))
        self.assertEqual(len(set(groups)), 3)
        self.assertEqual(evidence['amount_cuts'], [1.])
        for amounts in (np.asarray([np.nan] * 3), np.asarray([1., np.inf, 2.])):
            with self.assertRaises(ValueError):
                fit_strata(ticks, amounts, np.ones(3, dtype=int))
        with self.assertRaises(ValueError):
            fit_strata(ticks.astype(float), np.ones(3), np.ones(3, dtype=int))
        with self.assertRaises(ValueError):
            fit_strata(ticks, np.ones(3), -np.ones(3, dtype=int))


if __name__ == '__main__':
    unittest.main()
