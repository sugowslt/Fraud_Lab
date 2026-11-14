import ast
import builtins
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('cloud_package', ROOT / 'scripts/build_card_feedback_cloud_package.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class CloudPackageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.prep = self.root / 'prepared'
        (self.prep / 'sources').mkdir(parents=True)
        self.adapter = self.root / 'adapter.py'
        self.adapter.write_bytes(b'unchanged adapter fixture\n')
        self.adapter_patch = patch.object(builder, 'ADAPTER_SHA', builder.sha(self.adapter.read_bytes()))
        self.adapter_patch.start()
        self.addCleanup(self.adapter_patch.stop)
        self.contract = {'version': builder.VERSION, 'mode': 'financial', 'candidates': builder.CANDIDATES,
                         'libraries': {'torch': 'fixture', 'numpy': 'fixture'}, 'files': {}, 'sources': {}}
        for prefix, names, key in (('', builder.FILES, 'files'), ('sources/', builder.SOURCES, 'sources')):
            for name in names:
                value = ('sealed fixture ' + prefix + name + '\n').encode()
                (self.prep / prefix / name).write_bytes(value)
                self.contract[key][name] = {'file': name, 'bytes': len(value), 'sha256': builder.sha(value)}
        self.seal()

    def seal(self):
        payload = builder.canonical(self.contract)
        (self.prep / 'preparation.json').write_bytes(payload)
        self.expected = builder.sha(payload)
        (self.prep / 'seal.json').write_bytes(builder.canonical({'version': builder.VERSION,
            'contract': {'file': 'preparation.json', 'bytes': len(payload), 'sha256': self.expected}}))

    def build(self, name='output'):
        output = self.root / name
        receipt = builder.build(self.prep, self.expected, self.adapter, output)
        return output, receipt

    def cells(self):
        return [''.join(c['source']) for c in builder.notebook('a' * 64, 'b' * 64, {})['cells'] if c['cell_type'] == 'code']

    def test_allowlist_exact_hashes_and_deterministic_receipts(self):
        (self.prep / 'feedback-disarmed.ipynb').write_text('unsealed notebook')
        (self.prep / 'fit.bin').write_bytes(b'never package')
        (self.prep / 'sources/cache.pyc').write_bytes(b'never package')
        first, receipt = self.build()
        second, other = self.build('second')
        self.assertEqual(receipt, other)
        self.assertEqual((first / builder.ZIP_NAME).read_bytes(), (second / builder.ZIP_NAME).read_bytes())
        with zipfile.ZipFile(first / builder.ZIP_NAME) as archive:
            expected = {'package-manifest.json', 'subtype_cloud_adapter.py',
                        'preparation/seal.json', 'preparation/preparation.json'}
            expected |= {'preparation/' + name for name in builder.FILES}
            expected |= {'preparation/sources/' + name for name in builder.SOURCES}
            self.assertEqual(set(archive.namelist()), expected)
            self.assertEqual(len(archive.namelist()), 21)
            self.assertFalse(any(name.endswith('.bin') for name in archive.namelist()))
            manifest_bytes = archive.read('package-manifest.json')
            self.assertEqual(builder.sha(manifest_bytes), receipt['manifest_sha256'])
            manifest = json.loads(manifest_bytes)
            self.assertEqual(set(manifest['members']), expected - {'package-manifest.json'})
            self.assertTrue(manifest['contents']['normal_strata_array'])
            self.assertTrue(manifest['contents']['preprocessing_and_feature_bins'])
            self.assertTrue(manifest['contents']['fresh_untrained_initialization'])
            self.assertFalse(manifest['contents']['raw_row_arrays'])
            self.assertFalse(manifest['contents']['original_identifiers'])
            for name, reference in manifest['members'].items():
                value = archive.read(name)
                self.assertEqual(reference, {'bytes': len(value), 'sha256': builder.sha(value)})
            self.assertEqual(archive.read('subtype_cloud_adapter.py'), self.adapter.read_bytes())
        for name, reference in receipt['files'].items():
            value = (first / name).read_bytes()
            self.assertEqual(reference, {'bytes': len(value), 'sha256': builder.sha(value)})
        self.assertEqual(json.loads((first / 'receipt.json').read_bytes()), receipt)

    def test_tampering_and_wrong_expected_seal_refused_without_output(self):
        output = self.root / 'output'
        with self.assertRaises(ValueError):
            builder.build(self.prep, '0' * 64, self.adapter, output)
        self.assertFalse(output.exists())
        for target in (self.prep / 'normal-strata.npy', self.prep / 'sources/train_card_feedback.py', self.adapter):
            before = target.read_bytes()
            target.write_bytes(before + b'tamper')
            with self.subTest(target=target.name), self.assertRaises(ValueError):
                self.build()
            target.write_bytes(before)
            self.assertFalse(output.exists())

    def test_notebook_changes_do_not_change_zip_or_manifest_bytes(self):
        first, before = self.build()
        with patch.object(builder, 'notebook', return_value={'different_notebook': True}):
            second, after = self.build('different-notebook')
        self.assertNotEqual((first / builder.NOTEBOOK_NAME).read_bytes(), (second / builder.NOTEBOOK_NAME).read_bytes())
        self.assertEqual((first / builder.ZIP_NAME).read_bytes(), (second / builder.ZIP_NAME).read_bytes())
        self.assertEqual(before['manifest_sha256'], after['manifest_sha256'])

    def test_unexpected_missing_or_unsafe_references_refused(self):
        original = copy.deepcopy(self.contract)
        for key, name, ref in [('files', 'extra.bin', {'file': 'extra.bin'}),
                               ('sources', 'extra.py', {'file': 'extra.py'}),
                               ('files', 'normal-strata.npy', {'file': '../normal-strata.npy'})]:
            self.contract = copy.deepcopy(original)
            self.contract[key][name] = ref
            self.seal()
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.build()
        self.contract = copy.deepcopy(original)
        del self.contract['sources']['card_feedback_policy.py']
        self.seal()
        with self.assertRaises(ValueError):
            self.build()
        self.assertFalse((self.root / 'output').exists())

    def test_existing_outputs_preserved(self):
        output, receipt = self.build()
        before = {p.name: p.read_bytes() for p in output.iterdir()}
        with self.assertRaises(FileExistsError):
            self.build()
        self.assertEqual({p.name: p.read_bytes() for p in output.iterdir()}, before)
        empty = self.root / 'existing-empty'
        empty.mkdir()
        with self.assertRaises(FileExistsError):
            self.build('existing-empty')

    def test_default_notebook_compiles_executes_without_import_io_or_subprocess(self):
        notebook = builder.notebook('a' * 64, 'b' * 64, {})
        namespace = {}
        before = set(self.root.iterdir())
        with patch.object(builtins, '__import__', side_effect=AssertionError('default import forbidden')), \
             patch.object(builtins, 'open', side_effect=AssertionError('default file IO forbidden')), \
             patch.object(Path, 'read_bytes', side_effect=AssertionError('default data read forbidden')), \
             patch.object(Path, 'write_bytes', side_effect=AssertionError('default write forbidden')), \
             patch.object(subprocess, 'Popen', side_effect=AssertionError('default subprocess forbidden')):
            for index, cell in enumerate(notebook['cells']):
                if cell['cell_type'] == 'code':
                    self.assertEqual(cell['outputs'], [])
                    self.assertIsNone(cell['execution_count'])
                    code = compile(''.join(cell['source']), '<cell-' + str(index) + '>', 'exec')
                    exec(code, namespace)
        self.assertEqual(set(self.root.iterdir()), before)
        for gate in ('SETUP', 'GPU_PROOF', 'TRAIN', 'ARCHIVE', 'FREE_T4_CONFIRMED'):
            self.assertIs(namespace[gate], False)
        for path in ('PACKAGE_SOURCE', 'APPROVED_TRAIN_MOUNT', 'WORK_ROOT'):
            self.assertIsNone(namespace[path])

    def proof_namespace(self, steps=4):
        calls = []
        state = {'version': 'checkpoint-fixture', 'contract': {'preparation_sha256': 'b' * 64,
                 'candidate': 'all_rows_control', 'environment': {'gpu': 'Tesla T4'}},
                 'cursor': {'steps': steps}, 'progress': {'losses': [1] * steps},
                 'model': {'weights': 'same'}, 'model_fingerprint': 'fingerprint',
                 'optimizer': {'AdamW': 'same'}, 'rng': {'cuda': 'same'}, 'phase': {'same': True}, 'scheduler': None}
        core = SimpleNamespace(read_json=lambda p: {'file': 'checkpoint.pt', 'bytes': 1, 'sha256': 'x'},
                               ensure_finite=lambda value: None, state_fingerprint=lambda model: 'fingerprint',
                               assert_same=lambda left, right: self.assertEqual(left, right))
        namespace = {'GPU_PROOF': True, 'preflight': lambda: None, 'work': self.root,
                     'invoke': lambda *args, **kwargs: calls.append((args, kwargs)), 'core': core,
                     'runtime': SimpleNamespace(CHECKPOINT_VERSION='checkpoint-fixture', checked_file=lambda d, p: d / p['file']),
                     'torch': SimpleNamespace(load=lambda *args, **kwargs: copy.deepcopy(state)),
                     'MANIFEST_SHA': 'a' * 64, 'PREPARATION_SHA': 'b' * 64,
                     'hashlib': builder.hashlib, 'json': json}
        return namespace, calls, state

    def test_proof_runs_four_then_two_plus_resume_two_and_compares_all_state(self):
        namespace, calls, state = self.proof_namespace()
        compared = []
        def same(left, right):
            compared.append(left)
            self.assertEqual(left, right)
        namespace['core'].assert_same = same
        exec(self.cells()[2], namespace)
        self.assertEqual([entry[0][1] for entry in calls], [180, 180, 180])
        self.assertEqual([entry[1] for entry in calls], [{'updates': 4}, {'updates': 2}, {'updates': 2, 'resume': True}])
        self.assertNotEqual(calls[0][0][0], calls[1][0][0])
        self.assertEqual(calls[1][0][0], calls[2][0][0])
        self.assertEqual(len(compared), 8)
        proof = json.loads((self.root / 'gpu-proof.json').read_bytes())
        self.assertTrue(proof['passed'])
        self.assertEqual(proof['updates'], 4)
        self.assertEqual(namespace['GPU_PROOF_RECEIPT'], builder.sha((self.root / 'gpu-proof.json').read_bytes()))

    def test_proof_incomplete_steps_or_differing_optimizer_refused(self):
        namespace, calls, state = self.proof_namespace(steps=3)
        with self.assertRaisesRegex(ValueError, 'exactly four'):
            exec(self.cells()[2], namespace)
        self.assertFalse((self.root / 'gpu-proof.json').exists())
        namespace, calls, state = self.proof_namespace()
        altered = copy.deepcopy(state)
        altered['optimizer'] = {'AdamW': 'different'}
        states = iter((state, altered))
        namespace['torch'].load = lambda *args, **kwargs: next(states)
        with self.assertRaises(AssertionError):
            exec(self.cells()[2], namespace)
        self.assertFalse((self.root / 'gpu-proof.json').exists())

    def test_training_requires_matching_proof_and_exact_single_1200_second_call(self):
        namespace, calls, state = self.proof_namespace()
        exec(self.cells()[2], namespace)
        calls.clear()
        namespace.update(TRAIN=True)
        namespace['torch'].cuda = SimpleNamespace(get_device_name=lambda index: 'Tesla T4')
        namespace['runtime'].runtime_environment = lambda device, threads: {'gpu': 'Tesla T4'}
        exec(self.cells()[3], namespace)
        self.assertEqual(calls, [((self.root / 'all_rows_control', 1200), {})])
        namespace['GPU_PROOF_RECEIPT'] = None
        with self.assertRaisesRegex(ValueError, 'this session'):
            exec(self.cells()[3], namespace)

    def test_setup_refuses_tampered_or_extra_zip_members_before_writing(self):
        output, receipt = self.build()
        notebook = json.loads((output / builder.NOTEBOOK_NAME).read_bytes())
        cells = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
        original = output / builder.ZIP_NAME
        with zipfile.ZipFile(original) as archive:
            original_members = {n: archive.read(n) for n in archive.namelist()}
        for failure in ('tamper', 'extra'):
            corrupted = self.root / (failure + '.zip')
            members = dict(original_members)
            if failure == 'tamper':
                members['preparation/normal-strata.npy'] += b'changed'
            else:
                members['raw.bin'] = b'forbidden'
            with zipfile.ZipFile(corrupted, 'w') as archive:
                for name, value in members.items():
                    archive.writestr(name, value)
            namespace = {}
            exec(cells[0], namespace)
            destination = self.root / ('work-' + failure)
            namespace.update(SETUP=True, LIBRARIES={}, PACKAGE_SOURCE=corrupted,
                             APPROVED_TRAIN_MOUNT=self.root / 'mount', WORK_ROOT=destination)
            with self.subTest(failure=failure), self.assertRaisesRegex(ValueError, 'Package member'):
                exec(cells[1], namespace)
            self.assertFalse(destination.exists())

    def package_sources(self):
        output, receipt = self.build()
        notebook = json.loads((output / builder.NOTEBOOK_NAME).read_bytes())
        cells = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
        extracted = self.root / 'extracted'
        with zipfile.ZipFile(output / builder.ZIP_NAME) as archive:
            archive.extractall(extracted)
        return output / builder.ZIP_NAME, extracted, cells

    def setup_namespace(self, source, cells):
        namespace = {}
        exec(cells[0], namespace)
        namespace.update(SETUP=True, LIBRARIES={}, PACKAGE_SOURCE=source,
                         APPROVED_TRAIN_MOUNT=self.root / 'approved-mount', WORK_ROOT=self.root / 'setup-work')
        return namespace

    def test_archive_and_explicit_extracted_root_verify_identical_payloads_before_writing(self):
        archive, extracted, cells = self.package_sources()
        verified = []
        for source in (archive, extracted):
            namespace = self.setup_namespace(source, cells)
            with patch.object(Path, 'mkdir', side_effect=RuntimeError('verified before mkdir')) as mkdir:
                with self.assertRaisesRegex(RuntimeError, 'verified before mkdir'):
                    exec(cells[1], namespace)
                mkdir.assert_called_once_with(parents=True, exist_ok=False)
            verified.append((namespace['manifest_bytes'], namespace['manifest'], namespace['payloads']))
            self.assertFalse((self.root / 'setup-work').exists())
        self.assertEqual(verified[0], verified[1])

    def test_extracted_member_manifest_and_directory_changes_refused_before_writing(self):
        archive, extracted, cells = self.package_sources()
        for failure in ('extra', 'missing', 'tampered', 'manifest', 'directory'):
            target = extracted / 'preparation/normal-strata.npy'
            original = target.read_bytes()
            manifest_path = extracted / 'package-manifest.json'
            original_manifest = manifest_path.read_bytes()
            if failure == 'extra':
                (extracted / 'raw.bin').write_bytes(b'forbidden')
            elif failure == 'missing':
                target.unlink()
            elif failure == 'tampered':
                target.write_bytes(original + b'changed')
            elif failure == 'manifest':
                manifest_path.write_bytes(original_manifest + b'changed')
            else:
                (extracted / 'unexpected-empty').mkdir()
            namespace = self.setup_namespace(extracted, cells)
            with self.subTest(failure=failure), self.assertRaises(ValueError):
                exec(cells[1], namespace)
            self.assertFalse((self.root / 'setup-work').exists())
            target.write_bytes(original)
            manifest_path.write_bytes(original_manifest)
            if failure == 'extra':
                (extracted / 'raw.bin').unlink()
            if failure == 'directory':
                (extracted / 'unexpected-empty').rmdir()

    def test_symlink_marked_zip_and_extracted_members_refused_before_writing(self):
        archive, extracted, cells = self.package_sources()
        symlink_zip = self.root / 'symlink.zip'
        with zipfile.ZipFile(archive) as original, zipfile.ZipFile(symlink_zip, 'w') as altered:
            for item in original.infolist():
                if item.filename == 'preparation/normal-strata.npy':
                    item.external_attr = (0o120777 << 16)
                altered.writestr(item, original.read(item.filename))
        with self.assertRaisesRegex(ValueError, 'Symlinked package member'):
            exec(cells[1], self.setup_namespace(symlink_zip, cells))
        actual_is_symlink = Path.is_symlink
        target = extracted / 'preparation/normal-strata.npy'
        with patch.object(Path, 'is_symlink', lambda path: path == target or actual_is_symlink(path)):
            with self.assertRaisesRegex(ValueError, 'Symlinked package member'):
                exec(cells[1], self.setup_namespace(extracted, cells))
        with patch.object(Path, 'is_symlink', lambda path: path == extracted or actual_is_symlink(path)):
            with self.assertRaisesRegex(ValueError, 'Symlinked package source'):
                exec(cells[1], self.setup_namespace(extracted, cells))
        self.assertFalse((self.root / 'setup-work').exists())

    def test_archive_follows_only_selected_run_artifacts_including_full_scores(self):
        output = self.root / 'all_rows_control'
        output.mkdir()
        def artifact(name, payload):
            value = builder.canonical(payload) if isinstance(payload, dict) else payload
            (output / name).write_bytes(value)
            return {'file': name, 'bytes': len(value), 'sha256': builder.sha(value)}
        pending = artifact('checkpoint-2.pt', b'pending fake tensors')
        scores = artifact('development.npz', b'full score fixture')
        manifest = artifact('development.json', {'version': 'card-feedback-development-v1',
            'scores': scores, 'pending_checkpoint': pending,
            'sources': {'not-a-run-artifact': {'file': 'raw.bin', 'bytes': 1, 'sha256': 'x'}},
            'development_source': {'files': {'x_num': {'file': 'x_num.bin', 'bytes': 1, 'sha256': 'x'}}}})
        latest = artifact('checkpoint-4.pt', b'latest fake tensors')
        artifact('latest.json', latest)
        artifact('segment-fixture.json', {'checkpoint': latest})
        artifact('raw.bin', b'must not export')
        state = {'contract': {'candidate': 'all_rows_control', 'preparation_sha256': 'b' * 64},
                 'progress': {'history': [{'manifest': manifest, 'pending': pending}]}}
        def checked(directory, reference):
            path = directory / reference['file']
            value = path.read_bytes()
            self.assertEqual(reference['sha256'], builder.sha(value))
            self.assertEqual(reference['bytes'], len(value))
            return path
        namespace = {'ARCHIVE': True, 'verify_package': lambda: None, 'work': self.root,
            'PREPARATION_SHA': 'b' * 64, 'runtime': SimpleNamespace(checked_file=checked),
            'torch': SimpleNamespace(load=lambda path, **kwargs: state), 'zipfile': zipfile, 'json': json}
        exec(self.cells()[4], namespace)
        with zipfile.ZipFile(self.root / 'all_rows_control-results.zip') as archive:
            self.assertEqual(set(archive.namelist()), {'latest.json', 'segment-fixture.json',
                'checkpoint-2.pt', 'checkpoint-4.pt', 'development.json', 'development.npz'})

    def test_cli_flags_setup_order_and_no_legacy_training_calls(self):
        setup = self.cells()[1]
        tree = ast.parse(setup)
        invoke = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'invoke')
        namespace = {'sys': sys, 'prep': self.prep, 'PREPARATION_SHA': self.expected,
                     'bundle': self.root / 'bundle'}
        exec(compile(ast.Module(body=[invoke], type_ignores=[]), '<invoke>', 'exec'), namespace)
        child = SimpleNamespace(wait=lambda: 0)
        with patch.object(subprocess, 'Popen', return_value=child) as start:
            namespace['invoke'](self.root / 'run', 1200)
            command = start.call_args.args[0]
        self.assertEqual(command[1], str(self.prep / 'sources/train_card_feedback.py'))
        for flag in ('--arm', '--free-t4', '--expected-preparation-sha256', '--stop-file', '--seconds'):
            self.assertIn(flag, command)
        self.assertEqual(command[command.index('--candidate') + 1], 'all_rows_control')
        self.assertEqual(command[command.index('--seconds') + 1], '1200')
        self.assertNotIn('--resume', command)
        self.assertLess(setup.index("os.environ['CUDA_VISIBLE_DEVICES']"), setup.index('import torch'))
        self.assertLess(setup.index("os.environ['CUBLAS_WORKSPACE_CONFIG']"), setup.index('import torch'))
        self.assertIn('adapter.prepare_view(mount, bundle', setup)
        self.assertIn('runtime.PreparedExperiment.read(prep, expected_sha256=PREPARATION_SHA)', setup)
        self.assertNotIn('train_card_subtype.py', '\n'.join(self.cells()))
        self.assertNotIn('invoke(', setup.split('def invoke(')[0])


if __name__ == '__main__':
    unittest.main()
