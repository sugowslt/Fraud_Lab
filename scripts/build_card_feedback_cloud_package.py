"""Build an allowlisted preparation ZIP and a fully disarmed Kaggle notebook."""
import argparse
import hashlib
import json
from pathlib import Path
import textwrap
import zipfile

FILES = ('data-plan.json', 'feedback-plan.json', 'model_spec.json', 'bundle.json',
         'preprocessing.json', 'normal-strata.npy', 'initialization.pt')
SOURCES = ('card_subtype_training.py', 'train_card_subtype.py', 'tabm_training_state.py',
           'card_tabm_model.py', 'tabular_preprocessing.py', 'card_feedback_sampling.py',
           'card_feedback_policy.py', 'card_feedback_experiment.py', 'prepare_card_feedback.py',
           'train_card_feedback.py')
CANDIDATES = ['all_rows_control', 'normal10_to_abnormal1', 'normal5_to_abnormal1']
ADAPTER_SHA = '306d1b9ffb18f3d79d3a1e207806e47c44f5f5894d2af92326f904cfbc48605e'
VERSION = 'card-feedback-preparation-v1'
ZIP_NAME = 'fraud-card-feedback-prep-v1.zip'
NOTEBOOK_NAME = 'fraud_lab_card_feedback_control_01.ipynb'


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode()


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def checked(root, name, reference=None):
    path = root / name
    if any(part.is_symlink() for part in (root, *path.parents, path)):
        raise ValueError('Symlink refused: ' + name)
    payload = path.read_bytes()
    if reference is not None and reference != {'file': Path(name).name, 'bytes': len(payload), 'sha256': sha(payload)}:
        raise ValueError('Sealed file reference differs: ' + name)
    return payload


def notebook(manifest_sha, preparation_sha, libraries):
    config = f'''
    SETUP = False
    GPU_PROOF = False
    TRAIN = False
    ARCHIVE = False
    FREE_T4_CONFIRMED = False
    PACKAGE_SOURCE = None
    APPROVED_TRAIN_MOUNT = None
    WORK_ROOT = None
    MANIFEST_SHA = {manifest_sha!r}
    PREPARATION_SHA = {preparation_sha!r}
    LIBRARIES = {libraries!r}
    GPU_PROOF_RECEIPT = None
    SETUP_READY = False
    '''
    setup = '''
    if SETUP:
        import os, sys, json, hashlib, zipfile, importlib.metadata, importlib.util
        from pathlib import Path
        if None in (PACKAGE_SOURCE, APPROVED_TRAIN_MOUNT, WORK_ROOT):
            raise ValueError('Configure approved mount and separate fresh working paths first')
        if 'torch' in sys.modules:
            raise ValueError('Restart kernel before setup so CUDA settings precede Torch')
        os.environ['CUDA_VISIBLE_DEVICES'] = '0'
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        if {n: importlib.metadata.version(n).split('+')[0] for n in LIBRARIES} != LIBRARIES:
            raise ValueError('Exact prepared package versions required; no automatic install')
        work = Path(WORK_ROOT).resolve()
        mount = Path(APPROVED_TRAIN_MOUNT).resolve()
        if work.is_relative_to(mount) or mount.is_relative_to(work):
            raise ValueError('Separate working directory required')
        def verified_payloads(read_member, names, directories=None):
            manifest_bytes = read_member('package-manifest.json')
            if hashlib.sha256(manifest_bytes).hexdigest() != MANIFEST_SHA:
                raise ValueError('Pinned package manifest differs')
            manifest = json.loads(manifest_bytes)
            if len(names) != len(set(names)) or set(names) != set(manifest['members']) | {'package-manifest.json'}:
                raise ValueError('Package members differ')
            expected_directories = {str(p) for name in names for p in Path(name).parents if str(p) != '.'}
            if directories is not None and directories != expected_directories:
                raise ValueError('Package directories differ')
            payloads = {}
            for name, ref in manifest['members'].items():
                if name.startswith('/') or '\\\\' in name or ':' in name or any(p in ('', '.', '..') for p in name.split('/')):
                    raise ValueError('Unsafe package member')
                value = read_member(name)
                if len(value) != ref['bytes'] or hashlib.sha256(value).hexdigest() != ref['sha256']:
                    raise ValueError('Package member changed: ' + name)
                payloads[name] = value
            return manifest_bytes, manifest, payloads
        source = Path(PACKAGE_SOURCE)
        if any(p.is_symlink() for p in (source, *source.parents)):
            raise ValueError('Symlinked package source refused')
        if source.is_file():
            with zipfile.ZipFile(source) as archive:
                if any((item.external_attr >> 16) & 0o170000 == 0o120000 for item in archive.infolist()):
                    raise ValueError('Symlinked package member refused')
                manifest_bytes, manifest, payloads = verified_payloads(archive.read, archive.namelist())
        elif source.is_dir():
            entries = list(source.rglob('*'))
            if any(p.is_symlink() for p in entries):
                raise ValueError('Symlinked package member refused')
            names = [p.relative_to(source).as_posix() for p in entries if p.is_file()]
            directories = {str(p.relative_to(source)) for p in entries if p.is_dir()}
            manifest_bytes, manifest, payloads = verified_payloads(lambda name: (source / name).read_bytes(), names, directories)
        else:
            raise ValueError('Explicit package ZIP or extracted Dataset root required')
        work.mkdir(parents=True, exist_ok=False)
        package = work / 'package'
        for name, value in {**payloads, 'package-manifest.json': manifest_bytes}.items():
            target = package / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(value)
        def verify_package():
            if hashlib.sha256((package / 'package-manifest.json').read_bytes()).hexdigest() != MANIFEST_SHA:
                raise ValueError('Extracted manifest changed')
            for name, ref in manifest['members'].items():
                path = package / name
                if any(p.is_symlink() for p in (path, *path.parents)) or path.stat().st_size != ref['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest() != ref['sha256']:
                    raise ValueError('Extracted package changed: ' + name)
        spec = importlib.util.spec_from_file_location('subtype_cloud_adapter', package / 'subtype_cloud_adapter.py')
        adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(adapter)
        prep = package / 'preparation'
        plan = json.loads((prep / 'data-plan.json').read_text())
        bundle = work / 'approved-view'
        adapter.prepare_view(mount, bundle, plan['bundle_sha256'], plan['preprocessing_sha256'], plan['spec_sha256'])
        sys.path.insert(0, str(prep / 'sources'))
        import card_feedback_experiment as runtime
        import card_subtype_training as core
        import torch
        runtime.PreparedExperiment.read(prep, expected_sha256=PREPARATION_SHA)
        def preflight():
            if not SETUP_READY or not FREE_T4_CONFIRMED:
                raise ValueError('Setup and explicit free T4 confirmation required')
            verify_package()
            runtime.PreparedExperiment.read(prep, expected_sha256=PREPARATION_SHA)
            if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != 'Tesla T4':
                raise ValueError('Only free Tesla T4 GPU0 is authorized')
            torch.set_num_threads(2)
            torch.use_deterministic_algorithms(True)
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        def invoke(output, seconds, updates=None, resume=False):
            import subprocess, signal
            if (output / 'STOP').exists():
                raise ValueError('STOP exists; operator action required')
            command = [sys.executable, str(prep / 'sources/train_card_feedback.py'), '--arm',
                       '--preparation', str(prep), '--expected-preparation-sha256', PREPARATION_SHA,
                       '--bundle', str(bundle), '--output', str(output), '--candidate', 'all_rows_control',
                       '--device', 'cuda:0', '--free-t4', '--seconds', str(seconds), '--threads', '2',
                       '--stop-file', str(output / 'STOP')]
            if updates is not None:
                command += ['--updates', str(updates)]
            if resume:
                command += ['--resume']
            child = subprocess.Popen(command)
            try:
                code = child.wait()
            except KeyboardInterrupt:
                child.send_signal(signal.SIGINT)
                child.wait()
                raise
            if code:
                raise RuntimeError('Candidate CLI failed with code ' + str(code))
        SETUP_READY = True
    '''
    proof = '''
    if GPU_PROOF:
        preflight()
        GPU_PROOF_RECEIPT = None
        continuous, split = work / 'gpu-proof-continuous', work / 'gpu-proof-split'
        if continuous.exists() or split.exists() or (work / 'gpu-proof.json').exists():
            raise ValueError('GPU proof requires separate fresh output directories')
        invoke(continuous, 180, updates=4)
        invoke(split, 180, updates=2)
        invoke(split, 180, updates=2, resume=True)
        def checkpoint(directory):
            pointer = core.read_json(directory / 'latest.json')
            state = torch.load(runtime.checked_file(directory, pointer), map_location='cpu', weights_only=True)
            if state['version'] != runtime.CHECKPOINT_VERSION or state['contract']['preparation_sha256'] != PREPARATION_SHA or state['contract']['candidate'] != 'all_rows_control':
                raise ValueError('Unexpected proof checkpoint')
            if state['cursor']['steps'] != 4 or len(state['progress']['losses']) != 4:
                raise ValueError('GPU proof did not complete exactly four updates')
            core.ensure_finite((state['model'], state['optimizer']))
            if core.state_fingerprint(state['model']) != state['model_fingerprint']:
                raise ValueError('Proof model fingerprint differs')
            return pointer, state
        left_pointer, left = checkpoint(continuous)
        right_pointer, right = checkpoint(split)
        for field in ('contract', 'model', 'optimizer', 'rng', 'cursor', 'phase', 'progress', 'scheduler'):
            core.assert_same(left[field], right[field])
        proof = {'passed': True, 'manifest_sha256': MANIFEST_SHA, 'preparation_sha256': PREPARATION_SHA,
                 'candidate': 'all_rows_control', 'updates': 4, 'continuous': left_pointer,
                 'split': right_pointer, 'environment': left['contract']['environment']}
        proof_path = work / 'gpu-proof.json'
        proof_path.write_text(json.dumps(proof, sort_keys=True) + '\\n')
        GPU_PROOF_RECEIPT = hashlib.sha256(proof_path.read_bytes()).hexdigest()
    '''
    training = '''
    if TRAIN:
        preflight()
        proof_bytes = (work / 'gpu-proof.json').read_bytes()
        proof = json.loads(proof_bytes)
        if GPU_PROOF_RECEIPT is None or hashlib.sha256(proof_bytes).hexdigest() != GPU_PROOF_RECEIPT:
            raise ValueError('Successful GPU proof in this session required')
        if not proof['passed'] or proof['manifest_sha256'] != MANIFEST_SHA or proof['preparation_sha256'] != PREPARATION_SHA or proof['candidate'] != 'all_rows_control' or proof['updates'] != 4:
            raise ValueError('GPU proof does not match sealed package and candidate')
        core.assert_same(proof['environment'], runtime.runtime_environment('cuda:0', 2))
        selected_output = work / 'all_rows_control'
        if selected_output.exists():
            raise ValueError('Training requires a fresh output directory; no automatic resume')
        invoke(selected_output, 1200)
    '''
    archive = '''
    if ARCHIVE:
        verify_package()
        selected_output = work / 'all_rows_control'
        if not (selected_output / 'latest.json').is_file() or (selected_output / 'writer.lock').exists():
            raise ValueError('A stopped selected candidate run is required')
        members = {}
        def collect(reference):
            path = runtime.checked_file(selected_output, reference)
            if path.name in members:
                return
            members[path.name] = path
            if path.suffix == '.pt':
                state = torch.load(path, map_location='cpu', weights_only=True)
                if state['contract']['candidate'] != 'all_rows_control' or state['contract']['preparation_sha256'] != PREPARATION_SHA:
                    raise ValueError('Unexpected result candidate')
                for entry in state['progress']['history']:
                    collect(entry['manifest'])
                    collect(entry['pending'])
            if path.suffix == '.json':
                evaluation = json.loads(path.read_text())
                if evaluation['version'] != 'card-feedback-development-v1':
                    raise ValueError('Unexpected result manifest')
                collect(evaluation['scores'])
                collect(evaluation['pending_checkpoint'])
        for path in selected_output.iterdir():
            if path.name == 'latest.json' or (path.name.startswith('segment-') and path.suffix == '.json'):
                if path.is_symlink():
                    raise ValueError('Symlink refused')
                members[path.name] = path
                record = json.loads(path.read_text())
                collect(record if path.name == 'latest.json' else record['checkpoint'])
        with zipfile.ZipFile(work / 'all_rows_control-results.zip', 'x', zipfile.ZIP_DEFLATED) as result:
            for name, path in sorted(members.items()):
                if path.suffix not in ('.json', '.pt', '.npz'):
                    raise ValueError('Unexpected result artifact')
                result.write(path, name)
    '''
    cells = [{'cell_type': 'markdown', 'metadata': {}, 'source': ['Disarmed C5 control candidate. PACKAGE_SOURCE is the exact package ZIP or extracted package Dataset root containing package-manifest.json. Existing approved train Dataset only. Configure paths and arm each gate separately after operator approval. GPU proof performs real financial-row optimizer updates. STOP is output/STOP. Interrupt forwards SIGINT to the child. No scheduled retries.\n']}]
    for source in (config, setup, proof, training, archive):
        cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                      'source': textwrap.dedent(source).strip().splitlines(keepends=True)})
    return {'nbformat': 4, 'nbformat_minor': 5, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}}, 'cells': cells}


def build(preparation, expected_preparation_sha256, adapter, output_dir):
    root, adapter, output = Path(preparation), Path(adapter), Path(output_dir)
    if output.exists():
        raise FileExistsError('Output directory must be new')
    seal_bytes = checked(root, 'seal.json')
    seal = json.loads(seal_bytes)
    if seal['version'] != VERSION or seal['contract']['file'] != 'preparation.json' or seal['contract']['sha256'] != expected_preparation_sha256:
        raise ValueError('Expected preparation seal differs')
    contract_bytes = checked(root, 'preparation.json', seal['contract'])
    contract = json.loads(contract_bytes)
    if contract['version'] != VERSION or contract['mode'] != 'financial' or contract['candidates'] != CANDIDATES:
        raise ValueError('Frozen financial experiment required')
    if set(contract['files']) != set(FILES) or set(contract['sources']) != set(SOURCES):
        raise ValueError('Unexpected preparation file/source list')
    members = {'preparation/seal.json': seal_bytes, 'preparation/preparation.json': contract_bytes}
    for prefix, names, references in (('', FILES, contract['files']), ('sources/', SOURCES, contract['sources'])):
        for name in names:
            members['preparation/' + prefix + name] = checked(root, prefix + name, references[name])
    adapter_bytes = checked(adapter.parent, adapter.name)
    if sha(adapter_bytes) != ADAPTER_SHA:
        raise ValueError('Unchanged approved adapter required')
    members['subtype_cloud_adapter.py'] = adapter_bytes
    manifest = {'version': 'card-feedback-cloud-package-v1', 'preparation_sha256': expected_preparation_sha256,
                'approved_dataset': 'sugowslt/fraud-lab-card-calendar-train-v1',
                'contents': {'raw_row_arrays': False, 'original_identifiers': False,
                             'normal_strata_array': True, 'preprocessing_and_feature_bins': True,
                             'fresh_untrained_initialization': True, 'inherited_trained_weights': False},
                'members': {n: {'bytes': len(b), 'sha256': sha(b)} for n, b in sorted(members.items())}}
    manifest_bytes = canonical(manifest)
    members['package-manifest.json'] = manifest_bytes
    notebook_bytes = canonical(notebook(sha(manifest_bytes), expected_preparation_sha256, contract['libraries']))
    output.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(output / ZIP_NAME, 'x', zipfile.ZIP_DEFLATED) as archive:
        for name, value in sorted(members.items()):
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, value)
    (output / NOTEBOOK_NAME).write_bytes(notebook_bytes)
    receipt = {'manifest_sha256': sha(manifest_bytes), 'files': {n: {'bytes': (output / n).stat().st_size,
               'sha256': sha((output / n).read_bytes())} for n in (ZIP_NAME, NOTEBOOK_NAME)}}
    (output / 'receipt.json').write_bytes(canonical(receipt))
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preparation', type=Path, required=True)
    parser.add_argument('--expected-preparation-sha256', required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(build(args.preparation, args.expected_preparation_sha256, args.adapter, args.output_dir), sort_keys=True))


if __name__ == '__main__':
    main()
