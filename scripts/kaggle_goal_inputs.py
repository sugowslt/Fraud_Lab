"""Prepare and verify private fit/development inputs without training or network."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
from colab_data_bundle import safe_name, sha

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    'card': ('3236f9bf371a2655840974998c49aecf30b39d25c36b784bdfaabb8b8e342891',
             'card-checkpoint-6ec88449.zip', '00eb163e01214ad9214978937f2a1052c19dc05cc5ae674df5b356be8f41d86a'),
    'bank': ('9318ce1fe7b26f149540aae1762d9e15f70510550e4b627d2c9b9b1d9c860e42',
             'bank-restored-20261016-checkpoint-e43ba886.zip', 'f58b8e6c8f50ba938f3d3186e047973b247dfa70588f8426e8ad2f39e97a5876'),
}
VERSION = 'fraud-kaggle-goal-inputs-v1'


def allowed(name):
    safe_name(name)
    if name == 'experiment-plan.json':
        return True
    parts = name.split('/')
    return (len(parts) == 2 and parts[0] == 'bundle' and parts[1] in ('bundle.json', 'preprocessing.json')
            or len(parts) == 3 and parts[:2] == ['prior', 'reference'] and parts[2] in ('training-report.json', 'model_spec.json')
            or len(parts) == 3 and parts[0] == 'bundle' and parts[1] in ('fit', 'development')
            and parts[2] in ('x_num.bin', 'x_cat.bin', 'y.bin', 'subtype.bin', 'tick.bin'))


def verified_source(source, domain, checkpoint):
    contract = json.loads(source.read('bundle.json'))
    report = checkpoint.read('training-report.json')
    prior = json.loads(report)['contract']
    if (contract['domain'] != domain or json.loads(checkpoint.read('bundle.json')) != contract
            or hashlib.sha256(checkpoint.read('bundle.json')).hexdigest() != prior['bundle_sha256']
            or source.read('preprocessing.json') != checkpoint.read('preprocessing.json')
            or hashlib.sha256(source.read('preprocessing.json')).hexdigest() != prior['preprocessing_sha256']):
        raise ValueError('C3 representation and input identities differ')
    return contract, report


def build_domain(destination, domain, source_path, expected_source, checkpoint_path, expected_checkpoint, plan):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError('Preserve existing training package')
    if sha(source_path) != expected_source or sha(checkpoint_path) != expected_checkpoint:
        raise ValueError('Registered input or C3 archive changed')
    members = {}
    with zipfile.ZipFile(source_path) as source, zipfile.ZipFile(checkpoint_path) as checkpoint:
        contract, report = verified_source(source, domain, checkpoint)
        if any(contract['splits'][s]['rows'] <= 0 for s in ('fit', 'development')):
            raise ValueError('Full nonempty fit/development populations required')
        if contract['splits']['fit']['rows'] != json.loads(plan)['domains'][domain]['fit_rows']:
            raise ValueError('Frozen fit population differs')
        destination.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(destination, 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as target:
            def add(name, data):
                if not allowed(name):
                    raise ValueError('Unregistered training member')
                target.writestr(name, data)
                members[name] = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
            for n in ('bundle.json', 'preprocessing.json'):
                add('bundle/'+n, checkpoint.read(n))
            add('prior/reference/training-report.json', report)
            add('prior/reference/model_spec.json', checkpoint.read('model_spec.json'))
            add('experiment-plan.json', plan)
            for split in ('fit', 'development'):
                for item in contract['splits'][split]['files'].values():
                    original = split+'/'+item['file']; name = 'bundle/'+original
                    if not allowed(name) or source.getinfo(original).file_size != item['bytes']:
                        raise ValueError('Unexpected input member')
                    digest = hashlib.sha256(); size = 0
                    with source.open(original) as src, target.open(name, 'w', force_zip64=True) as dst:
                        while chunk := src.read(2**20):
                            digest.update(chunk);size += len(chunk);dst.write(chunk)
                    if size != item['bytes'] or digest.hexdigest() != item['sha256']:
                        raise ValueError('Fit/development payload changed')
                    members[name] = {'bytes': size, 'sha256': digest.hexdigest()}
            manifest = {'version': VERSION, 'domain': domain, 'files': members,
                        'included_row_arrays': ['fit', 'development'], 'all_fit_rows_preserved': True,
                        'split_rows': {s: contract['splits'][s]['rows'] for s in ('fit', 'development')},
                        'original_contract_metadata_preserved': True,
                        'metadata_note': 'Original bundle identity retains schema, split statistics and parity probes, including holdout probes. Holdout row arrays are absent and not used by the trainer.',
                        'model_weights_included': False, 'public_redistribution_authorized': False,
                        'original_source_sha256': expected_source, 'original_C3_archive_sha256': expected_checkpoint}
            raw = (json.dumps(manifest, sort_keys=True, indent=2)+'\n').encode()
            target.writestr('goal-input-manifest.json', raw)
    return {'file': str(destination), 'bytes': destination.stat().st_size, 'sha256': sha(destination),
            'manifest_sha256': hashlib.sha256(raw).hexdigest(), 'domain': domain,
            'split_rows': manifest['split_rows'], 'uncompressed_bytes': sum(i['bytes'] for i in members.values()),
            'row_arrays': ['fit', 'development'], 'holdout_metadata_probes_present': True,
            'model_weights_included': False}


def verify_mount(source, manifest_sha256, domain):
    """Verify the immutable Kaggle mount without copying financial rows to output."""
    source = Path(source)
    raw = (source/'goal-input-manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest_sha256:
        raise ValueError('Training manifest differs')
    manifest = json.loads(raw)
    if manifest['version'] != VERSION or manifest['domain'] != domain or manifest['included_row_arrays'] != ['fit', 'development']:
        raise ValueError('Training scope differs')
    expected = manifest['files']
    required = {'bundle/bundle.json', 'bundle/preprocessing.json', 'experiment-plan.json',
                'prior/reference/model_spec.json', 'prior/reference/training-report.json'}
    for split in ('fit', 'development'):
        required.update('bundle/'+split+'/'+n+'.bin' for n in ('x_num', 'x_cat', 'y', 'subtype', 'tick'))
    actual = {p.relative_to(source).as_posix() for p in source.rglob('*') if p.is_file()}
    if set(expected) != required or actual != required | {'goal-input-manifest.json'}:
        raise ValueError('Missing or unexpected input members')
    if any(p.is_symlink() for p in source.rglob('*')):
        raise ValueError('Symlink input unsupported')
    for name, item in expected.items():
        if not allowed(name) or (source/name).stat().st_size != item['bytes'] or sha(source/name) != item['sha256']:
            raise ValueError('Input member hash/size differs')
    return source, manifest


def stage(source, manifest_sha256, destination, domain):
    """Optional local staging; notebook training reads the verified mount directly."""
    destination=Path(destination)
    if destination.exists():
        raise FileExistsError('Use a fresh input directory; preserve existing files')
    source,manifest=verify_mount(source,manifest_sha256,domain)
    expected=manifest['files']
    destination.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination.parent).free < sum(i['bytes'] for i in expected.values())+2*2**30:
        raise RuntimeError('Insufficient free storage')
    destination.mkdir()
    for name in expected:
        path = destination/name;path.parent.mkdir(parents=True, exist_ok=True)
        with (source/name).open('rb') as src, path.open('xb') as dst:
            shutil.copyfileobj(src, dst, length=2**20)
        if sha(path) != expected[name]['sha256']:
            raise ValueError('Copied member differs')
    return destination


def build(destination):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError('Use a new output directory')
    plan = (ROOT/'data/work-state/colab-c5-20261016/retraining-experiment-v1.json').read_bytes()
    result = {'version': VERSION, 'financial_fits': 0, 'uploaded': False, 'packages': {}}
    for domain, (data_sha, cp, cp_sha) in SOURCES.items():
        result['packages'][domain] = build_domain(destination/f'fraud-{domain}-goal-inputs-v1.zip', domain,
            ROOT/f'data/colab-upload-v2-20261015/fraud-{domain}-retained-v2.zip', data_sha,
            Path('C:/WorkSpace/Praud')/cp, cp_sha, plan)
    (destination/'training-inputs.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser();parser.add_argument('--output', type=Path, required=True)
    print(json.dumps(build(parser.parse_args().output), indent=2))
