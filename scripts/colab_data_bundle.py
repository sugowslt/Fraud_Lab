"""Package, validate and lazily read licensed local data; no network or training."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import zipfile

import numpy as np
from tabular_preprocessing import TabularPreprocessor

VERSION = 'fraud-colab-bundle-v1'
SPLITS = ('fit', 'development', 'calibration', 'evaluation')
ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def safe_name(name):
    path = PurePosixPath(name)
    if (not name or '\\' in name or ':' in name or '\x00' in name or path.is_absolute()
            or any(part in ('..', '.', '') for part in name.split('/')) or name.endswith('/')):
        raise ValueError('Unsafe package member name')
    return path


def build_bundle(export_path, domain, variant, output):
    export_path, output = Path(export_path), Path(output)
    manifest = json.loads((export_path/domain/'manifest.json').read_text(encoding='utf-8'))
    if manifest['status'] != 'complete' or manifest['financial_model_fits'] != 0:
        raise ValueError('A completed C2 export is required')
    info = manifest['variants'][variant]
    base = export_path/domain/variant
    pre = TabularPreprocessor.load(base/'preprocessing.json')
    files = {'preprocessing.json':base/'preprocessing.json'}
    if sha(files['preprocessing.json']) != info['preprocessing_sha256']:
        raise ValueError('Preprocessing changed after export')
    probes = {}
    for split in SPLITS:
        part = info['splits'][split]
        for key, item in part['files'].items():
            path = base/split/item['file']
            if path.stat().st_size != item['bytes'] or sha(path) != item['sha256']:
                raise ValueError('Export input integrity mismatch')
            files[f'{split}/{item["file"]}'] = path
        numbers = np.memmap(base/split/'x_num.bin', mode='r', dtype='<f4', shape=tuple(part['files']['x_num']['shape']))
        categories = np.memmap(base/split/'x_cat.bin', mode='r', dtype='<u4', shape=tuple(part['files']['x_cat']['shape']))
        indices = sorted({0, len(numbers)//2, len(numbers)-1})
        values, codes = pre.transform_encoded(numbers[indices], categories[indices])
        probes[split] = {'indices':indices, 'numerical':values.tolist(), 'categorical':codes.tolist()}
        del numbers, categories
    # Code is included for reuse; extraction never executes package contents.
    for name in ('tabular_preprocessing.py', 'transaction_history_features.py', 'colab_data_bundle.py'):
        files['runtime/'+name] = ROOT/'scripts'/name
    payload = {name:{'sha256':sha(path), 'bytes':path.stat().st_size} for name,path in files.items()}
    contract = {'version':VERSION, 'domain':domain, 'variant':variant, 'schema':manifest['schema'],
                'numerical_names':manifest['numerical_names'], 'categorical_names':manifest['categorical_names'],
                'numerical_width_with_masks':manifest['numerical_width_with_masks'],
                'splits':info['splits'], 'files':payload, 'parity_probes':probes,
                'source_fingerprints':manifest['sources'],
                'history_policy':manifest['history_policy'], 'duplicate_policy':manifest['duplicate_policy'],
                'static_attribute_contract':manifest['static_attribute_contract'],
                'evaluation_scope':'2024 retrospective; previously inspected; not an untouched prospective test',
                'public_redistribution_authorized':False, 'paid_services_authorized':False,
                'drive_mount_required':False, 'financial_model_fits':0}
    output.mkdir(parents=True, exist_ok=True)
    path = output/f'fraud-{domain}-{variant}-v2.zip'
    # Exclusive creation preserves existing packages, including partial attempts.
    with zipfile.ZipFile(path, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=3, allowZip64=True) as archive:
        archive.writestr('bundle.json', json.dumps(contract, ensure_ascii=False, indent=2))
        for name, source in files.items():
            archive.write(source, name)
    result = {'file':path.name, 'bytes':path.stat().st_size, 'sha256':sha(path),
              'uncompressed_payload_bytes':sum(item['bytes'] for item in payload.values()),
              'domain':domain, 'variant':variant, 'split_rows':{s:info['splits'][s]['rows'] for s in SPLITS}}
    write_json(path.with_suffix('.json'),result)
    return result


def extract_verified(archive_path, destination, expected_sha256=None):
    archive_path, destination = Path(archive_path), Path(destination)
    if expected_sha256 and sha(archive_path) != expected_sha256:
        raise ValueError('Archive SHA-256 mismatch')
    if destination.exists():
        raise FileExistsError('Use a new destination; existing files are never replaced')
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        if len(members) > 100 or len({m.filename for m in members}) != len(members):
            raise ValueError('Duplicate members or excessive member count')
        for item in members:
            safe_name(item.filename)
            if stat.S_ISLNK(item.external_attr >> 16) or item.flag_bits & 1 or item.file_size > 20*2**30:
                raise ValueError('Unsupported package member')
        if 'bundle.json' not in archive.namelist() or archive.getinfo('bundle.json').file_size > 2**20:
            raise ValueError('Missing or excessive bundle contract')
        contract = json.loads(archive.read('bundle.json'))
        if contract['version'] != VERSION:
            raise ValueError('Unsupported bundle version')
        if set(archive.namelist()) != {'bundle.json', *contract['files']}:
            raise ValueError('Members differ from the declared package')
        size = sum(item.file_size for item in members)
        if size > 20*2**30:
            raise ValueError('Package exceeds the local resource contract')
        destination.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(destination.parent).free < size+2*2**30:
            raise RuntimeError('Insufficient local space; paid storage is not used')
        destination.mkdir()
        for name, expected in contract['files'].items():
            safe_name(name)
            info = archive.getinfo(name)
            if expected['bytes'] != info.file_size:
                raise ValueError('Declared member size mismatch')
            target = destination.joinpath(*PurePosixPath(name).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with archive.open(name) as source, target.open('xb') as output:
                while chunk := source.read(2**20):
                    digest.update(chunk)
                    output.write(chunk)
            if digest.hexdigest() != expected['sha256']:
                raise ValueError('Extracted payload SHA-256 mismatch')
        write_json(destination/'bundle.json',contract)
    return DatasetBundle(destination).validate_parity()


class DatasetBundle:
    def __init__(self, root):
        self.root = Path(root)
        self.contract = json.loads((self.root/'bundle.json').read_text(encoding='utf-8'))
        if self.contract['version'] != VERSION:
            raise ValueError('Unsupported bundle version')
        self.pre = TabularPreprocessor.load(self.root/'preprocessing.json')
        if (self.pre.numerical_names != self.contract['numerical_names']
                or self.pre.categorical_names != self.contract['categorical_names']):
            raise ValueError('Feature order mismatch')

    def arrays(self, split):
        if split not in SPLITS:
            raise ValueError('Unknown split')
        result = {}
        for name, item in self.contract['splits'][split]['files'].items():
            safe_name(item['file'])
            path = self.root/split/item['file']
            if path.stat().st_size != item['bytes']:
                raise ValueError('Array size mismatch')
            result[name] = np.memmap(path, mode='r', dtype=item['dtype'], shape=tuple(item['shape']))
        return result

    def batch(self, split, indices):
        arrays = self.arrays(split)
        numbers, categories = self.pre.transform_encoded(arrays['x_num'][indices], arrays['x_cat'][indices])
        return numbers, categories, np.asarray(arrays['y'][indices])

    def validate_parity(self):
        checked = 0
        for split, probe in self.contract['parity_probes'].items():
            numbers, categories, labels = self.batch(split, probe['indices'])
            if not np.array_equal(numbers,np.asarray(probe['numerical'],dtype=np.float32)):
                raise ValueError('Numerical preprocessing differs from local export')
            if not np.array_equal(categories,np.asarray(probe['categorical'],dtype=np.int64)):
                raise ValueError('Categorical preprocessing differs from local export')
            checked += len(labels)
        return {'status':'validated', 'domain':self.contract['domain'], 'variant':self.contract['variant'],
                'parity_rows':checked, 'max_numerical_difference':0.,
                'split_rows':{s:self.contract['splits'][s]['rows'] for s in SPLITS},
                'financial_model_fits':0, 'drive_mounted':False}


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='action', required=True)
    package = sub.add_parser('package')
    package.add_argument('--export', dest='export_path', required=True, type=Path)
    package.add_argument('--domain', required=True, choices=['card','bank'])
    package.add_argument('--variant', default='retained', choices=['retained','merged'])
    package.add_argument('--output', required=True, type=Path)
    verify = sub.add_parser('verify')
    verify.add_argument('--archive', required=True, type=Path)
    verify.add_argument('--destination', required=True, type=Path)
    verify.add_argument('--sha256')
    args = parser.parse_args()
    if args.action=='package':
        print(json.dumps(build_bundle(args.export_path,args.domain,args.variant,args.output)))
    else:
        print(json.dumps(extract_verified(args.archive,args.destination,args.sha256)))
