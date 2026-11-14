"""Verify and preserve an actual Colab checkpoint download without loading pickle."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
from tabm_training_state import EpochCursor

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(archive_path, domain, output_root):
    archive_path, output_root = Path(archive_path), Path(output_root)
    digest = sha(archive_path)
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        names = {m.filename for m in members}
        if len(names) != len(members) or len(names) > 20 or sum(m.file_size for m in members) > 2*2**30:
            raise ValueError('Invalid checkpoint member count/size')
        for name in names:
            if '/' in name or '\\' in name or ':' in name or name in ('', '.', '..'):
                raise ValueError('Invalid checkpoint member path')
        report = json.loads(archive.read('training-report.json'))
        pointer = json.loads(archive.read('latest.json'))
        contract = report['contract']
        if (contract['version'] != 'fraud-tabm-training-v1' or contract['domain'] != domain
                or contract['variant'] != 'retained'):
            raise ValueError('Wrong model/input contract')
        if pointer != report['checkpoint'] or pointer['file'] not in names:
            raise ValueError('Report/pointer disagree')
        with archive.open(pointer['file']) as payload:
            if hashlib.file_digest(payload, 'sha256').hexdigest() != pointer['sha256']:
                raise ValueError('Checkpoint payload SHA-256 mismatch')
        if archive.getinfo(pointer['file']).file_size != pointer['bytes']:
            raise ValueError('Checkpoint payload size mismatch')
        for name, key in (('train_tabm_colab.py', 'trainer_sha256'),
                          ('tabm_training_state.py', 'sampler_sha256')):
            expected = contract[key]
            if hashlib.sha256(archive.read(name)).hexdigest() != expected or sha(ROOT/'scripts'/name) != expected:
                raise ValueError('Checkpoint implementation differs from current source')
        if hashlib.sha256(archive.read('preprocessing.json')).hexdigest() != contract['preprocessing_sha256']:
            raise ValueError('Preprocessing SHA-256 mismatch')
        if hashlib.sha256(archive.read('bundle.json')).hexdigest() != contract['bundle_sha256']:
            raise ValueError('Bundle contract SHA-256 mismatch')
        cursor = EpochCursor(**report['cursor'])
        expected_rows = {'card': 1359347, 'bank': 2679830}[domain]
        if cursor.rows != expected_rows or report['fit_rows'] != expected_rows:
            raise ValueError('Unexpected training population')
        if cursor.batch_size != contract['config']['batch_size']:
            raise ValueError('Sampler batch size mismatch')
        audit = report['progress']['resume_audit']
        if not audit or not audit['passed'] or audit['next_update_loss_abs_difference'] > 1e-6:
            raise ValueError('Actual-data resume audit did not pass')
        if report['calibration_or_evaluation_used_for_training_selection'] or report['paid_services_used']:
            raise ValueError('Training boundary violated')
        target = output_root/f'{domain}-{digest[:16]}'
        if target.exists():
            raise FileExistsError('A preserved download already exists; do not overwrite')
        target.mkdir(parents=True)
        for member in members:
            with archive.open(member) as source, (target/member.filename).open('xb') as destination:
                shutil.copyfileobj(source, destination, length=2**20)
    copy = target/archive_path.name
    shutil.copyfile(archive_path, copy)
    if sha(copy) != digest:
        raise ValueError('Local archive preservation SHA-256 mismatch')
    result = {'status': 'locally_verified_and_preserved', 'domain': domain,
              'training_status': report['status'], 'completed_epochs': cursor.epoch,
              'next_epoch_row_offset': cursor.offset, 'optimizer_steps': cursor.steps,
              'processed_fit_rows': cursor.processed_rows, 'unique_fit_rows': report['unique_fit_rows_used'],
              'best_epoch': report['progress']['best_epoch'],
              'best_development_average_precision': report['progress']['best_average_precision'],
              'actual_resume_audit_passed': audit['passed'], 'archive_sha256': digest,
              'archive_bytes': copy.stat().st_size, 'preserved_directory': str(target),
              'torch_payload_loaded_locally': False, 'colab_reupload_test_passed': False,
              'final_evaluation_or_deployment_claim': False}
    (target/'local-verification.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--domain', required=True, choices=['card', 'bank'])
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive, args.domain, args.output), ensure_ascii=False, indent=2))
