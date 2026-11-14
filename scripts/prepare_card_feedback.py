"""Prepare a sealed local experiment and an explicitly disarmed portable notebook."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import zipfile

from card_feedback_experiment import PreparedExperiment
from card_subtype_training import sha

SPEC_ARCHIVE_SHA256 = '49d5adcbe1e03db4843fc753384f80abd9f4a171e59f1ca7f5f22dac9ff1a270'


def write_notebook(prepared):
    code = '''RUN = False
PREPARATION = None  # Portable directory containing seal.json and sources/.
BUNDLE = None  # Existing approved full fit/development bundle directory.
OUTPUT = None  # Persistent writable directory for exactly one candidate.
CANDIDATE = None  # all_rows_control, normal10_to_abnormal1, or normal5_to_abnormal1.
FREE_T4_CONFIRMED = False
RESUME = False
EXPECTED_PREPARATION_SHA256 = %r

if RUN:
    if not all((PREPARATION, BUNDLE, OUTPUT, CANDIDATE, FREE_T4_CONFIRMED)):
        raise RuntimeError("Configure approved portable paths and confirm free Tesla T4 GPU0 first")
    import os
    import subprocess
    import sys
    from pathlib import Path
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    command = [sys.executable, str(Path(PREPARATION) / "sources/train_card_feedback.py"),
               "--preparation", PREPARATION, "--bundle", BUNDLE, "--output", OUTPUT,
               "--candidate", CANDIDATE, "--expected-preparation-sha256", EXPECTED_PREPARATION_SHA256,
               "--arm", "--free-t4", "--device", "cuda:0", "--seconds", "1200"]
    if RESUME:
        command.append("--resume")
    subprocess.run(command, check=True)
else:
    print("DISARMED. No data loading, model fitting, or cloud action.")
''' % prepared.contract_sha256
    notebook = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': {}, 'cells': [
        {'cell_type': 'markdown', 'id': 'requirements', 'metadata': {}, 'source': [
            'Local preparation only. This notebook does not install, mount, log in, or transfer data.\n',
            'Use the sealed source directory and approved fit/development bundle.\n',
            'Install the exact libraries separately in an approved environment before arming.\n',
            'Run one explicitly selected candidate segment. No automatic continuation or paid fallback.\n',
            json.dumps(prepared.contract['libraries'], sort_keys=True)]},
        {'cell_type': 'code', 'id': 'disarmed-runtime', 'metadata': {},
         'execution_count': None, 'outputs': [], 'source': code.splitlines(keepends=True)}]}
    path = prepared.root / 'feedback-disarmed.ipynb'
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-plan', type=Path, required=True)
    parser.add_argument('--feedback-plan', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    spec = parser.add_mutually_exclusive_group(required=True)
    spec.add_argument('--spec', type=Path)
    spec.add_argument('--spec-archive', type=Path)
    parser.add_argument('--synthetic', action='store_true')
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--evaluation-interval', type=int, default=1000)
    args = parser.parse_args(argv)
    temporary_spec = (tempfile.TemporaryDirectory(prefix='card-feedback-spec-', dir=args.output.parent)
                      if args.spec_archive else nullcontext(None))
    with temporary_spec as temporary:
        spec_path = args.spec
        if args.spec_archive:
            if sha(args.spec_archive) != SPEC_ARCHIVE_SHA256:
                raise ValueError('Only the verified immutable model specification archive is accepted')
            with zipfile.ZipFile(args.spec_archive) as archive:
                if archive.namelist().count('model_spec.json') != 1:
                    raise ValueError('Exactly one model_spec.json archive member required')
                member = archive.getinfo('model_spec.json')
                if member.file_size > 10_000_000:
                    raise ValueError('Unexpected model specification size')
                spec_path = Path(temporary) / 'model_spec.json'
                spec_path.write_bytes(archive.read(member))
        prepared = PreparedExperiment.prepare(args.data_plan, args.feedback_plan, args.bundle, spec_path,
            args.output, synthetic=args.synthetic, batch_size=args.batch_size,
            evaluation_interval=args.evaluation_interval)
        notebook = write_notebook(prepared)
    print(json.dumps({'preparation': str(prepared.root), 'sha256': prepared.contract_sha256,
                      'notebook': str(notebook), 'armed': False, 'optimizer_updates': 0}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
