"""Rerun the immutable verifier; normalize only its final JSON scalar, without refit."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from threadpoolctl import threadpool_limits
import verify_bank_peer_fusion_context_sampling_residual as original

v3, audit = original.v3, original.audit
PROTOCOL = v3.ROOT / 'reports/bank_peer_fusion_context_sampling_residual_json_protocol.json'
OUTPUT = v3.ROOT / 'reports/bank_peer_fusion_context_sampling_residual_json_verification.json'
ARCHIVE = v3.ROOT / 'data/work-state/stage27-context-sampling-residual-verification-v1-20261009/manifest.json'
TEST = v3.ROOT / 'tests/test_bank_peer_fusion_context_sampling_residual_json.py'


def normalize(value):
    if value.get('stage') != 'sampling_residual_native_prefix_raw_bound_verified':
        raise ValueError('Only the immutable verifier final-output object may be normalized')
    result = dict(value)
    number = result['maximum_manual_native_context_gap']
    if not isinstance(number, (float, np.floating)) or not np.isfinite(number) or number < 0 or number > 1e-5:
        raise ValueError('The unchanged verified finite context-gap bound is required')
    result['maximum_manual_native_context_gap'] = float(number)
    if result != value:
        raise ValueError('Numeric value changed during JSON normalization')
    return result


def expected():
    plan = audit.protocol.specification()
    audit.verify_completed(v3.read(audit.REPORT))
    for item in v3.read(ARCHIVE):
        if (v3.old.digest(v3.ROOT / item['archive_path']) != item['sha256']
                or v3.old.digest(v3.ROOT / item['path']) != item['sha256']):
            raise ValueError('Frozen failed verifier/code/audit evidence changed')
    return {'id': 'sampling-residual-json-scalar-only-repair-20261009-v1',
        'original_protocol_sha256': v3.old.digest(audit.protocol.OUTPUT),
        'original_audit_sha256': v3.old.digest(audit.REPORT), 'case_arrays_sha256': v3.old.digest(audit.ARRAYS),
        'original_verifier_code_sha256': v3.old.digest(original.__file__),
        'archive_sha256': v3.old.digest(ARCHIVE), 'repair_code_sha256': v3.old.digest(__file__),
        'test_sha256': v3.old.digest(TEST), 'new_models_fit': 0,
        'only_output_type_change': 'Final maximum_manual_native_context_gap numpy.float32 to equal Python float',
        'all_original_assertions_and_tolerances_preserved': True, 'original_declaration': plan}


def main(freeze=False):
    if audit.candidate.baseline.experiment.stopped():
        return
    plan = expected()
    if freeze:
        if PROTOCOL.exists():
            if v3.read(PROTOCOL) != plan:
                raise ValueError('Preserve JSON repair declaration')
        else:
            v3.old.write_json(PROTOCOL, plan)
        print(json.dumps({'repair_protocol_sha256': v3.old.digest(PROTOCOL), 'new_models_fit': 0})); return
    if not PROTOCOL.exists() or v3.read(PROTOCOL) != plan:
        raise ValueError('Exact predeclared JSON-only repair required')
    write = v3.old.write_json
    def checked_write(path, value):
        if Path(path) != original.OUTPUT:
            raise ValueError('Verifier repair may only write its final verification output')
        write(path, normalize(value))
    def dumps(value, *args, **kwargs):
        return json.dumps(normalize(value), *args, **kwargs)
    with patch.object(v3.old, 'write_json', side_effect=checked_write), \
         patch.object(original, 'json', SimpleNamespace(loads=json.loads, dumps=dumps)):
        original.main()
    verified = v3.read(original.OUTPUT)
    result = {'stage': 'immutable_sampling_verifier_json_output_repaired', 'new_models_fit': 0,
        'repair_protocol_sha256': v3.old.digest(PROTOCOL), 'repair_code_sha256': v3.old.digest(__file__),
        'original_verification_sha256': v3.old.digest(original.OUTPUT),
        'original_audit_and_case_arrays_unchanged': True, 'original_assertions_and_tolerances_unchanged': True,
        'verified': verified, 'runtime_model_changed': False, 'operational_release_ready': False}
    if OUTPUT.exists():
        if v3.read(OUTPUT) != result:
            raise ValueError('Preserve repaired verification result')
    else:
        write(OUTPUT, result)
    print(json.dumps({'stage': result['stage'], 'original_assertions_preserved': True, 'new_models_fit': 0}))


if __name__ == '__main__':
    import sys
    with threadpool_limits(limits=8):
        main(freeze='--freeze' in sys.argv)
