"""Supply only the missing NPZ writer; frozen audit/code/contract stay unchanged."""
import json
from unittest.mock import patch
from threadpoolctl import threadpool_limits
import audit_bank_peer_fusion_standalone_residual as audit
import audit_bank_peer_fusion_calibrated as storage

v3 = audit.v3
ARCHIVE = v3.ROOT / 'data/work-state/stage27-standalone-residual-storage-v1-20261009/manifest.json'
PROTOCOL = v3.ROOT / 'reports/bank_peer_fusion_standalone_residual_storage_protocol.json'


def expected():
    audit.protocol.specification()
    manifest = v3.read(ARCHIVE)
    for item in manifest['files']:
        if v3.old.digest(v3.ROOT / item['source']) != item['sha256'] or v3.old.digest(v3.ROOT / item['archive']) != item['sha256']:
            raise ValueError('Frozen original audit/archive changed')
    original = v3.read(audit.protocol.PRIOR)
    name = 'scripts/audit_bank_peer_fusion_calibrated.py'
    if v3.old.digest(storage.__file__) != original['files_sha256'][name]:
        raise ValueError('Previously verified atomic nonpickle writer changed')
    return {'id': 'standalone-residual-missing-storage-binding-20261009-v1',
        'code_sha256': v3.old.digest(__file__), 'archive_sha256': v3.old.digest(ARCHIVE),
        'original_protocol_sha256': v3.old.digest(audit.protocol.OUTPUT),
        'storage_code_sha256': v3.old.digest(storage.__file__),
        'only_change': 'Temporarily supply legacy.save_npz with previously signed atomic NPZ writer',
        'original_audit_assertions_contract_metrics_unchanged': True, 'new_models_fit': 0}


def run():
    if audit.candidate.baseline.experiment.stopped():
        return
    plan = expected()
    if PROTOCOL.exists():
        if v3.read(PROTOCOL) != plan:
            raise ValueError('Preserve storage-only repair protocol')
    else:
        v3.old.write_json(PROTOCOL, plan)
    with patch.object(audit.raw.paired.legacy, 'save_npz', storage.save_npz, create=True):
        audit.run()


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
