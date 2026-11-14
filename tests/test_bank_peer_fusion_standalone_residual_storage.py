from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_bank_peer_fusion_standalone_residual_storage as repair


class ResidualStorageTests(unittest.TestCase):
    def test_injected_writer_is_exact_scoped_and_original_module_is_restored(self):
        original_presence = hasattr(repair.audit.raw.paired.legacy, 'save_npz')
        original_value = getattr(repair.audit.raw.paired.legacy, 'save_npz', None)
        frozen_code_sha = repair.v3.old.digest(repair.audit.__file__)
        with tempfile.TemporaryDirectory(dir=repair.v3.ROOT / 'data/work-state') as folder:
            output = Path(folder) / 'fixture.npz'
            values = {'ids': np.arange(3, dtype=np.int64), 'scores': np.array([.1, .2, .3], np.float32)}
            def audit_call():
                self.assertIs(repair.audit.raw.paired.legacy.save_npz, repair.storage.save_npz)
                repair.audit.raw.paired.legacy.save_npz(output, values)
            with patch.object(repair.audit.candidate.baseline.experiment, 'stopped', return_value=False), \
                 patch.object(repair, 'expected', return_value={'fixture': True}), \
                 patch.object(repair, 'PROTOCOL', Path(folder) / 'protocol.json'), \
                 patch.object(repair.audit, 'run', side_effect=audit_call) as called:
                repair.run()
                called.assert_called_once()
            with np.load(output, allow_pickle=False) as stored:
                self.assertEqual(set(stored.files), set(values))
                for key, value in values.items():
                    self.assertTrue(np.array_equal(stored[key], value))
                    self.assertEqual(stored[key].dtype, value.dtype)
            self.assertFalse(output.with_name('fixture.tmp.npz').exists())
            before = repair.v3.old.digest(output)
            with self.assertRaises(ValueError):
                repair.storage.save_npz(output, values)
            self.assertEqual(before, repair.v3.old.digest(output))
        self.assertEqual(hasattr(repair.audit.raw.paired.legacy, 'save_npz'), original_presence)
        self.assertIs(getattr(repair.audit.raw.paired.legacy, 'save_npz', None), original_value)
        self.assertEqual(frozen_code_sha, repair.v3.old.digest(repair.audit.__file__))

    def test_scoped_writer_is_restored_if_audit_raises_and_stop_does_no_work(self):
        original_presence = hasattr(repair.audit.raw.paired.legacy, 'save_npz')
        original_value = getattr(repair.audit.raw.paired.legacy, 'save_npz', None)
        with tempfile.TemporaryDirectory(dir=repair.v3.ROOT / 'data/work-state') as folder:
            with patch.object(repair.audit.candidate.baseline.experiment, 'stopped', return_value=False), \
                 patch.object(repair, 'expected', return_value={'fixture': True}), \
                 patch.object(repair, 'PROTOCOL', Path(folder) / 'protocol.json'), \
                 patch.object(repair.audit, 'run', side_effect=ValueError('Fixture: controlled failure')):
                with self.assertRaises(ValueError):
                    repair.run()
        self.assertEqual(hasattr(repair.audit.raw.paired.legacy, 'save_npz'), original_presence)
        self.assertIs(getattr(repair.audit.raw.paired.legacy, 'save_npz', None), original_value)
        with patch.object(repair.audit.candidate.baseline.experiment, 'stopped', return_value=True), \
             patch.object(repair, 'expected', side_effect=AssertionError('No work after STOP')):
            repair.run()


if __name__ == '__main__':
    unittest.main()
