"""Portable archive checks; these never load Torch or claim GPU resume parity."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import zipfile
from train_tabm_goal_colab import archive_checkpoint, restore_goal_archive, source_names


def write_json(path, data):
    Path(path).write_text(json.dumps(data), encoding='utf-8')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class GoalArchiveTests(unittest.TestCase):
    def fixture(self, root):
        out = root/'training';out.mkdir()
        for name in ['model_spec.json', 'bundle.json', 'preprocessing.json', 'training-report.json', 'experiment-plan.json', *source_names()]:
            (out/name).write_bytes(b'{}')
        payload = out/'checkpoint-test.pt';payload.write_bytes(b'synthetic placeholder, never torch.load')
        write_json(out/'latest.json', {'file': payload.name, 'bytes': payload.stat().st_size, 'sha256': digest(payload)})
        return out

    def test_roundtrip_preserves_every_file_and_refuses_overwrite(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp);out = self.fixture(root)
            report = archive_checkpoint(SimpleNamespace(atomic_json=write_json), out)
            restored = restore_goal_archive(report['path'], report['sha256'], root/'restored')
            for file in out.iterdir():
                self.assertEqual(file.read_bytes(), (restored/file.name).read_bytes())
            with self.assertRaises(FileExistsError):
                restore_goal_archive(report['path'], report['sha256'], restored)

    def test_incomplete_sources_rejected_without_creating_zip(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp);out = self.fixture(root);(out/source_names()[0]).unlink()
            with self.assertRaisesRegex(ValueError, 'Required recovery'):
                archive_checkpoint(SimpleNamespace(atomic_json=write_json), out)
            self.assertFalse(list(root.glob('*.zip')))

    def test_checkpoint_hash_mismatch_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp);out = self.fixture(root);(out/'checkpoint-test.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'pointer hash/size'):
                archive_checkpoint(SimpleNamespace(atomic_json=write_json), out)

    def test_wrong_archive_hash_rejected_before_creation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp);out = self.fixture(root);report = archive_checkpoint(SimpleNamespace(atomic_json=write_json), out)
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                restore_goal_archive(report['path'], '0'*64, root/'restored')
            self.assertFalse((root/'restored').exists())

    def test_changed_member_rejected_even_with_fresh_outer_hash(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp);out = self.fixture(root);report = archive_checkpoint(SimpleNamespace(atomic_json=write_json), out)
            changed = root/'modified.zip'
            with zipfile.ZipFile(report['path']) as src, zipfile.ZipFile(changed, 'x') as dst:
                for name in src.namelist():
                    dst.writestr(name, b'changed' if name == 'model_spec.json' else src.read(name))
            with self.assertRaisesRegex(ValueError, 'member hash/size'):
                restore_goal_archive(changed, digest(changed), root/'restored')
            self.assertFalse((root/'restored').exists())

    def test_traversal_member_rejected_before_extraction(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp);archive = root/'unsafe.zip'
            with zipfile.ZipFile(archive, 'x') as z:
                z.writestr('../outside.txt', 'synthetic fixture')
            with self.assertRaisesRegex(ValueError, 'Unsafe'):
                restore_goal_archive(archive, digest(archive), root/'restored')
            self.assertFalse((root/'outside.txt').exists())
            self.assertFalse((root/'restored').exists())


if __name__ == '__main__':
    unittest.main()
