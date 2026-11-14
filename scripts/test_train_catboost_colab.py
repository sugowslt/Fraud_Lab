import json
from pathlib import Path
import tempfile
import unittest
import zipfile
import numpy as np
from train_catboost_colab import archive_result, categorical_bytes, freeze_contract, pool
from colab_data_bundle import safe_name


class CatBoostContractTests(unittest.TestCase):
    def test_unknown_missing_and_known_remain_distinct_categorical_tokens(self):
        result = categorical_bytes(np.array([[0,1],[1,2],[2,0]],dtype=np.uint32),[3,3])
        self.assertEqual(result.tolist(), [[b'0',b'1'],[b'1',b'2'],[b'2',b'0']])
        self.assertEqual(result.dtype, object)

    def test_invalid_category_inputs_are_rejected(self):
        for codes in (np.array([[-1]]),np.array([[3]]),np.array([[1.5]]),np.array([1])):
            with self.subTest(codes=codes), self.assertRaises(ValueError):
                categorical_bytes(codes,[3])

    def test_resume_cannot_change_inputs_or_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'contract.json'
            original = {'bundle':'a','params':{'depth':6}}
            freeze_contract(path,original)
            freeze_contract(path,original)
            with self.assertRaises(ValueError):
                freeze_contract(path,{'bundle':'b','params':{'depth':6}})
            with self.assertRaises(ValueError):
                freeze_contract(path,{'bundle':'a','params':{'depth':8}})
            self.assertEqual(json.loads(path.read_text()),original)

    def test_selection_refuses_calibration_and_evaluation_before_import(self):
        for split in ('calibration','evaluation'):
            with self.assertRaises(ValueError):
                pool(None,split)

    def test_tar_names_cannot_escape_destination(self):
        for name in ('../outside','/outside','a/../b','a\\b','C:/x','a//b'):
            with self.subTest(name=name),self.assertRaises(ValueError):
                safe_name(name)

    def test_repeated_archive_creation_does_not_hash_its_own_manifest(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'candidate'
            root.mkdir()
            (root/'snapshot.bin').write_bytes(b'synthetic-checkpoint-fixture')
            for _ in range(2):
                result=archive_result(root)
                with zipfile.ZipFile(result['path']) as archive:
                    manifest=json.loads(archive.read('archive-manifest.json'))['files']
                    self.assertNotIn('archive-manifest.json',manifest)
                    self.assertEqual(set(archive.namelist()),{'archive-manifest.json',*manifest})
                    for name,expected in manifest.items():
                        self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(),expected['sha256'])


if __name__ == '__main__':
    unittest.main()
