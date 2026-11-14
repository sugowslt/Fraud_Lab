import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile
import numpy as np
from colab_data_bundle import DatasetBundle
from prepare_kaggle_setup import build, FILES
from smoke_tabm_goal_loop import fixture
import kaggle_setup_runtime


class KaggleSetupTests(unittest.TestCase):
    def test_bundle_contains_only_registered_sources_and_exact_hashes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp);receipt = build(root/'package', root/'setup.ipynb')
            archive = Path(receipt['archive'])
            self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), receipt['archive_sha256'])
            with zipfile.ZipFile(archive) as z:
                self.assertEqual(set(z.namelist()), {*FILES, 'package-manifest.json'})
                manifest = json.loads(z.read('package-manifest.json'))
                self.assertFalse(manifest['financial_data_included']);self.assertFalse(manifest['model_weights_included'])
                for name, item in manifest['files'].items():
                    self.assertTrue(name.endswith('.py'))
                    self.assertEqual(item['bytes'], len(z.read(name)))
                    self.assertEqual(item['sha256'], hashlib.sha256(z.read(name)).hexdigest())

    def test_existing_notebook_preserved_before_creating_package(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp);notebook = root/'mine.ipynb';notebook.write_text('preserve')
            with self.assertRaises(FileExistsError):
                build(root/'package', notebook)
            self.assertEqual(notebook.read_text(), 'preserve');self.assertFalse((root/'package').exists())

    def test_notebook_is_clean_and_compiles_without_outputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp);build(root/'package', root/'setup.ipynb')
            notebook = json.loads((root/'setup.ipynb').read_text(encoding='utf-8'))
            cells = [c for c in notebook['cells'] if c['cell_type'] == 'code']
            self.assertEqual(len(cells), 4)
            for c in cells:
                self.assertIsNone(c['execution_count']);self.assertEqual(c['outputs'], [])
                compile(''.join(c['source']), c['id'], 'exec')

    def test_synthetic_fixture_uses_fit_only_preprocessing_and_no_other_splits(self):
        for domain in ('card', 'bank'):
            with TemporaryDirectory() as tmp:
                root = Path(tmp);bundle, prior, plan = fixture(root, domain);b = DatasetBundle(bundle)
                self.assertEqual(set(b.contract['splits']), {'fit', 'development'})
                self.assertFalse((bundle/'calibration').exists());self.assertFalse((bundle/'evaluation').exists())
                self.assertEqual(b.pre.state['training_rows'], 107)
                for split, rows in [('fit', 107), ('development', 64)]:
                    a = b.arrays(split);num, cat = b.pre.transform_encoded(a['x_num'], a['x_cat'])
                    try:
                        self.assertEqual(num.shape, (rows, 4));self.assertEqual(cat.shape, (rows, 1))
                        self.assertEqual(set(np.unique(a['y'])), {0, 1})
                        for item in b.contract['splits'][split]['files'].values():
                            self.assertEqual(hashlib.sha256((bundle/split/item['file']).read_bytes()).hexdigest(), item['sha256'])
                    finally:
                        for array in a.values():
                            array._mmap.close()
                        a.clear()
                self.assertTrue(json.loads(plan.read_text())['synthetic_only'])

    def test_local_run_rejected_before_torch_import_or_training(self):
        if Path('/kaggle/working').exists():
            self.skipTest('This guard test requires a non-Kaggle machine')
        with self.assertRaisesRegex(RuntimeError, 'Kaggle'):
            kaggle_setup_runtime.run()

    def test_exact_existing_model_package_pins_retained(self):
        self.assertEqual(kaggle_setup_runtime.PINS, {'tabm': '0.0.3', 'rtdl-num-embeddings': '0.0.12', 'catboost': '1.2.10'})


if __name__ == '__main__':
    unittest.main()
