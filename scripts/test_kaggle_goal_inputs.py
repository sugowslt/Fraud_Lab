import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile
from colab_data_bundle import sha
from kaggle_goal_inputs import ROOT, build_domain, stage, verify_mount
from smoke_tabm_goal_loop import fixture


class GoalInputTests(unittest.TestCase):
    def setUp(self):
        parent = ROOT/'data/work-state/kaggle-training-20261017/test-temp'
        parent.mkdir(parents=True, exist_ok=True)
        self.tmp = TemporaryDirectory(dir=parent);self.root = Path(self.tmp.name)
        data, prior, self.plan = fixture(self.root, 'bank')
        self.source = self.root/'source.zip';self.cp = self.root/'prior.zip'
        with zipfile.ZipFile(self.source, 'w') as z:
            for p in data.rglob('*'):
                if p.is_file():
                    z.write(p, p.relative_to(data).as_posix())
            z.writestr('calibration/private.bin', b'excluded calibration fixture')
            z.writestr('evaluation/private.bin', b'excluded evaluation fixture')
        with zipfile.ZipFile(self.cp, 'w') as z:
            for n in ('training-report.json', 'model_spec.json'):
                z.write(prior/n, n)
            for n in ('bundle.json', 'preprocessing.json'):
                z.write(data/n, n)
            z.writestr('checkpoint.pt', b'excluded synthetic weight fixture')

    def tearDown(self):
        self.tmp.cleanup()

    def package(self):
        return build_domain(self.root/'package.zip', 'bank', self.source, sha(self.source),
                            self.cp, sha(self.cp), self.plan.read_bytes())

    def unpack(self):
        r = self.package();source = self.root/'mounted';source.mkdir()
        with zipfile.ZipFile(r['file']) as z:
            z.extractall(source)
        return r, source

    def test_full_fit_dev_payload_and_no_holdout_arrays_or_weights(self):
        r = self.package()
        with zipfile.ZipFile(r['file']) as z:
            self.assertEqual(len(z.namelist()), 16)
            self.assertEqual(r['split_rows'], {'fit':107, 'development':64})
            self.assertFalse(any('/calibration/' in n or '/evaluation/' in n or n.endswith('.pt') for n in z.namelist()))
            m=json.loads(z.read('goal-input-manifest.json'))
            for n,v in m['files'].items():
                self.assertEqual(hashlib.sha256(z.read(n)).hexdigest(), v['sha256'])

    def test_staging_validates_and_copies_exact_payload(self):
        r, source = self.unpack();dest=stage(source,r['manifest_sha256'],self.root/'staged','bank')
        self.assertEqual((dest/'bundle/fit/y.bin').read_bytes(),(source/'bundle/fit/y.bin').read_bytes())

    def test_training_mount_validation_does_not_copy_or_change_input(self):
        r, source=self.unpack();before={p.relative_to(source):sha(p) for p in source.rglob('*') if p.is_file()}
        verified,_=verify_mount(source,r['manifest_sha256'],'bank')
        self.assertEqual(verified,source)
        self.assertEqual(before,{p.relative_to(source):sha(p) for p in source.rglob('*') if p.is_file()})
        self.assertFalse((self.root/'staged').exists())

    def test_corruption_rejected_before_destination_creation(self):
        r, source=self.unpack();(source/'bundle/fit/y.bin').write_bytes(b'bad')
        with self.assertRaises(ValueError):stage(source,r['manifest_sha256'],self.root/'bad','bank')
        self.assertFalse((self.root/'bad').exists())

    def test_extra_holdout_rejected_before_destination_creation(self):
        r, source=self.unpack();(source/'evaluation').mkdir();(source/'evaluation/y.bin').write_bytes(b'bad')
        with self.assertRaises(ValueError):stage(source,r['manifest_sha256'],self.root/'bad','bank')
        self.assertFalse((self.root/'bad').exists())

    def test_existing_destination_and_package_preserved(self):
        r, source=self.unpack();dest=self.root/'mine';dest.mkdir();(dest/'mine.txt').write_text('keep')
        with self.assertRaises(FileExistsError):stage(source,r['manifest_sha256'],dest,'bank')
        self.assertEqual((dest/'mine.txt').read_text(),'keep')
        with self.assertRaises(FileExistsError):self.package()

    def test_wrong_identity_and_domain_rejected(self):
        r, source=self.unpack()
        for digest,domain in [('0'*64,'bank'),(r['manifest_sha256'],'card')]:
            with self.assertRaises(ValueError):stage(source,digest,self.root/'bad',domain)
        self.assertFalse((self.root/'bad').exists())

    def test_serialization_difference_preserves_C3_identity(self):
        with zipfile.ZipFile(self.source) as z:
            content={n:z.read(n) for n in z.namelist()}
        content['bundle.json']=json.dumps(json.loads(content['bundle.json']),indent=4).encode()+b'\n'
        with zipfile.ZipFile(self.source,'w') as z:
            for n,b in content.items():z.writestr(n,b)
        result=self.package()
        with zipfile.ZipFile(result['file']) as z,zipfile.ZipFile(self.cp) as prior:
            self.assertEqual(z.read('bundle/bundle.json'),prior.read('bundle.json'))


if __name__ == '__main__':
    unittest.main()
