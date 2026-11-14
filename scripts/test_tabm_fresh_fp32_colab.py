"""Portable fresh-v4 safety checks. No Torch, financial fit or GPU claims."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import zipfile
import numpy as np
import train_tabm_fresh_fp32_colab as fresh
from colab_data_bundle import sha
from tabm_goal_policy import weight_table

def write_json(p,v):Path(p).write_text(json.dumps(v),encoding='utf-8')

class FreshArchiveTests(unittest.TestCase):
    def fixture(self,root,version='fraud-tabm-goal-training-fresh-fp32-v4'):
        out=root/'source';out.mkdir()
        for name in ('model_spec.json','bundle.json','preprocessing.json','experiment-plan.json','initialization.json',*fresh.source_names()):
            (out/name).write_bytes(b'{}')
        write_json(out/'training-report.json',{'contract':{'version':version}})
        (out/'checkpoint-test.pt').write_bytes(b'synthetic placeholder; never deserialized')
        write_json(out/'latest.json',{'file':'checkpoint-test.pt','sha256':sha(out/'checkpoint-test.pt'),'bytes':(out/'checkpoint-test.pt').stat().st_size})
        return out

    def test_roundtrip_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);out=self.fixture(root)
            receipt=fresh.archive_checkpoint(SimpleNamespace(atomic_json=write_json),out)
            dst=fresh.restore_goal_archive(receipt['path'],receipt['sha256'],root/'restored')
            self.assertEqual((out/'initialization.json').read_bytes(),(dst/'initialization.json').read_bytes())
            self.assertEqual(set(p.name for p in out.iterdir()),set(p.name for p in dst.iterdir()))
            with self.assertRaises(FileExistsError):fresh.restore_goal_archive(receipt['path'],receipt['sha256'],dst)

    def test_old_B_contract_rejected_before_extraction(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);out=self.fixture(root,'fraud-tabm-goal-training-fp32-v3')
            receipt=fresh.archive_checkpoint(SimpleNamespace(atomic_json=write_json),out)
            with self.assertRaisesRegex(ValueError,'Fresh-v4 archive required'):
                fresh.restore_goal_archive(receipt['path'],receipt['sha256'],root/'restored')
            self.assertFalse((root/'restored').exists())

    def test_missing_initialization_cannot_export(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);out=self.fixture(root);(out/'initialization.json').unlink()
            with self.assertRaisesRegex(ValueError,'Required recovery'):
                fresh.archive_checkpoint(SimpleNamespace(atomic_json=write_json),out)
            self.assertFalse(list(root.glob('*.zip')))

    def test_tampered_initialization_rejected_before_extraction(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);out=self.fixture(root);receipt=fresh.archive_checkpoint(SimpleNamespace(atomic_json=write_json),out)
            changed=root/'changed.zip'
            with zipfile.ZipFile(receipt['path']) as src,zipfile.ZipFile(changed,'x') as dst:
                for name in src.namelist():dst.writestr(name,b'changed' if name=='initialization.json' else src.read(name))
            with self.assertRaisesRegex(ValueError,'member hash/size'):
                fresh.restore_goal_archive(changed,sha(changed),root/'restored')
            self.assertFalse((root/'restored').exists())

    def test_unsafe_member_rejected_before_extraction(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'unsafe.zip'
            with zipfile.ZipFile(p,'x') as z:z.writestr('../outside.txt',b'synthetic unsafe fixture')
            with self.assertRaisesRegex(ValueError,'Unsafe'):
                fresh.restore_goal_archive(p,sha(p),root/'restored')
            self.assertFalse((root/'outside.txt').exists())

    def test_C_preserves_total_positive_weight_but_emphasizes_rare_types(self):
        # Frozen fit population. Later labels are not inputs to this calculation.
        counts={1:1712,2:5127,3:1257,4:459,5:133,7:27};n=2679830
        y=np.zeros(n,dtype='u1');types=np.zeros(n,dtype='u1');offset=0
        for kind,count in counts.items():y[offset:offset+count]=1;types[offset:offset+count]=kind;offset+=count
        b,bmeta=weight_table(y,types,'B');c,cmeta=weight_table(y,types,'C')
        self.assertTrue(np.all(np.isfinite(c)));self.assertEqual(c[0],1.)
        self.assertAlmostEqual(float(c[types[y==1]].mean()),bmeta['positive_mean_weight'],places=5)
        self.assertGreater(c[7],c[2]);self.assertGreater(c[5],c[2])
        self.assertEqual(cmeta['fit_positives'],8715)
        self.assertEqual({k:v['count'] for k,v in cmeta['types'].items()},{str(k):v for k,v in counts.items()})

if __name__=='__main__':unittest.main()
