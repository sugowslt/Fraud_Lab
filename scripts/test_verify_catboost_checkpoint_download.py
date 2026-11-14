import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
import numpy as np
from sklearn.metrics import average_precision_score
from colab_data_bundle import sha
from verify_catboost_checkpoint_download import ROOT, verify


def fixture(path, change_labels=False, corrupt_model=False):
    """Small synthetic integrity fixture; never a trained financial model."""
    labels=np.array([0,1,0,1],dtype=np.uint8)
    predicted=np.array([.1,.9,.2,.8])
    contract={'version':'fraud-catboost-c4-v1','domain':'bank',
              'trainer_sha256':sha(ROOT/'scripts/train_catboost_colab.py'),
              'runtime_sources':{n:sha(ROOT/'scripts'/n) for n in ('tabular_preprocessing.py','colab_data_bundle.py')},
              'split_rows':{'fit':8,'development':4},
              'calibration_or_evaluation_used_for_selection':False,'paid_services_used':False}
    bundle={'splits':{'development':{'files':{'y':{'sha256':hashlib.sha256(labels.tobytes()).hexdigest()}}}}}
    members={'bundle.json':json.dumps(bundle).encode(),'preprocessing.json':b'{}',
             'full-model.cbm':b'synthetic-fixture-not-a-model','selected-model.cbm':b'synthetic-fixture-not-a-model'}
    for name in ('bundle.json','preprocessing.json'):
        contract[name.removesuffix('.json')+'_sha256']=hashlib.sha256(members[name]).hexdigest()
    for n in ('train_catboost_colab.py',*contract['runtime_sources']):
        members['sources/'+n]=(ROOT/'scripts'/n).read_bytes()
    report={'contract':contract,'status':'completed_candidate','full_tree_count':50,'selected_tree_count':25,
            'development':{'ap':float(average_precision_score(labels,predicted))},'save_load_max_probability_difference':0.0}
    members['contract.json']=json.dumps(contract).encode()
    members['training-report.json']=json.dumps(report).encode()
    members['last-execution.json']=json.dumps({'status':'completed_candidate'}).encode()
    buf=io.BytesIO()
    np.savez_compressed(buf,y=labels[::-1] if change_labels else labels,probability=predicted)
    members['development-predictions.npz']=buf.getvalue()
    manifest={'files':{n:{'bytes':len(v),'sha256':hashlib.sha256(v).hexdigest()} for n,v in members.items()}}
    if corrupt_model:
        members['selected-model.cbm']=b'corrupted'
    members['archive-manifest.json']=json.dumps(manifest).encode()
    with zipfile.ZipFile(path,'x') as archive:
        for n,v in members.items():
            archive.writestr(n,v)
    return sha(path)


class ArchiveIntegrityTests(unittest.TestCase):
    def test_predictions_and_ap_recomputed_without_model_deserialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'test.zip'
            result=verify(path,root/'out',fixture(path))
            self.assertEqual(result['development_ap'],1.0)
            self.assertFalse(result['model_deserialized_locally'])

    def test_reordered_development_labels_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'test.zip'
            digest=fixture(path,change_labels=True)
            with self.assertRaisesRegex(ValueError,'labels/order'):
                verify(path,root/'out',digest)

    def test_corrupt_model_payload_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'test.zip'
            digest=fixture(path,corrupt_model=True)
            with self.assertRaisesRegex(ValueError,'member size|member hash'):
                verify(path,root/'out',digest)


if __name__ == '__main__':
    unittest.main()
