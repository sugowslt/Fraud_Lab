"""Package existing development rows and trained candidates; never fit/export new features."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import zipfile

from colab_data_bundle import sha

ROOT = Path(__file__).resolve().parents[1]
INPUTS = {
    'card': {'tabm': 'card-00eb163e01214ad9', 'catboost': 'card-032b0d733833a82e',
             'catboost_archive_sha256':'032b0d733833a82e3700197222bae280b0823cccaa9f00a4cc2812e73481d84c',
             'data_sha256':'3236f9bf371a2655840974998c49aecf30b39d25c36b784bdfaabb8b8e342891'},
    'bank': {'tabm': 'bank-f58b8e6c8f50ba93', 'catboost': 'bank-5b549418f3dd0b75',
             'catboost_archive_sha256':'5b549418f3dd0b759e62825f979fe2781161b1620faf53644b9173c85bdfa451',
             'data_sha256':'9318ce1fe7b26f149540aae1762d9e15f70510550e4b627d2c9b9b1d9c860e42'},
}


def build(destination):
    destination=Path(destination)
    if destination.exists():
        raise FileExistsError('Use a new package path')
    destination.parent.mkdir(parents=True,exist_ok=True)
    manifest={'version':'fraud-c4-development-comparison-input-v1','files':{},'domains':{},
              'financial_model_fits':0,'included_data_splits':['development'],
              'tabm_weights':{'card':'best_model_epoch14','bank':'best_model_epoch27'},
              'weights_grid':[n/10 for n in range(11)],'selection_scope':'development_only',
              'paid_services_used':False,'drive_mounted':False}
    with zipfile.ZipFile(destination,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as out:
        def add(name,data):
            out.writestr(name,data)
            manifest['files'][name]={'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
        for domain,locations in INPUTS.items():
            tabm=ROOT/'data/work-state/colab-c3-20261015/downloads'/locations['tabm']
            cat=ROOT/'data/work-state/colab-c4-20261016/downloads'/locations['catboost']
            c3=json.loads((tabm/'training-report.json').read_text(encoding='utf-8'))
            c4=json.loads((cat/'training-report.json').read_text(encoding='utf-8'))
            verification=json.loads((cat/'local-verification.json').read_text(encoding='utf-8'))
            if verification['archive_sha256']!=locations['catboost_archive_sha256']:
                raise ValueError('CatBoost local verification does not match the registered archive')
            for key,name in (('bundle_sha256','bundle.json'),('preprocessing_sha256','preprocessing.json')):
                if c3['contract'][key]!=c4['contract'][key] or sha(tabm/name)!=c3['contract'][key]:
                    raise ValueError('C3/C4 input contracts differ')
                add(domain+'/'+name,(tabm/name).read_bytes())
            bundle=json.loads((tabm/'bundle.json').read_text(encoding='utf-8'))
            original=ROOT/'data/colab-upload-v2-20261015'/f'fraud-{domain}-retained-v2.zip'
            if sha(original)!=locations['data_sha256']:
                raise ValueError('Original dataset archive changed')
            with zipfile.ZipFile(original) as source:
                for item in bundle['splits']['development']['files'].values():
                    name='development/'+item['file']
                    data=source.read(name)
                    if len(data)!=item['bytes'] or hashlib.sha256(data).hexdigest()!=item['sha256']:
                        raise ValueError('Development array differs from the original export')
                    add(domain+'/'+name,data)
            for name,target in (('training-report.json','catboost-report.json'),
                                ('development-predictions.npz','catboost-predictions.npz'),
                                ('selected-model.cbm','catboost-selected.cbm')):
                add(domain+'/'+target,(cat/name).read_bytes())
            add(domain+'/catboost-training-source.py',(cat/'sources/train_catboost_colab.py').read_bytes())
            manifest['domains'][domain]={'rows':bundle['splits']['development']['rows'],
                  'catboost_parent_archive_sha256':verification['archive_sha256'],
                  'tabm_expected_ap':c3['progress']['best_average_precision'],
                  'catboost_expected_ap':c4['development']['ap'],
                  'bundle_sha256':c3['contract']['bundle_sha256'],
                  'preprocessing_sha256':c3['contract']['preprocessing_sha256']}
        add('protocol.json',json.dumps({'weights_grid':manifest['weights_grid'],
            'primary_selection':'maximum full-development average_precision; endpoints included',
            'temporal_stability':'two development time blocks, diagnostic only; same timestamp kept together',
            'no_final_evaluation':True,'no_refit':True},indent=2).encode())
        out.writestr('comparison-input.json',json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    receipt={'file':str(destination),'bytes':destination.stat().st_size,'sha256':sha(destination),
             'domains':manifest['domains'],'data_splits':['development'],'financial_model_fits':0}
    destination.with_suffix('.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    return receipt


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(build(args.output),indent=2))
