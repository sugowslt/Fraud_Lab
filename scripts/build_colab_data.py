"""Export all eligible transactions with bucket-causal features; no model fits."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from datetime import date, datetime, timezone
import gc
import hashlib
import itertools
import json
from pathlib import Path
import re
import shutil
import time

import numpy as np
from tabular_preprocessing import TabularPreprocessor
from transaction_history_features import (
    SCHEMA_VERSION, SOURCE_FIELDS, CARD_EXCLUDED, TransactionHistory, prepare_event,
    numerical_names, categorical_names,
)

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ('fit', 'development', 'calibration', 'evaluation')
METADATA = {'이상거래여부', '이상거래유형', '이상거래설명'}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    temporary.replace(path)


def split_for_tick(tick):
    day = date.fromordinal(tick//24)
    if day <= date(2023,9,30):
        return 'fit'
    if day <= date(2023,11,30):
        return 'development'
    if day <= date(2023,12,31):
        return 'calibration'
    if day.year == 2024:
        return 'evaluation'
    raise ValueError('Date outside frozen time split')


class Writer:
    def __init__(self, path, numerical_width, categorical_width):
        self.path = path
        path.mkdir(parents=True, exist_ok=False)
        self.widths = {'x_num':numerical_width, 'x_cat':categorical_width, 'y':1, 'subtype':1, 'tick':1}
        self.dtypes = {'x_num':'<f4', 'x_cat':'<u4', 'y':'u1', 'subtype':'u1', 'tick':'<i4'}
        self.files = {name:(path/(name+'.bin')).open('wb') for name in self.widths}
        self.pending = {name:[] for name in self.widths}
        self.rows = self.positives = 0
        self.minimum_tick = self.maximum_tick = None
        self.subtypes = Counter()

    def add(self, numerical, categories, label, subtype, tick):
        for name, values in zip(self.widths, (numerical,categories,label,subtype,tick), strict=True):
            self.pending[name].append(values)
        self.rows += 1
        self.positives += label
        if label:
            self.subtypes[subtype] += 1
        self.minimum_tick = tick if self.minimum_tick is None else min(tick,self.minimum_tick)
        self.maximum_tick = tick if self.maximum_tick is None else max(tick,self.maximum_tick)
        if len(self.pending['y']) >= 8192:
            self.flush()

    def flush(self):
        for name, values in self.pending.items():
            if values:
                array = np.asarray(values, dtype=self.dtypes[name])
                if name == 'x_num' and np.isinf(array).any():
                    raise ValueError('Feature overflow')
                array.tofile(self.files[name])
                values.clear()

    def close(self):
        self.flush()
        for stream in self.files.values():
            stream.close()
        files = {}
        for name, width in self.widths.items():
            path = self.path/(name+'.bin')
            expected = self.rows*width*np.dtype(self.dtypes[name]).itemsize
            if path.stat().st_size != expected:
                raise ValueError('Partial feature file')
            files[name] = {'file':path.name, 'dtype':self.dtypes[name],
                           'shape':[self.rows,width] if name in ('x_num','x_cat') else [self.rows],
                           'bytes':expected,'sha256':sha(path)}
        manifest = {'rows':self.rows, 'positives':self.positives, 'positive_subtypes':dict(self.subtypes),
                    'min_tick':self.minimum_tick,'max_tick':self.maximum_tick,'files':files}
        save_json(self.path/'manifest.json',manifest)
        return manifest


def map_file(path, item):
    if not item['shape'][0]:
        return np.empty(item['shape'], dtype=item['dtype'])
    return np.memmap(path/item['file'],mode='r',dtype=item['dtype'],shape=tuple(item['shape']))


def export_domain(domain, output, source_audit):
    started = time.perf_counter()
    target = output/domain
    if (target/'manifest.json').exists():
        raise FileExistsError('Completed export exists; verify/reuse it rather than overwrite it')
    target.mkdir(parents=True,exist_ok=False)
    variants = ('retained','merged') if domain == 'bank' else ('retained',)
    states = {variant:TransactionHistory(domain) for variant in variants}
    writers = {v:{s:Writer(target/v/s,len(numerical_names(domain)),len(categorical_names(domain)))
                  for s in SPLITS} for v in variants}
    mappings = [{} for _ in categorical_names(domain)]
    sources = source_audit['domains'][domain]['files']
    def period(item):
        m=re.search(r'_(\d{4})_(\d)분기\.csv$',item['file'])
        return int(m[1]),int(m[2])
    sources = sorted(sources,key=lambda f:(period(f),f['source_partition'],f['file']))
    total = merged_rows = within_bucket_rows = 0
    merge_conflicts = 0
    bucket_count = 0
    for quarter, group in itertools.groupby(sources,key=period):
        observations = []
        for item in group:
            path = ROOT/item['file']
            if sha(path) != item['sha256']:
                raise ValueError('Source changed since C2 audit')
            with path.open(encoding='utf-8-sig',newline='') as stream:
                for row in csv.DictReader(stream):
                    event = prepare_event(domain,{field:row[field] for field in SOURCE_FIELDS[domain]})
                    d=date.fromordinal(event.tick//24)
                    if (d.year,(d.month-1)//3+1) != quarter:
                        raise ValueError('Source period mismatch')
                    if row['이상거래여부'] not in ('0','1'):
                        raise ValueError('Unexpected target')
                    label = int(row['이상거래여부'])
                    subtype = int(float(row['이상거래유형'])) if row['이상거래유형'] else 0
                    if not 0 <= subtype <= 255:
                        raise ValueError('Subtype metadata outside uint8')
                    observable = {k:v for k,v in row.items() if k not in METADATA}
                    key=hashlib.sha256(json.dumps(observable,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).digest()
                    observations.append((event.tick,key,event,label,subtype))
        observations.sort(key=lambda row:(row[0],row[1]))
        quarter_retained = quarter_merged = 0
        for tick, bucket_iterator in itertools.groupby(observations,key=lambda item:item[0]):
            bucket=list(bucket_iterator)
            split=split_for_tick(tick)
            selected=[]
            distinct={}
            for _,key,event,label,subtype in bucket:
                codes=[]
                for value,mapping in zip(event.categories,mappings,strict=True):
                    if value is None or value == '':
                        codes.append(1)
                    else:
                        if split=='fit' and value not in mapping:
                            mapping[value]=len(mapping)+2
                        codes.append(mapping.get(value,0))
                selected.append((event,label,subtype,codes))
                if key in distinct:
                    if distinct[key][1] != label:
                        merge_conflicts += 1
                        raise ValueError('Observable-equivalent input has conflicting labels')
                else:
                    distinct[key]=(event,label,subtype,codes)
            merged=list(distinct.values())
            for variant,rows in [('retained',selected),*([('merged',merged)] if domain=='bank' else [])]:
                state=states[variant]
                for event,label,subtype,codes in rows:
                    numerical=state.snapshot(event)
                    writers[variant][split].add(numerical,codes,label,subtype,tick)
                state.commit_bucket([row[0] for row in rows])
            total += len(selected)
            merged_rows += len(merged)
            within_bucket_rows += len(selected) if len(selected)>1 else 0
            bucket_count += 1
            quarter_retained += len(selected)
            quarter_merged += len(merged)
            if bucket_count % 1200 == 0:
                print(json.dumps({'domain':domain,'rows':total,'buckets':bucket_count,'elapsed_seconds':round(time.perf_counter()-started,1)}),flush=True)
        print(json.dumps({'domain':domain,'completed_quarter':quarter,'rows':quarter_retained,
                          'merge_variant_rows':quarter_merged,'total_rows':total,
                          'sender_entities':len(states['retained'].outgoing),
                          'recipient_entities':len(states['retained'].incoming)}),flush=True)
        del observations
        gc.collect()
    variants_report={}
    del states
    gc.collect()
    for variant,parts in writers.items():
        manifests={s:writer.close() for s,writer in parts.items()}
        if variant=='retained':
            if sum(m['rows'] for m in manifests.values()) != source_audit['domains'][domain]['rows']:
                raise ValueError('Source rows were lost')
        previous=None
        for split in SPLITS:
            manifest=manifests[split]
            if previous is not None and manifest['min_tick'] <= previous:
                raise ValueError('Time split overlap')
            previous=manifest['max_tick']
        fit_path=target/variant/'fit'
        num=map_file(fit_path,manifests['fit']['files']['x_num'])
        pre=TabularPreprocessor(numerical_names(domain),categorical_names(domain)).fit_encoded(num,mappings)
        pre.save(target/variant/'preprocessing.json')
        validation={}
        for split,manifest in manifests.items():
            part=target/variant/split
            numbers=map_file(part,manifest['files']['x_num'])
            categories=map_file(part,manifest['files']['x_cat'])
            missing=np.zeros(len(numerical_names(domain)),dtype=np.int64)
            unknown=np.zeros(len(categorical_names(domain)),dtype=np.int64)
            for start in range(0,manifest['rows'],32768):
                a,b=numbers[start:start+32768],categories[start:start+32768]
                transformed,encoded=pre.transform_encoded(a,b)
                if not np.isfinite(transformed).all():
                    raise ValueError('Nonfinite model input')
                missing += np.isnan(a).sum(0)
                unknown += (b==0).sum(0)
            validation[split]={'rows_checked':manifest['rows'], 'missing_by_numerical_feature':missing.tolist(),
                               'unseen_by_categorical_feature':unknown.tolist(),
                               'finite_transformed_values':True}
            del numbers,categories
        variants_report[variant]={'splits':manifests,'validation':validation,
                                 'preprocessing_sha256':sha(target/variant/'preprocessing.json'),
                                 'training_rows':pre.state['training_rows'],
                                 'all_missing_training_features':pre.state['all_missing_training_features']}
        del num
    manifest={'status':'complete','schema':SCHEMA_VERSION,'domain':domain,
              'numerical_names':numerical_names(domain),'categorical_names':categorical_names(domain),
              'numerical_width_before_masks':len(numerical_names(domain)),
              'numerical_width_with_masks':len(numerical_names(domain))*2,
              'raw_identifiers_exported':False,'label_metadata_in_inputs':False,
              'card_source_fields_excluded':CARD_EXCLUDED if domain=='card' else [],
              'history_policy':'Every row uses only previously committed buckets; whole current bucket is committed after all snapshots.',
              'missing_history_means':'NaN with a separate mask; zero history counts represent observed empty history.',
              'static_attribute_contract':'Caller supplies attributes as of the transaction; no future master-data lookup is performed.',
              'duplicate_policy':'Retained source counts are primary. Observable-equivalent merge is a sensitivity variant, not a proven repair.',
              'source_rows':total,'observable_merged_rows':merged_rows,'same_bucket_multirow_rows':within_bucket_rows,
              'bucket_count':bucket_count,'merge_label_conflicts':merge_conflicts,
              'variants':variants_report,'sources':sources,
              'financial_model_fits':0,'elapsed_seconds':time.perf_counter()-started,
              'recorded_at_utc':datetime.now(timezone.utc).isoformat()}
    save_json(target/'manifest.json',manifest)
    print(json.dumps({'domain':domain,'status':'complete','rows':total,'numerical_features':len(numerical_names(domain)),
                      'categorical_features':len(categorical_names(domain)),
                      'elapsed_seconds':round(manifest['elapsed_seconds'],1)}),flush=True)
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--domain',choices=['card','bank','all'],default='all')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(args.output).free < 25*2**30:
        raise RuntimeError('At least 25 GiB free local space is required; no paid storage fallback')
    audit=json.loads((ROOT/'data/work-state/colab-c2-source-audit-20261015/source-audit.json').read_text(encoding='utf-8'))
    for domain in (('card','bank') if args.domain=='all' else (args.domain,)):
        export_domain(domain,args.output,audit)
