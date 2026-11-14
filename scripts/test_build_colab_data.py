import contextlib
import csv
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import build_colab_data as export
import colab_data_bundle as bundle
from tabular_preprocessing import TabularPreprocessor
from test_transaction_history_features import bank, card


class ExportTests(unittest.TestCase):
    def test_complete_temporal_export_both_domains_and_duplicate_sensitivity(self):
        test_root = Path(__file__).resolve().parents[1]/'data/work-state/export-tests'
        test_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=test_root) as temporary:
            root = Path(temporary)
            for domain, make in [('card', card), ('bank', bank)]:
                sources = []
                rows = []
                for day, hour, amount, label in [('20230930','0','100',0), ('20230930','3','200',1),
                                                ('20231001','0','90000',0), ('20231201','0','80000',1),
                                                ('20240101','0','70000',1)]:
                    row = {**make(day=day, hour=hour, amount=amount), '이상거래여부':str(label),
                           '이상거래유형':('03' if domain=='card' else '4.0') if label else '',
                           '이상거래설명':'NOT AN INPUT' if label else ''}
                    if day != '20230930':
                        row['승인발생경로코드' if domain=='card' else '매체구분'] = 'FUTURE'
                    rows.append(row)
                validation = dict(rows[1])
                if domain == 'card':
                    validation['통합승인금액'] = '300'
                for partition, partition_rows in [('training', rows), ('validation', [validation])]:
                    groups = {}
                    for row in partition_rows:
                        day = row['승인일자' if domain=='card' else '거래일자']
                        groups.setdefault((day[:4], (int(day[4:6])-1)//3+1), []).append(row)
                    for (year, quarter), values in groups.items():
                        path = root/'data'/partition/domain/f'test_{year}_{quarter}분기.csv'
                        path.parent.mkdir(parents=True, exist_ok=True)
                        with path.open('w', encoding='utf-8-sig', newline='') as stream:
                            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
                            writer.writeheader()
                            writer.writerows(values)
                        sources.append({'file':path.relative_to(root).as_posix(), 'sha256':export.sha(path),
                                        'rows':len(values), 'source_partition':partition})
                audit = {'domains':{domain:{'files':sources,'rows':6}}}
                with patch.object(export, 'ROOT', root), contextlib.redirect_stdout(io.StringIO()):
                    manifest = export.export_domain(domain, root/'export', audit)
                self.assertEqual(manifest['source_rows'], 6)
                self.assertEqual(manifest['financial_model_fits'], 0)
                self.assertFalse(manifest['raw_identifiers_exported'])
                self.assertFalse(manifest['label_metadata_in_inputs'])
                for variant, expected_fit in ([('retained', 3), ('merged', 2)] if domain=='bank' else [('retained', 3)]):
                    info = manifest['variants'][variant]
                    self.assertEqual(info['training_rows'], expected_fit)
                    self.assertEqual([info['splits'][s]['rows'] for s in export.SPLITS], [expected_fit,1,1,1])
                    self.assertEqual(info['splits']['fit']['positives'], expected_fit-1)
                    dev = root/'export'/domain/variant/'development'
                    numbers = export.map_file(dev, info['splits']['development']['files']['x_num'])
                    index = manifest['numerical_names'].index('sender_out_all_count_log')
                    self.assertAlmostEqual(float(numbers[0,index]), math.log1p(expected_fit), places=6)
                    categories = export.map_file(dev, info['splits']['development']['files']['x_cat'])
                    channel = manifest['categorical_names'].index('승인발생경로코드' if domain=='card' else '매체구분')
                    self.assertEqual(categories[0,channel], 0)
                    pre = TabularPreprocessor.load(root/'export'/domain/variant/'preprocessing.json')
                    self.assertNotIn('FUTURE', pre.state['category_mappings'][channel])
                    self.assertAlmostEqual(pre.state['medians'][0], math.log1p(200) if expected_fit==3 else (math.log1p(100)+math.log1p(200))/2, places=6)
                    self.assertTrue(info['validation']['evaluation']['finite_transformed_values'])
                    # Release Windows memmaps before fixture cleanup.
                    del numbers, categories
                    packaged = bundle.build_bundle(root/'export', domain, variant, root/'packages')
                    report = bundle.extract_verified(root/'packages'/packaged['file'], root/'verified'/domain/variant, packaged['sha256'])
                    self.assertEqual(report['status'], 'validated')
                    self.assertEqual(report['max_numerical_difference'], 0.)
                    self.assertEqual(report['split_rows']['fit'], expected_fit)
                    with self.assertRaises(ValueError):
                        bundle.extract_verified(root/'packages'/packaged['file'], root/'rejected', '0'*64)
                with self.assertRaises(FileExistsError):
                    export.export_domain(domain, root/'export', audit)

    def test_frozen_split_boundaries(self):
        from datetime import date
        for day, expected in [('2023-09-30','fit'), ('2023-10-01','development'),
                              ('2023-11-30','development'), ('2023-12-01','calibration'),
                              ('2023-12-31','calibration'), ('2024-01-01','evaluation')]:
            self.assertEqual(export.split_for_tick(date.fromisoformat(day).toordinal()*24+21), expected)
        with self.assertRaises(ValueError):
            export.split_for_tick(date(2025,1,1).toordinal()*24)

    def test_package_rejects_unsafe_paths(self):
        for name in ('../outside', '/absolute', 'C:/outside', 'a\\outside', 'a/../outside', './a', 'a//b'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                bundle.safe_name(name)


if __name__ == '__main__':
    unittest.main()
