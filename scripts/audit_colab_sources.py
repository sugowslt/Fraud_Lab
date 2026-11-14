"""Read-only C2 source audit. Reports contain aggregates, not licensed rows."""
from __future__ import annotations
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
import re
import time

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = {
    'card': ('카드거래', '승인일자', '승인시간대', '통합승인금액',
             ('카드KEY', '가맹점KEY')),
    'bank': ('전자금융공동망', '거래일자', '거래시간대', '거래금액',
             ('출금계좌일련번호', '입금계좌일련번호', '출금금융회사일련번호', '입금금융회사일련번호')),
}
METADATA = {'이상거래여부', '이상거래유형', '이상거래설명'}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dump(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    tmp.replace(path)


def period(path):
    match = re.search(r'_(\d{4})_(\d)분기\.csv$', path.name)
    if not match:
        raise ValueError(f'Unexpected source name: {path.name}')
    return int(match[1]), int(match[2])


def audit(output):
    started = time.perf_counter()
    report = {'status': 'running', 'source_dataset': 'AIHub71925',
              'target': 'synthetic_anomaly_label', 'financial_model_fits': 0,
              'recorded_at_utc': datetime.now(timezone.utc).isoformat(), 'domains': {}}
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / 'source-audit.json'
    for domain, (folder, date_field, hour_field, amount_field, id_fields) in DOMAINS.items():
        files = [(split, p) for split in ('training', 'validation')
                 for p in (ROOT/'data'/split/folder).glob('*.csv')]
        if not files:
            raise FileNotFoundError(folder)
        files.sort(key=lambda item: (period(item[1]), item[0], item[1].name))
        details = {'files': [], 'rows': 0, 'positives': 0, 'exact_duplicates': 0,
                   'observable_label_conflicts': 0, 'invalid_label': 0,
                   'invalid_date_or_period': 0, 'invalid_hour': 0, 'invalid_amount': 0,
                   'missing_identity_rows': 0, 'schema_variants': [],
                   'period_rows': {}, 'monthly_labels': {}}
        report['domains'][domain] = details
        previous = None
        raw_hashes, input_labels = set(), {}
        schemas = []
        for split, path in files:
            file_period = period(path)
            if file_period != previous:
                raw_hashes, input_labels = set(), {}
                previous = file_period
            record = {'source_partition': split, 'file': path.relative_to(ROOT).as_posix(),
                      'sha256': sha(path), 'bytes': path.stat().st_size, 'rows': 0,
                      'positives': 0, 'missing_values': {}, 'code_values': {},
                      'date_min': None, 'date_max': None}
            missing, codes = Counter(), defaultdict(Counter)
            with path.open(encoding='utf-8-sig', newline='') as source:
                reader = csv.DictReader(source)
                fields = reader.fieldnames or []
                required = {date_field, hour_field, amount_field, *id_fields, *METADATA}
                if not required.issubset(fields):
                    raise ValueError(f'Missing required schema: {path.name}: {sorted(required-set(fields))}')
                if fields not in schemas:
                    schemas.append(fields)
                input_fields = sorted(set(fields)-METADATA)
                for row in reader:
                    if None in row or any(v is None for v in row.values()):
                        raise ValueError(f'Malformed CSV row in {path.name}')
                    record['rows'] += 1
                    label = row['이상거래여부']
                    if label not in ('0', '1'):
                        details['invalid_label'] += 1
                    record['positives'] += label == '1'
                    values = [row[f] for f in sorted(fields)]
                    raw = hashlib.sha256(json.dumps(values, ensure_ascii=False, separators=(',', ':')).encode()).digest()
                    if raw in raw_hashes:
                        details['exact_duplicates'] += 1
                    raw_hashes.add(raw)
                    observable = hashlib.sha256(json.dumps([row[f] for f in input_fields], ensure_ascii=False, separators=(',', ':')).encode()).digest()
                    mask = 1 if label == '0' else 2 if label == '1' else 0
                    old_mask = input_labels.get(observable, 0)
                    if old_mask in (1, 2) and mask and old_mask != mask:
                        details['observable_label_conflicts'] += 1
                    input_labels[observable] = old_mask | mask
                    when = row[date_field]
                    try:
                        parsed = date(int(when[:4]), int(when[4:6]), int(when[6:8]))
                        assert len(when) == 8 and when.isascii() and when.isdecimal()
                        assert (parsed.year, (parsed.month-1)//3+1) == file_period
                    except (ValueError, AssertionError):
                        details['invalid_date_or_period'] += 1
                    try:
                        hour = int(row[hour_field])
                        assert hour in (range(24) if domain == 'card' else range(0, 24, 3))
                    except (ValueError, AssertionError):
                        details['invalid_hour'] += 1
                    try:
                        amount = float(row[amount_field])
                        assert math.isfinite(amount) and amount >= 0
                    except (ValueError, AssertionError):
                        details['invalid_amount'] += 1
                    details['missing_identity_rows'] += any(not row[f].strip() for f in id_fields)
                    record['date_min'] = min(record['date_min'] or when, when)
                    record['date_max'] = max(record['date_max'] or when, when)
                    for field, value in row.items():
                        if not value.strip():
                            missing[field] += 1
                    # Only bounded categorical codes; no IDs or free-text values in reports.
                    code_fields = ('자금구분', '매체구분') if domain == 'bank' else (
                        '국내해외여부', '승인거래코드', '승인발생경로코드', '카드구분코드')
                    for field in code_fields:
                        codes[field][row[field]] += 1
                    month = when[:6]
                    monthly = details['monthly_labels'].setdefault(month, {'rows': 0, 'positives': 0, 'anomaly_types': {}})
                    monthly['rows'] += 1
                    monthly['positives'] += label == '1'
                    if label == '1':
                        kind = row['이상거래유형']
                        monthly['anomaly_types'][kind] = monthly['anomaly_types'].get(kind, 0)+1
            record['missing_values'] = dict(missing)
            record['code_values'] = {k: dict(v) for k,v in codes.items()}
            details['files'].append(record)
            details['rows'] += record['rows']
            details['positives'] += record['positives']
            year_group = 'pre2024' if file_period[0] < 2024 else '2024' if file_period[0] == 2024 else 'later'
            group = details['period_rows'].setdefault(year_group, {'rows': 0, 'positives': 0})
            group['rows'] += record['rows']
            group['positives'] += record['positives']
            details['schema_variants'] = schemas
            dump(report_path, report)
            print(json.dumps({'domain': domain, 'quarter': list(file_period), 'partition': split,
                              'file_rows': record['rows'], 'domain_rows': details['rows']}), flush=True)
        details['duplicate_scope'] = 'Both source partitions per declared quarter; valid date/quarter matching is required for cross-quarter exclusion.'
    invalid = sum(d[k] for d in report['domains'].values() for k in (
        'invalid_label', 'invalid_date_or_period', 'invalid_hour', 'invalid_amount', 'missing_identity_rows'))
    report['status'] = 'source_audit_passed' if invalid == 0 else 'source_audit_requires_review'
    report['invalid_rows_checks'] = invalid
    report['elapsed_seconds'] = time.perf_counter()-started
    report['c2_complete'] = False
    report['remaining'] = ['transaction-time feature availability', 'full historical feature export',
                           'fit-only preprocessing and missingness masks', 'calibration split evidence',
                           'training-serving feature parity', 'manual Colab transfer bundle verification']
    dump(report_path, report)
    print(json.dumps({'status': report['status'], 'domains': {k: {f:v[f] for f in (
        'rows','positives','exact_duplicates','observable_label_conflicts','period_rows')} for k,v in report['domains'].items()},
        'elapsed_seconds':report['elapsed_seconds']}), flush=True)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    audit(parser.parse_args().output)
