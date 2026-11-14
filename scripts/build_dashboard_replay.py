"""Package a small, traceable input replay; never run or train a model here."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from bank_context_features import SOURCE_FIELDS, normalize_transaction

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "server/src/main/resources/static/bank-replay.json"


def alias(kind: str, *values: str) -> str:
    digest = hashlib.sha256(json.dumps([kind, *values]).encode()).hexdigest()
    return f"REPLAY-{kind}-{digest[:16]}"


def build(source: Path) -> dict:
    senders = defaultdict(list)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for line, row in enumerate(csv.DictReader(stream), 2):
            key = (row["출금금융회사일련번호"], row["출금계좌일련번호"])
            senders[key].append((line, row))
    candidates = []
    for key, rows in senders.items():
        rows.sort(key=lambda item: (item[1]["거래일자"], int(item[1]["거래시간대"]), item[0]))
        for index, (line, row) in enumerate(rows):
            if index >= 24 and row["이상거래여부"] == "1":
                candidates.append((row["거래일자"], int(row["거래시간대"]), line, rows[index - 24:index + 1]))
                break
    if not candidates:
        raise ValueError("No labeled example with at least 24 prior sender records")
    selected = min(candidates, key=lambda item: item[:3])[3]
    items = []
    for line, row in selected:
        transaction = {field: row[field] for field in sorted(SOURCE_FIELDS)}
        for account, institution in (("출금계좌일련번호", "출금금융회사일련번호"), ("입금계좌일련번호", "입금금융회사일련번호")):
            transaction[account] = alias("ACCOUNT", row[institution], row[account])
            transaction[institution] = alias("BANK", row[institution])
        transaction["거래금액"] = float(row["거래금액"])
        transaction["거래시간대"] = int(row["거래시간대"])
        normalize_transaction(transaction)
        items.append({"sourceLine": line, "transaction": transaction, "referenceLabel": int(row["이상거래여부"])})
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    payload = {"schemaVersion": 1, "source": "AI Hub 금융거래 합성데이터", "sourceFile": source.name,
               "sourceSha256": digest, "selection": "earliest labeled anomaly with 24 preceding sender records",
               "scope": "25 selected sender records; not the complete source ledger or a performance evaluation",
               "items": items}
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return {"id": hashlib.sha256(encoded).hexdigest()[:24], **payload}


if __name__ == "__main__":
    source = next((ROOT / "data/training/전자금융공동망").glob("*2023_1분기.csv"))
    payload = build(source)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT.relative_to(ROOT)), "rows": len(payload["items"]), "id": payload["id"]}))
