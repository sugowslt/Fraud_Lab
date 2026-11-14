"""Independently count original past CSV labels/dates/groups; never load a model."""
from __future__ import annotations

import csv
import json
import time
from collections import Counter, defaultdict
from datetime import date, timedelta

import audit_bank_observable_support as audit

REPORT = audit.ROOT / "reports/bank_observable_support_verification.json"


def raw_rows(plan):
    daily, positive, files = Counter(), [], []
    for item in plan["source_paths"]:
        if audit.stopped():
            raise RuntimeError("STOP before original CSV aggregation")
        path = audit.ROOT / item["path"]
        if audit.digest(path) != item["sha256"]:
            raise ValueError("Original CSV changed")
        count, count_positive = 0, 0
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != item["header"]:
                raise ValueError("Original header differs")
            for row in reader:
                day, target, kind = row["거래일자"], row["이상거래여부"], row["이상거래유형"]
                if len(day) != 8 or not day.isascii() or not day.isdigit() or day > plan["past_end"]:
                    raise ValueError("CSV audit attempted a nonpast or invalid date")
                if target not in ("0", "1") or (target == "1" and kind not in plan["types"]):
                    raise ValueError("Original label/type invalid")
                daily[(day, item["split"], int(target), kind)] += 1
                count += 1
                if target == "1":
                    hour = float(row["거래시간대"])
                    if not hour.is_integer() or hour not in range(0, 24, 3):
                        raise ValueError("Original positive bucket invalid")
                    positive.append((day, item["split"], kind, row["출금금융회사일련번호"], row["출금계좌일련번호"],
                                     row["입금금융회사일련번호"], row["입금계좌일련번호"], int(hour)))
                    count_positive += 1
                if count % 100000 == 0 and audit.stopped():
                    raise RuntimeError("STOP during source aggregation")
        files.append({"path": item["path"], "sha256": item["sha256"], "rows": count, "positives": count_positive})
        print(json.dumps({"stage": "original_csv_label_counts", "file": len(files), "rows": count}), flush=True)
    return daily, positive, files


def independent_population(daily, lower="00000000", upper="20231231"):
    counters = {kind: 0 for kind in audit.TYPES}
    rows = 0
    for (day, split, target, kind), count in daily.items():
        if day < lower or day > upper:
            continue
        rows += count
        if target:
            counters[kind] += count
    return {"rows": rows, "positives": sum(counters.values()), "positive_types": counters}


def independent_support(positive):
    data = defaultdict(lambda: {"dates": Counter(), "hours": Counter(), "sender": set(), "recipient": set(), "pairs": set(), "buckets": set()})
    for day, split, kind, sb, sender, rb, recipient, hour in positive:
        record = data[kind]
        record["dates"][day] += 1
        record["hours"][str(hour)] += 1
        record["sender"].add((sb, sender))
        record["recipient"].add((rb, recipient))
        record["pairs"].add((sb, sender, rb, recipient))
        record["buckets"].add((day, hour))
    values = {}
    for kind in audit.TYPES:
        record = data[kind]
        days = sorted(record["dates"])
        values[kind] = {"rows": sum(record["dates"].values()), "first_date": days[0] if days else None,
                        "last_date": days[-1] if days else None, "distinct_dates": len(days),
                        "distinct_sender_accounts": len(record["sender"]), "distinct_recipient_accounts": len(record["recipient"]),
                        "distinct_account_pairs": len(record["pairs"]), "distinct_date_buckets": len(record["buckets"]),
                        "daily_positive_counts": dict(record["dates"]), "hour_counts": dict(record["hours"])}
    return values


def exhaustive_cuts(positive):
    total = Counter(row[2] for row in positive)
    by_day = defaultdict(Counter)
    for row in positive:
        by_day[row[0]][row[2]] += 1
    seen, feasible = Counter(), []
    for day in sorted(by_day):
        seen.update(by_day[day])
        cut = (date.fromisoformat(f"{day[:4]}-{day[4:6]}-{day[6:8]}") + timedelta(days=1)).strftime("%Y%m%d")
        if all(seen[kind] >= 1 and total[kind]-seen[kind] >= 1 for kind in audit.TYPES):
            feasible.append(cut)
    if not feasible:
        return None
    return min(feasible)


def verify():
    started = time.monotonic()
    plan, result = audit.read(audit.PLAN), audit.read(audit.REPORT)
    audit.guard(plan)
    if result["plan_sha256"] != audit.digest(audit.PLAN) or result["source_cache_sha256"] != audit.digest(audit.DB):
        raise ValueError("Main result source binding differs")
    daily, positives, files = raw_rows(plan)
    actual = [list(key) + [count] for key, count in sorted(daily.items())]
    if actual != audit.read(audit.LEDGER) or audit.digest(audit.LEDGER) != result["daily_ledger_sha256"]:
        raise ValueError("Every original date/partition/label/type count differs from SQL ledger")
    if independent_population(daily) != result["population"] or independent_support(positives) != result["positive_type_support"]:
        raise ValueError("Original all-past population or account/date support differs")
    quarterly = defaultdict(Counter)
    for (day, split, target, kind), count in daily.items():
        key = f"{split}/{day[:4]}Q{(int(day[4:6])+2)//3}"
        quarterly[key]["rows"] += count
        quarterly[key]["positives"] += target * count
        if target:
            quarterly[key][kind] += count
    if {k: dict(v) for k, v in quarterly.items()} != result["quarters_by_partition"]:
        raise ValueError("Original quarterly support differs")
    for spec in plan["folds"]:
        record = result["folds"][spec["id"]]
        if (record["fit"] != independent_population(daily, upper=spec["fit_end"])
                or record["development"] != independent_population(daily, spec["development_start"], spec["development_end"])):
            raise ValueError("Original temporal fold denominator differs")
        for kind in audit.TYPES:
            before = {row[3:5] for row in positives if row[2] == kind and row[0] <= spec["fit_end"]}
            after = {row[3:5] for row in positives if row[2] == kind and spec["development_start"] <= row[0] <= spec["development_end"]}
            if record["positive_sender_support"][kind] != {"fit_accounts": len(before), "development_accounts": len(after), "shared_accounts": len(before & after)}:
                raise ValueError("Original fold account overlap differs")
    cut = exhaustive_cuts(positives)
    evidence = result["chronological_support"]
    if evidence["feasible"] != (cut is not None) or evidence["earliest_cut"] != cut:
        raise ValueError("Exhaustive strict-date cut support differs")
    if cut is not None:
        for kind in audit.TYPES:
            fit = [row for row in positives if row[2] == kind and row[0] < cut]
            dev = [row for row in positives if row[2] == kind and row[0] >= cut]
            b, a = {row[3:5] for row in fit}, {row[3:5] for row in dev}
            expected = {"fit_positives": len(fit), "development_positives": len(dev), "fit_sender_accounts": len(b),
                        "development_sender_accounts": len(a), "shared_sender_accounts": len(a & b), "development_new_sender_accounts": len(a-b)}
            if evidence["type_support_at_earliest_cut"][kind] != expected:
                raise ValueError("Strict-cut account evidence differs")
    names = audit.read(audit.ROOT / "reports/bank_window_history_training_protocol.json")["feature_names"]
    timing = (["current_event"]*6 + ["strictly_earlier_date"]*30 + ["strictly_earlier_bucket"]*30
              + ["completed_current_bucket"]*20 + ["strictly_earlier_date"]*16 + ["completed_current_bucket"]*12
              + ["completed_current_bucket_and_strictly_earlier_windows"]*28)
    if [item["name"] for item in plan["features"]] != names or [item["availability"] for item in plan["features"]] != timing:
        raise ValueError("Every original input name/time contract differs")
    if result["feature_availability_counts"] != dict(Counter(timing)):
        raise ValueError("Feature timing totals differ")
    if (result["serving_schemas"] != {"immediate_v1": 36, "immediate_prior_bucket_v2": 66, "closed_window_v1": 86, "research_closed_window": 142}
            or result["new_research_fits"] != 0 or result["research_fits_total"] != 79 or result["feature_reconstructions"] != 0
            or result["model_predictions"] != 0 or not result["no_2024_rows_read"] or result["runtime_model_changed"]
            or result["raw_accounts_exported"] or result["operational_release_ready"]):
        raise ValueError("Audit/serving/performance scope differs")
    verification = {"stage": "27-51_original_csv_support_independently_verified", "plan_sha256": audit.digest(audit.PLAN),
                    "report_sha256": audit.digest(audit.REPORT), "daily_ledger_sha256": audit.digest(audit.LEDGER),
                    "original_source_files": files, "source_rows_verified": sum(row["rows"] for row in files),
                    "all_daily_label_type_counts_verified": True, "all_positive_account_date_support_verified": True,
                    "strict_cut_exhaustively_checked": True, "all_142_input_names_and_time_boundaries_verified": True,
                    "earliest_all_type_cut": cut, "new_research_fits": 0, "research_fits_total": 79,
                    "model_predictions": 0, "feature_reconstructions": 0, "no_2024_rows_read": True,
                    "runtime_model_changed": False, "seconds": round(time.monotonic()-started, 3)}
    audit.write(REPORT, verification)
    print(json.dumps({"stage": verification["stage"], "source_rows_verified": verification["source_rows_verified"],
                      "earliest_all_type_cut": cut, "seconds": verification["seconds"]}))


if __name__ == "__main__":
    verify()
