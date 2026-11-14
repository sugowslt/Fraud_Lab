import csv
import math
import sys
import tempfile
import subprocess
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from card_context_features import CONTEXT_FEATURE_NAMES, HOUR_CONTEXT_FEATURE_NAMES, CardHistoryState, CardHourHistoryState, approval_hour, ordinal_day
from card_experiment_diagnostics import matched_amount_diagnostic, metrics_with_intervals, wilson_interval
from card_experiment_diagnostics import observed_vector_conflicts
from card_experiment_diagnostics import subtype_cohorts
import numpy as np
from experiment_card_history import positive_type_weights, stream_split
from train_card_baseline import CATEGORICAL, SOURCE_FEATURE_FIELDS


def transaction(day, amount, card="CD1", merchant="ST1"):
    return {
        "승인일자": day,
        "통합승인금액": str(amount),
        "카드KEY": card,
        "가맹점KEY": merchant,
    }


class CardContextFeatureTests(unittest.TestCase):
    def test_same_day_transactions_do_not_see_each_other_and_history_is_prior_only(self):
        history = CardHistoryState()
        first_day = ordinal_day("20230101")
        second_day = ordinal_day("20230102")
        first = transaction("20230101", 100)
        second = transaction("20230101", 200)
        self.assertEqual(history.features_before_day(first, first_day)[0], 0.0)
        self.assertEqual(history.features_before_day(second, first_day)[0], 0.0)
        history.record_day([first, second], first_day)
        later = transaction("20230102", 300)
        result = history.features_before_day(later, second_day)
        self.assertAlmostEqual(result[0], math.log1p(2))
        self.assertAlmostEqual(result[1], math.log1p(150))
        self.assertAlmostEqual(result[2], 2.0)
        self.assertEqual(result[3], 1.0)
        self.assertAlmostEqual(result[7], math.log1p(2))
        self.assertEqual(result[8], 0.0)
        self.assertAlmostEqual(result[10], math.log1p(300))
        self.assertAlmostEqual(result[11], math.log1p(150))
        self.assertAlmostEqual(result[12], 2.0)
        self.assertEqual(result[13], 1.0)
        new_merchant = transaction("20230102", 300, merchant="ST2")
        self.assertEqual(history.features_before_day(new_merchant, second_day)[8], 1.0)
        with self.assertRaises(ValueError):
            history.record_day([later], first_day)

    def test_invalid_dates_and_out_of_order_history_fail_closed(self):
        for value in ("20231301", "20230229", "202301", "2023-01-01"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ordinal_day(value)
        history = CardHistoryState()
        row = transaction("20230102", 100)
        history.record_day([row], ordinal_day(row["승인일자"]))
        with self.assertRaises(ValueError):
            history.features_before_day(transaction("20230101", 100), ordinal_day("20230101"))

    def test_unsorted_csv_is_processed_by_day_without_labels_or_ids_as_features(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "21-2_카드데이터_2023_1분기.csv"
            fieldnames = sorted(SOURCE_FEATURE_FIELDS | {
                "카드KEY", "가맹점KEY", "승인일자", "이상거래여부", "이상거래유형"
            })
            earlier = {name: "0" for name in fieldnames}
            earlier.update(transaction("20230101", 100))
            earlier.update({"이상거래여부": "0", "이상거래유형": ""})
            later = dict(earlier)
            later.update(transaction("20230102", 200))
            later.update({"이상거래여부": "1", "이상거래유형": "03"})
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows([later, earlier])
            mappings = {name: {} for name in CATEGORICAL}
            x, y, types, quarters = stream_split(
                [path], mappings, CardHistoryState(), fit=True, keep_metadata=True
            )
            self.assertEqual(y.tolist(), [0, 1])
            self.assertEqual(types, ["(none)", "03"])
            self.assertEqual(quarters, ["2023-Q1", "2023-Q1"])
            self.assertEqual(x.shape[1], 17 + len(CONTEXT_FEATURE_NAMES))
            self.assertEqual(x[0, -len(CONTEXT_FEATURE_NAMES)], 0.0)
            self.assertAlmostEqual(x[1, -len(CONTEXT_FEATURE_NAMES)], math.log1p(1), places=6)

    def test_labels_and_same_day_order_cannot_change_later_history(self):
        first_day = ordinal_day("20230101")
        second_day = ordinal_day("20230102")
        rows = [transaction("20230101", 100), transaction("20230101", 200)]
        rows[0].update({"이상거래여부": "0", "이상거래유형": ""})
        rows[1].update({"이상거래여부": "1", "이상거래유형": "03"})
        swapped_labels = [dict(rows[1], 이상거래여부="0", 이상거래유형=""),
                          dict(rows[0], 이상거래여부="1", 이상거래유형="05")]
        a, b = CardHistoryState(), CardHistoryState()
        a.record_day(rows, first_day)
        b.record_day(swapped_labels, first_day)
        following = transaction("20230102", 300)
        self.assertEqual(a.features_before_day(following, second_day),
                         b.features_before_day(following, second_day))

    def test_recent_windows_expire_without_erasing_lifetime_history(self):
        history = CardHistoryState()
        history.record_day([transaction("20230101", 100)], ordinal_day("20230101"))
        history.record_day([transaction("20230108", 200)], ordinal_day("20230108"))
        result = history.features_before_day(transaction("20230201", 600), ordinal_day("20230201"))
        self.assertAlmostEqual(result[0], math.log1p(2))
        self.assertAlmostEqual(result[1], math.log1p(150))
        self.assertEqual(result[4], 0.0)
        self.assertAlmostEqual(result[5], math.log1p(1))
        self.assertAlmostEqual(result[6], math.log1p(200))

    def test_rejected_mixed_date_batch_does_not_mutate_state(self):
        history = CardHistoryState()
        with self.assertRaises(ValueError):
            history.record_day([transaction("20230101", 100), transaction("20230102", 200)], ordinal_day("20230101"))
        self.assertEqual(history.cards, {})
        self.assertIsNone(history.latest_recorded_day)

    def test_aggregate_diagnostics_expose_ties_and_statistical_uncertainty(self):
        labels, scores, amounts = [0, 1, 0, 1], [0.1, 0.9, 0.5, 0.5], ["100", "100", "200", "200"]
        result = matched_amount_diagnostic(labels, scores, amounts, 0.6)
        self.assertEqual(result["mixed_amount_groups"], 2)
        self.assertEqual(result["opposite_label_pairs"], 2)
        self.assertEqual(result["pair_concordance_with_ties_half"], 0.75)
        self.assertEqual(result["metrics"]["confusion"], {"tn": 2, "fp": 0, "fn": 1, "tp": 1})
        interval = result["metrics"]["precision_wilson_95"]
        self.assertLess(interval[0], 1.0)
        self.assertEqual(interval[1], 1.0)
        self.assertIsNone(wilson_interval(0, 0))
        with self.assertRaises(ValueError):
            wilson_interval(2, 1)

    def test_file_quarter_does_not_override_actual_transaction_date(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "21-2_카드데이터_2023_1분기.csv"
            fieldnames = sorted(SOURCE_FEATURE_FIELDS | {
                "카드KEY", "가맹점KEY", "승인일자", "이상거래여부", "이상거래유형"
            })
            row = {name: "0" for name in fieldnames}
            row.update(transaction("20230401", 100))
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerow(row)
            with self.assertRaisesRegex(ValueError, "outside the quarter"):
                stream_split([path], {name: {} for name in CATEGORICAL}, CardHistoryState(), fit=True)

    def test_experiment_rejects_external_artifact_directory_before_loading_data(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "experiment_card_history.py"
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, str(script), "--candidate-dir", directory],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("Candidate directory must remain inside the project", result.stderr)
            self.assertNotIn("fit_loaded", result.stdout)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_training_weights_balance_positive_types_without_changing_inputs(self):
        weights = positive_type_weights([0, 1, 1, 1, 1], ["(none)", "03", "03", "03", "05"])
        self.assertEqual(weights[0], 1.0)
        self.assertAlmostEqual(sum(weights[1:4]), weights[4])
        self.assertAlmostEqual(sum(weights[1:]), 4.0)
        with self.assertRaisesRegex(ValueError, "nonempty"):
            positive_type_weights([0, 1], ["(none)", "(none)"])

    def test_multiple_partitions_merge_same_quarter_before_history_and_audit_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fields = sorted(SOURCE_FEATURE_FIELDS | {"카드KEY", "가맹점KEY", "승인일자", "이상거래여부", "이상거래유형"})
            earlier = {name: "0" for name in fields}
            earlier.update(transaction("20230101", 100), 이상거래여부="0", 이상거래유형="")
            later = dict(earlier)
            later.update(transaction("20230102", 200), 이상거래여부="1", 이상거래유형="03")
            files = []
            for partition, rows in (("training", [later]), ("validation", [earlier, later])):
                folder = root / partition
                folder.mkdir()
                path = folder / "21-2_카드데이터_2023_1분기.csv"
                with path.open("w", encoding="utf-8", newline="") as source:
                    writer = csv.DictWriter(source, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
                files.append(path)
            audit = {}
            x, y, _, _ = stream_split(files, {name: {} for name in CATEGORICAL}, CardHistoryState(), fit=True, duplicate_audit=audit)
            self.assertEqual(y.tolist(), [0, 1])
            self.assertEqual(audit["source_rows"], 3)
            self.assertEqual(audit["exact_duplicate_rows_removed"], 1)
            self.assertEqual(audit["retained_rows"], 2)
            self.assertAlmostEqual(x[1, -len(CONTEXT_FEATURE_NAMES)], math.log1p(1), places=6)

    def test_identical_observed_inputs_with_opposite_labels_are_not_hidden(self):
        x = np.asarray([[1, math.nan], [1, math.nan], [1, math.nan], [2, 3]], dtype=np.float32)
        result = observed_vector_conflicts(x, [0, 1, 1, 0], ["(none)", "05", "17", "(none)"])
        self.assertEqual(result["mixed_label_vectors"], 1)
        self.assertEqual(result["positive_types_at_mixed_vectors"], {"05": 1, "17": 1})
        self.assertEqual(result["empirical_minimum_binary_errors_for_this_input_set"], 1)

    def test_subtype_ranking_is_not_reported_as_operating_recall(self):
        result = subtype_cohorts(np.asarray([[0], [0], [1], [1]]), [0, 0, 1, 1], [.01, .02, .10, .20], .5, ["(none)", "(none)", "05", "05"], ["통합승인금액_log"], {})
        group = result["subtypes"]["05"]
        self.assertEqual(group["type_vs_normal_average_precision"], 1.0)
        self.assertEqual(group["detected_at_global_development_threshold"], 0)

    def test_other_partition_labels_future_and_same_day_rows_do_not_leak_into_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fields = sorted(SOURCE_FEATURE_FIELDS | {"카드KEY", "가맹점KEY", "승인일자", "이상거래여부", "이상거래유형"})
            base = {name: "0" for name in fields}
            earlier = dict(base, **transaction("20240101", 100))
            target = dict(base, **transaction("20240102", 300))
            same_day = dict(base, **transaction("20240102", 1_000))
            future = dict(base, **transaction("20240103", 100_000))
            results = []
            for label in ("0", "1"):
                files = []
                for partition, rows in (("training", [dict(earlier, 이상거래여부=label), same_day, future]), ("validation", [earlier, target])):
                    folder = root / (partition + label)
                    folder.mkdir()
                    path = folder / "21-2_카드데이터_2024_1분기.csv"
                    with path.open("w", encoding="utf-8", newline="") as source:
                        writer = csv.DictWriter(source, fieldnames=fields)
                        writer.writeheader()
                        writer.writerows(rows)
                    files.append(path)
                flags = []
                x, _, _, _ = stream_split(files, {name: {} for name in CATEGORICAL}, CardHistoryState(), fit=False, duplicate_audit={}, target_files={files[1]}, target_flags=flags)
                selected = x[np.asarray(flags)]
                self.assertEqual(len(selected), 2)
                self.assertAlmostEqual(selected[-1, -len(CONTEXT_FEATURE_NAMES)], math.log1p(1), places=6)
                self.assertAlmostEqual(selected[-1, -len(CONTEXT_FEATURE_NAMES)+1], math.log1p(100), places=6)
                results.append(selected)
            np.testing.assert_equal(results[0], results[1])

    def test_hour_buckets_use_previous_hours_but_exclude_same_hour_order(self):
        history = CardHourHistoryState()
        day = ordinal_day("20240102")
        first = dict(transaction("20240102", 100), 승인시간대="09")
        second = dict(transaction("20240102", 200), 승인시간대="09")
        self.assertEqual(history.features_before_bucket(first, day, 9)[0], 0.0)
        self.assertEqual(history.features_before_bucket(second, day, 9)[0], 0.0)
        history.record_bucket([first, second], day, 9)
        next_row = dict(transaction("20240102", 300), 승인시간대="10")
        result = history.features_before_bucket(next_row, day, 10)
        self.assertAlmostEqual(result[0], math.log1p(2))
        self.assertEqual(result[-5], 1.0)
        self.assertAlmostEqual(result[-4], math.log1p(2))
        self.assertAlmostEqual(result[-3], math.log1p(2))
        self.assertAlmostEqual(result[-2], math.log1p(1))
        self.assertAlmostEqual(result[-1], math.log1p(2))
        with self.assertRaises(ValueError):
            history.features_before_bucket(first, day, 9)
        for value in ("24", "-1", "08.0", "", "０８"):
            with self.assertRaises(ValueError):
                approval_hour(value)

    def test_full_hour_stream_history_is_independent_of_other_partition_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fields = sorted(SOURCE_FEATURE_FIELDS | {"카드KEY", "가맹점KEY", "승인일자", "이상거래여부", "이상거래유형"})
            base = {name: "0" for name in fields}
            earlier = dict(base, **transaction("20240102", 100), 승인시간대="09")
            target = dict(base, **transaction("20240102", 300), 승인시간대="10")
            same_hour = dict(base, **transaction("20240102", 1_000), 승인시간대="10")
            future = dict(base, **transaction("20240102", 100_000), 승인시간대="11")
            snapshots = []
            for label in ("0", "1"):
                files = []
                for partition, rows in (("training", [future, same_hour, dict(earlier, 이상거래여부=label)]), ("validation", [earlier, target])):
                    folder = root / (partition + label)
                    folder.mkdir()
                    path = folder / "21-2_카드데이터_2024_1분기.csv"
                    with path.open("w", encoding="utf-8", newline="") as source:
                        writer = csv.DictWriter(source, fieldnames=fields)
                        writer.writeheader()
                        writer.writerows(rows)
                    files.append(path)
                flags = []
                x, _, _, _ = stream_split(files, {name: {} for name in CATEGORICAL}, CardHourHistoryState(), fit=False, duplicate_audit={}, target_files={files[1]}, target_flags=flags)
                selected = x[np.asarray(flags)]
                self.assertEqual(selected.shape[1], 17 + len(CONTEXT_FEATURE_NAMES) + len(HOUR_CONTEXT_FEATURE_NAMES))
                self.assertAlmostEqual(selected[-1, 17], math.log1p(1), places=6)
                self.assertAlmostEqual(selected[-1, -3], math.log1p(1), places=6)
                snapshots.append(selected)
            np.testing.assert_equal(snapshots[0], snapshots[1])


if __name__ == "__main__":
    unittest.main()
