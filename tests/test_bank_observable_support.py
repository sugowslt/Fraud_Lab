import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_bank_observable_support as audit
import verify_bank_observable_support as independent


def event(day, kind, sender="s", bank="b", hour=0):
    return (day, "training", kind, bank, sender, "rbank", "r", hour)


class ObservableSupportTests(unittest.TestCase):
    def test_future_and_invalid_dates_rejected(self):
        for day in ("20240101", "20230230", "2023-0101", 20230101, "２０２３０１０１"):
            with self.subTest(day=day), self.assertRaises((ValueError, TypeError)):
                audit.check_date(day)

    def test_quarter_calendar_boundaries(self):
        self.assertEqual([audit.quarter(day) for day in ("20230331", "20230401", "20230930", "20231001")],
                         ["2023Q1", "2023Q2", "2023Q3", "2023Q4"])

    def test_missing_type_is_not_temporal_success(self):
        rows = [event("20210101", "1.0"), event("20210102", "1.0")]
        self.assertFalse(audit.chronological_support(rows)["feasible"])
        self.assertIsNone(independent.exhaustive_cuts(rows))

    def test_same_date_cannot_teach_then_validate_a_type(self):
        rows = [event("20210101", kind) for kind in audit.TYPES] * 2
        self.assertFalse(audit.chronological_support(rows)["feasible"])
        self.assertIsNone(independent.exhaustive_cuts(rows))

    def test_disjoint_type_time_support_prevents_complete_cut(self):
        rows = [event("20210101", kind) for kind in audit.TYPES if kind != "7.0"]
        rows += [event("20210105", kind) for kind in audit.TYPES if kind != "7.0"]
        rows += [event("20210108", "7.0"), event("20210109", "7.0")]
        self.assertFalse(audit.chronological_support(rows)["feasible"])
        self.assertIsNone(independent.exhaustive_cuts(rows))

    def test_earliest_cut_includes_first_later_date(self):
        rows = [event(day, kind) for day in ("20210101", "20210104", "20210108") for kind in audit.TYPES]
        result = audit.chronological_support(rows)
        self.assertEqual(result["earliest_cut"], "20210102")
        self.assertEqual(result["latest_cut"], "20210108")
        self.assertEqual(independent.exhaustive_cuts(rows), result["earliest_cut"])
        self.assertEqual(result["type_support_at_earliest_cut"]["7.0"]["development_positives"], 2)

    def test_bank_scoped_accounts_are_distinct(self):
        rows = [event("20210101", "5.0", bank="b1"), event("20210102", "5.0", bank="b2")]
        result = audit.support(rows)["5.0"]
        self.assertEqual(result["distinct_sender_accounts"], 2)
        self.assertEqual(result, independent.independent_support(rows)["5.0"])

    def test_shared_sender_does_not_count_as_new(self):
        rows = [event("20210101", kind) for kind in audit.TYPES]
        rows += [event("20210102", kind) for kind in audit.TYPES]
        result = audit.chronological_support(rows)["type_support_at_earliest_cut"]["4.0"]
        self.assertEqual(result["shared_sender_accounts"], 1)
        self.assertEqual(result["development_new_sender_accounts"], 0)

    def test_normal_rows_preserved_and_zero_types_retained(self):
        daily = [["20211231", "training", 0, "", 500], ["20211231", "validation", 1, "5.0", 2],
                 ["20220101", "training", 1, "7.0", 3]]
        result = audit.population(daily, end="20211231")
        self.assertEqual(result["rows"], 502)
        self.assertEqual(result["positives"], 2)
        self.assertEqual(result["positive_types"]["7.0"], 0)
        counter = {tuple(row[:-1]): row[-1] for row in daily}
        self.assertEqual(result, independent.independent_population(counter, upper="20211231"))

    def test_dates_buckets_and_duplicates_are_separate_counts(self):
        rows = [event("20210101", "5.0"), event("20210101", "5.0"), event("20210101", "5.0", hour=3)]
        result = audit.support(rows)["5.0"]
        self.assertEqual((result["rows"], result["distinct_dates"], result["distinct_date_buckets"]), (3, 1, 2))


if __name__ == "__main__":
    unittest.main()
