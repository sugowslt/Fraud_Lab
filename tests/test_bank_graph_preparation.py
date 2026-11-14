"""Small independent ledger fixtures for pooled labels and observed-only history."""

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_bank_contextual as v1
import train_bank_graph as graph
from bank_context_v2 import FEATURE_NAMES


class BankGraphPreparationTests(unittest.TestCase):
    def prepare(self, directory, future_training_label, **options):
        source = directory / "source"
        source.mkdir()
        (source / "manifest.json").write_text("[]", encoding="utf-8")
        (source / "mappings.json").write_text(json.dumps({"자금구분": {"0": 0}, "매체구분": {"2": 0}}), encoding="utf-8")
        database = source / "stage.sqlite"
        v1.prepare_stage(database, [])
        connection = sqlite3.connect(database)
        rows = [
            ("20230930", "training", "S", "R", "B", "B", "0", 100, 3, "2", 0, "", "2023Q3"),
            ("20230930", "validation", "A", "S", "B", "B", "0", 500, 0, "2", 1, "2.0", "2023Q3"),
            ("20231001", "validation", "S", "R", "B", "B", "0", 150, 3, "2", 0, "", "2023Q4"),
            ("20240101", "training", "S", "R", "B", "B", "0", 200, 3, "2", future_training_label, "2.0", "2024Q1"),
            ("20240101", "validation", "S", "R", "B", "B", "0", 300, 9, "2", 1, "2.0", "2024Q1"),
            ("20240102", "validation", "S", "R", "B", "B", "0", 400, 9, "2", 0, "", "2024Q1"),
        ]
        connection.executemany("INSERT INTO events VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        connection.commit()
        connection.close()
        cache = directory / "derived"
        with patch.object(v1, "CACHE", source), patch.object(v1, "files", return_value=[]), patch.object(graph, "CACHE", cache):
            metadata = graph.build_matrices(**options)
        return metadata, {name: np.load(cache / f"x_{name}.npy") for name in metadata["counts"]}, {
            name: np.load(cache / f"y_{name}.npy") for name in metadata["counts"]}

    def test_both_past_partitions_fit_but_future_training_only_observes_raw_history(self):
        with tempfile.TemporaryDirectory() as name:
            metadata, features, labels = self.prepare(Path(name), 1)
        self.assertEqual({"fit": 2, "tune": 1, "validation": 2}, metadata["counts"])
        self.assertEqual([0, 1], labels["fit"].tolist())
        self.assertEqual([0], labels["tune"].tolist())
        first_eval = dict(zip(FEATURE_NAMES, features["validation"][0]))
        next_eval = dict(zip(FEATURE_NAMES, features["validation"][1]))
        self.assertAlmostEqual(np.log1p(1), first_eval["graph_senderDayCount_log"], places=6)
        self.assertAlmostEqual(np.log1p(4), next_eval["sender_all_count_log"], places=6)

    def test_future_training_label_flip_never_changes_any_feature_or_fit_label(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            _, a, labels_a = self.prepare(Path(first), 0)
            _, b, labels_b = self.prepare(Path(second), 1)
        for name in a:
            self.assertTrue(np.array_equal(a[name], b[name]), name)
            self.assertTrue(np.array_equal(labels_a[name], labels_b[name]), name)

    def test_all_2024_preparation_scores_training_rows_but_preserves_official_validation_features(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            _, official, _ = self.prepare(Path(first), 1)
            metadata, all_rows, labels = self.prepare(Path(second), 1, include_all_2024=True, evaluation_only=True)
        self.assertEqual({"validation": 3}, metadata["counts"])
        self.assertEqual("training+validation", metadata["evaluation_partitions"])
        self.assertTrue(metadata["evaluation_only"])
        self.assertEqual([1, 1, 0], labels["validation"].tolist())
        self.assertTrue(np.array_equal(official["validation"], all_rows["validation"][[1, 2]]))


if __name__ == "__main__":
    unittest.main()
