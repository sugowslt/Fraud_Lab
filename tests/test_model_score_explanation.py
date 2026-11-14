import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from model_score_explanation import explain_score, make_normal_reference


class InteractionModel:
    def predict_proba(self, x):
        amount = (x[:, 0] > 0).astype(float)
        time = (x[:, 1] > 0).astype(float)
        score = 0.1 + 0.2 * amount + 0.4 * time + 0.2 * amount * time
        return np.column_stack((1 - score, score))


class ModelExplanationTests(unittest.TestCase):
    def test_exact_nonlinear_interaction_is_shared_and_reconstructs_score(self):
        reference = {"feature_names": ["amount_log", "time_bucket"], "values": [0, 0], "normal_fit_rows": 20}
        result = explain_score(InteractionModel(), {"amount_log": 1, "time_bucket": 1}, reference, 0.9)
        by_group = {item["group"]: item["contribution"] for item in result["groups"]}
        self.assertAlmostEqual(by_group["amount"], 0.3)
        self.assertAlmostEqual(by_group["transaction_conditions"], 0.5)
        self.assertAlmostEqual(result["baselineScore"], 0.1)
        self.assertLess(result["reconstructionError"], 1e-12)
        self.assertEqual(result["coalitionsEvaluated"], 4)

    def test_categorical_classifier_uses_original_category_paths(self):
        x = np.asarray([[amount, code] for amount in range(30) for code in range(4)], dtype=np.float32)
        y = np.asarray([int(code in (1, 3) and amount > 10) for amount, code in x])
        model = HistGradientBoostingClassifier(categorical_features=[1], min_samples_leaf=2, max_iter=40, random_state=42).fit(x, y)
        reference = make_normal_reference(x, y, ("amount_log", "fund_code"), (1,), chunk_rows=13)
        for amount, code in ((5, 2), (20, 1), (25, 3)):
            score = float(model.predict_proba([[amount, code]])[0, 1])
            result = explain_score(model, {"amount_log": amount, "fund_code": code}, reference, score)
            self.assertAlmostEqual(result["explainedScore"], score)
            self.assertLess(result["reconstructionError"], 1e-10)

    def test_reference_uses_all_normal_fit_rows_and_categorical_mode(self):
        x = np.asarray([[1, 0], [3, 2], [5, 2], [999, 3]], dtype=np.float32)
        reference = make_normal_reference(x, np.asarray([0, 0, 0, 1]), ("amount_log", "fund_code"), (1,), chunk_rows=1)
        self.assertEqual(reference["normal_fit_rows"], 3)
        self.assertEqual(reference["values"], [3, 2])

    def test_false_score_and_unknown_fields_cannot_produce_an_explanation(self):
        reference = {"feature_names": ["amount_log", "time_bucket"], "values": [0, 0], "normal_fit_rows": 1}
        with self.assertRaisesRegex(ValueError, "differs"):
            explain_score(InteractionModel(), {"amount_log": 1, "time_bucket": 1}, reference, 0.5)
        with self.assertRaisesRegex(ValueError, "contract"):
            explain_score(InteractionModel(), {"amount_log": 1, "label": 1}, reference)


if __name__ == "__main__":
    unittest.main()
