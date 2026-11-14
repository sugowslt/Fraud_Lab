"""Small pure tests; no transaction data, training runs or released artifacts."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.special import ndtri

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bank_copula_normal import CopulaNormal, gaussian_rank_transform
from bank_normal_profile import upper_tail


def fixture():
    rng = np.random.default_rng(17)
    values = rng.normal(size=(90, 8))
    contexts = np.column_stack((np.arange(90) % 3, np.arange(90) % 2, np.arange(90) % 2))
    labels = np.zeros(90, dtype=np.int64)
    labels[::9] = 1
    return values, contexts, labels


class GaussianRankTests(unittest.TestCase):
    def test_exact_midrank_ties_outside_and_chunk_order(self):
        reference = np.array([[1., 7.], [1., 7.], [3., 7.], [4., 7.]])
        values = np.array([[0., 6.], [1., 7.], [2., 8.], [4., 7.], [9., 7.]])
        expected = ndtri(np.array([[.1, .1], [.3, .5], [.5, .9], [.8, .5], [.9, .5]]))
        np.testing.assert_array_equal(gaussian_rank_transform(reference, values, chunk_rows=2), expected)

    def test_rank_rejects_unsorted_and_nonfinite(self):
        for reference in (np.array([[2.], [1.]]), np.array([[np.nan]]), np.empty((0, 1))):
            with self.assertRaises(ValueError):
                gaussian_rank_transform(reference, np.array([[1.]]))


class CopulaNormalTests(unittest.TestCase):
    def test_only_normal_rows_all_used_and_alignment_preserved(self):
        values, contexts, labels = fixture()
        model = CopulaNormal().fit(values, contexts, labels)
        self.assertEqual(model.fit_rows, 90)
        self.assertEqual(model.normal_rows, 80)
        self.assertEqual(sum(model.cold_counts.values()), 80)
        self.assertEqual(sum(model.context_counts.values()), 80)
        self.assertEqual(sum(len(g.reference) for g in model.groups.values()), 80)
        changed = values.copy()
        changed[labels == 1] = 1e8
        other = CopulaNormal().fit(changed, contexts, labels)
        for cold in model.globals:
            np.testing.assert_array_equal(model.globals[cold].covariance, other.globals[cold].covariance)
            np.testing.assert_array_equal(model.marginals[cold], other.marginals[cold])
        for cold in model.globals:
            original = values[(labels == 0) & (contexts[:, 2] == cold)][:, model._dimensions(cold)]
            ranked = gaussian_rank_transform(model.marginals[cold], original)
            expected = ranked.T @ ranked / len(ranked) - np.outer(ranked.mean(0), ranked.mean(0))
            expected += np.eye(ranked.shape[1]) * .001
            np.testing.assert_allclose(model.globals[cold].covariance, expected, rtol=0, atol=1e-15)

    def test_context_shrinks_first_and_second_moments(self):
        values, contexts, labels = fixture()
        model = CopulaNormal().fit(values, contexts, labels)
        normal = labels == 0
        for key, group in model.groups.items():
            partition = normal & (contexts[:, 2] == key[2])
            ranked = gaussian_rank_transform(model.marginals[key[2]], values[partition][:, model._dimensions(key[2])])
            local = ranked[np.all(contexts[partition] == key, axis=1)]
            weight = len(local) / (len(local) + 500)
            mean = weight * local.mean(0) + (1 - weight) * ranked.mean(0)
            second = weight * (local.T @ local / len(local)) + (1 - weight) * (ranked.T @ ranked / len(ranked))
            expected = second - np.outer(mean, mean) + np.eye(len(mean)) * .001
            np.testing.assert_allclose(group.mean, mean, rtol=0, atol=1e-15)
            np.testing.assert_allclose(group.covariance, expected, rtol=0, atol=1e-15)

    def test_cold_ignores_personal_in_fit_and_score(self):
        values, contexts, labels = fixture()
        model = CopulaNormal().fit(values, contexts, labels)
        changed = values.copy()
        cold = contexts[:, 2] == 1
        changed[np.ix_(cold, [5, 6, 7])] = 1e6
        other = CopulaNormal().fit(changed, contexts, labels)
        np.testing.assert_array_equal(model.globals[1].covariance, other.globals[1].covariance)
        before = model.score(values[cold], contexts[cold])[0]
        after = model.score(changed[cold], contexts[cold])[0]
        np.testing.assert_array_equal(before, after)
        self.assertEqual(model.globals[1].mean.shape, (5,))
        self.assertEqual(model.globals[0].mean.shape, (8,))

    def test_unknown_and_missing_context_use_same_cold_global(self):
        values, contexts, labels = fixture()
        model = CopulaNormal().fit(values, contexts, labels)
        queries = values[:4] + .037
        unknown = np.array([[100, 3, 0], [-1, 0, 0], [np.nan, 1, 1], [100, np.inf, 1]])
        scores, coverage = model.score(queries, unknown)
        self.assertEqual(coverage, {"rows": 4, "global_fallback_rows": 4, "context_matched_rows": 0, "cold_start_rows": 2})
        for i, key in enumerate(unknown):
            cold = int(key[2])
            ranked = gaussian_rank_transform(model.marginals[cold], queries[i:i+1, model._dimensions(cold)])
            global_ = model.globals[cold]
            white = np.linalg.solve(global_.cholesky, (ranked - global_.mean).T)
            distance = np.sqrt(np.sum(white ** 2, axis=0))
            expected = -np.log(upper_tail(global_.reference, distance))[0]
            self.assertAlmostEqual(scores[i], expected, places=14)

    def test_context_tail_mix_uses_group_reference_and_population(self):
        values, contexts, labels = fixture()
        model = CopulaNormal().fit(values, contexts, labels)
        queries = values[:6] + .037
        scores, coverage = model.score(queries, contexts[:6])
        self.assertEqual(coverage["context_matched_rows"], 6)
        for i, key in enumerate(contexts[:6]):
            ranked = gaussian_rank_transform(model.marginals[int(key[2])], queries[i:i+1, model._dimensions(key[2])])
            group, global_ = model.groups[tuple(key)], model.globals[int(key[2])]
            tails = []
            for ellipse in (group, global_):
                white = np.linalg.solve(ellipse.cholesky, (ranked - ellipse.mean).T)
                tails.append(upper_tail(ellipse.reference, np.sqrt(np.sum(white ** 2, axis=0)))[0])
            weight = len(group.reference) / (len(group.reference) + 500)
            self.assertAlmostEqual(scores[i], -np.log(weight * tails[0] + (1-weight) * tails[1]), places=14)

    def test_absent_cold_partition_fails_without_invented_history(self):
        values, contexts, labels = fixture()
        warm = contexts[:, 2] == 0
        model = CopulaNormal().fit(values[warm], contexts[warm], labels[warm])
        with self.assertRaisesRegex(ValueError, "No normal training history"):
            model.score(values[:1], np.array([[0, 0, 1]]))

    def test_original_correlation_changes_joint_normality_with_identical_marginals(self):
        n = 200
        ramp = np.linspace(-3, 3, n)
        paired = np.zeros((n, 8))
        paired[:, :2] = ramp[:, None]
        permuted = paired.copy()
        permuted[:, 1] = np.random.default_rng(23).permutation(ramp)
        context = np.tile([0, 0, 0], (n, 1))
        labels = np.zeros(n)
        joint = CopulaNormal().fit(paired, context, labels)
        independent = CopulaNormal().fit(permuted, context, labels)
        np.testing.assert_array_equal(joint.marginals[0], independent.marginals[0])
        self.assertGreater(joint.globals[0].covariance[0, 1], .8)
        self.assertLess(abs(independent.globals[0].covariance[0, 1]), .2)
        query = np.zeros((1, 8))
        query[0, :2] = [1., -1.]
        self.assertGreater(joint.score(query, context[:1])[0][0], independent.score(query, context[:1])[0][0] + 1)

    def test_constant_features_finite_nonnegative_and_empty_queries(self):
        values = np.ones((8, 8))
        context = np.tile([0, 1, 0], (8, 1))
        model = CopulaNormal().fit(values, context, np.zeros(8))
        scores = model.score(np.array([np.ones(8), np.full(8, 100.)]), context[:2])[0]
        self.assertTrue(np.isfinite(scores).all())
        self.assertTrue((scores >= 0).all())
        self.assertEqual(scores[0], 0)
        empty, coverage = model.score(np.empty((0, 8)), np.empty((0, 3)))
        self.assertEqual(empty.shape, (0,))
        self.assertEqual(coverage["rows"], 0)

    def test_numeric_serialization_exact_and_strict_validation(self):
        values, contexts, labels = fixture()
        model = CopulaNormal().fit(values, contexts, labels)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "copula.npz"
            model.save(path)
            loaded = CopulaNormal.load(path)
            np.testing.assert_array_equal(model.score(values, contexts)[0], loaded.score(values, contexts)[0])
            self.assertEqual(loaded.cold_counts, model.cold_counts)
            self.assertEqual(loaded.context_counts, model.context_counts)
            with np.load(path, allow_pickle=False) as archive:
                contents = {key: archive[key].copy() for key in archive.files}
                self.assertTrue(all(array.dtype.kind in "ifuU" for array in contents.values()))
            corruptions = []
            covariance = contents["cold_0_covariance"].copy()
            covariance[0, 0] = -1
            corruptions.append(("cold_0_covariance", covariance))
            cholesky = contents["cold_0_cholesky"].copy()
            cholesky[0, 1] = .1
            corruptions.append(("cold_0_cholesky", cholesky))
            reference = contents["cold_0_reference"].copy()[::-1]
            corruptions.append(("cold_0_reference", reference))
            metadata = json.loads(str(contents["metadata"]))
            metadata["normal_rows"] += 1
            corruptions.append(("metadata", np.asarray(json.dumps(metadata))))
            metadata = json.loads(str(contents["metadata"]))
            metadata["group_count"] += 1
            corruptions.append(("metadata", np.asarray(json.dumps(metadata))))
            metadata = json.loads(str(contents["metadata"]))
            metadata["features"] = ["id"] + metadata["features"][1:]
            corruptions.append(("metadata", np.asarray(json.dumps(metadata))))
            corruptions.append(("extra", np.array([1.])))
            for key, corrupted in corruptions:
                with self.subTest(field=key):
                    np.savez(path, **{**contents, key: corrupted})
                    with self.assertRaises(ValueError):
                        CopulaNormal.load(path)

    def test_rejects_invalid_shapes_flags_categories_and_labels(self):
        values, contexts, labels = fixture()
        cases = [(values[:, :7], contexts, labels), (values, contexts, labels[:, None]),
                 (values, contexts, np.full(90, 2)), (values, contexts, np.ones(90))]
        for column, invalid in ((0, .5), (0, -2), (2, -1), (2, np.nan)):
            changed = contexts.astype(float)
            changed[0, column] = invalid
            cases.append((values, changed, labels))
        for candidate in cases:
            with self.subTest(shape=candidate[0].shape):
                with self.assertRaises(ValueError):
                    CopulaNormal().fit(*candidate)


if __name__ == "__main__":
    unittest.main()
