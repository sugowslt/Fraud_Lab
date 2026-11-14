import json
from pathlib import Path
from statistics import NormalDist
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from bank_peer_normal import PeerNormal, CONFIGURATIONS, FEATURES


def fixture(configuration='peer-normal18'):
    n, d = 8, len(CONFIGURATIONS[configuration])
    x = np.zeros((n, d), dtype=np.float64)
    for j, name in enumerate(CONFIGURATIONS[configuration]):
        x[:, j] = np.array([.1, .1, .3, .7, .8, .2, .4, .6]) if 'percentile' in name else np.arange(n) * (j + 1) / 10
    current = [j for j, name in enumerate(CONFIGURATIONS[configuration]) if 'current' in name]
    x[:, current[-1]] = 1 - x[:, current[0]]
    contexts = np.array([[0, 1, 0]] * 4 + [[3, 2, 1]] * 4)
    flags = np.array([[0, 0, 0, 0]] * 4 + [[1, 1, 0, 0]] * 4)
    y = np.array([0, 0, 0, 1, 0, 0, 0, 0])
    return x, contexts, flags, y


def manual_rank(reference, query):
    normal = NormalDist()
    return np.array([[normal.inv_cdf((np.count_nonzero(reference[:, j] < value)
                                     + .5 * np.count_nonzero(reference[:, j] == value) + .5)
                                    / (len(reference) + 1)) for j, value in enumerate(row)] for row in query])


def manual_ellipse(z, mean, second, ridge):
    covariance = second - np.outer(mean, mean) + np.eye(z.shape[1]) * ridge
    delta = z - mean
    distances = np.sqrt(np.sum(delta * np.linalg.solve(covariance, delta.T).T, axis=1))
    return covariance, distances


class PeerNormalTests(unittest.TestCase):
    def test_fallback_rank_covariance_and_tail_match_independent_hand_calculation(self):
        x, c, f, y = fixture()
        model = PeerNormal().fit(x, c, f, y)
        reference = x[y == 0][:, model.current_dimensions]
        z = manual_rank(reference, reference)
        mean = z.mean(axis=0)
        second = z.T @ z / len(z)
        covariance, distances = manual_ellipse(z, mean, second, .001)
        np.testing.assert_allclose(model.fallback.mean, mean, atol=1e-14)
        np.testing.assert_allclose(model.fallback.covariance, covariance, atol=1e-14)
        np.testing.assert_allclose(model.fallback.reference, np.sort(distances), rtol=1e-10)
        # Joint rows keep their inverse relationship; sorting columns as rows would reverse this sign.
        self.assertLess(model.fallback.covariance[0, -1], 0)
        query = x[[0, 4]].copy()
        query[:, model.current_dimensions] = np.array([.45, .95])[:, None]
        query[:, model.current_dimensions[-1]] = [.55, .05]
        zq = manual_rank(reference, query[:, model.current_dimensions])
        _, dq = manual_ellipse(zq, mean, second, .001)
        tails = np.array([(len(distances) - np.count_nonzero(distances < q) + 1) / (len(distances) + 1) for q in dq])
        scores, info = model.score(query, c[[0, 4]], np.ones((2, 4)))
        np.testing.assert_allclose(scores, -np.log(tails), atol=1e-12)
        self.assertEqual(info['unseen_partition_fallback_rows'], 2)

    def test_local_moments_and_tail_mix_match_manual_calculation(self):
        x, c, f, y = fixture()
        f[:] = 0
        model = PeerNormal().fit(x, c, f, y)
        normal_x = x[y == 0]
        normal_c = c[y == 0]
        z = manual_rank(normal_x, normal_x)
        mean, second = z.mean(axis=0), z.T @ z / len(z)
        local_z = z[normal_c[:, 0] == 0]
        w = len(local_z) / (len(local_z) + 500)
        local_mean = w * local_z.mean(axis=0) + (1 - w) * mean
        local_second = w * (local_z.T @ local_z / len(local_z)) + (1 - w) * second
        covariance, local_dist = manual_ellipse(local_z, local_mean, local_second, .001)
        local = model.groups[(0, 0, 1, 0)]
        np.testing.assert_allclose(local.mean, local_mean, atol=1e-14)
        np.testing.assert_allclose(local.covariance, covariance, atol=1e-14)
        zq = manual_rank(normal_x, x[[3]])
        _, global_dist = manual_ellipse(z, mean, second, .001)
        _, gd = manual_ellipse(zq, mean, second, .001)
        _, ld = manual_ellipse(zq, local_mean, local_second, .001)
        tail = w * (len(local_dist) - np.count_nonzero(local_dist < ld[0]) + 1) / (len(local_dist) + 1)
        tail += (1 - w) * (len(global_dist) - np.count_nonzero(global_dist < gd[0]) + 1) / (len(global_dist) + 1)
        np.testing.assert_allclose(model.score(x[[3]], c[[3]], f[[3]])[0], [-np.log(tail)], atol=1e-12)

    def test_missing_references_do_not_become_zero_normal_evidence(self):
        x, c, f, y = fixture()
        model = PeerNormal().fit(x, c, f, y)
        query = x[[4]].copy()
        score = model.score(query, c[[4]], f[[4]])[0]
        query[:, :6] = [-1000, 2000, -3000, 4000, -5000, 6000]
        np.testing.assert_array_equal(score, model.score(query, c[[4]], f[[4]])[0])
        self.assertEqual(len(model.dimensions(3)), 12)
        self.assertEqual(len(model.dimensions(15)), 6)

    def test_unseen_context_uses_partition_global_and_reports_every_row_once(self):
        x, c, f, y = fixture()
        model = PeerNormal().fit(x, c, f, y)
        context = c[:3].copy()
        context[1, 1] = 99
        context[2, 0] = np.nan if context.dtype.kind == 'f' else -1
        query = x[:3].copy()
        query[1, :12] += .05
        query[1, model.current_dimensions] = .35
        scores, info = model.score(query, context, f[:3])
        self.assertEqual((info['context_matched_rows'], info['context_global_fallback_rows'], info['unseen_partition_fallback_rows']), (1, 2, 0))
        global_ = model.globals[0]
        # Use the exact partition normal population, including all its ties.
        partition = x[(y == 0) & (f[:, 0] == 0)]
        z = manual_rank(partition, query[[1]])
        _, dist = manual_ellipse(z, global_.mean, global_.covariance + np.outer(global_.mean, global_.mean) - np.eye(18) * .001, .001)
        tail = (len(global_.reference) - np.count_nonzero(global_.reference < dist[0]) + 1) / (len(global_.reference) + 1)
        np.testing.assert_allclose(scores[1], -np.log(tail), atol=1e-12)

    def test_positive_rows_cannot_enter_normal_references_and_every_normal_is_used(self):
        x, c, f, y = fixture()
        first = PeerNormal().fit(x, c, f, y)
        changed = x.copy()
        changed[y == 1, :12] = 1e12
        second = PeerNormal().fit(changed, c, f, y)
        self.assertEqual((first.fit_rows, first.normal_rows), (8, 7))
        self.assertEqual(sum(first.partition_counts.values()), 7)
        self.assertEqual(sum(first.context_counts.values()), 7)
        np.testing.assert_array_equal(first.score(x, c, f)[0], second.score(x, c, f)[0])

    def test_amount_free_configuration_uses_twelve_inputs_and_four_for_fallback(self):
        x, c, f, y = fixture('peer-normal12-no-amount')
        model = PeerNormal('peer-normal12-no-amount').fit(x, c, f, y)
        self.assertEqual(len(model.features), 12)
        self.assertEqual(len(model.dimensions(15)), 4)
        self.assertFalse(any('amount' in name for name in model.features))
        self.assertTrue(np.isfinite(model.score(x, c, np.ones((8, 4)))[0]).all())

    def test_constant_and_single_normal_rows_have_finite_tied_scores(self):
        x, c, f, y = fixture()
        model = PeerNormal().fit(x[:1], c[:1], f[:1], y[:1])
        scores, _ = model.score(x[:2], c[:2], f[:2])
        self.assertTrue(np.isfinite(scores).all())
        self.assertEqual(scores[0], 0)

    def test_fit_row_permutation_preserves_joint_scores(self):
        x, c, f, y = fixture()
        order = np.array([7, 4, 0, 3, 6, 1, 5, 2])
        first = PeerNormal().fit(x, c, f, y)
        second = PeerNormal().fit(x[order], c[order], f[order], y[order])
        np.testing.assert_allclose(first.score(x, c, f)[0], second.score(x, c, f)[0], atol=1e-10)

    def test_invalid_values_flags_labels_and_categories_fail(self):
        x, c, f, y = fixture()
        for flags in (f[:, :3], f + 2, f.astype(float) + .5, f.astype(str)):
            with self.assertRaises(ValueError): PeerNormal().fit(x, c, flags, y)
        for labels in (np.ones(8), y[:-1], y + 2, y.astype(str)):
            with self.assertRaises(ValueError): PeerNormal().fit(x, c, f, labels)
        for column, value in ((0, np.nan), (17, 1.1), (17, -.1)):
            bad = x.copy(); bad[0, column] = value
            with self.assertRaises(ValueError): PeerNormal().fit(bad, c, f, y)
        bad = c.astype(float); bad[0, 1] = .5
        with self.assertRaises(ValueError): PeerNormal().fit(x, bad, f, y)
        with self.assertRaises(ValueError): PeerNormal().score(x, c, f)

    def test_interruption_does_not_publish_partial_fit(self):
        x, c, f, y = fixture()
        model = PeerNormal()
        def stop(event):
            if event['stage'] == 'peer_normal_partition_fit_started': raise InterruptedError('test requested stop')
        with self.assertRaises(InterruptedError): model.fit(x, c, f, y, stop)
        self.assertIsNone(model.fallback)

    def test_numeric_artifact_reload_preserves_full_score_and_fallback_counts(self):
        x, c, f, y = fixture()
        model = PeerNormal().fit(x, c, f, y)
        f[-1] = 1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.npz'
            model.save(path)
            restored = PeerNormal.load(path)
            expected, info = model.score(x, c, f)
            actual, actual_info = restored.score(x, c, f)
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(actual_info, info)
            with np.load(path, allow_pickle=False) as data:
                self.assertTrue(all(data[k].dtype.kind != 'O' for k in data.files))

    def test_tampered_artifact_counts_schema_covariance_and_fields_are_rejected(self):
        x, c, f, y = fixture()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.npz'
            PeerNormal().fit(x, c, f, y).save(path)
            with np.load(path, allow_pickle=False) as original:
                arrays = {k: original[k].copy() for k in original.files}
            for change in ('count', 'schema', 'covariance', 'extra', 'duplicate_keys', 'dtype', 'unsorted'):
                altered = {k: v.copy() for k, v in arrays.items()}
                if change in ('count', 'schema'):
                    meta = json.loads(str(altered['metadata']))
                    if change == 'count': meta['normal_rows'] += 1
                    else: meta['features'][0] = 'amount_log'
                    altered['metadata'] = np.asarray(json.dumps(meta))
                elif change == 'covariance': altered['fallback_covariance'][0, 0] = -1
                elif change == 'extra': altered['unexpected'] = np.zeros(1)
                elif change == 'duplicate_keys': altered['keys'][1] = altered['keys'][0]
                elif change == 'dtype': altered['fallback_marginal'] = altered['fallback_marginal'].astype(np.float32)
                else: altered['fallback_reference'] = altered['fallback_reference'][::-1]
                bad = Path(directory) / (change + '.npz')
                np.savez(bad, **altered)
                with self.assertRaises(ValueError): PeerNormal.load(bad)


if __name__ == '__main__':
    unittest.main()
