import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import experiment_bank_peer_context as experiment


class PeerTrainingTest(unittest.TestCase):
    def data(self):
        return (np.zeros((2, 142), np.float32), np.array([0, 1]), np.array([b'0', b'1']),
                np.ones((2, 142), np.float32), np.array([1, 0]), np.array([b'2', b'0']),
                np.array([100, 200]), {'verified_rows': 4})

    def test_extension_retains_control_and_uses_exact_temporal_rows(self):
        source = self.data()
        extra = np.arange(6 * 52, dtype=np.float32).reshape(6, 52)
        actual = experiment.augment(source, extra, 2, 4)
        self.assertEqual(actual[0].shape, (2, 194))
        self.assertEqual(actual[3].shape, (2, 194))
        np.testing.assert_array_equal(actual[0][:, :142], source[0])
        np.testing.assert_array_equal(actual[0][:, 142:], extra[:2])
        np.testing.assert_array_equal(actual[3][:, 142:], extra[2:4])
        for index in (1, 2, 4, 5, 6, 7): self.assertIs(actual[index], source[index])

    def test_gaps_or_wrong_feature_shape_are_rejected(self):
        extra = np.zeros((6, 52), np.float32)
        for start, end in ((3, 5), (2, 5), (-1, 1)):
            with self.assertRaises(ValueError): experiment.augment(self.data(), extra, start, end)
        with self.assertRaises(ValueError): experiment.augment(self.data(), extra[:, :51], 2, 4)

    def test_nonfinite_future_rows_do_not_enter_fit_or_development(self):
        extra = np.zeros((6, 52), np.float32); extra[5, 0] = np.nan
        experiment.augment(self.data(), extra, 2, 4)
        extra[3, 0] = np.nan
        with self.assertRaises(ValueError): experiment.augment(self.data(), extra, 2, 4)

    def test_cache_identity_cannot_be_replaced_by_a_small_fold_count(self):
        parent = {'rows': 6, 'ordered_source_identity_sha256': 'same'}
        meta = {'rows': 6, 'shape': [6, 52], 'ordered_source_identity_sha256': 'same',
                'all_available_past_used': True, 'no_2024_rows_read': True,
                'signature': {'parent_history': parent}}
        with patch.object(experiment.builder, 'signature', return_value=meta['signature']):
            experiment.validate_cache(meta)
            for field, bad in (('rows', 4), ('ordered_source_identity_sha256', 'new'),
                               ('all_available_past_used', False), ('no_2024_rows_read', False)):
                changed = copy.deepcopy(meta); changed[field] = bad
                with self.assertRaises(ValueError): experiment.validate_cache(changed)


if __name__ == '__main__': unittest.main()
