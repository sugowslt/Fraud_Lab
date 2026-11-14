import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
from tabular_preprocessing import TabularPreprocessor


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.num = np.array([[1., np.nan], [3., np.nan], [5., np.nan]])
        self.cat = [['A'], ['B'], [None]]
        self.pre = TabularPreprocessor(['amount', 'history'], ['channel']).fit(self.num, self.cat)

    def test_unseen_missing_and_mask_are_distinct(self):
        values, codes = self.pre.transform([[np.nan, 4.], [9., np.nan]], [['NEW'], ['']])
        np.testing.assert_array_equal(codes, [[0], [1]])
        np.testing.assert_array_equal(values[:, 2:], [[1, 0], [0, 1]])
        self.assertEqual(values[0, 0], 0.)
        self.assertEqual(self.pre.category_cardinalities, [4])

    def test_future_values_never_refit_statistics(self):
        before = copy.deepcopy(self.pre.state)
        self.pre.transform([[100000., 9.]], [['FUTURE']])
        self.assertEqual(before, self.pre.state)
        self.assertEqual(self.pre.state['medians'], [3., 0.])
        with self.assertRaises(ValueError):
            self.pre.fit(self.num, self.cat)

    def test_json_roundtrip_matches_numerical_and_category_outputs(self):
        test_root = Path(__file__).resolve().parents[1]/'data/work-state/preprocessing-tests'
        test_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=test_root) as folder:
            path = Path(folder)/'preprocessing.json'
            self.pre.save(path)
            restored = TabularPreprocessor.load(path)
            expected = self.pre.transform(self.num, self.cat)
            actual = restored.transform(self.num, self.cat)
            for a,b in zip(expected, actual):
                np.testing.assert_array_equal(a,b)

    def test_invalid_numeric_and_feature_width_fail(self):
        for values in ([[float('inf'), 0.]], [[1e300, 0.]], [[1.]]):
            with self.assertRaises(ValueError):
                self.pre.transform(values, [['A']])

    def test_empty_split_and_duplicate_names_fail(self):
        with self.assertRaises(ValueError):
            TabularPreprocessor(['same'], ['same'])
        with self.assertRaises(ValueError):
            TabularPreprocessor(['x'], []).fit(np.empty((0,1)), np.empty((0,0)))

    def test_label_metadata_and_raw_ids_are_rejected(self):
        for name in ('이상거래여부', '이상거래유형', '이상거래설명', '카드KEY', '출금계좌일련번호', '승인SEQ'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                TabularPreprocessor([name], [])

    def test_encoded_path_matches_raw_path_and_does_not_mutate_codebook(self):
        mappings = copy.deepcopy(self.pre.state['category_mappings'])
        encoded_pre = TabularPreprocessor(['amount', 'history'], ['channel']).fit_encoded(self.num, mappings)
        mappings[0]['FUTURE'] = 99
        raw = self.pre.transform([[9., np.nan], [np.nan, 2.]], [['NEW'], ['']])
        encoded = encoded_pre.transform_encoded([[9., np.nan], [np.nan, 2.]], np.array([[0], [1]], dtype=np.uint32))
        self.assertEqual(encoded_pre.state, self.pre.state)
        for expected, actual in zip(raw, encoded, strict=True):
            np.testing.assert_array_equal(expected, actual)

    def test_encoded_codes_and_mappings_obey_training_contract(self):
        for bad in (np.array([[-1]]), np.array([[4]]), np.array([[2.5]]), np.array([[2, 3]])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.pre.transform_encoded([[1., 2.]], bad)
        with self.assertRaises(ValueError):
            TabularPreprocessor(['amount', 'history'], ['channel']).fit_encoded(self.num, [{'A':3}])

    def test_direct_fractional_input_matches_float32_export_before_normalization(self):
        pre = TabularPreprocessor(['x'], []).fit([[10.],[11.],[12.]], np.empty((3,0),dtype=object))
        direct = pre.transform([[10.123456789]], np.empty((1,0),dtype=object))[0]
        exported = pre.transform_encoded(np.array([[10.123456789]],dtype=np.float32),
                                         np.empty((1,0),dtype=np.int64))[0]
        np.testing.assert_array_equal(direct, exported)


if __name__ == '__main__':
    unittest.main()
