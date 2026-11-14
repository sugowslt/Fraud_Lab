"""Portable, fit-only numerical and categorical preprocessing for TabM."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np


class TabularPreprocessor:
    VERSION = 'fraud-tabular-preprocessing-v1'
    FORBIDDEN_FEATURES = frozenset({
        '이상거래여부', '이상거래유형', '이상거래설명',
        '카드KEY', '가맹점KEY', '승인SEQ',
        '출금계좌일련번호', '입금계좌일련번호',
        '출금금융회사일련번호', '입금금융회사일련번호',
    })

    def __init__(self, numerical_names, categorical_names):
        self.numerical_names = list(numerical_names)
        self.categorical_names = list(categorical_names)
        names = self.numerical_names + self.categorical_names
        if len(set(names)) != len(names):
            raise ValueError('Feature names must be unique')
        if set(names) & self.FORBIDDEN_FEATURES:
            raise ValueError('Label metadata, raw identifiers and unverified event order cannot be model features')
        self.state = None

    def _numbers(self, numerical):
        num = np.asarray(numerical)
        # Preserve float32 memmaps instead of duplicating the full matrix as float64.
        if num.dtype.kind not in 'fiu':
            num = num.astype(np.float64)
        if num.ndim != 2 or num.shape[1] != len(self.numerical_names):
            raise ValueError('Numerical feature width/order contract mismatch')
        if np.isinf(num).any():
            raise ValueError('Infinite numerical input is invalid; use NaN for genuine missing values')
        # CSV exports are float32. Quantize direct/API inputs before centering as
        # well, so the same transaction cannot take a different numerical path.
        with np.errstate(over='ignore', invalid='ignore'):
            num = num.astype(np.float32, copy=False)
        if np.isinf(num).any():
            raise ValueError('Numerical input exceeds finite float32 range')
        return num

    def _arrays(self, numerical, categorical):
        num = self._numbers(numerical)
        cat = np.asarray(categorical, dtype=object)
        if cat.ndim != 2 or cat.shape != (len(num), len(self.categorical_names)):
            raise ValueError('Categorical feature width/order contract mismatch')
        if any(value is not None and not isinstance(value, str) for value in cat.flat):
            raise ValueError('Categorical values must be strings or None')
        return num, cat

    def fit(self, numerical, categorical):
        if self.state is not None:
            raise ValueError('Preprocessor is already fitted; create a fresh object for a new training split')
        num, cat = self._arrays(numerical, categorical)
        if len(num) == 0:
            raise ValueError('Training split is empty')
        mappings = []
        for i in range(len(self.categorical_names)):
            values = sorted({v for v in cat[:, i] if v is not None and v != ''})
            mappings.append({value: index+2 for index, value in enumerate(values)})
        return self.fit_encoded(num, mappings)

    def fit_encoded(self, numerical, training_category_mappings):
        """Fit numerical statistics on training rows using training-only codebooks.

        Callers must build the supplied codebooks from exactly those training
        rows. This avoids allocating millions of Python categorical objects.
        """
        if self.state is not None:
            raise ValueError('Preprocessor is already fitted')
        num = self._numbers(numerical)
        if not len(num):
            raise ValueError('Training split is empty')
        mappings = [dict(mapping) for mapping in training_category_mappings]
        if len(mappings) != len(self.categorical_names):
            raise ValueError('Category mapping width mismatch')
        for mapping in mappings:
            if (any(not isinstance(k, str) or k == '' for k in mapping)
                    or set(mapping.values()) != set(range(2, len(mapping)+2))):
                raise ValueError('Invalid training-only category mapping')
        medians, scales, all_missing = [], [], []
        for i, name in enumerate(self.numerical_names):
            observed = num[:, i][~np.isnan(num[:, i])]
            if len(observed):
                q1, median, q3 = np.quantile(observed, [0.25, 0.5, 0.75])
                scale = float(q3-q1)
                medians.append(float(median))
                scales.append(scale if scale > 0 else 1.0)
            else:
                medians.append(0.0)
                scales.append(1.0)
                all_missing.append(name)
        self.state = {'version': self.VERSION, 'numerical_names': self.numerical_names,
                      'categorical_names': self.categorical_names,
                      'medians': medians, 'scales': scales, 'category_mappings': mappings,
                      'all_missing_training_features': all_missing,
                      'training_rows': len(num), 'fit_scope': 'training_split_only',
                      'append_numerical_missing_masks': True}
        return self

    def transform(self, numerical, categorical):
        if self.state is None:
            raise ValueError('Fit on training data before transform')
        num, cat = self._arrays(numerical, categorical)
        values = self._transform_numbers(num)
        encoded = np.empty(cat.shape, dtype=np.int64)
        for i, mapping in enumerate(self.state['category_mappings']):
            encoded[:, i] = [1 if v is None or v == '' else mapping.get(v, 0) for v in cat[:, i]]
        return values, encoded

    def _transform_numbers(self, num):
        missing = np.isnan(num)
        medians = np.asarray(self.state['medians'])
        scales = np.asarray(self.state['scales'])
        with np.errstate(over='ignore', invalid='ignore'):
            values = (np.where(missing, medians, num)-medians)/scales
            values = np.concatenate([values, missing.astype(np.float64)], axis=1).astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError('Transformed input exceeds finite float32 range')
        return values

    def transform_encoded(self, numerical, categorical_codes):
        if self.state is None:
            raise ValueError('Preprocessor is not fitted')
        num = self._numbers(numerical)
        codes = np.asarray(categorical_codes)
        if codes.shape != (len(num), len(self.categorical_names)) or codes.dtype.kind not in 'iu':
            raise ValueError('Encoded category matrix contract mismatch')
        for i, cardinality in enumerate(self.category_cardinalities):
            if np.any(codes[:, i] < 0) or np.any(codes[:, i] >= cardinality):
                raise ValueError('Category code is outside its training contract')
        return self._transform_numbers(num), codes.astype(np.int64, copy=False)

    @property
    def category_cardinalities(self):
        if self.state is None:
            raise ValueError('Preprocessor is not fitted')
        return [len(mapping)+2 for mapping in self.state['category_mappings']]

    def save(self, path):
        if self.state is None:
            raise ValueError('Preprocessor is not fitted')
        Path(path).write_text(json.dumps(self.state, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

    @classmethod
    def load(cls, path):
        state = json.loads(Path(path).read_text(encoding='utf-8'))
        if state['version'] != cls.VERSION:
            raise ValueError('Unsupported preprocessing version')
        result = cls(state['numerical_names'], state['categorical_names'])
        if (len(state['medians']) != len(result.numerical_names)
                or len(state['scales']) != len(result.numerical_names)
                or len(state['category_mappings']) != len(result.categorical_names)
                or not all(np.isfinite(v) for v in state['medians'])
                or not all(np.isfinite(v) and v > 0 for v in state['scales'])):
            raise ValueError('Invalid preprocessing state')
        for mapping in state['category_mappings']:
            if set(mapping.values()) != set(range(2, len(mapping)+2)):
                raise ValueError('Invalid category index contract')
        result.state = state
        return result
