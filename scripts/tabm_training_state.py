"""Deterministic full-epoch sampling and portable TabM numeric binning."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import math
import numpy as np


@dataclass
class EpochCursor:
    rows: int
    batch_size: int
    seed: int
    epoch: int = 0
    offset: int = 0
    steps: int = 0
    processed_rows: int = 0

    def __post_init__(self):
        values = asdict(self)
        if any(type(v) is not int for v in values.values()):
            raise ValueError('Cursor values must be integers')
        if self.rows < 1 or self.batch_size < 1 or self.seed < 0 or self.epoch < 0:
            raise ValueError('Invalid sampler configuration')
        if not 0 <= self.offset <= self.rows:
            raise ValueError('Invalid sampler offset')
        if self.offset != self.rows and self.offset % self.batch_size:
            raise ValueError('Resume must be at a committed batch boundary')
        expected_steps = self.epoch * math.ceil(self.rows / self.batch_size)
        expected_steps += math.ceil(self.offset / self.batch_size)
        if self.steps != expected_steps or self.processed_rows != self.epoch*self.rows+self.offset:
            raise ValueError('Cursor counters disagree; refusing to skip/repeat rows')
        self._order_epoch = None
        self._order = None

    def peek(self):
        if self.offset == self.rows:
            return np.empty(0, dtype=np.int64)
        if self._order_epoch != self.epoch:
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed, self.epoch])))
            self._order = rng.permutation(self.rows)
            self._order_epoch = self.epoch
        return self._order[self.offset:min(self.offset+self.batch_size, self.rows)].copy()

    def commit(self, count):
        expected = min(self.batch_size, self.rows-self.offset)
        if expected < 1 or count != expected:
            raise ValueError('Commit exactly one successfully optimized batch')
        self.offset += count
        self.processed_rows += count
        self.steps += 1

    def finish_epoch(self):
        if self.offset != self.rows:
            raise ValueError('Cannot finish an incomplete epoch')
        self.epoch += 1
        self.offset = 0
        self._order = None
        self._order_epoch = None

    def state_dict(self):
        return asdict(self)


def fit_piecewise_bins(transformed_sample, n_bins=48):
    """Fit-only quantiles after asinh, with an explicit constant-feature interval.

    Constant-feature boundaries are a representation convention, not fabricated
    samples. No labels or later split values are used here.
    """
    x = np.asarray(transformed_sample, dtype=np.float32)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all() or n_bins < 2:
        raise ValueError('Finite fit-only numerical sample required')
    x = np.arcsinh(x)
    quantiles = np.quantile(x, np.linspace(0, 1, n_bins+1), axis=0).astype(np.float32)
    bins, constants = [], []
    for index in range(x.shape[1]):
        edges = np.unique(quantiles[:, index])
        if len(edges) == 1:
            center = float(edges[0])
            edges = np.asarray([center-0.5, center+0.5], dtype=np.float32)
            constants.append(index)
        if not np.all(np.diff(edges) > 0):
            raise ValueError('Numerical bin boundaries are not strictly increasing')
        bins.append(edges.tolist())
    return bins, constants
