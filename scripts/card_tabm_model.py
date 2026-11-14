"""Exact frozen inference model class; no training functions."""
import warnings
import torch
from tabm import TabM
from rtdl_num_embeddings import PiecewiseLinearEmbeddings

class FraudTabM(torch.nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.k = spec['k']
        # asinh is also applied at inference: no model-specific server shortcut.
        # The explicit constant intervals are recorded in model_spec.json.
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='.*just two bin edges.*')
            embeddings = PiecewiseLinearEmbeddings(
                [torch.tensor(b, dtype=torch.float32) for b in spec['bins']],
                spec['d_embedding'], activation=False, version='B')
        self.tabm = TabM.make(n_num_features=spec['n_num_features'],
                              cat_cardinalities=spec['cat_cardinalities'], d_out=2,
                              num_embeddings=embeddings, k=spec['k'],
                              n_blocks=spec['n_blocks'], d_block=spec['d_block'],
                              dropout=spec['dropout'])

    def forward(self, numbers, categories):
        return self.tabm(torch.asinh(numbers), categories)
