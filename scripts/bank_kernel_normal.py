"""Full-past normal learning with Gaussian ranks and an approximate RBF SVM.

Scores are in-sample normal-reference tail surprisal, not fraud probabilities.
Cold rows never use personal-history dimensions. Numeric artifacts only.
"""
import json
from pathlib import Path
import numpy as np
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import SGDOneClassSVM
from bank_copula_normal import _finite_array, _keys, gaussian_rank_transform
from bank_normal_profile import FEATURES, PERSONAL, upper_tail

CHUNK = 32768


class KernelNormal:
    def __init__(self, shrinkage=500.0, nu=0.01, gamma=0.125,
                 components=256, epochs=5, seed=42):
        for value in (shrinkage, nu, gamma):
            if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
                raise ValueError('Invalid positive kernel parameter')
        if nu > 1 or any(type(x) is not int or x <= 0 for x in (components, epochs)) or type(seed) is not int:
            raise ValueError('Invalid kernel configuration')
        self.parameters = dict(shrinkage=float(shrinkage), nu=float(nu), gamma=float(gamma),
                               components=components, epochs=epochs, seed=seed)
        self.shrinkage = float(shrinkage)
        self.models, self.groups = {}, {}
        self.fit_rows = self.normal_rows = 0

    @staticmethod
    def dimensions(cold):
        return [i for i in range(len(FEATURES)) if not cold or i not in PERSONAL]

    def _embedding(self, values, keys, cold):
        model = self.models[cold]
        z = gaussian_rank_transform(model['marginals'], values[:, self.dimensions(cold)])
        parts = [z.astype(np.float32)]
        for column in (0, 1):
            vocabulary = model[f'vocabulary{column}']
            equal = keys[:, column, None] == vocabulary[None, :]
            # Explicit unknown category, with no numeric distance between codes.
            parts.extend([equal.astype(np.float32), (~equal.any(axis=1))[:, None].astype(np.float32)])
        x = np.concatenate(parts, axis=1)
        projected = x @ model['weights'] + model['phase']
        np.cos(projected, out=projected)
        projected *= np.sqrt(2.0 / self.parameters['components'])
        return projected

    def _raw(self, values, keys, cold):
        output = np.empty(len(values), dtype=np.float64)
        model = self.models[cold]
        for a in range(0, len(values), CHUNK):
            b = a + CHUNK
            output[a:b] = -(self._embedding(values[a:b], keys[a:b], cold) @ model['coef'] - model['offset'])
        if not np.isfinite(output).all():
            raise ValueError('Nonfinite kernel score')
        return output

    def fit(self, values, contexts, labels):
        values, keys, labels = _finite_array(values, 'Kernel values'), _keys(contexts), np.asarray(labels)
        if (labels.ndim != 1 or values.shape != (len(labels), len(FEATURES))
                or len(keys) != len(labels) or not np.isin(labels, [0, 1]).all()):
            raise ValueError('Invalid kernel training population')
        normal = labels == 0
        if not normal.any():
            raise ValueError('No past normal rows')
        self.fit_rows, self.normal_rows = len(labels), int(normal.sum())
        values, keys = values[normal], keys[normal]
        self.models, self.groups = {}, {}
        for cold in (0, 1):
            mask = keys[:, 2] == cold
            if not mask.any():
                continue
            x, k = values[mask], keys[mask]
            dimensions = self.dimensions(cold)
            model = {'marginals': np.sort(x[:, dimensions], axis=0)}
            model.update({f'vocabulary{c}': np.unique(k[:, c][k[:, c] >= 0]) for c in (0, 1)})
            width = len(dimensions) + sum(len(model[f'vocabulary{c}']) + 1 for c in (0, 1))
            sampler = RBFSampler(gamma=self.parameters['gamma'], n_components=self.parameters['components'],
                                 random_state=self.parameters['seed']).fit(np.zeros((1, width), dtype=np.float32))
            model.update(weights=sampler.random_weights_, phase=sampler.random_offset_)
            self.models[cold] = model
            learner = SGDOneClassSVM(nu=self.parameters['nu'], shuffle=True,
                                     random_state=self.parameters['seed'], average=True)
            for epoch in range(self.parameters['epochs']):
                for a in range(0, len(x), CHUNK):
                    learner.partial_fit(self._embedding(x[a:a+CHUNK], k[a:a+CHUNK], cold))
                print(json.dumps({'stage': 'kernel_epoch', 'cold': cold, 'epoch': epoch + 1,
                                  'epochs': self.parameters['epochs'], 'normal_rows': len(x)}), flush=True)
            if int(learner.t_) != 1 + len(x) * self.parameters['epochs']:
                raise ValueError('Kernel epochs omitted or duplicated rows')
            model.update(coef=learner.coef_.copy(), offset=learner.offset_.copy(),
                         observed_updates=int(learner.t_) - 1)
            embedding = self._embedding(x[:17], k[:17], cold)
            if not np.array_equal(embedding @ model['coef'] - model['offset'], learner.decision_function(embedding)):
                raise ValueError('Numeric kernel artifact differs from sklearn decisions')
            raw = self._raw(x, k, cold)
            model['reference'] = np.sort(raw)
            for key in np.unique(k, axis=0):
                group = tuple(map(int, key))
                self.groups[group] = np.sort(raw[(k == key).all(axis=1)])
        if sum(len(m['reference']) for m in self.models.values()) != self.normal_rows:
            raise ValueError('Kernel normal population differs')
        return self

    def score(self, values, contexts):
        values, keys = _finite_array(values, 'Kernel scoring values'), _keys(contexts)
        if values.shape != (len(keys), len(FEATURES)) or not self.models:
            raise ValueError('Invalid kernel scoring population')
        tails = np.empty(len(values)); fallback = 0
        for cold in np.unique(keys[:, 2]):
            cold = int(cold)
            if cold not in self.models:
                raise ValueError('No past normal rows in requested cold partition')
            indices = np.flatnonzero(keys[:, 2] == cold)
            k = keys[indices]; raw = self._raw(values[indices], k, cold)
            global_tail = upper_tail(self.models[cold]['reference'], raw)
            local_tail = global_tail.copy()
            for key in np.unique(k, axis=0):
                group = tuple(map(int, key)); mask = (k == key).all(axis=1)
                reference = self.groups.get(group) if (key >= 0).all() else None
                if reference is None:
                    fallback += int(mask.sum()); continue
                weight = len(reference) / (len(reference) + self.shrinkage)
                local_tail[mask] = weight * upper_tail(reference, raw[mask]) + (1-weight) * global_tail[mask]
            tails[indices] = local_tail
        result = -np.log(tails)
        if not np.isfinite(result).all() or np.any(result < 0):
            raise ValueError('Invalid kernel normality tails')
        return result, {'rows': len(keys), 'global_fallback_rows': fallback,
                        'context_matched_rows': len(keys)-fallback, 'cold_start_rows': int((keys[:,2] == 1).sum())}

    def save(self, path):
        arrays = {}; metadata = {'format': 1, 'features': list(FEATURES), 'parameters': self.parameters,
                                'fit_rows': self.fit_rows, 'normal_rows': self.normal_rows,
                                'cold': sorted(self.models), 'groups': [list(k) for k in sorted(self.groups)]}
        for cold, model in self.models.items():
            for name, value in model.items():
                arrays[f'm{cold}_{name}'] = np.asarray(value)
        for i, key in enumerate(sorted(self.groups)):
            arrays[f'g{i}'] = self.groups[key]
        arrays['metadata'] = np.array(json.dumps(metadata))
        path = Path(path); temporary = path.with_name(path.name + '.tmp')
        with temporary.open('wb') as stream:
            np.savez(stream, **arrays)
        temporary.replace(path)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data['metadata']))
            if meta['format'] != 1 or meta['features'] != list(FEATURES):
                raise ValueError('Invalid kernel artifact format')
            model = cls(**meta['parameters']); model.fit_rows, model.normal_rows = meta['fit_rows'], meta['normal_rows']
            if not (type(model.fit_rows) is int and type(model.normal_rows) is int
                    and 0 < model.normal_rows <= model.fit_rows):
                raise ValueError('Invalid kernel artifact population')
            fields = ('marginals', 'vocabulary0', 'vocabulary1', 'weights', 'phase', 'coef', 'offset', 'observed_updates', 'reference')
            for cold in meta['cold']:
                if type(cold) is not int or cold not in (0, 1) or cold in model.models:
                    raise ValueError('Invalid kernel cold partition')
                item = {name: np.array(data[f'm{cold}_{name}']) for name in fields}
                rank = item['marginals']; components = model.parameters['components']
                width = len(model.dimensions(cold)) + len(item['vocabulary0']) + len(item['vocabulary1']) + 2
                if (rank.ndim != 2 or rank.shape[1] != len(model.dimensions(cold)) or not len(rank)
                        or np.any(rank[1:] < rank[:-1]) or len(item['reference']) != len(rank)
                        or np.any(item['reference'][1:] < item['reference'][:-1])
                        or item['weights'].shape != (width, components) or item['phase'].shape != (components,)
                        or item['coef'].shape != (components,) or item['offset'].shape != (1,)
                        or int(item['observed_updates']) != len(rank) * model.parameters['epochs']
                        or any(not np.isfinite(value).all() for value in item.values())):
                    raise ValueError('Invalid kernel numeric artifact')
                model.models[cold] = item
            for i, key in enumerate(meta['groups']):
                key = tuple(key); reference = np.array(data[f'g{i}'])
                if (len(key) != 3 or key[2] not in model.models or key in model.groups
                        or reference.ndim != 1 or not len(reference) or not np.isfinite(reference).all()
                        or np.any(reference[1:] < reference[:-1])):
                    raise ValueError('Invalid kernel group reference')
                model.groups[key] = reference
            if (sum(len(m['reference']) for m in model.models.values()) != model.normal_rows
                    or sum(len(g) for g in model.groups.values()) != model.normal_rows):
                raise ValueError('Kernel artifact totals differ')
            return model
