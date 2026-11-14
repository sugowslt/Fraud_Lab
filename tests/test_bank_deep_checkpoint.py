"""Check interruption/resumption without a large model or real transaction data."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import xgboost as xgb
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import experiment_bank_deep_context as experiment


class CheckpointTest(unittest.TestCase):
    def test_stop_preserves_rounds_and_resume_reproduces_full_training(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(60, 3)).astype(np.float32)
        y = (x[:, 0] > 0).astype(np.uint8)
        params = {'objective': 'binary:logistic', 'tree_method': 'hist', 'max_depth': 2,
                  'max_bin': 32, 'eta': .1, 'seed': 42, 'nthread': 1}
        matrix = xgb.QuantileDMatrix(x, label=y, max_bin=32, nthread=1)
        complete = xgb.train(params, matrix, num_boost_round=8)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); stop = root / 'stop.json'; artifact = root / 'checkpoint.ubj'
            record = {'signature': {'base': {'fold': {'id': 'fixture'}}}}
            class Stops(experiment.Checkpoint):
                def after_iteration(self, model, epoch, evals_log):
                    if epoch == 3: experiment.v3.old.write_json(stop, {'stop': True})
                    return super().after_iteration(model, epoch, evals_log)
            with patch.object(experiment, 'STOP', stop):
                partial = xgb.train(params, matrix, num_boost_round=8,
                                    callbacks=[Stops(record, root/'record.json', artifact, 8, 2)])
            self.assertEqual(partial.num_boosted_rounds(), 4)
            self.assertEqual(record['completed_rounds'], 4)
            self.assertEqual(record['checkpoint_sha256'], experiment.v3.old.digest(artifact))
            loaded = xgb.Booster(); loaded.load_model(artifact)
            resumed = xgb.train(params, matrix, num_boost_round=4, xgb_model=loaded)
            np.testing.assert_array_equal(complete.inplace_predict(x), resumed.inplace_predict(x))


if __name__ == '__main__': unittest.main()
