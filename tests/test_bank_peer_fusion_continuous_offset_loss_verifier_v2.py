import sys
import unittest
from pathlib import Path
from unittest.mock import patch, sentinel

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import verify_bank_peer_fusion_continuous_offset_loss_v2 as repaired


class IndependentReconstructionContractTest(unittest.TestCase):
    def test_past_call_binds_actual_external_signature(self):
        inputs=[object() for _ in range(8)]
        with patch.object(repaired.independent,'matrix',autospec=True) as matrix:
            matrix.return_value=sentinel.reconstructed
            result=repaired.reconstruct(*inputs,labels=sentinel.labels,weights=sentinel.weights)
            self.assertIs(result,sentinel.reconstructed)
            self.assertIs(matrix.call_args.kwargs['labels'],sentinel.labels)
            self.assertIs(matrix.call_args.kwargs['weights'],sentinel.weights)

    def test_development_call_does_not_add_label_or_weight(self):
        with patch.object(repaired.independent,'matrix',autospec=True) as matrix:
            repaired.reconstruct(*[object() for _ in range(8)])
            self.assertIsNone(matrix.call_args.kwargs['labels'])
            self.assertIsNone(matrix.call_args.kwargs['weights'])

    def test_mismatched_repair_signature_is_rejected(self):
        with patch.object(repaired.io,'read',return_value={'verifier_sha256':'old'}), \
             patch.object(repaired.io,'digest',return_value='new'):
            with self.assertRaisesRegex(ValueError,'repair differs'):
                repaired.repair_guard()


if __name__=='__main__':
    unittest.main()
