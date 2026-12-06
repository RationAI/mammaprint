"""Check exact score cells and failure-closed portable parity."""

import copy
import unittest

import numpy as np

from scripts.ml import e153_training_attestation as attestation


class TrainingAttestationTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(153)
        self.reference = rng.uniform(-0.5, 0.5, 80)
        self.source = {"order": "locked fixture"}
        self.proof = attestation.compile_proof(self.reference, self.source)

    def test_exact_half_open_boundaries_including_negative_scores(self):
        # 0.125 and -0.125 are exact binary values and exact multiples of 1e-10.
        for value in (0.125, -0.125):
            cell, margin = attestation.cell(value, 0)
            self.assertEqual(margin, 0)
            self.assertEqual(
                attestation.cell(np.nextafter(value, -np.inf), 0)[0], cell - 1
            )
            self.assertEqual(attestation.cell(np.nextafter(value, np.inf), 0)[0], cell)

    def test_digest_is_global_ordered_and_bound_to_source(self):
        proof = self.proof
        attestation.verify_proof(proof, self.reference + 1e-12, self.source)
        with self.assertRaisesRegex(ValueError, "source pins"):
            attestation.verify_proof(proof, self.reference, {"order": "different"})
        for changed in (self.reference[::-1], np.roll(self.reference, 1)):
            with self.assertRaisesRegex(ValueError, "attestation differs"):
                attestation.verify_proof(proof, changed, self.source)
        changed = self.reference.copy()
        changed[-1] = changed[0]
        with self.assertRaisesRegex(ValueError, "attestation differs"):
            attestation.verify_proof(proof, changed, self.source)

    def test_contract_cannot_widen_and_bad_values_cannot_pass(self):
        widened = copy.deepcopy(self.proof)
        widened["quantization"]["bin_reciprocal"] //= 2
        with self.assertRaisesRegex(ValueError, "schema"):
            attestation.verify_proof(widened, self.reference, self.source)
        for adjustment in (np.nan, np.inf, 1.001e-10, -1.001e-10):
            changed = self.reference.copy()
            changed[27] += adjustment
            with self.assertRaises(ValueError):
                attestation.verify_proof(self.proof, changed, self.source)
        with self.assertRaisesRegex(ValueError, "float64"):
            attestation.verify_proof(
                self.proof, self.reference.astype(complex), self.source
            )


if __name__ == "__main__":
    unittest.main()
