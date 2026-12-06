import unittest
from argparse import Namespace

import numpy as np
from shapely import box
from shapely.geometry import Polygon

from scripts.ml import audit_e276_d02_contour_posterior as audit


class ContourJoinTests(unittest.TestCase):
    def test_ambiguous_uncertain_and_missing_pixel_centers_remain_unresolved(self):
        region = box(0, 0, 6, 5)
        empty = dict.fromkeys(audit.e167.CLASSES, Polygon())
        base = empty | {
            "clear_gap_or_cleft": box(0, 0, 2.5, 4),
            "pale_intact": box(2.5, 0, 5, 4),
            "uncertain": box(5, 0, 6, 2),
        }
        a = base | {"ordinary_dense_intact": box(5, 2, 6, 3)}
        b = base | {
            "pale_intact": box(2.5, 0, 5, 3),
            "visible_fold_or_overlap": box(5, 2, 6, 3),
        }
        _, _, states, inset = audit.raster_assessment(
            [("reviewed", region, a), ("reviewed", region, b)], 2
        )
        self.assertEqual(
            audit.pixel_counts(states),
            {
                "ordinary_dense_intact": 0,
                "pale_intact": 6,
                "clear_gap_or_cleft": 8,
                "visible_fold_or_overlap": 0,
                "unresolved_shared_label_boundary": 4,
                "unresolved_explicit_uncertain": 2,
                "unresolved_both_unmarked": 7,
                "unresolved_one_unmarked": 2,
                "unresolved_substantive_disagreement": 1,
            },
        )
        self.assertFalse(inset["clear_gap_or_cleft"].any())
        _, labels, states, inset = audit.raster_assessment(
            [("reviewed", region, empty), ("ungradable", region, empty)], 2
        )
        self.assertEqual(np.count_nonzero(labels[0]), 0)
        self.assertIsNone(labels[1])
        self.assertIsNone(states)
        self.assertIsNone(inset)

    def test_primary_contrast_requires_area_and_conditional_denominators(self):
        gap, pale = "clear_gap_or_cleft", "pale_intact"
        lock = {
            "primary_morphology_classes": [gap, pale],
            "primary_minimum_common_native_pixels_per_class": 400,
        }
        available = {gap: 400, pale: 400}
        row = {
            "morphology_and_unresolved": {
                gap: {"rates_within_both_low": {"necrosis_at_gate": 0.8}},
                pale: {"rates_within_both_low": {"necrosis_at_gate": 0.2}},
            }
        }
        missing = {
            "morphology_and_unresolved": {
                gap: {"rates_within_both_low": None},
                pale: row["morphology_and_unresolved"][pale],
            }
        }
        self.assertEqual(
            audit.primary_contrast(None, None, lock)["status"],
            "paired_review_unavailable",
        )
        insufficient = audit.primary_contrast({"0,0": row}, {gap: 399, pale: 400}, lock)
        self.assertEqual(insufficient["status"], "insufficient_common_consensus_area")
        result = audit.primary_contrast({"0,0": row}, available, lock)
        self.assertEqual(result["status"], "gap_higher_at_all_offsets")
        self.assertAlmostEqual(result["observed_difference_range"][0], 0.6)
        self.assertAlmostEqual(result["observed_difference_range"][1], 0.6)
        unresolved = audit.primary_contrast(
            {"0,0": row, "0,1": missing}, available, lock
        )
        self.assertEqual(
            unresolved["status"],
            "insufficient_both_low_denominator_at_one_or_more_offsets",
        )

    def test_unattested_or_duplicate_readers_cannot_enable_real_effects(self):
        cases = [
            ("real", None, False),
            ("real", ["R-01", "r-01"], True),
            ("real", ["R-01", "R-02"], False),
            ("fabricated", ["R-01", "R-02"], True),
        ]
        for mode, tokens, confirmation in cases:
            with (
                self.subTest(mode=mode, tokens=tokens, confirmation=confirmation),
                self.assertRaises(ValueError),
            ):
                audit.verify_mode(
                    Namespace(
                        mode=mode,
                        reader_tokens=tokens,
                        confirm_actual_independent_returns=confirmation,
                    )
                )


if __name__ == "__main__":
    unittest.main()
