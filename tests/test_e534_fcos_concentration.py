import io
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.ml import run_e534_fcos_concentration as worker


def synthetic_fields():
    mpp = 0.25
    fractions = [0.5, 0.75, 1, 1]
    fields = [
        {
            "gx": gx,
            "gy": 0,
            "x0": gx * 1024,
            "y0": 0,
            "cancer_fraction": fraction,
            "cancer_mm2": ((1024 * mpp / 1000) ** 2) * fraction,
            "sample": sample,
            "read_ok": read,
        }
        for gx, (fraction, sample, read) in enumerate(
            zip(
                fractions,
                (True, True, False, True),
                (True, True, True, False),
                strict=True,
            )
        )
    ]
    detections = [
        {
            "field": index,
            "x": index * 1024 + 10,
            "y": 10,
            "score": score,
            "in_cancer": value >= 128,
            "cancer_value": value,
        }
        for index, score, value in [
            (0, 0.549, 128),
            (0, 0.7, 180),
            (0, 0.548, 255),
            (1, 0.99, 127),
            (2, 0.99, 255),
        ]
    ]
    return fields, detections


def parquet(rows):
    out = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), out)
    return out.getvalue()


class FcosConcentrationTest(unittest.TestCase):
    def test_exact_conditional_expectation_with_unequal_areas(self):
        areas = np.array([1.0, 2.0])
        p = areas / areas.sum()
        expectation = 0.0
        for i, j in product(range(2), repeat=2):
            value, pair_count, actual_p, expected = worker.conditional_statistic(
                np.bincount([i, j], minlength=2), areas
            )
            self.assertEqual(pair_count, 2 if i == j else 0)
            np.testing.assert_array_equal(actual_p, p)
            self.assertAlmostEqual(expected, 5 / 9)
            expectation += p[i] * p[j] * value
        self.assertAlmostEqual(expectation, 0.0)

    def test_sub_two_count_returns_zero_and_no_null_pairs(self):
        areas = np.array([2.0, 3.0])
        for counts in (np.array([0, 0]), np.array([0, 1])):
            value, pairs, p, _ = worker.conditional_statistic(counts, areas)
            self.assertEqual((value, pairs), (0.0, 0))
            values, support = worker.simulate_conditional_null(
                int(counts.sum()), p, 1, draws=15
            )
            self.assertFalse(values.any() or support.any())

    def test_measurement_holds_field_and_detection_thresholds_fixed(self):
        fields, detections = synthetic_fields()
        counts, areas = worker.measure(fields, detections, (4096, 1024), 0.25)
        np.testing.assert_array_equal(counts, [2, 0])
        np.testing.assert_array_equal(areas, [f["cancer_mm2"] for f in fields[:2]])
        fields[1].update(gx=0, x0=0)
        with self.assertRaisesRegex(ValueError, "grid, support or flags"):
            worker.measure(fields, detections, (4096, 1024), 0.25)
        fields, detections = synthetic_fields()
        with self.assertRaisesRegex(ValueError, "does not reference"):
            worker.measure(
                fields, [*detections, dict(detections[0], field=4)], (4096, 1024), 0.25
            )

    def test_panel_reports_aggregates_and_must_match_prior_count_and_area(self):
        fields, detections = synthetic_fields()
        payload = [parquet(fields), parquet(detections)]
        geometry = {"wsi_dimensions": (4096, 1024), "wsi_pitch": (0.25, 0.25)}
        replay = {
            "original_count": 2,
            "original_area": sum(f["cancer_mm2"] for f in fields[:2]),
        }
        panel = [(slot, geometry, replay, payload) for slot in range(1, 7)]
        with patch.object(worker, "read_local_panel", return_value=(panel, 12)):
            report = worker.run(Path("unused"))
            self.assertEqual(report, worker.run(Path("unused")))
            self.assertTrue(report["support_gate"]["passes"])
            self.assertEqual(report["verified_fcos_field_and_detection_objects"], 12)
            self.assertEqual(report["sample_fields_with_no_positive_detection"], 6)
            self.assertEqual(report["observed_within_field_unordered_pairs"], 6)
            self.assertFalse(report["case_outputs_retained"])
            self.assertLess(abs(report["null"]["mean_panel_pair_excess"]), 0.01)
        panel[0] = (1, geometry, dict(replay, original_count=3), payload)
        with (
            patch.object(worker, "read_local_panel", return_value=(panel, 12)),
            self.assertRaisesRegex(ValueError, "Original count"),
        ):
            worker.run(Path("unused"))
