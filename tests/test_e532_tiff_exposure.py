import hashlib
import unittest
from types import SimpleNamespace

import numpy as np

from scripts.ml import render_e531_format_transfer_job as prior_renderer
from scripts.ml import render_e532_tiff_exposure_job as renderer
from scripts.ml import run_e532_tiff_exposure as worker


class TiffExposureTest(unittest.TestCase):
    def test_hash_selection_is_target_free_and_one_row_per_family(self):
        ids = np.asarray(list("abcdefghijklm"))
        families = np.asarray(
            [
                "2023/1",
                "2024/2",
                "2025/3",
                "2025/4",
                "2025/5",
                "2025/5",
                "2025/6",
                "2025/7",
                "2025/7",
                "2026/8",
                "2026/8",
                "2025/4",
                "2023/1",
            ]
        )
        formats = np.asarray(
            [
                "mrxs",
                "mrxs",
                "tiff",
                "tiff",
                "mrxs",
                "mrxs",
                "mrxs",
                "mrxs",
                "mrxs",
                "tiff",
                "mrxs",
                "mrxs",
                "tiff",
            ]
        )
        years = np.asarray(
            [
                2023,
                2024,
                2025,
                2025,
                2025,
                2025,
                2025,
                2025,
                2025,
                2026,
                2025,
                2025,
                2025,
            ]
        )
        parts = worker.select(ids, families, formats, years)
        np.testing.assert_array_equal(parts["common_core"], [0, 1])
        np.testing.assert_array_equal(parts["tiff_additions"], [2, 3])
        np.testing.assert_array_equal(parts["eligible_mrxs_pool"], [4, 5, 6, 7, 8])
        np.testing.assert_array_equal(parts["held_2026_tiff"], [9])

        def sha(value):
            return hashlib.sha256(value.encode()).hexdigest()

        by_family = {"2025/5": (4, 5), "2025/6": (6,), "2025/7": (7, 8)}
        expected = [
            min(by_family[f], key=lambda i: sha(f"E532:20261207:row:{ids[i]}"))
            for f in sorted(by_family, key=lambda f: sha(f"E532:20261207:family:{f}"))[
                :2
            ]
        ]
        np.testing.assert_array_equal(parts["mrxs_additions"], sorted(expected))
        self.assertEqual(
            len(set(families[parts[worker.CONTROL]])), len(parts[worker.CONTROL])
        )
        with self.assertRaisesRegex(ValueError, "Exact preselected"):
            worker.verify_partition(parts)

    def test_fit_matches_primal_and_cannot_use_held_labels_or_unused_rows(self):
        rng = np.random.default_rng(42)
        x, y = rng.normal(size=(20, 4)), rng.normal(size=20)
        data = SimpleNamespace(features={"l1_optimus_1": x}, target=y.copy())
        held = np.arange(13, 17)
        parts = {
            worker.CANDIDATE: np.arange(8),
            worker.CONTROL: np.r_[np.arange(4), np.arange(8, 12)],
            "held_2026_tiff": held,
        }
        scores, energy = worker.compare_fits(data, parts)
        for arm in (worker.CANDIDATE, worker.CONTROL):
            fit = parts[arm]
            avg = x[fit].mean(axis=0)
            centered = x[fit] - avg
            variance = np.square(centered).sum(axis=1).mean()
            beta = np.linalg.solve(
                centered.T @ centered + variance * np.eye(4),
                centered.T @ (y[fit] - y[fit].mean()),
            )
            np.testing.assert_allclose(
                scores[arm], y[fit].mean() + (x[held] - avg) @ beta, rtol=0, atol=1e-12
            )
            self.assertAlmostEqual(energy[arm], variance)
        data.target[held] += 1e4
        x[17:] += 1e4
        again, repeated_energy = worker.compare_fits(data, parts)
        self.assertEqual(energy, repeated_energy)
        for arm in scores:
            np.testing.assert_array_equal(scores[arm], again[arm])

    def test_shared_draws_coverage_and_prespecified_gate_boundaries(self):
        y = np.r_[np.linspace(-0.8, -0.01, 43), np.linspace(0.01, 0.8, 53)]
        ids = np.asarray([f"id{x}" for x in range(len(y))])
        scores = {worker.CANDIDATE: y.copy(), worker.CONTROL: -y.copy()}
        result = worker.evaluate(y, ids, ids, scores, draw_count=32)
        self.assertEqual(result, worker.evaluate(y, ids, ids, scores, draw_count=32))
        self.assertTrue(all(worker.evidence_criteria(result).values()))
        self.assertTrue(
            all(x["answered"] == 44 for x in result["matched_coverage_arms"].values())
        )
        self.assertEqual(
            result["score_location_and_spread"][worker.CANDIDATE][
                "mean_signed_index_error"
            ],
            0.0,
        )
        result["paired"]["index_mae"]["delta"] = -0.005
        result["paired"]["index_mae"]["quantiles_025_500_975"][2] = 0
        result["paired"]["auroc"]["quantiles_025_500_975"][0] = -0.02
        expected = worker.evidence_criteria(result)
        self.assertFalse(expected["mae_gain_at_least_0_005_and_upper_below_zero"])
        self.assertTrue(expected["auroc_retention_paired_lower_at_least_minus_0_02"])

    def test_same_e531_file_scope_without_remote_credentials(self):
        prior = prior_renderer.render()["spec"]["template"]["spec"]
        job = renderer.render()
        pod = job["spec"]["template"]["spec"]
        container = pod["containers"][0]
        self.assertEqual(
            container["volumeMounts"], prior["containers"][0]["volumeMounts"]
        )
        self.assertEqual(pod["volumes"], prior["volumes"])
        self.assertTrue(container["securityContext"]["readOnlyRootFilesystem"])
        self.assertFalse(any("MLFLOW" in env["name"] for env in container["env"]))
        self.assertEqual(
            set(container["resources"]["limits"]),
            {"cpu", "memory", "ephemeral-storage"},
        )
