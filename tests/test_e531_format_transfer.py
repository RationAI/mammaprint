import unittest
from types import SimpleNamespace

import numpy as np

from scripts.ml import render_e528_accession_attribution_job as prior_renderer
from scripts.ml import render_e531_format_transfer_job as renderer
from scripts.ml import run_e531_format_transfer as worker


class FormatTransferTest(unittest.TestCase):
    def test_strict_format_split_and_family_purge(self):
        data = SimpleNamespace(
            ids=np.array(["a", "b", "c", "d", "e", "f"]),
            target=np.array([0.5, -0.4, 0.4, -0.5, 0.3, 0.2]),
            families=np.array(["x", "f", "g", "h", "x", "q"]),
            years=np.array([2024, 2023, 2025, 2025, 2024, 2026]),
        )
        formats = np.array(["mrxs", "mrxs", "mrxs", "tiff", "tiff", "tiff"])
        fit, held, receipt = worker.partition(data, formats, production=False)
        np.testing.assert_array_equal(fit, [1, 2])
        np.testing.assert_array_equal(held, [3, 4, 5])
        self.assertEqual(receipt["purged_rows"], 1)
        self.assertEqual(receipt["held"]["family_counts"]["strong_high"], 1)
        self.assertEqual(receipt["held_by_accession_year"]["2026"]["rows"], 1)
        with self.assertRaisesRegex(ValueError, "Locked MRXS/TIFF"):
            worker.partition(data, formats)

    def test_fit_uses_only_mrxs_labels_and_applies_fixed_energy_normalization(self):
        rng = np.random.default_rng(42)
        n = 20
        y = rng.normal(size=n)
        arrays = {key: rng.normal(size=(n, 4)) for key in worker.FEATURES.values()}
        data = SimpleNamespace(features=arrays, target=y.copy())
        fit = np.arange(10)
        held = np.arange(10, 18)
        scores, energies = worker.fit_mrxs(data, fit, held)
        for arm, key in worker.FEATURES.items():
            z = arrays[key]
            mean = z[fit].mean(axis=0)
            center = z[fit] - mean
            variance = np.square(center).sum(axis=1).mean()
            self.assertAlmostEqual(energies[arm], variance)
            beta = np.linalg.solve(
                center.T @ center + variance * np.eye(4),
                center.T @ (y[fit] - y[fit].mean()),
            )
            np.testing.assert_allclose(
                scores[arm], y[fit].mean() + (z[held] - mean) @ beta, atol=1e-12, rtol=0
            )
        data.target[held] += 1e4
        data.target[18:] -= 1e4
        for matrix in data.features.values():
            matrix[18:] += 1e4
        repeated, recovered = worker.fit_mrxs(data, fit, held)
        self.assertEqual(recovered, energies)
        for key in scores:
            np.testing.assert_array_equal(scores[key], repeated[key])

    def test_fixed_106_gates_and_year_summary_use_the_pooled_masks(self):
        target = np.r_[np.linspace(-0.9, -0.01, 106), np.linspace(0.01, 0.9, 124)]
        ids = np.array([f"id{x}" for x in range(len(target))])
        families = ids.copy()
        years = np.where(np.arange(len(target)) % 2, 2025, 2026)
        observed = {worker.H1: target.copy(), worker.V2: -target.copy()}
        draws = worker.E526.e492.stratified_record_draws(
            target >= 0, families, 24, 20261206
        )
        report, masks = worker.evaluate(target, ids, draws, observed)
        self.assertTrue(all(worker.gate(report).values()))
        self.assertEqual(
            [x["answered"] for x in report["matched_coverage_arms"].values()],
            [106, 106],
        )
        self.assertEqual(
            report["matched_coverage_arms"][worker.H1]["missed_strong_high_risk"], 0
        )
        summaries = worker.year_report(target, years, observed, masks)
        for arm in observed:
            self.assertEqual(
                sum(s[arm]["pooled_106_answers_in_year"] for s in summaries.values()),
                106,
            )
        reversed_metrics, _ = worker.evaluate(
            target,
            ids,
            draws,
            {worker.H1: observed[worker.V2], worker.V2: observed[worker.H1]},
        )
        self.assertFalse(any(worker.gate(reversed_metrics).values()))

    def test_same_e528_read_only_file_scope_without_remote_credentials(self):
        earlier = prior_renderer.render()["spec"]["template"]["spec"]
        job = renderer.render()
        pod = job["spec"]["template"]["spec"]
        c = pod["containers"][0]
        self.assertEqual(c["volumeMounts"], earlier["containers"][0]["volumeMounts"])
        self.assertEqual(pod["volumes"], earlier["volumes"])
        self.assertFalse(any("MLFLOW" in env["name"] for env in c["env"]))
        self.assertTrue(c["securityContext"]["readOnlyRootFilesystem"])
        self.assertEqual(
            set(c["resources"]["limits"]), {"cpu", "memory", "ephemeral-storage"}
        )
