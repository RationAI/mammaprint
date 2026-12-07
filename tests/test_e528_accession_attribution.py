import unittest
from types import SimpleNamespace

import numpy as np

from scripts.ml import render_e528_accession_attribution_job as renderer
from scripts.ml import run_e528_accession_attribution as worker


class AttributionTest(unittest.TestCase):
    def test_forward_matches_explicit_primal_and_excludes_held_targets(self):
        rng = np.random.default_rng(20261207)
        n = 15
        features = {key: rng.normal(size=(n, 4)) for key in worker.e526.e492.WIDTHS}
        y = rng.normal(size=n)
        data = SimpleNamespace(features=features, target=y.copy())
        fit, held = np.arange(8), np.arange(8, 13)
        named = {
            worker.H1: "l1_optimus_1",
            worker.V2_L1: "l1_virchow2",
            worker.V2_L2: "l2",
            worker.V2_L2_RAW: "l2",
        }
        actual, energy = worker.forward_scores(data, fit, held)
        for arm, source in named.items():
            matrix = features[source]
            fit_center = matrix[fit].mean(axis=0)
            centered_fit = matrix[fit] - fit_center
            penalty = (
                np.square(centered_fit).sum(axis=1).mean() if arm in energy else 100.0
            )
            beta = np.linalg.solve(
                centered_fit.T @ centered_fit + penalty * np.eye(4),
                centered_fit.T @ (y[fit] - y[fit].mean()),
            )
            np.testing.assert_allclose(
                actual[arm],
                y[fit].mean() + (matrix[held] - fit_center) @ beta,
                rtol=0,
                atol=1e-12,
            )
        data.target[held] = 100.0
        data.target[13:] = -100.0
        for matrix in data.features.values():
            matrix[13:] += 1e5
        revised, updated_energy = worker.forward_scores(data, fit, held)
        self.assertEqual(updated_energy, energy)
        for arm in named:
            np.testing.assert_array_equal(actual[arm], revised[arm])

    def test_aggregate_replays_e526_endpoints_and_telescopes(self):
        rng = np.random.default_rng(28)
        target = np.r_[np.linspace(-0.7, -0.02, 16), np.linspace(0.02, 0.7, 16)]
        ids = np.array([f"id{x}" for x in range(len(target))])
        families = np.array([f"f{x // 2}" for x in range(len(target))])
        arms = [worker.H1, worker.V2_L1, worker.V2_L2, worker.V2_L2_RAW]
        scores = {
            arm: target + rng.normal(0.0, i * 0.19, len(target))
            for i, arm in enumerate(arms, 1)
        }
        published = worker.e526.evaluate(target, ids, families, scores, draws_count=27)
        published.update(
            paired_family_bootstrap_draws=27,
            paired_family_bootstrap_seed=worker.e526.e492.SEED,
        )
        report = worker.evaluate(target, ids, families, scores, draw_count=27)
        repeated = worker.evaluate(target, ids, families, scores, draw_count=27)
        self.assertEqual(report, repeated)
        worker.check_forward_replay(report, published)
        self.assertTrue(
            all(arm["answered"] == 14 for arm in report["matched_coverage"].values())
        )
        self.assertEqual(len(report["paired_family_bootstrap_draw_sha256"]), 64)
        for metric in worker.METRICS:
            telescope = report["telescoping_replay"]["metrics"][metric]
            self.assertLessEqual(telescope["draw_max_abs_delta"], worker.TELESCOPE_ATOL)
            self.assertAlmostEqual(
                telescope["sum_of_step_points"],
                report["contrasts"][worker.TOTAL]["paired"][metric]["delta"],
            )
        published["arm_metrics"][worker.H1]["wrong_signs"] += 1
        with self.assertRaisesRegex(ValueError, "exact field differs"):
            worker.check_forward_replay(report, published)

    def test_receipt_rejects_changed_features_without_requiring_density_values(self):
        bound = np.array([[0, 3], [4, 5]], dtype="<f4")
        receipt = {
            "experiment": "E492",
            "schema_version": 1,
            "scope": "train_only",
            "training_rows": worker.e526.e492.TRAIN_ROWS,
            "source_lock_sha256": worker.e526.binder.LOCK_SHA,
            "arrays": {
                "l1_virchow2": {
                    "sha256": worker.e526.binder.array_digest(bound),
                    "shape": [2, 2],
                    "dtype": "<f4",
                },
                "density": {"sha256": "protected historical metadata without values"},
            },
        }
        worker.require_training_receipt({"l1_virchow2": bound}, receipt)
        with self.assertRaisesRegex(ValueError, "training array differs"):
            worker.require_training_receipt({"l1_virchow2": bound + 1}, receipt)
        with self.assertRaisesRegex(ValueError, "original E492 training receipt"):
            worker.require_training_receipt(
                {"l1_virchow2": bound, "density": np.zeros(2)}, receipt
            )

    def test_rendered_scope_matches_e526_file_mounts_without_detector_credentials(self):
        prior = renderer.e526.render()["spec"]["template"]["spec"]
        job = renderer.render()
        pod = job["spec"]["template"]["spec"]
        container = pod["containers"][0]
        self.assertEqual(
            container["volumeMounts"], prior["containers"][0]["volumeMounts"]
        )
        self.assertEqual(
            len(
                [mount for mount in container["volumeMounts"] if mount.get("readOnly")]
            ),
            10,
        )
        self.assertTrue(pod["volumes"][0]["persistentVolumeClaim"]["readOnly"])
        self.assertTrue(container["securityContext"]["readOnlyRootFilesystem"])
        self.assertEqual(
            set(container["resources"]["limits"]),
            {"cpu", "memory", "ephemeral-storage"},
        )
        self.assertFalse(any("MLFLOW" in env["name"] for env in container["env"]))
        self.assertEqual(job["spec"]["activeDeadlineSeconds"], 3600)
