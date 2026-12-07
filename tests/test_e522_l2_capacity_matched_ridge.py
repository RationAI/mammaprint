import base64
import gzip
import json
import subprocess
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts.ml import render_e522_l2_capacity_matched_ridge_job as renderer
from scripts.ml import run_e522_l2_capacity_matched_ridge as worker


def direct_df(features, penalties):
    n = len(features)
    design = np.column_stack((features, np.ones(n))) / np.sqrt(n)
    gram = design.T @ design
    return np.trace(design @ np.linalg.solve(gram + np.diag(penalties), design.T))


class E522CapacityMatchTest(unittest.TestCase):
    def test_matched_effective_df_matches_direct_hat_matrix_with_penalized_bias(self):
        x = np.array(
            [[2, 2, 0, 3], [0, 0, 0, 3], [1, 1, 0, 3], [-1, -1, 0, 3], [0.5, 0.5, 0, 3]]
        )
        rho, target_df, achieved_df = worker.match_capacity(x)
        expected_dropout = np.r_[
            worker.BIAS_PENALTY + np.square(x).mean(axis=0), worker.BIAS_PENALTY
        ]
        scalar = np.r_[np.full(x.shape[1], rho), worker.BIAS_PENALTY]
        self.assertAlmostEqual(rho, 1.250508913838, places=10)
        self.assertAlmostEqual(target_df, 1.614743221444, places=10)
        self.assertAlmostEqual(target_df, direct_df(x, expected_dropout), places=11)
        self.assertAlmostEqual(achieved_df, direct_df(x, scalar), places=11)
        self.assertLessEqual(abs(achieved_df - target_df), worker.DF_ATOL)

    def test_uniform_dropout_penalties_give_same_objective_as_matched_scalar(self):
        x = np.array([[1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]])
        target = np.array([-0.5, 0.1, 0.6, -0.3])
        rho, target_df, achieved_df = worker.match_capacity(x)
        self.assertAlmostEqual(rho, 1 + worker.BIAS_PENALTY)
        self.assertAlmostEqual(target_df, achieved_df, places=11)
        dropped, dropped_rhs = worker.e521.objective_system((x,), target, 0.5)
        scalar, scalar_rhs = worker.e521.objective_system((x,), target, 0)
        scalar[np.diag_indices(x.shape[1])] += rho - worker.BIAS_PENALTY
        np.testing.assert_allclose(scalar, dropped, atol=1e-14)
        np.testing.assert_array_equal(scalar_rhs, dropped_rhs)
        np.testing.assert_allclose(
            np.linalg.solve(scalar, scalar_rhs),
            np.linalg.solve(dropped, dropped_rhs),
            atol=1e-14,
        )

    def test_matching_excludes_held_families_and_ignores_outcomes(self):
        rng = np.random.default_rng(42)
        ids = np.array([f"synthetic-{index}" for index in range(30)])
        families = ids.copy()
        families[8] = families[2]
        folds = np.repeat(np.arange(1, 6), 6)
        target = np.tile([-0.5, 0.5], 15)
        clean, combined = rng.normal(size=(2, 30, 4))
        partitions = worker.e521.cross_validation(
            np.arange(30), folds, families, target
        )
        candidate, report = worker.fit_matched(partitions, target, clean, combined)
        modified_target = target.copy()
        modified_target[[2, 8]] *= -3
        modified_scores, modified_report = worker.fit_matched(
            partitions, modified_target, clean, combined
        )
        self.assertEqual(report, modified_report)
        np.testing.assert_array_equal(candidate[:, :6], modified_scores[:, :6])

    def test_reference_gate_replays_both_views_and_detects_a_changed_view(self):
        ids = np.array([f"synthetic-{index}" for index in range(10)])
        target = np.tile([-0.5, 0.5], 5)
        scores = np.stack((target, target * 2))
        receipt = {
            "experiment": "E521",
            "scope": "original_training_family_fold_oof",
            "training_slides": len(ids),
            "folds": 5,
            "coupled_decay": worker.e521.DECAY,
            "input_sha256": worker.e521.BINDS,
            "clean_archive_members_decoded": [],
            "test_inputs": [],
            "detector_inputs": [],
            "raw_bag_inputs": [],
            "arm_metrics": {
                worker.REFERENCE: {
                    "clean": worker.e521.point_estimates(target, scores[0]),
                    "combined": worker.e521.point_estimates(target, scores[1]),
                    "mean_absolute_view_drift": 0.5,
                }
            },
            "strong_directional_transitions": {
                policy: {
                    worker.REFERENCE: worker.e521.directional_transitions(
                        target, *scores, ids, fixed_coverage=fixed
                    )
                }
                for policy, fixed in (("zero_cutoff", False), ("coverage_662", True))
            },
        }
        with TemporaryDirectory() as temp:
            path = Path(temp, "aggregate.json")
            path.write_text(json.dumps(receipt))
            with patch.object(
                worker, "REFERENCE_SHA", sha256(path.read_bytes()).hexdigest()
            ):
                self.assertEqual(worker.checked_reference(path, ids, target, scores), 0)
                scores[1, 0] = 3
                with self.assertRaisesRegex(ValueError, "E521 reference"):
                    worker.checked_reference(path, ids, target, scores)

    def test_gate_requires_clean_low_risk_and_challenged_high_risk_safety(self):
        ids = np.array([f"synthetic-{index}" for index in range(30)])
        target = np.tile([-0.5, 0.5], 15)
        reference = np.stack((target, 2 * target))
        candidate = np.stack((target, target))
        with patch.object(worker.e521, "DRAWS", 40):
            report = worker.evaluate(ids, ids, target, reference, candidate)
            self.assertTrue(report["passes_advancement_gates"])
            low_risk = candidate.copy()
            low_risk[0, 1] = -3
            report = worker.evaluate(ids, ids, target, reference, low_risk)
            self.assertFalse(
                report["advancement_gates"][
                    "clean_no_introduced_strong_low_risk_misses"
                ]
            )
            high_risk = candidate.copy()
            high_risk[1, 0] = 3
            report = worker.evaluate(ids, ids, target, reference, high_risk)
            self.assertFalse(
                report["advancement_gates"][
                    "no_introduced_strong_high_risk_misses_on_either_view"
                ]
            )
            strong = report["strong_directional_transitions"]["combined"][
                "coverage_662"
            ]["strong_high_risk"]
            self.assertEqual(strong["delta_misses"], 1)
            self.assertEqual(
                strong["after_correct_answers"], strong["after_answered"] - 1
            )
            with self.assertRaisesRegex(ValueError, "positive E521 reference drift"):
                worker.evaluate(ids, ids, target, candidate, candidate)

    def test_rendered_cpu_source_extracts_and_loads_without_cluster_access(self):
        job = renderer.render()
        self.assertEqual(job, renderer.render())
        self.assertEqual(job["metadata"]["namespace"], "rationai-jobs-ns")
        pod = job["spec"]["template"]["spec"]
        (container,) = pod["containers"]
        self.assertIs(pod["automountServiceAccountToken"], False)
        self.assertIs(pod["volumes"][0]["persistentVolumeClaim"]["readOnly"], True)
        self.assertEqual(
            set(container["resources"]["limits"]),
            {"cpu", "memory", "ephemeral-storage"},
        )
        volumes = {route["mountPath"]: route for route in container["volumeMounts"]}
        self.assertEqual(
            volumes.pop("/scratch"), {"mountPath": "/scratch", "name": "scratch"}
        )
        self.assertEqual(
            {name: route["subPath"] for name, route in volumes.items()},
            {
                f"/inputs/{name}": path
                for name, path in renderer.e521_job.MOUNTS.items()
            },
        )
        self.assertTrue(all(route["readOnly"] for route in volumes.values()))
        env = {entry["name"]: entry["value"] for entry in container["env"]}
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
        self.assertNotIn("MLFLOW_TRACKING_URI", env)
        encoded = "".join(
            env[name] for name in sorted(env) if name.startswith(renderer.PAYLOAD_ENV)
        )
        payload = base64.b64decode(encoded)
        self.assertEqual(
            sha256(payload).hexdigest(),
            job["metadata"]["annotations"][
                "mammaprint.rationai.org/source-payload-sha256"
            ],
        )
        package = json.loads(gzip.decompress(payload))
        self.assertEqual(
            sha256(package[worker.REFERENCE_PATH].encode()).hexdigest(),
            worker.REFERENCE_SHA,
        )
        with TemporaryDirectory() as temp:
            for name, source in package.items():
                path = Path(temp, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(source)
            result = subprocess.run(
                [sys.executable, "-m", renderer.ENTRY, "--help"],
                cwd=temp,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
