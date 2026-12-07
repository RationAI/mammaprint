import base64
import gzip
import itertools
import json
import subprocess
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts.ml import render_e521_l2_dropout_expectation_job as renderer
from scripts.ml import run_e521_l2_dropout_expectation as worker


def check_objective(test, mixed, probability):
    target = np.array([0.3, -0.5, 0.2])
    clean = np.array([[1.0, -0.4], [0.2, 0.6], [0.7, -0.3]])
    combined = np.array([[0.7, 0.1], [0.6, 0.5], [0.2, 0.1]])
    views = (clean, combined) if mixed else (clean,)
    parameters = np.array([0.7, -0.3, 0.2])
    gradient = worker.DECAY * parameters
    for view in views:
        for mask in itertools.product((0, 1), repeat=clean.shape[1]):
            survival_count = sum(mask)
            weight = (1 - probability) ** survival_count
            weight *= probability ** (clean.shape[1] - survival_count)
            design = np.column_stack(
                (view * mask / (1 - probability), np.ones(len(target)))
            )
            gradient += (
                2
                * weight
                * design.T
                @ (design @ parameters - target)
                / (len(target) * len(views))
            )
    gram, rhs = worker.objective_system(views, target, probability)
    np.testing.assert_allclose(2 * (gram @ parameters - rhs), gradient, atol=1e-14)
    test.assertEqual(gram[-1, -1], 1 + worker.DECAY / 2)


class E521DropoutExpectationTest(unittest.TestCase):
    def test_expected_objective_gradient_matches_enumerated_masks(self):
        for mixed, probability in itertools.product((False, True), (0.0, 0.5)):
            with self.subTest(mixed=mixed, probability=probability):
                check_objective(self, mixed, probability)

    def test_pool_reader_only_decodes_training_members_and_rejects_split_drift(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "clean.npz"
            # A decoded archive row would fail under allow_pickle=False.
            clean = {name: np.arange(2) for name in worker.CLEAN_MEMBERS}
            archive = {
                name.replace("train_", "val_", 1): np.array([object()])
                for name in worker.CLEAN_MEMBERS
            }
            np.savez(path, **clean, **archive)
            loaded = worker.read_pool_members(path, worker.CLEAN_MEMBERS, clean=True)
            np.testing.assert_equal(loaded, tuple(clean.values()))
            np.savez(path, **clean, **archive, test_indices=np.arange(2))
            with self.assertRaisesRegex(ValueError, "Unexpected E87 pool members"):
                worker.read_pool_members(path, worker.CLEAN_MEMBERS, clean=True)

    def test_clean_reference_mismatch_stops_before_experimental_fits(self):
        with TemporaryDirectory() as temp:
            changed = Path(temp) / "clean.npz"
            changed.write_bytes(b"fixture that is not the pinned clean input")
            config = {name: str(changed) for name in worker.BINDS}
            with (
                patch.object(worker, "fit_heads") as fit,
                self.assertRaisesRegex(
                    worker.CleanParityError, "byte checksum mismatch"
                ),
            ):
                worker.run(config)
            fit.assert_not_called()

    def test_cpu_manifest_has_exact_read_only_inputs_and_scratch_only_output(self):
        job = renderer.render()
        self.assertEqual(job, renderer.render())
        self.assertEqual(job["spec"]["activeDeadlineSeconds"], 3600)
        pod = job["spec"]["template"]["spec"]
        (container,) = pod["containers"]
        env = {item["name"]: item["value"] for item in container["env"]}
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
        self.assertNotIn("MLFLOW_TRACKING_URI", env)
        self.assertIs(pod["automountServiceAccountToken"], False)
        self.assertIs(pod["volumes"][0]["persistentVolumeClaim"]["readOnly"], True)
        for resources in container["resources"].values():
            self.assertEqual(set(resources), {"cpu", "memory", "ephemeral-storage"})
        mounted = {item["mountPath"]: item for item in container["volumeMounts"]}
        self.assertEqual(
            mounted.pop("/scratch"), {"name": "scratch", "mountPath": "/scratch"}
        )
        self.assertEqual(set(mounted), {f"/inputs/{name}" for name in renderer.MOUNTS})
        for name, path in renderer.MOUNTS.items():
            self.assertIs(mounted[f"/inputs/{name}"]["readOnly"], True)
            self.assertEqual(mounted[f"/inputs/{name}"]["subPath"], path)
            self.assertFalse(path.endswith(".parquet"))
        self.assertIn(renderer.OUTPUT, container["args"][0])

        payload = base64.b64decode(
            "".join(
                env[name]
                for name in sorted(env)
                if name.startswith(renderer.PAYLOAD_ENV)
            )
        )
        self.assertEqual(
            sha256(payload).hexdigest(),
            job["metadata"]["annotations"][
                "mammaprint.rationai.org/source-payload-sha256"
            ],
        )
        bundle = json.loads(gzip.decompress(payload))
        with TemporaryDirectory() as temp:
            for name, source in bundle.items():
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

    def test_family_purge_and_directional_gate(self):
        rng = np.random.default_rng(42)
        n = 30
        ids = np.array([f"fixture-{index}" for index in range(n)])
        families = ids.copy()
        families[8] = families[2]
        folds = np.repeat(np.arange(1, 6), 6)
        target = np.tile([-0.5, 0.5], n // 2)
        clean, combined = rng.normal(size=(2, n, 3))
        partitions = worker.cross_validation(np.arange(n), folds, families, target)
        gram = clean @ clean.T
        reference = np.zeros(n)
        for _, fit, held in partitions:
            reference[held] = worker.base_scores("l2", clean, gram, target, fit, held)
        _, error = worker.replay_reference(
            ids, families, folds, target, clean, reference
        )
        self.assertEqual(error, 0)
        with self.assertRaises(worker.CleanParityError):
            worker.replay_reference(
                ids, families, folds, target, clean, reference + 1e-8
            )
        scores = worker.fit_heads(partitions, target, clean, combined)
        modified_target = target.copy()
        modified_target[[2, 8]] *= -3
        changed = worker.fit_heads(partitions, modified_target, clean, combined)
        for arm in scores:
            np.testing.assert_array_equal(scores[arm][:, :6], changed[arm][:, :6])

        scores = {
            "no_dropout_clean": np.stack((target, target)),
            "no_dropout_mix": np.stack((target, target)),
            "dropout_clean": np.stack((target, 2 * target)),
            "dropout_mix": np.stack((target, target)),
        }
        with patch.object(worker, "DRAWS", 40):
            result = worker.evaluate(ids, families, target, scores)
            self.assertTrue(result["passes_advancement_gates"])
            scores["dropout_mix"][0, 0] = 3
            result = worker.evaluate(ids, families, target, scores)
        self.assertFalse(
            result["advancement_gates"]["clean_no_introduced_strong_high_risk_misses"]
        )
        for scope in result["strong_directional_transitions"].values():
            high_risk = scope["dropout_mix_vs_dropout_clean_on_clean"][
                "strong_high_risk"
            ]
            self.assertEqual(high_risk["slides"], n // 2)
            self.assertEqual(high_risk["introduced"], 1)
