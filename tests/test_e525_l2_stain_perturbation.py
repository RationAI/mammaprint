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
import torch

from preprocessing.tile_augmentation import _STAINS, _UNMIX, TileView
from scripts.ml import render_e525_l2_stain_perturbation_job as renderer
from scripts.ml import run_e525_l2_stain_perturbation as worker


class E525LockedPerturbationTest(unittest.TestCase):
    def test_draw_replay_matches_the_pinned_producer_across_views(self):
        source = renderer.ROOT / worker.RECIPE_FILE
        self.assertEqual(sha256(source.read_bytes()).hexdigest(), worker.RECIPE_SHA)
        views = {
            name: TileView(name, worker.RECIPE_SEED, "train")
            for name in (worker.PRIMARY, worker.CONTROL, worker.REFERENCE)
        }
        specs = {name: view.provenance() for name, view in views.items()}
        ids = ("synthetic-a", "synthetic-b", "synthetic-c", "synthetic-d")
        for slide in ids:
            for name, view in views.items():
                stain, turn = worker.view_draws(specs[name], slide)
                expected_turn, expected_stain = view.parameters(
                    slide, torch.device("cpu")
                )
                self.assertEqual(turn, expected_turn)
                if stain is None:
                    self.assertIsNone(expected_stain)
                else:
                    delta = torch.as_tensor(
                        (_UNMIX * (stain - 1)) @ _STAINS, dtype=torch.float32
                    )
                    self.assertTrue(torch.equal(delta, expected_stain))
        proof = worker.verify_draws(specs, ids)
        self.assertEqual(proof["identical_stain_draws"], len(ids))
        self.assertEqual(proof["identical_rotation_draws"], len(ids))
        specs[worker.PRIMARY]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "draws differ"):
            worker.verify_draws(specs, ids)

    def test_added_views_must_match_exact_training_inventory_and_order(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            ids = np.array(["synthetic-1", "synthetic-2"])
            counts = np.array([4, 8])
            features = np.array([[1, 2], [3, 4]], dtype=np.float32)
            for view in (worker.REFERENCE, worker.PRIMARY, worker.CONTROL):
                np.savez(
                    root / f"{view}.npz",
                    slide_ids=ids,
                    features=features,
                    counts=counts,
                )
            inputs = {"combined": root / f"{worker.REFERENCE}.npz"}
            extras = {
                view: root / f"{view}.npz" for view in (worker.PRIMARY, worker.CONTROL)
            }
            with patch.object(worker.e521, "WIDTH", 2):
                views = worker.read_added_views(inputs, extras, ids[::-1])
                for values in views.values():
                    np.testing.assert_array_equal(values, features[::-1])
                np.savez(
                    extras[worker.PRIMARY],
                    slide_ids=ids,
                    features=features,
                    counts=counts[::-1],
                )
                with self.assertRaisesRegex(ValueError, "training inventory"):
                    worker.read_added_views(inputs, extras, ids)
                np.savez(
                    extras[worker.PRIMARY],
                    slide_ids=ids,
                    features=features,
                    counts=counts,
                    val_indices=np.arange(2),
                )
                with self.assertRaisesRegex(ValueError, "Unexpected E87 pool members"):
                    worker.read_added_views(inputs, extras, ids)

    def test_scoring_two_added_views_preserves_exact_e521_reference(self):
        rng = np.random.default_rng(42)
        n = 30
        target = np.tile([-0.5, 0.5], n // 2)
        ids = np.array([f"synthetic-{index}" for index in range(n)])
        families = ids.copy()
        families[8] = families[2]
        folds = np.repeat(np.arange(1, 6), 6)
        arrays = {view: rng.normal(size=(n, 4)) for view in worker.VIEWS}
        partitions = worker.e521.cross_validation(np.arange(n), folds, families, target)
        reference = worker.e522.replay_dropout_clean(
            partitions, target, arrays[worker.CLEAN], arrays[worker.REFERENCE]
        )
        scores = worker.replay_fixed_head(partitions, target, arrays)
        np.testing.assert_array_equal(scores[worker.CLEAN], reference[0])
        np.testing.assert_array_equal(scores[worker.REFERENCE], reference[1])
        modified_target = target.copy()
        modified_target[[2, 8]] *= -3
        modified = worker.replay_fixed_head(partitions, modified_target, arrays)
        for view in worker.VIEWS:
            np.testing.assert_array_equal(scores[view][:6], modified[view][:6])

    def test_diagnostic_gates_catch_introduced_severe_misses(self):
        ids = np.array([f"synthetic-{index}" for index in range(30)])
        target = np.tile([-0.5, 0.5], 15)
        combined = target * 2
        combined[[0, 2]] = 3
        scores = {
            worker.CLEAN: target.copy(),
            worker.REFERENCE: combined,
            worker.PRIMARY: target.copy(),
            worker.CONTROL: target * 3,
        }
        with patch.object(worker.e521, "DRAWS", 40):
            report = worker.evaluate(ids, ids, target, scores)
            self.assertTrue(report["passes_diagnostic_gates"])
            self.assertEqual(
                report["view_metrics"][worker.PRIMARY]["zero_cutoff_correct_answers"],
                30,
            )
            self.assertEqual(
                report["view_metrics"][worker.PRIMARY]["coverage_662_correct_answers"],
                13,
            )
            scores[worker.PRIMARY][4] = 3
            scores[worker.PRIMARY][1] = -3
            report = worker.evaluate(ids, ids, target, scores)
        self.assertTrue(
            report["diagnostic_gates"][
                "at_least_one_fewer_strong_high_risk_miss_at_zero"
            ]
        )
        self.assertFalse(
            report["diagnostic_gates"]["no_introduced_strong_high_risk_misses"]
        )
        self.assertFalse(
            report["diagnostic_gates"]["no_introduced_strong_low_risk_misses"]
        )
        self.assertFalse(report["passes_diagnostic_gates"])
        for scope in report["strong_directional_transitions"].values():
            primary = scope["stain_vs_combined"]
            for risk in ("strong_high_risk", "strong_low_risk"):
                self.assertEqual(primary[risk]["introduced"], 1)

    def test_rendered_cpu_manifest_uses_pinned_files_and_loads_detached(self):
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
                for name, path in (
                    renderer.e521_job.MOUNTS | renderer.EXTRA_MOUNTS
                ).items()
            },
        )
        self.assertTrue(
            all(
                route["readOnly"] and not route["subPath"].endswith(".parquet")
                for route in volumes.values()
            )
        )
        env = {entry["name"]: entry["value"] for entry in container["env"]}
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
        self.assertNotIn("MLFLOW_TRACKING_URI", env)
        encoded = "".join(
            env[name] for name in sorted(env) if name.startswith(renderer.PAYLOAD_ENV)
        )
        payload = base64.b64decode(encoded)
        annotations = job["metadata"]["annotations"]
        self.assertEqual(
            sha256(payload).hexdigest(),
            annotations["mammaprint.rationai.org/source-payload-sha256"],
        )
        package = json.loads(gzip.decompress(payload))
        for path, digest in (
            (worker.RECIPE_FILE, worker.RECIPE_SHA),
            (worker.e522.REFERENCE_PATH, worker.e522.REFERENCE_SHA),
        ):
            self.assertEqual(sha256(package[path].encode()).hexdigest(), digest)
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
