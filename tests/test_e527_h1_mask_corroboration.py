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

from scripts.ml import render_e527_h1_mask_corroboration_job as renderer
from scripts.ml import run_e527_h1_mask_corroboration as worker


class E527MaskCorroborationTest(unittest.TestCase):
    def test_exact_tie_order_and_same_sign_quota_without_changing_scores(self):
        size = 1428
        ids = np.array([f"fixture-{index}" for index in range(size)])
        cm5 = np.tile([-1.0, 1.0], size // 2)
        cm5[-1] = 0
        tissue = cm5.copy()
        tissue[:52] *= -1
        tissue[-1] = 0
        expected = cm5.copy()
        masks, available = worker.answer_masks(ids, cm5, tissue)
        np.testing.assert_array_equal(
            masks[worker.BASELINE], worker.fixed_coverage_mask(cm5, ids)
        )
        for keep in masks.values():
            self.assertEqual(int(keep.sum()), 662)
        self.assertEqual(
            int((masks[worker.CANDIDATE] & (cm5 < 0)).sum()),
            int((masks[worker.CONTROL] & (cm5 < 0)).sum()),
        )
        self.assertTrue(
            np.all(
                (cm5[masks[worker.CANDIDATE]] < 0)
                == (tissue[masks[worker.CANDIDATE]] < 0)
            )
        )
        self.assertEqual(available["discordant_slides"], 52)
        np.testing.assert_array_equal(cm5, expected)

    def test_infeasible_concordance_stops_without_partial_candidate(self):
        ids = np.array([f"fixture-{index}" for index in range(8)])
        target = np.tile([-0.5, 0.5], 4)
        report = worker.evaluate(ids, ids, target, target, -target, answer_count=4)
        self.assertFalse(report["candidate_feasible"])
        self.assertEqual(report["availability"]["concordant_slides"], 0)
        self.assertEqual(set(report["coverage_policies"]), {worker.BASELINE})
        self.assertFalse(report["passes_advancement_gates"])

    def test_directional_guard_and_both_paired_controls(self):
        size = 1428
        ids = np.array([f"fixture-{index}" for index in range(size)])
        target = np.tile([-0.5, 0.5], size // 2)
        cm5 = np.sign(target) * np.linspace(0.5, 2.0, size)
        cm5[-80:] *= -1
        before = cm5.copy()
        with patch.object(worker, "BOOTSTRAPS", 100):
            report = worker.evaluate(ids, ids, target, cm5, target)
        self.assertTrue(report["passes_advancement_gates"])
        self.assertEqual(
            set(report["candidate_paired_contrasts"]), {worker.BASELINE, worker.CONTROL}
        )
        np.testing.assert_array_equal(cm5, before)

        # A previously deferred severe error can be new even when total misses fall.
        risky_target = np.array([-0.5, -0.5, 0.5, -0.5, 0.5, 0.5])
        risky_score = np.array([0.7, 0.6, 0.8, 0.4, 0.9, 0.2])
        original = np.array([True, True, True, False, False, False])
        candidate = np.array([False, False, True, True, True, False])
        contrast = worker.agreement_contrast(
            risky_target,
            risky_score,
            {worker.BASELINE: original, worker.CANDIDATE: candidate},
            worker.BASELINE,
            [np.arange(6)],
        )
        high = contrast["strong_directions"]["strong_high_risk"]
        self.assertLess(high["after_misses"], high["before_misses"])
        self.assertEqual(high["introduced_misses_from_deferral"], 1)

    def test_exact_alpha_one_replay_excludes_families_and_rejects_bad_parity(self):
        rng = np.random.default_rng(42)
        ids = np.array([f"fixture-{index}" for index in range(30)])
        families = ids.copy()
        families[8] = families[2]
        folds = np.repeat(np.arange(1, 6), 6)
        target = np.tile([-0.5, 0.5], 15)
        cm5, tissue = rng.normal(size=(2, len(ids), 4))
        scores = worker.replay_heads(ids, families, folds, target, cm5, tissue)
        modified = target.copy()
        modified[[2, 8]] *= -3
        same = worker.replay_heads(ids, families, folds, modified, cm5, tissue)
        for group in scores:
            np.testing.assert_array_equal(scores[group][:6], same[group][:6])
        aggregate = {
            group: worker.point_estimates(target, values)
            for group, values in scores.items()
        }
        with patch.object(worker, "E90_TRAIN_METRICS", aggregate):
            parity, observed = worker.require_parity(ids, target, scores, scores["cm5"])
            self.assertEqual(parity["e503_cm5_rowwise_max_abs_delta"], 0)
            self.assertEqual(observed, aggregate)
            with self.assertRaisesRegex(ValueError, "E503 rowwise"):
                worker.require_parity(ids, target, scores, scores["cm5"] + 1e-8)

    def test_train_span_reader_never_decodes_archive_feature_rows(self):
        ids = np.array(["fixture-a", "fixture-c", "fixture-e", "fixture-f"])
        source_ids = [
            "fixture-f",
            "fixture-d",
            "fixture-a",
            "fixture-c",
            "fixture-b",
            "fixture-e",
        ]
        splits = ["train", "val", "train", "train", "val", "train"]
        records = ["2024/6", "2024/4", "2024/1", "2024/3", "2024/2", "2024/5"]
        folds = [5, 0, 1, 3, 0, 4]
        roster = {
            slide: {"record_num": record, "split": split, "fold": fold}
            for slide, split, record, fold in zip(
                source_ids, splits, records, folds, strict=True
            )
        }
        means = np.arange(6 * 1536, dtype=np.float32).reshape(6, 1536)
        means[[1, 4]] = np.nan
        group = "tissue"
        manifest = {
            "group": group,
            "pooled_sha256": worker.BINDS["tissue_pool"],
            "coordinate_match": "exact_set",
            "coordinate_set_sha256": worker.COORDINATE_PINS[group],
            "input_lock_sha256": "d277ba246e8e29ca8751ebf1a744f469de839e45417d8134e0fbdac44cef60f5",
            "card_commit": "646d759dee5f6758e14a8acb7a853f86113d6bb4",
            "split_counts": {"train": 4, "val": 2},
            "tiles_by_split": {"train": 4},
            "roster_sha256": worker.ROSTER_SHA,
            "dimensions": {"h_optimus_1": 1536},
        }
        with TemporaryDirectory() as temp:
            pool, receipt = Path(temp, "pool.npz"), Path(temp, "receipt.json")
            receipt.write_text(json.dumps(manifest))
            np.savez(
                pool,
                slide_ids=source_ids,
                splits=splits,
                records=records,
                folds=folds,
                counts=np.ones(6, dtype=np.int64),
                h_optimus_1=means,
            )
            with (
                patch.object(worker, "TRAIN", 4),
                patch.object(worker, "DEVELOPMENT", 6),
                patch.object(worker.binder, "DEVELOPMENT", 6),
                patch.object(
                    worker.binder, "l1_member", wraps=worker.binder.l1_member
                ) as reader,
            ):
                values = worker.training_pool(
                    pool,
                    receipt,
                    group,
                    roster,
                    ids,
                    np.array(["2024/1", "2024/3", "2024/5", "2024/6"]),
                    np.array([1, 3, 4, 5]),
                )
            feature_calls = [
                call for call in reader.call_args_list if call.args[1] == "h_optimus_1"
            ]
            self.assertEqual(len(feature_calls), 1)
            self.assertEqual(feature_calls[0].args[2], ((0, 1), (2, 4), (5, 6)))
            np.testing.assert_array_equal(values, means[[2, 3, 5, 0]])

    def test_manifest_has_exact_read_only_mounts_and_detached_cli(self):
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
        self.assertTrue(
            all(
                route["readOnly"] and not route["subPath"].endswith(".parquet")
                for route in volumes.values()
            )
        )
        self.assertEqual(
            {name: route["subPath"] for name, route in volumes.items()},
            {f"/inputs/{name}": path for name, path in renderer.MOUNTS.items()},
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
        self.assertEqual(
            sha256(package[worker.LOCK].encode()).hexdigest(), worker.binder.LOCK_SHA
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
