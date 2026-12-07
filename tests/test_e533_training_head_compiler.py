import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.ml import render_e531_format_transfer_job as prior
from scripts.ml import render_e533_training_head_compiler_job as renderer
from scripts.ml import run_e511_independent as scorer
from scripts.ml import run_e533_training_head_compiler as worker


def npz(**arrays):
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def fixture():
    rng = np.random.default_rng(42)
    n = 32
    x = rng.normal(size=(n, 6)).astype(np.float32)
    y = rng.normal(size=n)
    held = rng.normal(size=n)
    data = SimpleNamespace(
        features={"l1_optimus_1": x, "l2": rng.normal(size=(n, 7)).astype(np.float32)},
        target=y,
        density=rng.uniform(size=n),
        formats=np.tile(["mrxs", "tiff"], n // 2),
        years=np.repeat([2023, 2024, 2025, 2026], n // 4),
    )
    x = x.astype(np.float64)
    center = x.mean(axis=0)
    z = x - center
    energy = np.square(z).sum(axis=1).mean()
    w = np.linalg.solve(z.T @ z + energy * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return data, held, (w, np.float64(y.mean() - center @ w))


class CompilerTest(unittest.TestCase):
    def test_numeric_cutoff_with_one_roundoff_boundary_and_no_ties(self):
        old = np.array([-0.65, 0.4, -0.1, 0.2])
        ids = np.asarray(list("abcd"))
        replay = old.copy()
        replay[1] = np.nextafter(replay[1], 0)
        checked = worker.cutoff_receipt(replay, old, ids, 0.4, desired=2)
        self.assertEqual(checked["answers"], 2)
        self.assertEqual(checked["literal_cutoff_rounding_disagreements"], 1)
        self.assertTrue(checked["unique_boundary"])
        tied = old.copy()
        tied[3] = 0.4
        with self.assertRaisesRegex(ValueError, "no-tie coverage"):
            worker.cutoff_receipt(tied, tied, ids, 0.4, desired=2)
        with self.assertRaisesRegex(ValueError, "membership differs"):
            worker.cutoff_receipt(old[[2, 1, 0, 3]], old, ids, 0.4, desired=2)

    def test_repeat_affine_fit_matches_independent_reference_and_packet(self):
        data, oof, published = fixture()
        with TemporaryDirectory() as work:
            hashes = []
            for name in ("first", "second"):
                path = Path(work) / name
                path.mkdir(mode=0o700)
                heads, checks = worker.compile_heads(data, oof, published)
                self.assertLess(max(checks.values()), 1e-10)
                hashes.append(worker.checked_packet(path, heads))
                self.assertEqual((path / "heads.npz").stat().st_mode & 0o777, 0o600)
            self.assertEqual(*hashes)
        with self.assertRaisesRegex(ValueError, "comparator"):
            worker.compile_heads(data, oof, (published[0] + 0.1, published[1]))

    def test_legacy_e511_scorer_compatibility_and_unseen_category_zero_indicators(self):
        data, oof, published = fixture()
        heads, _ = worker.compile_heads(data, oof, published)
        heads["l2_weights"] = np.pad(heads["l2_weights"], (0, 2560 - 7))
        heads["h1_weights"] = np.pad(heads["h1_weights"], (0, 1536 - 6))
        with TemporaryDirectory() as work:
            path = Path(work)
            head_sha = worker.checked_packet(path, heads)
            # This marker is exclusively for the synthetic legacy scorer fixture.
            synthetic_manifest = json.dumps(
                {
                    "experiment": "E511",
                    "scope": "development_training_only_head_freeze",
                    "training_slides": 1428,
                    "test_rows_opened": 0,
                    "external_rows_opened": 0,
                    "head_bundle_sha256": head_sha,
                }
            ).encode()
            (path / "heads.npz").rename(path / "three-arm-heads.npz")
            (path / "manifest.json").write_bytes(synthetic_manifest)
            features = {
                "ids": np.array(["fixture-unknown", "fixture-same-as-reference"]),
                "l2": np.ones((2, 2560)),
                "h1": np.ones((2, 1536)),
                "formats": np.array(["synthetic_unknown", heads["format_levels"][0]]),
                "years": np.array([2099, heads["year_levels"][0]]),
                "density": np.array([1.5, 1.5]),
            }
            raw = npz(**features)
            f = path / "features.npz"
            f.write_bytes(raw)
            output = path / "scores.npz"
            with redirect_stdout(io.StringIO()) as captured:
                scorer.score(
                    SimpleNamespace(
                        freeze=path,
                        freeze_sha256=worker.sha(synthetic_manifest),
                        features=f,
                        features_sha256=worker.sha(raw),
                        output=output,
                    )
                )
            result = json.loads(captured.getvalue())
            self.assertEqual((result["unseen_format"], result["unseen_year"]), (1, 1))
            with np.load(output, allow_pickle=False) as scores:
                for arm in worker.ARMS:
                    self.assertAlmostEqual(*scores[arm])

    def test_exact_published_manifest_precedes_reading_head(self):
        lock = {
            "e90_cm5_pool_sha256": "pool",
            "e90_cm5_manifest_sha256": "pool-manifest",
            "original_roster_sha256": "roster",
            "original_mapping_sha256": "mapping",
        }
        raw_head = npz(weights=np.zeros(1536), intercept=np.float64(0))
        head_pin = (len(raw_head), worker.sha(raw_head))
        manifest = {
            "experiment": "E503",
            "encoder": "h_optimus_1",
            "scale": "L1",
            "mask": "CM5",
            "embedding_width": 1536,
            "normalized_ridge_alpha": 1.0,
            "deployment_fit_slides": 1428,
            "development_training_families": 1413,
            "test_rows_opened": 0,
            "pool_source_sha256": "pool",
            "pool_receipt_sha256": "pool-manifest",
            "roster_sha256": "roster",
            "mapping_sha256": "mapping",
            "artifacts": {"reference-head.npz": head_pin[1]},
        }
        raw_manifest = json.dumps(manifest).encode()
        requested = []

        def fixture_fetch(name):
            requested.append(name)
            return {"manifest.json": raw_manifest, "reference-head.npz": raw_head}[name]

        with (
            patch.object(
                worker, "MANIFEST_PIN", (len(raw_manifest), worker.sha(raw_manifest))
            ),
            patch.object(worker, "HEAD_PIN", head_pin),
        ):
            weights, _ = worker.verified_published_head(lock, fixture_fetch)
            self.assertEqual(weights.shape, (1536,))
            self.assertEqual(requested, ["manifest.json", "reference-head.npz"])
            requested.clear()
            with self.assertRaisesRegex(ValueError, "exact training lineage"):
                worker.verified_published_head(
                    lock | {"original_roster_sha256": "wrong"}, fixture_fetch
                )
            self.assertEqual(requested, ["manifest.json"])

    def test_mapping_scope_and_job_cpu_no_project_write(self):
        original = prior.render()["spec"]["template"]["spec"]
        manifest = renderer.render()
        spec = manifest["spec"]["template"]["spec"]
        (container,) = spec["containers"]
        self.assertEqual(
            container["volumeMounts"], original["containers"][0]["volumeMounts"]
        )
        self.assertEqual(spec["volumes"], original["volumes"])
        self.assertTrue(spec["volumes"][0]["persistentVolumeClaim"]["readOnly"])
        self.assertFalse(spec["automountServiceAccountToken"])
        self.assertEqual(
            set(container["resources"]["limits"]),
            {"cpu", "memory", "ephemeral-storage"},
        )
        self.assertTrue(all("valueFrom" not in row for row in container["env"]))
        self.assertEqual(manifest["spec"]["activeDeadlineSeconds"], 3600)
        self.assertEqual(manifest["spec"]["backoffLimit"], 0)


if __name__ == "__main__":
    unittest.main()
