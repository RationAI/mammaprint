"""E565-1: corrected epithelium scores and the rerun of the E565 weighting."""

import base64
import contextlib
import gzip
import io
import json
import subprocess
import sys
import tempfile
import tomllib
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from preprocessing.embedding_selection import _restore_scores
from preprocessing.slide_statistics import digest, file_digest
from scripts.ml import render_corrected_epithelium_job as shared
from scripts.ml import render_e565_1_epithelium_scores_job as score_job
from scripts.ml import render_e565_1_h1_epithelial_weighting_job as ridge_job
from scripts.ml import render_e565_h1_epithelial_weighting_job as r565
from scripts.ml import run_corrected_epithelium as rerun
from scripts.ml import run_e565_1_epithelium_scores as worker
from scripts.ml import run_e565_h1_epithelial_weighting as e565
from scripts.ml.pool_magnification_masks import Archive
from scripts.ml.run_e563_h1_residual90_ridge import open_archives


EVIDENCE = shared.EVIDENCE
SCORE_MANIFEST = "e565-1-epithelium-scores-{}.job.json"


def tile_values(x, y):
    """Mask pixels of a synthetic tile: faint, moderate or strong epithelium."""
    faint = np.array([0, 1, 1, 127], dtype=np.uint8)
    strong = np.array([0, 128, 255, 255], dtype=np.uint8)
    return strong if (x // 224 + y // 224) % 2 else faint


def stub_overlay(calls):
    def overlay(roi, paths, x, y, mpp_x, mpp_y):
        calls.append(
            (
                roi.bounds,
                *(column.to_pylist() for column in (paths, x, y, mpp_x, mpp_y)),
            )
        )
        return [
            np.ma.array(tile_values(a, b))
            for a, b in zip(x.to_pylist(), y.to_pylist(), strict=True)
        ]

    names = ("ratiopath", "ratiopath.tiling", "ratiopath.tiling.overlays")
    modules = {name: types.ModuleType(name) for name in names}
    modules[names[-1]]._tile_overlay = overlay
    return patch.dict(sys.modules, modules)


def payload(job):
    container = job["spec"]["template"]["spec"]["containers"][0]
    env = {item["name"]: item["value"] for item in container["env"]}
    return json.loads(gzip.decompress(base64.b64decode(env[shared.PAYLOAD_ENV])))


class EpitheliumScoreTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.calls = []
        stub = stub_overlay(self.calls)
        stub.start()
        self.addCleanup(stub.stop)
        self.masks = self.root / "masks"
        self.masks.mkdir()
        self.slides = [
            self.slide("slide-a", "train", 130),
            self.slide("slide-b", "train", 2),
            self.slide("slide-c", "val", 3),
        ]
        # A test slide without mask or archive: development must never look for it.
        self.slides.append(self.slides[0] | {"slide_id": "slide-t", "split": "test"})
        self.config = {
            "scope": "development",
            "archive": {},
            "epithelium_root": str(self.masks),
            "selection": {"uri": str(self.root)},
        }
        (self.root / "manifest.json").write_text("{}")
        self.pin()

    def slide(self, name, split, tiles):
        slide = {
            "slide_id": name,
            "split": split,
            "path": f"/data/{name}.mrxs",
            "tile_extent_x": 224,
            "tile_extent_y": 224,
            "mpp_x": 0.48,
            "mpp_y": 0.49,
            "tile_count": tiles,
        }
        (self.masks / f"{name}.tiff").touch()
        chosen = pd.DataFrame(
            {
                "x": 224 * np.arange(tiles),
                "y": np.zeros(tiles, dtype=np.int64),
                "epithelium_overlap": np.nan,
            }
        )
        _restore_scores(chosen, slide, "epithelium_overlap", self.masks)
        # The archive was written before that scorer was corrected.
        chosen["epithelium_overlap"] = [
            np.mean(tile_values(x, 0) != 0) for x in chosen["x"]
        ]
        folder = self.root / split
        folder.mkdir(exist_ok=True)
        pq.write_table(
            pa.Table.from_pandas(chosen, preserve_index=False),
            folder / f"{name}.parquet",
        )
        return slide

    def pin(self):
        for split in ("train", "val"):
            folder = self.root / split
            files = {
                path.stem: {"name": path.name, "bytes": path.stat().st_size}
                for path in sorted(folder.glob("*.parquet"))
            }
            rows = [row for row in self.slides if row["split"] == split]
            self.config["archive"][split] = {
                "uri": str(folder),
                "inventory_sha256": digest(files),
                "slides": len(rows),
                "tiles": sum(row["tile_count"] for row in rows),
            }

    def run_worker(self):
        manifest = {
            "slides": self.slides,
            "recovered_score_sources": {"epithelium_overlap": "masks"},
        }
        self.output = self.root / "out" / "development"
        self.stdout = io.StringIO()
        with (
            patch.object(worker, "load_manifest", lambda path: manifest),
            patch.object(
                worker,
                "ProcessPoolExecutor",
                lambda workers, mp_context: ThreadPoolExecutor(workers),
            ),
            contextlib.redirect_stdout(self.stdout),
        ):
            return worker.run(self.config, self.output, self.root / "scratch", 2)

    def test_faint_probability_is_not_epithelial_area(self):
        faint = tile_values(0, 0)
        area, mean, nonzero = worker.pixel_scores(faint)
        self.assertEqual(nonzero, 0.75)  # The archived score of this tile.
        self.assertEqual(area, 0.0)  # Value 127 is probability 0.498.
        self.assertAlmostEqual(mean, 129 / 4 / 255)
        self.assertEqual(worker.pixel_scores(tile_values(224, 0))[0], 0.75)
        self.assertEqual(worker.pixel_scores(np.array([])), (0.0, 0.0, 0.0))

    def test_reads_the_same_overlays_as_the_original_scorer(self):
        original = [call for call in self.calls if "slide-a" in call[1][0]]
        self.assertEqual([len(call[1]) for call in original], [128, 2])
        self.calls.clear()
        xy = np.column_stack([224 * np.arange(130), np.zeros(130, dtype=np.int64)])
        list(worker.tile_pixels(self.masks / "slide-a.tiff", xy, self.slides[0]))
        self.assertEqual(self.calls, original)

    def test_publishes_scores_that_the_rerun_entry_point_accepts(self):
        self.calls.clear()
        report = self.run_worker()
        self.assertFalse(any("slide-t" in call[1][0] for call in self.calls))
        for text in (self.stdout.getvalue(), json.dumps(report)):
            self.assertNotIn("slide-", text)
        self.assertEqual(
            json.loads((self.output / "manifest.json").read_bytes()), report
        )
        files = {
            split: {
                "path": str(self.output.parent / row["file"]),
                "sha256": row["sha256"],
            }
            for split, row in report["artifacts"].items()
        }
        self.assertEqual(set(files), {"train", "val"})
        for score, faint, strong in (
            ("epithelium_area_p50", 0.0, 0.75),
            ("epithelium_mean_probability", 129 / 1020, 638 / 1020),
        ):
            bags = rerun.load_scores({"column": score, "files": files})
            self.assertEqual(set(bags), {"slide-a", "slide-b", "slide-c"})
            np.testing.assert_allclose(bags["slide-c"][1], [faint, strong, faint])
        table = pq.read_table(files["train"]["path"])
        self.assertEqual(table.schema.names, ["slide_id", "x", "y", *worker.SCORES])
        self.assertEqual(report["artifacts"]["train"]["tiles"], 132)
        with self.assertRaises(FileExistsError):
            self.run_worker()

    def change_archive(self, column):
        path = self.root / "val" / "slide-c.parquet"
        table = pq.read_table(path)
        index = table.schema.get_field_index("epithelium_overlap")
        pq.write_table(table.set_column(index, "epithelium_overlap", column), path)
        self.pin()

    def test_stops_when_one_tile_or_mask_differs(self):
        self.change_archive(pa.array([0.75, 0.75, 0.75 - 1e-6]))
        with self.assertRaisesRegex(ValueError, "does not reproduce"):
            self.run_worker()
        self.assertIn('"mismatched_tiles": 1', self.stdout.getvalue())
        self.assertFalse(self.output.exists())
        # 1 - zero_fraction instead of mean(pixel != 0) is rounding, not a change.
        self.change_archive(pa.array([0.75, 0.75, np.nextafter(0.75, 1)]))
        self.run_worker()

    def test_stops_on_a_missing_mask_null_score_or_changed_archive(self):
        (self.masks / "slide-b.tiff").unlink()
        with self.assertRaisesRegex(ValueError, "does not reproduce"):
            self.run_worker()
        self.assertIn('"missing_masks": 1', self.stdout.getvalue())
        (self.masks / "slide-b.tiff").touch()
        self.change_archive(pa.array([0.75, 0.75, None]))
        with self.assertRaisesRegex(ValueError, "non-null"):
            self.run_worker()
        self.config["archive"]["train"]["inventory_sha256"] = "0"
        with self.assertRaisesRegex(ValueError, "inventory changed"):
            self.run_worker()
        self.assertFalse(self.output.exists())


class ScoreJobTest(unittest.TestCase):
    def test_development_and_test_are_separate_policy_compliant_jobs(self):
        card = yaml.safe_load((score_job.ROOT / score_job.CARD).read_text())
        jobs = {scope: score_job.render(scope) for scope in worker.SCOPES}
        self.assertNotIn(
            "_test", json.dumps(payload(jobs["development"])["screen-config.json"])
        )
        for scope, splits in worker.SCOPES.items():
            job = jobs[scope]
            saved = EVIDENCE / SCORE_MANIFEST.format(scope)
            self.assertEqual(json.loads(saved.read_bytes()), job)
            pod = job["spec"]["template"]["spec"]
            container = pod["containers"][0]
            self.assertNotIn("activeDeadlineSeconds", {**job["spec"], **pod})
            self.assertNotIn("ephemeral-storage", json.dumps(container["resources"]))
            self.assertEqual(pod["volumes"][1]["emptyDir"], {})
            masks, output, _ = container["volumeMounts"]
            self.assertTrue(masks["readOnly"])
            config = json.loads(payload(job)["screen-config.json"])
            self.assertEqual(set(config["archive"]), set(splits))
            self.assertNotIn("data_mapping", config)
            for split in splits:
                artifact = card["artifacts"][split]["file"]
                self.assertEqual(artifact, f"{scope}/{worker.FILE.format(split=split)}")
                folder = Path(card["artifact_root"]).relative_to("/mnt/projects")
                target = Path(output["mountPath"]) / folder.relative_to(
                    output["subPath"]
                )
                self.assertIn(f"--output {target}/{scope} ", container["args"][0])
        hold = shared.PREFIX + "hold"
        self.assertIn(hold, jobs["test"]["metadata"]["annotations"])
        self.assertNotIn(hold, jobs["development"]["metadata"]["annotations"])

    def test_overlay_packages_match_the_lock(self):
        lock = tomllib.loads((score_job.ROOT / "uv.lock").read_text())
        packages = {row["name"]: row for row in lock["package"]}
        for requirement in score_job.OVERLAY_REQUIREMENTS:
            name, _, version = requirement.replace("[data]", "").partition("==")
            if name.startswith("torch "):
                self.assertIn(f"torch-{packages['torch']['version']}", requirement)
            elif name.startswith("ratiopath "):
                commit = packages["ratiopath"]["source"]["git"].split("#")[1]
                self.assertTrue(requirement.endswith(f".git@{commit}"))
            elif name != "openslide-bin":
                self.assertEqual(version, packages[name]["version"], name)

    def test_payload_holds_every_imported_module(self):
        with tempfile.TemporaryDirectory() as root:
            for name, text in payload(score_job.render("development")).items():
                path = Path(root) / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            subprocess.run(
                [sys.executable, "-m", score_job.ENTRY, "--help"],
                cwd=root,
                check=True,
                capture_output=True,
            )


class WeightingRerunTest(unittest.TestCase):
    def card(self, test_sha="<run_id>"):
        card = yaml.safe_load((score_job.ROOT / score_job.CARD).read_text())
        shas = {"train": "a" * 64, "val": "b" * 64, "test": test_sha}
        for split, sha in shas.items():
            card["artifacts"][split]["sha256"] = sha
        return card

    def test_refuses_scores_that_are_not_published(self):
        card = self.card()
        card["artifacts"]["val"]["sha256"] = "<run_id>"
        with self.assertRaisesRegex(ValueError, "Publish"):
            ridge_job.render(card=card)

    def test_changes_only_the_epithelium_score(self):
        old = payload(r565.render())
        old_config = json.loads(old.pop(shared.CONFIG_NAME))
        seen = set()
        for score, role in (
            (shared.PRIMARY_SCORE, "primary"),
            (ridge_job.SENSITIVITY_SCORE, "sensitivity"),
        ):
            job = ridge_job.render(score, card=self.card())
            sources = payload(job)
            config = json.loads(sources.pop(shared.CONFIG_NAME))
            sources.pop(shared.ENTRY.replace(".", "/") + ".py")
            self.assertEqual(sources, old)
            scores = config.pop("epithelium_scores")
            self.assertEqual(scores["column"], score)
            self.assertEqual(set(scores["files"]), {"train", "val"})
            label = config.pop("rerun")["experiment"]
            self.assertEqual(config, old_config)
            notes = job["metadata"]["annotations"]
            self.assertEqual(notes[shared.PREFIX + "role"], role)
            self.assertNotIn("20261210", job["metadata"]["name"])
            command = job["spec"]["template"]["spec"]["containers"][0]["args"][0]
            self.assertIn("E565-1 epithelial weighting worker failed.", command)
            seen.add(job["metadata"]["name"])
            with tempfile.TemporaryDirectory() as root:
                path = Path(root) / "result.json"
                path.write_text(json.dumps({"experiment": label}))
                if role == "primary":
                    shared.parent_result(path, "E565-1")
                else:
                    with self.assertRaisesRegex(ValueError, "not an E565-1"):
                        shared.parent_result(path, "E565-1")
        self.assertEqual(len(seen), 2)

    def test_corrected_scores_reach_the_archives_opened_by_e563(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            vectors = np.random.default_rng(0).normal(size=(3, e565.WIDTH))
            vectors = vectors.astype(np.float32)
            xy = {"x": [0, 224, 448], "y": [0, 0, 0]}
            corrected = np.array([0.0, 1.0, 0.25])
            files = {}
            for split in ("train", "val"):
                (root / split).mkdir()
                pq.write_table(
                    pa.table(
                        xy
                        | {
                            "embedding": pa.array(list(vectors)),
                            "residual_overlap": np.ones(3),
                            "epithelium_overlap": np.ones(3),
                        }
                    ),
                    root / split / f"{split}-slide.parquet",
                )
                path = root / f"{split}-scores.parquet"
                pq.write_table(
                    pa.table(
                        {"slide_id": [f"{split}-slide"] * 3}
                        | xy
                        | {"epithelium_area_p50": corrected}
                    ),
                    path,
                )
                files[split] = {"path": str(path), "sha256": file_digest(path)}
            roster = {f"{split}-slide": {"split": split} for split in files}
            uris = {split: str(root / split) for split in files}

            def pooled():
                archives, _ = open_archives({"uris": uris}, roster)
                table = archives["val"].table("val-slide", root, list(e565.COLUMNS))
                return e565.pool_slide(table, "val-slide")[0]

            before = pooled()
            with patch.object(Archive, "table", Archive.table):
                rerun.install(
                    rerun.load_scores({"column": "epithelium_area_p50", "files": files})
                )
                after = pooled()
        uniform, weighted, permuted = after
        np.testing.assert_array_equal(uniform, before[0])
        np.testing.assert_allclose(before[1], before[0], atol=1e-6)
        expected = np.average(vectors, axis=0, weights=0.5 + 0.5 * corrected)
        np.testing.assert_allclose(weighted, expected, atol=1e-6)
        self.assertGreater(np.abs(permuted - weighted).max(), 1e-3)


if __name__ == "__main__":
    unittest.main()
