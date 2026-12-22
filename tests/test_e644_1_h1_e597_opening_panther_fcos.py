"""E644-1: corrected epithelium scores change only the epithelium-weighted arms."""

import base64
import contextlib
import gzip
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from preprocessing.slide_statistics import file_digest
from scripts.ml import render_e644_1_h1_e597_opening_panther_fcos_job as render
from scripts.ml import run_corrected_epithelium as rerun
from scripts.ml import run_e628_h1_panther_epithelial_fcos as e628
from scripts.ml import run_e644_1_h1_e597_opening_panther_fcos as e644_1
from scripts.ml import run_e644_h1_e597_opening_panther_fcos as e644
from scripts.ml.pool_magnification_masks import Archive
from scripts.ml.render_e628_h1_panther_epithelial_fcos_job import _minimal_package
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    ROOT,
)
from tests.test_e644_e645_panther_followups import _make_synthetic_cohort


EVIDENCE = ROOT / "outputs/experiment-overview/evidence"
E644_R2 = EVIDENCE / "e644-h1-e597-opening-panther-fcos-r2.job.json"
COHORTS = ("grouped_oof_1428", "validation_304")
CELLS = [(x, y) for x in range(3) for y in range(3)] + [
    (5, 0), (5, 1), (7, 0), (9, 0), (11, 0), (13, 0), (15, 0), (17, 0), (19, 0)
]  # fmt: skip
WITNESS_ARMS = {
    "e563": ("h1_residual90",),
    "e565": ("epithelial_weighted",),
    "e597": ("opened",),
    "e636": render.E636_ARMS,
}


def metrics(arms, value):
    return {
        cohort: {
            "arm_metrics": {arm: {"auroc": value, "index_mae": value} for arm in arms}
        }
        for cohort in COHORTS
    }


class RerunTest(unittest.TestCase):
    """Run the real entry point on a synthetic cohort."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def run_worker(self, main, config):
        """Return the printed result and every random-removal mask."""
        cohort, archives = _make_synthetic_cohort()
        path = self.root / "config.json"
        path.write_text(json.dumps(config))
        argv = ["worker", "--config", str(path), "--scratch", str(self.root / "s")]
        grid = {"grid_origin_x": 0, "grid_origin_y": 0, "stride_x": 224}
        lattice = (
            {str(slide): grid | {"stride_y": 224} for slide in cohort.ids},
            [np.array(CELLS)] * len(cohort.ids),
            {},
        )
        density = tuple(
            np.linspace(0.1, 2.0, len(rows))
            for rows in (cohort.train_idx, cohort.val_idx)
        )
        masks, draw = {}, e644.count_matched_random_mask

        def recorded(slide, n, removed):
            masks[slide] = draw(slide, n, removed).tolist()
            return np.array(masks[slide])

        printed = io.StringIO()
        with contextlib.ExitStack() as stack:
            for name, value in {
                "WIDTH": 16,
                "PCA_DIM": 4,
                "SCALES": (2, 3, 4),
                "TOL": 10.0,
                "PANTHER_REPLAY_TOL": 10.0,
                "DRAWS": 50,
                "run": e644.run,
                "refuse_unpublished": lambda arms: None,
                "load_dev_cohort": lambda config: cohort,
                "fetch_fcos_densities": lambda *args: density,
                "open_archives": lambda *args: (archives, {}),
                "load_selection_and_cm5_lattice": lambda *args: lattice,
                "count_matched_random_mask": recorded,
            }.items():
                stack.enter_context(patch.object(e644, name, value))
            stack.enter_context(patch.object(e628, "WIDTH", 16))
            stack.enter_context(patch.object(rerun, "Archive", type(archives["val"])))
            stack.enter_context(patch.object(sys, "argv", argv))
            stack.enter_context(contextlib.redirect_stdout(printed))
            main()
        return json.loads(printed.getvalue()), masks

    def config(self):
        cohort, _ = _make_synthetic_cohort()
        xy = 448 * np.tile(CELLS, (len(cohort.ids), 1))
        path = self.root / "scores.parquet"
        pq.write_table(
            pa.table(
                {
                    "slide_id": np.repeat(cohort.ids.astype(str), len(CELLS)),
                    "x": xy[:, 0],
                    "y": xy[:, 1],
                    "epithelium_area_p50": np.random.default_rng(1).random(len(xy)),
                }
            ),
            path,
        )
        source = {"path": str(path), "sha256": file_digest(path)}
        return {
            "archive": {"uris": {}, "inventory": {}},
            "fcos": {},
            "selection": {},
            "verify_parent_counts": False,
            "witness": {key: metrics(arms, 0.5) for key, arms in WITNESS_ARMS.items()},
            "rerun": {"experiment": "E644-1", "worker": render.WORKER},
            "epithelium_scores": {
                "column": "epithelium_area_p50",
                "files": {"train": source},
            },
        }

    def test_only_epithelium_weighted_arms_change(self):
        config = self.config()
        before, old_masks = self.run_worker(e644.main, config)
        after, new_masks = self.run_worker(rerun.main, config)
        self.assertEqual(before["experiment"], "E644")
        self.assertEqual(after["experiment"], "E644-1")
        # The opening and the E644 random-removal draw do not depend on the score.
        self.assertEqual(before["opening_coverage"], after["opening_coverage"])
        self.assertGreater(after["opening_coverage"]["train"]["removed_tiles"], 0)
        self.assertEqual(old_masks, new_masks)
        for cohort in COHORTS:
            old = before["cohorts"][cohort]["arm_metrics"]
            new = after["cohorts"][cohort]["arm_metrics"]
            self.assertEqual(old.keys(), new.keys())
            for arm in old:
                uniform = arm in ("uniform", "opened_uniform")
                self.assertEqual(old[arm] == new[arm], uniform, (cohort, arm))

    def test_renaming_the_original_worker_would_change_the_control(self):
        mask = e644.count_matched_random_mask("slide", 40, 10)
        with patch.object(e644, "EXPERIMENT", "E644-1"):
            renamed = e644.count_matched_random_mask("slide", 40, 10)
        self.assertFalse(np.array_equal(mask, renamed))
        self.assertEqual((e644.EXPERIMENT, e644_1.EXPERIMENT), ("E644", "E644-1"))

    def test_corrected_reads_do_not_touch_the_tiler_archive(self):
        tiler, selection = self.root / "tiler", self.root / "selection"
        tiler.mkdir()
        selection.mkdir()
        cells = np.array(CELLS)
        pq.write_table(pa.table({"id": ["source"]}), tiler / "slides.parquet")
        pq.write_table(
            pa.table(
                {
                    "slide_id": ["source"] * len(cells),
                    "x": 448 * cells[:, 0],
                    "y": 448 * cells[:, 1],
                    "cancer_overlap": np.full(len(cells), 0.75),
                    "epithelium_overlap": np.ones(len(cells)),
                }
            ),
            tiler / "tiles.parquet",
        )
        entry = {
            "slide_id": "slide",
            "source_slide_id": "source",
            "grid_origin_x": 0,
            "grid_origin_y": 0,
            "stride_x": 224,
            "stride_y": 224,
            "grid_count": len(cells),
            "source_tile_count": len(cells),
        }
        manifest = {
            "level": 1,
            "cap": 3000,
            "seed": 42,
            "tiling_source": str(tiler),
            "grid": {"phase": [0, 0]},
            "slides": [entry],
        }
        body = json.dumps(manifest, sort_keys=True).encode()
        manifest["digest"] = hashlib.sha256(body).hexdigest()
        path = selection / "manifest.json"
        path.write_text(json.dumps(manifest))
        with (
            patch.object(e644, "SELECTION_SHA256", file_digest(path)),
            patch.object(e644, "SELECTION_DIGEST", manifest["digest"]),
            patch.object(Archive, "table", Archive.table),
        ):
            # No slide has a corrected score, so any corrected read would raise.
            rerun.install({})
            _, lattice, _ = e644.load_selection_and_cm5_lattice(
                {"uri": str(selection), "tiler": str(tiler)},
                {"slide": {}},
                np.array(["slide"]),
                self.root,
            )
        np.testing.assert_array_equal(lattice[0], cells)


class RendererTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.paths = {name: self.root / f"{name}.json" for name in ("E565_1", "E636_1")}
        for name, path in self.paths.items():
            patcher = patch.object(render, name, path)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.card = {
            "artifact_root": "/mnt/projects/mammaprint/scores",
            "artifacts": {
                split: {"file": f"{split}.parquet", "sha256": digit * 64}
                for split, digit in (("train", "a"), ("val", "b"))
            },
        }

    def save_parents(self):
        for name, key, value in (("E565_1", "e565", 0.25), ("E636_1", "e636", 0.75)):
            result = {
                "experiment": name.replace("_", "-"),
                "cohorts": metrics(WITNESS_ARMS[key], value),
            }
            self.paths[name].write_text(json.dumps(result))

    @staticmethod
    def payload(job):
        container = job["spec"]["template"]["spec"]["containers"][0]
        env = {item["name"]: item["value"] for item in container["env"]}
        sources = json.loads(gzip.decompress(base64.b64decode(env[PAYLOAD_ENV])))
        config = json.loads(sources.pop(CONFIG_NAME))
        return sources, config, container, env

    def test_refuses_missing_parents_and_unpublished_scores(self):
        with self.assertRaisesRegex(FileNotFoundError, "Run E565-1"):
            render.render(self.card)
        self.save_parents()
        self.paths["E636_1"].unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Run E636-1"):
            render.render(self.card)
        self.save_parents()
        with self.assertRaisesRegex(ValueError, "Publish the corrected"):
            render.render(self.card | {"artifact_root": "/mnt/projects/<run_id>"})

    def test_job_changes_only_the_scores_and_their_replays(self):
        self.save_parents()
        original = json.loads(E644_R2.read_text())
        job = render.render(self.card)
        old_sources, old_config, old, _ = self.payload(original)
        sources, config, new, env = self.payload(job)

        # The archived E644-r2 sources are unchanged and the import closure is complete.
        added = {
            path: (ROOT / path).read_text()
            for path in (
                "scripts/ml/run_corrected_epithelium.py",
                render.WORKER.replace(".", "/") + ".py",
            )
        }
        self.assertEqual(sources, old_sources | added)
        self.assertLessEqual(
            set(_minimal_package("scripts.ml.run_corrected_epithelium")), sources.keys()
        )
        self.assertLess(len(env[PAYLOAD_ENV]), 120 * 1024)

        self.assertEqual(
            config.pop("rerun"), {"experiment": "E644-1", "worker": render.WORKER}
        )
        self.assertEqual(
            config.pop("epithelium_scores")["column"], "epithelium_area_p50"
        )
        old_config["witness"]["e565"] = metrics(WITNESS_ARMS["e565"], 0.25)
        old_config["witness"]["e636"] = metrics(WITNESS_ARMS["e636"], 0.75)
        self.assertEqual(config, old_config)

        self.assertEqual(job["metadata"]["name"], render.JOB)
        notes, old_notes = (x["metadata"]["annotations"] for x in (job, original))
        for name, path in self.paths.items():
            key = f"{render.PREFIX}{name[:4].lower()}-aggregate-sha256"
            self.assertEqual(notes[key], file_digest(path))
        changed = {key for key in old_notes if notes[key] != old_notes[key]}
        self.assertEqual(
            {key.removeprefix(render.PREFIX) for key in changed},
            {
                "scope",
                "e565-aggregate-sha256",
                "e636-aggregate-sha256",
                "source-payload-sha256",
                "input-config-sha256",
            },
        )
        command = new["args"][0]
        self.assertIn("-m scripts.ml.run_corrected_epithelium --config", command)
        self.assertIn("E644-1 opening+PANTHER+FCOS worker failed", command)
        self.assertNotIn(original["metadata"]["name"], command)

        self.assertEqual(new["resources"], old["resources"])
        affinity = job["spec"]["template"]["spec"]["affinity"]
        self.assertIn("kub-cs1.priv.cerit-sc.cz", json.dumps(affinity))
        self.assertEqual(new["image"], old["image"])
        self.assertEqual(new["volumeMounts"][2:], old["volumeMounts"])
        self.assertNotIn("activeDeadlineSeconds", json.dumps(job))
        self.assertNotIn("ephemeral-storage", json.dumps(job))
        self.assertNotIn("sizeLimit", json.dumps(job))


if __name__ == "__main__":
    unittest.main()
