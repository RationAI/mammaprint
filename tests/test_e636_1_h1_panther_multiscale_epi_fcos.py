"""E636-1: the added weight controls, the corrected replay and the rerun Job."""

import base64
import contextlib
import gzip
import hashlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from preprocessing.slide_statistics import file_digest
from scripts.ml import e595_ridge_core as core
from scripts.ml import render_corrected_epithelium_job as corrected
from scripts.ml import render_e636_1_h1_panther_multiscale_epi_fcos_job as render
from scripts.ml import run_corrected_epithelium as rerun
from scripts.ml import run_e636_1_h1_panther_multiscale_epi_fcos as worker


e636 = worker.e636
OOF, VALIDATION = "grouped_oof_1428", "validation_304"
RESULTS = json.loads(
    (
        corrected.EVIDENCE / "e636-h1-panther-multiscale-epi-fcos-results-20261212.json"
    ).read_bytes()
)
TRAIN, VAL, TILES = 40, 12, 20
CARD = {
    "artifact_root": "/mnt/projects/mammaprint/scores",
    "artifacts": {
        split: {"file": f"{split}.private.parquet", "sha256": sha * 64}
        for split, sha in (("train", "a"), ("val", "b"))
    },
}


class SyntheticArchive:
    """Random bags whose archived overlap marks every tile as fully epithelial."""

    def __init__(self, ids):
        rng = np.random.default_rng(3)
        self.epithelium = {slide: rng.random(TILES) for slide in ids}
        self.tables = {
            slide: pa.table(
                {
                    "x": np.arange(TILES) * 224,
                    "y": np.zeros(TILES, dtype=np.int64),
                    "embedding": pa.FixedSizeListArray.from_arrays(
                        rng.normal(size=TILES * core.WIDTH).astype(np.float32),
                        core.WIDTH,
                    ),
                    "residual_overlap": np.ones(TILES),
                    "epithelium_overlap": np.ones(TILES),
                }
            )
            for slide in ids
        }

    def table(self, slide_id, scratch, columns):
        return self.tables[slide_id].select(columns)


def synthetic_cohort():
    ids = np.array([f"s{i:02d}" for i in range(TRAIN + VAL)], dtype=object)
    target = np.random.default_rng(5).uniform(-0.6, 0.6, len(ids))
    return types.SimpleNamespace(
        ids=ids,
        splits=np.array(["train"] * TRAIN + ["val"] * VAL, dtype=object),
        folds=np.arange(len(ids)) % 5,
        families=np.array([f"f{i}" for i in range(len(ids))], dtype=object),
        target=target,
        train_idx=np.arange(TRAIN),
        val_idx=np.arange(TRAIN, len(ids)),
        roster={slide: {"split": "train"} for slide in ids},
    )


def mean_metrics(cohort, archive, scores):
    """Metrics of the weighted slide mean, as the parent run would report them."""
    means = []
    for slide in cohort.ids:
        x = archive.tables[slide]["embedding"].combine_chunks().flatten().to_numpy()
        x = x.reshape(TILES, core.WIDTH)
        means.append(np.average(x, axis=0, weights=0.5 + 0.5 * scores[slide]))
    predictions = core.score_cohorts(
        np.asarray(means, dtype=np.float32),
        cohort.target,
        cohort.families,
        cohort.folds,
        cohort.train_idx,
        cohort.val_idx,
    )
    return {
        name: core.arm_metrics(cohort.target[rows], predictions[name])
        for name, rows in ((OOF, cohort.train_idx), (VALIDATION, cohort.val_idx))
    }


class RerunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(scratch.cleanup)
        cls.root = Path(scratch.name)
        cls.cohort = synthetic_cohort()
        cls.archive = SyntheticArchive(cls.cohort.ids)
        scores = cls.root / "scores.parquet"
        pq.write_table(
            pa.table(
                {
                    "slide_id": np.repeat(cls.cohort.ids.astype(str), TILES),
                    "x": np.tile(np.arange(TILES) * 224, len(cls.cohort.ids)),
                    "y": np.zeros(TILES * len(cls.cohort.ids), dtype=np.int64),
                    "epithelium_area_p50": np.concatenate(
                        [cls.archive.epithelium[slide] for slide in cls.cohort.ids]
                    ),
                }
            ),
            scores,
        )
        ones = {slide: np.ones(TILES) for slide in cls.cohort.ids}
        uniform = mean_metrics(cls.cohort, cls.archive, ones)
        cls.archived_mean = uniform
        cls.corrected_mean = mean_metrics(
            cls.cohort, cls.archive, cls.archive.epithelium
        )
        cls.config = {
            "archive": {"inventory": {}},
            "fcos": {},
            "verify_parent_counts": False,
            "rerun": {"experiment": "E636-1", "worker": worker.__name__},
            "epithelium_scores": {
                "column": "epithelium_area_p50",
                "files": {
                    "train": {"path": str(scores), "sha256": file_digest(scores)}
                },
            },
            "witness": {
                "e563": {
                    name: {"arm_metrics": {"h1_residual90": metrics}}
                    for name, metrics in uniform.items()
                }
            },
        }
        cls.original = cls.run_worker(e636.main, uniform)
        cls.result = cls.run_worker(rerun.main, cls.corrected_mean)

    @classmethod
    def run_worker(cls, main, epithelial_mean):
        config = cls.root / "config.json"
        config.write_text(
            json.dumps(
                cls.config
                | {
                    "witness": cls.config["witness"]
                    | {
                        "e565": {
                            name: {"arm_metrics": {"epithelial_weighted": metrics}}
                            for name, metrics in epithelial_mean.items()
                        }
                    }
                }
            )
        )
        rng = np.random.default_rng(7)
        densities = rng.random(TRAIN) * 5, rng.random(VAL) * 5
        archives = {"train": cls.archive, "val": cls.archive}
        output = io.StringIO()
        with (
            patch.multiple(
                e636,
                load_dev_cohort=lambda config: cls.cohort,
                refuse_unpublished=lambda arms: None,
                fetch_fcos_densities=lambda *args: densities,
                open_archives=lambda *args: (archives, {}),
                DRAWS=20,
                # The rerun replaces these three, so restore them afterwards.
                _encode_fold_multiscale=e636._encode_fold_multiscale,
                _score_split_arms=e636._score_split_arms,
                summarize_cohort=e636.summarize_cohort,
            ),
            patch.object(core, "DRAWS", 20),
            patch.object(SyntheticArchive, "table", SyntheticArchive.table),
            patch.object(rerun, "Archive", SyntheticArchive),
            patch.object(
                sys,
                "argv",
                ["worker", "--config", str(config), "--scratch", str(cls.root)],
            ),
            contextlib.redirect_stdout(output),
        ):
            main()
        return json.loads(output.getvalue())

    def test_corrects_the_weights_and_keeps_the_uniform_arms(self):
        self.assertEqual(self.result["experiment"], "E636-1")
        for name in (OOF, VALIDATION):
            before = self.original["cohorts"][name]["arm_metrics"]
            after = self.result["cohorts"][name]["arm_metrics"]
            # All archived scores are 1 here, so the defect makes weighting a no-op.
            self.assertAlmostEqual(
                before["panther_c16_epi"]["index_mae"],
                after["panther_c16_unif"]["index_mae"],
                places=6,
            )
            for arm in before:
                same = "unif" in arm
                self.assertEqual(before[arm] == after[arm], same, arm)
            maes = [
                after[f"panther_c16_{kind}"]["index_mae"]
                for kind in ("epi", "unif", "permuted")
            ]
            self.assertEqual(len(set(maes)), 3)

    def test_refuses_to_replay_the_archived_parent(self):
        with self.assertRaisesRegex(ValueError, "failed E565 epithelial replay"):
            self.run_worker(rerun.main, self.archived_mean)

    def test_keeps_the_original_structure_and_adds_the_component_contrasts(self):
        self.assertEqual(set(self.result), set(RESULTS))
        for name in (OOF, VALIDATION):
            saved, new = RESULTS["cohorts"][name], self.result["cohorts"][name]
            self.assertEqual(set(new), set(saved))
            self.assertEqual(
                set(new["arm_metrics"]) - set(saved["arm_metrics"]),
                {
                    f"panther_{arm}_{kind}"
                    for arm in worker.REPRESENTATIONS
                    for kind in ("unif", "permuted")
                }
                - {"panther_c24_unif", "panther_c24_permuted"},
            )
            self.assertLessEqual(set(saved["arm_metrics"]), set(new["arm_metrics"]))
            self.assertLessEqual(set(saved["contrasts"]), set(new["contrasts"]))
            for candidate, baseline, _ in worker.component_contrasts():
                contrast = new["contrasts"][f"{candidate}_minus_{baseline}"]
                self.assertEqual(len(contrast["delta_auroc_ci"]), 2)
                self.assertIn("strong_high_risk_misses_introduced", contrast)
        betas = self.result["fcos_betas"]
        self.assertEqual(betas[OOF][0].keys(), RESULTS["fcos_betas"][OOF][0].keys())
        for new, saved in (
            (betas[OOF][0]["betas"], RESULTS["fcos_betas"][OOF][0]["betas"]),
            (betas[VALIDATION], RESULTS["fcos_betas"][VALIDATION]),
        ):
            self.assertEqual(new.keys(), saved.keys())
            self.assertEqual(new["panther_c16_epi"].keys(), {"linear", "interaction"})

    def test_encodes_the_archived_blocks_unchanged(self):
        cohort, rows = self.cohort, np.arange(6)
        tiles = np.concatenate(
            [
                self.archive.tables[slide]["embedding"]
                .combine_chunks()
                .flatten()
                .to_numpy()
                .reshape(TILES, core.WIDTH)
                for slide in cohort.ids[:10]
            ]
        )
        models = e636.fit_multiscale_prototypes(tiles)
        archives = {"train": self.archive, "val": self.archive}
        args = rows, cohort.ids, cohort.splits, archives, models, self.root
        saved, saved_eff = e636._encode_fold_multiscale(*args)
        blocks, eff = worker.encode_fold(*args)
        self.assertEqual(set(saved), set(worker.ARCHIVED_BLOCKS))
        for key, block in saved.items():
            np.testing.assert_array_equal(blocks[key], block)
        for c in e636.SCALES:
            self.assertAlmostEqual(eff[c], saved_eff[c], places=12)


class RendererTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.parent = Path(scratch.name) / "e565-1.json"
        patcher = patch.object(corrected, "E565_1", self.parent)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write_parent(self):
        metrics = {"auroc": 0.5, "index_mae": 0.25, "wrong_signs": 1}
        self.parent.write_text(
            json.dumps(
                {
                    "experiment": "E565-1",
                    "cohorts": {
                        name: {"arm_metrics": {"epithelial_weighted": metrics}}
                        for name in (OOF, VALIDATION)
                    },
                }
            )
        )

    @staticmethod
    def payload(job):
        (container,) = job["spec"]["template"]["spec"]["containers"]
        env = {item["name"]: item["value"] for item in container["env"]}
        sources = json.loads(
            gzip.decompress(base64.b64decode(env[corrected.PAYLOAD_ENV]))
        )
        return json.loads(sources.pop(corrected.CONFIG_NAME)), sources, container

    def test_refuses_a_missing_parent_and_pending_scores(self):
        with self.assertRaisesRegex(FileNotFoundError, "Run E565-1"):
            render.render(CARD)
        self.write_parent()
        with self.assertRaisesRegex(ValueError, "Publish the corrected"):
            render.render(CARD | {"artifact_root": "/mnt/projects/<run_id>"})

    def test_changes_only_the_scores_the_parent_and_the_controls(self):
        self.write_parent()
        original = render.r636.render()
        job = render.render(CARD)
        old_config, old_sources, old = self.payload(original)
        config, sources, container = self.payload(job)
        added = {
            name.replace(".", "/") + ".py" for name in (corrected.ENTRY, render.WORKER)
        }
        self.assertEqual(set(sources) - set(old_sources), added)
        self.assertEqual(
            {k: v for k, v in sources.items() if k not in added}, old_sources
        )

        self.assertEqual(
            config.pop("rerun"), {"experiment": "E636-1", "worker": render.WORKER}
        )
        self.assertEqual(
            config.pop("epithelium_scores")["column"], "epithelium_area_p50"
        )
        for name in (OOF, VALIDATION):
            self.assertEqual(
                config["witness"]["e565"][name]["arm_metrics"]["epithelial_weighted"],
                {"auroc": 0.5, "index_mae": 0.25},
            )
        config["witness"]["e565"] = old_config["witness"]["e565"]
        self.assertEqual(config, old_config)

        annotations = job["metadata"]["annotations"]
        self.assertEqual(
            annotations[corrected.PREFIX + "e565-aggregate-sha256"],
            hashlib.sha256(self.parent.read_bytes()).hexdigest(),
        )
        self.assertEqual(
            annotations[corrected.PREFIX + "rerun-of"], original["metadata"]["name"]
        )
        self.assertEqual(job["metadata"]["name"], render.JOB)
        command = container["args"][0]
        self.assertIn(f"-m {corrected.ENTRY} --config", command)
        self.assertIn("E636-1 multi-scale", command)
        self.assertNotIn(render.r636.ENTRY, command)
        self.assertNotIn(original["metadata"]["name"], command)
        for key in ("image", "resources", "securityContext"):
            self.assertEqual(container[key], old[key])

    def test_follows_the_cluster_job_policy(self):
        self.write_parent()
        job = render.render(CARD)
        pod = job["spec"]["template"]["spec"]
        self.assertNotIn("ephemeral-storage", json.dumps(job))
        self.assertNotIn("sizeLimit", json.dumps(pod["volumes"]))
        self.assertNotIn("activeDeadlineSeconds", job["spec"] | pod)
        self.assertTrue(pod["volumes"][0]["persistentVolumeClaim"]["readOnly"])
        self.assertIn(render.corrected.E636_REPLAY_NODE, json.dumps(pod["affinity"]))


if __name__ == "__main__":
    unittest.main()
