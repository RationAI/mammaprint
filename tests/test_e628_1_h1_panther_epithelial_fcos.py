"""E628-1: the E619 archive-order arm, its paired contrasts and the derived Job."""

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

from scripts.ml import render_corrected_epithelium_job as corrected
from scripts.ml import render_e628_1_h1_panther_epithelial_fcos_job as render
from scripts.ml import run_corrected_epithelium as rerun
from scripts.ml import run_e619_h1_panther_pooling as e619
from scripts.ml import run_e628_1_h1_panther_epithelial_fcos as worker
from scripts.ml.e595_ridge_core import arm_metrics, cohort_draws, draw_digest
from scripts.ml.fit_optimus_l1_benchmark import cross_validation
from scripts.ml.panther_core import DevCohort


WIDTH = 24
COHORTS = ("grouped_oof_1428", "validation_304")
E628_ARMS = (
    "uniform",
    "epithelial_weighted",
    "uniform_plus_fcos",
    "epithelial_plus_fcos",
    "panther_c16_permuted",
    *worker.COMPARED,
)


def synthetic_cohort(train=30, val=8):
    rng = np.random.default_rng(3)
    count = train + val
    ids = np.array([f"s{i:02d}" for i in range(count)], dtype=object)
    splits = np.array(["train"] * train + ["val"] * val, dtype=object)
    target = rng.permutation(np.linspace(-0.7, 0.7, count))
    return DevCohort(
        roster={s: {"split": split} for s, split in zip(ids, splits, strict=True)},
        ids=ids,
        splits=splits,
        records=ids,
        folds=np.array([i % 3 for i in range(train)] + [-1] * val),
        families=ids,
        target=target,
        train_idx=np.arange(train),
        val_idx=np.arange(train, count),
    )


def synthetic_bags(cohort):
    """Bags above the 64-tile sample cap, with rows out of coordinate order."""
    rng = np.random.default_rng(4)
    centers = rng.normal(scale=3, size=(6, WIDTH))
    bags = {}
    for slide, target in zip(cohort.ids, cohort.target, strict=True):
        count = int(rng.integers(90, 130))
        vectors = centers[rng.integers(0, 6, count)] + rng.normal(size=(count, WIDTH))
        vectors[:, 0] += target
        xy = np.column_stack([rng.permutation(count) * 224, np.zeros(count, int)])
        bags[slide] = xy, vectors.astype(np.float32)
    return bags


def e619_reference(cohort, bags, root):
    """Score the C=16 + mean arm with E619's own functions."""
    samples = []
    for slide, (xy, vectors) in bags.items():
        path = Path(root) / f"{slide}.parquet"
        embedding = pa.array(list(vectors), pa.list_(pa.float32()))
        pq.write_table(
            pa.table({"x": xy[:, 0], "y": xy[:, 1], "embedding": embedding}), path
        )
        samples.append(e619.sample_slide_mean_and_tiles(path, slide, WIDTH)[1])
    train, val = cohort.train_idx, cohort.val_idx
    folds = cross_validation(train, cohort.folds, cohort.families, cohort.target)
    scores = np.empty(len(cohort.ids))
    for fit, held in [(fit, held) for _, fit, held in folds] + [(train, val)]:
        model = e619.fit_prototype_models(np.concatenate([samples[i] for i in fit]))[16]
        x = np.stack([e619.panther_encode(v, model)[1] for _, v in bags.values()])
        scores[held] = e619.score_fold_matrix(x, cohort.target, fit, held)
    return {"grouped_oof_1428": scores[train], "validation_304": scores[val]}


class ArchiveOrderArmTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cohort = synthetic_cohort()
        cls.bags = synthetic_bags(cls.cohort)
        with tempfile.TemporaryDirectory() as root:
            cls.reference = e619_reference(cls.cohort, cls.bags, root)
        cls.witness = {
            name: {
                metric: arm_metrics(cls.targets(name), scores)[metric]
                for metric in ("auroc", "index_mae")
            }
            for name, scores in cls.reference.items()
        }

    @classmethod
    def targets(cls, name):
        cohort = cls.cohort
        train = name == "grouped_oof_1428"
        return cohort.target[cohort.train_idx if train else cohort.val_idx]

    def test_archive_order_reproduces_e619_and_coordinate_order_does_not(self):
        scores = worker.e619_scores(lambda s: self.bags[s][1], self.cohort, 2)
        for name in COHORTS:
            np.testing.assert_allclose(scores[name], self.reference[name], atol=1e-7)
        for row in worker.e619_replay(scores, self.cohort, self.witness).values():
            self.assertTrue(row["within_tolerance"])

        def coordinate_order(slide):
            xy, vectors = self.bags[slide]
            return vectors[np.lexsort((xy[:, 1], xy[:, 0]))]

        scores = worker.e619_scores(coordinate_order, self.cohort, 2)
        replay = worker.e619_replay(scores, self.cohort, self.witness)
        self.assertFalse(all(row["within_tolerance"] for row in replay.values()))

    def test_replay_rejects_missing_scores(self):
        scores = {name: values.copy() for name, values in self.reference.items()}
        scores["validation_304"][0] = np.nan
        with self.assertRaisesRegex(ValueError, "unscored"):
            worker.e619_replay(scores, self.cohort, self.witness)

    def test_entry_point_reports_the_arm_beside_the_e628_arms(self):
        cohort, rng = self.cohort, np.random.default_rng(5)
        config = {
            "rerun": {"experiment": "E628-1", "worker": render.WORKER},
            "epithelium_scores": {"column": "epithelium_area_p50", "files": {}},
            "e619": {"archive": {"inventory": {"train": 1}}, "witness": self.witness},
        }

        def e628_run(config, scratch, threads):
            cohorts = {}
            for name in COHORTS:
                target = self.targets(name)
                families = np.arange(len(target)).astype(str)
                scores = {
                    arm: target + rng.normal(size=len(target)) for arm in E628_ARMS
                }
                uniform, epithelial = (
                    arm_metrics(target, scores[arm])
                    for arm in ("uniform", "epithelial_weighted")
                )
                digest = draw_digest(cohort_draws(target, families))
                cohorts[name] = worker.e628.summarize_cohort(
                    name, target, families, scores, uniform, epithelial, digest, {}
                )
            return {"experiment": worker.e628.EXPERIMENT, "cohorts": cohorts}

        output = io.StringIO()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "config.json"
            path.write_text(json.dumps(config))
            argv = ["rerun", "--config", str(path), "--scratch", root]
            with (
                patch.object(sys, "argv", argv),
                patch.object(rerun.Archive, "table", rerun.Archive.table),
                patch.object(worker, "load_dev_cohort", lambda config: cohort),
                patch.object(
                    worker, "e619_bags", lambda *args: lambda s: self.bags[s][1]
                ),
                patch.object(worker.e628, "EXPERIMENT", "E628"),
                patch.object(
                    worker.e628, "summarize_cohort", worker.e628.summarize_cohort
                ),
                patch.object(worker.e628, "run", e628_run),
                contextlib.redirect_stdout(output),
            ):
                rerun.main()
        replay, result = map(json.loads, output.getvalue().splitlines())
        self.assertEqual(replay.keys(), {"e619_replay_abs_diff"})
        self.assertEqual(replay["e619_replay_abs_diff"], result["e619_replay_abs_diff"])
        self.assertEqual(result["experiment"], "E628-1")
        self.assertEqual(result["epithelium_score"], "epithelium_area_p50")
        for name in COHORTS:
            row = result["cohorts"][name]
            expected = arm_metrics(self.targets(name), self.reference[name])
            self.assertAlmostEqual(
                row["arm_metrics"][worker.ARM]["index_mae"], expected["index_mae"], 6
            )
            self.assertIn(f"{worker.ARM}_minus_uniform", row["contrasts"])
            for arm in worker.COMPARED:
                contrast = row["contrasts"][f"{arm}_minus_{worker.ARM}"]
                self.assertAlmostEqual(
                    contrast["delta_auroc"],
                    row["arm_metrics"][arm]["auroc"]
                    - row["arm_metrics"][worker.ARM]["auroc"],
                )
                self.assertEqual(len(contrast["delta_auroc_ci"]), 2)


class RenderTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.parent = self.root / "e565-1.json"
        self.card = self.root / "card.yaml"
        for target, name, path in (
            (render, "E565_1", self.parent),
            (corrected, "CARD", str(self.card)),
        ):
            patcher = patch.object(target, name, path)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.write_card("scores")

    def write_card(self, directory):
        artifacts = {
            split: {"file": f"{split}.parquet", "sha256": digit * 64}
            for split, digit in (("train", "a"), ("val", "b"))
        }
        root = f"/mnt/projects/mammaprint/{directory}"
        self.card.write_text(
            json.dumps({"artifact_root": root, "artifacts": artifacts})
        )

    def write_parent(self, experiment="E565-1"):
        metrics = {"epithelial_weighted": {"auroc": 0.5, "index_mae": 0.25}}
        cohorts = {name: {"arm_metrics": metrics} for name in COHORTS}
        self.parent.write_text(
            json.dumps({"experiment": experiment, "cohorts": cohorts})
        )

    @staticmethod
    def payload(job):
        container = job["spec"]["template"]["spec"]["containers"][0]
        env = {item["name"]: item["value"] for item in container["env"]}
        payload = base64.b64decode(env[render.PAYLOAD_ENV])
        return json.loads(gzip.decompress(payload)), container

    def test_refuses_missing_or_pending_inputs(self):
        with self.assertRaisesRegex(FileNotFoundError, "Run E565-1"):
            render.render()
        self.write_parent("E565")
        with self.assertRaisesRegex(ValueError, "not an E565-1"):
            render.render()
        self.write_parent()
        self.write_card("<run_id>")
        with self.assertRaisesRegex(ValueError, "Publish"):
            render.render()

    def test_derives_the_job_from_the_submitted_e628_manifest(self):
        self.write_parent()
        job = render.render()
        manifest = corrected.EVIDENCE / "e628-h1-panther-epithelial-fcos.job.json"
        original = json.loads(manifest.read_text())
        files, container = self.payload(job)
        old_files, old_container = self.payload(original)

        config = json.loads(files.pop(render.CONFIG_NAME))
        old_config = json.loads(old_files.pop(render.CONFIG_NAME))
        self.assertEqual({path: files[path] for path in old_files}, old_files)
        self.assertEqual(
            files.keys() - old_files.keys(),
            {
                "scripts/ml/panther_core.py",
                "scripts/ml/run_corrected_epithelium.py",
                "scripts/ml/run_e628_1_h1_panther_epithelial_fcos.py",
            },
        )
        self.assertEqual(
            config.pop("rerun"), {"experiment": "E628-1", "worker": render.WORKER}
        )
        scores = config.pop("epithelium_scores")
        self.assertEqual(scores["column"], "epithelium_area_p50")
        added = config.pop("e619")
        self.assertIn("qc_residual90", added["archive"]["uris"]["train"])
        witness = added["witness"]["grouped_oof_1428"]
        self.assertEqual(witness["auroc"], 0.8651045201908416)
        for cohort in config["witness"].pop("e565").values():
            self.assertEqual(
                cohort["arm_metrics"]["epithelial_weighted"],
                {"auroc": 0.5, "index_mae": 0.25},
            )
        del old_config["witness"]["e565"]
        self.assertEqual(config, old_config)

        annotations = job["metadata"]["annotations"]
        parent_sha = hashlib.sha256(self.parent.read_bytes()).hexdigest()
        self.assertEqual(
            annotations[render.PREFIX + "e565-aggregate-sha256"], parent_sha
        )
        command = container["args"][0]
        self.assertIn(f"-m {corrected.ENTRY} --config", command)
        self.assertIn("E628-1 worker failed", command)
        self.assertNotIn(original["metadata"]["name"], command)
        self.assertEqual(container["image"], old_container["image"])
        self.assertEqual(container["resources"], old_container["resources"])

    def test_job_policy(self):
        self.write_parent()
        job = render.render()
        self.assertLessEqual(len(render.JOB), 61)
        self.assertEqual(job["metadata"]["name"], render.JOB)
        text = json.dumps(job)
        for forbidden in ("ephemeral-storage", "sizeLimit", "activeDeadlineSeconds"):
            self.assertNotIn(forbidden, text)
        container = job["spec"]["template"]["spec"]["containers"][0]
        mounts = container["volumeMounts"]
        self.assertTrue(
            all(m.get("readOnly") for m in mounts if m["name"] == "results")
        )


if __name__ == "__main__":
    unittest.main()
