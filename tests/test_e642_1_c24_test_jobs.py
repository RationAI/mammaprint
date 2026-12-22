"""E642-1 and E643-1 score and assess the corrected C24 arm on the test split."""

import copy
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from preprocessing.slide_statistics import digest, file_digest
from scripts.ml import render_corrected_epithelium_job as corrected
from scripts.ml import render_e636_test_followup_jobs as original
from scripts.ml import render_e642_1_c24_test_jobs as rerun
from scripts.ml import run_corrected_epithelium as entry
from scripts.ml import run_e642_1_c24_test_inference as inference
from scripts.ml import run_e642_e636_test_inference as e642
from scripts.ml import run_e643_1_c24_abstention as abstention
from scripts.ml import run_e643_e636_abstention as e643
from scripts.ml.e595_ridge_core import WIDTH
from scripts.ml.pool_magnification_masks import Archive


CARD = {
    "artifact_root": "/mnt/projects/mammaprint/synthetic-scores",
    "artifacts": {
        split: {"file": f"scores-{split}.private.parquet", "sha256": digest(split)}
        for split in rerun.SPLITS
    },
}


class TestSplitWeightsTest(unittest.TestCase):
    def test_test_bags_use_the_corrected_scores(self):
        """The archived score gives all three tiles weight 1."""
        xy = [(0, 0), (0, 224), (224, 0)]
        rng = np.random.default_rng(0)
        vectors = rng.normal(size=(3, WIDTH)).astype(np.float32)
        model = SimpleNamespace(
            pca=SimpleNamespace(transform=lambda tiles: tiles),
            gmm=SimpleNamespace(predict_proba=lambda tiles: np.eye(3)),
        )
        restore = patch.object(Archive, "table", Archive.table)
        restore.start()
        self.addCleanup(restore.stop)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pq.write_table(
                pa.table(
                    {
                        "x": [x for x, _ in xy],
                        "y": [y for _, y in xy],
                        "embedding": pa.FixedSizeListArray.from_arrays(
                            vectors.ravel(), WIDTH
                        ),
                        "residual_overlap": np.ones(3),
                        "epithelium_overlap": np.ones(3),
                    }
                ),
                root / "slide.parquet",
            )
            archive = Archive.open(str(root))
            _, before, *_ = e642.encode(archive, "slide", root, model)
            entry.install({"slide": (np.array(xy), np.array([0.0, 0.5, 1.0]))})
            mean, after, *_ = e642.encode(archive, "slide", root, model)
        np.testing.assert_allclose(before[:3], np.full(3, 1 / 3), rtol=1e-6)
        weights = np.array([0.5, 0.75, 1.0])
        np.testing.assert_allclose(after[:3], weights / weights.sum(), rtol=1e-6)
        np.testing.assert_allclose(
            mean, np.average(vectors, axis=0, weights=weights), rtol=1e-5
        )


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.expected = {"auroc": 0.87, "index_mae": 0.155, "wrong_signs": 299}
        self.beta = (0.0, 1.0, -0.1, -0.1)
        self.metrics, self.coefficients = inference.bounded_checks(
            rerun.REPLAY_TOLERANCES
        )

    def test_accepts_the_drift_that_e649_and_e657_measured(self):
        drift = self.expected | {
            "auroc": 0.87 + 3.94e-6,
            "index_mae": 0.155 + 3.44e-7,
        }
        moved = {"interaction": np.array(self.beta) + 5.39e-6}
        with self.assertRaises(e642.ReplayMismatchError):
            e642.check_replay(drift, self.expected)
        with self.assertRaises(e642.ReplayMismatchError):
            e642.check_beta(moved, self.beta)
        deltas = self.metrics(drift, self.expected)
        self.assertAlmostEqual(deltas["auroc"], 3.94e-6)
        self.coefficients(moved, self.beta)

    def test_rejects_another_model(self):
        for change in (
            {"auroc": 0.8702},
            {"index_mae": 0.155002},
            {"wrong_signs": 300},
            {"auroc": np.nan},
        ):
            with self.assertRaises(e642.ReplayMismatchError):
                self.metrics(self.expected | change, self.expected)
        for shift in (2e-4, np.nan):
            with self.assertRaises(e642.ReplayMismatchError):
                self.coefficients(
                    {"interaction": np.array(self.beta) + shift}, self.beta
                )

    def test_entry_point_runs_e642_with_the_new_name_and_checks(self):
        seen = {}

        def run(config, output, scratch):
            seen["checks"] = e642.check_replay, e642.check_beta
            raise e642.ReplayMismatchError("metrics", [0.5])

        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.json"
            config.write_text(
                json.dumps(
                    {
                        "rerun": {
                            "experiment": "E642-1",
                            "worker": rerun.WORKERS["inference"],
                        },
                        "epithelium_scores": {"column": entry.SCORES[0], "files": {}},
                        "replay_tolerances": rerun.REPLAY_TOLERANCES,
                    }
                )
            )
            argv = ["x", "--config", str(config), "--scratch", tmp, "--output", tmp]
            stdout = io.StringIO()
            archived = e642.check_replay, e642.check_beta
            with (
                patch.object(e642, "run", run),
                patch.object(e642, "EXPERIMENT", "E642"),
                patch.object(e642, "check_replay", archived[0]),
                patch.object(e642, "check_beta", archived[1]),
                patch.object(Archive, "table", Archive.table),
                patch.object(sys, "argv", argv),
                redirect_stdout(stdout),
                self.assertRaises(e642.ReplayMismatchError),
            ):
                entry.main()
        self.assertEqual(json.loads(stdout.getvalue())["experiment"], "E642-1")
        for new, old in zip(seen["checks"], archived, strict=True):
            self.assertIsNot(new, old)


class AbstentionTest(unittest.TestCase):
    def test_changes_only_four_names(self):
        archived = Path(e643.__file__).read_text()
        renamed = archived
        for old, new in abstention.NAMES.items():
            renamed = renamed.replace(old, new)
        changed = [
            (old, new)
            for old, new in zip(
                archived.splitlines(), renamed.splitlines(), strict=True
            )
            if old != new
        ]
        self.assertEqual(len(changed), 4)

    def test_reads_the_e642_1_receipt_and_refuses_e642(self):
        worker = abstention.renamed_worker()
        train = np.array(["a", "b", "c", "d"])
        target, scores = np.array([0.5, -0.5, -0.4, 0.4]), np.array([0.6, -0.6, 0, 0])
        tests = np.array([f"test-{row:03}" for row in range(308)])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(root / e642.OOF, scores=scores, ids=train)
            np.savez(
                root / e642.TEST,
                ids=tests,
                scores=np.resize(scores, 308),
                family_disjoint=np.ones(308, dtype=bool),
            )
            receipt = {
                "experiment": "E642-1",
                "arm": e642.ARM,
                "config_sha256": "pinned",
                "test_labels_opened": False,
                "test_family_disjoint_slides": 308,
                "test_family_overlap_families": 0,
                "artifacts": {
                    name: file_digest(root / name) for name in (e642.OOF, e642.TEST)
                },
            }
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(receipt))
            config = {
                "inference_directory": tmp,
                "inference_config_sha256": "pinned",
                "data_mapping": {},
            }
            with self.assertRaisesRegex(ValueError, "Expected the pinned"):
                e643.run(config, root / "archived", root / "scratch")
            cohort = SimpleNamespace(
                ids=train, target=target, train_idx=np.arange(4), families=train
            )
            labels = {
                slide: SimpleNamespace(split="test", target=value, record_num=slide)
                for slide, value in zip(tests, np.resize(target, 308), strict=True)
            }
            with (
                patch.object(worker, "load_dev_cohort", return_value=cohort),
                patch.object(worker, "check_file"),
                patch.object(worker, "load_membership", return_value=labels),
                patch.object(worker, "DRAWS", 20),
            ):
                result = worker.run(config, root / "report", root / "scratch")
            report = (root / "report/report.md").read_text()
            manifest.write_text(json.dumps(receipt | {"experiment": "E642"}))
            with self.assertRaisesRegex(ValueError, "Expected the pinned"):
                worker.run(config, root / "again", root / "scratch")
        self.assertEqual(result["experiment"], "E643-1")
        self.assertEqual(result["cohorts"]["test"]["slides"], 308)
        self.assertTrue(report.startswith("# E636-1 abstention study\n"))


class JobTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.card, self.result = self.root / "card.yaml", self.root / "e636-1.json"
        self.card.write_text(yaml.safe_dump(CARD))
        self.parent = json.loads(original.E636_RESULTS.read_bytes())
        self.parent["experiment"] = "E636-1"
        for cohort in self.parent["cohorts"].values():
            cohort["arm_metrics"][original.ARM]["auroc"] = 0.5
        for row in (
            *(row["betas"] for row in self.parent["fcos_betas"]["grouped_oof_1428"]),
            self.parent["fcos_betas"]["validation_304"],
        ):
            row["panther_c24_epi"]["interaction"] = [9.0, 9.0, 9.0, 9.0]
        self.result.write_text(json.dumps(self.parent))
        for name, value in (("CARD", self.card), ("E636_1", self.result)):
            change = patch.object(corrected, name, value)
            change.start()
            self.addCleanup(change.stop)

    def render(self, stage):
        return rerun.render(stage, open_test_split=True)

    def check_policy(self, stage, job):
        archived = original.render(stage)
        pod, old_pod = (row["spec"]["template"]["spec"] for row in (job, archived))
        container, old = pod["containers"][0], old_pod["containers"][0]
        self.assertEqual(job["metadata"]["name"], rerun.JOBS[stage])
        self.assertLessEqual(len(job["metadata"]["name"]), 61)
        self.assertEqual(
            job["spec"]["template"]["metadata"]["labels"]["app"], rerun.JOBS[stage]
        )
        for key in ("image", "resources", "securityContext"):
            self.assertEqual(container[key], old[key])
        self.assertEqual(pod["volumes"], old_pod["volumes"])
        self.assertEqual(pod["volumes"][1]["emptyDir"], {})
        for resources in container["resources"].values():
            self.assertEqual(resources.keys(), {"cpu", "memory"})
        self.assertNotIn("activeDeadlineSeconds", job["spec"])
        self.assertNotIn("activeDeadlineSeconds", pod)
        subprocess.run(
            ["bash", "-n"], input=container["args"][0], text=True, check=True
        )

        # Nothing outside the payload still names the archived Job or its output.
        text = copy.deepcopy(job)
        setting, payload_sha, _, config = rerun.unpack(text)
        setting["value"] = ""
        annotations = text["metadata"]["annotations"]
        self.assertEqual(
            annotations.pop(rerun.PREFIX + "rerun-of"), archived["metadata"]["name"]
        )
        self.assertNotIn(original.BASENAMES["inference"], json.dumps(text))
        self.assertNotIn(original.BASENAMES["abstention"], json.dumps(text))
        self.assertIn(f"--output /fit-output/{rerun.BASES[stage]}", str(text))
        self.assertEqual(
            annotations[rerun.PREFIX + "source-payload-sha256"], payload_sha
        )
        self.assertIn(payload_sha, container["args"][0])
        self.assertEqual(
            annotations[rerun.PREFIX + "input-config-sha256"], digest(config)
        )
        self.assertEqual(original.render(stage), archived)
        return config

    def check_payload_imports(self, job, *modules):
        _, _, sources, _ = rerun.unpack(job)
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in sources.items():
                path = Path(tmp) / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            code = "import " + ", ".join(modules)
            subprocess.run([sys.executable, "-c", code], cwd=tmp, check=True)

    def test_inference_job(self):
        job = self.render("inference")
        config = self.check_policy("inference", job)
        archived = rerun.unpack(original.render("inference"))[-1]
        self.assertEqual(
            {key for key in config if config[key] != archived.get(key)},
            {"witness", "replay_tolerances", "epithelium_scores", "rerun"},
        )
        self.assertEqual(config["witness"]["validation_beta"], [9.0] * 4)
        self.assertEqual(
            set(map(tuple, config["witness"]["oof_beta"].values())), {(9.0,) * 4}
        )
        for cohort in ("oof_metrics", "validation_metrics"):
            self.assertEqual(config["witness"][cohort]["auroc"], 0.5)
        self.assertEqual(config["rerun"]["experiment"], "E642-1")
        self.assertEqual(
            {k: v["sha256"] for k, v in config["epithelium_scores"]["files"].items()},
            {split: digest(split) for split in ("train", "val", "test")},
        )
        pod = job["spec"]["template"]["spec"]
        mounts = pod["containers"][0]["volumeMounts"]
        self.assertTrue(all(row["readOnly"] for row in mounts[:3]))
        self.assertIn(original.E636_REPLAY_NODE, json.dumps(pod["affinity"]))
        self.assertIn(f"-m {corrected.ENTRY} ", pod["containers"][0]["args"][0])
        self.check_payload_imports(job, corrected.ENTRY, rerun.WORKERS["inference"])

    def test_abstention_job_reads_the_new_inference(self):
        job = self.render("abstention")
        config = self.check_policy("abstention", job)
        inference_config = rerun.unpack(self.render("inference"))[-1]
        archived = rerun.unpack(original.render("abstention"))[-1]
        self.assertEqual(
            config,
            archived
            | {
                "inference_directory": "/fit-output/e642-1-c24-test-inference",
                "inference_config_sha256": digest(inference_config),
            },
        )
        self.assertEqual(
            job["metadata"]["annotations"][rerun.PREFIX + "depends-on"],
            rerun.JOBS["inference"],
        )
        self.check_payload_imports(job, rerun.WORKERS["abstention"])

    def test_refuses_without_approval_or_inputs(self):
        for stage in rerun.BASES:
            with self.assertRaisesRegex(ValueError, "--open-test-split"):
                rerun.render(stage)
        pending = copy.deepcopy(CARD)
        pending["artifacts"]["test"]["file"] = "<run_id>"
        train_only = copy.deepcopy(CARD)
        del train_only["artifacts"]["test"]
        for card in (pending, train_only):
            self.card.write_text(yaml.safe_dump(card))
            for stage in rerun.BASES:
                with self.assertRaisesRegex(ValueError, "Publish"):
                    self.render(stage)
        self.card.write_text(yaml.safe_dump(CARD))
        self.result.write_text(json.dumps(self.parent | {"test_inputs": ["x"]}))
        with self.assertRaisesRegex(ValueError, "development archives"):
            self.render("inference")
        self.result.write_text(json.dumps(self.parent | {"experiment": "E636"}))
        with self.assertRaisesRegex(ValueError, "not an E636-1"):
            self.render("inference")
        self.result.unlink()
        for stage in rerun.BASES:
            with self.assertRaisesRegex(FileNotFoundError, "Run E636-1"):
                self.render(stage)


if __name__ == "__main__":
    unittest.main()
