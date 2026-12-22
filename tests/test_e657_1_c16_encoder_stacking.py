"""E657-1 corrects the epithelium weights of both encoders and replays E636-1."""

import base64
import copy
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from scripts.ml import render_corrected_epithelium_job as corrected
from scripts.ml import render_e657_1_c16_encoder_stacking_job as rerun
from scripts.ml import render_e657_c16_encoder_stacking_job as original
from scripts.ml import run_corrected_epithelium as entry
from scripts.ml import run_e657_c16_encoder_stacking as worker
from scripts.ml.pool_magnification_masks import Archive


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


CARD = {
    "artifact_root": "/mnt/projects/mammaprint/synthetic-scores",
    "artifacts": {
        split: {"file": f"scores-{split}.private.parquet", "sha256": digest(split)}
        for split in ("train", "val")
    },
}


class MatchedBagWeightsTest(unittest.TestCase):
    """The archived score gives all three tiles weight 1. The corrected one does not."""

    xy = ((224, 0), (0, 224), (0, 0))
    p50 = (0.0, 0.5, 1.0)

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        rng = np.random.default_rng(0)
        self.vectors, archives = {}, {}
        for encoder, width in worker.ENCODERS.items():
            matrix = rng.normal(size=(len(self.xy), width)).astype(np.float32)
            columns = {
                "x": [x for x, _ in self.xy],
                "y": [y for _, y in self.xy],
                "embedding": pa.FixedSizeListArray.from_arrays(matrix.ravel(), width),
                "epithelium_overlap": np.ones(len(self.xy)),
            }
            if encoder == "h1":
                columns["residual_overlap"] = np.ones(len(self.xy))
            (self.root / encoder).mkdir()
            pq.write_table(pa.table(columns), self.root / encoder / "s.parquet")
            self.vectors[encoder] = matrix
            archives[encoder] = Archive.open(str(self.root / encoder))
        self.archives = archives
        # Undo the class-wide replacement that the entry point installs.
        restore = patch.object(Archive, "table", Archive.table)
        restore.start()
        self.addCleanup(restore.stop)

    def read(self):
        return worker.read_matched_bag(
            self.archives["h1"], self.archives["v2"], "s", self.root
        )

    def test_corrects_the_shared_weights_and_nothing_else(self):
        order = [2, 1, 0]  # Sorted by x, then y.
        before, weights, xy, count = self.read()
        np.testing.assert_array_equal(weights, np.ones(3))

        scores = np.array(self.p50)
        entry.install({"s": (np.array(self.xy)[order], scores[order])})
        after, weights, new_xy, new_count = self.read()
        np.testing.assert_array_equal(weights, 0.5 + 0.5 * scores[order])
        np.testing.assert_array_equal(new_xy, xy)
        self.assertEqual(new_count, count)
        for old, new, encoder in zip(before, after, worker.ENCODERS, strict=True):
            np.testing.assert_array_equal(new, old)
            np.testing.assert_array_equal(new, self.vectors[encoder][order])

    def test_replaces_the_column_only_in_the_h1_read(self):
        reads = []
        correct = entry.correct_table

        def spy(table, slide, bags):
            reads.append(table.schema.field("embedding").type.list_size)
            return correct(table, slide, bags)

        entry.install({"s": (np.array(self.xy)[::-1], np.array(self.p50)[::-1])})
        with patch.object(entry, "correct_table", spy):
            self.read()
        self.assertEqual(reads, [worker.ENCODERS["h1"]])


class WithinRunBaselineTest(unittest.TestCase):
    def test_pairs_the_stack_with_its_own_h1_arm_when_the_replay_drifts(self):
        rng = np.random.default_rng(1)
        target = rng.uniform(-1, 1, 60)
        families = np.array([f"f{row}" for row in range(60)])
        scores = {arm: target + rng.normal(0, 0.8, 60) for arm in worker.ARMS}
        own = worker.arm_metrics(target, scores[worker.H1])
        witness = {
            "slides": 60,
            "bootstrap_draw_sha256": "unused",
            "h1_metrics": own | {"auroc": own["auroc"] - 0.01},
            "h1_betas": {"1": [0.0, 1.0, 0.0, 0.0]},
        }
        result = worker.summarize(
            worker.OOF,
            target,
            families,
            scores,
            witness,
            {"1": [0.0, 1.0, 0.0, 0.0]},
            {"beta": 1e-4, "index_mae": 1e-6, "other_metrics": 1e-10},
            worker.cohort_draws(target, families),
        )
        self.assertEqual(result["e636_replay"]["metrics_outside_tolerance"], ["auroc"])
        contrast = result["contrasts"][f"{worker.FULL}_minus_{worker.H1}"]
        self.assertEqual(contrast["role"], "primary")
        stack = result["arm_metrics"][worker.FULL]
        self.assertAlmostEqual(contrast["delta_auroc"], stack["auroc"] - own["auroc"])


class JobTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archived = original.render()

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        card = self.root / "card.yaml"
        card.write_text(yaml.safe_dump(CARD))
        self.result = self.root / "e636-1.json"
        for name, value in (("CARD", card), ("E636_1", self.result)):
            replaced = patch.object(corrected, name, value)
            replaced.start()
            self.addCleanup(replaced.stop)

        # The E636 result with shifted scores stands in for E636-1.
        self.parent = json.loads(original.E636_RESULTS.read_bytes())
        self.parent["experiment"] = "E636-1"
        for name in (worker.OOF, worker.VALIDATION):
            arms = self.parent["cohorts"][name]["arm_metrics"]
            arms[original.H1_BASELINE_ARM]["auroc"] -= 0.0123
        for row in (
            *(row["betas"] for row in self.parent["fcos_betas"][worker.OOF]),
            self.parent["fcos_betas"][worker.VALIDATION],
        ):
            row["panther_c16_epi"]["interaction"][0] += 0.0123

    def render(self, parent=None):
        self.result.write_text(json.dumps(parent or self.parent))
        return rerun.render()

    @staticmethod
    def payload(job):
        container = job["spec"]["template"]["spec"]["containers"][0]
        env = {item["name"]: item["value"] for item in container["env"]}
        encoded = env[corrected.PAYLOAD_ENV]
        sources = json.loads(gzip.decompress(base64.b64decode(encoded)))
        return encoded, sources, container

    def test_changes_only_the_scores_and_the_replayed_parent(self):
        job = self.render()
        encoded, sources, container = self.payload(job)
        self.assertLess(len(encoded), 120 * 1024)
        _, old_sources, old_container = self.payload(self.archived)
        config = json.loads(sources.pop(corrected.CONFIG_NAME))
        old_config = json.loads(old_sources.pop(corrected.CONFIG_NAME))
        sources.pop(corrected.ENTRY.replace(".", "/") + ".py")
        self.assertEqual(sources, old_sources)

        self.assertEqual(
            config.pop("rerun"), {"experiment": "E657-1", "worker": original.ENTRY}
        )
        scores = config.pop("epithelium_scores")
        self.assertEqual(scores["column"], "epithelium_area_p50")
        for name in (worker.OOF, worker.VALIDATION):
            new, old = config["witnesses"][name], old_config["witnesses"][name]
            self.assertEqual(
                new.pop("h1_metrics"),
                self.parent["cohorts"][name]["arm_metrics"][original.H1_BASELINE_ARM],
            )
            old.pop("h1_metrics")
            betas, old_betas = new.pop("h1_betas"), old.pop("h1_betas")
            self.assertEqual(betas.keys(), old_betas.keys())
            for label, beta in betas.items():
                self.assertAlmostEqual(beta[0] - old_betas[label][0], 0.0123)
        # The draws, slide counts, tolerances and TIFF references stay as archived.
        self.assertEqual(config, old_config)
        self.assertEqual(
            config["witnesses"][worker.TIFF].keys(), {"slides", "bootstrap_draw_sha256"}
        )
        for key in ("image", "resources", "securityContext"):
            self.assertEqual(container[key], old_container[key])
        self.assertEqual(container["volumeMounts"][2:], old_container["volumeMounts"])

    def test_job_policy_and_labels(self):
        job = self.render()
        name = job["metadata"]["name"]
        self.assertEqual(name, "mammaprint-e657-1-c16-encoder-stacking")
        self.assertLessEqual(len(name), 61)
        spec = job["spec"]["template"]["spec"]
        self.assertNotIn("activeDeadlineSeconds", job["spec"])
        self.assertNotIn("activeDeadlineSeconds", spec)
        self.assertIn({"name": "scratch", "emptyDir": {}}, spec["volumes"])
        self.assertNotIn("ephemeral-storage", json.dumps(job))

        annotations = job["metadata"]["annotations"]
        self.assertEqual(annotations.pop(corrected.PREFIX + "rerun-of"), original.JOB)
        self.assertEqual(
            annotations[corrected.PREFIX + "e636-aggregate-sha256"],
            hashlib.sha256(self.result.read_bytes()).hexdigest(),
        )
        text = json.dumps(job)
        for stale in (
            original.BASE,
            "E657 failed",
            hashlib.sha256(original.E636_RESULTS.read_bytes()).hexdigest(),
        ):
            self.assertNotIn(stale, text)

    def test_packaged_sources_import_without_the_checkout(self):
        _, sources, _ = self.payload(self.render())
        package = self.root / "package"
        for name, text in sources.items():
            path = package / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        code = (
            "import sys\n"
            f"import {corrected.ENTRY}, {original.ENTRY}\n"
            "local = [m.__file__ for n, m in sys.modules.items() if m is not None\n"
            "         and n.split('.')[0] in ('scripts', 'preprocessing', 'ml')\n"
            "         and getattr(m, '__file__', None)]\n"
            "assert local and all(f.startswith(sys.argv[1]) for f in local), local\n"
        )
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        subprocess.run(
            [sys.executable, "-c", code, str(package.resolve())],
            cwd=package.resolve(),
            env=env,
            check=True,
        )

    def test_refuses_missing_pending_or_mismatched_inputs(self):
        with self.assertRaisesRegex(FileNotFoundError, "Run E636-1"):
            rerun.render()
        with self.assertRaisesRegex(ValueError, "not an E636-1"):
            self.render(self.parent | {"experiment": "E636"})

        other_draws, missing_fold, other_archive = (
            copy.deepcopy(self.parent) for _ in range(3)
        )
        other_draws["cohorts"][worker.OOF]["bootstrap_draw_sha256"] = "0" * 64
        missing_fold["fcos_betas"][worker.OOF].pop()
        for parent in (other_draws, missing_fold):
            with self.assertRaisesRegex(ValueError, "does not match the E657"):
                self.render(parent)
        other_archive["archive_inputs"]["train"]["inventory_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "pinned development archive"):
            self.render(other_archive)

        pending = CARD | {"artifact_root": "/mnt/projects/<run_id>"}
        corrected.CARD.write_text(yaml.safe_dump(pending))
        with self.assertRaisesRegex(ValueError, "Publish the corrected"):
            self.render()


if __name__ == "__main__":
    unittest.main()
