"""The corrected C16 freeze: tile weights, receipt, page label and Job."""

import copy
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from preprocessing.slide_statistics import digest, file_digest
from scripts.ml import render_e649_1_c16_prototype_naming_job as render
from scripts.ml import run_e649_1_c16_prototype_naming as worker
from scripts.ml.pool_magnification_masks import Archive
from scripts.ml.render_e636_test_followup_jobs import (
    E636_REPLAY_NODE,
    E636_RESULTS,
    E649_BASE,
)
from scripts.ml.run_e628_h1_panther_epithelial_fcos import WIDTH
from scripts.ml.run_e642_e636_test_inference import (
    ReplayMismatchError,
    weighted_inputs,
)


CARD = {
    "artifact_root": "/mnt/projects/mammaprint/scores",
    "artifacts": {
        split: {"file": f"scores-{split}.private.parquet", "sha256": letter * 64}
        for split, letter in (("train", "a"), ("val", "b"), ("test", "c"))
    },
}
PREFIX = render.PREFIX


def corrected_parent():
    """The archived E636 result under the new ID, with other C16 numbers."""
    result = json.loads(E636_RESULTS.read_bytes()) | {"experiment": "E636-1"}
    validation = result["cohorts"]["validation_304"]["arm_metrics"]
    validation[render.ARM]["auroc"] = 0.9
    result["fcos_betas"]["validation_304"]["panther_c16_epi"]["interaction"] = [9.0]
    return result


def check_policy(test, job, original):
    pod, before = (row["spec"]["template"]["spec"] for row in (job, original))
    container, archived = pod["containers"][0], before["containers"][0]
    test.assertNotIn("activeDeadlineSeconds", json.dumps(job))
    test.assertNotIn("ephemeral-storage", json.dumps(job))
    test.assertNotIn("sizeLimit", json.dumps(job))
    for key in ("volumes", "affinity", "nodeSelector", "securityContext"):
        test.assertEqual(pod[key], before[key])
    for key in ("image", "resources", "securityContext", "command"):
        test.assertEqual(container[key], archived[key])
    test.assertIn(E636_REPLAY_NODE, json.dumps(pod["affinity"]))
    name = job["metadata"]["name"]
    test.assertLessEqual(len(name), 61)
    test.assertEqual(job["spec"]["template"]["metadata"]["labels"]["app"], name)
    test.assertEqual(
        job["metadata"]["annotations"][PREFIX + "input-config-sha256"],
        digest(render.archived_config(job)),
    )
    subprocess.run(["bash", "-n"], input=container["args"][0], text=True, check=True)


class WorkerTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def test_the_fit_reads_corrected_weights_and_the_receipt_names_them(self):
        path = self.root / "scores.parquet"
        xy = {"x": [0, 224], "y": [0, 0]}
        pq.write_table(
            pa.table({"slide_id": ["a", "a"], **xy, "epithelium_area_p50": [0.2, 0.6]}),
            path,
        )
        # Both tiles have nonzero heatmap pixels everywhere, so E649 gave them weight 1.
        archived = pa.table(
            {
                **xy,
                "embedding": np.zeros((2, WIDTH), dtype=np.float32).tolist(),
                "residual_overlap": [1.0, 1.0],
                "epithelium_overlap": [1.0, 1.0],
            },
            schema=pa.schema(
                [
                    ("x", pa.int64()),
                    ("y", pa.int64()),
                    ("embedding", pa.list_(pa.float32())),
                    ("residual_overlap", pa.float64()),
                    ("epithelium_overlap", pa.float64()),
                ]
            ),
        )
        spec = {
            "column": "epithelium_area_p50",
            "files": {"train": {"path": str(path), "sha256": file_digest(path)}},
        }
        output = self.root / "output"
        seen = {}
        model = SimpleNamespace(gmm=SimpleNamespace(means_=np.zeros((16, 2))))

        def fit(config, stage, scratch):
            archive = Archive("uri", None, {})
            seen["weights"] = weighted_inputs(archive, "a", scratch)[1]
            seen["experiment"] = worker.e649.EXPERIMENT
            seen["page"] = worker.review.naming_html(
                worker.review.select_examples(model, []), {}, "p", components=16
            )
            stage.mkdir()
            self.assertFalse(output.exists())
            return {"experiment": worker.e649.EXPERIMENT, "artifacts": {}}

        with (
            patch.object(Archive, "table", lambda *_: archived),
            patch.object(worker.e649, "run", fit),
            patch.object(worker.e649, "EXPERIMENT", "E649"),
            patch.object(worker.e649, "check_c16_replay", worker.archived_check),
            patch.object(worker.review, "naming_html", worker.archived_page),
        ):
            weights = weighted_inputs(Archive("uri", None, {}), "a", self.root)[1]
            np.testing.assert_array_equal(weights, [1.0, 1.0])
            worker.run({"epithelium_scores": spec}, output, self.root)
            with self.assertRaises(FileExistsError):
                worker.run({"epithelium_scores": spec}, output, self.root)
        np.testing.assert_allclose(seen["weights"], [0.6, 0.8])
        self.assertEqual(seen["experiment"], "E649-1")
        self.assertIn("<h1>E636-1 C16 prototype review</h1>", seen["page"])
        self.assertNotIn("E636 C16", seen["page"])
        receipt = json.loads((output / "aggregate.json").read_bytes())
        self.assertEqual(receipt["experiment"], "E649-1")
        self.assertEqual(receipt["epithelium_scores"], spec)

    def test_accepts_another_refit_only_with_the_same_sign_metrics(self):
        reference = {"auroc": 0.8643965, "index_mae": 0.1769271, "wrong_signs": 67}
        witness = {"validation_metrics": reference, "validation_beta": [0.1]}
        # The first E649-1 Job and E657-1 both differed from E636-1 by this much.
        refit = reference | {"auroc": 0.8643096, "index_mae": 0.1769325}

        def check(metrics, beta=0.1001284):
            return worker.check_refit(metrics, [beta], witness, render.REFIT_TOLERANCES)

        replay = check(refit)
        self.assertAlmostEqual(replay["validation"]["auroc"], 8.69e-5)
        self.assertEqual(replay["absolute_tolerances"], render.REFIT_TOLERANCES)
        for metrics, beta in (
            (refit | {"auroc": 0.8633}, 0.1),
            (refit | {"auroc": float("nan")}, 0.1),
            (refit | {"index_mae": 0.1781}, 0.1),
            (refit | {"wrong_signs": 68}, 0.1),
            (refit, 0.1011),
        ):
            with self.assertRaises(ReplayMismatchError):
                check(metrics, beta)

    def test_freezes_nothing_when_the_refit_is_too_far_off(self):
        def fit(config, stage, scratch):
            self.assertIs(worker.e649.check_c16_replay, worker.check_refit)
            raise ReplayMismatchError("metrics", [1.0])

        with (
            patch.object(worker, "install"),
            patch.object(worker, "load_scores"),
            patch.object(worker.e649, "run", fit),
            patch.object(worker.e649, "EXPERIMENT", "E649"),
            patch.object(worker.e649, "check_c16_replay", worker.archived_check),
            patch.object(worker.review, "naming_html", worker.archived_page),
            self.assertRaises(ReplayMismatchError),
        ):
            worker.run({"epithelium_scores": {}}, self.root / "output", self.root)
        self.assertEqual(list(self.root.iterdir()), [])


class JobTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.parent = Path(scratch.name) / "e636-1.json"
        self.enterContext(patch.object(render, "E636_1", self.parent))

    def test_renders_only_the_corrected_factor(self):
        parent = corrected_parent()
        self.parent.write_text(json.dumps(parent))
        original = render.render_e649(16, retry_2=True)
        before = copy.deepcopy(original)
        job = render.render(CARD)
        self.assertEqual(original, before)
        check_policy(self, job, original)

        old, new = render.archived_config(original), render.archived_config(job)
        self.assertEqual(
            {key for key in new if new[key] != old.get(key)},
            {"witness", "epithelium_scores", "replay_tolerances"},
        )
        self.assertEqual(new.keys() - old.keys(), {"epithelium_scores"})
        self.assertEqual(new["replay_tolerances"], render.REFIT_TOLERANCES)
        self.assertEqual(new["witness"]["validation_beta"], [9.0])
        self.assertEqual(new["witness"]["validation_metrics"]["auroc"], 0.9)
        scores = new["epithelium_scores"]
        self.assertEqual(scores["column"], "epithelium_area_p50")
        self.assertEqual(set(scores["files"]), {"train", "val"})

        container = render.container_of(job)
        added = container["volumeMounts"][-2:]
        self.assertEqual(
            container["volumeMounts"][:-2],
            render.container_of(original)["volumeMounts"],
        )
        self.assertTrue(all(mount["readOnly"] for mount in added))
        command = container["args"][0]
        self.assertIn(f"-m {render.ENTRY} --config", command)
        self.assertIn(f"--output /fit-output/{render.BASE}", command)
        self.assertIn('printf "E649-1 failed at stage', command)
        annotations = job["metadata"]["annotations"]
        self.assertEqual(
            annotations.pop(PREFIX + "rerun-of"), original["metadata"]["name"]
        )
        self.assertEqual(annotations[PREFIX + "e636-arm"], render.ARM)
        self.assertEqual(
            annotations[PREFIX + "e636-aggregate-sha256"], file_digest(self.parent)
        )
        self.assertNotIn(PREFIX + "e642-manifest-sha256", annotations)
        self.assertNotIn(E649_BASE, json.dumps(job))

    def test_refuses_missing_inputs_and_another_selected_arm(self):
        with self.assertRaisesRegex(FileNotFoundError, "Run E636-1"):
            render.render(CARD)
        self.parent.write_text(E636_RESULTS.read_text())
        with self.assertRaisesRegex(ValueError, "not an E636-1 result"):
            render.render(CARD)
        parent = corrected_parent()
        self.parent.write_text(json.dumps(parent))
        with self.assertRaisesRegex(ValueError, "Publish"):
            render.render(CARD | {"artifact_root": "/mnt/projects/<run_id>"})
        other = "panther_c32_epi_plus_fcos_inter"
        parent["cohorts"]["validation_304"]["arm_metrics"][other]["auroc"] = 0.95
        self.parent.write_text(json.dumps(parent))
        with self.assertRaisesRegex(ValueError, f"selects {other}"):
            render.render(CARD)

    def test_the_selection_rule_gives_c16_on_the_archived_result(self):
        render.check_selection(json.loads(E636_RESULTS.read_bytes()))


if __name__ == "__main__":
    unittest.main()
