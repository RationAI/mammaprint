"""E645-1: the trade-off report, the corrected scores and the derived Job."""

import base64
import contextlib
import gzip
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
from scripts.ml import render_corrected_epithelium_job as corrected
from scripts.ml import render_e645_1_directional_tradeoff_job as render
from scripts.ml import render_e645_h1_e636_directional_loss_job as r645
from scripts.ml import run_corrected_epithelium as rerun
from scripts.ml import run_e628_h1_panther_epithelial_fcos as e628
from scripts.ml import run_e645_1_directional_tradeoff as e645_1
from scripts.ml import run_e645_h1_e636_directional_loss as e645
from tests.test_corrected_epithelium import CARD, SHA
from tests.test_e644_e645_panther_followups import (
    _assert_cpu_job_policy,
    _make_synthetic_cohort,
)


BASELINE = "ms_epi_stack_ols_fcos_inter"
E636_ARMS = (
    "panther_c24_epi_plus_fcos_inter",
    "panther_ms_c16_24_32_epi_plus_fcos_inter",
)


def aggregate(experiment, arms, value):
    metrics = {arm: {"auroc": value, "index_mae": value} for arm in arms}
    return {
        "experiment": experiment,
        "cohorts": {cohort: {"arm_metrics": metrics} for cohort in corrected.COHORTS},
    }


class TradeoffTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.target = np.linspace(-0.8, 0.8, 400)
        self.baseline = 0.5 * self.target + rng.normal(0, 0.2, 400)

    def compare(self, candidate):
        scores = {
            f"{prefix}_{level}_{mode}_fcos_inter": self.baseline
            for prefix in ("c24_epi", "ms_epi")
            for level in ("stack", "full")
            for mode in ("ols", "dir15", "dir20", "sym20")
        }
        scores[e645_1.PRIMARY_ARM] = candidate
        with patch.object(e645, "DRAWS", 200):
            result = e645_1.tradeoff(self.target, np.arange(400), scores)
        self.assertEqual(len(result["arms"]), 12)
        arm = result["arms"][result["primary_arm"]]
        self.assertEqual(arm["baseline"], BASELINE)
        return arm

    def test_a_score_below_the_threshold_is_a_high_risk_call(self):
        target = np.array([-0.5, -0.1, 0.2, 0.5])
        score = np.array([0.1, -0.1, -0.2, 0.3])
        errors = e645_1.call_errors(target, score, 0.0, np.ones((1, 4), dtype=int))
        self.assertEqual(
            {name: values[0] for name, values in errors.items()},
            {
                "strong_high_risk_misses": 1,
                "high_risk_called_low": 1,
                "low_risk_called_high": 1,
                "wrong_calls": 2,
                "balanced_accuracy": 0.5,
            },
        )

    def test_a_pure_score_shift_has_no_benefit_at_the_matched_threshold(self):
        arm = self.compare(self.baseline - 0.1)
        same = arm["same_threshold"]
        self.assertLess(same["strong_high_risk_misses"]["delta_ci"][1], 0)
        self.assertGreater(same["low_risk_called_high"]["delta_ci"][0], 0)
        matched = arm["matched_low_risk_called_high"]
        self.assertEqual(matched["low_risk_called_high"]["delta"], 0)
        self.assertGreaterEqual(matched["strong_high_risk_misses"]["delta"], 0)
        self.assertGreaterEqual(arm["matched_baseline_threshold"], 0.1)

    def test_a_ranking_gain_remains_at_the_matched_threshold(self):
        missed = (self.target <= -0.30) & (self.baseline >= 0)
        arm = self.compare(np.where(missed, -self.baseline - 0.01, self.baseline))
        matched = arm["matched_low_risk_called_high"]
        self.assertEqual(matched["low_risk_called_high"]["delta"], 0)
        self.assertLess(matched["strong_high_risk_misses"]["delta_ci"][1], 0)


class CorrectedRunTest(unittest.TestCase):
    def test_reports_the_tradeoff_on_corrected_scores_under_the_rerun_id(self):
        cohort, archives = _make_synthetic_cohort()
        columns = ["x", "y", "epithelium_overlap"]
        tables = {
            str(slide): archives["train"].table(str(slide), None, columns)
            for slide in cohort.ids
        }
        rows = [
            {"slide_id": slide, "x": x, "y": y, "epithelium_area_p50": 0.05}
            for slide, table in tables.items()
            for x, y in zip(table["x"].to_pylist(), table["y"].to_pylist(), strict=True)
        ]
        config = {
            "archive": {"uris": {}, "inventory": {"ok": True}},
            "fcos": {},
            "verify_parent_counts": False,
            "witness": {
                "e563": aggregate("E563", ["h1_residual90"], 0.5)["cohorts"],
                "e565": aggregate("E565-1", ["epithelial_weighted"], 0.5)["cohorts"],
                "e636": aggregate("E636-1", E636_ARMS, 0.5)["cohorts"],
            },
            "rerun": {"experiment": "E645-1", "worker": render.WORKER},
        }
        seen = []

        def extract(table, slide):
            seen.extend(table["epithelium_overlap"].to_pylist())
            return e628.extract_clean_bag(table, slide)

        densities = [
            np.linspace(0.1, 2.0, len(rows))
            for rows in (cohort.train_idx, cohort.val_idx)
        ]
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as root:
            scores = Path(root) / "scores.parquet"
            pq.write_table(pa.Table.from_pylist(rows), scores)
            source = {"path": str(scores), "sha256": file_digest(scores)}
            config["epithelium_scores"] = {
                "column": "epithelium_area_p50",
                "files": {"train": source},
            }
            path = Path(root) / "config.json"
            path.write_text(json.dumps(config))
            argv = ["rerun", "--config", str(path), "--scratch", root, "--threads", "1"]
            with (
                patch.object(e628, "WIDTH", 16),
                patch.multiple(
                    e645,
                    EXPERIMENT=e645.EXPERIMENT,
                    summarize_cohort=e645.summarize_cohort,
                    extract_clean_bag=extract,
                    WIDTH=16,
                    PCA_DIM=4,
                    SCALES=(2, 3, 4),
                    TOL=10.0,
                    PANTHER_REPLAY_TOL=10.0,
                    DRAWS=50,
                    refuse_unpublished=lambda arms: None,
                    load_dev_cohort=lambda config: cohort,
                    fetch_fcos_densities=lambda *args: densities,
                    open_archives=lambda *args: (archives, {"ok": True}),
                ),
                patch.object(e645_1, "EXPERIMENT", "unset"),
                patch.object(rerun, "Archive", type(archives["train"])),
                patch.object(sys, "argv", argv),
                contextlib.redirect_stdout(output),
            ):
                rerun.main()
        result = json.loads(output.getvalue())
        self.assertEqual(result["experiment"], "E645-1")
        self.assertEqual(set(seen), {0.05})
        for summary in result["cohorts"].values():
            metrics = summary["arm_metrics"]
            for arm, report in summary["tradeoff"]["arms"].items():
                for side, name in (
                    ("candidate", arm),
                    ("baseline", report["baseline"]),
                ):
                    same = {
                        key: row[side] for key, row in report["same_threshold"].items()
                    }
                    saved = metrics[name]
                    self.assertEqual(
                        same["strong_high_risk_misses"],
                        saved["strong_high_risk_misses"],
                    )
                    self.assertEqual(same["wrong_calls"], saved["wrong_signs"])
                    self.assertAlmostEqual(
                        same["balanced_accuracy"], saved["balanced_accuracy"]
                    )


class DerivedJobTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.e565 = Path(scratch.name) / "e565-1.json"
        self.e636 = Path(scratch.name) / "e636-1.json"
        for name, path in (("E565_1", self.e565), ("E636_1", self.e636)):
            patcher = patch.object(render, name, path)
            patcher.start()
            self.addCleanup(patcher.stop)

    def save_parents(self):
        self.e565.write_text(
            json.dumps(aggregate("E565-1", ["epithelial_weighted"], 0.25))
        )
        self.e636.write_text(
            json.dumps(aggregate("E636-1", (*E636_ARMS, "panther_c16_epi"), 0.75))
        )

    def test_refuses_missing_parents_and_pending_scores(self):
        with self.assertRaisesRegex(FileNotFoundError, "Run E565-1"):
            render.render(CARD)
        self.save_parents()
        with self.assertRaisesRegex(ValueError, "Publish"):
            render.render(CARD | {"artifact_root": "/mnt/projects/<run_id>"})
        self.e636.write_text(json.dumps(aggregate("E636", E636_ARMS, 0.75)))
        with self.assertRaisesRegex(ValueError, "not an E636-1"):
            render.render(CARD)
        self.e636.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Run E636-1"):
            render.render(CARD)

    def test_changes_only_scores_parents_worker_and_labels(self):
        self.save_parents()
        original, job = r645.render(), render.render(CARD)
        _assert_cpu_job_policy(self, job, render.JOB)
        (before, old), (after, new) = map(self.payload, (original, job))

        config = json.loads(after.pop(corrected.CONFIG_NAME))
        expected = json.loads(before.pop(corrected.CONFIG_NAME))
        scores = config.pop("epithelium_scores")
        self.assertEqual(scores["column"], "epithelium_area_p50")
        self.assertEqual(
            {split: row["sha256"] for split, row in scores["files"].items()}, SHA
        )
        self.assertEqual(
            config.pop("rerun"), {"experiment": "E645-1", "worker": render.WORKER}
        )
        expected["witness"]["e565"] = aggregate(
            "E565-1", ["epithelial_weighted"], 0.25
        )["cohorts"]
        expected["witness"]["e636"] = aggregate("E636-1", E636_ARMS, 0.75)["cohorts"]
        self.assertEqual(config, expected)

        added = {
            module.replace(".", "/") + ".py"
            for module in (render.WORKER, corrected.ENTRY)
        }
        self.assertEqual(after.keys() - before.keys(), added)
        self.assertEqual({name: after[name] for name in before}, before)
        for key in ("image", "resources", "securityContext"):
            self.assertEqual(new[key], old[key])
        self.assertEqual(new["volumeMounts"][2:], old["volumeMounts"])

        command = new["args"][0]
        self.assertIn(f"-m {corrected.ENTRY} --config", command)
        self.assertIn("'E645-1 directional WLS worker failed", command)
        self.assertNotIn(r645.JOB, command)
        notes, archived = (
            manifest["metadata"]["annotations"] for manifest in (job, original)
        )
        for parent, path in (("e565", self.e565), ("e636", self.e636)):
            key = f"{render.PREFIX}{parent}-aggregate-sha256"
            self.assertEqual(notes[key], file_digest(path))
            self.assertNotEqual(notes[key], archived[key])
        self.assertEqual(notes[render.PREFIX + "rerun-of"], r645.JOB)

    @staticmethod
    def payload(job):
        container = job["spec"]["template"]["spec"]["containers"][0]
        env = {item["name"]: item["value"] for item in container["env"]}
        sources = gzip.decompress(base64.b64decode(env[corrected.PAYLOAD_ENV]))
        return json.loads(sources), container


if __name__ == "__main__":
    unittest.main()
