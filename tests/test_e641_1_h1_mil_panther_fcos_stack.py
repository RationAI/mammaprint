"""E641-1: the corrected family bootstrap and the Job derived from E641."""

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
import yaml

from preprocessing.slide_statistics import file_digest
from scripts.ml import render_corrected_epithelium_job as shared
from scripts.ml import render_e641_1_h1_mil_panther_fcos_stack_job as render
from scripts.ml import run_corrected_epithelium as rerun
from scripts.ml import run_e641_1_h1_mil_panther_fcos_stack as worker
from scripts.ml import run_e641_h1_mil_panther_fcos_stack as e641
from scripts.ml.e595_ridge_core import cohort_draws, draw_digest
from scripts.ml.panther_core import DevCohort
from tests.test_e624_e625_e626_submission import _assert_cluster_policy


NODE = "node-1.example"
COHORTS = ("grouped_oof_1428", "validation_304")


def synthetic_targets(n, seed=3):
    """Return targets of both signs and families, some with two slides."""
    rng = np.random.default_rng(seed)
    target = rng.uniform(0.05, 0.8, n) * np.where(np.arange(n) % 2, 1.0, -1.0)
    families = np.array([f"F{seed}-{max(i, n // 8)}" for i in range(n)], dtype=object)
    families[: n // 8] = families[n // 4 : n // 4 + n // 8]
    return target, families


def ci_widths(summary, metrics=("auroc", "index_mae")):
    return [
        contrast[f"delta_{metric}_ci"][1] - contrast[f"delta_{metric}_ci"][0]
        for contrast in summary["contrasts"].values()
        for metric in metrics
    ]


class FamilyDrawsTest(unittest.TestCase):
    def setUp(self):
        self.target, self.families = synthetic_targets(48)
        rng = np.random.default_rng(5)
        arms = ("uniform", *render.REPLAYED, *(key for key, _, _ in e641.MIL_SPECS))
        self.scores = e641.build_locked_blends(
            {arm: self.target + rng.normal(0, 0.5, 48) for arm in arms}
        )

    def assert_resamples(self, draws):
        for draw in draws:
            self.assertLess(len(np.unique(draw)), len(self.target))

    def test_draws_resample_families_and_match_the_pinned_convention(self):
        call = (self.families, self.target < 0.0, 2000, e641.SEED)
        draws = worker.family_draws(*call)
        self.assert_resamples(draws)
        pinned = draw_digest(cohort_draws(self.target, self.families))
        self.assertEqual(draw_digest(draws), pinned)
        # Slides of one family enter a draw together.
        pair = np.flatnonzero(self.families == self.families[0])
        self.assertEqual(len(pair), 2)
        for draw in draws[:50]:
            self.assertEqual(*(np.count_nonzero(draw == slide) for slide in pair))

        swapped = e641.stratified_record_draws(*call)
        with self.assertRaises(AssertionError):
            self.assert_resamples(swapped)
        for draw in swapped:
            self.assertEqual(sorted(draw), list(range(48)))
        self.assertNotEqual(draw_digest(swapped), pinned)

    def test_intervals_have_width_only_with_the_corrected_call(self):
        pinned = draw_digest(
            worker.stratified_record_draws(
                self.target >= 0, self.families, 60, e641.SEED
            )
        )

        def summarize(digest):
            return e641.summarize_cohort(
                "synthetic",
                self.target,
                self.families,
                self.scores,
                {},
                digest,
                draws_count=60,
            )

        self.assertEqual(max(ci_widths(summarize(None))), 0.0)
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            summarize(pinned)
        with patch.object(e641, "stratified_record_draws", worker.family_draws):
            self.assertGreater(min(ci_widths(summarize(pinned))), 0.0)

    def test_reports_refitted_arms_and_stops_on_persisted_ones(self):
        metrics = {
            arm: worker.e641.arm_metrics(self.target, self.scores[arm])
            for arm in ("uniform", *worker.REFITTED)
        }
        witness = {
            arm: {metric: row[metric] for metric in ("auroc", "index_mae")}
            for arm, row in metrics.items()
        }
        witness["panther_c24_epi"]["auroc"] += 0.01

        def summarize():
            return worker.summarize_cohort(
                "synthetic",
                self.target,
                self.families,
                self.scores,
                witness,
                None,
                draws_count=5,
            )

        difference = summarize()["refit_abs_diff_from_e636_1"]
        self.assertAlmostEqual(difference["panther_c24_epi"]["auroc"], 0.01)
        self.assertEqual(max(difference[worker.REFITTED[1]].values()), 0.0)

        witness["uniform"]["auroc"] += 0.01
        printed = io.StringIO()
        with (
            self.assertRaisesRegex(ValueError, "uniform replay exceeded"),
            contextlib.redirect_stdout(printed),
        ):
            summarize()
        self.assertIn("uniform", json.loads(printed.getvalue())["stopped_by"])


class SyntheticRunTest(unittest.TestCase):
    """Run the entry point, E641-1 and E641 on a few small synthetic slides."""

    def test_entry_point_reports_resampled_intervals_as_e641_1(self):
        rng = np.random.default_rng(11)
        n_train, n_val, tiles = 40, 12, 30
        train_target, train_family = synthetic_targets(n_train, 1)
        val_target, val_family = synthetic_targets(n_val, 2)
        target = np.r_[train_target, val_target]
        families = np.r_[train_family, val_family]
        n = len(target)
        ids = np.array([f"s{i:02d}" for i in range(n)], dtype=object)
        splits = np.array(["train"] * n_train + ["val"] * n_val, dtype=object)
        # Keep both slides of a family in one fold.
        names = {name: i for i, name in enumerate(dict.fromkeys(families))}
        folds = np.array([names[f] // 2 % 5 + 1 for f in families], dtype=np.int64)
        cohort = DevCohort(
            roster={s: {"split": sp} for s, sp in zip(ids, splits, strict=True)},
            ids=ids,
            splits=splits,
            records=families,
            folds=folds,
            families=families,
            target=target,
            train_idx=np.arange(n_train),
            val_idx=np.arange(n_train, n),
        )
        xy = [(224 * (i % 6), 224 * (i // 6)) for i in range(tiles)]
        bags = {}
        for slide, value in zip(ids, target, strict=True):
            vectors = rng.normal(size=(tiles, e641.WIDTH)).astype(np.float32)
            vectors[:, :8] += value
            bags[slide] = pa.table(
                {
                    "x": [x for x, _ in xy],
                    "y": [y for _, y in xy],
                    "embedding": pa.FixedSizeListArray.from_arrays(
                        vectors.ravel(), e641.WIDTH
                    ),
                    "residual_overlap": np.ones(tiles),
                    "epithelium_overlap": np.ones(tiles),
                }
            )

        class FakeArchive:
            def table(self, slide_id, scratch, columns):
                return bags[slide_id].select(columns)

        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            for _, directory, arm in e641.MIL_SPECS:
                (root / directory).mkdir(exist_ok=True)
                for fold in e641.OUTER_FOLDS:
                    held = np.flatnonzero((splits == "train") & (folds == fold))
                    for seed in e641.SEEDS:
                        np.savez(
                            root / directory / f"{arm}_f{fold}_s{seed}.npz",
                            assess_slide_ids=ids[held].astype(str),
                            assess_preds=target[held] + rng.normal(size=len(held)),
                            val_slide_ids=ids[n_train:].astype(str),
                            val_preds=val_target + rng.normal(size=n_val),
                        )
            scores = root / "scores.parquet"
            pq.write_table(
                pa.table(
                    {
                        "slide_id": np.repeat(ids.astype(str), tiles),
                        "x": [x for x, _ in xy] * n,
                        "y": [y for _, y in xy] * n,
                        "epithelium_area_p50": rng.uniform(size=n * tiles),
                    }
                ),
                scores,
            )
            parts = (
                (COHORTS[0], train_target, train_family),
                (COHORTS[1], val_target, val_family),
            )
            pinned = {
                name: draw_digest(cohort_draws(part, family))
                for name, part, family in parts
            }
            uri = f"mlflow-artifacts:/3/{'a' * 32}/artifacts/"
            config = root / "config.json"
            config.write_text(
                json.dumps(
                    {
                        "archive": {
                            "uris": {"train": uri + "train", "val": uri + "val"},
                            "inventory": {},
                        },
                        "e631_fits_dir": str(root / "e631_fits_dir"),
                        "e635_fits_dir": str(root / "e635_fits_dir"),
                        "fcos": {},
                        "verify_parent_counts": False,
                        "witness": {
                            name: {"arms": {}, "bootstrap_draw_sha256": digest}
                            for name, digest in pinned.items()
                        },
                        "rerun": {"experiment": "E641-1", "worker": render.WORKER},
                        "epithelium_scores": {
                            "column": "epithelium_area_p50",
                            "files": {
                                "train": {
                                    "path": str(scores),
                                    "sha256": file_digest(scores),
                                }
                            },
                        },
                    }
                )
            )
            archives = dict.fromkeys(("train", "val"), FakeArchive())
            density = rng.uniform(size=n)
            stdout = io.StringIO()
            argv = ["rerun", "--config", str(config), "--scratch", str(root / "out")]
            with (
                patch.object(rerun, "Archive", FakeArchive),
                patch.object(e641, "load_dev_cohort", lambda config: cohort),
                patch.object(e641, "open_archives", lambda *args: (archives, {})),
                patch.object(
                    e641,
                    "fetch_fcos_densities",
                    lambda *args: (density[:n_train], density[n_train:]),
                ),
                # The entry point assigns these, so restore them afterwards.
                patch.object(e641, "EXPERIMENT", e641.EXPERIMENT),
                patch.object(e641, "summarize_cohort", e641.summarize_cohort),
                patch.object(
                    e641, "stratified_record_draws", e641.stratified_record_draws
                ),
                patch.object(sys, "argv", argv),
                contextlib.redirect_stdout(stdout),
            ):
                rerun.main()
        result = json.loads(stdout.getvalue())
        self.assertEqual(result["experiment"], "E641-1")
        for name, digest in pinned.items():
            summary = result["cohorts"][name]
            self.assertEqual(summary["bootstrap_draw_sha256"], digest)
            # Twelve slides can tie on AUROC, but not on index MAE.
            self.assertGreater(min(ci_widths(summary, ("index_mae",))), 0.0)
        self.assertNotIn("s01", stdout.getvalue())


class DerivedJobTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.parent = Path(scratch.name) / "e636-1.json"
        self.card = Path(scratch.name) / "card.yaml"
        for target, name, value in (
            (render, "E636_1", self.parent),
            (shared, "CARD", str(self.card)),
        ):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def write_inputs(self, root="/mnt/projects/mammaprint/scores"):
        metrics = {
            arm: {"auroc": 0.5 + i / 8, "index_mae": 0.25 + i / 8}
            for i, arm in enumerate(render.REPLAYED)
        }
        self.parent.write_text(
            json.dumps(
                {
                    "experiment": "E636-1",
                    "cohorts": {name: {"arm_metrics": metrics} for name in COHORTS},
                }
            )
        )
        self.card.write_text(
            yaml.safe_dump(
                {
                    "artifact_root": root,
                    "artifacts": {
                        split: {"file": f"{split}.parquet", "sha256": digit * 64}
                        for split, digit in (("train", "a"), ("val", "b"))
                    },
                }
            )
        )
        return metrics

    @staticmethod
    def unpack(job):
        container = job["spec"]["template"]["spec"]["containers"][0]
        env = {item["name"]: item.get("value") for item in container["env"]}
        payload = base64.b64decode(env.pop(render.PAYLOAD_ENV))
        files = json.loads(gzip.decompress(payload))
        return files, json.loads(files.pop(render.CONFIG_NAME)), container, env

    def test_refuses_missing_or_pending_inputs(self):
        with self.assertRaisesRegex(FileNotFoundError, "Run E636-1"):
            render.render(NODE)
        self.write_inputs(root="/mnt/projects/<run_id>")
        with self.assertRaisesRegex(ValueError, "Publish the corrected"):
            render.render(NODE)
        with self.assertRaisesRegex(ValueError, "Name the node"):
            render.render("<node>")
        self.parent.write_text(json.dumps({"experiment": "E636"}))
        with self.assertRaisesRegex(ValueError, "not an E636-1 result"):
            render.render(NODE)

    def test_changes_only_draws_scores_witness_name_and_node(self):
        original = render.e641.render()
        metrics = self.write_inputs()
        job = render.render(NODE)
        _assert_cluster_policy(self, job)
        old_files, old_config, old, old_env = self.unpack(original)
        files, config, new, env = self.unpack(job)

        for module in (shared.ENTRY, render.WORKER):
            path = module.replace(".", "/") + ".py"
            self.assertEqual(files.pop(path), (shared.ROOT / path).read_text())
        self.assertEqual(files, old_files)
        self.assertEqual(
            config.pop("rerun"), {"experiment": "E641-1", "worker": render.WORKER}
        )
        self.assertEqual(
            config.pop("epithelium_scores")["column"], "epithelium_area_p50"
        )
        for cohort in COHORTS:
            for arm in render.REPLAYED:
                replayed = config["witness"][cohort]["arms"].pop(arm)
                self.assertEqual(replayed, metrics[arm])
                self.assertNotEqual(
                    replayed, old_config["witness"][cohort]["arms"].pop(arm)
                )
        # The digests and the E563, E631 and E635 witnesses stay pinned.
        self.assertEqual(config, old_config)

        self.assertEqual(env, old_env)
        for key in ("image", "resources", "securityContext"):
            self.assertEqual(new[key], old[key])
        self.assertEqual(new["volumeMounts"][2:], old["volumeMounts"])
        command = new["args"][0]
        self.assertIn(f"-m {shared.ENTRY} --config", command)
        self.assertIn("E641-1 Attention MIL", command)
        for stale in (render.e641.JOB, render.e641.ENTRY, "E641 "):
            self.assertNotIn(stale, command)

        notes = job["metadata"]["annotations"]
        self.assertEqual(
            notes[render.PREFIX + "e636-aggregate-sha256"], file_digest(self.parent)
        )
        kept = {
            key.removeprefix(render.PREFIX)
            for key, value in original["metadata"]["annotations"].items()
            if notes[key] == value
        }
        self.assertEqual(
            kept,
            {
                "target-context",
                "e563-aggregate-sha256",
                "e631-aggregate-sha256",
                "e635-aggregate-sha256",
                "e492-fcos-lock-sha256",
                "card-sha256-h1-cm5-parent",
                "output",
            },
        )
        self.assertEqual(job["metadata"]["name"], render.JOB)
        self.assertIn(NODE, json.dumps(job["spec"]["template"]["spec"]["affinity"]))
        self.assertEqual(render.e641.render(), original)


if __name__ == "__main__":
    unittest.main()
