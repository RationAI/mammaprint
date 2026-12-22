"""E637-1: block-balanced spherical PANTHER kernels and the rerun Job."""

import base64
import gzip
import io
import json
import shutil
import tempfile
import types
import unittest
from contextlib import ExitStack, contextmanager, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.ml import render_e637_1_balanced_spherical_panther_job as render
from scripts.ml import run_e637_1_balanced_spherical_panther as rerun
from scripts.ml import run_e637_h1_panther_geometry_kernels as e637
from scripts.ml.e595_ridge_core import (
    arm_metrics,
    draw_digest,
    dual_predictions,
    score_cohorts,
)
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.panther_core import fit_prototype_models, panther_blocks
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    ROOT,
)


EVIDENCE = ROOT / "outputs/experiment-overview/evidence"
MANIFEST = EVIDENCE / "e637-1-balanced-spherical-panther-r2.job.json"
WIDTH = 6
NORM = 22.0


def grams(features):
    return {name: x @ x.T for name, x in features.items()}


def slide_blocks(tiles, model):
    rows = [panther_blocks(x, model, random_seed=i) for i, x in enumerate(tiles)]
    out = {name: np.stack([r[name] for r in rows]) for name in ("pi", "shift")}
    out["mean"] = np.stack([x.mean(axis=0) for x in tiles])
    random_shift = np.stack([r["random_shift"] for r in rows]).astype(np.float64)
    return {k: v.astype(np.float64) for k, v in out.items()}, random_shift


class BalanceTest(unittest.TestCase):
    """Tiles of one constant norm: unit-L2 scaling changes no geometry."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        centers = rng.normal(size=(3, WIDTH))
        tiles = []
        for _ in range(40):
            labels = rng.choice(3, size=60, p=rng.dirichlet(np.ones(3)))
            x = centers[labels] + 0.1 * rng.normal(size=(60, WIDTH))
            x *= NORM / np.linalg.norm(x, axis=1, keepdims=True)
            tiles.append(x.astype(np.float32))
        unit = [e637.l2_normalize_rows(x) for x in tiles]
        cls.fit, cls.held = np.arange(30), np.arange(30, 40)
        cls.target = rng.normal(size=40)
        blocks = []
        for bag in (tiles, unit):
            model = fit_prototype_models(
                np.concatenate([bag[i] for i in cls.fit]), (3,), pca_dim=4
            )[3]
            blocks.append(slide_blocks(bag, model))
        (eucl, cls.eucl_random), (sph, cls.sph_random) = blocks
        cls.eucl, cls.sph = grams(eucl), grams(sph)
        cls.kernels, cls.log = rerun.partition_kernels(
            cls.eucl, cls.sph, cls.sph_random @ cls.sph_random.T, cls.fit
        )

    def predict(self, arm):
        return dual_predictions(
            self.kernels[arm], self.target, self.fit, self.held, np.array([1.0])
        )[0]

    def test_pure_rescaling_leaves_only_the_balanced_arm_unchanged(self):
        reference = self.predict("eucl_panther_c24")
        balanced = self.predict("sph_panther_c24_balanced")
        original = self.predict("sph_panther_c24")
        np.testing.assert_allclose(balanced, reference, atol=1e-3)
        self.assertGreater(np.abs(original - reference).max(), 0.05)

    def test_unit_weights_inflate_only_the_abundance_share(self):
        def share(energy):
            return energy["pi"] / sum(energy[b] for b in rerun.BLOCKS)

        energy = self.log["centered_energy"]
        self.assertLess(share(energy["eucl"]), 0.01)
        self.assertGreater(share(energy["sph"]), 0.1)
        factors = self.log["sph_factors"]
        self.assertAlmostEqual(factors["mean"], NORM**2, delta=1)
        self.assertAlmostEqual(factors["pi"], 1, delta=0.01)

    def test_balanced_kernel_keeps_reference_energy_and_control_weights(self):
        factors = self.log["sph_factors"]
        for name in rerun.BLOCKS:
            self.assertAlmostEqual(
                e637.centered_kernel_variance(factors[name] * self.sph[name], self.fit),
                e637.centered_kernel_variance(self.eucl[name], self.fit),
            )
        difference = (
            self.kernels["sph_panther_c24_balanced"]
            - self.kernels["sph_panther_c24_random_control_balanced"]
        )
        random_shift = self.sph_random @ self.sph_random.T
        np.testing.assert_allclose(
            difference, factors["shift"] * (self.sph["shift"] - random_shift), atol=1e-8
        )

    def test_held_out_slides_do_not_change_the_factors(self):
        changed = {name: g.copy() for name, g in self.sph.items()}
        for g in changed.values():
            g[self.held] *= 7
            g[:, self.held] *= 7
        self.assertEqual(
            rerun.balance_factors(self.eucl, changed, self.fit),
            self.log["sph_factors"],
        )


class WorkerTest(unittest.TestCase):
    """Run the E637 and E637-1 workers on one small synthetic cohort."""

    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        rng = np.random.default_rng(1)
        n_train, n_val = 40, 12
        n = n_train + n_val
        cls.ids = np.array([f"s{i:03d}" for i in range(n)], dtype=object)
        splits = ["train"] * n_train + ["val"] * n_val
        centers = rng.normal(size=(5, WIDTH)) * 6
        target = np.empty(n)
        files = {"train": {}, "val": {}}
        for i, slide in enumerate(cls.ids):
            weights = rng.dirichlet(np.ones(5))
            labels = rng.choice(5, size=80, p=weights)
            x = centers[labels] + rng.normal(size=(80, WIDTH))
            target[i] = weights[0] - weights[1] + 0.1 * rng.normal()
            embedding = pa.FixedSizeListArray.from_arrays(
                pa.array(x.ravel().astype(np.float32)), WIDTH
            )
            path = cls.root / f"{slide}.parquet"
            pq.write_table(
                pa.table(
                    {"x": np.arange(80), "y": np.arange(80), "embedding": embedding}
                ),
                path,
            )
            files[splits[i]][slide] = {"name": path.name, "bytes": path.stat().st_size}
        cls.cohort = types.SimpleNamespace(
            roster={s: {"split": sp} for s, sp in zip(cls.ids, splits, strict=True)},
            ids=cls.ids,
            folds=np.arange(n) % 5,
            families=np.array([f"f{i}" for i in range(n)], dtype=object),
            target=target,
            train_idx=np.arange(n_train),
            val_idx=np.arange(n_train, n),
        )
        cls.archives = {
            split: types.SimpleNamespace(uri="", directory=cls.root, files=members)
            for split, members in files.items()
        }
        cls.density = rng.gamma(2.0, size=n)
        cls.config = {
            "archive": {"uris": {}, "inventory": {}},
            "fcos": {},
            "witness": {"e563": {}, "e621_c24": {}},
        }
        means = np.stack(
            [
                np.stack(
                    pq.read_table(cls.root / f"{s}.parquet")["embedding"].to_numpy()
                )
                .mean(axis=0, dtype=np.float64)
                .astype(np.float32)
                for s in cls.ids
            ]
        )
        c = cls.cohort
        uniform = score_cohorts(
            means, c.target, c.families, c.folds, c.train_idx, c.val_idx
        )
        for name, rows in (
            ("grouped_oof_1428", c.train_idx),
            ("validation_304", c.val_idx),
        ):
            draws = stratified_record_draws(
                c.target[rows] >= 0, c.families[rows], 40, e637.SEED
            )
            cls.config["witness"]["e563"][name] = {
                "arm_metrics": {
                    "h1_residual90": arm_metrics(c.target[rows], uniform[name])
                },
                "bootstrap_draw_sha256": draw_digest(draws),
            }
        cls.original = cls.execute(e637, cls.config)
        for name, result in cls.original["cohorts"].items():
            metrics = result["arm_metrics"]
            cls.config["witness"]["e621_c24"][name] = metrics["eucl_panther_c24"]
            cls.config["witness"].setdefault("e637", {})[name] = metrics
        cls.result = cls.execute(rerun, cls.config)

    @classmethod
    def execute(cls, module, config):
        @contextmanager
        def staged(uri, directory, name, size, scratch):
            yield directory / name

        replacements = {
            "refuse_unpublished": lambda arms: None,
            "load_dev_cohort": lambda config: cls.cohort,
            "fetch_fcos_densities": lambda train, val, spec: (
                cls.density[: len(train)],
                cls.density[len(train) :],
            ),
            "open_archives": lambda spec, roster: (cls.archives, {}),
            "_staged_file": staged,
            "WIDTH": WIDTH,
            "DRAWS": 40,
        }
        with ExitStack() as stack:
            for name, value in replacements.items():
                stack.enter_context(patch.object(module, name, value))
            return module.run(config, cls.root / module.__name__, threads=2)

    def test_replays_every_unbalanced_e637_arm(self):
        for name, result in self.result["cohorts"].items():
            original = self.original["cohorts"][name]
            replayed = [a for a in result["arm_metrics"] if "_balanced" not in a]
            self.assertEqual(len(replayed), 11)
            for arm in replayed:
                for metric in ("auroc", "index_mae"):
                    self.assertAlmostEqual(
                        result["arm_metrics"][arm][metric],
                        original["arm_metrics"][arm][metric],
                        places=9,
                    )

    def test_reports_the_balanced_arms_and_the_primary_contrast(self):
        self.assertEqual(self.result["experiment"], "E637-1")
        for result in self.result["cohorts"].values():
            self.assertEqual(
                sum("_balanced" in arm for arm in result["arm_metrics"]), 7
            )
            contrast = result["contrasts"][self.result["primary_contrast"]]
            self.assertEqual(len(contrast["delta_auroc_ci"]), 2)
        self.assertEqual(
            [len(r["partitions"]) for r in self.result["cohorts"].values()], [5, 1]
        )
        json.dumps(self.result)

    def main(self, **run):
        config = self.root / "config.json"
        config.write_text("{}")
        argv = ["worker", "--config", str(config), "--scratch", str(self.root)]
        printed = io.StringIO()
        with ExitStack() as stack:
            stack.enter_context(patch("sys.argv", argv))
            stack.enter_context(patch.object(rerun, "run", **run))
            stack.enter_context(patch.object(rerun.os, "umask"))
            stack.enter_context(redirect_stdout(printed))
            try:
                rerun.main()
            except (KeyError, ValueError) as error:
                return printed.getvalue(), error
        return printed.getvalue(), None

    def test_reports_a_prototype_difference_and_stops_on_a_uniform_one(self):
        config = json.loads(json.dumps(self.config))
        cohort = "grouped_oof_1428"
        config["witness"]["e637"][cohort]["sph_panther_c24"]["index_mae"] += 1e-3
        result = self.execute(rerun, config)
        replay = result["cohorts"][cohort]["replay_abs_diff"]["E637"]
        self.assertFalse(replay["sph_panther_c24"]["passed"])
        self.assertIsNone(self.main(return_value=result)[1])

        uniform = config["witness"]["e563"][cohort]["arm_metrics"]["h1_residual90"]
        uniform["index_mae"] += 1e-3
        result = self.execute(rerun, config)
        printed, error = self.main(return_value=result)
        self.assertEqual(json.loads(printed), json.loads(json.dumps(result)))
        self.assertEqual(str(error), f"{cohort} eucl_uniform failed the E563 replay")

    def test_exits_cleanly_when_every_arm_replays(self):
        printed, error = self.main(return_value=self.result)
        self.assertIsNone(error)
        self.assertEqual(json.loads(printed)["experiment"], "E637-1")

    def test_failure_prints_type_and_place_without_the_message(self):
        printed, error = self.main(side_effect=KeyError("s001"))
        self.assertIsInstance(error, KeyError)
        self.assertRegex(printed, r"^KeyError at \S+\.py:\d+\n$")


class RenderTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def partial_root(self, omit=None):
        """Copy the renderer inputs that are not packaged source."""
        for name in (
            render.E637_RESULTS,
            render.e637.E563_WITNESS,
            render.e637.E621_WITNESS,
            render.e637.FCOS_LOCK,
            render.e637.H1_CARD,
        ):
            if name != omit:
                (self.root / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(ROOT / name, self.root / name)
        for name in ("scripts", "ml", "preprocessing"):
            (self.root / name).symlink_to(ROOT / name)
        return self.root

    def test_committed_manifest_is_the_rendered_job(self):
        text = json.dumps(render.render(), indent=2) + "\n"
        self.assertEqual(MANIFEST.read_text(encoding="utf-8"), text)
        self.assertNotIn("<run_id>", text)
        self.assertEqual(render.render(self.partial_root()), json.loads(text))

    def test_job_changes_only_the_worker_and_its_witness(self):
        job, original = render.render(), render.e637.render()
        pod = job["spec"]["template"]["spec"]
        container = pod["containers"][0]
        before = original["spec"]["template"]["spec"]["containers"][0]
        self.assertLessEqual(len(job["metadata"]["name"]), 61)
        self.assertNotIn("activeDeadlineSeconds", json.dumps(job))
        self.assertNotIn("ephemeral-storage", json.dumps(job))
        self.assertIn({"name": "scratch", "emptyDir": {}}, pod["volumes"])
        for key in ("image", "resources", "volumeMounts", "securityContext"):
            self.assertEqual(container[key], before[key])
        command = container["args"][0]
        self.assertIn(f"-m {render.ENTRY} --config", command)
        self.assertNotIn(render.e637.JOB, command)

        def payload(spec):
            env = {item["name"]: item["value"] for item in spec["env"]}
            return json.loads(gzip.decompress(base64.b64decode(env[PAYLOAD_ENV])))

        sources, archived = payload(container), payload(before)
        config, old_config = (
            json.loads(s.pop(CONFIG_NAME)) for s in (sources, archived)
        )
        added = render.ENTRY.replace(".", "/") + ".py"
        self.assertEqual({k: v for k, v in sources.items() if k != added}, archived)
        self.assertEqual(config["witness"].pop("e637").keys(), set(rerun.COHORTS))
        self.assertEqual(config, old_config)
        self.assertFalse(any("epithel" in key for key in config))

    def test_refuses_missing_results_and_unpublished_archives(self):
        root = self.partial_root(omit=render.E637_RESULTS)
        with self.assertRaises(FileNotFoundError):
            render.render(root)
        shutil.copy(ROOT / render.E637_RESULTS, root / render.E637_RESULTS)
        card = root / render.e637.H1_CARD
        run_id = "bd07838770304918a3571ed7151b8dc5"
        text = card.read_text(encoding="utf-8")
        self.assertIn(run_id, text)
        card.write_text(text.replace(run_id, "<run_id>"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "URI differs"):
            render.render(root)


if __name__ == "__main__":
    unittest.main()
