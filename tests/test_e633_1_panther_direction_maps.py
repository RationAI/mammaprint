"""E633-1: prototype directions that can point both ways, and the rerun Job."""

import base64
import contextlib
import gzip
import io
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from scripts.ml import e595_ridge_core, panther_core
from scripts.ml import render_e633_1_panther_direction_maps_job as render
from scripts.ml import run_e633_1_panther_direction_maps as rerun
from scripts.ml import run_e633_h1_panther_xopat_maps as e633
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    ROOT,
)
from tests import test_e621_followups as followups


MANIFEST = (
    ROOT
    / "outputs/experiment-overview/evidence/e633-1-panther-direction-maps-r2.job.json"
)


def fit(signal, seed=0, slides=300, prototypes=8, width=60):
    """Label a cohort whose index rises with prototype 0 and falls with 1."""
    rng = np.random.default_rng(seed)
    pis = rng.dirichlet(np.full(prototypes, 2.0), size=slides)
    offsets = rng.normal(size=(prototypes, width))
    noise = rng.normal(size=(slides, prototypes, width))
    shifts = np.sqrt(pis)[:, :, None] * (offsets + 0.5 * noise)
    target = 0.3 * rng.normal(size=slides) + signal * (pis[:, 0] - pis[:, 1])
    target -= np.median(target)
    means = rng.normal(size=(slides, width))
    rows = np.arange(slides)
    head, _ = e633.recover_primal_panther_head(means, pis, shifts, target, rows, rows)
    _, contribs = e633.decompose_slide_contributions(head, means, pis, shifts)
    effects = rerun.presence_effects(head, pis, shifts)
    draws = [rows, *(rng.integers(slides, size=slides) for _ in range(200))]
    full, *resampled = rerun.resampled_presence(means, pis, shifts, target, draws)
    stats = rerun.describe_prototypes(contribs, pis, target < 0)
    labelled = rerun.label_prototypes(stats, effects, np.array(resampled))
    return types.SimpleNamespace(
        rows=labelled, contribs=contribs, effects=effects, full=full
    )


class DirectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.signal, cls.noise = fit(3.0), fit(0.0)

    def test_planted_prototypes_get_opposite_directions(self):
        direction = {r["prototype"]: r["direction"] for r in self.signal.rows}
        self.assertEqual(direction[0], "low_risk")
        self.assertEqual(direction[1], "high_risk")
        self.assertEqual(rerun.top_prototypes(self.signal.rows, "low_risk")[0], 0)
        self.assertEqual(rerun.top_prototypes(self.signal.rows, "high_risk")[0], 1)

    def test_e633_gap_has_one_sign_even_without_any_signal(self):
        for cohort in (self.signal, self.noise):
            self.assertTrue(all(r["hr_minus_lr_contrib"] < 0 for r in cohort.rows))

    def test_lists_are_not_filled_with_unqualified_prototypes(self):
        unclear = [r for r in self.noise.rows if r["direction"] == "no_clear_direction"]
        self.assertGreaterEqual(len(unclear), 6)
        for direction in ("high_risk", "low_risk"):
            qualified = {
                r["prototype"] for r in self.noise.rows if r["direction"] == direction
            }
            top = rerun.top_prototypes(self.noise.rows, direction)
            self.assertLess(len(top), rerun.TOP_PROTOS_PER_SIGN)
            self.assertEqual(set(top), qualified)

    def test_effect_is_the_contribution_before_centring(self):
        for cohort in (self.signal, self.noise):
            mean = cohort.effects.mean(axis=0)
            np.testing.assert_allclose(
                cohort.effects - mean, cohort.contribs, atol=1e-10
            )
            np.testing.assert_allclose(cohort.full, mean, atol=1e-10)


class WorkerTest(unittest.TestCase):
    """Run E633 and then E633-1 on the synthetic cohort of the E633 test."""

    def test_only_directions_and_prototype_layers_change(self):
        with tempfile.TemporaryDirectory() as directory:
            self.compare(Path(directory))

    def compare(self, tmp):
        build = followups.EndToEndSyntheticRunTest._build_fixture
        config, make_bags, staged = build(self, tmp)
        archives, receipts, spec = make_bags("h1", 8)
        config |= {
            "archive": spec,
            "baseline": {"grouped_oof_1428": {"auroc": 0.0, "index_mae": 0.0}},
        }
        geometry = followups.SlideGeometry(
            width=4096,
            height=512,
            level0_width=8192,
            level0_height=1024,
            downsample=2.0,
            mpp_x=0.485,
            mpp_y=0.485,
            level=1,
        )
        mlflow = mock.MagicMock()
        mlflow.start_run.return_value.__enter__.return_value.info.run_id = "f" * 32
        report = tmp / "e633/panther_c24_xopat_report.html"
        download = mock.Mock(return_value=str(report))
        modules = {
            "mlflow": mlflow,
            "mlflow.artifacts": types.SimpleNamespace(download_artifacts=download),
        }
        roster_sha = config["reference_roster"]["sha256"]

        def locate(work, slides):
            root = "/mnt/data/MOU/breast/mammaprint"
            return {s: {"path": f"{root}/{s}.mrxs", "extent": 224} for s in slides}

        with (
            mock.patch.dict("sys.modules", modules),
            mock.patch.object(panther_core, "ROSTER_SHA256", roster_sha),
            mock.patch.object(panther_core, "SPLIT_COUNTS", {"train": 20, "val": 6}),
            mock.patch.object(e595_ridge_core, "DRAWS", 40),
            mock.patch.object(
                followups.SlideGeometry, "from_wsi", return_value=geometry
            ),
        ):
            for module in (e633, rerun):
                patcher = mock.patch.multiple(
                    module,
                    WIDTH=8,
                    PROTO_C=4,
                    PCA_DIM=4,
                    TOL=10.0,
                    open_archives=mock.Mock(return_value=(archives, receipts)),
                    _staged_file=staged,
                    _load_verified_cm5_geometry=locate,
                )
                patcher.start()
                self.addCleanup(patcher.stop)
            old = e633.run(config, tmp / "scratch", tmp / "e633")
            config["e633"] = old
            new = rerun.run(config, tmp / "scratch-1", tmp / "e633-1")

            changed = json.loads(json.dumps(old))
            changed["prototype_ranking"][0]["mean_pi"] += 0.01
            text = report.read_text(encoding="utf-8")
            report.write_text(text.replace("S_TR_", "S_XX_", 1), encoding="utf-8")
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                other = rerun.run(
                    config | {"e633": changed}, tmp / "scratch-2", tmp / "e633-1-b"
                )

        shown = json.loads(printed.getvalue())
        self.assertAlmostEqual(shown["e633_replay_max_abs_diff"]["mean_pi"], 0.01)
        self.assertEqual(shown["prototype_ranking"], new["prototype_ranking"])
        self.assertFalse(other["same_dictionary_as_e633"])
        self.assertTrue(new["same_dictionary_as_e633"])
        slides = new["gallery_slides"]
        self.assertEqual(new["gallery_slides_shared_with_e633"], slides)
        self.assertEqual(other["gallery_slides_shared_with_e633"], slides - 1)
        self.assertEqual(new["experiment"], "E633-1")
        self.assertEqual(new["gallery_slides"], old["gallery_slides"])
        self.assertEqual(max(new["e633_replay_max_abs_diff"].values()), 0.0)
        self.assertEqual(sum(new["direction_counts"].values()), 4)
        self.assertEqual(
            download.call_args.kwargs["artifact_path"], old["report_artifact"]
        )
        directions = {r["prototype"]: r["direction"] for r in new["prototype_ranking"]}
        self.assertTrue(set(directions.values()) & {"high_risk", "low_risk"})
        for sign, name in (("hr", "high_risk"), ("lr", "low_risk")):
            top = new[f"top_{name}_prototypes"]
            self.assertTrue(all(directions[c] == name for c in top))
            layers = sorted(
                p.name for p in (tmp / "e633-1/overlays/S01").glob(f"proto_{sign}_*")
            )
            self.assertEqual(
                layers, sorted(f"proto_{sign}_p{c:02d}.ome.tif" for c in top)
            )
        for path in (tmp / "e633/overlays").glob("*/panther_*.ome.tif"):
            twin = tmp / "e633-1" / path.relative_to(tmp / "e633")
            self.assertEqual(path.read_bytes(), twin.read_bytes())
        page = (tmp / "e633-1/panther_c24_xopat_report.html").read_text("utf-8")
        self.assertIn("not of biology", page)
        self.assertNotIn("top-3", page)


class FailureTest(unittest.TestCase):
    def test_failure_prints_type_and_place_without_the_message(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.json"
            config.write_text("{}")
            argv = [
                "worker",
                "--config",
                str(config),
                "--scratch",
                "s",
                "--output",
                "o",
            ]
            printed = io.StringIO()
            with (
                mock.patch("sys.argv", argv),
                mock.patch.object(rerun, "run", side_effect=KeyError("S_TR_private")),
                self.assertRaises(KeyError),
                contextlib.redirect_stdout(printed),
            ):
                rerun.main()
        self.assertRegex(printed.getvalue(), r"^KeyError at \S+\.py:\d+\n$")


class RendererTest(unittest.TestCase):
    def test_committed_manifest_equals_renderer_output(self):
        self.assertEqual(json.loads(MANIFEST.read_text("utf-8")), render.render())

    def test_job_keeps_the_e633_environment_and_policy(self):
        job, original = render.render(), render.e633.render()
        followups._assert_policy_compliant_job(self, job)
        pod, old_pod = (j["spec"]["template"]["spec"] for j in (job, original))
        container, old = pod["containers"][0], old_pod["containers"][0]
        for key in ("image", "resources", "volumeMounts", "securityContext"):
            self.assertEqual(container[key], old[key])
        self.assertEqual(pod["volumes"], old_pod["volumes"])
        self.assertLessEqual(len(render.JOB), 61)

        setting = next(e for e in container["env"] if e["name"] == PAYLOAD_ENV)
        files = json.loads(gzip.decompress(base64.b64decode(setting["value"])))
        config = json.loads(files[CONFIG_NAME])
        self.assertEqual(len(config["e633"]["prototype_ranking"]), rerun.PROTO_C)
        self.assertNotIn("epithelium", files[CONFIG_NAME])
        self.assertIn(render.ENTRY.replace(".", "/") + ".py", files)
        setting["value"] = ""
        annotations = job["metadata"]["annotations"]
        self.assertEqual(annotations.pop(render.PREFIX + "rerun-of"), render.e633.JOB)
        self.assertNotIn(render.e633.JOB, json.dumps(job))
        self.assertNotIn(render.e633.ENTRY + " ", json.dumps(job))

    def test_renderer_refuses_missing_or_pending_e633_results(self):
        source = json.loads((ROOT / render.E633_RESULTS).read_text("utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with mock.patch.object(
                render.e633, "render", return_value=render.e633.render()
            ):
                with self.assertRaises(FileNotFoundError):
                    render.render(root)
                target = root / render.E633_RESULTS
                target.parent.mkdir(parents=True)
                target.write_text(json.dumps(source | {"mlflow_run_id": "<run_id>"}))
                with self.assertRaisesRegex(ValueError, "pending"):
                    render.render(root)


if __name__ == "__main__":
    unittest.main()
