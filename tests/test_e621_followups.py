"""Unit tests for the E621 follow-up experiments (E632, E633, E634)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import tifffile

from ml.explainability.tile_removal_viewer import SlideGeometry
from scripts.ml import (
    render_e632_h1_v2_panther_c24_fcos_job,
    render_e633_h1_panther_xopat_maps_job,
    render_e634_h1_tissue_panther_job,
)
from scripts.ml.e595_ridge_core import dual_predictions
from scripts.ml.panther_core import fit_prototype_models, panther_blocks
from scripts.ml.run_e632_h1_v2_panther_c24_fcos import (
    average_prototype_grams,
    combine_energy_balanced_grams,
)
from scripts.ml.run_e633_h1_panther_xopat_maps import (
    build_panther_xopat_url,
    decompose_slide_contributions,
    normalize_signed_channel,
    recover_primal_panther_head,
    render_gallery_html,
    select_gallery_slides,
    tile_prototype_attributions,
    write_value_overlay,
)
from scripts.ml.run_e634_h1_tissue_panther import score_gram_sum


def _assert_policy_compliant_job(tc: unittest.TestCase, job: dict) -> None:
    """Assert AGENTS.md cluster-Job constraints (no ephemeral-storage/sizeLimit/deadline)."""
    spec = job["spec"]
    tc.assertNotIn("activeDeadlineSeconds", spec)
    pod = spec["template"]["spec"]
    tc.assertNotIn("activeDeadlineSeconds", pod)
    for vol in pod.get("volumes", []):
        if "emptyDir" in vol:
            tc.assertNotIn("sizeLimit", vol["emptyDir"])
    for container in pod["containers"]:
        resources = container.get("resources", {})
        for section in ("requests", "limits"):
            tc.assertNotIn("ephemeral-storage", resources.get(section, {}))


class E634TissuePantherTest(unittest.TestCase):
    def test_score_gram_sum_matches_concatenated_dual_ridge(self) -> None:
        rng = np.random.default_rng(7)
        x1 = rng.normal(size=(24, 16))
        x2 = rng.normal(size=(24, 32))
        x3 = rng.normal(size=(24, 12))
        y = rng.normal(size=24)
        fit_idx = np.arange(0, 18)
        held_idx = np.arange(18, 24)

        full = np.concatenate([x1, x2, x3], axis=1)
        expected = dual_predictions(
            full @ full.T, y, fit_idx, held_idx, np.array([1.0])
        )[0][:, 0]
        got = score_gram_sum((x1 @ x1.T, x2 @ x2.T, x3 @ x3.T), y, fit_idx, held_idx)
        np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-12)

    def test_e634_manifest_renders_and_complies_with_policy(self) -> None:
        job = render_e634_h1_tissue_panther_job.render()
        self.assertEqual(
            job["metadata"]["name"], "mammaprint-e634-h1-tissue-panther-20261211"
        )
        _assert_policy_compliant_job(self, job)
        ann = job["metadata"]["annotations"]
        self.assertIn("mammaprint.rationai.org/card-sha256-h1-tissue-residual90", ann)


class E632MultiSeedV2FcosTest(unittest.TestCase):
    def test_energy_balanced_gram_is_scale_invariant(self) -> None:
        rng = np.random.default_rng(11)
        xa = rng.normal(size=(20, 12))
        xb = rng.normal(size=(20, 20))
        fit_idx = np.arange(0, 14)

        ga = xa @ xa.T
        gb = xb @ xb.T
        comb1 = combine_energy_balanced_grams(ga, gb, fit_idx, weight_a=0.75)
        comb2 = combine_energy_balanced_grams(ga, 100.0 * gb, fit_idx, weight_a=0.75)
        np.testing.assert_allclose(comb1, comb2, rtol=1e-12, atol=1e-12)

    def test_average_prototype_grams(self) -> None:
        g1 = np.eye(4) * 2.0
        g2 = np.eye(4) * 4.0
        g3 = np.eye(4) * 6.0
        np.testing.assert_allclose(average_prototype_grams([g1, g2, g3]), np.eye(4) * 4.0)

    def test_e632_manifest_renders_and_complies_with_policy(self) -> None:
        job = render_e632_h1_v2_panther_c24_fcos_job.render()
        self.assertEqual(
            job["metadata"]["name"], "mammaprint-e632-h1-v2-panther-c24-fcos-20261211"
        )
        _assert_policy_compliant_job(self, job)
        ann = job["metadata"]["annotations"]
        self.assertIn("mammaprint.rationai.org/card-sha256-v2-residual90", ann)
        self.assertIn("mammaprint.rationai.org/fcos-lock-sha256", ann)


class E633PantherXopatMapsTest(unittest.TestCase):
    def test_primal_decomposition_and_tile_shift_identity(self) -> None:
        rng = np.random.default_rng(42)
        n_slides, n_tiles, width, c = 20, 40, 16, 4
        bags = [
            rng.normal(loc=0.5 if i % 2 else -0.5, scale=1.0, size=(n_tiles, width)).astype(
                np.float32
            )
            for i in range(n_slides)
        ]
        all_tiles = np.concatenate(bags[:14], axis=0)
        model = fit_prototype_models(all_tiles, (c,), pca_dim=8, seed=123)[c]

        means = np.stack([b.mean(axis=0) for b in bags], axis=0)
        pis = np.empty((n_slides, c), dtype=np.float32)
        shifts = np.empty((n_slides, c, width), dtype=np.float32)
        for i, bag in enumerate(bags):
            blk = panther_blocks(bag, model, include_sd=False)
            pis[i] = blk["pi"]
            shifts[i] = blk["shift"].reshape(c, width)

        target = rng.normal(size=n_slides)
        fit_idx = np.arange(0, 14)
        held_idx = np.arange(14, 20)

        head, dual_pred = recover_primal_panther_head(
            means, pis, shifts, target, fit_idx, held_idx
        )
        mean_c, proto_c = decompose_slide_contributions(
            head, means[held_idx], pis[held_idx], shifts[held_idx]
        )
        np.testing.assert_allclose(
            head.intercept + mean_c + proto_c.sum(axis=1),
            dual_pred,
            rtol=0.0,
            atol=1e-10,
        )

        # Verify exact tile-level shift sum identity on held-out slide 14.
        resp, tile_contrib = tile_prototype_attributions(bags[14], model, head)
        self.assertEqual(resp.shape, (n_tiles, c))
        expected_shift_dot = float(
            np.einsum("cd,cd->", shifts[14].astype(np.float64), head.w_shift)
        )
        self.assertAlmostEqual(float(tile_contrib.sum()), expected_shift_dot, places=6)

    def test_per_slide_normalization_is_scale_invariant(self) -> None:
        v = np.array([0.0, 0.01, 0.02, 0.05, 0.10], dtype=np.float64)
        u1 = normalize_signed_channel(v)
        u2 = normalize_signed_channel(v * 1e-4)
        np.testing.assert_array_equal(u1, u2)
        self.assertEqual(int(u1.max()), 255)
        self.assertEqual(int(u1[0]), 0)

    def test_write_value_overlay_and_xopat_url_and_html(self) -> None:
        geom = SlideGeometry(
            width=600,
            height=512,
            level0_width=1200,
            level0_height=1024,
            downsample=2.0,
            mpp_x=0.485,
            mpp_y=0.485,
            level=1,
        )
        rects = np.array([[0, 0, 224, 224], [224, 224, 448, 448]], dtype=np.int64)
        vals = np.array([120, 255], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "test_proto.ome.tif"
            write_value_overlay(out, rects, vals, geom)
            with tifffile.TiffFile(out) as tif:
                arr = tif.asarray()
                self.assertEqual(arr.shape, (512, 600))
                self.assertEqual(arr.dtype, np.uint8)
                self.assertEqual(int(arr[10, 10]), 120)
                self.assertEqual(int(arr[300, 300]), 255)
                self.assertEqual(int(arr[10, 400]), 0)
                self.assertGreaterEqual(len(tif.series[0].levels), 2)

        url = build_panther_xopat_url(
            "https://xopat.rationai.cloud.trusted.e-infra.cz",
            "/mnt/data/MOU/breast/mammaprint/slide_a.mrxs",
            "3",
            "0" * 32,
            [
                {
                    "key": "panther_hr_shift",
                    "name": "PANTHER High-Risk Shift",
                    "relpath": "overlays/S01/panther_hr_shift.ome.tif",
                    "color": "#e63946",
                    "opacity": 0.55,
                    "visible": True,
                }
            ],
        )
        self.assertTrue(url.startswith("https://xopat.rationai.cloud.trusted.e-infra.cz/v3/#"))
        payload = json.loads(unquote(url.split("#", 1)[1]))
        self.assertEqual(payload["data"][0]["dataID"], "data/MOU/breast/mammaprint/slide_a.mrxs")
        self.assertIn("secure_mlflow/3/" + "0" * 32 + "/artifacts/panther_c24_xopat/overlays/S01/panther_hr_shift.ome.tif", payload["data"][1]["dataID"])

        gallery = select_gallery_slides(
            np.array(["s1", "s2", "s3", "s4"]),
            np.array(["f1", "f1", "f2", "f3"]),
            np.array([-0.5, -0.4, 0.6, -0.3]),
            np.array([0.2, 0.1, 0.5, -0.4]),
            np.array([-0.2, -0.3, 0.7, -0.5]),
            per_group=1,
        )
        # s1 and s2 share family f1; only one per family allowed; rescued s1 chosen first.
        self.assertEqual(gallery[0]["slide_id"], "s1")
        self.assertEqual(gallery[0]["group"], "e621_sign_rescued")
        self.assertEqual(len({g["slide_id"] for g in gallery}), len(gallery))

        html_doc = render_gallery_html(
            [
                {
                    "prototype": 0,
                    "mean_pi": 0.1,
                    "mean_contrib": -0.02,
                    "sd_contrib": 0.05,
                    "hr_minus_lr_contrib": -0.08,
                    "direction": "high_risk",
                }
            ],
            [
                {
                    "code": "S01",
                    "group": "e621_sign_rescued",
                    "assay_index": -0.5,
                    "e563_oof": 0.2,
                    "e621_oof": -0.2,
                    "top_prototypes": "P00 (-0.080, pi=0.10)",
                    "xopat_url": url,
                }
            ],
            "0" * 32,
            "3",
        )
        self.assertIn("Open in xOpat", html_doc)
        self.assertIn("P00", html_doc)

    def test_e633_manifest_renders_and_complies_with_policy(self) -> None:
        job = render_e633_h1_panther_xopat_maps_job.render()
        self.assertEqual(
            job["metadata"]["name"], "mammaprint-e633-h1-panther-xopat-maps-20261211"
        )
        _assert_policy_compliant_job(self, job)
        mounts = {
            m["mountPath"]: m
            for m in job["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
        }
        self.assertTrue(mounts["/mnt/data/MOU/breast/mammaprint"]["readOnly"])
        self.assertTrue(
            mounts["/mnt/projects/quality_control/resampled_mammaprint"]["readOnly"]
        )


if __name__ == "__main__":
    unittest.main()
