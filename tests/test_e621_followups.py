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
            job["metadata"]["name"], "mammaprint-e634-h1-tissue-panther-20261211-r2"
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
            job["metadata"]["name"], "mammaprint-e632-h1-v2-panther-c24-fcos-20261211-r2"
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
            job["metadata"]["name"], "mammaprint-e633-h1-panther-xopat-maps-20261212-r3"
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

    def test_verify_cm5_selection_manifest_checks_file_sha_and_canonical_digest(self) -> None:
        import hashlib

        from scripts.ml.run_e633_h1_panther_xopat_maps import (
            verify_cm5_selection_manifest,
        )

        body = {
            "level": 1,
            "slides": [
                {
                    "slide_id": "S1",
                    "split": "train",
                    "level": 1,
                    "tile_extent_x": 224,
                    "tile_extent_y": 224,
                    "path": "/mnt/data/MOU/breast/mammaprint/S1.mrxs",
                }
            ],
        }
        body_digest = hashlib.sha256(
            json.dumps(body, sort_keys=True, allow_nan=False).encode("utf-8")
        ).hexdigest()
        manifest = {**body, "digest": body_digest}
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "manifest.json"
            raw = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
            mpath.write_bytes(raw)
            file_sha = hashlib.sha256(raw).hexdigest()
            self.assertNotEqual(file_sha, body_digest)
            geom = verify_cm5_selection_manifest(
                mpath,
                {"S1"},
                expected_file_sha256=file_sha,
                expected_digest=body_digest,
            )
            self.assertEqual(geom["S1"]["extent"], 224)
            with self.assertRaises(ValueError):
                verify_cm5_selection_manifest(
                    mpath,
                    {"S1"},
                    expected_file_sha256="0" * 64,
                    expected_digest=body_digest,
                )
            with self.assertRaises(ValueError):
                verify_cm5_selection_manifest(
                    mpath,
                    {"S1"},
                    expected_file_sha256=file_sha,
                    expected_digest="0" * 64,
                )


class EndToEndSyntheticRunTest(unittest.TestCase):
    """Exercise run() end-to-end for E632, E633, and E634 on real parquet/CSV files."""

    def _build_fixture(self, tmp: Path, width_h1: int = 8, width_v2: int = 12):
        import csv
        import hashlib
        from contextlib import contextmanager

        import pyarrow as pa
        import pyarrow.parquet as pq

        from scripts.ml.pool_magnification_masks import Archive

        rng = np.random.default_rng(1234)
        # 20 train (4 per fold across 5 folds, balanced HR/LR) + 6 val (3 HR, 3 LR)
        slides = []
        for i in range(20):
            fold = (i % 5) + 1
            val = -0.4 - 0.05 * (i % 3) if i % 2 == 0 else 0.4 + 0.05 * (i % 3)
            slides.append((f"S_TR_{i:02d}", "train", f"R_TR_{i:02d}", fold, val))
        for i in range(6):
            val = -0.45 if i % 2 == 0 else 0.45
            slides.append((f"S_VA_{i:02d}", "val", f"R_VA_{i:02d}", 0, val))

        roster_path = tmp / "roster.csv"
        with roster_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["slide_id", "split", "record_num", "fold"])
            for sid, sp, rec, fold, _ in slides:
                w.writerow([sid, sp, rec, fold])

        mapping_path = tmp / "data_mapping.csv"
        with mapping_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["path", "split", "record_num", "mammaprint_index"])
            for sid, sp, rec, _, y in slides:
                w.writerow([f"/mnt/data/{sid}.mrxs", sp, rec, f"{y:.6f}"])

        def sha(p: Path) -> str:
            return hashlib.sha256(p.read_bytes()).hexdigest()

        def make_bags(tag: str, width: int) -> tuple[dict, dict, dict]:
            d = tmp / f"bags_{tag}"
            d.mkdir(parents=True, exist_ok=True)
            archives = {}
            receipts = {}
            uris = {}
            for sp in ("train", "val"):
                uri = f"mlflow-artifacts:/3/{'a' * 32}/artifacts/{tag}/embeddings_{sp}"
                uris[sp] = uri
                files = {}
                for sid, s_sp, _, _, y in slides:
                    if s_sp != sp:
                        continue
                    n_tiles = 12
                    vecs = (
                        rng.normal(loc=0.5 if y >= 0 else -0.5, scale=0.8, size=(n_tiles, width))
                        .astype(np.float32)
                    )
                    xs = np.arange(n_tiles, dtype=np.int64) * 224
                    ys = np.zeros(n_tiles, dtype=np.int64)
                    table = pa.table(
                        {
                            "x": pa.array(xs, type=pa.int64()),
                            "y": pa.array(ys, type=pa.int64()),
                            "embedding": pa.FixedSizeListArray.from_arrays(
                                pa.array(vecs.ravel(), type=pa.float32()), width
                            ),
                        }
                    )
                    pq_path = d / f"{sid}.parquet"
                    pq.write_table(table, pq_path)
                    files[sid] = {"name": str(pq_path), "bytes": pq_path.stat().st_size}
                archives[sp] = Archive(uri, d.as_posix(), files)
                receipts[sp] = {
                    "uri": uri,
                    "members": len(files),
                    "listed_bytes": sum(f["bytes"] for f in files.values()),
                    "inventory_sha256": f"inv_{tag}_{sp}",
                }
            return archives, receipts, {"uris": uris, "inventory": receipts}

        @contextmanager
        def fake_staged(uri, directory, name, size, scratch):
            yield Path(name)

        return (
            {
                "reference_roster": {"path": str(roster_path), "sha256": sha(roster_path)},
                "data_mapping": {"path": str(mapping_path), "sha256": sha(mapping_path)},
            },
            make_bags,
            fake_staged,
        )

    def test_e632_and_e634_run_end_to_end(self) -> None:
        from unittest import mock

        from scripts.ml import panther_core
        from scripts.ml import run_e632_h1_v2_panther_c24_fcos as r632
        from scripts.ml import run_e634_h1_tissue_panther as r634

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            base_cfg, make_bags, fake_staged = self._build_fixture(tmp)
            h1_arc, h1_rec, h1_spec = make_bags("h1", 8)
            v2_arc, v2_rec, v2_spec = make_bags("v2", 12)
            tis_arc, tis_rec, tis_spec = make_bags("tis", 8)

            def fake_open(spec, roster):
                u = spec["uris"]["train"]
                if "/h1/" in u:
                    return h1_arc, h1_rec
                if "/v2/" in u:
                    return v2_arc, v2_rec
                return tis_arc, tis_rec

            # Run E634 end-to-end with small synthetic dimensions & C=3
            cfg634 = {
                **base_cfg,
                "cm5_archive": h1_spec,
                "tissue_archive": tis_spec,
                "baseline": {
                    "grouped_oof_1428": {"auroc": 0.0, "index_mae": 0.0},
                    "validation_304": {"auroc": 0.0, "index_mae": 0.0},
                },
            }
            with (
                mock.patch.object(panther_core, "ROSTER_SHA256", base_cfg["reference_roster"]["sha256"]),
                mock.patch.object(panther_core, "SPLIT_COUNTS", {"train": 20, "val": 6}),
                mock.patch.object(r634, "WIDTH", 8),
                mock.patch.object(r634, "PROTO_C", 3),
                mock.patch.object(r634, "PCA_DIM", 4),
                mock.patch.object(r634, "TOL", 10.0),
                mock.patch.object(r634, "open_archives", side_effect=fake_open),
                mock.patch.object(r634, "_staged_file", side_effect=fake_staged),
            ):
                res634 = r634.run(cfg634, tmp / "scratch634")
            self.assertEqual(res634["experiment"], "E634")
            self.assertIn("tissue_panther_c24_concat_mean", res634["cohorts"]["grouped_oof_1428"]["arm_metrics"])

            # Run E632 end-to-end with small synthetic dimensions & C=3
            cfg632 = {
                **base_cfg,
                "h1_archive": h1_spec,
                "v2_archive": v2_spec,
                "fcos": {},
                "baseline": {
                    "grouped_oof_1428": {"auroc": 0.0, "index_mae": 0.0},
                    "validation_304": {"auroc": 0.0, "index_mae": 0.0},
                },
            }
            with (
                mock.patch.object(panther_core, "ROSTER_SHA256", base_cfg["reference_roster"]["sha256"]),
                mock.patch.object(panther_core, "SPLIT_COUNTS", {"train": 20, "val": 6}),
                mock.patch.object(r632, "H1_WIDTH", 8),
                mock.patch.object(r632, "V2_WIDTH", 12),
                mock.patch.object(r632, "PROTO_C", 3),
                mock.patch.object(r632, "PCA_DIM", 4),
                mock.patch.object(r632, "TOL", 10.0),
                mock.patch.object(r632, "open_archives", side_effect=fake_open),
                mock.patch.object(r632, "_staged_file", side_effect=fake_staged),
                mock.patch.object(
                    r632,
                    "fetch_fcos_densities",
                    return_value=(np.linspace(1.0, 5.0, 20), np.linspace(1.0, 3.0, 6)),
                ),
            ):
                res632 = r632.run(cfg632, tmp / "scratch632")
            self.assertEqual(res632["experiment"], "E632")
            self.assertIn("h1_panther_c24_multiseed3_plus_fcos", res632["cohorts"]["grouped_oof_1428"]["arm_metrics"])

    def test_e633_run_end_to_end(self) -> None:
        from unittest import mock

        from scripts.ml import panther_core
        from scripts.ml import run_e633_h1_panther_xopat_maps as r633

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            base_cfg, make_bags, fake_staged = self._build_fixture(tmp)
            h1_arc, h1_rec, h1_spec = make_bags("h1", 8)

            fake_geom = SlideGeometry(
                width=4096,
                height=512,
                level0_width=8192,
                level0_height=1024,
                downsample=2.0,
                mpp_x=0.485,
                mpp_y=0.485,
                level=1,
            )

            from types import SimpleNamespace

            class _FakeRun:
                info = SimpleNamespace(run_id="f" * 32)

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            fake_mlflow = mock.MagicMock()
            fake_mlflow.start_run.return_value = _FakeRun()

            cfg633 = {
                **base_cfg,
                "archive": h1_spec,
                "baseline": {"grouped_oof_1428": {"auroc": 0.0, "index_mae": 0.0}},
                "mlflow_experiment_id": "3",
                "xopat_url": "https://xopat.rationai.cloud.trusted.e-infra.cz",
            }
            with (
                mock.patch.dict("sys.modules", {"mlflow": fake_mlflow}),
                mock.patch.object(panther_core, "ROSTER_SHA256", base_cfg["reference_roster"]["sha256"]),
                mock.patch.object(panther_core, "SPLIT_COUNTS", {"train": 20, "val": 6}),
                mock.patch.object(r633, "WIDTH", 8),
                mock.patch.object(r633, "PROTO_C", 4),
                mock.patch.object(r633, "PCA_DIM", 4),
                mock.patch.object(r633, "GALLERY_PER_GROUP", 1),
                mock.patch.object(r633, "TOP_PROTOS_PER_SIGN", 2),
                mock.patch.object(r633, "TOL", 10.0),
                mock.patch.object(r633, "open_archives", return_value=(h1_arc, h1_rec)),
                mock.patch.object(r633, "_staged_file", side_effect=fake_staged),
                mock.patch.object(
                    r633,
                    "_load_verified_cm5_geometry",
                    side_effect=lambda work, slides: {
                        s: {"path": f"/mnt/data/MOU/breast/mammaprint/{s}.mrxs", "level": 1, "extent": 224}
                        for s in slides
                    },
                ),
                mock.patch.object(r633.SlideGeometry, "from_wsi", return_value=fake_geom),
            ):
                summary = r633.run(cfg633, tmp / "scratch633", tmp / "out633")
            self.assertEqual(summary["experiment"], "E633")
            self.assertGreaterEqual(summary["gallery_slides"], 2)
            self.assertTrue((tmp / "out633" / "panther_c24_xopat_report.html").is_file())
            self.assertTrue((tmp / "out633" / "prototype-attribution-summary.json").is_file())
            self.assertEqual(
                (tmp / "scratch633" / "e633.stage").read_text(encoding="utf-8"), "done"
            )
            fake_mlflow.set_tracking_uri.assert_called_once()

    def test_e636_helpers_manifest_and_run_end_to_end(self) -> None:
        from unittest import mock

        import pyarrow as pa
        import pyarrow.parquet as pq

        from scripts.ml import panther_core
        from scripts.ml import render_e636_h1_panther_multiscale_epi_fcos_job as ren636
        from scripts.ml import run_e628_h1_panther_epithelial_fcos as r628
        from scripts.ml import run_e636_h1_panther_multiscale_epi_fcos as r636

        # 1. Manifest compliance
        job = ren636.render()
        self.assertEqual(
            job["metadata"]["name"],
            "mammaprint-e636-h1-panther-multiscale-epi-fcos-20261212",
        )
        _assert_policy_compliant_job(self, job)

        # 2. Energy-balanced multi-scale Gram scale invariance
        rng = np.random.default_rng(77)
        a = rng.normal(size=(10, 6))
        b = rng.normal(size=(10, 6))
        ga, gb = a @ a.T, b @ b.T
        fit = np.arange(7)
        g1 = r636.average_energy_balanced_grams([ga, gb], fit)
        g2 = r636.average_energy_balanced_grams([ga, 9.0 * gb], fit)
        # Scale invariance up to mean-energy rescaling factor
        ratio = np.trace(g2[np.ix_(fit, fit)]) / np.trace(g1[np.ix_(fit, fit)])
        np.testing.assert_allclose(g2, g1 * ratio, rtol=1e-10, atol=1e-10)

        # 3. Exact recovery of linear & interaction OLS
        h1 = rng.normal(size=40)
        z = rng.uniform(0.0, 2.0, size=40)
        y_int = 0.1 + 0.8 * h1 - 0.15 * z - 0.25 * (h1 * z)
        beta_int = r636.fit_ols_fcos_interaction(h1, z, y_int)
        np.testing.assert_allclose(
            r636.apply_ols_fcos_interaction(beta_int, h1, z), y_int, atol=1e-10
        )

        # 4. Full end-to-end synthetic run()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            base_cfg, _, _ = self._build_fixture(tmp)

            # Build parent bags with x, y, embedding, residual_overlap, epithelium_overlap
            class _FakeParentArchive:
                def __init__(self, tables: dict[str, pa.Table]):
                    self._tables = tables

                def table(self, slide: str, scratch: Path, columns: list[str]) -> pa.Table:
                    return self._tables[slide].select(columns)

            tables_by_split: dict[str, dict[str, pa.Table]] = {"train": {}, "val": {}}
            for i in range(20):
                sid = f"S_TR_{i:02d}"
                emb = rng.normal(loc=-0.3 if i % 2 == 0 else 0.3, scale=0.8, size=(16, 8)).astype(np.float32)
                xs = (np.arange(16, dtype=np.int64) * 224)
                ys = np.zeros(16, dtype=np.int64)
                tables_by_split["train"][sid] = pa.table(
                    {
                        "x": pa.array(xs, type=pa.int64()),
                        "y": pa.array(ys, type=pa.int64()),
                        "embedding": pa.FixedSizeListArray.from_arrays(pa.array(emb.ravel(), type=pa.float32()), 8),
                        "residual_overlap": pa.array(np.full(16, 0.95, dtype=np.float64)),
                        "epithelium_overlap": pa.array(rng.uniform(0.0, 1.0, size=16).astype(np.float64)),
                    }
                )
            for i in range(6):
                sid = f"S_VA_{i:02d}"
                emb = rng.normal(loc=-0.3 if i % 2 == 0 else 0.3, scale=0.8, size=(16, 8)).astype(np.float32)
                xs = (np.arange(16, dtype=np.int64) * 224)
                ys = np.zeros(16, dtype=np.int64)
                tables_by_split["val"][sid] = pa.table(
                    {
                        "x": pa.array(xs, type=pa.int64()),
                        "y": pa.array(ys, type=pa.int64()),
                        "embedding": pa.FixedSizeListArray.from_arrays(pa.array(emb.ravel(), type=pa.float32()), 8),
                        "residual_overlap": pa.array(np.full(16, 0.95, dtype=np.float64)),
                        "epithelium_overlap": pa.array(rng.uniform(0.0, 1.0, size=16).astype(np.float64)),
                    }
                )
            fake_archives = {sp: _FakeParentArchive(tbls) for sp, tbls in tables_by_split.items()}
            fake_receipts = {
                "train": {
                    "uri": "mlflow-artifacts:/3/" + "a" * 32 + "/artifacts/embeddings/train",
                    "inventory_sha256": "inv_tr",
                },
                "val": {
                    "uri": "mlflow-artifacts:/3/" + "b" * 32 + "/artifacts/embeddings/val",
                    "inventory_sha256": "inv_va",
                },
            }
            cfg636 = {
                **base_cfg,
                "archive": {
                    "uris": {"train": fake_receipts["train"]["uri"], "val": fake_receipts["val"]["uri"]},
                    "inventory": fake_receipts,
                },
                "fcos": {},
                "verify_parent_counts": False,
                "witness": {
                    "e563": {
                        "grouped_oof_1428": {"arm_metrics": {"h1_residual90": {"auroc": 0.0, "index_mae": 0.0}}},
                        "validation_304": {"arm_metrics": {"h1_residual90": {"auroc": 0.0, "index_mae": 0.0}}},
                    },
                    "e565": {
                        "grouped_oof_1428": {"arm_metrics": {"epithelial_weighted": {"auroc": 0.0, "index_mae": 0.0}}},
                        "validation_304": {"arm_metrics": {"epithelial_weighted": {"auroc": 0.0, "index_mae": 0.0}}},
                    },
                },
            }
            _ = pq  # keep import symmetry
            with (
                mock.patch.object(panther_core, "ROSTER_SHA256", base_cfg["reference_roster"]["sha256"]),
                mock.patch.object(panther_core, "SPLIT_COUNTS", {"train": 20, "val": 6}),
                mock.patch.object(r628, "WIDTH", 8),
                mock.patch.object(r636, "WIDTH", 8),
                mock.patch.object(r636, "SCALES", (2, 3, 4)),
                mock.patch.object(r636, "PCA_DIM", 4),
                mock.patch.object(r636, "TOL", 10.0),
                mock.patch.object(r636, "open_archives", return_value=(fake_archives, fake_receipts)),
                mock.patch.object(
                    r636,
                    "fetch_fcos_densities",
                    return_value=(np.linspace(0.5, 4.0, 20), np.linspace(0.5, 3.0, 6)),
                ),
            ):
                res636 = r636.run(cfg636, tmp / "scratch636")
            self.assertEqual(res636["experiment"], "E636")
            self.assertEqual(
                (tmp / "scratch636" / "e636.stage").read_text(encoding="utf-8"), "done"
            )
            oof_arms = res636["cohorts"]["grouped_oof_1428"]["arm_metrics"]
            for arm in (
                "panther_c24_epi",
                "panther_c24_epi_plus_fcos_lin",
                "panther_c24_epi_plus_fcos_inter",
                "panther_ms_c16_24_32_epi_plus_fcos_lin",
                "panther_ms_c16_24_32_epi_plus_fcos_inter",
            ):
                self.assertIn(arm, oof_arms)

    def test_e637_kernels_manifest_and_run_end_to_end(self) -> None:
        from unittest import mock

        from scripts.ml import (
            panther_core,
        )
        from scripts.ml import (
            render_e637_h1_panther_geometry_kernels_job as ren637,
        )
        from scripts.ml import (
            run_e637_h1_panther_geometry_kernels as r637,
        )

        # Kernel helper invariants: L2 normalization, cosine scale invariance, RBF & poly2 PSD,
        # centered-variance blending, and scaled block kernel addition.
        rng = np.random.default_rng(637)
        x = rng.normal(size=(12, 6))
        x_norm = r637.l2_normalize_rows(x)
        np.testing.assert_allclose(np.linalg.norm(x_norm, axis=1), 1.0, atol=1e-6)
        g = x @ x.T
        k_cos = r637.cosine_kernel(g)
        np.testing.assert_allclose(np.diag(k_cos), 1.0, atol=1e-12)
        np.testing.assert_allclose(k_cos, r637.cosine_kernel(17.5 * g), atol=1e-12)
        fit_idx = np.arange(8)
        k_rbf, sigma2 = r637.rbf_kernel_median_heuristic(g, fit_idx)
        self.assertGreater(sigma2, 0.0)
        np.testing.assert_allclose(np.diag(k_rbf), 1.0, atol=1e-12)
        self.assertGreaterEqual(float(np.linalg.eigvalsh(k_rbf).min()), -1e-10)
        k_poly2 = r637.poly2_kernel(k_cos)
        self.assertGreaterEqual(float(np.linalg.eigvalsh(k_poly2).min()), -1e-10)
        k_blend = r637.blend_centered_kernels(g, 99.0 * k_rbf, fit_idx, weight_b=0.5)
        k_blend2 = r637.blend_centered_kernels(0.03 * g, k_rbf, fit_idx, weight_b=0.5)
        np.testing.assert_allclose(k_blend, k_blend2, atol=1e-12)
        k_add = r637.add_scaled_block_kernel(g, g, 42.0 * k_rbf, fit_idx, ratio=0.25)
        k_add2 = r637.add_scaled_block_kernel(g, g, k_rbf, fit_idx, ratio=0.25)
        np.testing.assert_allclose(k_add, k_add2, atol=1e-12)

        # Rendered manifest complies with AGENTS.md Job policy.
        job = ren637.render()
        _assert_policy_compliant_job(self, job)
        self.assertEqual(job["metadata"]["name"], ren637.JOB)

        # Synthetic end-to-end run() exercises Pass 1, Pass 2 memmaps, all 22 arms,
        # FCOS inner-OOF stacking, paired contrasts, and memmap cleanup.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            base_cfg, make_bags, fake_staged = self._build_fixture(tmp)
            h1_arc, h1_inv, h1_spec = make_bags("h1_e637", 8)
            cfg637 = {
                **base_cfg,
                "archive": h1_spec,
                "fcos": {},
                "witness": {
                    "e563": {
                        "grouped_oof_1428": {
                            "arm_metrics": {
                                "h1_residual90": {"auroc": 0.0, "index_mae": 0.0}
                            }
                        },
                        "validation_304": {
                            "arm_metrics": {
                                "h1_residual90": {"auroc": 0.0, "index_mae": 0.0}
                            }
                        },
                    }
                },
            }
            scratch637 = tmp / "scratch637"
            with (
                mock.patch.object(
                    panther_core, "ROSTER_SHA256", base_cfg["reference_roster"]["sha256"]
                ),
                mock.patch.object(panther_core, "SPLIT_COUNTS", {"train": 20, "val": 6}),
                mock.patch.object(r637, "WIDTH", 8),
                mock.patch.object(r637, "PROTO_C", 3),
                mock.patch.object(r637, "PCA_DIM", 4),
                mock.patch.object(r637, "TOL", 10.0),
                mock.patch.object(r637, "_staged_file", fake_staged),
                mock.patch.object(
                    r637, "open_archives", return_value=(h1_arc, h1_inv)
                ),
                mock.patch.object(
                    r637,
                    "fetch_fcos_densities",
                    return_value=(np.linspace(0.5, 4.0, 20), np.linspace(0.5, 3.0, 6)),
                ),
            ):
                res637 = r637.run(cfg637, scratch637, threads=1)
            self.assertEqual(res637["experiment"], "E637")
            self.assertEqual(
                (scratch637 / "e637.stage").read_text(encoding="utf-8"), "done"
            )
            self.assertFalse((scratch637 / "e637_blocks").exists())
            oof_arms = res637["cohorts"]["grouped_oof_1428"]["arm_metrics"]
            for arm in (
                "eucl_uniform",
                "sph_uniform",
                "eucl_panther_c24",
                "sph_panther_c24",
                "sph_panther_c24_random_control",
                "eucl_plus_sph_panther_c24",
                "eucl_panther_c24_sd_25",
                "eucl_panther_c24_sd_eq",
                "eucl_panther_c24_cos",
                "eucl_panther_c24_rbf",
                "eucl_panther_c24_lin_plus_rbf",
                "eucl_panther_c24_poly2",
                "eucl_panther_c24_plus_fcos",
                "eucl_panther_c24_lin_plus_rbf_plus_fcos",
                "eucl_panther_c24_poly2_plus_fcos",
            ):
                self.assertIn(arm, oof_arms)


if __name__ == "__main__":
    unittest.main()
