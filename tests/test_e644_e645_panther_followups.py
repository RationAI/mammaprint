"""Unit and synthetic end-to-end tests for E644 and E645 PANTHER follow-ups."""

from __future__ import annotations

import base64
import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa

from scripts.ml import (
    render_e644_h1_e597_opening_panther_fcos_job as r644,
)
from scripts.ml import (
    render_e645_h1_e636_directional_loss_job as r645,
)
from scripts.ml import (
    run_e628_h1_panther_epithelial_fcos as e628,
)
from scripts.ml import (
    run_e644_h1_e597_opening_panther_fcos as e644,
)
from scripts.ml import (
    run_e645_h1_e636_directional_loss as e645,
)
from scripts.ml.e595_ridge_core import dual_predictions
from scripts.ml.panther_core import DevCohort


def _assert_cpu_job_policy(test: unittest.TestCase, job: dict, name: str) -> bytes:
    test.assertEqual(job["metadata"]["name"], name)
    test.assertNotIn("activeDeadlineSeconds", job["spec"])
    pod = job["spec"]["template"]["spec"]
    test.assertNotIn("activeDeadlineSeconds", pod)
    test.assertEqual(pod["nodeSelector"], {"kubernetes.io/arch": "amd64"})
    for vol in pod["volumes"]:
        if "emptyDir" in vol:
            test.assertNotIn("sizeLimit", vol["emptyDir"])
    c = pod["containers"][0]
    test.assertTrue(c["securityContext"]["readOnlyRootFilesystem"])
    for block in (c["resources"]["requests"], c["resources"]["limits"]):
        test.assertEqual(block["cpu"], "4")
        test.assertEqual(block["memory"], "16Gi")
        test.assertNotIn("ephemeral-storage", block)
        test.assertNotIn("nvidia.com/gpu", block)
    env = {item["name"]: item.get("value") for item in c["env"]}
    payload = base64.b64decode(env["MAMMAPRINT_MASK_SCREEN_PAYLOAD"])
    test.assertLess(len(env["MAMMAPRINT_MASK_SCREEN_PAYLOAD"]), 120 * 1024)
    files = json.loads(gzip.decompress(payload).decode("utf-8"))
    cfg = json.loads(files["screen-config.json"])
    test.assertEqual(sorted(cfg["archive"]["uris"].keys()), ["train", "val"])
    return payload


def _make_synthetic_cohort(n_train: int = 36, n_val: int = 12):
    rng = np.random.default_rng(2026)
    n_total = n_train + n_val
    ids = np.array([f"S{i:03d}" for i in range(n_total)])
    splits = np.array(["train"] * n_train + ["val"] * n_val)
    records = np.array([f"R{i:03d}" for i in range(n_total)])
    folds = np.array([i % 3 for i in range(n_train)] + [-1] * n_val, dtype=np.int64)
    families = np.array([f"F{i:03d}" for i in range(n_total)])
    target = np.linspace(-0.7, 0.7, n_total)
    rng.shuffle(target)
    roster = {
        str(ids[i]): {
            "split": str(splits[i]),
            "record_id": str(records[i]),
            "fold": int(folds[i]),
            "family": str(families[i]),
            "target": float(target[i]),
        }
        for i in range(n_total)
    }
    cohort = DevCohort(
        ids=ids,
        splits=splits,
        records=records,
        folds=folds,
        families=families,
        target=target,
        roster=roster,
        train_idx=np.arange(n_train, dtype=np.int64),
        val_idx=np.arange(n_train, n_total, dtype=np.int64),
    )

    class _FakeArchive:
        def __init__(self, dim: int = 16):
            self.dim = dim

        def table(self, slide: str, _scratch: Path, _columns: list[str]) -> pa.Table:
            seed = int(slide[1:]) + 100
            r = np.random.default_rng(seed)
            # 18 tiles on even L1 grid (step = 2*224 = 448): 3x3 solid block + 9 isolated/border tiles
            cells = [(x, y) for x in range(3) for y in range(3)] + [
                (5, 0), (5, 1), (7, 0), (9, 0), (11, 0), (13, 0), (15, 0), (17, 0), (19, 0)
            ]
            xs = [c[0] * 448 for c in cells]
            ys = [c[1] * 448 for c in cells]
            n_tiles = len(xs)
            base = r.normal(0.0, 0.3, size=(n_tiles, self.dim)).astype(np.float32)
            base += float(roster[slide]["target"]) * 0.5
            return pa.table(
                {
                    "embedding": pa.array(base.tolist(), type=pa.list_(pa.float32(), self.dim)),
                    "residual_overlap": pa.array(np.ones(n_tiles, dtype=np.float64)),
                    "epithelium_overlap": pa.array(
                        r.uniform(0.1, 0.9, size=n_tiles).astype(np.float64)
                    ),
                    "x": pa.array(xs, type=pa.int64()),
                    "y": pa.array(ys, type=pa.int64()),
                }
            )

    archives = {"train": _FakeArchive(16), "val": _FakeArchive(16)}
    return cohort, archives


class E644Tests(unittest.TestCase):
    def test_binary_opening_and_masks(self) -> None:
        # 3x3 block at (0..2, 0..2) plus isolated point at (5, 5) and 1x2 bar at (5, 0..1)
        cm5_cells = np.array(
            [(x, y) for x in range(3) for y in range(3)] + [(5, 5), (5, 0), (5, 1)],
            dtype=np.int64,
        )
        grid = np.zeros((8, 8), dtype=bool)
        grid[cm5_cells[:, 1], cm5_cells[:, 0]] = True
        opened = e644.binary_opening_3x3(grid)
        expected = np.zeros((8, 8), dtype=bool)
        expected[0:3, 0:3] = True
        np.testing.assert_array_equal(opened, expected)

        origin = np.array([0, 0], dtype=np.int64)
        stride = np.array([224, 224], dtype=np.int64)
        bag_xy = cm5_cells * (2 * stride)
        keep, empty_fb = e644.opened_keep_mask(cm5_cells, bag_xy, origin, stride)
        self.assertFalse(empty_fb)
        self.assertEqual(int(keep.sum()), 9)
        self.assertTrue(keep[:9].all())
        self.assertFalse(keep[9:].any())

        # Empty fallback when no coordinates survive opening
        keep_fb, is_fb = e644.opened_keep_mask(cm5_cells[9:], bag_xy[9:], origin, stride)
        self.assertTrue(is_fb)
        self.assertTrue(keep_fb.all())

        # Count-matched random mask is deterministic and exact count
        r1 = e644.count_matched_random_mask("SLIDE_A", len(bag_xy), 3)
        r2 = e644.count_matched_random_mask("SLIDE_A", len(bag_xy), 3)
        self.assertEqual(int(r1.sum()), len(bag_xy) - 3)
        np.testing.assert_array_equal(r1, r2)
        self.assertTrue(e644.count_matched_random_mask("SLIDE_B", 5, 0).all())

    def test_manifest_policy(self) -> None:
        job = r644.render()
        _assert_cpu_job_policy(self, job, r644.JOB)

    def test_synthetic_end_to_end(self) -> None:
        cohort, archives = _make_synthetic_cohort()
        cm5_cells = np.array(
            [(x, y) for x in range(3) for y in range(3)]
            + [(5, 0), (5, 1), (7, 0), (9, 0), (11, 0), (13, 0), (15, 0), (17, 0), (19, 0)],
            dtype=np.int64,
        )
        entries = {
            str(s): {
                "grid_origin_x": 0,
                "grid_origin_y": 0,
                "stride_x": 224,
                "stride_y": 224,
            }
            for s in cohort.ids
        }
        cells_by_idx = [cm5_cells for _ in cohort.ids]
        cfg = {
            "archive": {"uris": {"train": "mlflow-artifacts:/x", "val": "mlflow-artifacts:/y"}, "inventory": {"ok": True}},
            "fcos": {},
            "selection": {"uri": "mlflow-artifacts:/sel", "tiler": "mlflow-artifacts:/tiler"},
            "verify_parent_counts": False,
            "witness": {
                "e563": {"grouped_oof_1428": {"arm_metrics": {"h1_residual90": {"auroc": 0.5, "index_mae": 0.5}}}, "validation_304": {"arm_metrics": {"h1_residual90": {"auroc": 0.5, "index_mae": 0.5}}}},
                "e565": {"grouped_oof_1428": {"arm_metrics": {"epithelial_weighted": {"auroc": 0.5, "index_mae": 0.5}}}, "validation_304": {"arm_metrics": {"epithelial_weighted": {"auroc": 0.5, "index_mae": 0.5}}}},
                "e597": {"grouped_oof_1428": {"arm_metrics": {"opened": {"auroc": 0.5, "index_mae": 0.5}}}, "validation_304": {"arm_metrics": {"opened": {"auroc": 0.5, "index_mae": 0.5}}}},
                "e636": {
                    "grouped_oof_1428": {"arm_metrics": {"panther_c24_epi_plus_fcos_inter": {"auroc": 0.5, "index_mae": 0.5}, "panther_ms_c16_24_32_epi_plus_fcos_inter": {"auroc": 0.5, "index_mae": 0.5}}},
                    "validation_304": {"arm_metrics": {"panther_c24_epi_plus_fcos_inter": {"auroc": 0.5, "index_mae": 0.5}, "panther_ms_c16_24_32_epi_plus_fcos_inter": {"auroc": 0.5, "index_mae": 0.5}}},
                },
            },
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(e628, "WIDTH", 16),
            patch.object(e644, "WIDTH", 16),
            patch.object(e644, "PCA_DIM", 4),
            patch.object(e644, "SCALES", (2, 3, 4)),
            patch.object(e644, "TOL", 10.0),
            patch.object(e644, "PANTHER_REPLAY_TOL", 10.0),
            patch.object(e644, "DRAWS", 50),
            patch.object(e644, "refuse_unpublished"),
            patch.object(e644, "load_dev_cohort", return_value=cohort),
            patch.object(e644, "fetch_fcos_densities", return_value=(np.linspace(0.1, 2.0, len(cohort.train_idx)), np.linspace(0.1, 2.0, len(cohort.val_idx)))),
            patch.object(e644, "open_archives", return_value=(archives, {"ok": True})),
            patch.object(
                e644,
                "load_selection_and_cm5_lattice",
                return_value=(entries, cells_by_idx, {"uri": "mlflow-artifacts:/tiler"}),
            ),
        ):
            result = e644.run(cfg, Path(tmp), threads=1)
        self.assertEqual(result["experiment"], "E644")
        self.assertEqual(result["test_inputs"], [])
        oof = result["cohorts"]["grouped_oof_1428"]
        self.assertIn("opened_c24_epi_plus_fcos_inter", oof["arm_metrics"])
        self.assertIn("opened_ms16_24_32_epi_plus_fcos_inter", oof["arm_metrics"])
        self.assertIn("rand_drop_c24_epi_plus_fcos_inter", oof["arm_metrics"])
        self.assertIn(
            "opened_c24_epi_plus_fcos_inter_minus_untrimmed_c24_epi_plus_fcos_inter",
            oof["contrasts"],
        )


class E645Tests(unittest.TestCase):
    def test_weighted_dual_matches_unweighted_and_primal(self) -> None:
        rng = np.random.default_rng(123)
        n, d = 40, 12
        x = rng.normal(size=(n, d))
        y = rng.normal(size=n)
        gram = x @ x.T
        fit_idx = np.arange(30, dtype=np.int64)
        held_idx = np.arange(30, 40, dtype=np.int64)

        # 1. Exact parity with unweighted dual_predictions when raw_weights == 1
        ones = np.ones(len(fit_idx), dtype=np.float64)
        p_unw = dual_predictions(gram, y, fit_idx, held_idx, (1.0,))[0][:, 0]
        p_w1 = e645.weighted_dual_predictions(gram, y, fit_idx, held_idx, ones, alpha=1.0)
        np.testing.assert_allclose(p_w1, p_unw, atol=1e-12, rtol=1e-12)

        # 2. Exact parity with explicit primal weighted ridge when weights != 1
        raw_w = e645.loss_weights(y[fit_idx], "dir20")
        p_dual = e645.weighted_dual_predictions(gram, y, fit_idx, held_idx, raw_w, alpha=1.0)

        p = raw_w / raw_w.sum()
        omega = p * len(fit_idx)
        x_fit, y_fit = x[fit_idx], y[fit_idx]
        x_mean = p @ x_fit
        y_mean = float(p @ y_fit)
        xc_fit = x_fit - x_mean
        variance = float(np.dot(p, np.sum(xc_fit * xc_fit, axis=1)))
        z_fit = xc_fit / np.sqrt(variance)
        z_held = (x[held_idx] - x_mean) / np.sqrt(variance)
        # Primal normal equations: (Z^T diag(omega) Z + alpha I) beta = Z^T diag(omega) (y - y_mean)
        lhs = (z_fit.T * omega) @ z_fit + 1.0 * np.eye(d)
        rhs = (z_fit.T * omega) @ (y_fit - y_mean)
        beta = np.linalg.solve(lhs, rhs)
        p_primal = z_held @ beta + y_mean
        np.testing.assert_allclose(p_dual, p_primal, atol=1e-11, rtol=1e-11)

    def test_loss_weights(self) -> None:
        y = np.array([-0.5, -0.30, -0.1, 0.0, 0.2, 0.30, 0.6])
        np.testing.assert_array_equal(e645.loss_weights(y, "ols"), np.ones(7))
        np.testing.assert_array_equal(e645.loss_weights(y, "dir20"), [2, 2, 1, 1, 1, 1, 1])
        np.testing.assert_array_equal(e645.loss_weights(y, "dir15"), [1.5, 1.5, 1, 1, 1, 1, 1])
        np.testing.assert_array_equal(e645.loss_weights(y, "sym20"), [2, 2, 1, 1, 1, 2, 2])

    def test_manifest_policy(self) -> None:
        job = r645.render()
        _assert_cpu_job_policy(self, job, r645.JOB)

    def test_synthetic_end_to_end(self) -> None:
        cohort, archives = _make_synthetic_cohort()
        cfg = {
            "archive": {"uris": {"train": "mlflow-artifacts:/x", "val": "mlflow-artifacts:/y"}, "inventory": {"ok": True}},
            "fcos": {},
            "verify_parent_counts": False,
            "witness": {
                "e563": {"grouped_oof_1428": {"arm_metrics": {"h1_residual90": {"auroc": 0.5, "index_mae": 0.5}}}, "validation_304": {"arm_metrics": {"h1_residual90": {"auroc": 0.5, "index_mae": 0.5}}}},
                "e565": {"grouped_oof_1428": {"arm_metrics": {"epithelial_weighted": {"auroc": 0.5, "index_mae": 0.5}}}, "validation_304": {"arm_metrics": {"epithelial_weighted": {"auroc": 0.5, "index_mae": 0.5}}}},
                "e636": {
                    "grouped_oof_1428": {"arm_metrics": {"panther_c24_epi_plus_fcos_inter": {"auroc": 0.5, "index_mae": 0.5}, "panther_ms_c16_24_32_epi_plus_fcos_inter": {"auroc": 0.5, "index_mae": 0.5}}},
                    "validation_304": {"arm_metrics": {"panther_c24_epi_plus_fcos_inter": {"auroc": 0.5, "index_mae": 0.5}, "panther_ms_c16_24_32_epi_plus_fcos_inter": {"auroc": 0.5, "index_mae": 0.5}}},
                },
            },
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(e628, "WIDTH", 16),
            patch.object(e645, "WIDTH", 16),
            patch.object(e645, "PCA_DIM", 4),
            patch.object(e645, "SCALES", (2, 3, 4)),
            patch.object(e645, "TOL", 10.0),
            patch.object(e645, "PANTHER_REPLAY_TOL", 10.0),
            patch.object(e645, "DRAWS", 50),
            patch.object(e645, "refuse_unpublished"),
            patch.object(e645, "load_dev_cohort", return_value=cohort),
            patch.object(e645, "fetch_fcos_densities", return_value=(np.linspace(0.1, 2.0, len(cohort.train_idx)), np.linspace(0.1, 2.0, len(cohort.val_idx)))),
            patch.object(e645, "open_archives", return_value=(archives, {"ok": True})),
        ):
            result = e645.run(cfg, Path(tmp), threads=1)
        self.assertEqual(result["experiment"], "E645")
        self.assertEqual(result["test_inputs"], [])
        oof = result["cohorts"]["grouped_oof_1428"]
        for arm in (
            "c24_epi_stack_ols_fcos_inter",
            "c24_epi_stack_dir20_fcos_inter",
            "c24_epi_stack_sym20_fcos_inter",
            "c24_epi_full_dir20_fcos_inter",
            "ms_epi_stack_dir20_fcos_inter",
            "ms_epi_full_dir20_fcos_inter",
        ):
            self.assertIn(arm, oof["arm_metrics"])
        c = oof["contrasts"]["c24_epi_stack_dir20_fcos_inter_minus_c24_epi_stack_ols_fcos_inter"]
        self.assertIn("strong_high_risk_misses_corrected", c)
        self.assertIn("strong_low_risk_flags_introduced", c)


if __name__ == "__main__":
    unittest.main()
