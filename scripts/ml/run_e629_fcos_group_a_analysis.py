"""Evaluate Group A FCOS mitosis improvements on the E563 H1 residual90 ridge (E629).

Zero detector reruns and zero WSI pixel decoding: operates strictly on already
published MLflow FCOS tables (1,428 train + 304 val), E563 pooled residual90
embeddings and scores, E613 per-tile ridge contributions, and E584 L1 Laplacian
variance sharpness scores.

Order of work:

1. Verify pinned roster, data mapping, E563 manifest/artifacts, and E613
   manifest/artifacts. Refuse any test-split input or unverified MLflow run.
2. Replay E563 grouped OOF (1,428) and family-purged validation (304) scores
   within 1e-10 before scoring any mitosis arm.
3. Load per-slide FCOS ``fields.parquet`` and ``detections.parquet`` across all
   32 training shards and the validation run, verifying exact reproduction of
   every slide's ``summary.parquet`` ``sample_mitoses`` and ``sample_cancer_mm2``.
4. Extract label-blind slide summaries covering:
   - A3a: area-scaling saturation curve (2.5 to ~15.5 mm2, 5 seeded draws)
   - A3b: unused 3 seeded blocks (~15-16 mm2), block-max hotspot, field p90/max,
     field-prevalence fractions (>=1, >=2), and E613 H1-contribution-aligned
     mitotic densities
   - A2-L1: L1-sharpness focus-filtered and sharpness-weighted/calibrated
     densities using published E584 per-tile Laplacian variance
   - A4: asymmetric and interaction fusion on E563 (linear, h1*z interaction,
     one-sided median/Q75 hinges, uncertainty-gated density, and combined
     uncertainty-gated + Q75 hinge), all metadata-free (no format or year).
5. Fit nested family-purged 5-fold grouped OOF stackers (primary) and purged
   validation stackers (descriptive), comparing every arm via paired family
   bootstraps (2,000 draws, seed 20261205), strong high-risk miss accounting,
   and matched 662/1428 answer coverage.

The test split is never listed, referenced or opened. The printed aggregate
carries no slide identifiers; per-slide tables remain ``.private.*`` on PVC.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.stats import beta
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import (
    _local_dir,
    _staged_file,
    file_digest,
    load_membership,
    write_json,
)
from scripts.ml.e563_ridge_helpers import (
    ALPHA,
    COHORTS,
    DRAWS,
    ROSTER_SHA256,
    SEED,
    SPLIT_COUNTS,
    STRIDE,
    STRONG,
    TOL,
    WIDTHS,
    arm_metrics,
    check_file,
    cross_validation,
    draw_digest,
    dual_predictions,
    paired_contrast,
    purged_indices,
    stratified_record_draws,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import Archive, coordinates
from scripts.ml.record_families import canonical_family


EXPERIMENT = "E629"
ARM = "h1_residual90"
WIDTH = WIDTHS["h_optimus_1"]
FIELD_L0 = 1024
TILE_L1 = 224
L1_TO_L0_SCALE = 2
POSITIVE_SCORE = 0.548
UNCERTAINTY_TAU = 0.155319934171661  # frozen E490 low-confidence band cutoff
NOMINAL_ANSWER_NUMERATOR = 662
NOMINAL_ANSWER_DENOMINATOR = 1428
MAPPING_SHA256 = "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"
VAL_FCOS_RUN = "2bac62f47e094d08872806075c6f7074"
VAL_FCOS_SUMMARY_BYTES = 21848
VAL_FCOS_SUMMARY_SHA256 = (
    "db2eba4ab2d6af0a02d6280bbca3c059523faae18acf0d45e88ad689f6f36410"
)
FORBIDDEN_TEST_FCOS_RUN = "3a6ae288a51a4a438e0c0b524074d594"
E584_WORKFLOW = "e584-l1-cm5-residual90-laplacian-variance"
E584_SELECTION_DIGEST = (
    "aa2737f2baa1a0377d6fd77a8c368a94ade287b5bbe14ddf3e40663500c5224d"
)
E584_SCORE_SCHEMA = pa.schema(
    [
        ("x", pa.int64()),
        ("y", pa.int64()),
        ("laplacian_variance", pa.float64()),
        ("gray_mean", pa.float64()),
    ]
)
SHARD_URI = re.compile(r"mlflow-artifacts:/3/[a-f0-9]{32}/artifacts")
RUN_ID_RE = re.compile(r"[a-f0-9]{32}")
AREA_SAMPLE_BUDGETS = (2.5, 5.0, 7.5, 9.7)
AREA_ALL_BUDGETS = (2.5, 5.0, 7.5, 10.0, 12.5, 15.5)
AREA_SEEDS = (0, 1, 2, 3, 4)
FLOOR_QUANTILE = 0.05
FLOOR_RANGE = (300.0, 500.0)
IO_WORKERS = 8


# ------------------------------------------------------------------ safety & verification


def refuse_test_or_invalid_runs(config: dict) -> None:
    """Refuse any test-split run ID or unpublished placeholder anywhere in config."""
    text = json.dumps(config, sort_keys=True)
    if FORBIDDEN_TEST_FCOS_RUN in text:
        raise ValueError("Test FCOS run ID is forbidden in development analyses")
    if "<run_id>" in text or "<pending>" in text:
        raise ValueError("Refusing unpublished placeholder in config")
    fcos = config["fcos"]
    train_runs = fcos["train_shard_runs"]
    if not train_runs or any(
        not isinstance(run_id, str) or RUN_ID_RE.fullmatch(run_id) is None
        for run_id in train_runs.values()
    ):
        raise ValueError("Invalid training FCOS shard run IDs")
    if RUN_ID_RE.fullmatch(str(fcos["val_run_id"])) is None:
        raise ValueError("Invalid validation FCOS run ID")
    e584_shards = config["e584_scores"]["shards"]
    if not e584_shards or any(
        not isinstance(uri, str) or SHARD_URI.fullmatch(uri) is None
        for uri in e584_shards.values()
    ):
        raise ValueError("Invalid or unpublished E584 Laplacian score shard URIs")


def verify_directory_manifest(
    root: Path, expected_manifest_sha256: str, required_files: tuple[str, ...]
) -> dict[str, Path]:
    """Verify a completed PVC Job directory against its pinned manifest.json."""
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Missing manifest.json under {root}")
    if file_digest(manifest_path) != expected_manifest_sha256:
        raise ValueError(f"Manifest SHA-256 differs from pin under {root}")
    manifest = json.loads(manifest_path.read_bytes())
    artifacts = manifest.get("artifacts", {})
    resolved = {}
    for name in required_files:
        if name not in artifacts:
            raise ValueError(f"Required artifact {name!r} absent from manifest")
        path = root / name
        if not path.is_file() or file_digest(path) != artifacts[name]:
            raise ValueError(f"Artifact {name!r} failed manifest checksum check")
        resolved[name] = path
    return resolved


# ------------------------------------------------------------------ E563 replay & heads


def refit_e563_cohorts(
    features: np.ndarray,
    target: np.ndarray,
    families: np.ndarray,
    folds: np.ndarray,
    train: np.ndarray,
    val: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    """Replay E563 grouped OOF and validation scores and precompute inner-OOF scores."""
    x = np.asarray(features, dtype=np.float64)
    gram = x @ x.T
    xt, gt = x[train], gram[np.ix_(train, train)]
    yt = target[train]
    ft = families[train]
    fold_t = folds[train]
    rows = np.arange(len(train))

    oof = np.full(len(train), np.nan, dtype=np.float64)
    outer_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for held_fold, fit, held in cross_validation(rows, fold_t, ft, yt):
        if set(ft[fit]) & set(ft[held]):
            raise ValueError("Outer fold shares a family with its fit partition")
        outer_scores, *_ = dual_predictions(gt, yt, fit, held, ALPHA)
        outer_scores = outer_scores[:, 0]
        oof[held] = outer_scores

        inner = cross_validation(fit, fold_t, ft, yt)
        if not np.array_equal(np.sort(np.concatenate([h for _, _, h in inner])), fit):
            raise ValueError("Inner CV assessments do not cover outer fit rows")
        inner_scores = np.full(len(train), np.nan, dtype=np.float64)
        for _, inner_fit, inner_held in inner:
            if set(ft[inner_fit]) & set(ft[inner_held]):
                raise ValueError("Inner fold shares a family with its fit partition")
            s, *_ = dual_predictions(gt, yt, inner_fit, inner_held, ALPHA)
            inner_scores[inner_held] = s[:, 0]
        if not np.isfinite(inner_scores[fit]).all():
            raise ValueError("Inner OOF scores incomplete")
        outer_cache[int(held_fold)] = (fit, held, inner_scores[fit], outer_scores)

    if not np.isfinite(oof).all():
        raise ValueError("Outer OOF scores incomplete")

    fit_val = purged_indices(families, train, val)
    val_scores, *_ = dual_predictions(gram, target, fit_val, val, ALPHA)
    val_scores = val_scores[:, 0]

    # Inner OOF scores on the validation-purged training set for fitting val stackers.
    fit_val_local = np.arange(len(fit_val))
    g_pv = gram[np.ix_(fit_val, fit_val)]
    y_pv = target[fit_val]
    f_pv = families[fit_val]
    fold_pv = folds[fit_val]
    pv_inner = np.full(len(fit_val), np.nan, dtype=np.float64)
    for _, inner_fit, inner_held in cross_validation(fit_val_local, fold_pv, f_pv, y_pv):
        s, *_ = dual_predictions(g_pv, y_pv, inner_fit, inner_held, ALPHA)
        pv_inner[inner_held] = s[:, 0]
    if not np.isfinite(pv_inner).all():
        raise ValueError("Purged-train inner OOF scores incomplete for validation stacker")

    return (
        {
            "grouped_oof_1428": oof,
            "validation_304": val_scores,
            "val_fit_indices": fit_val,
            "val_fit_inner_h1": pv_inner,
        },
        outer_cache,
    )


# ------------------------------------------------------------------ MLflow / PVC loaders


@contextmanager
def _open_artifact(
    base_uri: str, rel_path: str, scratch: Path, expected_bytes: int | None = None
):
    """Yield a local path to one artifact from an MLflow URI or local test directory."""
    rel = rel_path.lstrip("/")
    parent_uri = (
        f"{base_uri.rstrip('/')}/{Path(rel).parent.as_posix()}"
        if "/" in rel
        else base_uri.rstrip("/")
    )
    name = Path(rel).name
    with _staged_file(
        parent_uri, _local_dir(parent_uri), name, expected_bytes, scratch
    ) as staged:
        yield staged


def load_fcos_tables(
    fcos_cfg: dict, roster: dict, scratch: Path, workers: int = IO_WORKERS
) -> tuple[dict[str, dict], dict]:
    """Load and verify per-slide FCOS fields and detections for train + val."""
    train_runs: dict[str, str] = fcos_cfg["train_shard_runs"]
    train_expected_bytes: dict[str, int] = fcos_cfg.get("train_summary_bytes", {})
    val_run_id: str = fcos_cfg["val_run_id"]
    uri_template: str = fcos_cfg.get(
        "uri_template", "mlflow-artifacts:/3/{run_id}/artifacts"
    )

    owners: dict[str, tuple[str, dict]] = {}
    receipts: dict[str, dict] = {"train_shards": {}, "val": {}}

    # 1. Verify training shards' summary.parquet
    for shard, run_id in sorted(train_runs.items(), key=lambda kv: int(kv[0])):
        base = uri_template.format(run_id=run_id)
        exp_b = train_expected_bytes.get(str(shard))
        with _open_artifact(base, "summary.parquet", scratch, exp_b) as summary_path:
            summary_sha = file_digest(summary_path)
            rows = pq.read_table(
                summary_path,
                columns=[
                    "slide_id",
                    "split",
                    "sample_mitoses",
                    "sample_cancer_mm2",
                    "density_per_mm2",
                ],
            ).to_pylist()
        for row in rows:
            sid = str(row["slide_id"])
            if (
                row["split"] != "train"
                or sid in owners
                or sid not in roster
                or roster[sid]["split"] != "train"
            ):
                raise ValueError(f"Unexpected or duplicate training FCOS slide: {sid}")
            owners[sid] = (base, row)
        receipts["train_shards"][str(shard)] = {
            "run_id": run_id,
            "slides": len(rows),
            "summary_sha256": summary_sha,
        }

    # 2. Verify validation summary.parquet against pinned byte count and SHA-256
    val_base = uri_template.format(run_id=val_run_id)
    val_exp_bytes = fcos_cfg.get("val_summary_bytes", VAL_FCOS_SUMMARY_BYTES)
    val_exp_sha = fcos_cfg.get("val_summary_sha256", VAL_FCOS_SUMMARY_SHA256)
    with _open_artifact(val_base, "summary.parquet", scratch, val_exp_bytes) as val_summary_path:
        val_sha = file_digest(val_summary_path)
        if val_exp_sha and val_sha != val_exp_sha:
            raise ValueError("Validation FCOS summary.parquet SHA-256 mismatch")
        val_rows = pq.read_table(
            val_summary_path,
            columns=[
                "slide_id",
                "split",
                "sample_mitoses",
                "sample_cancer_mm2",
                "density_per_mm2",
            ],
        ).to_pylist()
    for row in val_rows:
        sid = str(row["slide_id"])
        if row["split"] != "val" or sid in owners or sid not in roster or roster[sid]["split"] != "val":
            raise ValueError(f"Unexpected validation FCOS slide: {sid}")
        owners[sid] = (val_base, row)
    receipts["val"] = {
        "run_id": val_run_id,
        "slides": len(val_rows),
        "summary_sha256": val_sha,
    }

    if set(owners) != set(roster):
        raise ValueError("FCOS tables do not cover the exact development roster")

    # 3. Load and verify each slide's fields.parquet + detections.parquet
    def load_one(sid: str) -> dict:
        base, summary_row = owners[sid]
        with _open_artifact(base, f"slides/{sid}/fields.parquet", scratch) as fields_path:
            ft = pq.read_table(
                fields_path,
                columns=["gx", "gy", "x0", "y0", "cancer_mm2", "sample", "block", "read_ok"],
            )
        with _open_artifact(base, f"slides/{sid}/detections.parquet", scratch) as det_path:
            dt = pq.read_table(
                det_path,
                columns=["field", "score", "in_cancer"],
            )
        n_fields = ft.num_rows
        gx = ft["gx"].to_numpy().astype(np.int64, copy=False)
        gy = ft["gy"].to_numpy().astype(np.int64, copy=False)
        x0 = ft["x0"].to_numpy().astype(np.int64, copy=False)
        y0 = ft["y0"].to_numpy().astype(np.int64, copy=False)
        area = ft["cancer_mm2"].to_numpy().astype(np.float64, copy=False)
        sample = ft["sample"].to_numpy().astype(bool, copy=False)
        block = ft["block"].to_numpy().astype(np.int64, copy=False)
        read_ok = ft["read_ok"].to_numpy().astype(bool, copy=False)

        det_field = dt["field"].to_numpy().astype(np.int64, copy=False)
        det_score = dt["score"].to_numpy().astype(np.float64, copy=False)
        det_in_cancer = dt["in_cancer"].to_numpy().astype(bool, copy=False)
        pos_mask = (det_score > POSITIVE_SCORE) & det_in_cancer
        if len(det_field):
            if det_field.min() < 0 or det_field.max() >= n_fields:
                raise ValueError(f"Detection field index out of bounds on {sid}")
            pos_per_field = np.bincount(det_field[pos_mask], minlength=n_fields).astype(np.int64)
        else:
            pos_per_field = np.zeros(n_fields, dtype=np.int64)

        sample_ok = sample & read_ok
        rec_pos = int(pos_per_field[sample_ok].sum())
        rec_area = float(area[sample_ok].sum())
        exp_pos = int(summary_row["sample_mitoses"])
        exp_area = float(summary_row["sample_cancer_mm2"])
        exp_density = float(summary_row["density_per_mm2"])
        density_ok = (
            (rec_area == 0.0 and math.isnan(exp_density))
            or (
                rec_area > 0.0
                and math.isfinite(exp_density)
                and math.isclose(rec_pos / rec_area, exp_density, rel_tol=1e-9, abs_tol=1e-9)
            )
        )
        if (
            rec_pos != exp_pos
            or not math.isclose(rec_area, exp_area, rel_tol=1e-9, abs_tol=1e-9)
            or not density_ok
        ):
            raise ValueError(
                f"FCOS per-field recount differs from summary.parquet on {sid}: "
                f"({rec_pos}, {rec_area}) vs ({exp_pos}, {exp_area}, d={exp_density})"
            )
        return {
            "gx": gx,
            "gy": gy,
            "x0": x0,
            "y0": y0,
            "area": area,
            "sample": sample,
            "block": block,
            "read_ok": read_ok,
            "pos": pos_per_field,
        }

    slides = sorted(roster)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        loaded = dict(zip(slides, pool.map(load_one, slides), strict=True))
    return loaded, receipts


def load_e584_scores(
    shards: dict[str, str], roster: dict, scratch: Path, workers: int = IO_WORKERS
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict]:
    """Load published E584 per-tile L1 Laplacian variance scores for all dev slides."""
    owners: dict[str, tuple[Archive, dict]] = {}
    receipts: dict[str, dict] = {}
    for shard, base in sorted(shards.items(), key=lambda kv: int(kv[0])):
        meta_uri = f"{base}/metadata"
        with _staged_file(meta_uri, _local_dir(meta_uri), "shard_manifest.json", None, scratch) as p:
            manifest = json.loads(p.read_bytes())
            manifest_sha = file_digest(p)
        tags = manifest["tags"]
        if (
            tags["workflow"] != E584_WORKFLOW
            or tags["selection_digest"] != E584_SELECTION_DIGEST
            or tags["roster_sha256"] != ROSTER_SHA256
            or (tags["shard"], tags["shards"]) != (str(shard), str(len(shards)))
        ):
            raise ValueError("E584 shard manifest has unexpected identity")
        archive = Archive.open(f"{base}/scores")
        rows = {row["slide_id"]: row for row in manifest["slides"]}
        if set(archive.files) != set(rows) or any(
            archive.files[s]["bytes"] != rows[s]["bytes"] for s in rows
        ):
            raise ValueError("E584 shard listing differs from manifest")
        for sid, row in rows.items():
            if sid in owners or sid not in roster or row["split"] != roster[sid]["split"]:
                raise ValueError("E584 shard slides overlap or leave development roster")
            owners[sid] = (archive, row)
        receipts[str(shard)] = {
            "slides": len(rows),
            "tiles": sum(row["tiles"] for row in rows.values()),
            "shard_manifest_sha256": manifest_sha,
        }
    if set(owners) != set(roster):
        raise ValueError("E584 shards do not cover the development roster")

    def one(sid: str) -> tuple[np.ndarray, np.ndarray]:
        archive, row = owners[sid]
        info = archive.files[sid]
        with _staged_file(archive.uri, archive.directory, info["name"], info["bytes"], scratch) as p:
            if file_digest(p) != row["sha256"]:
                raise ValueError(f"E584 score file checksum mismatch for {sid}")
            table = pq.read_table(p)
        if table.schema.remove_metadata() != E584_SCORE_SCHEMA:
            raise ValueError("Unexpected E584 score schema")
        xy = coordinates(table, STRIDE, "E584 score table")
        vl = table["laplacian_variance"].to_numpy().astype(np.float64, copy=False)
        if len(xy) != row["tiles"] or not (np.isfinite(vl).all() and (vl >= 0).all()):
            raise ValueError(f"Invalid E584 scores for {sid}")
        return xy, vl

    slides = sorted(roster)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        loaded = dict(zip(slides, pool.map(one, slides), strict=True))
    return loaded, receipts


def load_e613_tile_contributions(
    path: Path, slides: list[str]
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load E613 per-tile coordinates, effects, and top_rank for all dev slides."""
    table = pq.read_table(path, columns=["slide_id", "x", "y", "effect", "top_rank"])
    ids = pc.cast(table["slide_id"], pa.string()).to_numpy(zero_copy_only=False)
    x = table["x"].to_numpy().astype(np.int64, copy=False)
    y = table["y"].to_numpy().astype(np.int64, copy=False)
    effect = table["effect"].to_numpy().astype(np.float64, copy=False)
    top_rank = table["top_rank"].to_numpy().astype(np.int64, copy=False)

    order = np.argsort(ids, kind="mergesort")
    ids_s = ids[order]
    xy_s = np.column_stack((x[order], y[order]))
    eff_s = effect[order]
    top_s = top_rank[order]
    uniq, starts, counts = np.unique(ids_s, return_index=True, return_counts=True)
    result = {}
    for sid, start, count in zip(uniq, starts, counts, strict=True):
        end = start + count
        result[str(sid)] = (xy_s[start:end], eff_s[start:end], top_s[start:end])
    if set(result) != set(slides):
        raise ValueError("E613 tile contributions do not cover the exact development roster")
    return result


# ------------------------------------------------------------------ spatial joins & features


def map_l1_tiles_to_fcos_fields(
    field_x0: np.ndarray,
    field_y0: np.ndarray,
    tile_xy_l1: np.ndarray,
    tile_values: np.ndarray,
    tile_flag: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match L1 224-px tiles (scaled x2 to L0) overlapping each 1024-px L0 FCOS field.

    Returns per-field ``(mean_value, median_value, any_flag)`` arrays (NaN where
    no L1 tile overlaps the field). Uses exact interval overlap in L0 pixels:
    tile ``[tx*2, (tx+224)*2)`` overlaps field ``[x0, x0+1024)``.
    """
    n_fields = len(field_x0)
    mean_out = np.full(n_fields, np.nan, dtype=np.float64)
    med_out = np.full(n_fields, np.nan, dtype=np.float64)
    flag_out = np.zeros(n_fields, dtype=bool)
    if n_fields == 0 or len(tile_xy_l1) == 0:
        return mean_out, med_out, flag_out

    tx0 = tile_xy_l1[:, 0] * L1_TO_L0_SCALE
    ty0 = tile_xy_l1[:, 1] * L1_TO_L0_SCALE
    tile_span = TILE_L1 * L1_TO_L0_SCALE  # 448 L0 px
    order = np.argsort(tx0, kind="mergesort")
    tx0_s = tx0[order]
    ty0_s = ty0[order]
    val_s = tile_values[order]
    flg_s = tile_flag[order] if tile_flag is not None else None

    for i in range(n_fields):
        fx0, fy0 = int(field_x0[i]), int(field_y0[i])
        lo = int(np.searchsorted(tx0_s, fx0 - tile_span, side="right"))
        hi = int(np.searchsorted(tx0_s, fx0 + FIELD_L0, side="left"))
        if lo >= hi:
            continue
        sub_y = ty0_s[lo:hi]
        y_hit = (sub_y < fy0 + FIELD_L0) & (sub_y + tile_span > fy0)
        if not y_hit.any():
            continue
        vals = val_s[lo:hi][y_hit]
        mean_out[i] = float(vals.mean())
        med_out[i] = float(np.median(vals))
        if flg_s is not None:
            flag_out[i] = bool(flg_s[lo:hi][y_hit].any())
    return mean_out, med_out, flag_out


def area_budget_density(
    slide_id: str,
    gx: np.ndarray,
    gy: np.ndarray,
    pos: np.ndarray,
    area: np.ndarray,
    mask: np.ndarray,
    budgets: tuple[float, ...],
    seeds: tuple[int, ...],
) -> dict[tuple[float, int], tuple[float, float]]:
    """Seeded without-replacement field subsampling to target cancer mm2 budgets."""
    idx = np.flatnonzero(mask & (area > 0))
    out: dict[tuple[float, int], tuple[float, float]] = {}
    if not len(idx):
        for b in budgets:
            for s in seeds:
                out[(b, s)] = (0.0, 0.0)
        return out
    for seed in seeds:
        keys = [
            hashlib.sha256(
                f"e629-area:{seed}:{slide_id}:{int(gx[i])}:{int(gy[i])}".encode()
            ).hexdigest()
            for i in idx
        ]
        perm = idx[np.argsort(keys, kind="stable")]
        cum_area = np.cumsum(area[perm])
        cum_pos = np.cumsum(pos[perm])
        total_area = float(cum_area[-1])
        total_pos = float(cum_pos[-1])
        for budget in budgets:
            if total_area <= budget:
                out[(budget, seed)] = (total_pos / total_area, total_area)
            else:
                k = int(np.searchsorted(cum_area, budget, side="left"))
                a = float(cum_area[k])
                p = float(cum_pos[k])
                out[(budget, seed)] = (p / a, a)
    return out


def extract_slide_features(
    slide_id: str,
    fcos: dict,
    e613: tuple[np.ndarray, np.ndarray, np.ndarray],
    e584: tuple[np.ndarray, np.ndarray],
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Compute all label-blind per-slide features and per-field sharpness arrays."""
    read_ok = fcos["read_ok"] & (fcos["area"] > 0)
    sample_ok = fcos["sample"] & read_ok
    blocks_ok = (fcos["block"] >= 0) & read_ok
    all_ok = (fcos["sample"] | (fcos["block"] >= 0)) & read_ok

    pos = fcos["pos"]
    area = fcos["area"]

    def ratio(m: np.ndarray, fallback: float = 0.0) -> tuple[float, float]:
        a = float(area[m].sum())
        if a <= 0:
            return fallback, 0.0
        return float(pos[m].sum()) / a, a

    sample_d, sample_a = ratio(sample_ok)
    all_d, all_a = ratio(all_ok, fallback=sample_d)
    blocks_d, blocks_a = ratio(blocks_ok, fallback=sample_d)

    # Block-max hotspot density over the 3 seeded 6x6 blocks
    block_densities = []
    for b in (0, 1, 2):
        bm = (fcos["block"] == b) & read_ok
        if bm.any():
            d_b, a_b = ratio(bm)
            if a_b > 0:
                block_densities.append(d_b)
    block_max_d = max(block_densities) if block_densities else sample_d

    # Field-level tail & prevalence summaries across all readable fields
    all_idx = np.flatnonzero(all_ok)
    field_d = pos[all_idx] / area[all_idx]
    field_p90_d = float(np.quantile(field_d, 0.90)) if len(field_d) else 0.0
    field_max_d = float(field_d.max()) if len(field_d) else 0.0
    frac_ge1 = float((pos[all_idx] >= 1).mean()) if len(field_d) else 0.0
    frac_ge2 = float((pos[all_idx] >= 2).mean()) if len(field_d) else 0.0

    # E613 H1-contribution-aligned densities on all readable fields
    e613_xy, e613_eff, e613_top = e613
    eff_mean, _, has_top100 = map_l1_tiles_to_fcos_fields(
        fcos["x0"][all_idx],
        fcos["y0"][all_idx],
        e613_xy,
        e613_eff,
        e613_top >= 0,
    )
    valid_eff = np.isfinite(eff_mean)
    hr_mask = valid_eff & (eff_mean < 0.0)
    lr_mask = valid_eff & (eff_mean >= 0.0)

    def sub_ratio(sub_mask: np.ndarray, fallback: float) -> tuple[float, float, int]:
        if not sub_mask.any():
            return fallback, 0.0, 1
        a = float(area[all_idx][sub_mask].sum())
        if a <= 0:
            return fallback, 0.0, 1
        return float(pos[all_idx][sub_mask].sum()) / a, a, 0

    e613_hr_d, e613_hr_a, e613_hr_fb = sub_ratio(hr_mask, all_d)
    e613_lr_d, e613_lr_a, e613_lr_fb = sub_ratio(lr_mask, all_d)
    e613_top_d, e613_top_a, e613_top_fb = sub_ratio(has_top100, all_d)

    # Smooth H1-high-risk weighted density
    if valid_eff.sum() >= 2 and float(np.std(eff_mean[valid_eff])) > 0:
        z_eff = np.zeros(len(all_idx), dtype=np.float64)
        mu = float(eff_mean[valid_eff].mean())
        sd = float(eff_mean[valid_eff].std())
        z_eff[valid_eff] = (eff_mean[valid_eff] - mu) / sd
        w_hr = 1.0 / (1.0 + np.exp(np.clip(z_eff, -10.0, 10.0)))
        w_hr = np.where(valid_eff, np.clip(w_hr, 0.05, 1.0), 0.5)
        e613_hr_w_d = float((w_hr * pos[all_idx]).sum() / (w_hr * area[all_idx]).sum())
    else:
        e613_hr_w_d = all_d

    # E584 L1 Laplacian-variance sharpness on every readable FCOS field
    e584_xy, e584_vl = e584
    _, sharp_med, _ = map_l1_tiles_to_fcos_fields(
        fcos["x0"][all_idx],
        fcos["y0"][all_idx],
        e584_xy,
        e584_vl,
    )
    slide_sharp_med = float(np.median(e584_vl)) if len(e584_vl) else 0.0
    valid_sharp = np.isfinite(sharp_med)
    field_sharp = np.where(valid_sharp, sharp_med, slide_sharp_med)

    def drop_bottom_sharpness(frac: float) -> tuple[float, int]:
        n = len(all_idx)
        k = int(math.floor(frac * n))
        if n == 0 or k <= 0 or k >= n:
            return all_d, 1 if n == 0 else 0
        order = np.lexsort((fcos["y0"][all_idx], fcos["x0"][all_idx], field_sharp))
        keep = order[k:]
        a = float(area[all_idx][keep].sum())
        if a <= 0:
            return all_d, 1
        return float(pos[all_idx][keep].sum()) / a, 0

    focus_drop10_d, _ = drop_bottom_sharpness(0.10)
    focus_drop20_d, _ = drop_bottom_sharpness(0.20)
    if slide_sharp_med > 0:
        w_sharp = np.clip(field_sharp / slide_sharp_med, 0.25, 2.0)
        sharp_w_d = float((w_sharp * pos[all_idx]).sum() / (w_sharp * area[all_idx]).sum())
    else:
        sharp_w_d = all_d

    # Area-scaling subsampling
    sample_budgets = area_budget_density(
        slide_id,
        fcos["gx"],
        fcos["gy"],
        pos,
        area,
        sample_ok,
        AREA_SAMPLE_BUDGETS,
        AREA_SEEDS,
    )
    all_budgets = area_budget_density(
        slide_id,
        fcos["gx"],
        fcos["gy"],
        pos,
        area,
        all_ok,
        AREA_ALL_BUDGETS,
        AREA_SEEDS,
    )

    scalars: dict[str, float] = {
        "sample_density": sample_d,
        "sample_area_mm2": sample_a,
        "all_fields_density": all_d,
        "all_fields_area_mm2": all_a,
        "blocks_only_density": blocks_d,
        "blocks_only_area_mm2": blocks_a,
        "block_max_density": block_max_d,
        "field_p90_density": field_p90_d,
        "field_max_density": field_max_d,
        "frac_fields_ge1": frac_ge1,
        "frac_fields_ge2": frac_ge2,
        "e613_high_risk_density": e613_hr_d,
        "e613_high_risk_area_mm2": e613_hr_a,
        "e613_high_risk_fallback": float(e613_hr_fb),
        "e613_low_risk_density": e613_lr_d,
        "e613_low_risk_area_mm2": e613_lr_a,
        "e613_low_risk_fallback": float(e613_lr_fb),
        "e613_top100_density": e613_top_d,
        "e613_top100_area_mm2": e613_top_a,
        "e613_top100_fallback": float(e613_top_fb),
        "e613_hr_weighted_density": e613_hr_w_d,
        "l1_focus_drop10_density": focus_drop10_d,
        "l1_focus_drop20_density": focus_drop20_d,
        "l1_sharpness_weighted_density": sharp_w_d,
        "slide_l1_laplacian_median": slide_sharp_med,
        "e613_field_overlap_fraction": float(valid_eff.mean()) if len(all_idx) else 0.0,
        "e584_field_overlap_fraction": float(valid_sharp.mean()) if len(all_idx) else 0.0,
    }
    for (b, s), (d, a) in sample_budgets.items():
        scalars[f"area_sample_{b:.1f}_s{s}"] = d
        scalars[f"area_sample_{b:.1f}_s{s}_mm2"] = a
    for (b, s), (d, a) in all_budgets.items():
        scalars[f"area_all_{b:.1f}_s{s}"] = d
        scalars[f"area_all_{b:.1f}_s{s}_mm2"] = a

    field_arrays = {
        "pos": pos[all_idx],
        "area": area[all_idx],
        "sharp": field_sharp,
    }
    return scalars, field_arrays


def floor_filtered_density(
    field_arrays_list: list[dict[str, np.ndarray]], floor_value: float, fallback_density: np.ndarray
) -> tuple[np.ndarray, int]:
    """Compute slide densities after dropping fields strictly below ``floor_value``."""
    out = np.empty(len(field_arrays_list), dtype=np.float64)
    fallbacks = 0
    for i, fa in enumerate(field_arrays_list):
        keep = fa["sharp"] >= floor_value
        a = float(fa["area"][keep].sum()) if keep.any() else 0.0
        if a <= 0:
            out[i] = float(fallback_density[i])
            fallbacks += 1
        else:
            out[i] = float(fa["pos"][keep].sum()) / a
    return out, fallbacks


# ------------------------------------------------------------------ nested stackers & metrics


def _standardize(fit_vals: np.ndarray, eval_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = float(np.mean(fit_vals))
    sd = float(np.std(fit_vals))
    if sd <= 1e-12:
        sd = 1.0
    return (fit_vals - mu) / sd, (eval_vals - mu) / sd


def _fit_ols_predict(x_fit: np.ndarray, y_fit: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    coef, _, rank, _ = np.linalg.lstsq(x_fit, y_fit, rcond=None)
    if rank < x_fit.shape[1]:
        gram = x_fit.T @ x_fit + 1e-8 * np.eye(x_fit.shape[1])
        coef = np.linalg.solve(gram, x_fit.T @ y_fit)
    return x_eval @ coef


def stacker_design(
    mode: str,
    h1_fit: np.ndarray,
    h1_eval: np.ndarray,
    aux_fit: dict[str, np.ndarray],
    aux_eval: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Build fit-only standardized/knotted design matrices for each stacker mode."""
    ones_f = np.ones(len(h1_fit), dtype=np.float64)
    ones_e = np.ones(len(h1_eval), dtype=np.float64)

    if mode == "linear":
        zf, ze = _standardize(aux_fit["x"], aux_eval["x"])
        return np.column_stack((ones_f, h1_fit, zf)), np.column_stack((ones_e, h1_eval, ze))

    if mode == "linear_two":
        z1f, z1e = _standardize(aux_fit["x1"], aux_eval["x1"])
        z2f, z2e = _standardize(aux_fit["x2"], aux_eval["x2"])
        return (
            np.column_stack((ones_f, h1_fit, z1f, z2f)),
            np.column_stack((ones_e, h1_eval, z1e, z2e)),
        )

    if mode == "interaction":
        zf, ze = _standardize(aux_fit["x"], aux_eval["x"])
        return (
            np.column_stack((ones_f, h1_fit, zf, h1_fit * zf)),
            np.column_stack((ones_e, h1_eval, ze, h1_eval * ze)),
        )

    if mode == "sharpness_calibrated":
        zf, ze = _standardize(aux_fit["x"], aux_eval["x"])
        sf, se = _standardize(aux_fit["sharp"], aux_eval["sharp"])
        return (
            np.column_stack((ones_f, h1_fit, zf, sf, zf * sf)),
            np.column_stack((ones_e, h1_eval, ze, se, ze * se)),
        )

    if mode == "hinge_median":
        knot = float(np.median(aux_fit["x"]))
        hf = np.maximum(0.0, aux_fit["x"] - knot)
        he = np.maximum(0.0, aux_eval["x"] - knot)
        zf, ze = _standardize(hf, he)
        return np.column_stack((ones_f, h1_fit, zf)), np.column_stack((ones_e, h1_eval, ze))

    if mode == "hinge_q75":
        knot = float(np.quantile(aux_fit["x"], 0.75))
        hf = np.maximum(0.0, aux_fit["x"] - knot)
        he = np.maximum(0.0, aux_eval["x"] - knot)
        zf, ze = _standardize(hf, he)
        return np.column_stack((ones_f, h1_fit, zf)), np.column_stack((ones_e, h1_eval, ze))

    if mode == "uncertainty_gated":
        zf, ze = _standardize(aux_fit["x"], aux_eval["x"])
        gf = np.exp(-((h1_fit / UNCERTAINTY_TAU) ** 2)) * zf
        ge = np.exp(-((h1_eval / UNCERTAINTY_TAU) ** 2)) * ze
        return np.column_stack((ones_f, h1_fit, gf)), np.column_stack((ones_e, h1_eval, ge))

    if mode == "gated_plus_hinge":
        zf, ze = _standardize(aux_fit["x"], aux_eval["x"])
        gf = np.exp(-((h1_fit / UNCERTAINTY_TAU) ** 2)) * zf
        ge = np.exp(-((h1_eval / UNCERTAINTY_TAU) ** 2)) * ze
        knot = float(np.quantile(aux_fit["x"], 0.75))
        hf, he = _standardize(
            np.maximum(0.0, aux_fit["x"] - knot),
            np.maximum(0.0, aux_eval["x"] - knot),
        )
        return (
            np.column_stack((ones_f, h1_fit, gf, hf)),
            np.column_stack((ones_e, h1_eval, ge, he)),
        )

    raise ValueError(f"Unknown stacker mode: {mode}")


def fit_nested_arm(
    mode: str,
    aux_train: dict[str, np.ndarray],
    aux_val: dict[str, np.ndarray],
    target_train: np.ndarray,
    outer_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    val_fit_local: np.ndarray,
    val_fit_inner_h1: np.ndarray,
    val_h1: np.ndarray,
    target_all: np.ndarray,
    val_fit_global: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a nested 5-fold grouped OOF arm and its purged validation arm."""
    oof = np.full(len(target_train), np.nan, dtype=np.float64)
    for _, (fit, held, inner_h1, outer_h1) in sorted(outer_cache.items()):
        af = {k: v[fit] for k, v in aux_train.items()}
        ae = {k: v[held] for k, v in aux_train.items()}
        xf, xe = stacker_design(mode, inner_h1, outer_h1, af, ae)
        oof[held] = _fit_ols_predict(xf, target_train[fit], xe)
    if not np.isfinite(oof).all():
        raise ValueError(f"Nested OOF predictions incomplete for mode {mode}")

    af_v = {k: v[val_fit_local] for k, v in aux_train.items()}
    xf_v, xe_v = stacker_design(mode, val_fit_inner_h1, val_h1, af_v, aux_val)
    val_pred = _fit_ols_predict(xf_v, target_all[val_fit_global], xe_v)
    return oof, val_pred


def fit_nested_floor_arm(
    train_fields: list[dict[str, np.ndarray]],
    val_fields: list[dict[str, np.ndarray]],
    fallback_train: np.ndarray,
    fallback_val: np.ndarray,
    target_train: np.ndarray,
    outer_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    val_fit_local: np.ndarray,
    val_fit_inner_h1: np.ndarray,
    val_h1: np.ndarray,
    target_all: np.ndarray,
    val_fit_global: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Nested fold-only L1 sharpness floor (5th percentile clipped to [300, 500])."""
    oof = np.full(len(target_train), np.nan, dtype=np.float64)
    floors = {}
    for fold, (fit, held, inner_h1, outer_h1) in sorted(outer_cache.items()):
        pooled_sharp = np.concatenate([train_fields[i]["sharp"] for i in fit])
        raw_q = float(np.quantile(pooled_sharp, FLOOR_QUANTILE)) if len(pooled_sharp) else FLOOR_RANGE[0]
        floor_v = float(np.clip(raw_q, FLOOR_RANGE[0], FLOOR_RANGE[1]))
        floors[f"fold_{fold}"] = {"raw_q05": raw_q, "floor": floor_v}
        d_fit, _ = floor_filtered_density(
            [train_fields[i] for i in fit], floor_v, fallback_train[fit]
        )
        d_held, _ = floor_filtered_density(
            [train_fields[i] for i in held], floor_v, fallback_train[held]
        )
        xf, xe = stacker_design(
            "linear",
            inner_h1,
            outer_h1,
            {"x": np.log1p(d_fit)},
            {"x": np.log1p(d_held)},
        )
        oof[held] = _fit_ols_predict(xf, target_train[fit], xe)

    pooled_pv = np.concatenate([train_fields[i]["sharp"] for i in val_fit_local])
    raw_pv = float(np.quantile(pooled_pv, FLOOR_QUANTILE)) if len(pooled_pv) else FLOOR_RANGE[0]
    floor_pv = float(np.clip(raw_pv, FLOOR_RANGE[0], FLOOR_RANGE[1]))
    floors["val_fit"] = {"raw_q05": raw_pv, "floor": floor_pv}
    d_pv, _ = floor_filtered_density(
        [train_fields[i] for i in val_fit_local], floor_pv, fallback_train[val_fit_local]
    )
    d_val, val_fb = floor_filtered_density(val_fields, floor_pv, fallback_val)
    xf_v, xe_v = stacker_design(
        "linear",
        val_fit_inner_h1,
        val_h1,
        {"x": np.log1p(d_pv)},
        {"x": np.log1p(d_val)},
    )
    val_pred = _fit_ols_predict(xf_v, target_all[val_fit_global], xe_v)
    return oof, val_pred, {"floors": floors, "val_fallbacks": val_fb}


def strong_high_risk_guard(
    target: np.ndarray, candidate: np.ndarray, baseline: np.ndarray
) -> dict:
    """Exact E511/E548 strong high-risk miss guard (index <= -0.30 called >= 0)."""
    strong = target <= -STRONG
    n = int(strong.sum())
    old_miss = baseline[strong] >= 0
    new_miss = candidate[strong] >= 0
    introduced = int((new_miss & ~old_miss).sum())
    corrected = int((old_miss & ~new_miss).sum())
    upper = delta = None
    if n:
        delta = (introduced - corrected) / n
        introduced_upper = (
            1.0 if introduced == n else beta.ppf(0.975, introduced + 1, n - introduced)
        )
        corrected_lower = (
            0.0 if corrected == 0 else beta.ppf(0.025, corrected, n - corrected + 1)
        )
        upper = float(introduced_upper - corrected_lower)
    return {
        "strong_high_risk_patients": n,
        "baseline_misses": int(old_miss.sum()),
        "candidate_misses": int(new_miss.sum()),
        "introduced": introduced,
        "corrected": corrected,
        "delta_miss_rate": delta,
        "one_sided_95_upper": upper,
    }


def fixed_coverage_answer_summary(
    target: np.ndarray, score: np.ndarray, slide_ids: np.ndarray
) -> dict:
    """Matched 662/1428 nominal answer-coverage summary (E511 convention)."""
    n = len(target)
    target_answered = max(
        1,
        min(
            n,
            round(n * NOMINAL_ANSWER_NUMERATOR / NOMINAL_ANSWER_DENOMINATOR),
        ),
    )
    tie_keys = [
        hashlib.sha256(f"20261206:{sid}".encode()).hexdigest() for sid in slide_ids
    ]
    order = np.lexsort((tie_keys, -np.abs(score)))
    keep = np.zeros(n, dtype=bool)
    keep[order[:target_answered]] = True
    strong = target <= -STRONG
    high = target < 0
    return {
        "answered": int(keep.sum()),
        "coverage": float(keep.mean()),
        "agreement": float(((target[keep] >= 0) == (score[keep] >= 0)).mean()),
        "answered_strong_high_risk": int((keep & strong).sum()),
        "missed_strong_high_risk": int((keep & strong & (score >= 0)).sum()),
        "deferred_high_risk": int((~keep & high).sum()),
        "deferred_nonnegative": int((~keep & ~high).sum()),
    }


# ------------------------------------------------------------------ main runner


def run(config: dict, output: Path, scratch: Path, threads: int = 4) -> dict:
    if output.exists() or not output.parent.is_dir() or not scratch.is_dir():
        raise ValueError("Use a new output directory and existing parent/scratch directories")
    refuse_test_or_invalid_runs(config)
    started = perf_counter()

    # 1. Roster, labels, E563 & E613 verification
    roster = load_reference_roster(config)
    if roster is None or config["reference_roster"]["sha256"] != ROSTER_SHA256:
        raise ValueError("Supply the pinned development roster")
    mapping = load_membership(check_file(config["data_mapping"]), labels="dev")
    ids = np.array(sorted(roster))
    splits = np.array([roster[s]["split"] for s in ids])
    records = np.array([roster[s]["record_num"] for s in ids])
    folds = np.array([roster[s]["fold"] for s in ids])
    families = np.array([canonical_family(r) for r in records])
    if any(
        mapping[s].split != sp or mapping[s].record_num != r or mapping[s].target is None
        for s, sp, r in zip(ids, splits, records, strict=True)
    ):
        raise ValueError("Development mapping differs from the frozen roster")
    target = np.array([mapping[s].target for s in ids], dtype=np.float64)
    train = np.flatnonzero(splits == "train")
    val = np.flatnonzero(splits == "val")
    if (len(train), len(val)) != (SPLIT_COUNTS["train"], SPLIT_COUNTS["val"]):
        raise ValueError("Unexpected development split counts")

    e563_paths = verify_directory_manifest(
        Path(config["e563"]["root"]),
        config["e563"]["manifest_sha256"],
        ("reference-head.npz", f"pooled-{ARM}.private.npz", "predictions.private.npz"),
    )
    e613_paths = verify_directory_manifest(
        Path(config["e613"]["root"]),
        config["e613"]["manifest_sha256"],
        ("tile-contributions.private.parquet",),
    )

    with np.load(e563_paths[f"pooled-{ARM}.private.npz"], allow_pickle=False) as pooled_npz:
        if not np.array_equal(pooled_npz["slide_ids"], ids):
            raise ValueError("E563 pooled slide IDs differ from pinned development roster")
        h1_features = pooled_npz["features"].astype(np.float64)
    with np.load(e563_paths["predictions.private.npz"], allow_pickle=False) as pred_npz:
        stored_oof = pred_npz[f"{ARM}__grouped_oof_1428"].astype(np.float64)
        stored_val = pred_npz[f"{ARM}__validation_304"].astype(np.float64)

    # 2. Replay E563 exact scores
    with threadpool_limits(limits=threads, user_api="blas"):
        e563_replayed, outer_cache = refit_e563_cohorts(
            h1_features, target, families, folds, train, val
        )
    oof_replay_delta = float(np.max(np.abs(e563_replayed["grouped_oof_1428"] - stored_oof)))
    val_replay_delta = float(np.max(np.abs(e563_replayed["validation_304"] - stored_val)))
    if max(oof_replay_delta, val_replay_delta) > TOL:
        raise ValueError(
            f"Refitted E563 scores differ from stored predictions: "
            f"oof={oof_replay_delta:.3e}, val={val_replay_delta:.3e}"
        )
    baseline_witness = config["expected_baseline"]
    witness_checks = {}
    for cohort_name, rows, scores in (
        ("grouped_oof_1428", train, e563_replayed["grouped_oof_1428"]),
        ("validation_304", val, e563_replayed["validation_304"]),
    ):
        measured = arm_metrics(target[rows], scores)
        diffs = {
            k: abs(measured[k] - baseline_witness[cohort_name][k])
            for k in ("auroc", "index_mae", "strong_high_risk_misses")
        }
        if max(diffs.values()) > TOL:
            raise ValueError(f"E563 witness mismatch on {cohort_name}: {diffs}")
        witness_checks[cohort_name] = diffs

    train_pos = {int(g): pos for pos, g in enumerate(train)}
    val_fit_global = e563_replayed["val_fit_indices"]
    val_fit_local = np.array([train_pos[int(g)] for g in val_fit_global], dtype=np.int64)
    val_fit_inner_h1 = e563_replayed["val_fit_inner_h1"]

    # 3. Load FCOS per-field/detection tables, E584 L1 sharpness, and E613 tile contributions
    fcos_tables, fcos_receipts = load_fcos_tables(config["fcos"], roster, scratch)
    e584_scores, e584_receipts = load_e584_scores(
        config["e584_scores"]["shards"], roster, scratch
    )
    e613_tiles = load_e613_tile_contributions(
        e613_paths["tile-contributions.private.parquet"], [str(s) for s in ids]
    )

    # 4. Label-blind feature extraction for every slide
    feature_rows: list[dict[str, float]] = []
    field_arrays_all: list[dict[str, np.ndarray]] = []
    for sid in ids:
        s = str(sid)
        scalars, fa = extract_slide_features(s, fcos_tables[s], e613_tiles[s], e584_scores[s])
        feature_rows.append(scalars)
        field_arrays_all.append(fa)

    columns = sorted(feature_rows[0])
    feat_all = {
        col: np.array([row[col] for row in feature_rows], dtype=np.float64)
        for col in columns
    }
    feat_tr = {col: arr[train] for col, arr in feat_all.items()}
    feat_va = {col: arr[val] for col, arr in feat_all.items()}

    # 5. Evaluate all named arms (A3b, A2-L1, A4)
    def l1p(arr: np.ndarray) -> np.ndarray:
        return np.log1p(np.maximum(arr, 0.0))

    arm_specs: dict[str, tuple[str, dict[str, np.ndarray], dict[str, np.ndarray]]] = {
        "sample_linear": ("linear", {"x": l1p(feat_tr["sample_density"])}, {"x": l1p(feat_va["sample_density"])}),
        "all_fields_linear": ("linear", {"x": l1p(feat_tr["all_fields_density"])}, {"x": l1p(feat_va["all_fields_density"])}),
        "blocks_only_linear": ("linear", {"x": l1p(feat_tr["blocks_only_density"])}, {"x": l1p(feat_va["blocks_only_density"])}),
        "block_max_linear": ("linear", {"x": l1p(feat_tr["block_max_density"])}, {"x": l1p(feat_va["block_max_density"])}),
        "field_p90_linear": ("linear", {"x": l1p(feat_tr["field_p90_density"])}, {"x": l1p(feat_va["field_p90_density"])}),
        "field_max_linear": ("linear", {"x": l1p(feat_tr["field_max_density"])}, {"x": l1p(feat_va["field_max_density"])}),
        "frac_ge1_linear": ("linear", {"x": feat_tr["frac_fields_ge1"]}, {"x": feat_va["frac_fields_ge1"]}),
        "frac_ge2_linear": ("linear", {"x": feat_tr["frac_fields_ge2"]}, {"x": feat_va["frac_fields_ge2"]}),
        "sample_plus_block_max_linear": (
            "linear_two",
            {"x1": l1p(feat_tr["sample_density"]), "x2": l1p(feat_tr["block_max_density"])},
            {"x1": l1p(feat_va["sample_density"]), "x2": l1p(feat_va["block_max_density"])},
        ),
        "e613_high_risk_linear": ("linear", {"x": l1p(feat_tr["e613_high_risk_density"])}, {"x": l1p(feat_va["e613_high_risk_density"])}),
        "e613_low_risk_linear": ("linear", {"x": l1p(feat_tr["e613_low_risk_density"])}, {"x": l1p(feat_va["e613_low_risk_density"])}),
        "e613_top100_linear": ("linear", {"x": l1p(feat_tr["e613_top100_density"])}, {"x": l1p(feat_va["e613_top100_density"])}),
        "e613_hr_weighted_linear": ("linear", {"x": l1p(feat_tr["e613_hr_weighted_density"])}, {"x": l1p(feat_va["e613_hr_weighted_density"])}),
        "l1_focus_drop10_linear": ("linear", {"x": l1p(feat_tr["l1_focus_drop10_density"])}, {"x": l1p(feat_va["l1_focus_drop10_density"])}),
        "l1_focus_drop20_linear": ("linear", {"x": l1p(feat_tr["l1_focus_drop20_density"])}, {"x": l1p(feat_va["l1_focus_drop20_density"])}),
        "l1_sharpness_weighted_linear": ("linear", {"x": l1p(feat_tr["l1_sharpness_weighted_density"])}, {"x": l1p(feat_va["l1_sharpness_weighted_density"])}),
        "l1_sharpness_calibrated": (
            "sharpness_calibrated",
            {"x": l1p(feat_tr["all_fields_density"]), "sharp": l1p(feat_tr["slide_l1_laplacian_median"])},
            {"x": l1p(feat_va["all_fields_density"]), "sharp": l1p(feat_va["slide_l1_laplacian_median"])},
        ),
        "sample_interaction": ("interaction", {"x": l1p(feat_tr["sample_density"])}, {"x": l1p(feat_va["sample_density"])}),
        "sample_hinge_median": ("hinge_median", {"x": l1p(feat_tr["sample_density"])}, {"x": l1p(feat_va["sample_density"])}),
        "sample_hinge_q75": ("hinge_q75", {"x": l1p(feat_tr["sample_density"])}, {"x": l1p(feat_va["sample_density"])}),
        "sample_uncertainty_gated": ("uncertainty_gated", {"x": l1p(feat_tr["sample_density"])}, {"x": l1p(feat_va["sample_density"])}),
        "sample_gated_plus_hinge": ("gated_plus_hinge", {"x": l1p(feat_tr["sample_density"])}, {"x": l1p(feat_va["sample_density"])}),
        "all_fields_interaction": ("interaction", {"x": l1p(feat_tr["all_fields_density"])}, {"x": l1p(feat_va["all_fields_density"])}),
        "all_fields_hinge_median": ("hinge_median", {"x": l1p(feat_tr["all_fields_density"])}, {"x": l1p(feat_va["all_fields_density"])}),
        "all_fields_hinge_q75": ("hinge_q75", {"x": l1p(feat_tr["all_fields_density"])}, {"x": l1p(feat_va["all_fields_density"])}),
        "all_fields_uncertainty_gated": ("uncertainty_gated", {"x": l1p(feat_tr["all_fields_density"])}, {"x": l1p(feat_va["all_fields_density"])}),
        "all_fields_gated_plus_hinge": ("gated_plus_hinge", {"x": l1p(feat_tr["all_fields_density"])}, {"x": l1p(feat_va["all_fields_density"])}),
    }

    oof_preds: dict[str, np.ndarray] = {"e563_baseline": e563_replayed["grouped_oof_1428"]}
    val_preds: dict[str, np.ndarray] = {"e563_baseline": e563_replayed["validation_304"]}

    for arm_name, (mode, at, av) in arm_specs.items():
        oof_p, val_p = fit_nested_arm(
            mode,
            at,
            av,
            target[train],
            outer_cache,
            val_fit_local,
            val_fit_inner_h1,
            e563_replayed["validation_304"],
            target,
            val_fit_global,
        )
        oof_preds[arm_name] = oof_p
        val_preds[arm_name] = val_p

    oof_fl, val_fl, floor_meta = fit_nested_floor_arm(
        [field_arrays_all[i] for i in train],
        [field_arrays_all[i] for i in val],
        feat_tr["all_fields_density"],
        feat_va["all_fields_density"],
        target[train],
        outer_cache,
        val_fit_local,
        val_fit_inner_h1,
        e563_replayed["validation_304"],
        target,
        val_fit_global,
    )
    oof_preds["l1_focus_floor_linear"] = oof_fl
    val_preds["l1_focus_floor_linear"] = val_fl

    # 6. Area-scaling saturation curve (A3a)
    train_draws = stratified_record_draws(target[train] >= 0, families[train], DRAWS, SEED)
    val_draws = stratified_record_draws(target[val] >= 0, families[val], DRAWS, SEED)

    def eval_area_curve(pool_name: str, budgets: tuple[float, ...]) -> list[dict]:
        rows_out = []
        ref_log = l1p(feat_tr["all_fields_density"])
        for budget in budgets:
            per_seed = []
            for seed in AREA_SEEDS:
                col_d = f"area_{pool_name}_{budget:.1f}_s{seed}"
                col_a = f"{col_d}_mm2"
                oof_b, val_b = fit_nested_arm(
                    "linear",
                    {"x": l1p(feat_tr[col_d])},
                    {"x": l1p(feat_va[col_d])},
                    target[train],
                    outer_cache,
                    val_fit_local,
                    val_fit_inner_h1,
                    e563_replayed["validation_304"],
                    target,
                    val_fit_global,
                )
                c_tr = paired_contrast(
                    target[train], oof_b, oof_preds["e563_baseline"], train_draws
                )
                c_va = paired_contrast(
                    target[val], val_b, val_preds["e563_baseline"], val_draws
                )
                x_log = l1p(feat_tr[col_d])
                corr = (
                    float(np.corrcoef(x_log, ref_log)[0, 1])
                    if np.std(x_log) > 0 and np.std(ref_log) > 0
                    else 0.0
                )
                per_seed.append(
                    {
                        "seed": seed,
                        "mean_train_mm2": float(np.mean(feat_tr[col_a])),
                        "median_train_mm2": float(np.median(feat_tr[col_a])),
                        "zero_count_train_frac": float(np.mean(feat_tr[col_d] == 0)),
                        "pearson_r_with_all_fields_log1p": corr,
                        "oof_delta_auroc": c_tr["delta_auroc"],
                        "oof_delta_auroc_ci": c_tr["delta_auroc_ci"],
                        "oof_delta_index_mae": c_tr["delta_index_mae"],
                        "oof_delta_strong_high_risk_misses": c_tr["delta_strong_high_risk_misses"],
                        "val_delta_auroc": c_va["delta_auroc"],
                    }
                )
            rows_out.append(
                {
                    "pool": pool_name,
                    "target_mm2": budget,
                    "mean_train_mm2": float(np.mean([r["mean_train_mm2"] for r in per_seed])),
                    "median_train_mm2": float(np.mean([r["median_train_mm2"] for r in per_seed])),
                    "zero_count_train_frac": float(np.mean([r["zero_count_train_frac"] for r in per_seed])),
                    "mean_pearson_r_with_all_fields_log1p": float(
                        np.mean([r["pearson_r_with_all_fields_log1p"] for r in per_seed])
                    ),
                    "mean_oof_delta_auroc": float(np.mean([r["oof_delta_auroc"] for r in per_seed])),
                    "min_oof_delta_auroc": float(np.min([r["oof_delta_auroc"] for r in per_seed])),
                    "max_oof_delta_auroc": float(np.max([r["oof_delta_auroc"] for r in per_seed])),
                    "mean_oof_delta_index_mae": float(np.mean([r["oof_delta_index_mae"] for r in per_seed])),
                    "mean_val_delta_auroc": float(np.mean([r["val_delta_auroc"] for r in per_seed])),
                    "per_seed": per_seed,
                }
            )
        return rows_out

    area_scaling = {
        "sample_pool": eval_area_curve("sample", AREA_SAMPLE_BUDGETS),
        "all_fields_pool": eval_area_curve("all", AREA_ALL_BUDGETS),
    }

    # 7. Cohort summaries, paired family bootstraps, strong-miss guards, & 662-answer coverage
    cohorts_report = {}
    train_families_set = set(families[train])
    val_disjoint_mask = np.array([f not in train_families_set for f in families[val]], dtype=bool)

    for cohort_name, rows_idx, preds_map, draws in (
        ("grouped_oof_1428", train, oof_preds, train_draws),
        ("validation_304", val, val_preds, val_draws),
    ):
        y_c = target[rows_idx]
        ids_c = ids[rows_idx]
        arm_summary = {
            arm: {
                **arm_metrics(y_c, scores),
                "matched_662_coverage": fixed_coverage_answer_summary(y_c, scores, ids_c),
            }
            for arm, scores in preds_map.items()
        }
        vs_baseline = {
            arm: {
                **paired_contrast(y_c, scores, preds_map["e563_baseline"], draws),
                "strong_high_risk_guard": strong_high_risk_guard(
                    y_c, scores, preds_map["e563_baseline"]
                ),
            }
            for arm, scores in preds_map.items()
            if arm != "e563_baseline"
        }
        vs_sample_linear = {
            arm: {
                **paired_contrast(y_c, scores, preds_map["sample_linear"], draws),
                "strong_high_risk_guard": strong_high_risk_guard(
                    y_c, scores, preds_map["sample_linear"]
                ),
            }
            for arm, scores in preds_map.items()
            if arm not in ("e563_baseline", "sample_linear")
        }
        cohorts_report[cohort_name] = {
            "slides": int(len(rows_idx)),
            "families": int(len(set(families[rows_idx]))),
            "bootstrap_draw_sha256": draw_digest(draws),
            "arm_metrics": arm_summary,
            "contrasts_vs_e563_baseline": vs_baseline,
            "contrasts_vs_sample_linear": vs_sample_linear,
        }

    val_disj_rows = val[val_disjoint_mask]
    val_disj_draws = stratified_record_draws(
        target[val_disj_rows] >= 0, families[val_disj_rows], DRAWS, SEED
    )
    cohorts_report["validation_family_disjoint"] = {
        "slides": int(len(val_disj_rows)),
        "families": int(len(set(families[val_disj_rows]))),
        "arm_metrics": {
            arm: arm_metrics(target[val_disj_rows], scores[val_disjoint_mask])
            for arm, scores in val_preds.items()
        },
        "contrasts_vs_e563_baseline": {
            arm: paired_contrast(
                target[val_disj_rows],
                scores[val_disjoint_mask],
                val_preds["e563_baseline"][val_disjoint_mask],
                val_disj_draws,
            )
            for arm, scores in val_preds.items()
            if arm != "e563_baseline"
        },
    }

    diagnostics = {
        "train_area_summary": {
            "sample_mean_mm2": float(np.mean(feat_tr["sample_area_mm2"])),
            "sample_median_mm2": float(np.median(feat_tr["sample_area_mm2"])),
            "all_fields_mean_mm2": float(np.mean(feat_tr["all_fields_area_mm2"])),
            "all_fields_median_mm2": float(np.median(feat_tr["all_fields_area_mm2"])),
            "blocks_only_mean_mm2": float(np.mean(feat_tr["blocks_only_area_mm2"])),
        },
        "e613_co_localization_train": {
            "mean_field_overlap_fraction": float(np.mean(feat_tr["e613_field_overlap_fraction"])),
            "mean_high_risk_density": float(np.mean(feat_tr["e613_high_risk_density"])),
            "mean_low_risk_density": float(np.mean(feat_tr["e613_low_risk_density"])),
            "median_ratio_hr_to_lr": float(
                np.median(
                    (feat_tr["e613_high_risk_density"] + 0.1)
                    / (feat_tr["e613_low_risk_density"] + 0.1)
                )
            ),
            "high_risk_fallback_slides": int(np.sum(feat_tr["e613_high_risk_fallback"])),
            "top100_fallback_slides": int(np.sum(feat_tr["e613_top100_fallback"])),
        },
        "e584_sharpness_train": {
            "mean_field_overlap_fraction": float(np.mean(feat_tr["e584_field_overlap_fraction"])),
            "l1_focus_floor_calibration": floor_meta,
        },
    }

    aggregate = {
        "experiment": EXPERIMENT,
        "baseline": "E563",
        "primary_cohort": "grouped_oof_1428",
        "test_inputs": [],
        "paired_family_bootstrap_draws": DRAWS,
        "paired_family_bootstrap_seed": SEED,
        "uncertainty_tau": UNCERTAINTY_TAU,
        "replay_checks": {
            "oof_max_abs_diff_vs_stored": oof_replay_delta,
            "val_max_abs_diff_vs_stored": val_replay_delta,
            "witness_diffs": witness_checks,
        },
        "inputs": {
            "e563_manifest_sha256": config["e563"]["manifest_sha256"],
            "e613_manifest_sha256": config["e613"]["manifest_sha256"],
            "fcos_receipts": fcos_receipts,
            "e584_receipts": e584_receipts,
        },
        "diagnostics": diagnostics,
        "area_scaling": area_scaling,
        "cohorts": cohorts_report,
        "elapsed_seconds": perf_counter() - started,
    }

    with TemporaryDirectory(prefix=".e629-", dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir(mode=0o700)
        write_json(stage / "aggregate.json", aggregate)
        np.savez_compressed(
            stage / "predictions.private.npz",
            train_ids=ids[train],
            val_ids=ids[val],
            **{f"oof__{k}": v for k, v in oof_preds.items()},
            **{f"val__{k}": v for k, v in val_preds.items()},
        )
        feat_table = pa.table(
            {
                "slide_id": pa.array([str(s) for s in ids], type=pa.string()),
                "split": pa.array([str(s) for s in splits], type=pa.string()),
                **{
                    col: pa.array(feat_all[col], type=pa.float64())
                    for col in columns
                },
            }
        )
        pq.write_table(feat_table, stage / "fcos-group-a-features.private.parquet")
        write_json(
            stage / "manifest.json",
            {
                "experiment": EXPERIMENT,
                "roster_sha256": ROSTER_SHA256,
                "mapping_sha256": config["data_mapping"]["sha256"],
                "artifacts": {p.name: file_digest(p) for p in sorted(stage.iterdir())},
            },
        )
        stage.rename(output)
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    os.umask(0o077)
    aggregate = run(
        json.loads(args.config.read_bytes()), args.output, args.scratch, args.threads
    )
    print(json.dumps(aggregate, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
