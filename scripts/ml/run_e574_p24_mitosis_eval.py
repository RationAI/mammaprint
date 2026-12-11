"""Evaluate P24-filtered FCOS mitotic density + L0 focus filtering on E563 (E574 stage 2).

Reads the 8 published Stage-1 MLflow shards pinned in
``configs/data/features/mitosis_fcos_x101_p24_filtered.yaml`` and evaluates:
- Primary E574 arm: residual90 + P24 carbon dust + Otsu contour + epithelium p > 0.5
- Required ablation: artefact filters without epithelium (residual90 + dust + contour)
- Denominator & epithelium-threshold sensitivities (clean tumour denominator; nonzero epi)
- Group A2 exact L0 Laplacian-variance focus filtering (per-slide bottom-10% and
  fit-fold within-format 10th-percentile floor) alone and combined with P24
- Combined A1 + A3 (sample + 3 blocks) and A1 + A4 (uncertainty-gated & Q75 hinge)

All stackers are nested 5-fold family-purged on E563 without acquisition metadata.
The test split is never listed, referenced or opened. Refuses unpublished ``<run_id>``
shard URIs.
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
import pyarrow.parquet as pq
from scipy.stats import spearmanr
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
    DRAWS,
    ROSTER_SHA256,
    SEED,
    SPLIT_COUNTS,
    TOL,
    arm_metrics,
    check_file,
    draw_digest,
    paired_contrast,
    stratified_record_draws,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e629_fcos_group_a_analysis import (
    ARM,
    FORBIDDEN_TEST_FCOS_RUN,
    POSITIVE_SCORE,
    UNCERTAINTY_TAU,
    _fit_ols_predict,
    fixed_coverage_answer_summary,
    fit_nested_arm,
    refit_e563_cohorts,
    stacker_design,
    strong_high_risk_guard,
    verify_directory_manifest,
)


EXPERIMENT = "E574"
# Stage-1 identity (checked equal to Stage-1 worker in tests/test_e574_p24_mitosis.py)
STAGE1_WORKFLOW = "e574-fcos-p24-filtered-mitosis"
SELECTION_DIGEST = "aa2737f2baa1a0377d6fd77a8c368a94ade287b5bbe14ddf3e40663500c5224d"
SHARD_URI = re.compile(r"mlflow-artifacts:/3/[a-f0-9]{32}/artifacts")
GO_DELTA_AUROC = 0.005
GRADE_POSITIVE_CONTROL_RHO = 0.245
L0_DROP_FRACTION = 0.10
L0_FORMAT_FLOOR_QUANTILE = 0.10
IO_WORKERS = 8


# ------------------------------------------------------------------ safety & loading


def refuse_unpublished_shards(shards: dict) -> None:
    if not shards or any(
        not isinstance(uri, str) or SHARD_URI.fullmatch(uri) is None
        for uri in shards.values()
    ):
        raise ValueError("E574 stage-1 shard runs are unpublished or unexpected")
    if FORBIDDEN_TEST_FCOS_RUN in json.dumps(shards, sort_keys=True):
        raise ValueError("Test FCOS run ID is forbidden")


@contextmanager
def _open_artifact(
    base_uri: str, rel_path: str, scratch: Path, expected_bytes: int | None = None
):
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


def load_stage1_shards(
    shards: dict[str, str], roster: dict, scratch: Path, workers: int = IO_WORKERS
) -> tuple[dict[str, dict], dict]:
    """Load and cryptographically verify every slide's Stage-1 fields & candidates."""
    owners: dict[str, tuple[str, dict]] = {}
    receipts: dict[str, dict] = {}
    for shard, base in sorted(shards.items(), key=lambda kv: int(kv[0])):
        with _open_artifact(base, "metadata/shard_manifest.json", scratch) as mp:
            manifest = json.loads(mp.read_bytes())
            manifest_sha = file_digest(mp)
        tags = manifest["tags"]
        if (
            tags["workflow"] != STAGE1_WORKFLOW
            or tags["selection_digest"] != SELECTION_DIGEST
            or tags["roster_sha256"] != ROSTER_SHA256
            or (tags["shard"], tags["shards"]) != (str(shard), str(len(shards)))
        ):
            raise ValueError(f"E574 stage-1 shard {shard} manifest identity mismatch")
        rows = manifest["slides"]
        for row in rows:
            sid = str(row["slide_id"])
            if sid in owners or sid not in roster or row["split"] != roster[sid]["split"]:
                raise ValueError(f"E574 shard {shard} slide {sid} overlaps or leaves roster")
            owners[sid] = (base, row)
        receipts[str(shard)] = {
            "run_id": manifest.get("run_id"),
            "slides": len(rows),
            "shard_manifest_sha256": manifest_sha,
        }
    if set(owners) != set(roster):
        raise ValueError("E574 stage-1 shards do not cover the exact development roster")

    def one(sid: str) -> dict:
        base, row = owners[sid]
        with _open_artifact(
            base, f"fields/{sid}.parquet", scratch, row["fields_bytes"]
        ) as fp:
            if file_digest(fp) != row["fields_sha256"]:
                raise ValueError(f"Fields SHA-256 mismatch on {sid}")
            ft = pq.read_table(fp)
        with _open_artifact(
            base, f"candidates/{sid}.parquet", scratch, row["candidates_bytes"]
        ) as cp:
            if file_digest(cp) != row["candidates_sha256"]:
                raise ValueError(f"Candidates SHA-256 mismatch on {sid}")
            ct = pq.read_table(cp)
        return {
            "source_format": str(row["source_format"]),
            "fields": {name: ft[name].to_numpy() for name in ft.column_names},
            "candidates": {name: ct[name].to_numpy() for name in ct.column_names},
            "masks": row.get("masks", {}),
        }

    slides = sorted(roster)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        loaded = dict(zip(slides, pool.map(one, slides), strict=True))
    return loaded, receipts


# ------------------------------------------------------------------ density & attrition


def slide_densities_and_attrition(slide_data: dict) -> tuple[dict[str, float], dict[str, int], dict]:
    """Compute all E574 + A2-L0 slide densities and exact candidate attrition counts."""
    f = slide_data["fields"]
    c = slide_data["candidates"]
    n_fields = len(f["x0"])

    read_ok = f["read_ok"].astype(bool) & (f["cancer_mm2"] > 0)
    sample_ok = f["sample"].astype(bool) & read_ok
    all_ok = (f["sample"].astype(bool) | (f["block"] >= 0)) & read_ok

    det_field = c["field"].astype(np.int64)
    pos_base = (c["score"] > POSITIVE_SCORE) & c["in_cancer"].astype(bool)
    p_res = c["pass_residual"].astype(bool)
    p_dust = c["pass_dust"].astype(bool)
    p_cont = c["pass_contour"].astype(bool)
    p_epi127 = c["pass_epithelium_gt127"].astype(bool)
    p_epinz = c["pass_epithelium_nonzero"].astype(bool)

    p_art = p_res & p_dust & p_cont
    p_full127 = p_art & p_epi127
    p_fullnz = p_art & p_epinz

    def field_counts(mask_det: np.ndarray) -> np.ndarray:
        if not len(det_field) or not mask_det.any():
            return np.zeros(n_fields, dtype=np.int64)
        return np.bincount(det_field[mask_det], minlength=n_fields).astype(np.int64)

    cnt_orig = field_counts(pos_base)
    cnt_res = field_counts(pos_base & p_res)
    cnt_art = field_counts(pos_base & p_art)
    cnt_full127 = field_counts(pos_base & p_full127)
    cnt_fullnz = field_counts(pos_base & p_fullnz)

    def density(counts: np.ndarray, areas: np.ndarray, fmask: np.ndarray, fallback: float = 0.0) -> tuple[float, float, int]:
        a = float(areas[fmask].sum())
        if a <= 0:
            return fallback, 0.0, 1
        return float(counts[fmask].sum()) / a, a, 0

    d_orig, a_orig, _ = density(cnt_orig, f["cancer_mm2"], sample_ok)
    d_res, a_res, fb_res = density(cnt_res, f["clean_cancer_mm2"], sample_ok, fallback=d_orig)
    d_art, _, _ = density(cnt_art, f["clean_cancer_mm2"], sample_ok, fallback=d_orig)
    d_p24_full, a_epi127, fb_epi127 = density(
        cnt_full127, f["epi_gt127_clean_cancer_mm2"], sample_ok, fallback=0.0
    )
    d_p24_clean_denom, _, _ = density(
        cnt_full127, f["clean_cancer_mm2"], sample_ok, fallback=0.0
    )
    d_p24_nz, a_epinz, fb_epinz = density(
        cnt_fullnz, f["epi_nonzero_clean_cancer_mm2"], sample_ok, fallback=0.0
    )
    d_p24_all, a_p24_all, _ = density(
        cnt_full127, f["epi_gt127_clean_cancer_mm2"], all_ok, fallback=d_p24_full
    )

    # Exact L0 Laplacian variance focus filtering (bottom-10% per slide, sample fields)
    s_idx = np.flatnonzero(sample_ok)
    lap = f["laplacian_variance_l0"][s_idx]
    l0_ok = f["l0_read_ok"].astype(bool)[s_idx] & np.isfinite(lap)
    med_lap = float(np.median(lap[l0_ok])) if l0_ok.any() else 0.0
    lap_filled = np.where(l0_ok, lap, med_lap)

    n_s = len(s_idx)
    k_drop = int(math.floor(L0_DROP_FRACTION * n_s))
    if n_s > 0 and 0 < k_drop < n_s:
        order = np.lexsort((f["y0"][s_idx], f["x0"][s_idx], lap_filled))
        keep_focus = np.zeros(n_fields, dtype=bool)
        keep_focus[s_idx[order[k_drop:]]] = True
    else:
        keep_focus = sample_ok

    d_l0_drop10, _, _ = density(cnt_orig, f["cancer_mm2"], keep_focus, fallback=d_orig)
    d_p24_l0_drop10, _, _ = density(
        cnt_full127, f["epi_gt127_clean_cancer_mm2"], keep_focus, fallback=d_p24_full
    )

    # Candidate attrition on sample positive in_cancer candidates
    if len(det_field):
        in_sample = sample_ok[det_field] & pos_base
    else:
        in_sample = np.zeros(0, dtype=bool)
    n_pos = int(in_sample.sum())
    attrition = {
        "orig_positives": n_pos,
        # Independent drops
        "indep_drop_residual": int((in_sample & ~p_res).sum()),
        "indep_drop_dust": int((in_sample & ~p_dust).sum()),
        "indep_drop_contour": int((in_sample & ~p_cont).sum()),
        "indep_drop_epi_gt127": int((in_sample & ~p_epi127).sum()),
        "indep_drop_epi_nonzero": int((in_sample & ~p_epinz).sum()),
        # Sequential drops (residual -> dust -> contour -> epithelium p > 0.5)
        "seq_kept_residual": int((in_sample & p_res).sum()),
        "seq_kept_dust": int((in_sample & p_res & p_dust).sum()),
        "seq_kept_artefact": int((in_sample & p_art).sum()),
        "seq_kept_p24_full": int((in_sample & p_full127).sum()),
        "seq_kept_p24_nz": int((in_sample & p_fullnz).sum()),
    }

    scalars = {
        "fcos_unfiltered": d_orig,
        "fcos_residual90_only": d_res,
        "fcos_artefact_filtered": d_art,
        "fcos_p24_full": d_p24_full,
        "fcos_p24_full_on_clean_tumour": d_p24_clean_denom,
        "fcos_p24_full_nonzero_epi": d_p24_nz,
        "fcos_l0_focus_drop10": d_l0_drop10,
        "fcos_p24_plus_l0_focus": d_p24_l0_drop10,
        "fcos_p24_all_fields": d_p24_all,
        "orig_area_mm2": a_orig,
        "res90_area_mm2": a_res,
        "epi127_clean_area_mm2": a_epi127,
        "epinz_clean_area_mm2": a_epinz,
        "p24_all_area_mm2": a_p24_all,
        "median_laplacian_l0": med_lap,
        "fallback_res90": float(fb_res),
        "fallback_epi127": float(fb_epi127),
        "fallback_epinz": float(fb_epinz),
    }
    l0_arrays = {
        "pos": cnt_orig[s_idx],
        "area": f["cancer_mm2"][s_idx],
        "lap": lap_filled,
        "format": slide_data["source_format"],
    }
    return scalars, attrition, l0_arrays


def fit_within_format_l0_floor(
    train_l0: list[dict],
    val_l0: list[dict],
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
    """Fit-fold-only within-format 10th-percentile L0 Laplacian floor (MRXS vs TIFF)."""

    def floors_for(items: list[dict]) -> dict[str, float]:
        by_fmt: dict[str, list[np.ndarray]] = {}
        for it in items:
            by_fmt.setdefault(it["format"], []).append(it["lap"])
        global_vals = np.concatenate([it["lap"] for it in items])
        global_floor = (
            float(np.quantile(global_vals, L0_FORMAT_FLOOR_QUANTILE))
            if len(global_vals)
            else 0.0
        )
        out = {"_global": global_floor}
        for fmt, arrs in by_fmt.items():
            joined = np.concatenate(arrs)
            out[fmt] = (
                float(np.quantile(joined, L0_FORMAT_FLOOR_QUANTILE))
                if len(joined)
                else global_floor
            )
        return out

    def apply_floors(
        items: list[dict], floor_map: dict[str, float], fallback: np.ndarray
    ) -> tuple[np.ndarray, int]:
        out = np.empty(len(items), dtype=np.float64)
        fbs = 0
        for i, it in enumerate(items):
            fl = floor_map.get(it["format"], floor_map["_global"])
            keep = it["lap"] >= fl
            a = float(it["area"][keep].sum()) if keep.any() else 0.0
            if a <= 0:
                out[i] = float(fallback[i])
                fbs += 1
            else:
                out[i] = float(it["pos"][keep].sum()) / a
        return out, fbs

    oof = np.full(len(target_train), np.nan, dtype=np.float64)
    meta_floors = {}
    for fold, (fit, held, inner_h1, outer_h1) in sorted(outer_cache.items()):
        fmap = floors_for([train_l0[i] for i in fit])
        meta_floors[f"fold_{fold}"] = fmap
        d_fit, _ = apply_floors([train_l0[i] for i in fit], fmap, fallback_train[fit])
        d_held, _ = apply_floors([train_l0[i] for i in held], fmap, fallback_train[held])
        xf, xe = stacker_design(
            "linear",
            inner_h1,
            outer_h1,
            {"x": np.log1p(d_fit)},
            {"x": np.log1p(d_held)},
        )
        oof[held] = _fit_ols_predict(xf, target_train[fit], xe)

    fmap_v = floors_for([train_l0[i] for i in val_fit_local])
    meta_floors["val_fit"] = fmap_v
    d_pv, _ = apply_floors(
        [train_l0[i] for i in val_fit_local], fmap_v, fallback_train[val_fit_local]
    )
    d_val, val_fb = apply_floors(val_l0, fmap_v, fallback_val)
    xf_v, xe_v = stacker_design(
        "linear",
        val_fit_inner_h1,
        val_h1,
        {"x": np.log1p(d_pv)},
        {"x": np.log1p(d_val)},
    )
    val_pred = _fit_ols_predict(xf_v, target_all[val_fit_global], xe_v)
    return oof, val_pred, {"floors_by_format": meta_floors, "val_fallbacks": val_fb}


def go_decision(contrast_vs_baseline: dict) -> dict:
    """Exact E574 Go rule on grouped OOF vs E563 baseline."""
    checks = {
        "delta_auroc_at_least_0.005": bool(
            contrast_vs_baseline["delta_auroc"] >= GO_DELTA_AUROC
        ),
        "delta_auroc_ci_above_0": bool(
            contrast_vs_baseline["delta_auroc_ci"][0] > 0.0
        ),
        "index_mae_not_worse": bool(
            contrast_vs_baseline["delta_index_mae"] <= 0.0
        ),
        "strong_high_risk_misses_not_increased": bool(
            contrast_vs_baseline["delta_strong_high_risk_misses"] <= 0
        ),
    }
    return {"go": all(checks.values()), "checks": checks}


# ------------------------------------------------------------------ main runner


def run(config: dict, output: Path, scratch: Path, threads: int = 4) -> dict:
    if output.exists() or not output.parent.is_dir() or not scratch.is_dir():
        raise ValueError("Use a new output directory and existing parent/scratch directories")
    refuse_unpublished_shards(config["p24_shards"]["shards"])
    started = perf_counter()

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
    with np.load(e563_paths[f"pooled-{ARM}.private.npz"], allow_pickle=False) as pooled_npz:
        if not np.array_equal(pooled_npz["slide_ids"], ids):
            raise ValueError("E563 pooled slide IDs differ from pinned roster")
        h1_features = pooled_npz["features"].astype(np.float64)
    with np.load(e563_paths["predictions.private.npz"], allow_pickle=False) as pred_npz:
        stored_oof = pred_npz[f"{ARM}__grouped_oof_1428"].astype(np.float64)
        stored_val = pred_npz[f"{ARM}__validation_304"].astype(np.float64)

    with threadpool_limits(limits=threads, user_api="blas"):
        e563_replayed, outer_cache = refit_e563_cohorts(
            h1_features, target, families, folds, train, val
        )
    oof_replay_delta = float(np.max(np.abs(e563_replayed["grouped_oof_1428"] - stored_oof)))
    val_replay_delta = float(np.max(np.abs(e563_replayed["validation_304"] - stored_val)))
    if max(oof_replay_delta, val_replay_delta) > TOL:
        raise ValueError("Refitted E563 scores differ from stored predictions")

    witness = config["expected_baseline"]
    witness_checks = {}
    for cohort_name, rows, scores in (
        ("grouped_oof_1428", train, e563_replayed["grouped_oof_1428"]),
        ("validation_304", val, e563_replayed["validation_304"]),
    ):
        measured = arm_metrics(target[rows], scores)
        diffs = {
            k: abs(measured[k] - witness[cohort_name][k])
            for k in ("auroc", "index_mae", "strong_high_risk_misses")
        }
        if max(diffs.values()) > TOL:
            raise ValueError(f"E563 witness mismatch on {cohort_name}: {diffs}")
        witness_checks[cohort_name] = diffs

    train_pos = {int(g): pos for pos, g in enumerate(train)}
    val_fit_global = e563_replayed["val_fit_indices"]
    val_fit_local = np.array([train_pos[int(g)] for g in val_fit_global], dtype=np.int64)
    val_fit_inner_h1 = e563_replayed["val_fit_inner_h1"]

    # Load verified Stage-1 shards
    stage1_slides, shard_receipts = load_stage1_shards(
        config["p24_shards"]["shards"], roster, scratch
    )

    scalars_list, attr_list, l0_list = [], [], []
    for sid in ids:
        sc, at, l0 = slide_densities_and_attrition(stage1_slides[str(sid)])
        scalars_list.append(sc)
        attr_list.append(at)
        l0_list.append(l0)

    cols = sorted(scalars_list[0])
    feat_all = {c: np.array([r[c] for r in scalars_list], dtype=np.float64) for c in cols}
    feat_tr = {c: arr[train] for c, arr in feat_all.items()}
    feat_va = {c: arr[val] for c, arr in feat_all.items()}

    def l1p(arr: np.ndarray) -> np.ndarray:
        return np.log1p(np.maximum(arr, 0.0))

    arm_specs: dict[str, tuple[str, dict[str, np.ndarray], dict[str, np.ndarray]]] = {
        "fcos_unfiltered": ("linear", {"x": l1p(feat_tr["fcos_unfiltered"])}, {"x": l1p(feat_va["fcos_unfiltered"])}),
        "fcos_residual90_only": ("linear", {"x": l1p(feat_tr["fcos_residual90_only"])}, {"x": l1p(feat_va["fcos_residual90_only"])}),
        "fcos_artefact_filtered": ("linear", {"x": l1p(feat_tr["fcos_artefact_filtered"])}, {"x": l1p(feat_va["fcos_artefact_filtered"])}),
        "fcos_p24_full": ("linear", {"x": l1p(feat_tr["fcos_p24_full"])}, {"x": l1p(feat_va["fcos_p24_full"])}),
        "fcos_p24_full_on_clean_tumour": ("linear", {"x": l1p(feat_tr["fcos_p24_full_on_clean_tumour"])}, {"x": l1p(feat_va["fcos_p24_full_on_clean_tumour"])}),
        "fcos_p24_full_nonzero_epi": ("linear", {"x": l1p(feat_tr["fcos_p24_full_nonzero_epi"])}, {"x": l1p(feat_va["fcos_p24_full_nonzero_epi"])}),
        "fcos_l0_focus_drop10": ("linear", {"x": l1p(feat_tr["fcos_l0_focus_drop10"])}, {"x": l1p(feat_va["fcos_l0_focus_drop10"])}),
        "fcos_p24_plus_l0_focus": ("linear", {"x": l1p(feat_tr["fcos_p24_plus_l0_focus"])}, {"x": l1p(feat_va["fcos_p24_plus_l0_focus"])}),
        "fcos_p24_all_fields": ("linear", {"x": l1p(feat_tr["fcos_p24_all_fields"])}, {"x": l1p(feat_va["fcos_p24_all_fields"])}),
        "fcos_p24_uncertainty_gated": ("uncertainty_gated", {"x": l1p(feat_tr["fcos_p24_full"])}, {"x": l1p(feat_va["fcos_p24_full"])}),
        "fcos_p24_hinge_q75": ("hinge_q75", {"x": l1p(feat_tr["fcos_p24_full"])}, {"x": l1p(feat_va["fcos_p24_full"])}),
    }

    oof_preds: dict[str, np.ndarray] = {"e563_baseline": e563_replayed["grouped_oof_1428"]}
    val_preds: dict[str, np.ndarray] = {"e563_baseline": e563_replayed["validation_304"]}
    for arm_name, (mode, at, av) in arm_specs.items():
        op, vp = fit_nested_arm(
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
        oof_preds[arm_name] = op
        val_preds[arm_name] = vp

    oof_wf, val_wf, wf_meta = fit_within_format_l0_floor(
        [l0_list[i] for i in train],
        [l0_list[i] for i in val],
        feat_tr["fcos_unfiltered"],
        feat_va["fcos_unfiltered"],
        target[train],
        outer_cache,
        val_fit_local,
        val_fit_inner_h1,
        e563_replayed["validation_304"],
        target,
        val_fit_global,
    )
    oof_preds["fcos_l0_focus_within_format"] = oof_wf
    val_preds["fcos_l0_focus_within_format"] = val_wf

    # Attrition summary per split (no slide IDs)
    attrition_summary = {}
    for sp_name, idxs in (("train", train), ("val", val)):
        totals = {
            k: int(sum(attr_list[i][k] for i in idxs)) for k in attr_list[0]
        }
        n0 = max(1, totals["orig_positives"])
        attrition_summary[sp_name] = {
            "counts": totals,
            "independent_drop_fraction": {
                k.removeprefix("indep_drop_"): totals[k] / n0
                for k in totals
                if k.startswith("indep_drop_")
            },
            "sequential_kept_fraction": {
                k.removeprefix("seq_kept_"): totals[k] / n0
                for k in totals
                if k.startswith("seq_kept_")
            },
        }

    # Optional positive control against recorded histological grade if supplied
    grade_control: dict = {"status": "not_mounted_on_cluster"}
    if grade_spec := config.get("grade_table"):
        grade_path = check_file(grade_spec)
        import csv

        grades_by_id = {}
        with grade_path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                grades_by_id[row["slide_id"].strip()] = float(row["grade"])
        idx_g = [pos for pos, g_i in enumerate(train) if str(ids[g_i]) in grades_by_id]
        g_vals = np.array([grades_by_id[str(ids[train[pos]])] for pos in idx_g])
        rho_orig = float(spearmanr(feat_tr["fcos_unfiltered"][idx_g], g_vals).statistic)
        rho_p24 = float(spearmanr(feat_tr["fcos_p24_full"][idx_g], g_vals).statistic)
        rho_art = float(spearmanr(feat_tr["fcos_artefact_filtered"][idx_g], g_vals).statistic)
        grade_control = {
            "status": "evaluated",
            "graded_train_slides": len(idx_g),
            "spearman_rho_unfiltered": rho_orig,
            "spearman_rho_artefact_filtered": rho_art,
            "spearman_rho_p24_full": rho_p24,
            "passes_positive_control_ge_0.245": bool(rho_p24 >= GRADE_POSITIVE_CONTROL_RHO),
        }

    train_draws = stratified_record_draws(target[train] >= 0, families[train], DRAWS, SEED)
    val_draws = stratified_record_draws(target[val] >= 0, families[val], DRAWS, SEED)
    cohorts_report = {}
    for cohort_name, rows_idx, preds_map, draws in (
        ("grouped_oof_1428", train, oof_preds, train_draws),
        ("validation_304", val, val_preds, val_draws),
    ):
        y_c = target[rows_idx]
        ids_c = ids[rows_idx]
        cohorts_report[cohort_name] = {
            "slides": int(len(rows_idx)),
            "families": int(len(set(families[rows_idx]))),
            "bootstrap_draw_sha256": draw_digest(draws),
            "arm_metrics": {
                arm: {
                    **arm_metrics(y_c, sc),
                    "matched_662_coverage": fixed_coverage_answer_summary(y_c, sc, ids_c),
                }
                for arm, sc in preds_map.items()
            },
            "contrasts_vs_e563_baseline": {
                arm: {
                    **paired_contrast(y_c, sc, preds_map["e563_baseline"], draws),
                    "strong_high_risk_guard": strong_high_risk_guard(
                        y_c, sc, preds_map["e563_baseline"]
                    ),
                }
                for arm, sc in preds_map.items()
                if arm != "e563_baseline"
            },
            "contrasts_vs_fcos_unfiltered": {
                arm: {
                    **paired_contrast(y_c, sc, preds_map["fcos_unfiltered"], draws),
                    "strong_high_risk_guard": strong_high_risk_guard(
                        y_c, sc, preds_map["fcos_unfiltered"]
                    ),
                }
                for arm, sc in preds_map.items()
                if arm not in ("e563_baseline", "fcos_unfiltered")
            },
        }

    # Family-disjoint validation sensitivity
    train_fams = set(families[train])
    disj_mask = np.array([f not in train_fams for f in families[val]], dtype=bool)
    val_disj = val[disj_mask]
    disj_draws = stratified_record_draws(
        target[val_disj] >= 0, families[val_disj], DRAWS, SEED
    )
    cohorts_report["validation_family_disjoint"] = {
        "slides": int(len(val_disj)),
        "families": int(len(set(families[val_disj]))),
        "arm_metrics": {
            arm: arm_metrics(target[val_disj], sc[disj_mask])
            for arm, sc in val_preds.items()
        },
        "contrasts_vs_e563_baseline": {
            arm: paired_contrast(
                target[val_disj],
                sc[disj_mask],
                val_preds["e563_baseline"][disj_mask],
                disj_draws,
            )
            for arm, sc in val_preds.items()
            if arm != "e563_baseline"
        },
    }

    primary_contrasts = cohorts_report["grouped_oof_1428"]["contrasts_vs_e563_baseline"]
    go_rules = {arm: go_decision(c) for arm, c in primary_contrasts.items()}

    aggregate = {
        "experiment": EXPERIMENT,
        "baseline": "E563",
        "primary_arm": "fcos_p24_full",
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
        "stage1_receipts": shard_receipts,
        "candidate_attrition": attrition_summary,
        "l0_within_format_calibration": wf_meta,
        "grade_positive_control": grade_control,
        "go_rule_primary_p24_full": go_rules["fcos_p24_full"],
        "go_rules_by_arm": go_rules,
        "cohorts": cohorts_report,
        "elapsed_seconds": perf_counter() - started,
    }

    with TemporaryDirectory(prefix=".e574-", dir=output.parent) as tmp:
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
                **{c: pa.array(feat_all[c], type=pa.float64()) for c in cols},
            }
        )
        pq.write_table(feat_table, stage / "e574-p24-features.private.parquet")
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
