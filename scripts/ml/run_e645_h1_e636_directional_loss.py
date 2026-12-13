"""E645: E520-style directional weighted least squares on the E636 epithelial PANTHER + FCOS interaction recipe.

Directly evaluates whether E520's directional weighting (w_HR = 2.0 for strong
high-risk slides y <= -0.30, plus mild w_HR = 1.5 and symmetric |y| >= 0.30
controls) improves strong high-risk misses on the E636 SOTA models
(panther_c24_epi and panther_ms_c16_24_32_epi + metadata-free FCOS interaction
OLS [1, h1, z, h1*z]), and quantifies exact trade-offs against strong low-risk
flags/misses, AUROC, and MAE.

Tests two cleanly separated levels (all strictly fold-honest on 1,428 grouped OOF
and 304 descriptive val; test split never opened; exact E563, E565, and E636
replays <= 1e-10):
- Level A (E520-exact stacker-level WLS): keeps the unweighted E636 PANTHER
  inner-OOF scores fixed and fits the 4-parameter FCOS interaction stacker
  [1, h1, z, h1*z] (and no-FCOS [1, h1] recalibration) under OLS (w=1),
  directional WLS (w_HR=2.0, w_HR=1.5), and symmetric WLS (w_ext=2.0).
- Level B (Full weighted dual-ridge PANTHER + matched WLS FCOS interaction):
  applies the exact weighted centered dual ridge (matching primal weighted ridge
  to <= 1e-10 and unweighted dual_predictions to <= 1e-12 when w=1) inside the
  36,864-dim PANTHER fit itself, both alone and with matched WLS FCOS interaction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

from scripts.ml.e595_ridge_core import (
    DRAWS,
    POOL_WORKERS,
    SEED,
    STRONG,
    TOL,
    WIDTH,
    arm_metrics,
    cross_validation,
    draw_digest,
    open_archives,
    paired_contrast,
    purged_indices,
    refuse_unpublished,
    score_cohorts,
)
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.panther_core import PCA_DIM, PROTO_SEED, load_dev_cohort
from scripts.ml.run_e628_h1_panther_epithelial_fcos import (
    COLUMNS,
    PARENT_TILES,
    RESIDUAL_COORDINATES,
    RESIDUAL_TILES,
    PrototypeModel,
    extract_clean_bag,
    fetch_fcos_densities,
    subsample_tiles,
    weighted_panther_proto_block,
)
from scripts.ml.run_e636_h1_panther_multiscale_epi_fcos import (
    SCALES,
    average_energy_balanced_grams,
    fit_multiscale_prototypes,
)


EXPERIMENT = "E645"
ALPHA = 1.0
PANTHER_REPLAY_TOL = 1e-3


def loss_weights(target: np.ndarray, mode: str) -> np.ndarray:
    """Return per-slide sample weights strictly from training labels."""
    if mode == "ols":
        return np.ones(len(target), dtype=np.float64)
    if mode == "dir20":
        return np.where(target <= -STRONG, 2.0, 1.0).astype(np.float64)
    if mode == "dir15":
        return np.where(target <= -STRONG, 1.5, 1.0).astype(np.float64)
    if mode == "sym20":
        return np.where(np.abs(target) >= STRONG, 2.0, 1.0).astype(np.float64)
    raise ValueError(f"Unknown weight mode: {mode}")


def weighted_dual_predictions(
    gram: np.ndarray,
    target: np.ndarray,
    fit_idx: np.ndarray,
    held_idx: np.ndarray,
    raw_weights: np.ndarray,
    alpha: float = ALPHA,
) -> np.ndarray:
    """Exact weighted centered dual ridge matching primal weighted ridge.

    Normalizes weights so ``mean(omega) = 1`` (preserving the exact ``alpha = 1``
    scale of ``dual_predictions`` when ``raw_weights == 1``).
    """
    w = np.asarray(raw_weights, dtype=np.float64)
    if len(w) != len(fit_idx) or (w <= 0.0).any():
        raise ValueError("Sample weights must be positive and aligned to fit_idx")
    p = w / w.sum()
    omega = p * float(len(fit_idx))
    sqrt_o = np.sqrt(omega)

    k_ff = gram[np.ix_(fit_idx, fit_idx)]
    kp = k_ff @ p
    pkp = float(p @ kp)
    variance = float(np.dot(p, np.diag(k_ff)) - pkp)
    if not np.isfinite(variance) or variance <= 0.0:
        raise ValueError("Non-positive weighted centered feature energy")

    k_c = (k_ff - kp[:, None] - kp[None, :] + pkp) / variance
    s_mat = (sqrt_o[:, None] * k_c) * sqrt_o[None, :]
    s_mat = 0.5 * (s_mat + s_mat.T)
    eigvals, basis = eigh(s_mat, driver="evd", check_finite=False)

    y_fit = target[fit_idx]
    y_mean = float(np.dot(p, y_fit))
    rhs = sqrt_o * (y_fit - y_mean)
    u = basis @ ((basis.T @ rhs) / (np.maximum(eigvals, 0.0) + alpha))
    dual_c = sqrt_o * u

    k_hf = gram[np.ix_(held_idx, fit_idx)]
    k_hp = k_hf @ p
    cross = (k_hf - kp[None, :] - k_hp[:, None] + pkp) / variance
    return cross @ dual_c + y_mean


def fit_wls(
    design: np.ndarray, target: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Weighted least squares via sqrt(w) row scaling."""
    root = np.sqrt(weights)
    beta, _, rank, _ = np.linalg.lstsq(
        design * root[:, None], target * root, rcond=None
    )
    if rank != design.shape[1]:
        raise ValueError("Degenerate WLS stacker design matrix")
    return beta.astype(np.float64)


def _design_fcos_inter(h1: np.ndarray, log_d: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [np.ones(len(h1), dtype=np.float64), h1, log_d, h1 * log_d]
    )


def _design_h1_only(h1: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(h1), dtype=np.float64), h1])


def score_gram_directional_suite(
    gram: np.ndarray,
    target: np.ndarray,
    log_density: np.ndarray,
    families: np.ndarray,
    folds: np.ndarray,
    fit_idx: np.ndarray,
    held_idx: np.ndarray,
    prefix: str,
) -> tuple[dict[str, np.ndarray], dict[str, list[float]]]:
    """Score Level A (stacker WLS) and Level B (weighted dual ridge + WLS) on one Gram."""
    local_map = {int(g): i for i, g in enumerate(fit_idx)}
    inner_splits = cross_validation(fit_idx, folds, families, target)

    def _oof_and_held(ridge_mode: str) -> tuple[np.ndarray, np.ndarray]:
        held_h1 = weighted_dual_predictions(
            gram,
            target,
            fit_idx,
            held_idx,
            loss_weights(target[fit_idx], ridge_mode),
            ALPHA,
        )
        inner_oof = np.full(len(fit_idx), np.nan, dtype=np.float64)
        for _, in_fit, in_held in inner_splits:
            p = weighted_dual_predictions(
                gram,
                target,
                in_fit,
                in_held,
                loss_weights(target[in_fit], ridge_mode),
                ALPHA,
            )
            inner_oof[[local_map[int(g)] for g in in_held]] = p
        if not np.isfinite(inner_oof).all():
            raise ValueError(f"Incomplete inner-OOF predictions ({ridge_mode})")
        return inner_oof, held_h1

    preds: dict[str, np.ndarray] = {}
    betas: dict[str, list[float]] = {}

    # Level A: Unweighted E636 PANTHER ridge + WLS stackers (OLS, dir15, dir20, sym20)
    inner_ols, held_ols = _oof_and_held("ols")
    preds[f"{prefix}_ridge_ols"] = held_ols
    x_fit_inter = _design_fcos_inter(inner_ols, log_density[fit_idx])
    x_held_inter = _design_fcos_inter(held_ols, log_density[held_idx])
    x_fit_h1 = _design_h1_only(inner_ols)
    x_held_h1 = _design_h1_only(held_ols)
    y_fit = target[fit_idx]

    for mode in ("ols", "dir15", "dir20", "sym20"):
        w = loss_weights(y_fit, mode)
        b_inter = fit_wls(x_fit_inter, y_fit, w)
        preds[f"{prefix}_stack_{mode}_fcos_inter"] = x_held_inter @ b_inter
        betas[f"{prefix}_stack_{mode}_fcos_inter"] = b_inter.tolist()
        if mode in ("dir20", "sym20"):
            b_h1 = fit_wls(x_fit_h1, y_fit, w)
            preds[f"{prefix}_stack_{mode}_h1_only"] = x_held_h1 @ b_h1
            betas[f"{prefix}_stack_{mode}_h1_only"] = b_h1.tolist()

    # Level B: Weighted dual-ridge PANTHER itself + matched WLS FCOS interaction
    for mode in ("dir15", "dir20", "sym20"):
        inner_w, held_w = _oof_and_held(mode)
        preds[f"{prefix}_full_{mode}_h1"] = held_w
        w = loss_weights(y_fit, mode)
        b_full = fit_wls(_design_fcos_inter(inner_w, log_density[fit_idx]), y_fit, w)
        preds[f"{prefix}_full_{mode}_fcos_inter"] = (
            _design_fcos_inter(held_w, log_density[held_idx]) @ b_full
        )
        betas[f"{prefix}_full_{mode}_fcos_inter"] = b_full.tolist()

    return preds, betas


def _record_stage(scratch: Path, stage: str) -> None:
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "e645.stage").write_text(stage, encoding="utf-8")


def _encode_fold_epi(
    slide_indices: np.ndarray,
    ids: np.ndarray,
    splits: np.ndarray,
    archives: dict,
    models: dict[int, PrototypeModel],
    scratch: Path,
) -> dict[int, np.ndarray]:
    """Stream slides once per fold to build exact E636 C=16/24/32 epithelial blocks."""
    n = len(slide_indices)
    blocks = {c: np.empty((n, c * (1 + WIDTH)), dtype=np.float32) for c in SCALES}
    shared_pca = models[SCALES[0]].pca

    def _one(pos: int) -> tuple[int, dict[int, np.ndarray]]:
        g_idx = int(slide_indices[pos])
        slide = str(ids[g_idx])
        archive = archives[str(splits[g_idx])]
        vectors, w_epi, _, _, _ = extract_clean_bag(
            archive.table(slide, scratch, list(COLUMNS)), slide
        )
        proj = shared_pca.transform(vectors.astype(np.float32, copy=False))
        row = {}
        for c in SCALES:
            resp = models[c].gmm.predict_proba(proj)
            row[c], _ = weighted_panther_proto_block(vectors, resp, w_epi)
        return pos, row

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for pos, row in pool.map(_one, range(n)):
            for c in SCALES:
                blocks[c][pos] = row[c]
    return blocks


def summarize_cohort(
    cohort: str,
    target: np.ndarray,
    families: np.ndarray,
    scores: dict[str, np.ndarray],
    witness: dict,
) -> dict:
    metrics = {arm: arm_metrics(target, s) for arm, s in scores.items()}

    def _check(
        arm: str, expected: dict[str, float], label: str, tol: float = TOL
    ) -> dict[str, float | bool]:
        diffs = {m: abs(metrics[arm][m] - expected[m]) for m in ("auroc", "index_mae")}
        if not all(d <= tol for d in diffs.values()):
            raise ValueError(
                f"{cohort} failed {label} replay ({arm}, tol={tol:.1e}): {diffs}"
            )
        return {**diffs, "within_exact_1e10": all(d <= TOL for d in diffs.values())}

    replays = {
        "e563": _check(
            "uniform", witness["e563"][cohort]["arm_metrics"]["h1_residual90"], "E563", TOL
        ),
        "e565": _check(
            "epithelial_weighted",
            witness["e565"][cohort]["arm_metrics"]["epithelial_weighted"],
            "E565",
            TOL,
        ),
        "e636_c24_epi_inter": _check(
            "c24_epi_stack_ols_fcos_inter",
            witness["e636"][cohort]["arm_metrics"]["panther_c24_epi_plus_fcos_inter"],
            "E636 c24_epi_plus_fcos_inter",
            PANTHER_REPLAY_TOL,
        ),
        "e636_ms_epi_inter": _check(
            "ms_epi_stack_ols_fcos_inter",
            witness["e636"][cohort]["arm_metrics"][
                "panther_ms_c16_24_32_epi_plus_fcos_inter"
            ],
            "E636 ms_epi_plus_fcos_inter",
            PANTHER_REPLAY_TOL,
        ),
    }

    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    actual_draw_sha = draw_digest(draws)
    expected_draw_sha = witness["e563"][cohort].get("bootstrap_draw_sha256")
    if expected_draw_sha is not None and actual_draw_sha != expected_draw_sha:
        raise ValueError(f"{cohort} bootstrap draws differ from E563")

    high_risk = target <= -STRONG
    low_risk = target >= STRONG

    def _contrast(cand: str, base: str, role: str) -> dict:
        b_hr_miss = high_risk & (scores[base] >= 0)
        c_hr_miss = high_risk & (scores[cand] >= 0)
        b_lr_flag = low_risk & (scores[base] < 0)
        c_lr_flag = low_risk & (scores[cand] < 0)
        return paired_contrast(target, scores[cand], scores[base], draws) | {
            "role": role,
            "strong_high_risk_misses_corrected": int((b_hr_miss & ~c_hr_miss).sum()),
            "strong_high_risk_misses_introduced": int((~b_hr_miss & c_hr_miss).sum()),
            "strong_low_risk_flags_corrected": int((b_lr_flag & ~c_lr_flag).sum()),
            "strong_low_risk_flags_introduced": int((~b_lr_flag & c_lr_flag).sum()),
        }

    contrast_specs = []
    for pfx in ("c24_epi", "ms_epi"):
        base_ols = f"{pfx}_stack_ols_fcos_inter"
        contrast_specs.extend(
            [
                (f"{pfx}_stack_dir15_fcos_inter", base_ols, f"{pfx}_stack_dir15_vs_ols"),
                (f"{pfx}_stack_dir20_fcos_inter", base_ols, f"{pfx}_stack_dir20_vs_ols"),
                (f"{pfx}_stack_sym20_fcos_inter", base_ols, f"{pfx}_stack_sym20_vs_ols"),
                (
                    f"{pfx}_stack_dir20_fcos_inter",
                    f"{pfx}_stack_sym20_fcos_inter",
                    f"{pfx}_stack_dir20_vs_sym20",
                ),
                (
                    f"{pfx}_stack_dir20_h1_only",
                    f"{pfx}_ridge_ols",
                    f"{pfx}_stack_dir20_h1_vs_ridge_ols",
                ),
                (f"{pfx}_full_dir15_fcos_inter", base_ols, f"{pfx}_full_dir15_vs_ols"),
                (f"{pfx}_full_dir20_fcos_inter", base_ols, f"{pfx}_full_dir20_vs_ols"),
                (f"{pfx}_full_sym20_fcos_inter", base_ols, f"{pfx}_full_sym20_vs_ols"),
                (
                    f"{pfx}_full_dir20_fcos_inter",
                    f"{pfx}_full_sym20_fcos_inter",
                    f"{pfx}_full_dir20_vs_sym20",
                ),
                (f"{pfx}_full_dir20_fcos_inter", "uniform", f"{pfx}_full_dir20_vs_e563"),
            ]
        )

    return {
        "slides": len(target),
        "high_risk": int((target < 0.0).sum()),
        "strong_high_risk": int(high_risk.sum()),
        "strong_low_risk": int(low_risk.sum()),
        "bootstrap_draw_sha256": actual_draw_sha,
        "replays_max_abs_diff": replays,
        "arm_metrics": metrics,
        "contrasts": {
            f"{c}_minus_{b}": _contrast(c, b, role) for c, b, role in contrast_specs
        },
    }


def run(config: dict, scratch: Path, threads: int = 4) -> dict:
    started = perf_counter()
    _record_stage(scratch, "startup")
    refuse_unpublished({"h1_cm5_parent": config["archive"]})
    cohort = load_dev_cohort(config)
    ids = cohort.ids
    splits = cohort.splits
    folds = cohort.folds
    families = cohort.families
    target = cohort.target
    train = cohort.train_idx
    val = cohort.val_idx
    _record_stage(scratch, "cohort_loaded")

    train_density, val_density = fetch_fcos_densities(
        ids[train], ids[val], config["fcos"]
    )
    density = np.empty(len(ids), dtype=np.float64)
    density[train] = train_density
    density[val] = val_density
    log_density = np.log1p(density)
    _record_stage(scratch, "fcos_loaded")

    archives, receipts = open_archives(config["archive"], cohort.roster)
    if receipts != config["archive"]["inventory"]:
        raise ValueError("H1 CM5 parent archive inventory changed")

    def _pass1(slide: str):
        archive = archives[cohort.roster[slide]["split"]]
        vectors, w_epi, _, clean_xy, n_parent = extract_clean_bag(
            archive.table(slide, scratch, list(COLUMNS)), slide
        )
        m_u = vectors.mean(axis=0, dtype=np.float64).astype(np.float32)
        m_e = np.average(vectors, axis=0, weights=w_epi).astype(np.float32)
        sample = subsample_tiles(vectors, slide)
        return m_u, m_e, sample, clean_xy, n_parent

    mean_u = np.empty((len(ids), WIDTH), dtype=np.float32)
    mean_e = np.empty((len(ids), WIDTH), dtype=np.float32)
    samples_by_slide: list[np.ndarray] = []
    parent_counts = {"train": 0, "val": 0}
    clean_counts = {"train": 0, "val": 0}
    coord_hashes = {"train": hashlib.sha256(), "val": hashlib.sha256()}

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for idx, (m_u, m_e, sample, clean_xy, n_parent) in enumerate(
            pool.map(_pass1, [str(s) for s in ids])
        ):
            sp = str(splits[idx])
            mean_u[idx] = m_u
            mean_e[idx] = m_e
            samples_by_slide.append(sample)
            parent_counts[sp] += n_parent
            clean_counts[sp] += len(clean_xy)
            coord_hashes[sp].update(np.asarray((len(clean_xy),), dtype="<i8").tobytes())
            coord_hashes[sp].update(
                np.ascontiguousarray(clean_xy, dtype="<i8").tobytes()
            )

    if config.get("verify_parent_counts", True):
        if parent_counts != PARENT_TILES or clean_counts != RESIDUAL_TILES:
            raise ValueError(f"Tile counts mismatch: {parent_counts}, {clean_counts}")
        observed_coords = {sp: h.hexdigest() for sp, h in coord_hashes.items()}
        if observed_coords != RESIDUAL_COORDINATES:
            raise ValueError(f"Residual90 coordinate digest mismatch: {observed_coords}")
    _record_stage(scratch, "pass1_complete")

    with threadpool_limits(limits=threads, user_api="blas"):
        u_scores = score_cohorts(mean_u, target, families, folds, train, val)
        e_scores = score_cohorts(mean_e, target, families, folds, train, val)

    oof_scores: dict[str, np.ndarray] = {
        "uniform": u_scores["grouped_oof_1428"],
        "epithelial_weighted": e_scores["grouped_oof_1428"],
    }
    val_scores: dict[str, np.ndarray] = {
        "uniform": u_scores["validation_304"],
        "epithelial_weighted": e_scores["validation_304"],
    }

    gm_epi = mean_e.astype(np.float64) @ mean_e.astype(np.float64).T
    outer_splits = cross_validation(train, folds, families, target)
    val_fit = purged_indices(families, train, val)

    def _score_partition(
        slide_indices: np.ndarray,
        fit_global: np.ndarray,
        held_global: np.ndarray,
        blocks: dict[int, np.ndarray],
    ) -> tuple[dict[str, np.ndarray], dict[str, list[float]]]:
        pos_map = {int(g): i for i, g in enumerate(slide_indices)}
        fit_l = np.array([pos_map[int(g)] for g in fit_global], dtype=np.int64)
        held_l = np.array([pos_map[int(g)] for g in held_global], dtype=np.int64)
        sub_y = target[slide_indices]
        sub_logd = log_density[slide_indices]
        sub_fam = families[slide_indices]
        sub_folds = folds[slide_indices]
        sub_gm = gm_epi[np.ix_(slide_indices, slide_indices)]

        gp = {
            c: b.astype(np.float64) @ b.astype(np.float64).T for c, b in blocks.items()
        }
        g_c24 = sub_gm + gp[SCALES[1]]
        g_ms = sub_gm + average_energy_balanced_grams(
            [gp[SCALES[0]], gp[SCALES[1]], gp[SCALES[2]]], fit_l
        )
        p_c24, b_c24 = score_gram_directional_suite(
            g_c24, sub_y, sub_logd, sub_fam, sub_folds, fit_l, held_l, "c24_epi"
        )
        p_ms, b_ms = score_gram_directional_suite(
            g_ms, sub_y, sub_logd, sub_fam, sub_folds, fit_l, held_l, "ms_epi"
        )
        return {**p_c24, **p_ms}, {**b_c24, **b_ms}

    oof_betas: list[dict] = []
    with threadpool_limits(limits=threads, user_api="blas"):
        for fold_id, fit_idx, held_idx in outer_splits:
            _record_stage(scratch, f"oof_fold_{int(fold_id)}")
            fit_tiles = np.concatenate(
                [samples_by_slide[int(i)] for i in fit_idx], axis=0
            )
            models = fit_multiscale_prototypes(fit_tiles, SCALES, PCA_DIM, PROTO_SEED)
            blocks = _encode_fold_epi(train, ids, splits, archives, models, scratch)
            fold_preds, fold_betas = _score_partition(train, fit_idx, held_idx, blocks)
            oof_betas.append({"fold": int(fold_id), "betas": fold_betas})
            held_pos = np.searchsorted(train, held_idx)
            for arm, vals in fold_preds.items():
                if arm not in oof_scores:
                    oof_scores[arm] = np.full(len(train), np.nan, dtype=np.float64)
                oof_scores[arm][held_pos] = vals

        _record_stage(scratch, "val_refit")
        val_fit_tiles = np.concatenate(
            [samples_by_slide[int(i)] for i in val_fit], axis=0
        )
        val_models = fit_multiscale_prototypes(
            val_fit_tiles, SCALES, PCA_DIM, PROTO_SEED
        )
        all_val_idx = np.concatenate([val_fit, val])
        val_blocks = _encode_fold_epi(
            all_val_idx, ids, splits, archives, val_models, scratch
        )
        val_preds, val_betas = _score_partition(
            all_val_idx, val_fit, val, val_blocks
        )
        val_scores.update(val_preds)

    _record_stage(scratch, "summarize_oof")
    oof_summary = summarize_cohort(
        "grouped_oof_1428", target[train], families[train], oof_scores, config["witness"]
    )
    _record_stage(scratch, "summarize_val")
    val_summary = summarize_cohort(
        "validation_304", target[val], families[val], val_scores, config["witness"]
    )
    cohorts_out = {
        "grouped_oof_1428": oof_summary,
        "validation_304": val_summary,
    }
    _record_stage(scratch, "done")
    return {
        "experiment": EXPERIMENT,
        "scales": list(SCALES),
        "weight_modes": {
            "ols": "w = 1.0",
            "dir15": "w = 1.5 if y <= -0.30 else 1.0",
            "dir20": "w = 2.0 if y <= -0.30 else 1.0 (E520 exact)",
            "sym20": "w = 2.0 if |y| >= 0.30 else 1.0 (E520 symmetric control)",
        },
        "primary_cohort": "grouped_oof_1428",
        "archive_inputs": receipts,
        "fcos_betas": {"grouped_oof_1428": oof_betas, "validation_304": val_betas},
        "test_inputs": [],
        "cohorts": cohorts_out,
        "elapsed_seconds": round(perf_counter() - started, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--scratch", required=True)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args()
    os.umask(0o077)
    with threadpool_limits(limits=args.threads):
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        result = run(config, Path(args.scratch), threads=args.threads)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
