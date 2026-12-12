"""Multi-scale epithelial-weighted PANTHER (C=16/24/32) + FCOS linear/interaction fusion (E636).

Directly builds on E628 (C=16 + epithelial + FCOS: 0.86937 OOF / 0.86262 val),
E632 (uniform C=24 + FCOS: 0.87124 OOF / 0.85779 val), and E629 (FCOS interaction
h1 + z + h1*z reducing strong high-risk misses).

Evaluates three zero-extra-hyperparameter hypotheses on the 1,428 grouped OOF and
304 descriptive validation cohorts (test never opened; exact E563 & E565 replay <= 1e-10):
1. Epithelial-weighted PANTHER C=24 (w = 0.5 + 0.5 * epithelium_overlap) + matched
   within-slide permuted-weight control, plus head-to-head vs E628 (C=16 epi) and
   E632 (C=24 uniform).
2. Multi-scale equal-energy prototype Gram averaging across C in (16, 24) and
   C in (16, 24, 32) using one shared fold-honest PCA(64) and one streaming pass/fold.
3. Strictly fold-honest inner-OOF metadata-free FCOS mitotic density fusion comparing
   3-parameter linear OLS [1, h1, z] vs 4-parameter E629 interaction OLS [1, h1, z, h1*z]
   on AUROC, MAE, and strong high-risk misses.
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
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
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
    dual_predictions,
    open_archives,
    paired_contrast,
    purged_indices,
    refuse_unpublished,
    score_cohorts,
)
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.panther_core import PCA_DIM, PROTO_SEED, load_dev_cohort
from scripts.ml.run_e628_h1_panther_epithelial_fcos import (
    ALPHA_ONE,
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


EXPERIMENT = "E636"
SCALES = (16, 24, 32)


def fit_multiscale_prototypes(
    samples: np.ndarray,
    scales: tuple[int, ...] = SCALES,
    pca_dim: int = PCA_DIM,
    seed: int = PROTO_SEED,
) -> dict[int, PrototypeModel]:
    """Fit one fold-honest PCA(64) and one diagonal GMM per prototype count."""
    n_samples, width = samples.shape
    dim = min(pca_dim, n_samples - 1, width)
    pca = PCA(n_components=dim, svd_solver="randomized", random_state=seed)
    projected = pca.fit_transform(samples.astype(np.float32, copy=False))
    models: dict[int, PrototypeModel] = {}
    for c in scales:
        gmm = GaussianMixture(
            n_components=c,
            covariance_type="diag",
            n_init=2,
            max_iter=150,
            reg_covar=1e-4,
            random_state=seed + c,
        )
        gmm.fit(projected)
        models[c] = PrototypeModel(pca=pca, gmm=gmm, components=c)
    return models


def average_energy_balanced_grams(
    grams: list[np.ndarray], fit_idx: np.ndarray
) -> np.ndarray:
    """Equal-weight average of prototype Grams scaled to equal fit-fold trace energy.

    Rescales the averaged Gram back to the mean trace energy of the inputs so
    combining with ``g_mean`` keeps the exact alpha=1 balance without extra knobs.
    """
    if not grams:
        raise ValueError("Expected at least one prototype Gram matrix")
    energies = [float(np.trace(g[np.ix_(fit_idx, fit_idx)])) for g in grams]
    if any(e <= 0.0 for e in energies):
        raise ValueError("Non-positive fit-fold Gram trace energy")
    mean_energy = float(np.mean(energies))
    acc = np.zeros_like(grams[0], dtype=np.float64)
    for g, e in zip(grams, energies, strict=True):
        acc += g * (mean_energy / e)
    return acc / float(len(grams))


def fit_ols_fcos_linear(
    h1_scores: np.ndarray, log_density: np.ndarray, target: np.ndarray
) -> np.ndarray:
    """Fit 3-parameter OLS [1, h1, log1p(density)] -> target."""
    design = np.column_stack(
        [np.ones(len(target), dtype=np.float64), h1_scores, log_density]
    )
    beta, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    return beta.astype(np.float64)


def apply_ols_fcos_linear(
    beta: np.ndarray, h1_scores: np.ndarray, log_density: np.ndarray
) -> np.ndarray:
    return beta[0] + beta[1] * h1_scores + beta[2] * log_density


def fit_ols_fcos_interaction(
    h1_scores: np.ndarray, log_density: np.ndarray, target: np.ndarray
) -> np.ndarray:
    """Fit E629 4-parameter OLS [1, h1, log1p(density), h1 * log1p(density)] -> target."""
    design = np.column_stack(
        [
            np.ones(len(target), dtype=np.float64),
            h1_scores,
            log_density,
            h1_scores * log_density,
        ]
    )
    beta, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    return beta.astype(np.float64)


def apply_ols_fcos_interaction(
    beta: np.ndarray, h1_scores: np.ndarray, log_density: np.ndarray
) -> np.ndarray:
    return (
        beta[0]
        + beta[1] * h1_scores
        + beta[2] * log_density
        + beta[3] * h1_scores * log_density
    )


def gram_ridge_with_fcos_modes(
    g_mean: np.ndarray,
    g_proto: np.ndarray | None,
    target: np.ndarray,
    log_density: np.ndarray,
    families: np.ndarray,
    folds: np.ndarray,
    fit_idx: np.ndarray,
    held_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, list[float]]]:
    """Return (held_h1, held_fcos_linear, held_fcos_interaction, betas) via inner-OOF."""
    gram = g_mean if g_proto is None else g_mean + g_proto
    held_h1 = dual_predictions(gram, target, fit_idx, held_idx, ALPHA_ONE)[0][:, 0]

    local_map = {int(g): i for i, g in enumerate(fit_idx)}
    inner_oof = np.full(len(fit_idx), np.nan, dtype=np.float64)
    for _, in_fit, in_held in cross_validation(fit_idx, folds, families, target):
        p = dual_predictions(gram, target, in_fit, in_held, ALPHA_ONE)[0][:, 0]
        inner_oof[[local_map[int(g)] for g in in_held]] = p
    if not np.isfinite(inner_oof).all():
        raise ValueError("Incomplete inner-OOF predictions for FCOS stacker")

    beta_lin = fit_ols_fcos_linear(inner_oof, log_density[fit_idx], target[fit_idx])
    beta_int = fit_ols_fcos_interaction(
        inner_oof, log_density[fit_idx], target[fit_idx]
    )
    held_lin = apply_ols_fcos_linear(beta_lin, held_h1, log_density[held_idx])
    held_int = apply_ols_fcos_interaction(beta_int, held_h1, log_density[held_idx])
    return (
        held_h1,
        held_lin,
        held_int,
        {"linear": beta_lin.tolist(), "interaction": beta_int.tolist()},
    )


def _record_stage(scratch: Path, stage: str) -> None:
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "e636.stage").write_text(stage, encoding="utf-8")


def _encode_fold_multiscale(
    slide_indices: np.ndarray,
    ids: np.ndarray,
    splits: np.ndarray,
    archives: dict,
    models: dict[int, PrototypeModel],
    scratch: Path,
) -> tuple[dict[str, np.ndarray], dict[int, float]]:
    """Stream slide bags once and compute prototype blocks for C in SCALES."""
    n = len(slide_indices)
    keys = ("c16_epi", "c24_unif", "c24_epi", "c24_perm", "c32_epi")
    dims = {
        "c16_epi": SCALES[0] * (1 + WIDTH),
        "c24_unif": SCALES[1] * (1 + WIDTH),
        "c24_epi": SCALES[1] * (1 + WIDTH),
        "c24_perm": SCALES[1] * (1 + WIDTH),
        "c32_epi": SCALES[2] * (1 + WIDTH),
    }
    blocks = {k: np.empty((n, dims[k]), dtype=np.float32) for k in keys}
    eff_c_sum = dict.fromkeys(SCALES, 0.0)
    shared_pca = models[SCALES[0]].pca

    def _encode_one(pos: int) -> tuple[int, dict[str, np.ndarray], dict[int, float]]:
        g_idx = int(slide_indices[pos])
        slide = str(ids[g_idx])
        archive = archives[str(splits[g_idx])]
        vectors, w_epi, w_perm, _, _ = extract_clean_bag(
            archive.table(slide, scratch, list(COLUMNS)), slide
        )
        proj = shared_pca.transform(vectors.astype(np.float32, copy=False))
        resps = {c: models[c].gmm.predict_proba(proj) for c in SCALES}
        b16_e, e16 = weighted_panther_proto_block(vectors, resps[SCALES[0]], w_epi)
        b24_u, _ = weighted_panther_proto_block(vectors, resps[SCALES[1]], None)
        b24_e, e24 = weighted_panther_proto_block(vectors, resps[SCALES[1]], w_epi)
        b24_p, _ = weighted_panther_proto_block(vectors, resps[SCALES[1]], w_perm)
        b32_e, e32 = weighted_panther_proto_block(vectors, resps[SCALES[2]], w_epi)
        return (
            pos,
            {
                "c16_epi": b16_e,
                "c24_unif": b24_u,
                "c24_epi": b24_e,
                "c24_perm": b24_p,
                "c32_epi": b32_e,
            },
            {SCALES[0]: e16, SCALES[1]: e24, SCALES[2]: e32},
        )

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for pos, row_blocks, row_eff in pool.map(_encode_one, range(n)):
            for k in keys:
                blocks[k][pos] = row_blocks[k]
            for c in SCALES:
                eff_c_sum[c] += row_eff[c]

    mean_eff_c = {c: eff_c_sum[c] / float(n) for c in SCALES}
    return blocks, mean_eff_c


def _score_split_arms(
    slide_indices: np.ndarray,
    fit_global: np.ndarray,
    held_global: np.ndarray,
    blocks: dict[str, np.ndarray],
    gm_uniform: np.ndarray,
    gm_epi: np.ndarray,
    gm_perm: np.ndarray,
    target: np.ndarray,
    log_density: np.ndarray,
    families: np.ndarray,
    folds: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, list[float]]]]:
    """Evaluate all single-scale, multi-scale, and linear/interaction FCOS arms."""
    pos_map = {int(g): i for i, g in enumerate(slide_indices)}
    fit_l = np.array([pos_map[int(g)] for g in fit_global], dtype=np.int64)
    held_l = np.array([pos_map[int(g)] for g in held_global], dtype=np.int64)

    sub_target = target[slide_indices]
    sub_logd = log_density[slide_indices]
    sub_fam = families[slide_indices]
    sub_folds = folds[slide_indices]

    sub_gm_u = gm_uniform[np.ix_(slide_indices, slide_indices)]
    sub_gm_e = gm_epi[np.ix_(slide_indices, slide_indices)]
    sub_gm_p = gm_perm[np.ix_(slide_indices, slide_indices)]

    gp = {
        k: b.astype(np.float64) @ b.astype(np.float64).T for k, b in blocks.items()
    }
    gp_ms1624 = average_energy_balanced_grams([gp["c16_epi"], gp["c24_epi"]], fit_l)
    gp_ms162432 = average_energy_balanced_grams(
        [gp["c16_epi"], gp["c24_epi"], gp["c32_epi"]], fit_l
    )

    preds: dict[str, np.ndarray] = {}
    betas: dict[str, dict[str, list[float]]] = {}

    preds["panther_c24_permuted"] = dual_predictions(
        sub_gm_p + gp["c24_perm"], sub_target, fit_l, held_l, ALPHA_ONE
    )[0][:, 0]

    arm_specs = (
        ("panther_c16_epi", sub_gm_e, gp["c16_epi"]),
        ("panther_c24_unif", sub_gm_u, gp["c24_unif"]),
        ("panther_c24_epi", sub_gm_e, gp["c24_epi"]),
        ("panther_c32_epi", sub_gm_e, gp["c32_epi"]),
        ("panther_ms_c16_24_epi", sub_gm_e, gp_ms1624),
        ("panther_ms_c16_24_32_epi", sub_gm_e, gp_ms162432),
    )
    for name, g_m, g_p in arm_specs:
        p_h1, p_lin, p_int, b = gram_ridge_with_fcos_modes(
            g_m, g_p, sub_target, sub_logd, sub_fam, sub_folds, fit_l, held_l
        )
        preds[name] = p_h1
        preds[f"{name}_plus_fcos_lin"] = p_lin
        preds[f"{name}_plus_fcos_inter"] = p_int
        betas[name] = b
    return preds, betas


def summarize_cohort(
    cohort: str,
    target: np.ndarray,
    families: np.ndarray,
    scores: dict[str, np.ndarray],
    expected_uniform: dict[str, float],
    expected_epi: dict[str, float],
    expected_draw_sha: str | None,
) -> dict:
    metrics = {arm: arm_metrics(target, s) for arm, s in scores.items()}
    replay_uniform = {
        m: abs(metrics["uniform"][m] - expected_uniform[m])
        for m in ("auroc", "index_mae")
    }
    replay_epi = {
        m: abs(metrics["epithelial_weighted"][m] - expected_epi[m])
        for m in ("auroc", "index_mae")
    }
    if not all(d <= TOL for d in replay_uniform.values()):
        raise ValueError(f"{cohort} failed E563 uniform replay: {replay_uniform}")
    if not all(d <= TOL for d in replay_epi.values()):
        raise ValueError(f"{cohort} failed E565 epithelial replay: {replay_epi}")

    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    actual_draw_sha = draw_digest(draws)
    if expected_draw_sha is not None and actual_draw_sha != expected_draw_sha:
        raise ValueError(f"{cohort} bootstrap draws differ from E563")

    high_risk = target <= -STRONG

    def _contrast(cand: str, base: str, role: str) -> dict:
        base_miss = scores[base] >= 0
        cand_miss = scores[cand] >= 0
        return paired_contrast(target, scores[cand], scores[base], draws) | {
            "role": role,
            "strong_high_risk_misses_corrected": int(
                (high_risk & base_miss & ~cand_miss).sum()
            ),
            "strong_high_risk_misses_introduced": int(
                (high_risk & ~base_miss & cand_miss).sum()
            ),
        }

    contrast_specs = (
        ("panther_c24_epi", "uniform", "c24_epi_vs_e563"),
        ("panther_c24_epi", "panther_c24_unif", "epi_increment_at_c24"),
        ("panther_c24_epi", "panther_c24_permuted", "c24_epi_vs_permuted_control"),
        ("panther_c24_epi", "panther_c16_epi", "c24_vs_c16_with_epi"),
        ("panther_ms_c16_24_epi", "panther_c24_epi", "ms16_24_vs_c24_epi"),
        ("panther_ms_c16_24_32_epi", "panther_c24_epi", "ms16_24_32_vs_c24_epi"),
        ("panther_c24_epi_plus_fcos_lin", "uniform", "c24_epi_fcos_lin_vs_e563"),
        (
            "panther_c24_epi_plus_fcos_lin",
            "panther_c16_epi_plus_fcos_lin",
            "c24_epi_fcos_vs_e628",
        ),
        (
            "panther_c24_epi_plus_fcos_lin",
            "panther_c24_unif_plus_fcos_lin",
            "c24_epi_fcos_vs_e632",
        ),
        (
            "panther_ms_c16_24_epi_plus_fcos_lin",
            "uniform",
            "ms16_24_fcos_lin_vs_e563",
        ),
        (
            "panther_ms_c16_24_32_epi_plus_fcos_lin",
            "uniform",
            "ms16_24_32_fcos_lin_vs_e563",
        ),
        (
            "panther_ms_c16_24_32_epi_plus_fcos_lin",
            "panther_c24_unif_plus_fcos_lin",
            "ms16_24_32_fcos_vs_e632",
        ),
        ("panther_c24_epi_plus_fcos_inter", "uniform", "c24_epi_fcos_inter_vs_e563"),
        (
            "panther_c24_epi_plus_fcos_inter",
            "panther_c24_epi_plus_fcos_lin",
            "interaction_vs_linear_c24_epi",
        ),
        (
            "panther_ms_c16_24_32_epi_plus_fcos_inter",
            "uniform",
            "ms16_24_32_fcos_inter_vs_e563",
        ),
        (
            "panther_ms_c16_24_32_epi_plus_fcos_inter",
            "panther_ms_c16_24_32_epi_plus_fcos_lin",
            "interaction_vs_linear_ms16_24_32",
        ),
    )
    contrasts = {
        f"{cand}_minus_{base}": _contrast(cand, base, role)
        for cand, base, role in contrast_specs
    }
    return {
        "slides": len(target),
        "high_risk": int((target < 0.0).sum()),
        "strong_high_risk": int(high_risk.sum()),
        "bootstrap_draw_sha256": actual_draw_sha,
        "e563_replay_max_abs_diff": replay_uniform,
        "e565_replay_max_abs_diff": replay_epi,
        "arm_metrics": metrics,
        "contrasts": contrasts,
    }


def run(config: dict, scratch: Path) -> dict:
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

    def _pass1(
        slide: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        archive = archives[cohort.roster[slide]["split"]]
        vectors, w_epi, w_perm, clean_xy, n_parent = extract_clean_bag(
            archive.table(slide, scratch, list(COLUMNS)), slide
        )
        m_u = vectors.mean(axis=0, dtype=np.float64).astype(np.float32)
        m_e = np.average(vectors, axis=0, weights=w_epi).astype(np.float32)
        m_p = np.average(vectors, axis=0, weights=w_perm).astype(np.float32)
        sample = subsample_tiles(vectors, slide)
        return m_u, m_e, m_p, sample, clean_xy, n_parent

    mean_uniform = np.empty((len(ids), WIDTH), dtype=np.float32)
    mean_epi = np.empty((len(ids), WIDTH), dtype=np.float32)
    mean_perm = np.empty((len(ids), WIDTH), dtype=np.float32)
    samples_by_slide: list[np.ndarray] = []
    parent_counts = {"train": 0, "val": 0}
    clean_counts = {"train": 0, "val": 0}
    coord_hashes = {"train": hashlib.sha256(), "val": hashlib.sha256()}

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for idx, (m_u, m_e, m_p, sample, clean_xy, n_parent) in enumerate(
            pool.map(_pass1, [str(s) for s in ids])
        ):
            sp = str(splits[idx])
            mean_uniform[idx] = m_u
            mean_epi[idx] = m_e
            mean_perm[idx] = m_p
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

    outer_splits = cross_validation(train, folds, families, target)
    val_fit = purged_indices(families, train, val)

    u_scores = score_cohorts(mean_uniform, target, families, folds, train, val)
    e_scores = score_cohorts(mean_epi, target, families, folds, train, val)

    oof_scores: dict[str, np.ndarray] = {
        "uniform": u_scores["grouped_oof_1428"],
        "epithelial_weighted": e_scores["grouped_oof_1428"],
    }
    val_scores: dict[str, np.ndarray] = {
        "uniform": u_scores["validation_304"],
        "epithelial_weighted": e_scores["validation_304"],
    }

    gm_uniform = mean_uniform.astype(np.float64) @ mean_uniform.astype(np.float64).T
    gm_epi = mean_epi.astype(np.float64) @ mean_epi.astype(np.float64).T
    gm_perm = mean_perm.astype(np.float64) @ mean_perm.astype(np.float64).T

    oof_eff_c: list[dict[int, float]] = []
    oof_betas: list[dict] = []
    for fold_id, fit_idx, held_idx in outer_splits:
        _record_stage(scratch, f"oof_fold_{int(fold_id)}")
        fit_tiles = np.concatenate([samples_by_slide[int(i)] for i in fit_idx], axis=0)
        models = fit_multiscale_prototypes(fit_tiles, SCALES, PCA_DIM, PROTO_SEED)
        blocks, eff_c = _encode_fold_multiscale(
            train, ids, splits, archives, models, scratch
        )
        oof_eff_c.append(eff_c)
        fold_preds, fold_betas = _score_split_arms(
            train,
            fit_idx,
            held_idx,
            blocks,
            gm_uniform,
            gm_epi,
            gm_perm,
            target,
            log_density,
            families,
            folds,
        )
        oof_betas.append({"fold": int(fold_id), "betas": fold_betas})
        held_pos = np.searchsorted(train, held_idx)
        for arm, values in fold_preds.items():
            if arm not in oof_scores:
                oof_scores[arm] = np.full(len(train), np.nan, dtype=np.float64)
            oof_scores[arm][held_pos] = values

    _record_stage(scratch, "val_refit")
    val_fit_tiles = np.concatenate([samples_by_slide[int(i)] for i in val_fit], axis=0)
    val_models = fit_multiscale_prototypes(val_fit_tiles, SCALES, PCA_DIM, PROTO_SEED)
    all_idx = np.concatenate([val_fit, val])
    val_blocks, val_eff_c = _encode_fold_multiscale(
        all_idx, ids, splits, archives, val_models, scratch
    )
    val_preds, val_betas = _score_split_arms(
        all_idx,
        val_fit,
        val,
        val_blocks,
        gm_uniform,
        gm_epi,
        gm_perm,
        target,
        log_density,
        families,
        folds,
    )
    val_scores.update(val_preds)

    witness = config["witness"]
    cohorts_out = {
        "grouped_oof_1428": summarize_cohort(
            "grouped_oof_1428",
            target[train],
            families[train],
            oof_scores,
            witness["e563"]["grouped_oof_1428"]["arm_metrics"]["h1_residual90"],
            witness["e565"]["grouped_oof_1428"]["arm_metrics"]["epithelial_weighted"],
            witness["e563"]["grouped_oof_1428"].get("bootstrap_draw_sha256"),
        ),
        "validation_304": summarize_cohort(
            "validation_304",
            target[val],
            families[val],
            val_scores,
            witness["e563"]["validation_304"]["arm_metrics"]["h1_residual90"],
            witness["e565"]["validation_304"]["arm_metrics"]["epithelial_weighted"],
            witness["e563"]["validation_304"].get("bootstrap_draw_sha256"),
        ),
    }
    _record_stage(scratch, "done")
    return {
        "experiment": EXPERIMENT,
        "scales": list(SCALES),
        "primary_cohort": "grouped_oof_1428",
        "archive_inputs": receipts,
        "test_inputs": [],
        "mean_effective_prototypes_oof": {
            str(c): float(np.mean([row[c] for row in oof_eff_c])) for c in SCALES
        },
        "mean_effective_prototypes_val": {str(c): float(val_eff_c[c]) for c in SCALES},
        "fcos_betas": {"grouped_oof_1428": oof_betas, "validation_304": val_betas},
        "cohorts": cohorts_out,
        "elapsed_seconds": round(perf_counter() - started, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--scratch", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=int(os.environ.get("OMP_NUM_THREADS", "4"))):
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        result = run(config, Path(args.scratch))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
