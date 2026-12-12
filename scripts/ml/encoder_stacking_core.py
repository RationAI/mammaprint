"""Fold-honest cross-encoder stacking, PCA-projection, and error-overlap helpers.

All preprocessing (centering, energy normalization, PCA basis fitting, inner
weight/stacker selection) is strictly restricted to each fold's fit rows with
normalized accession-family exclusion. No test split is ever accepted.
"""

from __future__ import annotations

import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

from preprocessing.slide_statistics import _local_dir, _matrix, _staged_file, file_digest
from scripts.ml.pool_magnification_masks import Archive, coordinates

from scripts.ml.e595_ridge_core import (
    BLOCK_ROWS,
    check_embedding_schema,
    cross_validation,
    open_archives,
    point_estimates,
    purged_indices,
)
from scripts.ml.fit_magnification_mask_screen import auc_draws


TWO_ENCODER_WEIGHTS = (0.0, 0.10, 0.25, 0.50, 0.75, 1.0)
TIE_TOL = 1e-12
STRONG = 0.30


def gram_matrix(features: np.ndarray) -> np.ndarray:
    x = np.asarray(features, dtype=np.float64)
    return x @ x.T


def unit_kernel(
    gram: np.ndarray, fit: np.ndarray, held: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Center and energy-normalize a Gram matrix using fit rows only."""
    train = gram[np.ix_(fit, fit)].copy()
    center = train.mean(axis=0)
    average = float(center.mean())
    energy = float(train.diagonal().mean() - average)
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError("Encoder block lacks positive centered fit-side energy")
    train -= center[:, None] + center[None, :] - average
    held_cross = gram[np.ix_(held, fit)].copy()
    held_cross -= held_cross.mean(axis=1, keepdims=True) + center - average
    return train / energy, held_cross / energy, energy


def fit_kernel_ridge(
    grams: list[np.ndarray] | tuple[np.ndarray, ...],
    weights: tuple[float, ...] | list[float],
    target: np.ndarray,
    fit: np.ndarray,
    held: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """Solve energy-normalized multi-kernel ridge on fit rows and predict held."""
    if len(grams) != len(weights):
        raise ValueError("Expected one weight per encoder kernel")
    if not np.isclose(sum(weights), 1.0, atol=1e-9) or any(w < 0 for w in weights):
        raise ValueError("Kernel mixture weights must be non-negative and sum to 1")
    y = np.asarray(target[fit], dtype=np.float64)
    intercept = float(y.mean())
    centered = y - intercept
    k_train = np.zeros((len(fit), len(fit)), dtype=np.float64)
    k_held = np.zeros((len(held), len(fit)), dtype=np.float64)
    for gram, w in zip(grams, weights, strict=True):
        if w == 0.0:
            continue
        kt, kh, _ = unit_kernel(gram, fit, held)
        k_train += w * kt
        k_held += w * kh
    k_train.flat[:: len(fit) + 1] += float(alpha)
    beta = cho_solve(
        cho_factor(k_train, lower=True, overwrite_a=True, check_finite=False),
        centered,
        check_finite=False,
    )
    return k_held @ beta + intercept


def fit_single_ridge(
    gram: np.ndarray,
    target: np.ndarray,
    fit: np.ndarray,
    held: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    return fit_kernel_ridge((gram,), (1.0,), target, fit, held, alpha=alpha)


def score_single_oof(
    gram: np.ndarray,
    target: np.ndarray,
    folds: np.ndarray,
    families: np.ndarray,
    train_idx: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    preds = np.full(len(train_idx), np.nan, dtype=np.float64)
    local_y = target[train_idx]
    local_f = folds[train_idx]
    local_fam = families[train_idx]
    local_g = gram[np.ix_(train_idx, train_idx)]
    for _, fit, held in cross_validation(
        np.arange(len(train_idx)), local_f, local_fam, local_y
    ):
        preds[held] = fit_single_ridge(local_g, local_y, fit, held, alpha=alpha)
    if not np.isfinite(preds).all():
        raise ValueError("Missing OOF predictions for single-encoder ridge")
    return preds


def score_single_val(
    gram: np.ndarray,
    target: np.ndarray,
    families: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    fit = purged_indices(families, train_idx, val_idx)
    return fit_single_ridge(gram, target, fit, val_idx, alpha=alpha)


def simplex_weight_grid(n_encoders: int, step_denom: int = 5) -> tuple[tuple[float, ...], ...]:
    """Generate deterministic non-negative weight tuples summing to 1.0."""
    if n_encoders < 2:
        raise ValueError("Simplex grid requires at least 2 encoders")
    if n_encoders == 2:
        return tuple((1.0 - w, w) for w in TWO_ENCODER_WEIGHTS)
    grid = []
    for counts in product(range(step_denom + 1), repeat=n_encoders):
        if sum(counts) == step_denom:
            grid.append(tuple(c / step_denom for c in counts))
    # Put primary-encoder vertex (1, 0, ...) first for deterministic tie-breaking.
    grid.sort(key=lambda w: (-w[0], tuple(-x for x in w[1:])))
    return tuple(grid)


def _select_best_candidate(
    inner_scores: np.ndarray, target: np.ndarray, candidates: tuple
):
    aucs = np.asarray(
        [roc_auc_score(target >= 0, inner_scores[:, i]) for i in range(len(candidates))],
        dtype=np.float64,
    )
    chosen_idx = int(np.flatnonzero(aucs >= aucs.max() - TIE_TOL)[0])
    return candidates[chosen_idx], aucs


def nested_kernel_mixture_oof_and_val(
    grams: list[np.ndarray] | tuple[np.ndarray, ...],
    target: np.ndarray,
    folds: np.ndarray,
    families: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    weight_grid: tuple[tuple[float, ...], ...],
    alpha: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Nested inner-fold selection of multi-kernel ridge weights for OOF and val."""
    local_y = target[train_idx]
    local_f = folds[train_idx]
    local_fam = families[train_idx]
    local_grams = tuple(g[np.ix_(train_idx, train_idx)] for g in grams)
    ids = np.arange(len(train_idx))

    oof = np.full(len(train_idx), np.nan, dtype=np.float64)
    fold_choices = []
    for outer_fold, fit, held in cross_validation(ids, local_f, local_fam, local_y):
        inner = cross_validation(fit, local_f, local_fam, local_y)
        inner_scores = np.full((len(ids), len(weight_grid)), np.nan, dtype=np.float64)
        for _, inner_fit, inner_held in inner:
            if np.isin(local_fam[inner_fit], local_fam[held]).any():
                raise ValueError("Outer-held family leaked into inner fit")
            for idx, weights in enumerate(weight_grid):
                inner_scores[inner_held, idx] = fit_kernel_ridge(
                    local_grams, weights, local_y, inner_fit, inner_held, alpha=alpha
                )
        if not np.isfinite(inner_scores[fit]).all():
            raise ValueError("Inner cross-fit did not cover outer fit rows")
        chosen_w, _ = _select_best_candidate(
            inner_scores[fit], local_y[fit], weight_grid
        )
        oof[held] = fit_kernel_ridge(
            local_grams, chosen_w, local_y, fit, held, alpha=alpha
        )
        fold_choices.append({"fold": int(outer_fold), "weights": list(chosen_w)})

    if not np.isfinite(oof).all():
        raise ValueError("Incomplete OOF predictions in nested kernel mixture")

    # For validation, select weights on the 5-fold OOF of the family-purged fit set.
    val_fit = purged_indices(families, train_idx, val_idx)
    val_local_y = target[val_fit]
    val_local_f = folds[val_fit]
    val_local_fam = families[val_fit]
    val_local_grams = tuple(g[np.ix_(val_fit, val_fit)] for g in grams)
    val_inner_scores = np.full(
        (len(val_fit), len(weight_grid)), np.nan, dtype=np.float64
    )
    for _, inner_fit, inner_held in cross_validation(
        np.arange(len(val_fit)), val_local_f, val_local_fam, val_local_y
    ):
        for idx, weights in enumerate(weight_grid):
            val_inner_scores[inner_held, idx] = fit_kernel_ridge(
                val_local_grams,
                weights,
                val_local_y,
                inner_fit,
                inner_held,
                alpha=alpha,
            )
    val_chosen_w, _ = _select_best_candidate(
        val_inner_scores, val_local_y, weight_grid
    )
    val_preds = fit_kernel_ridge(
        grams, val_chosen_w, target, val_fit, val_idx, alpha=alpha
    )
    return (
        oof,
        val_preds,
        {"outer_fold_weights": fold_choices, "val_weights": list(val_chosen_w)},
    )


def fit_pca_projected_gram(
    features: np.ndarray, fit: np.ndarray, held: np.ndarray, dim: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit-only centered PCA projection to `dim` components, returning unit kernels."""
    x_fit = np.asarray(features[fit], dtype=np.float64)
    x_held = np.asarray(features[held], dtype=np.float64)
    mean = x_fit.mean(axis=0, keepdims=True)
    x_fit_c = x_fit - mean
    x_held_c = x_held - mean
    max_rank = min(x_fit_c.shape[0] - 1, x_fit_c.shape[1])
    k = min(int(dim), max_rank)
    if k < 1:
        raise ValueError("Insufficient rank for PCA projection")
    _, _, vt = np.linalg.svd(x_fit_c, full_matrices=False)
    basis = vt[:k].T  # (D, k)
    z_fit = x_fit_c @ basis
    z_held = x_held_c @ basis
    energy = float(np.mean(np.sum(z_fit * z_fit, axis=1)))
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError("PCA-projected block lacks positive fit-side energy")
    return (z_fit @ z_fit.T) / energy, (z_held @ z_fit.T) / energy, energy


def fit_pca_concat_ridge(
    matrices: list[np.ndarray] | tuple[np.ndarray, ...],
    dim_per_encoder: int,
    weights: tuple[float, ...] | list[float],
    target: np.ndarray,
    fit: np.ndarray,
    held: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """Project each encoder to `dim_per_encoder` via fit-only PCA, concat, and ridge."""
    y = np.asarray(target[fit], dtype=np.float64)
    intercept = float(y.mean())
    centered = y - intercept
    k_train = np.zeros((len(fit), len(fit)), dtype=np.float64)
    k_held = np.zeros((len(held), len(fit)), dtype=np.float64)
    for mat, w in zip(matrices, weights, strict=True):
        if w == 0.0:
            continue
        kt, kh, _ = fit_pca_projected_gram(mat, fit, held, dim_per_encoder)
        k_train += w * kt
        k_held += w * kh
    k_train.flat[:: len(fit) + 1] += float(alpha)
    beta = cho_solve(
        cho_factor(k_train, lower=True, overwrite_a=True, check_finite=False),
        centered,
        check_finite=False,
    )
    return k_held @ beta + intercept


def score_pca_concat_oof_and_val(
    matrices: list[np.ndarray] | tuple[np.ndarray, ...],
    dim_per_encoder: int,
    weights: tuple[float, ...] | list[float],
    target: np.ndarray,
    folds: np.ndarray,
    families: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    alpha: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-weight fit-only PCA projection + concat ridge for OOF and val."""
    local_y = target[train_idx]
    local_f = folds[train_idx]
    local_fam = families[train_idx]
    local_mats = tuple(m[train_idx] for m in matrices)
    oof = np.full(len(train_idx), np.nan, dtype=np.float64)
    for _, fit, held in cross_validation(
        np.arange(len(train_idx)), local_f, local_fam, local_y
    ):
        oof[held] = fit_pca_concat_ridge(
            local_mats, dim_per_encoder, weights, local_y, fit, held, alpha=alpha
        )
    if not np.isfinite(oof).all():
        raise ValueError("Missing OOF predictions for PCA-concat ridge")
    val_fit = purged_indices(families, train_idx, val_idx)
    val_preds = fit_pca_concat_ridge(
        matrices, dim_per_encoder, weights, target, val_fit, val_idx, alpha=alpha
    )
    return oof, val_preds


def nested_score_stacker_oof_and_val(
    grams: list[np.ndarray] | tuple[np.ndarray, ...],
    target: np.ndarray,
    folds: np.ndarray,
    families: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    alpha: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Nested OLS score-level stacker over base ridge scores (E497 control)."""
    n_enc = len(grams)
    local_y = target[train_idx]
    local_f = folds[train_idx]
    local_fam = families[train_idx]
    local_grams = tuple(g[np.ix_(train_idx, train_idx)] for g in grams)
    ids = np.arange(len(train_idx))

    oof = np.full(len(train_idx), np.nan, dtype=np.float64)
    fold_coefs = []
    for outer_fold, fit, held in cross_validation(ids, local_f, local_fam, local_y):
        inner = cross_validation(fit, local_f, local_fam, local_y)
        inner_base = np.full((len(ids), n_enc), np.nan, dtype=np.float64)
        for _, inner_fit, inner_held in inner:
            for e, g in enumerate(local_grams):
                inner_base[inner_held, e] = fit_single_ridge(
                    g, local_y, inner_fit, inner_held, alpha=alpha
                )
        outer_base = np.column_stack(
            [fit_single_ridge(g, local_y, fit, held, alpha=alpha) for g in local_grams]
        )
        design = np.column_stack((np.ones(len(fit)), inner_base[fit]))
        coef = np.linalg.lstsq(design, local_y[fit], rcond=None)[0]
        oof[held] = coef[0] + outer_base @ coef[1:]
        fold_coefs.append(
            {"fold": int(outer_fold), "intercept": float(coef[0]), "weights": [float(c) for c in coef[1:]]}
        )

    val_fit = purged_indices(families, train_idx, val_idx)
    val_local_y = target[val_fit]
    val_local_f = folds[val_fit]
    val_local_fam = families[val_fit]
    val_local_grams = tuple(g[np.ix_(val_fit, val_fit)] for g in grams)
    val_inner_base = np.full((len(val_fit), n_enc), np.nan, dtype=np.float64)
    for _, inner_fit, inner_held in cross_validation(
        np.arange(len(val_fit)), val_local_f, val_local_fam, val_local_y
    ):
        for e, g in enumerate(val_local_grams):
            val_inner_base[inner_held, e] = fit_single_ridge(
                g, val_local_y, inner_fit, inner_held, alpha=alpha
            )
    val_outer_base = np.column_stack(
        [fit_single_ridge(g, target, val_fit, val_idx, alpha=alpha) for g in grams]
    )
    val_coef = np.linalg.lstsq(
        np.column_stack((np.ones(len(val_fit)), val_inner_base)),
        val_local_y,
        rcond=None,
    )[0]
    val_preds = val_coef[0] + val_outer_base @ val_coef[1:]
    return (
        oof,
        val_preds,
        {
            "outer_fold_coefs": fold_coefs,
            "val_coef": {
                "intercept": float(val_coef[0]),
                "weights": [float(c) for c in val_coef[1:]],
            },
        },
    )


def error_overlap_table(
    target: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray
) -> dict:
    """Compute sign error overlap, oracle union ceiling, and correlation."""
    y = np.asarray(target, dtype=np.float64)
    a = np.asarray(pred_a, dtype=np.float64)
    b = np.asarray(pred_b, dtype=np.float64)
    n = len(y)
    a_ok = (a >= 0) == (y >= 0)
    b_ok = (b >= 0) == (y >= 0)
    both_ok = int((a_ok & b_ok).sum())
    only_a = int((a_ok & ~b_ok).sum())
    only_b = int((~a_ok & b_ok).sum())
    both_wrong = int((~a_ok & ~b_ok).sum())
    a_err = int((~a_ok).sum())
    b_err = int((~b_ok).sum())
    oracle_ok = both_ok + only_a + only_b

    shr = y <= -STRONG
    a_shr_miss = shr & (a >= 0)
    b_shr_miss = shr & (b >= 0)

    r_val = float(pearsonr(a, b).statistic) if np.std(a) > 0 and np.std(b) > 0 else float("nan")
    rho_val = float(spearmanr(a, b).statistic) if np.std(a) > 0 and np.std(b) > 0 else float("nan")

    return {
        "slides": n,
        "both_correct": both_ok,
        "only_a_correct": only_a,
        "only_b_correct": only_b,
        "both_wrong": both_wrong,
        "disagreements": only_a + only_b,
        "a_wrong_signs": a_err,
        "b_wrong_signs": b_err,
        "shared_error_fraction_of_a": float(both_wrong / a_err) if a_err else 0.0,
        "shared_error_fraction_of_b": float(both_wrong / b_err) if b_err else 0.0,
        "a_sign_accuracy": float(a_ok.sum() / n),
        "b_sign_accuracy": float(b_ok.sum() / n),
        "oracle_union_correct": oracle_ok,
        "oracle_union_sign_accuracy": float(oracle_ok / n),
        "oracle_gain_over_a_pp": float(100.0 * only_b / n),
        "oracle_gain_over_b_pp": float(100.0 * only_a / n),
        "score_pearson_r": r_val,
        "score_spearman_rho": rho_val,
        "strong_high_risk_eligible": int(shr.sum()),
        "strong_high_risk_both_missed": int((a_shr_miss & b_shr_miss).sum()),
        "strong_high_risk_only_a_missed": int((a_shr_miss & ~b_shr_miss).sum()),
        "strong_high_risk_only_b_missed": int((~a_shr_miss & b_shr_miss).sum()),
    }


def draws_digest(draws: list[np.ndarray]) -> str:
    """Order- and length-preserving SHA-256 for variable-length family bootstrap draws."""
    h = hashlib.sha256()
    for draw in draws:
        arr = np.asarray(draw, dtype="<i8")
        h.update(np.asarray((len(arr),), dtype="<i8").tobytes())
        h.update(arr.tobytes())
    return h.hexdigest()


def paired_contrast(
    target: np.ndarray,
    candidate: np.ndarray,
    baseline: np.ndarray,
    draws: list[np.ndarray],
    role: str,
) -> dict:
    """Paired normalized-family bootstrap contrast for AUROC, MAE, and misses."""
    cand_est = point_estimates(target, candidate)
    base_est = point_estimates(target, baseline)
    cand_auc = auc_draws(target >= 0, candidate, draws)
    base_auc = auc_draws(target >= 0, baseline, draws)
    delta_auc = cand_auc - base_auc
    cand_ae = np.abs(candidate - target)
    base_ae = np.abs(baseline - target)
    delta_mae = np.array(
        [cand_ae[d].mean() - base_ae[d].mean() for d in draws], dtype=np.float64
    )

    shr = target <= -STRONG
    base_miss = shr & (baseline >= 0)
    cand_miss = shr & (candidate >= 0)

    return {
        "role": role,
        "slides": int(len(target)),
        "delta_auroc": float(cand_est["auroc"] - base_est["auroc"]),
        "delta_auroc_ci": [
            float(np.quantile(delta_auc, 0.025)),
            float(np.quantile(delta_auc, 0.975)),
        ],
        "delta_index_mae": float(cand_est["index_mae"] - base_est["index_mae"]),
        "delta_index_mae_ci": [
            float(np.quantile(delta_mae, 0.025)),
            float(np.quantile(delta_mae, 0.975)),
        ],
        "delta_wrong_signs": int(cand_est["wrong_signs"] - base_est["wrong_signs"]),
        "delta_strong_high_risk_misses": int(cand_miss.sum() - base_miss.sum()),
        "strong_high_risk_corrected": int((base_miss & ~cand_miss).sum()),
        "strong_high_risk_introduced": int((~base_miss & cand_miss).sum()),
    }


FORMAT_SHA = "baa15ae845c9d20b6891d317655100330a974c605a447522e71fee57ac52aea3"
FIT_SHA = "3ee8b39c0ce7e8b9aeec4a48ffb6b1a99d5ed8649f2d3190aaac5d06c0c39fe0"
HELD_SHA = "dee71dd73fa942d76f3c9fa0485e5db401b80ee6d1a6a5109161a8a64b7e20a9"
YEAR_SHA = "0cfdc29f01ff8da97725503b850e146d2b71bd8488d8e48b1b01ff5f08b67949"
YEAR_COUNTS = {2023: 266, 2024: 485, 2025: 581, 2026: 96}
LOCKED_ROWS = (1198, 230, 751, 581)
RESIDUAL_COLUMN = "residual_overlap"
RESIDUAL_CUTOFF = 0.90
STRIDE = 224
POOL_WORKERS = 4


def _array_digest(arr) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def transport_cohort_partitions(
    mapping_path: Path, train_ids: np.ndarray, families: np.ndarray, *, production: bool = True
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return locked E531 (MRXS->TIFF) and E526 (2023-24->2025) (fit, held) local indices."""
    known = set(train_ids)
    observed = {}
    with Path(mapping_path).open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "train":
                continue
            path = Path(row["path"])
            if path.stem not in known:
                continue
            fmt = path.suffix.lstrip(".").lower()
            if fmt not in {"mrxs", "tiff"} or path.stem in observed:
                raise ValueError(f"Unexpected format or duplicate train row for {path.stem}")
            observed[path.stem] = fmt
    if set(observed) != known:
        raise ValueError("Missing training source format")
    formats = np.asarray([observed[s] for s in train_ids], dtype="<U4")
    years = np.asarray([int(str(f).partition("/")[0]) for f in families], dtype="<i8")

    held_tiff = np.flatnonzero(formats == "tiff")
    mrxs = np.flatnonzero(formats == "mrxs")
    fit_mrxs = mrxs[~np.isin(families[mrxs], families[held_tiff])]
    held_2025 = np.flatnonzero(years == 2025)
    earlier = np.flatnonzero(np.isin(years, (2023, 2024)))
    fit_early = earlier[~np.isin(families[earlier], families[held_2025])]
    if production:
        counts = {int(k): int(v) for k, v in zip(*np.unique(years, return_counts=True), strict=True)}
        if (
            _array_digest(formats) != FORMAT_SHA
            or _array_digest(fit_mrxs.astype("<i8")) != FIT_SHA
            or _array_digest(held_tiff.astype("<i8")) != HELD_SHA
            or _array_digest(years) != YEAR_SHA
            or counts != YEAR_COUNTS
            or (len(fit_mrxs), len(held_tiff), len(fit_early), len(held_2025)) != LOCKED_ROWS
        ):
            raise ValueError("Locked E531/E526 transport partitions changed")
    return {"mrxs_fit_tiff_230": (fit_mrxs, held_tiff), "accession_2025_581": (fit_early, held_2025)}


def _residual90_bag_mean(path: Path, width: int) -> tuple[np.ndarray, np.ndarray]:
    source = pq.ParquetFile(path)
    check_embedding_schema(source.schema_arrow, width)
    if (
        source.schema_arrow.names.count(RESIDUAL_COLUMN) != 1
        or source.schema_arrow.field(RESIDUAL_COLUMN).type != pa.float64()
    ):
        raise ValueError("Expected float64 residual_overlap column")
    total = np.zeros(width, dtype=np.float64)
    kept = 0
    xy_parts = []
    for batch in source.iter_batches(
        batch_size=BLOCK_ROWS, columns=["x", "y", "embedding", RESIDUAL_COLUMN]
    ):
        res = batch[RESIDUAL_COLUMN].to_numpy(zero_copy_only=False)
        if not np.isfinite(res).all() or (res < 0).any() or (res > 1).any():
            raise ValueError("Invalid residual_overlap values")
        mask = res > RESIDUAL_CUTOFF
        if not mask.any():
            continue
        xy = coordinates(pa.Table.from_batches([batch]), STRIDE, str(path))[mask]
        emb = _matrix(batch["embedding"], width)[mask]
        if not np.isfinite(emb).all():
            raise ValueError("Nonfinite tile embedding")
        total += emb.astype(np.float64).sum(axis=0)
        kept += int(mask.sum())
        xy_parts.append(xy)
    if kept == 0:
        raise ValueError(f"Empty Residual90 bag: {path.name}")
    coords = np.vstack(xy_parts)
    if len(np.unique(coords, axis=0)) != kept:
        raise ValueError(f"Duplicate coordinates in {path.name}")
    return coords, (total / kept).astype(np.float32)


def pool_residual90_archive(
    spec: dict,
    order: list[str],
    roster: dict,
    expected_counts: np.ndarray,
    witnesses: dict,
    scratch: Path,
) -> tuple[np.ndarray, dict, dict]:
    """Stream published train/val MLflow archives, apply residual_overlap > 0.90, verify coordinates."""
    archives, receipts = open_archives(spec, roster)
    width = int(spec["width"])
    scratch.mkdir(parents=True, exist_ok=True)

    def one(slide: str):
        archive = archives[roster[slide]["split"]]
        info = archive.files[slide]
        with _staged_file(
            archive.uri, archive.directory, info["name"], info["bytes"], scratch
        ) as local:
            return _residual90_bag_mean(local, width)

    means = np.empty((len(order), width), dtype=np.float32)
    xy_by_slide = {}
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for i, (slide, (coords, mean)) in enumerate(
            zip(order, pool.map(one, order), strict=True)
        ):
            if len(coords) != int(expected_counts[i]):
                raise ValueError(f"Residual90 tile count mismatch on {slide}")
            means[i] = mean
            xy_by_slide[slide] = coords

    digests = {}
    for split in ("train", "val"):
        h, tiles = hashlib.sha256(), 0
        for slide in order:
            if roster[slide]["split"] != split:
                continue
            xy = xy_by_slide[slide]
            ordered = xy[np.lexsort((xy[:, 1], xy[:, 0]))]
            h.update(np.asarray((len(ordered),), dtype="<i8").tobytes())
            h.update(ordered.astype("<i8", copy=False).tobytes())
            tiles += len(ordered)
        digests[split] = {"tiles": tiles, "coordinate_sha256": h.hexdigest()}
        if digests[split] != witnesses[split]:
            raise ValueError(f"Residual90 coordinate witness mismatch on {split}")
    return means, receipts, digests


def pool_gigapath_shards(
    shards: dict[str, str],
    order: list[str],
    roster: dict,
    expected_counts: np.ndarray,
    witnesses: dict,
    scratch: Path,
    width: int = 1536,
) -> tuple[np.ndarray, dict]:
    """Stream 4 verified Prov-GigaPath shard MLflow runs and verify Residual90 coordinates."""
    import json as _json

    scratch.mkdir(parents=True, exist_ok=True)
    owners: dict[str, tuple[Archive, dict]] = {}
    receipts = {}
    for shard, base in sorted(shards.items(), key=lambda kv: int(kv[0])):
        meta = f"{base}/metadata"
        with _staged_file(
            meta, _local_dir(meta), "shard_manifest.json", None, scratch
        ) as local:
            manifest = _json.loads(local.read_bytes())
            manifest_sha = file_digest(local)
        archive = Archive.open(f"{base}/embeddings")
        rows = {row["slide_id"]: row for row in manifest["slides"]}
        if set(archive.files) != set(rows) or any(
            archive.files[s]["bytes"] != rows[s]["bytes"] for s in rows
        ):
            raise ValueError(f"E573 shard {shard} listing differs from its manifest")
        for slide, row in rows.items():
            if slide in owners or slide not in roster or row["split"] != roster[slide]["split"]:
                raise ValueError("E573 shard slides overlap or leave the development roster")
            owners[slide] = (archive, row)
        receipts[shard] = {
            "uri": base,
            "slides": len(rows),
            "tiles": sum(int(row["tiles"]) for row in rows.values()),
            "bytes": sum(int(row["bytes"]) for row in rows.values()),
            "shard_manifest_sha256": manifest_sha,
        }
    if set(owners) != set(order):
        raise ValueError("Prov-GigaPath shards do not cover the exact development roster")

    def one(slide: str):
        archive, row = owners[slide]
        info = archive.files[slide]
        with _staged_file(
            archive.uri, archive.directory, info["name"], info["bytes"], scratch
        ) as local:
            if file_digest(local) != row["sha256"]:
                raise ValueError(f"SHA-256 mismatch on Prov-GigaPath {slide}")
            source = pq.ParquetFile(local)
            check_embedding_schema(source.schema_arrow, width)
            total = np.zeros(width, dtype=np.float64)
            xy_parts = []
            rows_seen = 0
            for batch in source.iter_batches(batch_size=BLOCK_ROWS, columns=["x", "y", "embedding"]):
                xy_parts.append(coordinates(pa.Table.from_batches([batch]), STRIDE, str(local)))
                emb = _matrix(batch["embedding"], width)
                if not np.isfinite(emb).all():
                    raise ValueError(f"Nonfinite Prov-GigaPath embedding on {slide}")
                total += emb.astype(np.float64).sum(axis=0)
                rows_seen += len(batch)
            if rows_seen != int(row["tiles"]):
                raise ValueError(f"Row count mismatch on Prov-GigaPath {slide}")
            return np.vstack(xy_parts), (total / rows_seen).astype(np.float32)

    means = np.empty((len(order), width), dtype=np.float32)
    xy_by_slide = {}
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for i, (slide, (coords, mean)) in enumerate(
            zip(order, pool.map(one, order), strict=True)
        ):
            if len(coords) != int(expected_counts[i]):
                raise ValueError(f"Prov-GigaPath count mismatch on {slide}")
            means[i] = mean
            xy_by_slide[slide] = coords

    for split in ("train", "val"):
        h, tiles = hashlib.sha256(), 0
        for slide in order:
            if roster[slide]["split"] != split:
                continue
            xy = xy_by_slide[slide]
            ordered = xy[np.lexsort((xy[:, 1], xy[:, 0]))]
            h.update(np.asarray((len(ordered),), dtype="<i8").tobytes())
            h.update(ordered.astype("<i8", copy=False).tobytes())
            tiles += len(ordered)
        expected_sha = witnesses[split].get("sha256") or witnesses[split].get("coordinate_sha256")
        if tiles != int(witnesses[split]["tiles"]) or h.hexdigest() != expected_sha:
            raise ValueError(f"Prov-GigaPath coordinate witness mismatch on {split}")
    return means, receipts

