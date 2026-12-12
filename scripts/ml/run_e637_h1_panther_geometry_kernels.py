"""E637: Spherical tile geometry, centered within-prototype SD, and non-linear PANTHER C=24 kernels + FCOS.

Follows up directly on E632 (uniform Euclidean PANTHER C=24 + FCOS: 0.87124 OOF /
0.85779 val; Virchow2 fusion negative) and E634 (CM5+tissue negative; Euclidean
C=24 uses only ~4.7-5.1 / 24 effective prototypes per slide), while staying fully
orthogonal to E633-r3 (xOpat spatial attribution) and E636 (epithelial weighting +
multi-scale C=16/24/32 + FCOS interaction).

Tests three zero-extra-hyperparameter representation hypotheses on the verified
H-optimus-1 L1 CM5 residual90 development cohort (1,428 train / 304 val; test
never opened; exact E563 <= 1e-10 and E621/E632 C=24 <= 1e-5 replay gates):
1. Spherical (unit-L2 tile) geometry: L2-normalize tiles before PCA(64)+GMM(C=24)
   and pooling, with a matched within-slide permuted-responsibility control and a
   50/50 centered-variance Euclidean+Spherical blend.
2. Fit-fold centered-variance scaled within-prototype SD at C=24 (25% and 100% of
   prototype-shift centered variance), testing whether E621's strong-miss drop
   (25 -> 18 OOF, 3 -> 2 val) can be captured without uncentered scale dilution.
3. Non-linear and prototype-interaction kernels over the exact PANTHER C=24 Gram:
   slide-level cosine normalization, fit-fold median-heuristic RBF, 50/50
   linear+RBF residual kernel, and degree-2 polynomial (K_cos + 1)^2 capturing
   all pairwise prototype-by-prototype cross-interactions, plus inner-OOF linear
   metadata-free FCOS mitotic density fusion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import _matrix, _staged_file
from scripts.ml.e595_ridge_core import (
    BLOCK_ROWS,
    COHORTS,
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
from scripts.ml.panther_core import (
    PCA_DIM,
    PROTO_SEED,
    SAMPLE_PER_SLIDE,
    PrototypeModel,
    check_embedding_schema,
    fit_prototype_models,
    load_dev_cohort,
    panther_blocks,
)
from scripts.ml.run_e628_h1_panther_epithelial_fcos import (
    ALPHA_ONE,
    fetch_fcos_densities,
)


def fit_ols_fcos(
    h1_scores: np.ndarray, log_density: np.ndarray, target: np.ndarray
) -> np.ndarray:
    """Fit 3-parameter OLS [1, h1, log1p(density)] -> target."""
    design = np.column_stack(
        [np.ones(len(target), dtype=np.float64), h1_scores, log_density]
    )
    beta, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    return beta.astype(np.float64)


def apply_ols_fcos(
    beta: np.ndarray, h1_scores: np.ndarray, log_density: np.ndarray
) -> np.ndarray:
    return beta[0] + beta[1] * h1_scores + beta[2] * log_density


EXPERIMENT = "E637"
PROTO_C = 24
E621_OOF_TOL = 1e-5
E621_VAL_TOL = 1e-10
EPS = 1e-8


def l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Return unit-L2 normalized rows in float32 without modifying the input."""
    x = matrix.astype(np.float64, copy=False)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, EPS)).astype(np.float32)


def sample_dual_means_and_tiles(
    path: Path, slide: str, width: int, sample_cap: int = SAMPLE_PER_SLIDE
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute exact Euclidean and unit-L2 slide means and matched tile subsamples."""
    chunks: list[np.ndarray] = []
    with pq.ParquetFile(path) as source:
        check_embedding_schema(source.schema_arrow, width)
        for batch in source.iter_batches(
            batch_size=BLOCK_ROWS, columns=["embedding"], use_threads=False
        ):
            chunks.append(_matrix(batch["embedding"], width))
    if not chunks:
        raise ValueError("Empty embedding bag")
    eucl = np.concatenate(chunks, axis=0)
    sph = l2_normalize_rows(eucl)
    count = len(eucl)
    mean_eucl = eucl.mean(axis=0, dtype=np.float64).astype(np.float32)
    mean_sph = sph.mean(axis=0, dtype=np.float64).astype(np.float32)
    if count <= sample_cap:
        sample_eucl = eucl.astype(np.float32, copy=True)
        sample_sph = sph.astype(np.float32, copy=True)
    else:
        key = hashlib.sha256(f"{PROTO_SEED}:{slide}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(key, "little"))
        chosen = np.sort(rng.choice(count, size=sample_cap, replace=False))
        sample_eucl = eucl[chosen].astype(np.float32, copy=True)
        sample_sph = sph[chosen].astype(np.float32, copy=True)
    return mean_eucl, mean_sph, sample_eucl, sample_sph, count


def centered_kernel_variance(gram: np.ndarray, fit_idx: np.ndarray) -> float:
    """Exact fit-fold centered Gram energy matching dual_predictions()."""
    kf = gram[np.ix_(fit_idx, fit_idx)]
    variance = float(kf.diagonal().mean() - kf.mean())
    if not np.isfinite(variance) or variance <= 0.0:
        raise ValueError("Non-positive fit-fold centered kernel variance")
    return variance


def cosine_kernel(gram: np.ndarray) -> np.ndarray:
    """Normalize a PSD Gram matrix to slide-level cosine similarity."""
    diag = np.sqrt(np.maximum(np.diag(gram), 1e-12))
    out = gram / np.outer(diag, diag)
    return np.clip(out, -1.0, 1.0)


def rbf_kernel_median_heuristic(
    gram: np.ndarray, fit_idx: np.ndarray
) -> tuple[np.ndarray, float]:
    """Compute fit-fold median-heuristic Gaussian RBF kernel from a linear Gram."""
    diag = np.diag(gram)
    dist2 = np.maximum(0.0, diag[:, None] + diag[None, :] - 2.0 * gram)
    fit_d2 = dist2[np.ix_(fit_idx, fit_idx)]
    triu = fit_d2[np.triu_indices(len(fit_idx), k=1)]
    pos = triu[triu > 0.0]
    if len(pos) == 0:
        raise ValueError("Degenerate fit-fold pairwise distances for RBF kernel")
    sigma2 = float(np.median(pos))
    return np.exp(-dist2 / (2.0 * sigma2)), sigma2


def poly2_kernel(k_cos: np.ndarray) -> np.ndarray:
    """Degree-2 polynomial kernel (K_cos + 1)^2 modeling pairwise prototype interactions."""
    return np.square(k_cos + 1.0)


def blend_centered_kernels(
    k_a: np.ndarray, k_b: np.ndarray, fit_idx: np.ndarray, weight_b: float = 0.5
) -> np.ndarray:
    """Convex combination of two PSD kernels normalized to unit fit-fold centered energy."""
    va = centered_kernel_variance(k_a, fit_idx)
    vb = centered_kernel_variance(k_b, fit_idx)
    return (1.0 - weight_b) * (k_a / va) + weight_b * (k_b / vb)


def add_scaled_block_kernel(
    k_base: np.ndarray,
    k_ref: np.ndarray,
    k_add: np.ndarray,
    fit_idx: np.ndarray,
    ratio: float,
) -> np.ndarray:
    """Add ``k_add`` scaled to ``ratio`` of ``k_ref``'s fit-fold centered energy."""
    v_ref = centered_kernel_variance(k_ref, fit_idx)
    v_add = centered_kernel_variance(k_add, fit_idx)
    return k_base + (ratio * (v_ref / v_add)) * k_add


def kernel_ridge_with_fcos(
    gram: np.ndarray,
    target: np.ndarray,
    log_density: np.ndarray,
    families: np.ndarray,
    folds: np.ndarray,
    fit_idx: np.ndarray,
    held_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Return (held_h1, held_plus_fcos, beta) via strictly fold-honest inner-OOF OLS."""
    held_h1 = dual_predictions(gram, target, fit_idx, held_idx, ALPHA_ONE)[0][:, 0]
    local_map = {int(g): i for i, g in enumerate(fit_idx)}
    inner_oof = np.full(len(fit_idx), np.nan, dtype=np.float64)
    for _, in_fit, in_held in cross_validation(fit_idx, folds, families, target):
        preds = dual_predictions(gram, target, in_fit, in_held, ALPHA_ONE)[0][:, 0]
        inner_oof[[local_map[int(g)] for g in in_held]] = preds
    if not np.isfinite(inner_oof).all():
        raise ValueError("Incomplete inner-OOF predictions for FCOS stacking")
    beta = fit_ols_fcos(inner_oof, log_density[fit_idx], target[fit_idx])
    held_fcos = apply_ols_fcos(beta, held_h1, log_density[held_idx])
    return held_h1, held_fcos, beta.tolist()


def _record_stage(scratch: Path, stage: str) -> None:
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "e637.stage").write_text(stage, encoding="utf-8")


def summarize_cohort(
    cohort: str,
    target: np.ndarray,
    families: np.ndarray,
    scores: dict[str, np.ndarray],
    expected_e563: dict[str, float],
    expected_e621: dict[str, float] | None,
    expected_draw_sha: str | None,
    eff_prototypes: dict[str, dict[str, float]],
    rbf_bandwidths: list[dict[str, float]],
    fcos_betas: list[dict],
) -> dict:
    metrics = {arm: arm_metrics(target, s) for arm, s in scores.items()}
    replay_e563 = {
        m: abs(metrics["eucl_uniform"][m] - expected_e563[m])
        for m in ("auroc", "index_mae")
    }
    if not all(d <= TOL for d in replay_e563.values()):
        raise ValueError(f"{cohort} failed E563 replay: {replay_e563}")

    replay_e621: dict[str, float] | None = None
    if expected_e621 is not None:
        tol = E621_OOF_TOL if cohort == "grouped_oof_1428" else E621_VAL_TOL
        replay_e621 = {
            m: abs(metrics["eucl_panther_c24"][m] - expected_e621[m])
            for m in ("auroc", "index_mae")
        }
        if not all(d <= tol for d in replay_e621.values()):
            raise ValueError(f"{cohort} failed E621/E632 C=24 replay: {replay_e621}")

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
        ("sph_uniform", "eucl_uniform", "sph_mean_vs_e563"),
        ("eucl_panther_c24", "eucl_uniform", "e621_c24_vs_e563"),
        ("sph_panther_c24", "eucl_uniform", "sph_c24_vs_e563"),
        ("sph_panther_c24", "sph_uniform", "sph_c24_vs_sph_mean"),
        ("sph_panther_c24", "sph_panther_c24_random_control", "sph_c24_vs_random_control"),
        ("sph_panther_c24", "eucl_panther_c24", "sph_vs_eucl_c24"),
        ("eucl_plus_sph_panther_c24", "eucl_panther_c24", "eucl_plus_sph_vs_eucl_c24"),
        ("eucl_panther_c24_sd_25", "eucl_panther_c24", "centered_sd25_vs_eucl_c24"),
        ("eucl_panther_c24_sd_eq", "eucl_panther_c24", "centered_sdeq_vs_eucl_c24"),
        ("eucl_panther_c24_cos", "eucl_panther_c24", "cosine_kernel_vs_linear_c24"),
        ("eucl_panther_c24_rbf", "eucl_panther_c24", "rbf_kernel_vs_linear_c24"),
        ("eucl_panther_c24_lin_plus_rbf", "eucl_panther_c24", "lin_plus_rbf_vs_linear_c24"),
        ("eucl_panther_c24_poly2", "eucl_panther_c24", "poly2_kernel_vs_linear_c24"),
        ("sph_panther_c24_lin_plus_rbf", "eucl_panther_c24", "sph_lin_plus_rbf_vs_eucl_c24"),
        ("sph_panther_c24_poly2", "eucl_panther_c24", "sph_poly2_vs_eucl_c24"),
        ("eucl_panther_c24_plus_fcos", "eucl_uniform", "e632_c24_fcos_vs_e563"),
        ("sph_panther_c24_plus_fcos", "eucl_panther_c24_plus_fcos", "sph_fcos_vs_e632"),
        (
            "eucl_plus_sph_panther_c24_plus_fcos",
            "eucl_panther_c24_plus_fcos",
            "eucl_plus_sph_fcos_vs_e632",
        ),
        (
            "eucl_panther_c24_sd_25_plus_fcos",
            "eucl_panther_c24_plus_fcos",
            "sd25_fcos_vs_e632",
        ),
        (
            "eucl_panther_c24_cos_plus_fcos",
            "eucl_panther_c24_plus_fcos",
            "cos_fcos_vs_e632",
        ),
        (
            "eucl_panther_c24_rbf_plus_fcos",
            "eucl_panther_c24_plus_fcos",
            "rbf_fcos_vs_e632",
        ),
        (
            "eucl_panther_c24_lin_plus_rbf_plus_fcos",
            "eucl_panther_c24_plus_fcos",
            "lin_plus_rbf_fcos_vs_e632",
        ),
        (
            "eucl_panther_c24_poly2_plus_fcos",
            "eucl_panther_c24_plus_fcos",
            "poly2_fcos_vs_e632",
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
        "e563_replay_max_abs_diff": replay_e563,
        "e621_c24_replay_max_abs_diff": replay_e621,
        "effective_prototypes": eff_prototypes,
        "rbf_median_sigma2": rbf_bandwidths,
        "fcos_betas": fcos_betas,
        "arm_metrics": metrics,
        "contrasts": contrasts,
    }


def run(config: dict, scratch: Path, threads: int = 4) -> dict:
    started = perf_counter()
    _record_stage(scratch, "startup")
    refuse_unpublished({"h1_residual90": config["archive"]})
    cohort = load_dev_cohort(config)
    ids = cohort.ids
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
    for scope, expected in config["archive"]["inventory"].items():
        for field in ("uri", "members", "listed_bytes", "inventory_sha256"):
            if receipts[scope][field] != expected[field]:
                raise ValueError(
                    f"{scope} archive {field} differs from pinned E563 receipt"
                )

    # Pass 1: exact Euclidean + unit-L2 slide means and matched 64-tile subsamples.
    def _pass1(slide: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        archive = archives[cohort.roster[slide]["split"]]
        info = archive.files[slide]
        with _staged_file(
            archive.uri, archive.directory, info["name"], info["bytes"], scratch
        ) as staged:
            return sample_dual_means_and_tiles(staged, slide, WIDTH, SAMPLE_PER_SLIDE)

    mean_eucl = np.empty((len(ids), WIDTH), dtype=np.float32)
    mean_sph = np.empty((len(ids), WIDTH), dtype=np.float32)
    samples_eucl: list[np.ndarray | None] = [None] * len(ids)
    samples_sph: list[np.ndarray | None] = [None] * len(ids)
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for idx, (me, ms, se, ss, _) in enumerate(
            pool.map(_pass1, [str(s) for s in ids])
        ):
            mean_eucl[idx] = me
            mean_sph[idx] = ms
            samples_eucl[idx] = se
            samples_sph[idx] = ss
    _record_stage(scratch, "pass1_complete")

    with threadpool_limits(limits=threads, user_api="blas"):
        eucl_uniform_scores = score_cohorts(mean_eucl, target, families, folds, train, val)
        sph_uniform_scores = score_cohorts(mean_sph, target, families, folds, train, val)

    # Build fold-honest partitions (5 OOF folds + 1 family-purged val fit).
    partitions: list[tuple[str, np.ndarray, np.ndarray]] = []
    train_rows = np.arange(len(train))
    for fold_idx, (_, fit_local, held_local) in enumerate(
        cross_validation(train_rows, folds[train], families[train], target[train])
    ):
        partitions.append((f"fold_{fold_idx}", train[fit_local], train[held_local]))
    val_fit = purged_indices(families, train, val)
    partitions.append(("val_purged", val_fit, val))

    # Fit Euclidean and Spherical PCA(64) + GMM(C=24) per partition.
    eucl_models: dict[str, PrototypeModel] = {}
    sph_models: dict[str, PrototypeModel] = {}
    with threadpool_limits(limits=threads, user_api="blas"):
        for part_name, fit_idx, _ in partitions:
            _record_stage(scratch, f"fit_proto_{part_name}")
            fit_e = np.concatenate(
                [samples_eucl[int(i)] for i in fit_idx], axis=0  # type: ignore[misc]
            )
            fit_s = np.concatenate(
                [samples_sph[int(i)] for i in fit_idx], axis=0  # type: ignore[misc]
            )
            eucl_models[part_name] = fit_prototype_models(
                fit_e, proto_counts=(PROTO_C,), pca_dim=PCA_DIM, seed=PROTO_SEED
            )[PROTO_C]
            sph_models[part_name] = fit_prototype_models(
                fit_s, proto_counts=(PROTO_C,), pca_dim=PCA_DIM, seed=PROTO_SEED
            )[PROTO_C]
    samples_eucl.clear()
    samples_sph.clear()

    # Disk-backed memmaps on /scratch keep peak RAM < 2.5 GiB across all 6 partitions.
    block_dir = scratch / "e637_blocks"
    block_dir.mkdir(parents=True, exist_ok=True)
    try:
        part_needed = {
            name: np.union1d(fit_idx, held_idx)
            for name, fit_idx, held_idx in partitions
        }
        part_pos = {
            name: {int(s_idx): pos for pos, s_idx in enumerate(needed)}
            for name, needed in part_needed.items()
        }
        slide_to_parts: list[list[str]] = [[] for _ in range(len(ids))]
        for name, needed in part_needed.items():
            for s_idx in needed:
                slide_to_parts[int(s_idx)].append(name)

        eucl_pi: dict[str, np.ndarray] = {}
        sph_pi: dict[str, np.ndarray] = {}
        eucl_shift_maps: dict[str, np.memmap] = {}
        eucl_sd_maps: dict[str, np.memmap] = {}
        sph_shift_maps: dict[str, np.memmap] = {}
        sph_rand_maps: dict[str, np.memmap] = {}

        for name, needed in part_needed.items():
            n_part = len(needed)
            eucl_pi[name] = np.empty((n_part, PROTO_C), dtype=np.float32)
            sph_pi[name] = np.empty((n_part, PROTO_C), dtype=np.float32)
            eucl_shift_maps[name] = np.memmap(
                block_dir / f"{name}_eucl_shift.f32",
                dtype=np.float32,
                mode="w+",
                shape=(n_part, PROTO_C * WIDTH),
            )
            eucl_sd_maps[name] = np.memmap(
                block_dir / f"{name}_eucl_sd.f32",
                dtype=np.float32,
                mode="w+",
                shape=(n_part, PROTO_C * WIDTH),
            )
            sph_shift_maps[name] = np.memmap(
                block_dir / f"{name}_sph_shift.f32",
                dtype=np.float32,
                mode="w+",
                shape=(n_part, PROTO_C * WIDTH),
            )
            sph_rand_maps[name] = np.memmap(
                block_dir / f"{name}_sph_rand.f32",
                dtype=np.float32,
                mode="w+",
                shape=(n_part, PROTO_C * WIDTH),
            )

        train_pos = {int(g): pos for pos, g in enumerate(train)}
        val_pos = {int(g): pos for pos, g in enumerate(val)}
        held_sets = {name: {int(x) for x in held_idx} for name, _, held_idx in partitions}
        eff_held = {
            (coh, geom): np.full(
                len(train if coh == "grouped_oof_1428" else val), np.nan
            )
            for coh in COHORTS
            for geom in ("eucl", "sph")
        }

        _record_stage(scratch, "pass2_stream")

        def _pass2(
            idx: int,
        ) -> tuple[int, dict[str, tuple[dict, dict]]]:
            slide = str(ids[idx])
            archive = archives[cohort.roster[slide]["split"]]
            info = archive.files[slide]
            with _staged_file(
                archive.uri, archive.directory, info["name"], info["bytes"], scratch
            ) as staged:
                chunks: list[np.ndarray] = []
                with pq.ParquetFile(staged) as source:
                    check_embedding_schema(source.schema_arrow, WIDTH)
                    for batch in source.iter_batches(
                        batch_size=BLOCK_ROWS, columns=["embedding"], use_threads=False
                    ):
                        chunks.append(_matrix(batch["embedding"], WIDTH))
                eucl = np.concatenate(chunks, axis=0)
            sph = l2_normalize_rows(eucl)
            out: dict[str, tuple[dict, dict]] = {}
            for part_name in slide_to_parts[idx]:
                b_e = panther_blocks(eucl, eucl_models[part_name], include_sd=True)
                rand_seed = int.from_bytes(
                    hashlib.sha256(
                        f"{PROTO_SEED}:sph:{part_name}:{slide}".encode()
                    ).digest()[:8],
                    "little",
                )
                b_s = panther_blocks(
                    sph, sph_models[part_name], include_sd=False, random_seed=rand_seed
                )
                out[part_name] = (b_e, b_s)
            return idx, out

        with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
            for idx, part_out in pool.map(_pass2, range(len(ids))):
                for part_name, (b_e, b_s) in part_out.items():
                    pos = part_pos[part_name][idx]
                    eucl_pi[part_name][pos] = b_e["pi"]
                    eucl_shift_maps[part_name][pos] = b_e["shift"]
                    eucl_sd_maps[part_name][pos] = b_e["sd"]
                    sph_pi[part_name][pos] = b_s["pi"]
                    sph_shift_maps[part_name][pos] = b_s["shift"]
                    sph_rand_maps[part_name][pos] = b_s["random_shift"]
                    if idx in held_sets[part_name]:
                        if part_name == "val_purged":
                            eff_held[("validation_304", "eucl")][val_pos[idx]] = float(
                                b_e["eff_c"]
                            )
                            eff_held[("validation_304", "sph")][val_pos[idx]] = float(
                                b_s["eff_c"]
                            )
                        else:
                            eff_held[("grouped_oof_1428", "eucl")][
                                train_pos[idx]
                            ] = float(b_e["eff_c"])
                            eff_held[("grouped_oof_1428", "sph")][
                                train_pos[idx]
                            ] = float(b_s["eff_c"])

        # Score all geometry, SD, kernel, and FCOS arms partition-by-partition.
        fcos_arms = (
            "eucl_panther_c24",
            "sph_panther_c24",
            "eucl_plus_sph_panther_c24",
            "eucl_panther_c24_sd_25",
            "eucl_panther_c24_cos",
            "eucl_panther_c24_rbf",
            "eucl_panther_c24_lin_plus_rbf",
            "eucl_panther_c24_poly2",
        )
        base_arms = (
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
            "sph_panther_c24_lin_plus_rbf",
            "sph_panther_c24_poly2",
            *(f"{a}_plus_fcos" for a in fcos_arms),
        )
        arm_scores: dict[str, dict[str, np.ndarray]] = {
            "grouped_oof_1428": {
                a: np.full(len(train), np.nan, dtype=np.float64) for a in base_arms
            },
            "validation_304": {
                a: np.full(len(val), np.nan, dtype=np.float64) for a in base_arms
            },
        }
        arm_scores["grouped_oof_1428"]["eucl_uniform"] = eucl_uniform_scores[
            "grouped_oof_1428"
        ]
        arm_scores["validation_304"]["eucl_uniform"] = eucl_uniform_scores[
            "validation_304"
        ]
        arm_scores["grouped_oof_1428"]["sph_uniform"] = sph_uniform_scores[
            "grouped_oof_1428"
        ]
        arm_scores["validation_304"]["sph_uniform"] = sph_uniform_scores[
            "validation_304"
        ]

        rbf_log: dict[str, list[dict[str, float]]] = {c: [] for c in COHORTS}
        beta_log: dict[str, list[dict]] = {c: [] for c in COHORTS}

        def _assign(
            coh_name: str, arm: str, held_idx: np.ndarray, preds: np.ndarray
        ) -> None:
            if coh_name == "validation_304":
                arm_scores[coh_name][arm] = preds
            else:
                for g_idx, pred in zip(held_idx, preds, strict=True):
                    arm_scores[coh_name][arm][train_pos[int(g_idx)]] = pred

        with threadpool_limits(limits=threads, user_api="blas"):
            for part_name, fit_idx, held_idx in partitions:
                _record_stage(scratch, f"score_{part_name}")
                coh_name = (
                    "validation_304"
                    if part_name == "val_purged"
                    else "grouped_oof_1428"
                )
                needed = part_needed[part_name]
                y_n = target[needed]
                fam_n = families[needed]
                fold_n = folds[needed]
                logd_n = log_density[needed]
                fit_l = np.array(
                    [part_pos[part_name][int(i)] for i in fit_idx], dtype=np.int64
                )
                held_l = np.array(
                    [part_pos[part_name][int(i)] for i in held_idx], dtype=np.int64
                )

                # Build exact Euclidean and Spherical Grams.
                xe_m = mean_eucl[needed].astype(np.float64)
                ge_m = xe_m @ xe_m.T
                xe_pi = eucl_pi[part_name].astype(np.float64)
                ge_pi = xe_pi @ xe_pi.T
                xe_sh = np.asarray(eucl_shift_maps[part_name], dtype=np.float64)
                ge_sh = xe_sh @ xe_sh.T
                del xe_sh
                xe_sd = np.asarray(eucl_sd_maps[part_name], dtype=np.float64)
                ge_sd = xe_sd @ xe_sd.T
                del xe_sd

                xs_m = mean_sph[needed].astype(np.float64)
                gs_m = xs_m @ xs_m.T
                xs_pi = sph_pi[part_name].astype(np.float64)
                gs_pi = xs_pi @ xs_pi.T
                xs_sh = np.asarray(sph_shift_maps[part_name], dtype=np.float64)
                gs_sh = xs_sh @ xs_sh.T
                del xs_sh
                xs_rnd = np.asarray(sph_rand_maps[part_name], dtype=np.float64)
                gs_rnd = gs_m + gs_pi + (xs_rnd @ xs_rnd.T)
                del xs_rnd

                k_eucl = ge_m + ge_pi + ge_sh
                k_sph = gs_m + gs_pi + gs_sh
                k_eucl_plus_sph = blend_centered_kernels(k_eucl, k_sph, fit_l, 0.5)
                k_eucl_sd_25 = add_scaled_block_kernel(
                    k_eucl, ge_sh, ge_sd, fit_l, ratio=0.25
                )
                k_eucl_sd_eq = add_scaled_block_kernel(
                    k_eucl, ge_sh, ge_sd, fit_l, ratio=1.0
                )

                k_eucl_cos = cosine_kernel(k_eucl)
                k_eucl_rbf, sigma2_eucl = rbf_kernel_median_heuristic(k_eucl, fit_l)
                k_eucl_lin_rbf = blend_centered_kernels(
                    k_eucl, k_eucl_rbf, fit_l, weight_b=0.5
                )
                k_eucl_poly2 = poly2_kernel(k_eucl_cos)

                k_sph_cos = cosine_kernel(k_sph)
                k_sph_rbf, sigma2_sph = rbf_kernel_median_heuristic(k_sph, fit_l)
                k_sph_lin_rbf = blend_centered_kernels(
                    k_sph, k_sph_rbf, fit_l, weight_b=0.5
                )
                k_sph_poly2 = poly2_kernel(k_sph_cos)

                rbf_log[coh_name].append(
                    {
                        "partition": part_name,
                        "eucl_sigma2": sigma2_eucl,
                        "sph_sigma2": sigma2_sph,
                    }
                )

                non_fcos_kernels = {
                    "sph_panther_c24_random_control": gs_rnd,
                    "eucl_panther_c24_sd_eq": k_eucl_sd_eq,
                    "sph_panther_c24_lin_plus_rbf": k_sph_lin_rbf,
                    "sph_panther_c24_poly2": k_sph_poly2,
                }
                for arm_name, gram in non_fcos_kernels.items():
                    preds = dual_predictions(gram, y_n, fit_l, held_l, ALPHA_ONE)[0][
                        :, 0
                    ]
                    _assign(coh_name, arm_name, held_idx, preds)

                fcos_kernels = {
                    "eucl_panther_c24": k_eucl,
                    "sph_panther_c24": k_sph,
                    "eucl_plus_sph_panther_c24": k_eucl_plus_sph,
                    "eucl_panther_c24_sd_25": k_eucl_sd_25,
                    "eucl_panther_c24_cos": k_eucl_cos,
                    "eucl_panther_c24_rbf": k_eucl_rbf,
                    "eucl_panther_c24_lin_plus_rbf": k_eucl_lin_rbf,
                    "eucl_panther_c24_poly2": k_eucl_poly2,
                }
                part_betas: dict[str, list[float]] = {}
                for arm_name, gram in fcos_kernels.items():
                    p_h1, p_fcos, beta = kernel_ridge_with_fcos(
                        gram, y_n, logd_n, fam_n, fold_n, fit_l, held_l
                    )
                    _assign(coh_name, arm_name, held_idx, p_h1)
                    _assign(coh_name, f"{arm_name}_plus_fcos", held_idx, p_fcos)
                    part_betas[arm_name] = beta
                beta_log[coh_name].append({"partition": part_name, "betas": part_betas})
    finally:
        shutil.rmtree(block_dir, ignore_errors=True)

    witness = config["witness"]
    e621_witness = witness.get("e621_c24") or {}
    cohorts_out = {}
    for coh_name, idx in (("grouped_oof_1428", train), ("validation_304", val)):
        eff_stats = {
            geom: {
                "median": float(np.median(eff_held[(coh_name, geom)])),
                "mean": float(np.mean(eff_held[(coh_name, geom)])),
                "min": float(np.min(eff_held[(coh_name, geom)])),
            }
            for geom in ("eucl", "sph")
        }
        cohorts_out[coh_name] = summarize_cohort(
            coh_name,
            target[idx],
            families[idx],
            arm_scores[coh_name],
            witness["e563"][coh_name]["arm_metrics"]["h1_residual90"],
            e621_witness.get(coh_name),
            witness["e563"][coh_name].get("bootstrap_draw_sha256"),
            eff_stats,
            rbf_log[coh_name],
            beta_log[coh_name],
        )

    _record_stage(scratch, "done")
    return {
        "experiment": EXPERIMENT,
        "proto_c": PROTO_C,
        "pca_dim": PCA_DIM,
        "sample_per_slide": SAMPLE_PER_SLIDE,
        "primary_cohort": "grouped_oof_1428",
        "archive_inputs": receipts,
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
