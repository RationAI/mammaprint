"""Sweep 1-parameter LSE_beta (Maxsoft) pooling on fold-honest H1 L1 CM5 Residual90 tile scores (E618).

For each of the five original family-grouped training folds (and the family-purged
validation refit), fits the exact E563 normalized alpha-1 ridge head on slide means,
evaluates linear per-tile scores ``t_i = w^T h_i + b`` on each held-out slide, and
pools them via ``LSE_beta(t) = (1 / beta) * log((1 / N) * sum_i exp(beta * t_i))``
for ``beta in (-10, -5, -2, -1, 0, +1, +2, +5, +10)``, where ``beta = 0`` is exact
mean pooling (E563).
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import _matrix, _staged_file, load_membership
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.fit_optimus_l1_benchmark import cross_validation, dual_predictions
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e563_h1_residual90_ridge import (
    ALPHA,
    BLOCK_ROWS,
    COHORTS,
    DRAWS,
    POOL_WORKERS,
    ROSTER_SHA256,
    SEED,
    SPLIT_COUNTS,
    STRONG,
    TOL,
    WIDTHS,
    arm_metrics,
    check_embedding_schema,
    open_archives,
    paired_contrast,
    refuse_unpublished,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file
from scripts.ml.run_l2_cm5_soft_sign import purged_indices


EXPERIMENT = "E618"
WIDTH = WIDTHS["h_optimus_1"]
BETAS = (-10.0, -5.0, -2.0, -1.0, 0.0, 1.0, 2.0, 5.0, 10.0)


def beta_label(beta: float) -> str:
    """Stable arm name for a temperature value."""
    if beta == 0.0:
        return "beta_0"
    sign = "neg" if beta < 0 else "pos"
    magnitude = int(abs(beta)) if float(abs(beta)).is_integer() else abs(beta)
    return f"beta_{sign}{magnitude}"


def lse_pool(tile_scores: np.ndarray, betas: tuple[float, ...] = BETAS) -> np.ndarray:
    """Evaluate exact LSE_beta pooling for every beta on 1D tile scores."""
    scores = np.asarray(tile_scores, dtype=np.float64)
    if scores.ndim != 1 or scores.size == 0 or not np.isfinite(scores).all():
        raise ValueError("Expected non-empty finite 1D tile scores")
    n = scores.size
    log_n = np.log(n)
    out = np.empty(len(betas), dtype=np.float64)
    for idx, beta in enumerate(betas):
        if beta == 0.0:
            out[idx] = float(scores.mean())
            continue
        scaled = beta * scores
        shift = float(scaled.max())
        out[idx] = (shift + float(np.log(np.exp(scaled - shift).sum())) - log_n) / beta
    return out


def affine_head_from_fit(
    features: np.ndarray, target: np.ndarray, fit_indices: np.ndarray
) -> tuple[np.ndarray, float]:
    """Exact E563 affine ridge head (weights, intercept) fitted on ``fit_indices``."""
    x = features.astype(np.float64, copy=False)
    gram = x @ x.T
    scores, coefficients, intercept, energy = dual_predictions(
        gram, target, fit_indices, fit_indices, ALPHA
    )
    center = x[fit_indices].mean(axis=0)
    weights = (x[fit_indices] - center).T @ coefficients[:, 0] / energy
    bias = float(intercept - center @ weights)
    delta = float(np.max(np.abs(x[fit_indices] @ weights + bias - scores[:, 0])))
    if delta > TOL:
        raise ValueError(f"Affine head deviated from dual scores by {delta}")
    return weights, bias


def bag_mean_only(path: Path, width: int) -> tuple[np.ndarray, int]:
    """Mean embedding (float64 accumulation) and tile count of one bag."""
    total = np.zeros(width, dtype=np.float64)
    count = 0
    with pq.ParquetFile(path) as source:
        check_embedding_schema(source.schema_arrow, width)
        for batch in source.iter_batches(
            batch_size=BLOCK_ROWS, columns=["embedding"], use_threads=False
        ):
            matrix = _matrix(batch["embedding"], width)
            total += matrix.sum(axis=0, dtype=np.float64)
            count += len(matrix)
    if count <= 0:
        raise ValueError("Empty embedding bag")
    return (total / count).astype(np.float32), count


def bag_lse_scores(
    path: Path, width: int, weights: np.ndarray, bias: float, betas: tuple[float, ...]
) -> tuple[np.ndarray, float, float]:
    """Stream one bag, project tiles onto ``(weights, bias)``, and pool via LSE_beta."""
    chunks: list[np.ndarray] = []
    with pq.ParquetFile(path) as source:
        check_embedding_schema(source.schema_arrow, width)
        for batch in source.iter_batches(
            batch_size=BLOCK_ROWS, columns=["embedding"], use_threads=False
        ):
            matrix = _matrix(batch["embedding"], width).astype(np.float64, copy=False)
            chunks.append(matrix @ weights + bias)
    if not chunks:
        raise ValueError("Empty embedding bag")
    tile_scores = np.concatenate(chunks)
    pooled = lse_pool(tile_scores, betas)
    return pooled, float(tile_scores.mean()), float(tile_scores.var(ddof=0))


def anova_icc(
    counts: np.ndarray, means: np.ndarray, variances: np.ndarray
) -> dict[str, float]:
    """Exact one-way random-effects ANOVA ICC from per-slide counts, means, and variances."""
    n_slides = len(counts)
    total_n = float(counts.sum())
    grand_mean = float(np.dot(counts, means) / total_n)
    ss_between = float(np.dot(counts, (means - grand_mean) ** 2))
    ss_within = float(np.dot(counts, variances))
    ms_between = ss_between / (n_slides - 1)
    ms_within = ss_within / (total_n - n_slides)
    n0 = (total_n - float(np.dot(counts, counts)) / total_n) / (n_slides - 1)
    var_between = max(0.0, (ms_between - ms_within) / n0)
    icc = var_between / (var_between + ms_within) if (var_between + ms_within) > 0 else 0.0
    return {
        "icc": float(icc),
        "var_between": float(var_between),
        "var_within": float(ms_within),
        "mean_within_sd": float(np.sqrt(max(0.0, ms_within))),
    }


def summarize_cohort(
    cohort: str,
    target: np.ndarray,
    families: np.ndarray,
    pooled_scores: dict[str, np.ndarray],
    expected_baseline: dict[str, float],
    icc_stats: dict[str, float],
) -> dict:
    """Compute arm metrics, baseline parity check, and paired contrasts vs beta=0."""
    base = beta_label(0.0)
    metrics = {arm: arm_metrics(target, scores) for arm, scores in pooled_scores.items()}
    replay = {
        metric: abs(metrics[base][metric] - expected_baseline[metric])
        for metric in ("auroc", "index_mae")
    }
    if not all(delta <= 1e-6 for delta in replay.values()):
        raise ValueError(f"{cohort} beta=0 did not replay E563: {replay}")
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    high_risk = target <= -STRONG
    base_miss = pooled_scores[base] >= 0
    contrasts = {}
    for arm, scores in pooled_scores.items():
        if arm == base:
            continue
        cand_miss = scores >= 0
        contrasts[f"{arm}_minus_{base}"] = paired_contrast(
            target, scores, pooled_scores[base], draws
        ) | {
            "strong_high_risk_misses_corrected": int(
                (high_risk & base_miss & ~cand_miss).sum()
            ),
            "strong_high_risk_misses_introduced": int(
                (high_risk & ~base_miss & cand_miss).sum()
            ),
        }
    return {
        "cohort": cohort,
        "slides": len(target),
        "families": len(set(families)),
        "baseline_replay_absolute_differences": replay,
        "tile_score_variance_decomposition": icc_stats,
        "arm_metrics": metrics,
        "contrasts": contrasts,
    }


def run(config: dict, scratch: Path, threads: int) -> dict:
    if not scratch.is_dir():
        raise ValueError("Expected an existing scratch directory")
    refuse_unpublished({"h1_residual90": config["archive"]})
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
    train, val = (np.flatnonzero(splits == name) for name in SPLIT_COUNTS)
    if (len(train), len(val)) != tuple(SPLIT_COUNTS.values()):
        raise ValueError("Unexpected development coverage")

    archives, receipts = open_archives(config["archive"], roster)
    for scope, expected in config["archive"]["inventory"].items():
        for field in ("uri", "members", "listed_bytes", "inventory_sha256"):
            if receipts[scope][field] != expected[field]:
                raise ValueError(f"{scope} archive {field} differs from pinned E563 receipt")

    # Pass 1: mean-pool all 1,732 bags to fit exact E563 fold-honest affine heads.
    def _pass1(slide: str) -> tuple[np.ndarray, int]:
        archive = archives[roster[slide]["split"]]
        info = archive.files[slide]
        with _staged_file(
            archive.uri, archive.directory, info["name"], info["bytes"], scratch
        ) as staged:
            return bag_mean_only(staged, WIDTH)

    means = np.empty((len(ids), WIDTH), dtype=np.float32)
    counts = np.empty(len(ids), dtype=np.int64)
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for idx, (mean, count) in enumerate(pool.map(_pass1, [str(s) for s in ids])):
            means[idx], counts[idx] = mean, count

    slide_heads: list[tuple[np.ndarray, float] | None] = [None] * len(ids)
    with threadpool_limits(limits=threads, user_api="blas"):
        train_rows = np.arange(len(train))
        for _, fit_local, held_local in cross_validation(
            train_rows, folds[train], families[train], target[train]
        ):
            fit_global = train[fit_local]
            head = affine_head_from_fit(means, target, fit_global)
            for idx in train[held_local]:
                slide_heads[idx] = head
        val_fit = purged_indices(families, train, val)
        val_head = affine_head_from_fit(means, target, val_fit)
        for idx in val:
            slide_heads[idx] = val_head

    if any(head is None for head in slide_heads):
        raise ValueError("Every slide must receive a fold-honest head")

    # Pass 2: stream each slide once and evaluate all LSE_beta temperatures.
    def _pass2(item: tuple[int, str]) -> tuple[np.ndarray, float, float]:
        idx, slide = item
        archive = archives[roster[slide]["split"]]
        info = archive.files[slide]
        weights, bias = slide_heads[idx]  # type: ignore[misc]
        with _staged_file(
            archive.uri, archive.directory, info["name"], info["bytes"], scratch
        ) as staged:
            return bag_lse_scores(staged, WIDTH, weights, bias, BETAS)

    lse_matrix = np.empty((len(ids), len(BETAS)), dtype=np.float64)
    tile_means = np.empty(len(ids), dtype=np.float64)
    tile_vars = np.empty(len(ids), dtype=np.float64)
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for idx, (pooled, t_mean, t_var) in enumerate(
            pool.map(_pass2, [(i, str(s)) for i, s in enumerate(ids)])
        ):
            lse_matrix[idx] = pooled
            tile_means[idx] = t_mean
            tile_vars[idx] = t_var

    labels = [beta_label(b) for b in BETAS]
    cohort_indices = {"grouped_oof_1428": train, "validation_304": val}
    cohorts_out = {}
    for cohort in COHORTS:
        idx = cohort_indices[cohort]
        arm_scores = {label: lse_matrix[idx, j] for j, label in enumerate(labels)}
        icc_stats = anova_icc(counts[idx], tile_means[idx], tile_vars[idx])
        cohorts_out[cohort] = summarize_cohort(
            cohort,
            target[idx],
            families[idx],
            arm_scores,
            config["baseline"][cohort],
            icc_stats,
        )

    return {
        "experiment": EXPERIMENT,
        "recipe": "fold-honest E563 affine ridge tile scores pooled via LSE_beta",
        "betas": list(BETAS),
        "baseline_arm": beta_label(0.0),
        "paired_family_bootstrap_draws": DRAWS,
        "paired_family_bootstrap_seed": SEED,
        "archive_inputs": receipts,
        "test_inputs": [],
        "primary_cohort": "grouped_oof_1428",
        "cohorts": cohorts_out,
        "elapsed_seconds": perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args()
    os.umask(0o077)
    aggregate = run(
        json.loads(args.config.read_bytes()), args.scratch, args.threads
    )
    print(json.dumps(aggregate, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
