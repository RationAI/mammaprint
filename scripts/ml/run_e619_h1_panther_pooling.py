"""Fold-honest PANTHER distributional prototype pooling (C=8, 16) -> ridge on H1 L1 CM5 Residual90 (E619).

Fits a fold-honest PCA(64) + diagonal-covariance Gaussian Mixture Model with
``C in (8, 16)`` morphological prototypes on a deterministic subsample of training
tiles inside each of the five original family-grouped folds (and separately for the
family-purged validation fit). Each slide is encoded by its prototype mixture
proportions ``pi_c`` and prototype-weighted raw 1,536-d H-optimus-1 shifts
``sqrt(pi_c) * (mu_c - mean)`` (plus the uniform slide mean in the concat arm),
then scored with the exact E563 centered-feature-energy normalized alpha-1 dual ridge.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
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
    score_cohorts,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file
from scripts.ml.run_l2_cm5_soft_sign import purged_indices


EXPERIMENT = "E619"
WIDTH = WIDTHS["h_optimus_1"]
PROTO_COUNTS = (8, 16)
PCA_DIM = 64
SAMPLE_PER_SLIDE = 64
PROTO_SEED = 20261211


@dataclass(frozen=True)
class PrototypeModel:
    """Fold-honest PCA + diagonal GMM prototype assigner."""

    pca: PCA
    gmm: GaussianMixture
    components: int


def sample_slide_mean_and_tiles(
    path: Path, slide: str, width: int, sample_cap: int = SAMPLE_PER_SLIDE
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute exact slide mean and a deterministic tile subsample in one pass."""
    chunks: list[np.ndarray] = []
    with pq.ParquetFile(path) as source:
        check_embedding_schema(source.schema_arrow, width)
        for batch in source.iter_batches(
            batch_size=BLOCK_ROWS, columns=["embedding"], use_threads=False
        ):
            chunks.append(_matrix(batch["embedding"], width))
    if not chunks:
        raise ValueError("Empty embedding bag")
    matrix = np.concatenate(chunks, axis=0)
    count = len(matrix)
    mean = matrix.mean(axis=0, dtype=np.float64).astype(np.float32)
    if count <= sample_cap:
        sample = matrix.astype(np.float32, copy=True)
    else:
        key = hashlib.sha256(f"{PROTO_SEED}:{slide}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(key, "little"))
        chosen = np.sort(rng.choice(count, size=sample_cap, replace=False))
        sample = matrix[chosen].astype(np.float32, copy=True)
    return mean, sample, count


def fit_prototype_models(
    samples: np.ndarray,
    proto_counts: tuple[int, ...] = PROTO_COUNTS,
    pca_dim: int = PCA_DIM,
    seed: int = PROTO_SEED,
) -> dict[int, PrototypeModel]:
    """Fit one shared PCA and diagonal GMMs for each prototype count on training tiles."""
    n_samples, width = samples.shape
    dim = min(pca_dim, n_samples - 1, width)
    pca = PCA(n_components=dim, svd_solver="randomized", random_state=seed)
    projected = pca.fit_transform(samples.astype(np.float32, copy=False))
    models: dict[int, PrototypeModel] = {}
    for c in proto_counts:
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


def panther_encode(
    matrix: np.ndarray, model: PrototypeModel
) -> tuple[np.ndarray, np.ndarray, float]:
    """Encode a bag ``(N, D)`` into PANTHER weighted prototype means and effective count."""
    projected = model.pca.transform(matrix.astype(np.float32, copy=False))
    resp = model.gmm.predict_proba(projected)  # (N, C)
    n = float(len(matrix))
    pi = resp.sum(axis=0, dtype=np.float64) / n  # (C,)
    # Prototype-weighted sums: (C, D)
    weighted_sum = resp.T.astype(np.float64) @ matrix.astype(np.float64)
    counts_c = resp.sum(axis=0, dtype=np.float64)[:, None]
    proto_means = np.divide(
        weighted_sum,
        np.maximum(counts_c, 1e-8),
        out=np.zeros_like(weighted_sum),
    )
    bag_mean = matrix.mean(axis=0, dtype=np.float64)
    # Primary PANTHER vector: [pi_1..pi_C, sqrt(pi_c) * proto_means]
    sqrt_pi = np.sqrt(np.maximum(pi, 0.0))[:, None]
    panther_vec = np.concatenate([pi, (sqrt_pi * proto_means).ravel()]).astype(
        np.float32
    )
    # Concat-with-mean vector: [bag_mean, pi, sqrt(pi_c) * (proto_means - bag_mean)]
    concat_vec = np.concatenate(
        [bag_mean, pi, (sqrt_pi * (proto_means - bag_mean[None, :])).ravel()]
    ).astype(np.float32)
    eff_c = float(1.0 / np.square(pi).sum()) if pi.sum() > 0 else 0.0
    return panther_vec, concat_vec, eff_c


def score_fold_matrix(
    features: np.ndarray, target: np.ndarray, fit_idx: np.ndarray, held_idx: np.ndarray
) -> np.ndarray:
    """Dual ridge prediction on ``held_idx`` fitted only on ``fit_idx``."""
    x = features.astype(np.float64, copy=False)
    gram = x @ x.T
    scores, *_ = dual_predictions(gram, target, fit_idx, held_idx, ALPHA)
    return scores[:, 0]


def summarize_cohort(
    cohort: str,
    target: np.ndarray,
    families: np.ndarray,
    scores: dict[str, np.ndarray],
    expected_baseline: dict[str, float],
    eff_prototypes: dict[str, dict[str, float]],
) -> dict:
    """Compute metrics, E563 replay check, and paired contrasts vs uniform mean."""
    metrics = {arm: arm_metrics(target, s) for arm, s in scores.items()}
    replay = {
        metric: abs(metrics["uniform"][metric] - expected_baseline[metric])
        for metric in ("auroc", "index_mae")
    }
    if not all(delta <= TOL for delta in replay.values()):
        raise ValueError(f"{cohort} uniform arm failed E563 replay: {replay}")
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    high_risk = target <= -STRONG
    base_miss = scores["uniform"] >= 0
    contrasts = {}
    for arm, pred in scores.items():
        if arm == "uniform":
            continue
        cand_miss = pred >= 0
        contrasts[f"{arm}_minus_uniform"] = paired_contrast(
            target, pred, scores["uniform"], draws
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
        "effective_prototypes": eff_prototypes,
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

    # Pass 1: exact slide means + deterministic tile subsample per slide.
    def _pass1(slide: str) -> tuple[np.ndarray, np.ndarray, int]:
        archive = archives[roster[slide]["split"]]
        info = archive.files[slide]
        with _staged_file(
            archive.uri, archive.directory, info["name"], info["bytes"], scratch
        ) as staged:
            return sample_slide_mean_and_tiles(staged, slide, WIDTH)

    means = np.empty((len(ids), WIDTH), dtype=np.float32)
    samples_by_slide: list[np.ndarray | None] = [None] * len(ids)
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for idx, (mean, sample, _) in enumerate(pool.map(_pass1, [str(s) for s in ids])):
            means[idx] = mean
            samples_by_slide[idx] = sample

    # Baseline E563 uniform mean-pool scores.
    with threadpool_limits(limits=threads, user_api="blas"):
        uniform_cohorts = score_cohorts(means, target, families, folds, train, val)

    # Fit fold-honest prototype models (5 CV folds + 1 family-purged val fit).
    partitions: list[tuple[str, np.ndarray, np.ndarray]] = []
    train_rows = np.arange(len(train))
    for fold_idx, (_, fit_local, held_local) in enumerate(
        cross_validation(train_rows, folds[train], families[train], target[train])
    ):
        partitions.append((f"fold_{fold_idx}", train[fit_local], train[held_local]))
    val_fit = purged_indices(families, train, val)
    partitions.append(("val_purged", val_fit, val))

    partition_models: dict[str, dict[int, PrototypeModel]] = {}
    with threadpool_limits(limits=threads, user_api="blas"):
        for part_name, fit_idx, _ in partitions:
            fit_tiles = np.concatenate(
                [samples_by_slide[i] for i in fit_idx], axis=0  # type: ignore[misc]
            )
            partition_models[part_name] = fit_prototype_models(fit_tiles)
            print(f"Fitted prototype models for {part_name} ({len(fit_tiles)} tiles).", flush=True)
    # Free subsampled training tiles before Pass 2.
    samples_by_slide.clear()

    # Pass 2: stream each slide once and encode under every partition that uses it.
    part_needed: dict[str, np.ndarray] = {
        name: np.union1d(fit_idx, held_idx) for name, fit_idx, held_idx in partitions
    }
    slide_to_parts: list[list[str]] = [[] for _ in range(len(ids))]
    part_pos: dict[str, dict[int, int]] = {}
    for name, needed in part_needed.items():
        part_pos[name] = {int(slide_idx): pos for pos, slide_idx in enumerate(needed)}
        for slide_idx in needed:
            slide_to_parts[int(slide_idx)].append(name)

    encoded_panther: dict[tuple[str, int], np.ndarray] = {}
    encoded_concat: dict[tuple[str, int], np.ndarray] = {}
    eff_c_held: dict[tuple[str, int], np.ndarray] = {}
    for name, needed in part_needed.items():
        for c in PROTO_COUNTS:
            encoded_panther[(name, c)] = np.empty(
                (len(needed), c + c * WIDTH), dtype=np.float32
            )
            encoded_concat[(name, c)] = np.empty(
                (len(needed), WIDTH + c + c * WIDTH), dtype=np.float32
            )
    for c in PROTO_COUNTS:
        eff_c_held[("grouped_oof_1428", c)] = np.full(len(train), np.nan)
        eff_c_held[("validation_304", c)] = np.full(len(val), np.nan)

    train_pos = {int(g): pos for pos, g in enumerate(train)}
    val_pos = {int(g): pos for pos, g in enumerate(val)}
    held_sets = {name: {int(x) for x in held_idx} for name, _, held_idx in partitions}

    def _pass2(idx: int) -> tuple[int, dict[tuple[str, int], tuple[np.ndarray, np.ndarray, float]]]:
        slide = str(ids[idx])
        archive = archives[roster[slide]["split"]]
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
            matrix = np.concatenate(chunks, axis=0)
        out = {}
        for part_name in slide_to_parts[idx]:
            for c, model in partition_models[part_name].items():
                out[(part_name, c)] = panther_encode(matrix, model)
        return idx, out

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for idx, encodings in pool.map(_pass2, range(len(ids))):
            for (part_name, c), (p_vec, c_vec, eff_c) in encodings.items():
                pos = part_pos[part_name][idx]
                encoded_panther[(part_name, c)][pos] = p_vec
                encoded_concat[(part_name, c)][pos] = c_vec
                if idx in held_sets[part_name]:
                    if part_name == "val_purged":
                        eff_c_held[("validation_304", c)][val_pos[idx]] = eff_c
                    else:
                        eff_c_held[("grouped_oof_1428", c)][train_pos[idx]] = eff_c

    # Score every arm fold-honestly using exact E563 dual ridge.
    arm_scores: dict[str, dict[str, np.ndarray]] = {
        "grouped_oof_1428": {"uniform": uniform_cohorts["grouped_oof_1428"]},
        "validation_304": {"uniform": uniform_cohorts["validation_304"]},
    }
    for c in PROTO_COUNTS:
        for prefix, store in (
            (f"panther_c{c}", encoded_panther),
            (f"panther_c{c}_concat_mean", encoded_concat),
        ):
            oof = np.full(len(train), np.nan, dtype=np.float64)
            val_pred = np.full(len(val), np.nan, dtype=np.float64)
            with threadpool_limits(limits=threads, user_api="blas"):
                for part_name, fit_idx, held_idx in partitions:
                    feats = store[(part_name, c)]
                    needed = part_needed[part_name]
                    y_needed = target[needed]
                    fit_local = np.array([part_pos[part_name][int(i)] for i in fit_idx])
                    held_local = np.array([part_pos[part_name][int(i)] for i in held_idx])
                    preds = score_fold_matrix(feats, y_needed, fit_local, held_local)
                    if part_name == "val_purged":
                        val_pred = preds
                    else:
                        for g_idx, pred in zip(held_idx, preds, strict=True):
                            oof[train_pos[int(g_idx)]] = pred
            arm_scores["grouped_oof_1428"][prefix] = oof
            arm_scores["validation_304"][prefix] = val_pred

    cohorts_out = {}
    cohort_indices = {"grouped_oof_1428": train, "validation_304": val}
    for cohort in COHORTS:
        idx = cohort_indices[cohort]
        eff_stats = {
            f"c{c}": {
                "median": float(np.median(eff_c_held[(cohort, c)])),
                "mean": float(np.mean(eff_c_held[(cohort, c)])),
                "min": float(np.min(eff_c_held[(cohort, c)])),
            }
            for c in PROTO_COUNTS
        }
        cohorts_out[cohort] = summarize_cohort(
            cohort,
            target[idx],
            families[idx],
            arm_scores[cohort],
            config["baseline"][cohort],
            eff_stats,
        )

    return {
        "experiment": EXPERIMENT,
        "recipe": "fold-honest PCA(64)+diag-GMM PANTHER prototype pooling (C=8,16) into E563 dual ridge",
        "proto_counts": list(PROTO_COUNTS),
        "pca_dim": PCA_DIM,
        "sample_per_slide": SAMPLE_PER_SLIDE,
        "baseline_arm": "uniform",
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
