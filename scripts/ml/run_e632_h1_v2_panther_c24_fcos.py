"""E632: PANTHER C=24 3-seed GMM ensemble, Virchow2 cross-encoder PANTHER, and FCOS mitotic fusion.

Builds on E621 (H1 panther_c24_concat_mean: 0.86597 OOF AUROC) and E628 (C=16 PANTHER +
FCOS mitotic density: 0.86937 OOF AUROC) on the published L1 CM5 residual90 datasets
(1,428 grouped OOF / 304 descriptive val; test never opened):

1. GMM seed stability & 3-seed ensemble: fits 3 independent fold-honest PCA(64)+diag-GMM
   dictionaries (seeds 20261211, 20261212, 20261213) at C=24 on H-optimus-1 and evaluates
   equal-energy 3-seed prototype Gram averaging (zero extra hyperparameters).
2. Cross-encoder generalization & multi-encoder PANTHER: fits fold-honest PANTHER C=24 on
   Virchow2 L1 CM5 residual90 (2,560-d) and evaluates fit-energy-balanced H1 + Virchow2
   PANTHER fusion (both 50/50 and 75/25 H1-weighted).
3. Pipeline upgrade with metadata-free FCOS mitotic density: stacks C=24 seed0, C=24 3-seed
   ensemble, and H1+Virchow2 PANTHER with the pinned E492/E548 FCOS mitotic density via
   strictly fold-honest inner-OOF 3-parameter OLS.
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
from scripts.ml.e595_ridge_core import (
    ALPHA,
    BLOCK_ROWS,
    COHORTS,
    POOL_WORKERS,
    ROSTER_SHA256,
    SPLIT_COUNTS,
    STRONG,
    TOL,
    WIDTH,
    arm_metrics,
    check_embedding_schema,
    cohort_draws,
    cross_validation,
    dual_predictions,
    open_archives,
    paired_contrast,
    purged_indices,
    refuse_unpublished,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.panther_core import (
    PCA_DIM,
    PROTO_SEED,
    SAMPLE_PER_SLIDE,
    PrototypeModel,
    fit_prototype_models,
    panther_blocks,
    sample_slide_mean_and_tiles,
)
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e628_h1_panther_epithelial_fcos import (
    fetch_fcos_densities,
    gram_ridge_with_inner_fcos,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file


EXPERIMENT = "E632"
H1_WIDTH = WIDTH
V2_WIDTH = 2560
PROTO_C = 24
GMM_SEEDS = (PROTO_SEED, PROTO_SEED + 1, PROTO_SEED + 2)


def fit_centered_energy(gram: np.ndarray, fit_idx: np.ndarray) -> float:
    """Centered Frobenius energy ``trace(H G_fit H)`` using only ``fit_idx`` rows."""
    sub = gram[np.ix_(fit_idx, fit_idx)]
    n = len(fit_idx)
    diag_sum = float(np.trace(sub))
    mean_sum = float(sub.sum()) / float(n)
    energy = diag_sum - mean_sum
    if not np.isfinite(energy) or energy <= 0.0:
        raise ValueError(f"Non-positive centered Gram energy: {energy}")
    return energy


def combine_energy_balanced_grams(
    g_a: np.ndarray,
    g_b: np.ndarray,
    fit_idx: np.ndarray,
    weight_a: float = 0.5,
) -> np.ndarray:
    """Combine two Gram matrices with fit-only centered energy normalization."""
    if not (0.0 < weight_a < 1.0):
        raise ValueError(f"weight_a must lie in (0, 1), got {weight_a}")
    e_a = fit_centered_energy(g_a, fit_idx)
    e_b = fit_centered_energy(g_b, fit_idx)
    return (weight_a / e_a) * g_a + ((1.0 - weight_a) / e_b) * g_b


def average_prototype_grams(grams: list[np.ndarray]) -> np.ndarray:
    """Equal-weight average of multi-seed prototype Gram matrices."""
    if not grams:
        raise ValueError("Expected at least one prototype Gram matrix")
    total = np.zeros_like(grams[0], dtype=np.float64)
    for g in grams:
        total += g
    return total / float(len(grams))


def _sample_encoder_archive(
    archives: dict,
    ids: np.ndarray,
    splits: np.ndarray,
    width: int,
    scratch: Path,
    tag: str,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    n = len(ids)
    means = np.empty((n, width), dtype=np.float32)
    samples: list[np.ndarray | None] = [None] * n
    counts = np.empty(n, dtype=np.int64)

    def one(index: int) -> tuple[int, np.ndarray, np.ndarray, int]:
        slide = str(ids[index])
        split = str(splits[index])
        path = _staged_file(archives[split], slide, scratch / f"{tag}_{split}")
        m, s, c = sample_slide_mean_and_tiles(path, slide, width, SAMPLE_PER_SLIDE)
        return index, m, s, c

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for index, m, s, c in pool.map(one, range(n)):
            means[index] = m
            samples[index] = s
            counts[index] = c

    return means, [s for s in samples if s is not None], counts


def _encode_models_grams(
    archives: dict,
    ids: np.ndarray,
    splits: np.ndarray,
    width: int,
    models: list[PrototypeModel],
    scratch: Path,
    tag: str,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Encode all slides for one or more PrototypeModels in a single disk pass."""
    n = len(ids)
    feat_dim = models[0].components + models[0].components * width
    mats = [np.empty((n, feat_dim), dtype=np.float32) for _ in models]
    eff_c = np.empty((len(models), n), dtype=np.float64)

    def encode_one(index: int) -> tuple[int, list[np.ndarray], list[float]]:
        slide = str(ids[index])
        split = str(splits[index])
        path = _staged_file(archives[split], slide, scratch / f"{tag}_{split}")
        chunks: list[np.ndarray] = []
        with pq.ParquetFile(path) as source:
            check_embedding_schema(source.schema_arrow, width)
            for batch in source.iter_batches(
                batch_size=BLOCK_ROWS, columns=["embedding"], use_threads=False
            ):
                chunks.append(_matrix(batch["embedding"], width))
        matrix = np.concatenate(chunks, axis=0)
        vecs: list[np.ndarray] = []
        ecs: list[float] = []
        for model in models:
            blocks = panther_blocks(matrix, model, include_sd=False)
            vecs.append(np.concatenate([blocks["pi"], blocks["shift"]]))
            ecs.append(float(blocks["eff_c"]))
        return index, vecs, ecs

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for index, vecs, ecs in pool.map(encode_one, range(n)):
            for m_idx, (vec, ec) in enumerate(zip(vecs, ecs, strict=True)):
                mats[m_idx][index] = vec
                eff_c[m_idx, index] = ec

    grams = []
    for mat in mats:
        m64 = mat.astype(np.float64)
        grams.append(m64 @ m64.T)
    return grams, eff_c


def _verify_receipts(receipts: dict, expected: dict, label: str) -> dict:
    for split in ("train", "val"):
        inv = receipts[split]
        exp = expected[split]
        if inv["uri"] != exp["uri"]:
            raise ValueError(f"{label} {split} URI mismatch")
        if inv["inventory_sha256"] != exp["inventory_sha256"]:
            raise ValueError(f"{label} {split} inventory SHA-256 mismatch")
    return receipts


def run(config: dict, scratch: Path) -> dict:
    started = perf_counter()
    for key in ("reference_roster", "data_mapping"):
        check_file(Path(config[key]["path"]), config[key]["sha256"])

    refuse_unpublished({"h1": config["h1_archive"], "v2": config["v2_archive"]})

    roster_path = Path(config["reference_roster"]["path"])
    if check_file(roster_path, ROSTER_SHA256) != config["reference_roster"]["sha256"]:
        raise ValueError("Reference roster digest mismatch")
    roster = load_reference_roster(roster_path)
    membership = load_membership(Path(config["data_mapping"]["path"]))

    ids = np.array(sorted(roster), dtype=object)
    splits = np.array([roster[s]["split"] for s in ids], dtype=object)
    target = np.array([roster[s]["index"] for s in ids], dtype=np.float64)
    families = np.array([canonical_family(s, membership) for s in ids], dtype=object)
    folds = np.array([roster[s]["fold"] for s in ids], dtype=np.int64)
    train_idx = np.flatnonzero(splits == "train")
    val_idx = np.flatnonzero(splits == "val")
    if len(train_idx) != SPLIT_COUNTS["train"] or len(val_idx) != SPLIT_COUNTS["val"]:
        raise ValueError("Unexpected development roster split counts")

    cv_splits = list(cross_validation(train_idx, folds, families, target))
    val_fit_idx = purged_indices(families, train_idx, val_idx)

    train_density, val_density = fetch_fcos_densities(
        ids[train_idx], ids[val_idx], config["fcos"]
    )
    log_density = np.empty(len(ids), dtype=np.float64)
    log_density[train_idx] = np.log1p(train_density)
    log_density[val_idx] = np.log1p(val_density)

    h1_archives, h1_receipts = open_archives(config["h1_archive"], roster)
    v2_archives, v2_receipts = open_archives(config["v2_archive"], roster)
    h1_inv = _verify_receipts(h1_receipts, config["h1_archive"]["inventory"], "h1")
    v2_inv = _verify_receipts(v2_receipts, config["v2_archive"]["inventory"], "v2")

    h1_means, h1_samples, h1_counts = _sample_encoder_archive(
        h1_archives, ids, splits, H1_WIDTH, scratch, "h1"
    )
    v2_means, v2_samples, v2_counts = _sample_encoder_archive(
        v2_archives, ids, splits, V2_WIDTH, scratch, "v2"
    )
    if not np.array_equal(h1_counts, v2_counts):
        raise ValueError("H1 and Virchow2 residual90 per-slide tile counts differ")

    g_h1_mean = h1_means.astype(np.float64) @ h1_means.astype(np.float64).T
    g_v2_mean = v2_means.astype(np.float64) @ v2_means.astype(np.float64).T

    arm_names = (
        "h1_uniform",
        "v2_uniform",
        "h1_panther_c24_seed0",
        "h1_panther_c24_seed1",
        "h1_panther_c24_seed2",
        "h1_panther_c24_multiseed3",
        "v2_panther_c24_concat_mean",
        "h1_v2_panther_c24_balanced50",
        "h1_v2_panther_c24_h1_75",
        "h1_panther_c24_seed0_plus_fcos",
        "h1_panther_c24_multiseed3_plus_fcos",
        "h1_v2_panther_c24_h1_75_plus_fcos",
    )
    oof_preds = {a: np.full(len(train_idx), np.nan, dtype=np.float64) for a in arm_names}
    val_preds = {a: np.full(len(val_idx), np.nan, dtype=np.float64) for a in arm_names}
    train_pos = {int(g): i for i, g in enumerate(train_idx)}

    for _, fit_idx, held_idx in cv_splits:
        pos = [train_pos[int(g)] for g in held_idx]
        oof_preds["h1_uniform"][pos] = dual_predictions(
            g_h1_mean, target, fit_idx, held_idx, ALPHA
        )[0][:, 0]
        oof_preds["v2_uniform"][pos] = dual_predictions(
            g_v2_mean, target, fit_idx, held_idx, ALPHA
        )[0][:, 0]
    val_preds["h1_uniform"] = dual_predictions(
        g_h1_mean, target, val_fit_idx, val_idx, ALPHA
    )[0][:, 0]
    val_preds["v2_uniform"] = dual_predictions(
        g_v2_mean, target, val_fit_idx, val_idx, ALPHA
    )[0][:, 0]

    e563_replay_diff: dict[str, dict[str, float]] = {}
    for cohort_name, y_t, pred in (
        ("grouped_oof_1428", target[train_idx], oof_preds["h1_uniform"]),
        ("validation_304", target[val_idx], val_preds["h1_uniform"]),
    ):
        m = arm_metrics(y_t, pred)
        exp = config["baseline"][cohort_name]
        diff = {k: abs(float(m[k]) - float(exp[k])) for k in ("auroc", "index_mae")}
        e563_replay_diff[cohort_name] = diff
        if max(diff.values()) > TOL:
            raise ValueError(f"E563 replay failed on {cohort_name}: {diff}")

    def score_partition(
        fit_idx: np.ndarray, held_idx: np.ndarray
    ) -> dict[str, np.ndarray]:
        h1_fit_tiles = np.concatenate([h1_samples[int(i)] for i in fit_idx], axis=0)
        v2_fit_tiles = np.concatenate([v2_samples[int(i)] for i in fit_idx], axis=0)
        h1_models = [
            fit_prototype_models(h1_fit_tiles, (PROTO_C,), PCA_DIM, s)[PROTO_C]
            for s in GMM_SEEDS
        ]
        v2_models = [
            fit_prototype_models(v2_fit_tiles, (PROTO_C,), PCA_DIM, PROTO_SEED)[PROTO_C]
        ]

        h1_proto_grams, _ = _encode_models_grams(
            h1_archives, ids, splits, H1_WIDTH, h1_models, scratch, "h1"
        )
        v2_proto_grams, _ = _encode_models_grams(
            v2_archives, ids, splits, V2_WIDTH, v2_models, scratch, "v2"
        )

        g_h1_ms3_proto = average_prototype_grams(h1_proto_grams)
        g_h1_ms3 = g_h1_mean + g_h1_ms3_proto
        g_v2_full = g_v2_mean + v2_proto_grams[0]
        g_bal50 = combine_energy_balanced_grams(g_h1_ms3, g_v2_full, fit_idx, 0.5)
        g_h1_75 = combine_energy_balanced_grams(g_h1_ms3, g_v2_full, fit_idx, 0.75)

        out: dict[str, np.ndarray] = {}
        for s_idx, g_p in enumerate(h1_proto_grams):
            key = f"h1_panther_c24_seed{s_idx}"
            if s_idx == 0:
                p_h1, p_fcos, _ = gram_ridge_with_inner_fcos(
                    g_h1_mean,
                    g_p,
                    target,
                    log_density,
                    families,
                    folds,
                    fit_idx,
                    held_idx,
                )
                out[key] = p_h1
                out["h1_panther_c24_seed0_plus_fcos"] = p_fcos
            else:
                out[key] = dual_predictions(
                    g_h1_mean + g_p, target, fit_idx, held_idx, ALPHA
                )[0][:, 0]

        p_ms3, p_ms3_fcos, _ = gram_ridge_with_inner_fcos(
            g_h1_mean,
            g_h1_ms3_proto,
            target,
            log_density,
            families,
            folds,
            fit_idx,
            held_idx,
        )
        out["h1_panther_c24_multiseed3"] = p_ms3
        out["h1_panther_c24_multiseed3_plus_fcos"] = p_ms3_fcos

        out["v2_panther_c24_concat_mean"] = dual_predictions(
            g_v2_full, target, fit_idx, held_idx, ALPHA
        )[0][:, 0]
        out["h1_v2_panther_c24_balanced50"] = dual_predictions(
            g_bal50, target, fit_idx, held_idx, ALPHA
        )[0][:, 0]

        p_75, p_75_fcos, _ = gram_ridge_with_inner_fcos(
            g_h1_75,
            None,
            target,
            log_density,
            families,
            folds,
            fit_idx,
            held_idx,
        )
        out["h1_v2_panther_c24_h1_75"] = p_75
        out["h1_v2_panther_c24_h1_75_plus_fcos"] = p_75_fcos
        return out

    for _, fit_idx, held_idx in cv_splits:
        pos = [train_pos[int(g)] for g in held_idx]
        part = score_partition(fit_idx, held_idx)
        for name, values in part.items():
            oof_preds[name][pos] = values

    val_part = score_partition(val_fit_idx, val_idx)
    for name, values in val_part.items():
        val_preds[name] = values

    contrasts_spec = (
        ("h1_panther_c24_multiseed3", "h1_uniform", "multiseed3_vs_e563"),
        ("h1_panther_c24_multiseed3", "h1_panther_c24_seed0", "multiseed3_vs_seed0"),
        ("v2_panther_c24_concat_mean", "v2_uniform", "v2_panther_vs_v2_mean"),
        ("h1_v2_panther_c24_balanced50", "h1_panther_c24_multiseed3", "h1v2_50_vs_h1_ms3"),
        ("h1_v2_panther_c24_h1_75", "h1_panther_c24_multiseed3", "h1v2_75_vs_h1_ms3"),
        ("h1_panther_c24_seed0_plus_fcos", "h1_uniform", "c24_fcos_vs_e563"),
        ("h1_panther_c24_multiseed3_plus_fcos", "h1_uniform", "c24_ms3_fcos_vs_e563"),
        (
            "h1_panther_c24_multiseed3_plus_fcos",
            "h1_panther_c24_multiseed3",
            "fcos_increment_over_c24_ms3",
        ),
        ("h1_v2_panther_c24_h1_75_plus_fcos", "h1_uniform", "h1v2_c24_fcos_vs_e563"),
        (
            "h1_v2_panther_c24_h1_75_plus_fcos",
            "h1_panther_c24_multiseed3_plus_fcos",
            "v2_increment_on_top_of_h1_ms3_fcos",
        ),
    )

    cohorts_out = {}
    for cohort_name, idx, preds in (
        ("grouped_oof_1428", train_idx, oof_preds),
        ("validation_304", val_idx, val_preds),
    ):
        y_t = target[idx]
        fam = families[idx]
        draws = cohort_draws(y_t, fam)
        arm_m = {a: arm_metrics(y_t, preds[a]) for a in arm_names}
        seed_aurocs = [
            float(arm_m[f"h1_panther_c24_seed{i}"]["auroc"])
            for i in range(len(GMM_SEEDS))
        ]
        contrasts = {}
        for cand, base, role in contrasts_spec:
            key = f"{cand}_minus_{base}"
            entry = paired_contrast(y_t, preds[cand], preds[base], draws)
            entry["role"] = role
            contrasts[key] = entry
        cohorts_out[cohort_name] = {
            "slides": len(idx),
            "high_risk": int((y_t < 0.0).sum()),
            "strong_high_risk": int((y_t <= -STRONG).sum()),
            "seed_auroc_summary": {
                "seeds": list(GMM_SEEDS),
                "aurocs": seed_aurocs,
                "mean": float(np.mean(seed_aurocs)),
                "sd": float(np.std(seed_aurocs, ddof=1)),
                "range": float(max(seed_aurocs) - min(seed_aurocs)),
            },
            "arm_metrics": arm_m,
            "contrasts": contrasts,
        }

    return {
        "experiment": EXPERIMENT,
        "primary_cohort": COHORTS[0],
        "proto_c": PROTO_C,
        "gmm_seeds": list(GMM_SEEDS),
        "archive_inputs": {"h1_residual90": h1_inv, "virchow2_residual90": v2_inv},
        "test_inputs": [],
        "e563_replay_max_abs_diff": e563_replay_diff,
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
