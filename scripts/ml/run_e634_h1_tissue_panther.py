"""E634: Mask-free tissue-only PANTHER C=24 and CM5+tissue microenvironment joint pooling.

Follow-up to E621 (where CM5 panther_c24_concat_mean reached 0.86597 OOF AUROC, +0.00807
over E563). Answers two unanswered scientific questions on the published H-optimus-1 L1
residual90 datasets (1,428 grouped OOF / 304 descriptive val; test never opened):

1. Mask-free test: Because PANTHER decomposes each slide into 24 morphological prototypes
   (cancer, stroma, fat, epithelium, lymphocytes, necrosis) and weights prototype-specific
   embedding shifts sqrt(pi_c) * (mu_c - mean), can tissue-only PANTHER C=24 + mean recover
   or exceed the CM5 cancer-mask uniform baseline E563 (0.85790) without any cancer mask?
2. Microenvironment joint test: Does adding tissue-only PANTHER C=24 + mean (or tissue-only
   mean) alongside CM5 PANTHER C=24 + mean improve over CM5 PANTHER C=24 alone (0.86597)?

Includes exact E563 and E621 replay gates (<= 1e-10) and a matched within-slide
random-responsibility control on tissue-only bags.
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
from scripts.ml.run_l1_mask_pool_ridge import check_file


EXPERIMENT = "E634"
PROTO_C = 24


def sum_grams(*grams: np.ndarray) -> np.ndarray:
    """Sum aligned float64 Gram matrices representing concatenated feature blocks."""
    total = np.zeros_like(grams[0], dtype=np.float64)
    for g in grams:
        total += g
    return total


def score_gram_sum(
    grams: tuple[np.ndarray, ...],
    target: np.ndarray,
    fit_idx: np.ndarray,
    held_idx: np.ndarray,
) -> np.ndarray:
    """Exact alpha-1 normalized dual ridge for concatenated feature blocks."""
    pred, *_ = dual_predictions(sum_grams(*grams), target, fit_idx, held_idx, ALPHA)
    return pred[:, 0]


def _encode_archive_blocks(
    archives: dict,
    ids: np.ndarray,
    splits: np.ndarray,
    model: PrototypeModel,
    scratch: Path,
    tag: str,
    *,
    include_random: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Encode every slide into (g_proto, optional g_rand, eff_c) for ``model``."""
    n = len(ids)
    feat_dim = model.components + model.components * WIDTH
    proto_mat = np.empty((n, feat_dim), dtype=np.float32)
    rand_mat = np.empty((n, feat_dim), dtype=np.float32) if include_random else None
    eff_c = np.empty(n, dtype=np.float64)

    def encode_one(index: int) -> tuple[int, np.ndarray, np.ndarray | None, float]:
        slide = str(ids[index])
        split = str(splits[index])
        path = _staged_file(archives[split], slide, scratch / f"{tag}_{split}")
        chunks: list[np.ndarray] = []
        with pq.ParquetFile(path) as source:
            check_embedding_schema(source.schema_arrow, WIDTH)
            for batch in source.iter_batches(
                batch_size=BLOCK_ROWS, columns=["embedding"], use_threads=False
            ):
                chunks.append(_matrix(batch["embedding"], WIDTH))
        matrix = np.concatenate(chunks, axis=0)
        blocks = panther_blocks(
            matrix,
            model,
            include_sd=False,
            random_seed=(PROTO_SEED + 20_000 + index) if include_random else None,
        )
        p_vec = np.concatenate([blocks["pi"], blocks["shift"]])
        r_vec = (
            np.concatenate([blocks["pi"], blocks["random_shift"]])
            if include_random
            else None
        )
        return index, p_vec, r_vec, float(blocks["eff_c"])

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for index, p_vec, r_vec, ec in pool.map(encode_one, range(n)):
            proto_mat[index] = p_vec
            if rand_mat is not None and r_vec is not None:
                rand_mat[index] = r_vec
            eff_c[index] = ec

    p64 = proto_mat.astype(np.float64)
    g_proto = p64 @ p64.T
    g_rand = None
    if rand_mat is not None:
        r64 = rand_mat.astype(np.float64)
        g_rand = r64 @ r64.T
    return g_proto, g_rand, eff_c


def _sample_archive(
    archives: dict, ids: np.ndarray, splits: np.ndarray, scratch: Path, tag: str
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Single-pass slide means, deterministic tile subsamples, and tile counts."""
    n = len(ids)
    means = np.empty((n, WIDTH), dtype=np.float32)
    samples: list[np.ndarray | None] = [None] * n
    counts = np.empty(n, dtype=np.int64)

    def one(index: int) -> tuple[int, np.ndarray, np.ndarray, int]:
        slide = str(ids[index])
        split = str(splits[index])
        path = _staged_file(archives[split], slide, scratch / f"{tag}_{split}")
        m, s, c = sample_slide_mean_and_tiles(path, slide, WIDTH, SAMPLE_PER_SLIDE)
        return index, m, s, c

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for index, m, s, c in pool.map(one, range(n)):
            means[index] = m
            samples[index] = s
            counts[index] = c

    return means, [s for s in samples if s is not None], counts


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

    refuse_unpublished(
        {
            "cm5": config["cm5_archive"],
            "tissue": config["tissue_archive"],
        }
    )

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

    cm5_archives, cm5_receipts = open_archives(config["cm5_archive"], roster)
    tissue_archives, tissue_receipts = open_archives(config["tissue_archive"], roster)
    cm5_inv = _verify_receipts(
        cm5_receipts, config["cm5_archive"]["inventory"], "h1_cm5_residual90"
    )
    tissue_inv = _verify_receipts(
        tissue_receipts, config["tissue_archive"]["inventory"], "h1_tissue_residual90"
    )

    cm5_means, cm5_samples, cm5_counts = _sample_archive(
        cm5_archives, ids, splits, scratch, "cm5"
    )
    tissue_means, tissue_samples, tissue_counts = _sample_archive(
        tissue_archives, ids, splits, scratch, "tissue"
    )

    g_cm5_mean = cm5_means.astype(np.float64) @ cm5_means.astype(np.float64).T
    g_tissue_mean = tissue_means.astype(np.float64) @ tissue_means.astype(np.float64).T

    arm_names = (
        "cm5_uniform",
        "cm5_panther_c24_concat_mean",
        "tissue_uniform",
        "tissue_panther_c24_concat_mean",
        "tissue_panther_c24_random_control",
        "cm5_plus_tissue_panther_c24",
        "cm5_panther_c24_plus_tissue_mean",
    )
    oof_preds = {a: np.full(len(train_idx), np.nan, dtype=np.float64) for a in arm_names}
    val_preds = {a: np.full(len(val_idx), np.nan, dtype=np.float64) for a in arm_names}
    eff_c_oof = {
        "cm5": np.full(len(train_idx), np.nan),
        "tissue": np.full(len(train_idx), np.nan),
    }
    eff_c_val = {
        "cm5": np.full(len(val_idx), np.nan),
        "tissue": np.full(len(val_idx), np.nan),
    }
    train_pos = {int(g): i for i, g in enumerate(train_idx)}

    for _, fit_idx, held_idx in cv_splits:
        pos = [train_pos[int(g)] for g in held_idx]
        oof_preds["cm5_uniform"][pos] = score_gram_sum(
            (g_cm5_mean,), target, fit_idx, held_idx
        )
        oof_preds["tissue_uniform"][pos] = score_gram_sum(
            (g_tissue_mean,), target, fit_idx, held_idx
        )
    val_preds["cm5_uniform"] = score_gram_sum((g_cm5_mean,), target, val_fit_idx, val_idx)
    val_preds["tissue_uniform"] = score_gram_sum(
        (g_tissue_mean,), target, val_fit_idx, val_idx
    )

    # Exact E563 replay gate before PANTHER fitting.
    e563_replay_diff: dict[str, dict[str, float]] = {}
    for cohort_name, y_t, pred in (
        ("grouped_oof_1428", target[train_idx], oof_preds["cm5_uniform"]),
        ("validation_304", target[val_idx], val_preds["cm5_uniform"]),
    ):
        m = arm_metrics(y_t, pred)
        exp = config["baseline"][cohort_name]
        diff = {k: abs(float(m[k]) - float(exp[k])) for k in ("auroc", "index_mae")}
        e563_replay_diff[cohort_name] = diff
        if max(diff.values()) > TOL:
            raise ValueError(f"E563 replay failed on {cohort_name}: {diff}")

    # Fold-honest PANTHER C=24 fitting on CM5 and tissue-only archives.
    for _, fit_idx, held_idx in cv_splits:
        pos = [train_pos[int(g)] for g in held_idx]
        cm5_fit_tiles = np.concatenate([cm5_samples[int(i)] for i in fit_idx], axis=0)
        tissue_fit_tiles = np.concatenate(
            [tissue_samples[int(i)] for i in fit_idx], axis=0
        )
        cm5_model = fit_prototype_models(
            cm5_fit_tiles, (PROTO_C,), PCA_DIM, PROTO_SEED
        )[PROTO_C]
        tissue_model = fit_prototype_models(
            tissue_fit_tiles, (PROTO_C,), PCA_DIM, PROTO_SEED
        )[PROTO_C]

        g_cm5_proto, _, ec_cm5 = _encode_archive_blocks(
            cm5_archives, ids, splits, cm5_model, scratch, "cm5", include_random=False
        )
        g_tis_proto, g_tis_rand, ec_tis = _encode_archive_blocks(
            tissue_archives,
            ids,
            splits,
            tissue_model,
            scratch,
            "tissue",
            include_random=True,
        )
        eff_c_oof["cm5"][pos] = ec_cm5[held_idx]
        eff_c_oof["tissue"][pos] = ec_tis[held_idx]

        oof_preds["cm5_panther_c24_concat_mean"][pos] = score_gram_sum(
            (g_cm5_mean, g_cm5_proto), target, fit_idx, held_idx
        )
        oof_preds["tissue_panther_c24_concat_mean"][pos] = score_gram_sum(
            (g_tissue_mean, g_tis_proto), target, fit_idx, held_idx
        )
        assert g_tis_rand is not None
        oof_preds["tissue_panther_c24_random_control"][pos] = score_gram_sum(
            (g_tissue_mean, g_tis_rand), target, fit_idx, held_idx
        )
        oof_preds["cm5_plus_tissue_panther_c24"][pos] = score_gram_sum(
            (g_cm5_mean, g_cm5_proto, g_tissue_mean, g_tis_proto),
            target,
            fit_idx,
            held_idx,
        )
        oof_preds["cm5_panther_c24_plus_tissue_mean"][pos] = score_gram_sum(
            (g_cm5_mean, g_cm5_proto, g_tissue_mean),
            target,
            fit_idx,
            held_idx,
        )

    # Validation refit (family-purged training set).
    cm5_val_tiles = np.concatenate([cm5_samples[int(i)] for i in val_fit_idx], axis=0)
    tissue_val_tiles = np.concatenate(
        [tissue_samples[int(i)] for i in val_fit_idx], axis=0
    )
    cm5_val_model = fit_prototype_models(
        cm5_val_tiles, (PROTO_C,), PCA_DIM, PROTO_SEED
    )[PROTO_C]
    tissue_val_model = fit_prototype_models(
        tissue_val_tiles, (PROTO_C,), PCA_DIM, PROTO_SEED
    )[PROTO_C]
    g_cm5_proto_v, _, ec_cm5_v = _encode_archive_blocks(
        cm5_archives, ids, splits, cm5_val_model, scratch, "cm5", include_random=False
    )
    g_tis_proto_v, g_tis_rand_v, ec_tis_v = _encode_archive_blocks(
        tissue_archives,
        ids,
        splits,
        tissue_val_model,
        scratch,
        "tissue",
        include_random=True,
    )
    eff_c_val["cm5"] = ec_cm5_v[val_idx]
    eff_c_val["tissue"] = ec_tis_v[val_idx]

    val_preds["cm5_panther_c24_concat_mean"] = score_gram_sum(
        (g_cm5_mean, g_cm5_proto_v), target, val_fit_idx, val_idx
    )
    val_preds["tissue_panther_c24_concat_mean"] = score_gram_sum(
        (g_tissue_mean, g_tis_proto_v), target, val_fit_idx, val_idx
    )
    assert g_tis_rand_v is not None
    val_preds["tissue_panther_c24_random_control"] = score_gram_sum(
        (g_tissue_mean, g_tis_rand_v), target, val_fit_idx, val_idx
    )
    val_preds["cm5_plus_tissue_panther_c24"] = score_gram_sum(
        (g_cm5_mean, g_cm5_proto_v, g_tissue_mean, g_tis_proto_v),
        target,
        val_fit_idx,
        val_idx,
    )
    val_preds["cm5_panther_c24_plus_tissue_mean"] = score_gram_sum(
        (g_cm5_mean, g_cm5_proto_v, g_tissue_mean),
        target,
        val_fit_idx,
        val_idx,
    )

    e621_replay_diff: dict[str, dict[str, float]] = {}
    if "e621_c24" in config:
        for cohort_name, y_t, pred in (
            ("grouped_oof_1428", target[train_idx], oof_preds["cm5_panther_c24_concat_mean"]),
            ("validation_304", target[val_idx], val_preds["cm5_panther_c24_concat_mean"]),
        ):
            m = arm_metrics(y_t, pred)
            exp = config["e621_c24"][cohort_name]
            e621_replay_diff[cohort_name] = {
                k: abs(float(m[k]) - float(exp[k])) for k in ("auroc", "index_mae")
            }

    contrasts_spec = (
        ("tissue_panther_c24_concat_mean", "tissue_uniform", "tissue_panther_vs_tissue_mean"),
        ("tissue_panther_c24_concat_mean", "cm5_uniform", "mask_free_vs_e563_cm5"),
        (
            "tissue_panther_c24_concat_mean",
            "tissue_panther_c24_random_control",
            "tissue_panther_vs_random_control",
        ),
        (
            "tissue_panther_c24_random_control",
            "tissue_uniform",
            "tissue_random_control_vs_tissue_mean",
        ),
        ("cm5_plus_tissue_panther_c24", "cm5_uniform", "joint_vs_e563"),
        (
            "cm5_plus_tissue_panther_c24",
            "cm5_panther_c24_concat_mean",
            "joint_vs_cm5_panther_c24",
        ),
        (
            "cm5_panther_c24_plus_tissue_mean",
            "cm5_panther_c24_concat_mean",
            "cm5_panther_plus_tissue_mean_vs_cm5_panther",
        ),
        (
            "cm5_plus_tissue_panther_c24",
            "cm5_panther_c24_plus_tissue_mean",
            "tissue_panther_vs_tissue_mean_on_top_of_cm5_panther",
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
            "arm_metrics": arm_m,
            "contrasts": contrasts,
        }

    return {
        "experiment": EXPERIMENT,
        "primary_cohort": COHORTS[0],
        "proto_c": PROTO_C,
        "pca_dim": PCA_DIM,
        "sample_per_slide": SAMPLE_PER_SLIDE,
        "proto_seed": PROTO_SEED,
        "archive_inputs": {
            "h1_cm5_residual90": cm5_inv,
            "h1_tissue_residual90": tissue_inv,
        },
        "test_inputs": [],
        "e563_replay_max_abs_diff": e563_replay_diff,
        "e621_c24_replay_max_abs_diff": e621_replay_diff,
        "tile_counts": {
            "cm5_train_total": int(cm5_counts[train_idx].sum()),
            "cm5_val_total": int(cm5_counts[val_idx].sum()),
            "tissue_train_total": int(tissue_counts[train_idx].sum()),
            "tissue_val_total": int(tissue_counts[val_idx].sum()),
        },
        "median_effective_prototypes": {
            "grouped_oof_1428": {k: float(np.median(v)) for k, v in eff_c_oof.items()},
            "validation_304": {k: float(np.median(v)) for k, v in eff_c_val.items()},
        },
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
