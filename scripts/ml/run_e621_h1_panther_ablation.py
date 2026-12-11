"""E621: PANTHER prototype scaling (C=16,24,32,48), nested block-weighted ridge, component ablations, and random-assignment control.

Builds on E619's verified +0.00720 OOF AUROC gain (panther_c16_concat_mean vs E563)
on H-optimus-1 L1 CM5 residual90 bags (1,428 train / 304 val; test never opened):
1. Scales C in (16, 24, 32, 48) with fold-honest PCA(64) + diagonal GMM prototypes.
2. Tests nested inner-CV block-weighted dual ridge (tuning prototype-block weight
   w_proto and ridge alpha strictly inside each training fold).
3. Ablates components at C=16: mean + pi_c only, mean + pi_c + shift (E619), and
   mean + pi_c + shift + within-prototype SD (PANTHER 2nd moment).
4. Includes a matched random-responsibility control at C=16 (permuting tile rows of
   gamma within each slide, preserving pi_c and feature dimensionality) to rule out
   kernel/dimensionality artifacts.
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
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import _matrix, _staged_file, load_membership
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.fit_optimus_l1_benchmark import cross_validation, dual_predictions
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e563_h1_residual90_ridge import (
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
from scripts.ml.run_e619_h1_panther_pooling import (
    PCA_DIM,
    PROTO_SEED,
    SAMPLE_PER_SLIDE,
    PrototypeModel,
    fit_prototype_models,
    sample_slide_mean_and_tiles,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file
from scripts.ml.run_l2_cm5_soft_sign import purged_indices


EXPERIMENT = "E621"
WIDTH = WIDTHS["h_optimus_1"]
PROTO_COUNTS = (16, 24, 32, 48)
ABLATION_C = 16
PROTO_WEIGHTS = (0.25, 0.5, 1.0, 2.0, 4.0)
RIDGE_ALPHAS = np.array([0.1, 0.3, 1.0, 3.0, 10.0], dtype=np.float64)


def panther_blocks(
    matrix: np.ndarray,
    model: PrototypeModel,
    *,
    include_sd: bool = False,
    random_seed: int | None = None,
) -> dict[str, np.ndarray | float]:
    """Compute PANTHER prototype blocks (pi, shift, optional sd, optional random shift)."""
    x = matrix.astype(np.float64, copy=False)
    projected = model.pca.transform(matrix.astype(np.float32, copy=False))
    resp = model.gmm.predict_proba(projected).astype(np.float64, copy=False)  # (N, C)
    n = float(len(x))
    counts_c = resp.sum(axis=0)  # (C,)
    pi = counts_c / n
    denom = np.maximum(counts_c, 1e-8)[:, None]
    proto_means = (resp.T @ x) / denom  # (C, D)
    bag_mean = x.mean(axis=0)
    sqrt_pi = np.sqrt(np.maximum(pi, 0.0))[:, None]
    shift = (sqrt_pi * (proto_means - bag_mean[None, :])).ravel().astype(np.float32)
    eff_c = float(1.0 / np.square(pi).sum()) if pi.sum() > 0 else 0.0
    out: dict[str, np.ndarray | float] = {
        "pi": pi.astype(np.float32),
        "shift": shift,
        "eff_c": eff_c,
    }
    if include_sd:
        proto_sq = (resp.T @ np.square(x)) / denom
        proto_var = np.maximum(0.0, proto_sq - np.square(proto_means))
        out["sd"] = (sqrt_pi * np.sqrt(proto_var)).ravel().astype(np.float32)
    if random_seed is not None:
        rng = np.random.default_rng(random_seed)
        perm_resp = resp[rng.permutation(len(resp))]
        perm_means = (perm_resp.T @ x) / denom
        out["random_shift"] = (
            (sqrt_pi * (perm_means - bag_mean[None, :])).ravel().astype(np.float32)
        )
    return out


def block_gram_predictions(
    g_mean: np.ndarray,
    g_proto: np.ndarray,
    target: np.ndarray,
    fit_idx: np.ndarray,
    held_idx: np.ndarray,
    w_proto: float = 1.0,
    alpha: float = 1.0,
) -> np.ndarray:
    """Exact dual ridge predictions for Gram matrix ``g_mean + w_proto^2 * g_proto``."""
    gram = g_mean + (w_proto * w_proto) * g_proto
    scores, *_ = dual_predictions(
        gram, target, fit_idx, held_idx, np.array([alpha], dtype=np.float64)
    )
    return scores[:, 0]


def nested_block_tuned_predictions(
    g_mean: np.ndarray,
    g_proto: np.ndarray,
    target: np.ndarray,
    families: np.ndarray,
    folds: np.ndarray,
    fit_idx: np.ndarray,
    held_idx: np.ndarray,
    weights: tuple[float, ...] = PROTO_WEIGHTS,
    alphas: np.ndarray = RIDGE_ALPHAS,
) -> tuple[np.ndarray, dict[str, float]]:
    """Tune (w_proto, alpha) by inner family-grouped MSE CV strictly inside ``fit_idx``."""
    inner_rows = np.arange(len(fit_idx))
    inner_y = target[fit_idx]
    inner_fam = families[fit_idx]
    inner_folds = folds[fit_idx]
    # Build inner folds from the remaining outer fold IDs present in fit_idx.
    unique_folds = sorted({int(f) for f in inner_folds})
    inner_splits: list[tuple[np.ndarray, np.ndarray]] = []
    for f_id in unique_folds:
        held_local = np.flatnonzero(inner_folds == f_id)
        held_fams = set(inner_fam[held_local])
        fit_local = np.array(
            [i for i in inner_rows if inner_fam[i] not in held_fams], dtype=np.int64
        )
        if len(fit_local) > 0 and len(held_local) > 0:
            inner_splits.append((fit_local, held_local))

    gm_fit = g_mean[np.ix_(fit_idx, fit_idx)]
    gp_fit = g_proto[np.ix_(fit_idx, fit_idx)]

    best_mse = float("inf")
    best_w = 1.0
    best_alpha = 1.0
    for w in weights:
        gram_fit = gm_fit + (w * w) * gp_fit
        oof_preds = np.full((len(fit_idx), len(alphas)), np.nan, dtype=np.float64)
        for in_fit, in_held in inner_splits:
            preds, *_ = dual_predictions(gram_fit, inner_y, in_fit, in_held, alphas)
            oof_preds[in_held] = preds
        mses = np.mean(np.square(oof_preds - inner_y[:, None]), axis=0)
        idx = int(np.argmin(mses))
        if float(mses[idx]) < best_mse:
            best_mse = float(mses[idx])
            best_w = float(w)
            best_alpha = float(alphas[idx])

    preds = block_gram_predictions(
        g_mean, g_proto, target, fit_idx, held_idx, w_proto=best_w, alpha=best_alpha
    )
    return preds, {"w_proto": best_w, "alpha": best_alpha, "inner_cv_mse": best_mse}


def summarize_cohort(
    cohort: str,
    target: np.ndarray,
    families: np.ndarray,
    scores: dict[str, np.ndarray],
    expected_baseline: dict[str, float],
    eff_prototypes: dict[str, dict[str, float]],
    tuned_params: dict[str, list[dict[str, float]]],
) -> dict:
    """Compute arm metrics, E563 replay check, and paired contrasts vs uniform and C16."""
    metrics = {arm: arm_metrics(target, s) for arm, s in scores.items()}
    replay = {
        metric: abs(metrics["uniform"][metric] - expected_baseline[metric])
        for metric in ("auroc", "index_mae")
    }
    if not all(delta <= TOL for delta in replay.values()):
        raise ValueError(f"{cohort} uniform arm failed E563 replay: {replay}")
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    high_risk = target <= -STRONG
    contrasts = {}
    for arm, pred in scores.items():
        if arm == "uniform":
            continue
        base_miss = scores["uniform"] >= 0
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
    # Direct control contrast: morphological C=16 vs random-responsibility C=16.
    if "panther_c16_concat_mean" in scores and "panther_c16_random_control" in scores:
        contrasts["panther_c16_minus_random_control"] = paired_contrast(
            target,
            scores["panther_c16_concat_mean"],
            scores["panther_c16_random_control"],
            draws,
        )
    return {
        "cohort": cohort,
        "slides": len(target),
        "families": len(set(families)),
        "baseline_replay_absolute_differences": replay,
        "effective_prototypes": eff_prototypes,
        "tuned_hyperparams": tuned_params,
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

    # Pass 1: exact slide means + deterministic 64-tile subsample per slide.
    def _pass1(slide: str) -> tuple[np.ndarray, np.ndarray, int]:
        archive = archives[roster[slide]["split"]]
        info = archive.files[slide]
        with _staged_file(
            archive.uri, archive.directory, info["name"], info["bytes"], scratch
        ) as staged:
            return sample_slide_mean_and_tiles(staged, slide, WIDTH, SAMPLE_PER_SLIDE)

    means = np.empty((len(ids), WIDTH), dtype=np.float32)
    samples_by_slide: list[np.ndarray | None] = [None] * len(ids)
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for idx, (mean, sample, _) in enumerate(pool.map(_pass1, [str(s) for s in ids])):
            means[idx] = mean
            samples_by_slide[idx] = sample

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
            partition_models[part_name] = fit_prototype_models(
                fit_tiles, proto_counts=PROTO_COUNTS, pca_dim=PCA_DIM, seed=PROTO_SEED
            )
            print(f"Fitted prototype models for {part_name} ({len(fit_tiles)} tiles).", flush=True)
    samples_by_slide.clear()

    # Prepare disk-backed memmaps on /scratch so RAM stays < 2 GiB even for C=48.
    block_dir = scratch / "e621_blocks"
    block_dir.mkdir(parents=True, exist_ok=True)
    part_needed = {
        name: np.union1d(fit_idx, held_idx) for name, fit_idx, held_idx in partitions
    }
    part_pos = {
        name: {int(s_idx): pos for pos, s_idx in enumerate(needed)}
        for name, needed in part_needed.items()
    }
    slide_to_parts: list[list[str]] = [[] for _ in range(len(ids))]
    for name, needed in part_needed.items():
        for s_idx in needed:
            slide_to_parts[int(s_idx)].append(name)

    pi_store: dict[tuple[str, int], np.ndarray] = {}
    shift_maps: dict[tuple[str, int], np.memmap] = {}
    sd_maps: dict[str, np.memmap] = {}
    rand_maps: dict[str, np.memmap] = {}
    for name, needed in part_needed.items():
        n_part = len(needed)
        for c in PROTO_COUNTS:
            pi_store[(name, c)] = np.empty((n_part, c), dtype=np.float32)
            shift_maps[(name, c)] = np.memmap(
                block_dir / f"{name}_c{c}_shift.f32",
                dtype=np.float32,
                mode="w+",
                shape=(n_part, c * WIDTH),
            )
        sd_maps[name] = np.memmap(
            block_dir / f"{name}_c{ABLATION_C}_sd.f32",
            dtype=np.float32,
            mode="w+",
            shape=(n_part, ABLATION_C * WIDTH),
        )
        rand_maps[name] = np.memmap(
            block_dir / f"{name}_c{ABLATION_C}_rand.f32",
            dtype=np.float32,
            mode="w+",
            shape=(n_part, ABLATION_C * WIDTH),
        )

    eff_c_held = {
        (cohort, c): np.full(len(train if cohort == "grouped_oof_1428" else val), np.nan)
        for cohort in COHORTS
        for c in PROTO_COUNTS
    }
    train_pos = {int(g): pos for pos, g in enumerate(train)}
    val_pos = {int(g): pos for pos, g in enumerate(val)}
    held_sets = {name: {int(x) for x in held_idx} for name, _, held_idx in partitions}

    # Pass 2: stream each slide once and populate all partition blocks.
    def _pass2(idx: int) -> tuple[int, dict[tuple[str, int], dict[str, np.ndarray | float]]]:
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
                is_ablation = c == ABLATION_C
                rand_seed = (
                    int.from_bytes(
                        hashlib.sha256(f"{PROTO_SEED}:{part_name}:{slide}".encode()).digest()[:8],
                        "little",
                    )
                    if is_ablation
                    else None
                )
                out[(part_name, c)] = panther_blocks(
                    matrix, model, include_sd=is_ablation, random_seed=rand_seed
                )
        return idx, out

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for idx, blocks in pool.map(_pass2, range(len(ids))):
            for (part_name, c), b in blocks.items():
                pos = part_pos[part_name][idx]
                pi_store[(part_name, c)][pos] = b["pi"]  # type: ignore[assignment]
                shift_maps[(part_name, c)][pos] = b["shift"]  # type: ignore[assignment]
                if c == ABLATION_C:
                    sd_maps[part_name][pos] = b["sd"]  # type: ignore[assignment]
                    rand_maps[part_name][pos] = b["random_shift"]  # type: ignore[assignment]
                if idx in held_sets[part_name]:
                    if part_name == "val_purged":
                        eff_c_held[("validation_304", c)][val_pos[idx]] = float(b["eff_c"])
                    else:
                        eff_c_held[("grouped_oof_1428", c)][train_pos[idx]] = float(b["eff_c"])

    # Score every arm partition-by-partition using exact Gram matrices.
    arm_names = [
        "uniform",
        *(f"panther_c{c}_concat_mean" for c in PROTO_COUNTS),
        *(f"panther_c{c}_block_tuned" for c in PROTO_COUNTS),
        f"panther_c{ABLATION_C}_mean_plus_pi",
        f"panther_c{ABLATION_C}_mean_pi_shift_sd",
        f"panther_c{ABLATION_C}_mean_pi_shift_sd_tuned",
        f"panther_c{ABLATION_C}_random_control",
    ]
    arm_scores: dict[str, dict[str, np.ndarray]] = {
        "grouped_oof_1428": {
            arm: np.full(len(train), np.nan, dtype=np.float64) for arm in arm_names
        },
        "validation_304": {
            arm: np.full(len(val), np.nan, dtype=np.float64) for arm in arm_names
        },
    }
    arm_scores["grouped_oof_1428"]["uniform"] = uniform_cohorts["grouped_oof_1428"]
    arm_scores["validation_304"]["uniform"] = uniform_cohorts["validation_304"]
    tuned_log: dict[str, dict[str, list[dict[str, float]]]] = {
        cohort: {} for cohort in COHORTS
    }

    def _assign(cohort: str, arm: str, held_idx: np.ndarray, preds: np.ndarray) -> None:
        if cohort == "validation_304":
            arm_scores[cohort][arm] = preds
        else:
            for g_idx, pred in zip(held_idx, preds, strict=True):
                arm_scores[cohort][arm][train_pos[int(g_idx)]] = pred

    with threadpool_limits(limits=threads, user_api="blas"):
        for part_name, fit_idx, held_idx in partitions:
            cohort = "validation_304" if part_name == "val_purged" else "grouped_oof_1428"
            needed = part_needed[part_name]
            y_needed = target[needed]
            fam_needed = families[needed]
            fold_needed = folds[needed]
            fit_local = np.array([part_pos[part_name][int(i)] for i in fit_idx])
            held_local = np.array([part_pos[part_name][int(i)] for i in held_idx])

            x_mean = means[needed].astype(np.float64)
            g_mean = x_mean @ x_mean.T

            for c in PROTO_COUNTS:
                x_pi = pi_store[(part_name, c)].astype(np.float64)
                g_pi = x_pi @ x_pi.T
                x_shift = np.asarray(shift_maps[(part_name, c)], dtype=np.float64)
                g_shift = x_shift @ x_shift.T
                del x_shift
                g_proto = g_pi + g_shift

                # 1. Equal-weight concat_mean (E619 recipe).
                preds_eq = block_gram_predictions(
                    g_mean, g_proto, y_needed, fit_local, held_local, w_proto=1.0, alpha=1.0
                )
                _assign(cohort, f"panther_c{c}_concat_mean", held_idx, preds_eq)

                # 2. Nested inner-CV block-weighted ridge.
                preds_tuned, hp = nested_block_tuned_predictions(
                    g_mean, g_proto, y_needed, fam_needed, fold_needed, fit_local, held_local
                )
                arm_tuned = f"panther_c{c}_block_tuned"
                _assign(cohort, arm_tuned, held_idx, preds_tuned)
                tuned_log[cohort].setdefault(arm_tuned, []).append(hp)

                # 3. Component ablations & random control at C = 16.
                if c == ABLATION_C:
                    preds_pi = block_gram_predictions(
                        g_mean, g_pi, y_needed, fit_local, held_local, w_proto=1.0, alpha=1.0
                    )
                    _assign(cohort, f"panther_c{c}_mean_plus_pi", held_idx, preds_pi)

                    x_sd = np.asarray(sd_maps[part_name], dtype=np.float64)
                    g_sd = x_sd @ x_sd.T
                    del x_sd
                    g_proto_sd = g_proto + g_sd
                    preds_sd = block_gram_predictions(
                        g_mean, g_proto_sd, y_needed, fit_local, held_local, w_proto=1.0, alpha=1.0
                    )
                    _assign(cohort, f"panther_c{c}_mean_pi_shift_sd", held_idx, preds_sd)

                    preds_sd_tuned, hp_sd = nested_block_tuned_predictions(
                        g_mean,
                        g_proto_sd,
                        y_needed,
                        fam_needed,
                        fold_needed,
                        fit_local,
                        held_local,
                    )
                    arm_sd_tuned = f"panther_c{c}_mean_pi_shift_sd_tuned"
                    _assign(cohort, arm_sd_tuned, held_idx, preds_sd_tuned)
                    tuned_log[cohort].setdefault(arm_sd_tuned, []).append(hp_sd)

                    x_rand = np.asarray(rand_maps[part_name], dtype=np.float64)
                    g_rand = g_pi + (x_rand @ x_rand.T)
                    del x_rand
                    preds_rand = block_gram_predictions(
                        g_mean, g_rand, y_needed, fit_local, held_local, w_proto=1.0, alpha=1.0
                    )
                    _assign(cohort, f"panther_c{c}_random_control", held_idx, preds_rand)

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
            tuned_log[cohort],
        )

    return {
        "experiment": EXPERIMENT,
        "recipe": "fold-honest PANTHER scaling (C=16,24,32,48), nested block-weighted ridge, component ablations, random control",
        "proto_counts": list(PROTO_COUNTS),
        "proto_weights": list(PROTO_WEIGHTS),
        "ridge_alphas": [float(a) for a in RIDGE_ALPHAS],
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
