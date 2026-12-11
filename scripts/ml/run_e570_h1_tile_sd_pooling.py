"""Per-dimension tile standard deviation + squared-mean control on H1 residual90 bags (E570).

Streams the published H-optimus-1 L1 CM5 residual90 train (1,428 slides) and
validation (304 slides) bags in a single pass, computing per-slide ``mean`` and
population tile ``sd`` (``ddof=0``; slides with one kept tile receive zero SD
and are explicitly counted).

Replays the frozen E563 normalized alpha-1 ridge to <= 1e-10, then evaluates
nested-alpha normalized dual ridge (alpha in {1, 10, 100}, selected strictly by
inner family-grouped MAE inside each outer training partition):
* ``uniform_e563``: frozen E563 recipe (alpha = 1, replay witness),
* ``mean_nested``: slide mean with nested alpha in {1, 10, 100},
* ``mean_sd``: primary arm, fit-only block-standardized [mean, sd] (3,072-D),
* ``mean_sq_control``: equal-width E15 control, fit-only block-standardized
  [mean, (mean - fit_mean)^2] (3,072-D), with ``fit_mean`` recomputed strictly
  inside every inner and outer fit partition.

The test split is never opened and no slide identifier is emitted.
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
    BLOCK_ROWS,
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
    draw_digest,
    open_archives,
    paired_contrast,
    refuse_unpublished,
    score_cohorts,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file
from scripts.ml.run_l2_cm5_soft_sign import purged_indices


EXPERIMENT = "E570"
WIDTH = WIDTHS["h_optimus_1"]
ALPHAS = np.array([1.0, 10.0, 100.0], dtype=np.float64)


def pool_mean_and_sd(path: Path, width: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute exact per-slide mean and population SD (ddof=0) in one pass."""
    total = np.zeros(width, dtype=np.float64)
    total_sq = np.zeros(width, dtype=np.float64)
    count = 0
    with pq.ParquetFile(path) as source:
        check_embedding_schema(source.schema_arrow, width)
        for batch in source.iter_batches(
            batch_size=BLOCK_ROWS, columns=["embedding"], use_threads=False
        ):
            mat = _matrix(batch["embedding"], width).astype(np.float64, copy=False)
            total += mat.sum(axis=0)
            total_sq += np.square(mat).sum(axis=0)
            count += len(mat)
    if count == 0:
        raise ValueError("Empty embedding bag")
    mean = total / count
    if count == 1:
        sd = np.zeros(width, dtype=np.float64)
    else:
        var = np.maximum(total_sq / count - np.square(mean), 0.0)
        sd = np.sqrt(var)
    return mean.astype(np.float32), sd.astype(np.float32), count


def build_arm_blocks(
    arm: str,
    means: np.ndarray,
    sds: np.ndarray,
    fit_idx: np.ndarray,
    held_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """Build fit-only block-standardized design matrices for an E570 arm."""
    m_fit = np.asarray(means[fit_idx], dtype=np.float64)
    m_held = np.asarray(means[held_idx], dtype=np.float64)
    mu_m = m_fit.mean(axis=0)
    cm_fit = m_fit - mu_m
    cm_held = m_held - mu_m
    energy_m = float(np.mean(np.sum(cm_fit * cm_fit, axis=1)))
    if not np.isfinite(energy_m) or energy_m <= 0.0:
        raise ValueError("Degenerate mean block on fit partition")
    z_m_fit = cm_fit / np.sqrt(energy_m)
    z_m_held = cm_held / np.sqrt(energy_m)

    if arm == "mean_nested":
        return z_m_fit, z_m_held, (means.shape[1],)

    if arm == "mean_sd":
        b_fit = np.asarray(sds[fit_idx], dtype=np.float64)
        b_held = np.asarray(sds[held_idx], dtype=np.float64)
    elif arm == "mean_sq_control":
        b_fit = np.square(cm_fit)
        b_held = np.square(cm_held)
    else:
        raise ValueError(f"Unknown E570 arm: {arm}")

    mu_b = b_fit.mean(axis=0)
    cb_fit = b_fit - mu_b
    cb_held = b_held - mu_b
    energy_b = float(np.mean(np.sum(cb_fit * cb_fit, axis=1)))
    if not np.isfinite(energy_b) or energy_b <= 0.0:
        raise ValueError(f"Degenerate secondary block for {arm}")
    z_b_fit = cb_fit / np.sqrt(energy_b)
    z_b_held = cb_held / np.sqrt(energy_b)
    return (
        np.hstack([z_m_fit, z_b_fit]),
        np.hstack([z_m_held, z_b_held]),
        (means.shape[1], means.shape[1]),
    )


def solve_arm_for_alphas(
    arm: str,
    means: np.ndarray,
    sds: np.ndarray,
    target: np.ndarray,
    fit_idx: np.ndarray,
    held_idx: np.ndarray,
    alphas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, tuple[int, ...]]:
    """Solve normalized dual ridge on fit-only standardized E570 arm blocks."""
    z_fit, z_held, widths = build_arm_blocks(arm, means, sds, fit_idx, held_idx)
    combined = np.vstack([z_fit, z_held])
    gram = combined @ combined.T
    n_fit = len(fit_idx)
    y_all = np.concatenate([target[fit_idx], np.zeros(len(held_idx), dtype=np.float64)])
    preds, coeffs, _, variance = dual_predictions(
        gram, y_all, np.arange(n_fit), np.arange(n_fit, len(combined)), alphas
    )
    return preds, coeffs, float(variance), z_fit, widths


def nested_arm_predict(
    arm: str,
    means: np.ndarray,
    sds: np.ndarray,
    target: np.ndarray,
    families: np.ndarray,
    folds: np.ndarray,
    fit_idx: np.ndarray,
    held_idx: np.ndarray,
    alphas: np.ndarray = ALPHAS,
) -> tuple[np.ndarray, dict]:
    """Select alpha by inner family-grouped MAE inside ``fit_idx``, then refit."""
    inner_splits = cross_validation(fit_idx, folds, families, target)
    local_map = {int(g): i for i, g in enumerate(fit_idx)}
    oof_inner = np.full((len(fit_idx), len(alphas)), np.nan, dtype=np.float64)
    for _, in_fit, in_held in inner_splits:
        preds, _, _, _, _ = solve_arm_for_alphas(
            arm, means, sds, target, in_fit, in_held, alphas
        )
        local_pos = np.array([local_map[int(g)] for g in in_held], dtype=np.int64)
        oof_inner[local_pos] = preds
    if not np.isfinite(oof_inner).all():
        raise ValueError("Incomplete inner CV predictions")
    maes = np.mean(np.abs(oof_inner - target[fit_idx][:, None]), axis=0)
    best_i = int(np.argmin(maes))
    best_alpha = float(alphas[best_i])

    held_preds, coeffs, variance, z_fit, widths = solve_arm_for_alphas(
        arm,
        means,
        sds,
        target,
        fit_idx,
        held_idx,
        np.array([best_alpha], dtype=np.float64),
    )
    w_primal = (z_fit.T @ coeffs[:, 0]) / variance
    block_norms: list[float] = []
    offset = 0
    for d in widths:
        block_norms.append(float(np.linalg.norm(w_primal[offset : offset + d])))
        offset += d
    return held_preds[:, 0], {
        "selected_alpha": best_alpha,
        "inner_cv_mae": float(maes[best_i]),
        "block_weight_l2_norms": block_norms,
    }


def summarize_cohort(
    cohort: str,
    target: np.ndarray,
    families: np.ndarray,
    scores: dict[str, np.ndarray],
    expected_baseline: dict[str, float],
    expected_draw_sha: str,
    selection_ledger: dict[str, list[dict]],
) -> dict:
    metrics = {arm: arm_metrics(target, s) for arm, s in scores.items()}
    replay = {
        m: abs(metrics["uniform_e563"][m] - expected_baseline[m])
        for m in ("auroc", "index_mae")
    }
    if not all(delta <= TOL for delta in replay.values()):
        raise ValueError(f"{cohort} uniform_e563 failed E563 replay: {replay}")
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    if draw_digest(draws) != expected_draw_sha:
        raise ValueError(f"{cohort} bootstrap draws differ from E563")
    high_risk = target <= -STRONG

    def _contrast(cand: str, base: str) -> dict:
        base_miss = scores[base] >= 0
        cand_miss = scores[cand] >= 0
        return paired_contrast(target, scores[cand], scores[base], draws) | {
            "strong_high_risk_misses_corrected": int(
                (high_risk & base_miss & ~cand_miss).sum()
            ),
            "strong_high_risk_misses_introduced": int(
                (high_risk & ~base_miss & cand_miss).sum()
            ),
        }

    contrasts = {
        f"{arm}_minus_uniform_e563": _contrast(arm, "uniform_e563")
        for arm in ("mean_nested", "mean_sd", "mean_sq_control")
    }
    contrasts["mean_sd_minus_mean_nested"] = _contrast("mean_sd", "mean_nested")
    contrasts["mean_sq_control_minus_mean_nested"] = _contrast(
        "mean_sq_control", "mean_nested"
    )
    contrasts["mean_sd_minus_mean_sq_control"] = _contrast("mean_sd", "mean_sq_control")

    return {
        "cohort": cohort,
        "slides": len(target),
        "families": len(set(families)),
        "baseline_replay_absolute_differences": replay,
        "alpha_selection": selection_ledger,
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
                raise ValueError(
                    f"{scope} archive {field} differs from pinned E563 receipt"
                )

    def _pool_one(slide: str) -> tuple[np.ndarray, np.ndarray, int]:
        archive = archives[roster[slide]["split"]]
        info = archive.files[slide]
        with _staged_file(
            archive.uri, archive.directory, info["name"], info["bytes"], scratch
        ) as staged:
            return pool_mean_and_sd(staged, WIDTH)

    means = np.empty((len(ids), WIDTH), dtype=np.float32)
    sds = np.empty((len(ids), WIDTH), dtype=np.float32)
    counts = np.empty(len(ids), dtype=np.int64)
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for idx, (m, sd, cnt) in enumerate(pool.map(_pool_one, [str(s) for s in ids])):
            means[idx] = m
            sds[idx] = sd
            counts[idx] = cnt

    if int(counts.sum()) != config["witness"]["residual90_tiles"]:
        raise ValueError("Total residual90 tile count differs from E563 witness")

    arm_names = ("mean_nested", "mean_sd", "mean_sq_control")
    with threadpool_limits(limits=threads, user_api="blas"):
        e563_scores = score_cohorts(means, target, families, folds, train, val)
        oof_scores: dict[str, np.ndarray] = {
            "uniform_e563": e563_scores["grouped_oof_1428"]
        }
        val_scores: dict[str, np.ndarray] = {
            "uniform_e563": e563_scores["validation_304"]
        }
        oof_ledger: dict[str, list[dict]] = {}
        val_ledger: dict[str, list[dict]] = {}

        outer_splits = cross_validation(train, folds, families, target)
        val_fit = purged_indices(families, train, val)

        for arm_name in arm_names:
            oof_pred = np.full(len(train), np.nan, dtype=np.float64)
            rows: list[dict] = []
            for fold_id, fit_idx, held_idx in outer_splits:
                preds, info = nested_arm_predict(
                    arm_name, means, sds, target, families, folds, fit_idx, held_idx
                )
                oof_pred[np.searchsorted(train, held_idx)] = preds
                rows.append({"fold": int(fold_id), **info})
            if not np.isfinite(oof_pred).all():
                raise ValueError(f"Incomplete OOF predictions for {arm_name}")
            oof_scores[arm_name] = oof_pred
            oof_ledger[arm_name] = rows

            v_preds, v_info = nested_arm_predict(
                arm_name, means, sds, target, families, folds, val_fit, val
            )
            val_scores[arm_name] = v_preds
            val_ledger[arm_name] = [{"scope": "validation_304", **v_info}]

    return {
        "experiment": EXPERIMENT,
        "recipe": (
            "Single-pass per-dimension mean and population SD (ddof=0) on H-optimus-1 L1 CM5 "
            "residual90 bags; fit-only block-energy standardization for [mean, sd] and equal-width "
            f"[mean, (mean - fit_mean)^2] control; nested alpha in {ALPHAS.tolist()} by inner MAE"
        ),
        "baseline_arm": "uniform_e563",
        "primary_cohort": "grouped_oof_1428",
        "archive_inputs": receipts,
        "tile_summary": {
            "total_tiles": int(counts.sum()),
            "train_single_tile_slides": int((counts[train] == 1).sum()),
            "val_single_tile_slides": int((counts[val] == 1).sum()),
        },
        "test_inputs": [],
        "paired_family_bootstrap_draws": DRAWS,
        "paired_family_bootstrap_seed": SEED,
        "cohorts": {
            "grouped_oof_1428": summarize_cohort(
                "grouped_oof_1428",
                target[train],
                families[train],
                oof_scores,
                config["witness"]["cohorts"]["grouped_oof_1428"]["arm_metrics"][
                    "h1_residual90"
                ],
                config["witness"]["cohorts"]["grouped_oof_1428"][
                    "bootstrap_draw_sha256"
                ],
                oof_ledger,
            ),
            "validation_304": summarize_cohort(
                "validation_304",
                target[val],
                families[val],
                val_scores,
                config["witness"]["cohorts"]["validation_304"]["arm_metrics"][
                    "h1_residual90"
                ],
                config["witness"]["cohorts"]["validation_304"]["bootstrap_draw_sha256"],
                val_ledger,
            ),
        },
        "elapsed_seconds": perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    os.umask(0o077)
    result = run(json.loads(args.config.read_bytes()), args.scratch, args.threads)
    print(json.dumps(result, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
