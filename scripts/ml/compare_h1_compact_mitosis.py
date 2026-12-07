"""Compare H1 compact attention and FCOS density using nested development scores."""

import argparse
import json
from pathlib import Path

import numpy as np

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml import run_e492_nested_optimus_mitosis as e492
from scripts.ml.evaluate_e511_three_arm_endpoints import fixed_coverage_mask
from scripts.ml.fit_magnification_mask_screen import (
    directional_signs,
    stratified_record_draws,
)
from scripts.ml.fit_tiling_values_mask_pools import bootstrap_metrics, point_estimates


ARMS = {
    "mean": (),
    "mean_density": ("density",),
    "mean_compact": ("compact",),
    "mean_compact_density": ("compact", "density"),
}
CONTRASTS = (
    ("mean_density", "mean"),
    ("mean_compact", "mean"),
    ("mean_compact_density", "mean_compact"),
    ("mean_compact_density", "mean_density"),
)


def fit(data, inner_compact: np.ndarray, outer_compact: np.ndarray) -> dict:
    n = len(data.ids)
    if inner_compact.shape != (5, n) or outer_compact.shape != (n,):
        raise ValueError(
            "Expected five inner cross-fit score rows and one outer OOF vector"
        )
    if not np.isfinite(outer_compact).all():
        raise ValueError("All outer held scores must be finite")
    y = data.target.astype(float)
    density = np.log1p(data.density)
    x = data.features["l1_optimus_1"].astype(float)
    gram = x @ x.T
    predictions = {arm: np.full(n, np.nan) for arm in ARMS}
    for fold, train, held in e492.cross_validation(
        np.arange(n), data.folds, data.families, y
    ):
        compact_train = inner_compact[fold - 1]
        if not np.array_equal(np.flatnonzero(np.isfinite(compact_train)), train):
            raise ValueError(
                f"Inner compact scores do not match outer-fit rows for fold {fold}"
            )
        inner_mean = np.full(n, np.nan)
        for _, inner_fit, inner_held in e492.cross_validation(
            train, data.folds, data.families, y
        ):
            inner_mean[inner_held] = e492.base_scores(
                "l1_optimus_1", x, gram, y, inner_fit, inner_held
            )
        outer_mean = e492.base_scores("l1_optimus_1", x, gram, y, train, held)
        format_levels, year_levels = (
            np.unique(data.formats[train]),
            np.unique(data.years[train]),
        )
        train_x = e492.stacker_inputs(
            inner_mean[train],
            data.formats[train],
            data.years[train],
            format_levels,
            year_levels,
        )
        held_x = e492.stacker_inputs(
            outer_mean, data.formats[held], data.years[held], format_levels, year_levels
        )
        train_extra = {"compact": compact_train[train], "density": density[train]}
        held_extra = {"compact": outer_compact[held], "density": density[held]}
        for arm, features in ARMS.items():
            design = np.column_stack((train_x, *(train_extra[key] for key in features)))
            assessment = np.column_stack(
                (held_x, *(held_extra[key] for key in features))
            )
            coef, _, rank, _ = np.linalg.lstsq(design, y[train], rcond=None)
            if rank != design.shape[1]:
                raise ValueError(f"Degenerate {arm} stacker in fold {fold}")
            predictions[arm][held] = assessment @ coef
    if not all(np.isfinite(score).all() for score in predictions.values()):
        raise ValueError("An arm is missing outer held predictions")
    return predictions


def summarize(data, predictions: dict) -> dict:
    y = data.target
    draws = stratified_record_draws(y >= 0, data.families, e492.DRAWS, e492.SEED)
    points = {arm: point_estimates(y, score) for arm, score in predictions.items()}
    boot = {
        arm: bootstrap_metrics(y, score, draws) for arm, score in predictions.items()
    }
    coverage_misses = {
        arm: int(
            (fixed_coverage_mask(score, data.ids) & (y <= -0.30) & (score >= 0)).sum()
        )
        for arm, score in predictions.items()
    }
    contrasts = [
        e492.contrast_row(
            "prespecified",
            "difference",
            candidate,
            baseline,
            {candidate: 1, baseline: -1},
            points,
            boot,
            directional_signs(y, predictions[baseline], predictions[candidate]),
        )
        for candidate, baseline in CONTRASTS
    ]
    primary = contrasts[-1]
    return {
        "scope": "development_family_held",
        "slides": len(y),
        "metrics": points,
        "contrasts": contrasts,
        "strong_high_risk_misses_at_662": coverage_misses,
        "primary_gate_passed": bool(
            primary["delta_auroc"] >= 0.005
            and primary["delta_auroc_ci_low"] > 0
            and primary["delta_index_mae"] < 0
            and primary["strong_negative_index_introduced"] == 0
            and coverage_misses["mean_compact_density"]
            <= coverage_misses["mean_density"]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e492-config", required=True, type=Path)
    parser.add_argument("--compact-scores", required=True, type=Path)
    parser.add_argument("--compact-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or file_digest(args.compact_scores) != args.compact_sha256:
        parser.error("Use a new output and the verified compact score SHA-256.")
    data, lock = e492.load_inputs(json.loads(args.e492_config.read_bytes()))
    with np.load(args.compact_scores, allow_pickle=False) as scores:
        if (
            set(scores.files) != {"ids", "folds", "inner", "outer"}
            or len(scores.files) != 4
        ):
            parser.error("Expected the sealed ids, folds, inner and outer arrays.")
        if not np.array_equal(scores["ids"], data.ids) or not np.array_equal(
            scores["folds"], data.folds
        ):
            parser.error(
                "Compact scores differ from the E492 row order or fold assignment."
            )
        report = summarize(data, fit(data, scores["inner"], scores["outer"]))
    write_json(
        args.output,
        report
        | {"compact_sha256": args.compact_sha256, "e492_source_lock_sha256": lock},
    )


if __name__ == "__main__":
    main()
