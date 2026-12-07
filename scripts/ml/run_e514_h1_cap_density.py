"""Fit the H-optimus-1 tile cap by mitotic density comparison on training OOF."""

import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import assemble_e492_train_inputs as binding
from scripts.ml import run_e492_nested_optimus_mitosis as e492
from scripts.ml import run_h1_l1_cap_ridge as cap
from scripts.ml.e147_cluster_feature_contract import canonical_sha, sealed
from scripts.ml.evaluate_e511_three_arm_endpoints import (
    answer_summary,
    fixed_coverage_mask,
)
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.fit_tiling_values_mask_pools import bootstrap_metrics, point_estimates
from scripts.ml.run_e512_protected_density import E492_FIT_SHA, directional_misses
from scripts.ml.run_e513_adaptive_tile_cap import load_cap_reference, load_training


CAP_BASE = "h1_1000"
CAP_DENSITY = "h1_1000_density"
FULL_BASE = "h1_3000"
FULL_DENSITY = "h1_3000_density"
ARMS = (CAP_BASE, CAP_DENSITY, FULL_BASE, FULL_DENSITY)
CONTRASTS = (
    (CAP_DENSITY, CAP_BASE),
    (FULL_DENSITY, FULL_BASE),
    (CAP_DENSITY, FULL_DENSITY),
    (CAP_BASE, FULL_BASE),
    (CAP_DENSITY, FULL_BASE),
)
PARITY_ATOL = 1e-10
AUROC_GAIN = 0.005
AUROC_LOSS = 0.003
MAE_LOSS = 0.001


def acquisition_inputs(mapping, ids, families):
    eligible = set(ids)
    formats = {}
    with mapping.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "train":
                continue
            path = Path(row["path"])
            if path.stem not in eligible:
                continue
            suffix = path.suffix.casefold()
            if path.stem in formats or path.parent != binding.FORMAT_ROOTS.get(suffix):
                raise ValueError("An original training format or path changed")
            formats[path.stem] = suffix[1:]
    if formats.keys() != eligible:
        raise ValueError("An original training acquisition row is missing")
    return (
        np.array([formats[slide] for slide in ids], dtype="<U4"),
        np.array([int(family.partition("/")[0]) for family in families], dtype="<i8"),
    )


def read_reference(directory, lock_sha):
    manifest = json.loads(
        sealed(directory / "manifest.json", E492_FIT_SHA).read_bytes()
    )
    receipt_sha = manifest["inputs_manifest_sha256"]
    receipt = json.loads(
        sealed(directory / "training-input-receipt.json", receipt_sha).read_bytes()
    )
    if (
        manifest["experiment"] != "E492"
        or manifest["scope"] != "train_oof"
        or manifest["train_rows"] != e492.TRAIN_ROWS
        or manifest["archive_inputs"] != []
        or manifest["test_inputs"] != []
        or receipt["scope"] != "train_only"
        or receipt["source_lock_sha256"] != lock_sha
    ):
        raise ValueError("The reference must be the exact E492 training-only fit")
    member = "predictions.private.npz"
    predictions_sha = manifest["artifacts"][member]
    with np.load(
        sealed(directory / member, predictions_sha), allow_pickle=False
    ) as archive:
        names = ("ids", "folds", e492.OPTIMUS, e492.OPTIMUS + "_mitosis")
        reference = {name: archive[name] for name in names}
    return (
        receipt,
        reference,
        {
            "e492_fit_sha256": E492_FIT_SHA,
            "e492_train_source_lock_sha256": lock_sha,
            "e492_training_receipt_sha256": receipt_sha,
            "e492_predictions_sha256": predictions_sha,
        },
    )


def verify_training(receipt, lock, reference, ids, families, arrays):
    if (
        not np.array_equal(reference["ids"], ids)
        or not np.array_equal(reference["folds"], arrays["folds"])
        or canonical_sha(ids.tolist()) != receipt["canonical_training_order_sha256"]
        or canonical_sha(families.tolist()) != lock["canonical_family_order_sha256"]
    ):
        raise ValueError("The training rows, folds or family order differ from E492")
    for field, values in arrays.items():
        pinned = receipt["arrays"][field]
        if (
            list(values.shape) != pinned["shape"]
            or values.dtype.str != pinned["dtype"]
            or binding.array_digest(values) != pinned["sha256"]
        ):
            raise ValueError(f"The training array differs from E492: {field}")


def fit_pair(features, y, families, folds, formats, years, density):
    features = features.astype(float)
    gram = features @ features.T
    logged = np.log1p(density.astype(float))
    out = np.full((2, len(y)), np.nan)

    def base(fit, held):
        return e492.base_scores("l1_optimus_1", features, gram, y, fit, held)

    for fold, fit, held in e492.cross_validation(np.arange(len(y)), folds, families, y):
        inner = e492.cross_validation(fit, folds, families, y)
        if not np.array_equal(np.sort(np.concatenate([h for _, _, h in inner])), fit):
            raise ValueError("Inner assessments must cover the outer fit rows")
        format_levels, year_levels = np.unique(formats[fit]), np.unique(years[fit])
        inner_scores = np.full(len(y), np.nan)
        for _, inner_fit, inner_held in inner:
            inner_scores[inner_held] = base(inner_fit, inner_held)
        train_x = e492.stacker_inputs(
            inner_scores[fit], formats[fit], years[fit], format_levels, year_levels
        )
        held_x = e492.stacker_inputs(
            base(fit, held), formats[held], years[held], format_levels, year_levels
        )
        for index, (train, test) in enumerate(
            (
                (train_x, held_x),
                (
                    np.column_stack((train_x, logged[fit])),
                    np.column_stack((held_x, logged[held])),
                ),
            )
        ):
            weights, _, rank, _ = np.linalg.lstsq(train, y[fit], rcond=None)
            if rank != train.shape[1]:
                raise ValueError(f"Degenerate stacker design in outer fold {fold}")
            out[index, held] = test @ weights
    if not np.isfinite(out).all():
        raise ValueError("An arm did not score every original held row")
    return out


def verify_predictions(predictions, reference):
    differences = {}
    for arm, source in (
        (FULL_BASE, e492.OPTIMUS),
        (FULL_DENSITY, e492.OPTIMUS + "_mitosis"),
    ):
        old, new = reference[source], predictions[arm]
        if (
            old.shape != new.shape
            or not np.isfinite(old).all()
            or not np.allclose(old, new, rtol=0, atol=PARITY_ATOL)
            or not np.array_equal(old >= 0, new >= 0)
        ):
            raise ValueError(f"The 3,000-tile replay differs rowwise from E492: {arm}")
        differences[arm] = float(np.max(np.abs(old - new)))
    return {"absolute_tolerance": PARITY_ATOL, "max_absolute_difference": differences}


def compare(ids, target, families, scores, counts, *, draws_count=e492.DRAWS):
    draws = stratified_record_draws(target >= 0, families, draws_count, e492.SEED)
    points = {arm: point_estimates(target, score) for arm, score in scores.items()}
    boot = {
        arm: bootstrap_metrics(target, score, draws) for arm, score in scores.items()
    }
    keeps = {arm: fixed_coverage_mask(score, ids) for arm, score in scores.items()}
    answers = {
        arm: answer_summary(target, score, keeps[arm]) for arm, score in scores.items()
    }
    misses = {
        arm: keeps[arm] & (target <= -0.30) & (score >= 0)
        for arm, score in scores.items()
    }
    contrasts = {}
    for candidate, baseline in CONTRASTS:
        contrasts[f"{candidate}_vs_{baseline}"] = e492.contrast_row(
            "prespecified",
            "difference",
            candidate,
            baseline,
            {candidate: 1, baseline: -1},
            points,
            boot,
            None,
        ) | {
            "zero_cutoff": directional_misses(
                target, scores[baseline], scores[candidate], draws
            ),
            "matched_coverage": {
                "introduced_strong_high_risk_misses": int(
                    (misses[candidate] & ~misses[baseline]).sum()
                ),
                "corrected_strong_high_risk_misses": int(
                    (misses[baseline] & ~misses[candidate]).sum()
                ),
                "common_answered": int((keeps[candidate] & keeps[baseline]).sum()),
            },
        }
    interaction = e492.contrast_row(
        "prespecified",
        "density_by_tile_cap_interaction",
        CAP_DENSITY,
        FULL_DENSITY,
        {CAP_DENSITY: 1, CAP_BASE: -1, FULL_DENSITY: -1, FULL_BASE: 1},
        points,
        boot,
        None,
    )
    cap_tiles = int(np.minimum(counts, cap.CAP).sum())
    full_tiles = int(counts.sum())
    increment = contrasts[f"{CAP_DENSITY}_vs_{CAP_BASE}"]
    retention = contrasts[f"{CAP_DENSITY}_vs_{FULL_DENSITY}"]
    incremental_gates = {
        "auroc_gain_and_positive_ci": increment["delta_auroc"] >= AUROC_GAIN
        and increment["delta_auroc_ci_low"] > 0,
        "lower_mae": increment["delta_index_mae"] < 0,
    }
    retention_gates = {
        "auroc_ci_above_loss_margin": retention["delta_auroc_ci_low"] > -AUROC_LOSS,
        "mae_ci_below_loss_margin": retention["delta_index_mae_ci_high"] < MAE_LOSS,
        "half_or_fewer_tiles": cap_tiles / full_tiles <= 0.5,
    }
    for baseline, gates in (
        (CAP_BASE, incremental_gates),
        (FULL_DENSITY, retention_gates),
    ):
        directional = contrasts[f"{CAP_DENSITY}_vs_{baseline}"]["zero_cutoff"]
        gates.update(
            no_introduced_strong_high_risk_misses=directional["strong_high_risk"][
                "introduced"
            ]
            == 0,
            matched_coverage_no_more_strong_high_risk_misses=answers[CAP_DENSITY][
                "missed_strong_high_risk"
            ]
            <= answers[baseline]["missed_strong_high_risk"],
            matched_coverage_no_lower_agreement=answers[CAP_DENSITY]["agreement"]
            >= answers[baseline]["agreement"],
        )
    stable_gain = interaction["delta_auroc_ci_low"] > -AUROC_LOSS
    return {
        "arm_metrics": points,
        "contrasts": contrasts,
        "density_by_tile_cap_interaction": interaction,
        "matched_coverage": answers,
        "tile_budget": {
            "cap_1000_tiles": cap_tiles,
            "cap_3000_tiles": full_tiles,
            "cap_1000_fraction": cap_tiles / full_tiles,
            "bags_affected": int((counts > cap.CAP).sum()),
        },
        "incremental_gates": incremental_gates,
        "retention_gates": retention_gates,
        "interaction_auroc_ci_above_attenuation_margin": stable_gain,
        "passes_promotion": stable_gain
        and all(retention_gates.values())
        and all(incremental_gates.values()),
    }


def run(config, output, scratch):
    lock = binding.load_lock(Path(config["source_lock"]))
    receipt, reference, provenance = read_reference(
        Path(config["e492_fit"]), binding.LOCK_SHA
    )
    expected = load_cap_reference()
    slides, folds, families, target, capped, full, counts = load_training(
        config, scratch, expected
    )
    ids = np.asarray(slides)
    formats, years = acquisition_inputs(
        Path(config["data_mapping"]["path"]), ids, families
    )
    density = binding.detector(ids, lock, local_summary=None)
    verify_training(
        receipt,
        lock,
        reference,
        ids,
        families,
        {
            "folds": folds.astype("<i8", copy=False),
            "target": target.astype("<f8", copy=False),
            "format": formats,
            "years": years,
            "density": density,
            "l1_optimus_1": full,
        },
    )
    with threadpool_limits(limits=4, user_api="blas"):
        full_scores = fit_pair(full, target, families, folds, formats, years, density)
        scores = dict(zip((FULL_BASE, FULL_DENSITY), full_scores, strict=True))
        parity = verify_predictions(scores, reference)
        cap_scores = fit_pair(capped, target, families, folds, formats, years, density)
        scores.update(zip((CAP_BASE, CAP_DENSITY), cap_scores, strict=True))
        metrics = compare(ids, target, families, scores, counts)
    report = {
        "experiment": "E514",
        "scope": "original_training_grouped_oof",
        "training_slides": len(ids),
        "normalized_families": len(set(families)),
        "archive_inputs": [],
        "test_inputs": [],
        "paired_family_bootstrap_draws": e492.DRAWS,
        "paired_family_bootstrap_seed": e492.SEED,
        "cap_sampling_seed": cap.SAMPLE_SEED,
        "training_archive_inventory_sha256": cap.TRAIN_INVENTORY_SHA256,
        "input_provenance": provenance,
        "e492_rowwise_parity": parity,
    } | metrics
    encoded = json.dumps(report, allow_nan=False, sort_keys=True)
    with TemporaryDirectory(prefix=".e514-", dir=output.parent) as temp:
        staged = Path(temp) / "aggregate.json"
        staged.write_text(encoded + "\n", encoding="utf-8")
        os.link(staged, output)
    print(encoded)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "output", "scratch"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if os.path.lexists(args.output) or not args.output.parent.is_dir():
        parser.error("Use a new aggregate file under an existing output directory")
    run(json.loads(args.config.read_bytes()), args.output, args.scratch)


if __name__ == "__main__":
    main()
