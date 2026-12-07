"""Compare frozen stain-only and combined perturbations on one E521 head."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from scripts.ml import run_e521_l2_dropout_expectation as e521
from scripts.ml import run_e522_l2_capacity_matched_ridge as e522
from scripts.ml.e147_cluster_feature_contract import sealed


PRIMARY = "stain"
REFERENCE = "stain-rotation"
CONTROL = "rotation"
CLEAN = "clean"
VIEWS = (CLEAN, REFERENCE, PRIMARY, CONTROL)
MIN_DRIFT_REDUCTION = 0.20
RECIPE = "he-od-residual-0.90-1.10-cardinal-v1"
RECIPE_SEED = 42
SELECTION_SHA = "8bc61bbd05280e19cddf4fbf375996bfdbad235ae34583aaad5f6ee148671d8a"
ENCODER_REVISION = "3158645804b69e3f3bc4439d4116edddf0840a72"
PRODUCER_COMMIT = "1b97b83d50456693f17fbf032109c9967187ed63"
RECIPE_FILE = "preprocessing/tile_augmentation.py"
RECIPE_SHA = "15452f11dbe89ecf8f922e3bfcca20da46e0da13be4a859d5b83ec943447338b"
EXTRA_BINDS = {
    "e84_coverage": e521.E84_SHA,
    PRIMARY: "b564465feaead7c3138e7848d40f3866c2e7f1a305f6ef7a74947ba1871b1854",
    CONTROL: "9c4873f53d03b8790e3f0febeaf19ac955bd28d1c46dab052f41a90093ef9855",
}


def verify_view_metadata(coverage, inputs):
    """Bind the added pools and the original producer registrations for all views."""
    bundle = e521.json_member(inputs, "pool_manifest")
    fit = e521.json_member(inputs, "fit_manifest")
    augmented = e521.json_member(inputs, "augmented_manifest")
    if (
        coverage["stage"] != "e84_local_augmentation_card_coverage"
        or coverage["status"] != "ready"
        or coverage["reference_roster_sha256"] != e521.ROSTER_SHA
        or coverage["training_selection_manifest_digest"] != SELECTION_SHA
        or coverage["verified_frozen_coordinate_slides"] != e521.TRAIN
        or coverage["training_manifest_tile_rows"] != e521.TRAIN_TILES
    ):
        raise ValueError("E84 selection and frozen training scope differ")
    expected_metadata = {
        "encoder_revision": ENCODER_REVISION,
        "manifest_digest": SELECTION_SHA,
        "recipe": RECIPE,
        "seed": RECIPE_SEED,
        "split": "train",
    }
    registrations = coverage["views"]
    runtime = registrations[REFERENCE]["production_runtime"]
    if (
        not runtime["runtime_id"].endswith(f"@git:{PRODUCER_COMMIT}")
        or runtime["precision"] != "fp32"
        or runtime["normalization"] != "imagenet-rgb-fp32-v1"
    ):
        raise ValueError("Unexpected shared augmentation producer")
    view_specs = {}
    for view, expected_sha in (
        (REFERENCE, e521.E87_COMBINED_SHA),
        (PRIMARY, EXTRA_BINDS[PRIMARY]),
        (CONTROL, EXTRA_BINDS[CONTROL]),
    ):
        card = registrations[view]
        pool = augmented["views"][view]
        if (
            card["metadata"] != expected_metadata | {"kind": view}
            or card["production_runtime"] != runtime
            or not card["ready"]
            or card["verified_bags"] != e521.TRAIN
            or card["verified_tile_rows"] != e521.TRAIN_TILES
            or pool["slides"] != e521.TRAIN
            or pool["tiles"] != e521.TRAIN_TILES
            or not pool["all_parquet_content_hashes_verified"]
            or pool["sha256"] != expected_sha
            or bundle["files"][f"augmentations/{view}.npz"] != expected_sha
            or fit["inputs"]["augmented_sha256"][view] != expected_sha
        ):
            raise ValueError("Published augmentation registration or checksum differs")
        view_specs[view] = card["metadata"]
    return view_specs


def view_draws(spec, slide_id):
    """Replay the draw order from the byte-pinned producer's TileView.parameters."""
    digest = sha256(f"{spec['recipe']}\0{spec['seed']}\0{slide_id}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:16], "little"))
    stain = rng.uniform(0.90, 1.10, size=2)
    if spec["split"] != "train":
        raise ValueError("Expected the production training-view draw")
    turns = int(rng.integers(1, 4))
    return (
        stain if spec["kind"] in (PRIMARY, REFERENCE) else None,
        turns if spec["kind"] in (CONTROL, REFERENCE) else 0,
    )


def verify_draws(view_specs, ids):
    for slide_id in ids:
        stain, _ = view_draws(view_specs[PRIMARY], slide_id)
        _, rotation = view_draws(view_specs[CONTROL], slide_id)
        combined_stain, combined_rotation = view_draws(view_specs[REFERENCE], slide_id)
        if (
            stain is None
            or combined_stain is None
            or not np.array_equal(stain, combined_stain)
            or rotation not in (1, 2, 3)
            or rotation != combined_rotation
        ):
            raise ValueError("Stain and cardinal draws differ between released views")
    return {
        "identical_stain_draws": len(ids),
        "identical_rotation_draws": len(ids),
        "recipe": RECIPE,
        "seed": RECIPE_SEED,
        "producer_commit": PRODUCER_COMMIT,
        "producer_recipe_sha256": RECIPE_SHA,
        "combined_operation_order": ["stain_adjustment", "cardinal_rotation"],
    }


def read_added_views(inputs, extras, ids):
    with np.load(inputs["combined"], allow_pickle=False) as archive:
        reference_ids, reference_counts = archive["slide_ids"], archive["counts"]
    index = {slide: row for row, slide in enumerate(reference_ids)}
    order = np.array([index[slide] for slide in ids])
    arrays = {}
    for view in (PRIMARY, CONTROL):
        stems, features, counts = e521.read_pool_members(
            extras[view], e521.COMBINED_MEMBERS, clean=False
        )
        if (
            stems.dtype.kind != "U"
            or not np.array_equal(stems, reference_ids)
            or counts.dtype.kind not in "iu"
            or not np.array_equal(counts, reference_counts)
            or features.dtype != np.float32
            or features.shape != (len(ids), e521.WIDTH)
            or not np.isfinite(features).all()
        ):
            raise ValueError(
                "Added pooled view differs from the verified training inventory"
            )
        arrays[view] = features[order].astype(np.float64)
    return arrays


def replay_fixed_head(partitions, target, arrays):
    scores = {view: np.full(len(target), np.nan) for view in VIEWS}
    for _, fit, held in partitions:
        gram, rhs = e521.objective_system(
            (arrays[CLEAN][fit],), target[fit], e522.REFERENCE_DROPOUT
        )
        parameters = cho_solve(cho_factor(gram, check_finite=False), rhs)
        for view in VIEWS:
            scores[view][held] = arrays[view][held] @ parameters[:-1] + parameters[-1]
    if not all(np.isfinite(values).all() for values in scores.values()):
        raise ValueError("Frozen head did not score every held training slide")
    return scores


def score_summary(ids, target, score):
    label = target >= 0
    correct = (score >= 0) == label
    keep = e521.fixed_coverage_mask(score, ids)
    centered = score - score.mean()
    slope = float(centered @ (target - target.mean()) / (centered @ centered))
    return e521.point_estimates(target, score) | {
        "spearman": float(spearmanr(score, target).statistic),
        "mean_prediction_minus_index": float((score - target).mean()),
        "observed_index_on_score_slope": slope,
        "observed_index_on_score_intercept": float(
            target.mean() - slope * score.mean()
        ),
        "zero_cutoff_correct_answers": int(correct.sum()),
        "fixed_coverage_answers": int(keep.sum()),
        "coverage_662_correct_answers": int((keep & correct).sum()),
    }


def evaluate(ids, families, target, scores):
    draws = e521.stratified_record_draws(target >= 0, families, e521.DRAWS, e521.SEED)
    anchor = scores[CLEAN]
    drift = {view: np.abs(values - anchor) for view, values in scores.items()}
    delta = drift[PRIMARY] - drift[REFERENCE]
    reference_mean = float(drift[REFERENCE].mean())
    if reference_mean <= 0:
        raise ValueError(
            "Relative drift reduction requires positive combined-view drift"
        )
    relative_reduction = -float(delta.mean()) / reference_mean
    drift_ci = e521.interval([delta[draw].mean() for draw in draws])
    transitions = {}
    for name, fixed in (("zero_cutoff", False), ("coverage_662", True)):
        transitions[name] = {
            "stain_vs_combined": e521.directional_transitions(
                target, scores[REFERENCE], scores[PRIMARY], ids, fixed_coverage=fixed
            ),
            "combined_vs_clean": e521.directional_transitions(
                target, anchor, scores[REFERENCE], ids, fixed_coverage=fixed
            ),
            "stain_vs_clean": e521.directional_transitions(
                target, anchor, scores[PRIMARY], ids, fixed_coverage=fixed
            ),
            "rotation_vs_clean": e521.directional_transitions(
                target, anchor, scores[CONTROL], ids, fixed_coverage=fixed
            ),
        }
        for report in transitions[name].values():
            for risk in ("strong_high_risk", "strong_low_risk"):
                row = report[risk]
                row["delta_misses"] = row["after_misses"] - row["before_misses"]
                row["before_correct_answers"] = (
                    row["before_answered"] - row["before_misses"]
                )
                row["after_correct_answers"] = (
                    row["after_answered"] - row["after_misses"]
                )
    high_risk_zero = transitions["zero_cutoff"]["stain_vs_combined"]["strong_high_risk"]
    gates = {
        "drift_relative_reduction_at_least_20_percent": relative_reduction
        >= MIN_DRIFT_REDUCTION,
        "drift_delta_95_upper_below_zero": drift_ci[1] < 0,
        "at_least_one_fewer_strong_high_risk_miss_at_zero": high_risk_zero[
            "delta_misses"
        ]
        <= -1,
        "no_introduced_strong_high_risk_misses": all(
            table["stain_vs_combined"]["strong_high_risk"]["introduced"] == 0
            for table in transitions.values()
        ),
        "no_introduced_strong_low_risk_misses": all(
            table["stain_vs_combined"]["strong_low_risk"]["introduced"] == 0
            for table in transitions.values()
        ),
    }
    return {
        "view_metrics": {
            view: score_summary(ids, target, values) for view, values in scores.items()
        },
        "mean_absolute_view_drift_from_clean": {
            view: float(values.mean()) for view, values in drift.items()
        },
        "stain_minus_combined_drift": {
            "delta": float(delta.mean()),
            "paired_family_ci95": drift_ci,
            "relative_reduction": relative_reduction,
        },
        "same_producer_mean_absolute_score_gaps": {
            "combined_vs_stain": float(
                np.abs(scores[REFERENCE] - scores[PRIMARY]).mean()
            ),
            "combined_vs_rotation": float(
                np.abs(scores[REFERENCE] - scores[CONTROL]).mean()
            ),
        },
        "strong_directional_transitions": transitions,
        "diagnostic_gates": gates,
        "passes_diagnostic_gates": all(gates.values()),
    }


def run(config):
    if set(config) != {
        "e521_inputs",
        "e521_aggregate",
        "producer_recipe",
        "added_inputs",
    }:
        raise ValueError("Unexpected E525 config")
    if set(config["added_inputs"]) != set(EXTRA_BINDS):
        raise ValueError("Unexpected additional input mounts")
    inputs = e521.pin_inputs(config["e521_inputs"])
    extras = {
        name: sealed(Path(config["added_inputs"][name]), digest)
        for name, digest in EXTRA_BINDS.items()
    }
    sealed(Path(config["producer_recipe"]), RECIPE_SHA)
    e521.verify_manifests(inputs)
    coverage = json.loads(extras["e84_coverage"].read_bytes())
    view_specs = verify_view_metadata(coverage, inputs)
    ids, families, folds, target, clean, combined, e492_reference = e521.read_training(
        inputs
    )
    draw_proof = verify_draws(view_specs, ids)
    arrays = {CLEAN: clean.astype(np.float64), REFERENCE: combined.astype(np.float64)}
    arrays.update(read_added_views(inputs, extras, ids))
    with threadpool_limits(limits=4, user_api="blas"):
        partitions, e492_delta = e521.replay_reference(
            ids, families, folds, target, arrays[CLEAN], e492_reference
        )
        scores = replay_fixed_head(partitions, target, arrays)
        e521_delta = e522.checked_reference(
            Path(config["e521_aggregate"]),
            ids,
            target,
            np.stack((scores[CLEAN], scores[REFERENCE])),
        )
        summary = evaluate(ids, families, target, scores)
    return {
        "experiment": "E525",
        "scope": "original_training_family_fold_oof_locked_perturbation",
        "training_slides": len(ids),
        "normalized_families": len(set(families)),
        "folds": len(partitions),
        "input_sha256": e521.BINDS
        | EXTRA_BINDS
        | {"e521_aggregate": e522.REFERENCE_SHA, "producer_recipe": RECIPE_SHA},
        "clean_archive_members_decoded": [],
        "test_inputs": [],
        "detector_inputs": [],
        "raw_bag_inputs": [],
        "draw_proof": draw_proof,
        "reference_dropout": e522.REFERENCE_DROPOUT,
        "paired_family_bootstrap_draws": e521.DRAWS,
        "paired_family_bootstrap_seed": e521.SEED,
        "e521_dropout_clean_aggregate_max_abs_delta": e521_delta,
        "e521_dropout_clean_aggregate_tolerance": e522.REFERENCE_ATOL,
        "e492_raw_l2_alpha100_oof_max_abs_delta": e492_delta,
        "e492_raw_l2_alpha100_oof_tolerance": e521.PARITY_ATOL,
    } | summary


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if os.path.lexists(args.output):
            raise ValueError("Expected new scratch output")
        report = run(json.loads(args.config.read_bytes()))
        encoded = json.dumps(report, allow_nan=False, sort_keys=True)
        with args.output.open("x", encoding="utf-8") as output:
            output.write(encoded + "\n")
        print(encoded, flush=True)
    except e521.CleanParityError as error:
        parser.exit(1, f"E525 stopped at clean-reference parity. {error}\n")
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        EOFError,
        np.linalg.LinAlgError,
    ) as error:
        parser.exit(
            1, f"E525 stopped before publishing a result ({type(error).__name__})\n"
        )


if __name__ == "__main__":
    main()
