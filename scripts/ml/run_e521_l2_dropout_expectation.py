"""Fit the fixed E521 expected-dropout comparison on original training folds."""

import argparse
import csv
import io
import json
import os
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from scripts.ml.e147_cluster_feature_contract import (
    CACHE_SHA,
    ROSTER_SHA,
    TRAIN,
    TRAIN_TILES,
    WIDTH,
    canonical_sha,
    sealed,
)
from scripts.ml.evaluate_e511_three_arm_endpoints import fixed_coverage_mask
from scripts.ml.fit_magnification_mask_screen import (
    auc_draws,
    stratified_record_draws,
)
from scripts.ml.fit_tiling_values_mask_pools import point_estimates
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e492_nested_optimus_mitosis import (
    DRAWS,
    INCUMBENT,
    SEED,
    base_scores,
    cross_validation,
)


LOCK_SHA = "d38b1a557b5cf27c5ba555e8456228bb39718efdf4a418abb4d6650c13d2a005"
E492_FIT_SHA = "69d01ad0e2eaee5adce89f0586f08262a7e0ac3a2c1a954ecbddf671b80a4db8"
E492_RECEIPT_SHA = "4b6dfbe171eadf86f1527ab4cedbe8d0f283f197a5c6853805264dfb33714eae"
E492_SCORES_SHA = "28d6474b13b96ff4cdf6abfd18615f6d42443720c944dd7bc1d9eee7b2f8af2f"
E87_POOL_SHA = "4355734b9298a0d8fd3789882b14858501624ada92e101ba2072ddff5bd066fd"
E87_FIT_SHA = "599d568ad17617d62779c718109f909e864a9ef1a561a3244dbd2c5215489e50"
E87_CLEAN_SHA = "65f8ad24c26b82d8f680b19905565814827de62515872d61cffdc9145ea3e484"
E87_COMBINED_SHA = "6fa8e110874d988e765becefb0e5c6d2510bc0a287721c4b214af541c716a101"
E84_SHA = "6ba677f4e9fb0e79ce189dc44751820d5e5837ee4c296a46b6d107542e4920d7"
BINDS = {
    "lock": LOCK_SHA,
    "roster": ROSTER_SHA,
    "pool_manifest": E87_POOL_SHA,
    "fit_manifest": E87_FIT_SHA,
    "clean_manifest": "0cac89a44a28fd950d63ae0d44339088d9acd52b4e0c05e9f50a88e8c006728d",
    "augmented_manifest": "9e433ee93738d7d51d9d372c00aca73ae738092baa9ed4d797b780f74029c633",
    "clean": E87_CLEAN_SHA,
    "combined": E87_COMBINED_SHA,
    "e492_manifest": E492_FIT_SHA,
    "e492_receipt": E492_RECEIPT_SHA,
    "e492_scores": E492_SCORES_SHA,
}
CLEAN_MEMBERS = ("train_slide_ids", "train_features", "train_counts", "train_indices")
COMBINED_MEMBERS = ("slide_ids", "features", "counts")
ARMS = {
    "no_dropout_clean": (False, 0.0),
    "no_dropout_mix": (True, 0.0),
    "dropout_clean": (False, 0.5),
    "dropout_mix": (True, 0.5),
}
DECAY = 0.001
PARITY_ATOL = 1e-10
MIN_AUROC_DELTA = -0.003
MAX_MAE_DELTA = 0.001


class CleanParityError(ValueError):
    """The compact clean pool must reproduce the historical training reference."""


def array_sha(values):
    return sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def pin_inputs(config):
    if set(config) != set(BINDS):
        raise ValueError("Unexpected input mount map")
    try:
        clean = sealed(Path(config["clean"]), E87_CLEAN_SHA)
    except ValueError as error:
        raise CleanParityError("E87 clean pool byte checksum mismatch") from error
    inputs = {
        name: sealed(Path(config[name]), digest)
        for name, digest in BINDS.items()
        if name != "clean"
    }
    return inputs | {"clean": clean}


def json_member(inputs, name):
    return json.loads(inputs[name].read_bytes())


def verify_manifests(inputs):
    bundle = json_member(inputs, "pool_manifest")
    fit = json_member(inputs, "fit_manifest")
    clean = json_member(inputs, "clean_manifest")
    augmented = json_member(inputs, "augmented_manifest")
    combined = augmented["views"]["stain-rotation"]
    if (
        any(
            doc["experiment"] != "E87" or doc["test_inputs"]
            for doc in (bundle, fit, clean, augmented)
        )
        or bundle["stage"] != "verified_development_pools"
        or bundle["files"]["clean/manifest.json"] != BINDS["clean_manifest"]
        or bundle["files"]["augmentations/manifest.json"] != BINDS["augmented_manifest"]
        or bundle["files"]["clean/clean.npz"] != E87_CLEAN_SHA
        or bundle["files"]["augmentations/stain-rotation.npz"] != E87_COMBINED_SHA
        or clean["sha256"] != E87_CLEAN_SHA
        or combined["sha256"] != E87_COMBINED_SHA
        or fit["inputs"]["clean_sha256"] != E87_CLEAN_SHA
        or fit["inputs"]["augmented_sha256"]["stain-rotation"] != E87_COMBINED_SHA
        or fit["inputs"]["roster_sha256"] != ROSTER_SHA
        or any(
            doc["roster_sha256"] != ROSTER_SHA or doc["e84_receipt_sha256"] != E84_SHA
            for doc in (bundle, clean, augmented)
        )
        or clean["source_sha256"] != CACHE_SHA
        or clean["slides"]["train"] != TRAIN
        or combined["slides"] != TRAIN
        or clean["tile_counts"]["train"] != TRAIN_TILES
        or combined["tiles"] != TRAIN_TILES
        or not combined["all_parquet_content_hashes_verified"]
        or not bundle["clean_and_augmented_train_counts_match"]
    ):
        raise ValueError("E87 scope and checksum receipts disagree")


def read_pool_members(path, members, *, clean):
    with np.load(path, allow_pickle=False) as archive:
        expected = set(members)
        if clean:
            expected |= {member.replace("train_", "val_", 1) for member in members}
        if len(archive.files) != len(expected) or set(archive.files) != expected:
            raise ValueError("Unexpected E87 pool members")
        return tuple(archive[name] for name in members)


def read_training(inputs):
    lock = json_member(inputs, "lock")
    fit = json_member(inputs, "e492_manifest")
    receipt = json_member(inputs, "e492_receipt")
    if (
        fit["experiment"] != "E492"
        or fit["scope"] != "train_oof"
        or fit["source_lock_sha256"] != LOCK_SHA
        or fit["inputs_manifest_sha256"] != E492_RECEIPT_SHA
        or fit["artifacts"]["predictions.private.npz"] != E492_SCORES_SHA
        or fit["train_rows"] != TRAIN
        or fit["folds"] != 5
        or fit["raw_l2_alpha"] != 100
        or fit["archive_inputs"]
        or fit["test_inputs"]
        or receipt["scope"] != "train_only"
        or receipt["source_lock_sha256"] != LOCK_SHA
        or lock["original_roster_sha256"] != ROSTER_SHA
        or lock["original_l2_pooled_sha256"] != CACHE_SHA
    ):
        raise ValueError("E492 scope and checksum receipts disagree")

    with np.load(inputs["e492_scores"], allow_pickle=False) as archive:
        ids, folds, reference = (archive[name] for name in ("ids", "folds", INCUMBENT))
    clean_ids, clean, clean_counts, target = read_pool_members(
        inputs["clean"], CLEAN_MEMBERS, clean=True
    )
    combined_ids, combined, combined_counts = read_pool_members(
        inputs["combined"], COMBINED_MEMBERS, clean=False
    )
    if (
        ids.shape != (TRAIN,)
        or ids.dtype.kind != "U"
        or len(set(ids)) != TRAIN
        or folds.shape != ids.shape
        or folds.dtype.kind not in "iu"
        or set(folds) != {1, 2, 3, 4, 5}
        or reference.shape != ids.shape
        or not np.isfinite(reference).all()
        or clean_ids.shape != ids.shape
        or clean_ids.dtype.kind != "U"
        or len(set(clean_ids)) != TRAIN
        or set(clean_ids) != set(ids)
        or not np.array_equal(clean_ids, combined_ids)
        or any(
            matrix.shape != (TRAIN, WIDTH)
            or matrix.dtype != np.float32
            or not np.isfinite(matrix).all()
            for matrix in (clean, combined)
        )
        or clean_counts.shape != ids.shape
        or clean_counts.dtype.kind not in "iu"
        or (clean_counts <= 0).any()
        or clean_counts.sum() != TRAIN_TILES
        or not np.array_equal(clean_counts, combined_counts)
        or target.shape != ids.shape
        or target.dtype.kind != "f"
        or not np.isfinite(target).all()
    ):
        raise ValueError("E87 training pools do not match the sealed E492 cohort")

    roster = {}
    with inputs["roster"].open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["split"].strip() == "train":
                slide = row["slide_id"].strip()
                if slide in roster:
                    raise ValueError("Duplicate training roster row")
                roster[slide] = (row["record_num"].strip(), int(row["fold"]))
    if set(roster) != set(ids):
        raise ValueError("E87 inputs differ from the original training roster")
    records = [roster[slide][0] for slide in ids]
    families = np.array([canonical_family(record) for record in records])
    pooled_order = {slide: i for i, slide in enumerate(clean_ids)}
    order = np.array([pooled_order[slide] for slide in ids])
    clean, combined = clean[order], combined[order]
    target = target[order].astype("<f8")
    folds = folds.astype("<i8")
    serial = io.BytesIO()
    np.lib.format.write_array(serial, target, version=(1, 0), allow_pickle=False)
    if (
        canonical_sha(ids.tolist()) != lock["canonical_training_order_sha256"]
        or canonical_sha(records) != lock["canonical_raw_records_sha256"]
        or canonical_sha(families.tolist()) != lock["canonical_family_order_sha256"]
        or len(set(families)) != lock["normalized_family_count"]
        or not np.array_equal(folds, [roster[slide][1] for slide in ids])
        or array_sha(folds) != lock["canonical_folds_sha256"]
        or array_sha(folds) != receipt["arrays"]["folds"]["sha256"]
        or sha256(serial.getvalue()).hexdigest()
        != lock["e130_training_targets_npy_sha256"]
        or array_sha(target) != receipt["arrays"]["target"]["sha256"]
        or array_sha(clean) != lock["l2_mean_array_sha256"]
        or array_sha(clean) != receipt["arrays"]["l2"]["sha256"]
    ):
        raise CleanParityError(
            "Clean pool, target or roster differs from the E492 numerical witness"
        )
    return ids, families, folds, target, clean, combined, reference


def objective_system(views, target, dropout):
    """Normal equations for E[MSE] with inverted feature dropout and coupled decay."""
    width = views[0].shape[1]
    rows = len(target) * len(views)
    gram = np.zeros((width + 1, width + 1))
    rhs = np.zeros(width + 1)
    for view in views:
        gram[:width, :width] += view.T @ view
        gram[:width, width] += view.sum(axis=0)
        rhs[:width] += view.T @ target
    gram[width, :width] = gram[:width, width]
    gram[width, width] = rows
    rhs[width] = target.sum() * len(views)
    gram /= rows
    rhs /= rows
    # Intercept survives every mask. Coupled Adam decay still applies to it.
    diagonal = np.diag_indices(width)
    gram[diagonal] *= 1 + dropout / (1 - dropout)
    gram[np.diag_indices(width + 1)] += DECAY / 2
    return gram, rhs


def replay_reference(ids, families, folds, target, clean, reference):
    partitions = cross_validation(np.arange(len(ids)), folds, families, target)
    gram = clean @ clean.T
    replay = np.full(len(ids), np.nan)
    for _, fit, held in partitions:
        replay[held] = base_scores("l2", clean, gram, target, fit, held)
    if (
        not np.allclose(replay, reference, rtol=0, atol=PARITY_ATOL)
        or not np.array_equal(replay >= 0, reference >= 0)
        or not np.array_equal(
            fixed_coverage_mask(replay, ids), fixed_coverage_mask(reference, ids)
        )
    ):
        raise CleanParityError(
            "E492 raw L2 alpha-100 OOF scores, calls, or coverage did not replay"
        )
    return partitions, float(np.max(np.abs(replay - reference)))


def fit_heads(partitions, target, clean, combined):
    scores = {name: np.full((2, len(target)), np.nan) for name in ARMS}
    for _, fit, held in partitions:
        views = (clean[fit], combined[fit])
        for arm, (mix, dropout) in ARMS.items():
            gram, rhs = objective_system(
                views if mix else views[:1], target[fit], dropout
            )
            parameters = cho_solve(cho_factor(gram, check_finite=False), rhs)
            for view, features in enumerate((clean, combined)):
                scores[arm][view, held] = (
                    features[held] @ parameters[:-1] + parameters[-1]
                )
    if any(not np.isfinite(values).all() for values in scores.values()):
        raise ValueError("A head failed to score every held training row")
    return scores


def interval(values):
    return np.quantile(values, (0.025, 0.975)).tolist()


def directional_transitions(target, before, after, ids, *, fixed_coverage):
    if fixed_coverage:
        before_keep = fixed_coverage_mask(before, ids)
        after_keep = fixed_coverage_mask(after, ids)
    else:
        before_keep = after_keep = np.ones(len(target), dtype=bool)
    result = {"common_answered": int((before_keep & after_keep).sum())}
    for name, eligible in (
        ("strong_high_risk", target <= -0.30),
        ("strong_low_risk", target >= 0.30),
    ):
        before_wrong = (before >= 0) != (target >= 0)
        after_wrong = (after >= 0) != (target >= 0)
        before_missed = eligible & before_wrong & before_keep
        after_missed = eligible & after_wrong & after_keep
        result[name] = {
            "slides": int(eligible.sum()),
            "before_answered": int((eligible & before_keep).sum()),
            "after_answered": int((eligible & after_keep).sum()),
            "before_misses": int(before_missed.sum()),
            "after_misses": int(after_missed.sum()),
            "introduced": int((after_missed & ~before_missed).sum()),
            "removed": int((before_missed & ~after_missed).sum()),
            "introduced_from_deferral": int((after_missed & ~before_keep).sum()),
            "removed_by_deferral": int((before_missed & ~after_keep).sum()),
        }
    return result


def evaluate(ids, families, target, scores):
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    drift = {arm: np.abs(values[1] - values[0]) for arm, values in scores.items()}
    interaction = (
        drift["dropout_mix"]
        - drift["dropout_clean"]
        - drift["no_dropout_mix"]
        + drift["no_dropout_clean"]
    )
    interaction_ci = interval([interaction[draw].mean() for draw in draws])
    clean = scores["dropout_clean"][0]
    mixed = scores["dropout_mix"][0]
    clean_metrics = point_estimates(target, clean)
    mixed_metrics = point_estimates(target, mixed)
    auc_ci = interval(
        auc_draws(target >= 0, mixed, draws) - auc_draws(target >= 0, clean, draws)
    )
    excess_mae = np.abs(target - mixed) - np.abs(target - clean)
    mae_ci = interval([excess_mae[draw].mean() for draw in draws])
    transitions = {}
    for name, fixed in (("zero_cutoff", False), ("coverage_662", True)):
        transitions[name] = {
            arm: directional_transitions(target, *values, ids, fixed_coverage=fixed)
            for arm, values in scores.items()
        }
        transitions[name]["dropout_mix_vs_dropout_clean_on_clean"] = (
            directional_transitions(target, clean, mixed, ids, fixed_coverage=fixed)
        )
    gates = {
        "drift_interaction_95_upper_below_zero": interaction_ci[1] < 0,
        "clean_auroc_95_lower_at_least_minus_003": auc_ci[0] >= MIN_AUROC_DELTA,
        "clean_mae_95_upper_at_most_plus_001": mae_ci[1] <= MAX_MAE_DELTA,
        "clean_no_introduced_strong_high_risk_misses": all(
            scope["dropout_mix_vs_dropout_clean_on_clean"]["strong_high_risk"][
                "introduced"
            ]
            == 0
            for scope in transitions.values()
        ),
    }
    return {
        "arm_metrics": {
            arm: {
                "clean": point_estimates(target, values[0]),
                "combined": point_estimates(target, values[1]),
                "mean_absolute_view_drift": float(drift[arm].mean()),
            }
            for arm, values in scores.items()
        },
        "mean_absolute_view_drift_interaction": {
            "estimate": float(interaction.mean()),
            "paired_family_ci95": interaction_ci,
        },
        "clean_dropout_mix_vs_clean_dropout_clean": {
            "delta_auroc": mixed_metrics["auroc"] - clean_metrics["auroc"],
            "delta_auroc_ci95": auc_ci,
            "delta_index_mae": float(excess_mae.mean()),
            "delta_index_mae_ci95": mae_ci,
        },
        "strong_directional_transitions": transitions,
        "advancement_gates": gates,
        "passes_advancement_gates": all(gates.values()),
    }


def run(config):
    inputs = pin_inputs(config)
    verify_manifests(inputs)
    ids, families, folds, target, clean, combined, reference = read_training(inputs)
    clean, combined = clean.astype(np.float64), combined.astype(np.float64)
    with threadpool_limits(limits=4, user_api="blas"):
        partitions, max_delta = replay_reference(
            ids, families, folds, target, clean, reference
        )
        scores = fit_heads(partitions, target, clean, combined)
        summary = evaluate(ids, families, target, scores)
    return {
        "experiment": "E521",
        "scope": "original_training_family_fold_oof",
        "training_slides": len(ids),
        "normalized_families": len(set(families)),
        "folds": len(partitions),
        "input_sha256": BINDS,
        "clean_archive_members_decoded": [],
        "test_inputs": [],
        "detector_inputs": [],
        "raw_bag_inputs": [],
        "coupled_decay": DECAY,
        "paired_family_bootstrap_draws": DRAWS,
        "paired_family_bootstrap_seed": SEED,
        "raw_l2_alpha100_oof_max_abs_delta": max_delta,
        "raw_l2_alpha100_oof_tolerance": PARITY_ATOL,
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
    except CleanParityError as error:
        parser.exit(1, f"E521 stopped at clean-reference parity. {error}\n")
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        EOFError,
        np.linalg.LinAlgError,
    ) as error:
        parser.exit(
            1, f"E521 stopped before publishing a result ({type(error).__name__})\n"
        )


if __name__ == "__main__":
    main()
