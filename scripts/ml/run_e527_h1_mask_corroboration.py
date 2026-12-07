"""Use fixed H1 tissue signs to corroborate fixed H1 CM5 answers at 662 coverage."""

import argparse
import io
import json
import os
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import assemble_e492_train_inputs as binder
from scripts.ml.e147_cluster_feature_contract import (
    DEVELOPMENT,
    ROSTER_SHA,
    TRAIN,
    canonical_sha,
    sealed,
)
from scripts.ml.evaluate_e511_three_arm_endpoints import fixed_coverage_mask
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.fit_optimus_l1_benchmark import cross_validation, dual_predictions
from scripts.ml.fit_tiling_values_mask_pools import point_estimates
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.record_families import canonical_family


ANSWER_COUNT = 662
MIN_GAIN = 0.005
ALPHA = 1.0
BOOTSTRAPS = 2000
BOOTSTRAP_SEED = 20261206
PARITY_ATOL = 1e-10
BASELINE = "cm5_margin_only"
CANDIDATE = "tissue_sign_corroboration"
CONTROL = "cm5_margin_with_matched_sign_quota"
ARMS = (BASELINE, CANDIDATE, CONTROL)
LOCK = "outputs/experiment-overview/evidence/e492-training-source-lock-20261206.json"
E503_MANIFEST_SHA = "f27eb3d3029102f6e285fce35a54e4cf4e40e3c14fd7b563935c0ce67d91aa8e"
E90_METRICS_SHA = "1ef3b87b3aa442c706ee11d5eb3d1ec81ea347171fef71e9ba33b6fc3b7a8787"
BINDS = {
    "roster": ROSTER_SHA,
    "e508_lock": "2a37e9abba75c59a791addc60dd5d9689ade364ea21bd800f8eb6ff5182aecd3",
    "e503_training": "c5fdca2ae2c78365fb96fcc4032069cfc6994dd3c1fb8ca860eecfec8799c73b",
    "e90_fit": "b80c04040f41431d8df409d3195cf1a3342128d6b3ab79ed6c56588d2a31a7a3",
    "cm5_manifest": "69eb995e91a028ed125b11e2e3b73c094da67d1fa73b0b41b2ca0d2ebeffbc0d",
    "cm5_pool": "d7590898e865635d6031d0f670cb04cc354d9373b8e46edc51bff7159b80cfb2",
    "tissue_manifest": "9ed9d601bafca89df6f629219b717f38dc8a40bdd46c7e6f600dd7d7c7467059",
    "tissue_pool": "488222af70c6817bf3065adf4f58c625c2c0742892a53b3b5f07a0913c3378ca",
}
COORDINATE_PINS = {
    "cm5": "3ef9a8a3fd779d9fdb32fd654ec82e3cdbef68403e951c4d44f35971edc9c60f",
    "tissue": "33258c299c9200db8f92d4694517e1d1217736974902fc88295d2701dee68d42",
}
E90_TRAIN_METRICS = {
    "cm5": {
        "auroc": 0.8579548472775564,
        "index_mae": 0.16015360937128872,
        "balanced_accuracy": 0.7666076435000737,
        "recall_a": 0.7702523240371846,
        "recall_b": 0.762962962962963,
        "wrong_signs": 333,
        "strong_wrong_signs": 37,
        "strong_false_lows": 13,
        "strong_false_highs": 24,
    },
    "tissue": {
        "auroc": 0.8527253947174265,
        "index_mae": 0.1641366374358461,
        "balanced_accuracy": 0.7730942895086321,
        "recall_a": 0.7861885790172642,
        "recall_b": 0.76,
        "wrong_signs": 323,
        "strong_wrong_signs": 32,
        "strong_false_lows": 9,
        "strong_false_highs": 23,
    },
}


def read_attestation(inputs, lock):
    source = json.loads(inputs["e508_lock"].read_bytes())
    if (
        source["scope"] != "train_only"
        or source["e503_source_manifest_sha256"] != E503_MANIFEST_SHA
        or source["training_attestation_sha256"] != BINDS["e503_training"]
    ):
        raise ValueError("Unexpected E503 train-only reference")
    keys = ("ids", "families", "folds", "target", "scores")
    with np.load(inputs["e503_training"], allow_pickle=False) as archive:
        if len(archive.files) != len(keys) or set(archive.files) != set(keys):
            raise ValueError("Unexpected E503 attestation members")
        ids, families, folds, target, scores = (archive[name] for name in keys)
    target_bytes = io.BytesIO()
    np.lib.format.write_array(
        target_bytes,
        target.astype("<f8", copy=False),
        version=(1, 0),
        allow_pickle=False,
    )
    if (
        any(
            values.shape != (TRAIN,)
            for values in (ids, families, folds, target, scores)
        )
        or ids.dtype.kind != "U"
        or families.dtype.kind != "U"
        or len(set(ids)) != TRAIN
        or len(set(families)) != lock["normalized_family_count"]
        or not np.isfinite(target).all()
        or not np.isfinite(scores).all()
        or set(folds) != {1, 2, 3, 4, 5}
        or canonical_sha(ids.tolist()) != lock["canonical_training_order_sha256"]
        or canonical_sha(families.tolist()) != lock["canonical_family_order_sha256"]
        or binder.array_digest(folds.astype("<i8")) != lock["canonical_folds_sha256"]
        or sha256(target_bytes.getvalue()).hexdigest()
        != lock["e130_training_targets_npy_sha256"]
    ):
        raise ValueError("E503 training attestation does not match the E492 roster")
    return ids, families, folds, target, scores


def training_pool(path, manifest, group, roster, ids, families, folds):
    receipt = json.loads(manifest.read_bytes())
    if (
        receipt["group"] != group
        or receipt["pooled_sha256"] != BINDS[f"{group}_pool"]
        or receipt["coordinate_match"] != "exact_set"
        or receipt["coordinate_set_sha256"] != COORDINATE_PINS[group]
        or receipt["input_lock_sha256"]
        != "d277ba246e8e29ca8751ebf1a744f469de839e45417d8134e0fbdac44cef60f5"
        or receipt["card_commit"] != "646d759dee5f6758e14a8acb7a853f86113d6bb4"
        or receipt["split_counts"] != {"train": TRAIN, "val": DEVELOPMENT - TRAIN}
        or receipt["roster_sha256"] != ROSTER_SHA
        or receipt["dimensions"]["h_optimus_1"] != 1536
    ):
        raise ValueError("Published E90 pool receipt differs")
    with ZipFile(path) as archive:
        # Split/ID metadata selects rows before opening any records, counts, or means.
        entire = ((0, DEVELOPMENT),)
        source_ids = binder.l1_member(archive, "slide_ids", entire)
        splits = binder.l1_member(archive, "splits", entire)
        if not np.array_equal(source_ids, list(roster)) or not np.array_equal(
            splits, [row["split"] for row in roster.values()]
        ):
            raise ValueError("E90 source row order differs from frozen roster")
        selected = np.flatnonzero(splits == "train")
        if len(selected) != TRAIN:
            raise ValueError("E90 source training row count differs")
        runs = tuple(
            (int(run[0]), int(run[-1]) + 1)
            for run in np.split(selected, np.flatnonzero(np.diff(selected) != 1) + 1)
        )
        order = np.argsort(source_ids[selected], kind="stable")
        records = binder.l1_member(archive, "records", runs)[order]
        counts = binder.l1_member(archive, "counts", runs, kind="<i8")[order]
        source_folds = binder.l1_member(archive, "folds", runs, kind="<i8")[order]
        if (
            not np.array_equal(source_ids[selected][order], ids)
            or not np.array_equal(source_folds, folds)
            or not np.array_equal([canonical_family(row) for row in records], families)
            or not np.array_equal(
                records, [roster[slide]["record_num"] for slide in ids]
            )
            or not np.array_equal(
                source_folds, [roster[slide]["fold"] for slide in ids]
            )
            or (counts <= 0).any()
            or counts.sum() != receipt["tiles_by_split"]["train"]
        ):
            raise ValueError(
                "E90 selected rows or tile count differ from original training"
            )
        means = binder.l1_member(archive, "h_optimus_1", runs, (1536,), "<f4")[order]
    if not np.isfinite(means).all():
        raise ValueError("Expected finite E90 training means")
    return means.astype(np.float64)


def read_inputs(config):
    if set(config) != set(BINDS):
        raise ValueError("Unexpected E527 mount map")
    inputs = {
        name: sealed(Path(config[name]), digest) for name, digest in BINDS.items()
    }
    lock = binder.load_lock(Path(LOCK))
    fit = json.loads(inputs["e90_fit"].read_bytes())
    if (
        fit["artifacts"]["metrics.csv"] != E90_METRICS_SHA
        or fit["fixed_alpha"] != ALPHA
        or fit["test_inputs"]
    ):
        raise ValueError("Unexpected published E90 training aggregate witness")
    roster = load_reference_roster(
        {"reference_roster": {"path": str(inputs["roster"]), "sha256": ROSTER_SHA}}
    )
    ids, families, folds, target, scores = read_attestation(inputs, lock)
    cm5, tissue = (
        training_pool(
            inputs[f"{group}_pool"],
            inputs[f"{group}_manifest"],
            group,
            roster,
            ids,
            families,
            folds,
        )
        for group in ("cm5", "tissue")
    )
    return ids, families, folds, target, scores, cm5, tissue


def replay_heads(ids, families, folds, target, cm5, tissue):
    matrices = {"cm5": cm5, "tissue": tissue}
    scores = {group: np.full(len(target), np.nan) for group in matrices}
    partitions = cross_validation(np.arange(len(ids)), folds, families, target)
    for group, values in matrices.items():
        gram = values @ values.T
        for _, fit, held in partitions:
            predictions, *_ = dual_predictions(gram, target, fit, held, (ALPHA,))
            scores[group][held] = predictions[:, 0]
    if not all(np.isfinite(values).all() for values in scores.values()):
        raise ValueError("Expected finite E90 H1 scores on every held training row")
    return scores


def require_parity(ids, target, scores, reference):
    observed = {
        group: point_estimates(target, values) for group, values in scores.items()
    }
    aggregate_delta = {}
    for group, expected in E90_TRAIN_METRICS.items():
        if set(observed[group]) != set(expected):
            raise ValueError("E90 aggregate witness schema differs")
        for key, value in expected.items():
            if isinstance(value, int) and observed[group][key] != value:
                raise ValueError("E90 aggregate directional counts differ")
        aggregate_delta[group] = max(
            abs(observed[group][key] - value) for key, value in expected.items()
        )
        if aggregate_delta[group] > PARITY_ATOL:
            raise ValueError("E90 aggregate score metrics differ")
    cm5 = scores["cm5"]
    if (
        not np.allclose(cm5, reference, rtol=0, atol=PARITY_ATOL)
        or not np.array_equal(cm5 >= 0, reference >= 0)
        or not np.array_equal(
            fixed_coverage_mask(cm5, ids), fixed_coverage_mask(reference, ids)
        )
    ):
        raise ValueError("E503 rowwise score, signs or coverage mismatch")
    return {
        "e503_cm5_rowwise_max_abs_delta": float(np.max(np.abs(cm5 - reference))),
        "e90_train_aggregate_max_abs_delta": aggregate_delta,
        "tolerance": PARITY_ATOL,
    }, observed


def answer_masks(ids, cm5, tissue, answer_count=ANSWER_COUNT):
    """Keep the original CM5 order in all arms, including the matched-quota control."""
    high = cm5 < 0
    agreement = (tissue < 0) == high
    ties = [sha256(f"20261206:{slide}".encode()).hexdigest() for slide in ids]
    order = np.lexsort((ties, -np.abs(cm5)))
    masks = {BASELINE: np.zeros(len(cm5), dtype=bool)}
    masks[BASELINE][order[:answer_count]] = True
    availability = {
        "requested_answers": answer_count,
        "concordant_slides": int(agreement.sum()),
        "concordant_high_risk_calls": int((agreement & high).sum()),
        "concordant_low_risk_calls": int((agreement & ~high).sum()),
        "discordant_slides": int((~agreement).sum()),
        "discordant_unrestricted_answers": int((masks[BASELINE] & ~agreement).sum()),
    }
    if (
        len(cm5) == TRAIN
        and answer_count == ANSWER_COUNT
        and not np.array_equal(masks[BASELINE], fixed_coverage_mask(cm5, ids))
    ):
        raise ValueError("CM5 margin order differs from the original tie rule")
    if availability["concordant_slides"] < answer_count:
        return masks, availability
    masks[CANDIDATE] = np.zeros(len(cm5), dtype=bool)
    masks[CANDIDATE][order[agreement[order]][:answer_count]] = True
    masks[CONTROL] = np.zeros(len(cm5), dtype=bool)
    for sign in (False, True):
        quota = int((masks[CANDIDATE] & (high == sign)).sum())
        masks[CONTROL][order[high[order] == sign][:quota]] = True
    return masks, availability


def risk_masks(target):
    return {"strong_high_risk": target <= -0.30, "strong_low_risk": target >= 0.30}


def summarize_policy(mask, target, cm5):
    high = cm5 < 0
    correct = high == (target < 0)
    return {
        "answered": int(mask.sum()),
        "correct_answers": int((mask & correct).sum()),
        "agreement": float(correct[mask].mean()),
        "high_risk_calls": int((mask & high).sum()),
        "low_risk_calls": int((mask & ~high).sum()),
        "strong_directions": {
            risk: {
                "eligible": int(eligible.sum()),
                "answered": int((mask & eligible).sum()),
                "correct_answers": int((mask & eligible & correct).sum()),
                "misses": int((mask & eligible & ~correct).sum()),
            }
            for risk, eligible in risk_masks(target).items()
        },
    }


def agreement_contrast(target, cm5, masks, baseline, draws):
    correct = (cm5 >= 0) == (target >= 0)
    before, after = masks[baseline], masks[CANDIDATE]
    sampled = []
    for draw in draws:
        before_rows, after_rows = draw[before[draw]], draw[after[draw]]
        if before_rows.size and after_rows.size:
            sampled.append(correct[after_rows].mean() - correct[before_rows].mean())
    if not sampled:
        raise ValueError("No bootstrap replicate covers both answer policies")
    directions = {}
    for risk, eligible in risk_masks(target).items():
        wrong = eligible & ~correct
        right = eligible & correct
        directions[risk] = {
            "introduced_misses_from_deferral": int((wrong & after & ~before).sum()),
            "removed_misses_by_deferral": int((wrong & before & ~after).sum()),
            "before_misses": int((wrong & before).sum()),
            "after_misses": int((wrong & after).sum()),
            "before_correct_answers": int((right & before).sum()),
            "after_correct_answers": int((right & after).sum()),
        }
    return {
        "delta_agreement": float(correct[after].mean() - correct[before].mean()),
        "paired_family_ci95": np.quantile(sampled, (0.025, 0.975)).tolist(),
        "valid_bootstrap_draws": len(sampled),
        "shared_answers": int((before & after).sum()),
        "new_answers": int((after & ~before).sum()),
        "newly_deferred": int((before & ~after).sum()),
        "maximum_possible_agreement_gain_from_swaps": float(
            (after & ~before).sum() / after.sum()
        ),
        "strong_directions": directions,
    }


def evaluate(ids, families, target, cm5, tissue, answer_count=ANSWER_COUNT):
    masks, availability = answer_masks(ids, cm5, tissue, answer_count)
    if CANDIDATE not in masks:
        return {
            "candidate_feasible": False,
            "availability": availability,
            "coverage_policies": {
                BASELINE: summarize_policy(masks[BASELINE], target, cm5)
            },
            "advancement_gates": {"candidate_feasible": False},
            "passes_advancement_gates": False,
        }
    draws = stratified_record_draws(target >= 0, families, BOOTSTRAPS, BOOTSTRAP_SEED)
    paired = {
        baseline: agreement_contrast(target, cm5, masks, baseline, draws)
        for baseline in (BASELINE, CONTROL)
    }
    primary = paired[BASELINE]
    high = primary["strong_directions"]["strong_high_risk"]
    low = primary["strong_directions"]["strong_low_risk"]
    gates = {
        "candidate_feasible": True,
        "gain_at_least_0_005_vs_unrestricted": primary["delta_agreement"] >= MIN_GAIN,
        "paired_95_lower_above_zero_vs_unrestricted": primary["paired_family_ci95"][0]
        > 0,
        "paired_95_lower_above_zero_vs_matched_sign_quota": paired[CONTROL][
            "paired_family_ci95"
        ][0]
        > 0,
        "no_new_strong_high_risk_misses": high["introduced_misses_from_deferral"] == 0,
        "no_new_strong_low_risk_misses": low["introduced_misses_from_deferral"] == 0,
        "at_least_one_fewer_strong_high_risk_miss": high["after_misses"]
        < high["before_misses"],
        "preserves_correctly_answered_strong_high_risk": high["after_correct_answers"]
        >= high["before_correct_answers"],
        "preserves_correctly_answered_strong_low_risk": low["after_correct_answers"]
        >= low["before_correct_answers"],
    }
    return {
        "candidate_feasible": True,
        "availability": availability,
        "coverage_policies": {
            arm: summarize_policy(mask, target, cm5) for arm, mask in masks.items()
        },
        "candidate_paired_contrasts": paired,
        "advancement_gates": gates,
        "passes_advancement_gates": all(gates.values()),
    }


def run(config):
    ids, families, folds, target, reference, cm5, tissue = read_inputs(config)
    with threadpool_limits(limits=4, user_api="blas"):
        scores = replay_heads(ids, families, folds, target, cm5, tissue)
        parity, replay_metrics = require_parity(ids, target, scores, reference)
        summary = evaluate(ids, families, target, reference, scores["tissue"])
    return {
        "experiment": "E527",
        "scope": "original_training_family_fold_oof_mask_sign_corroboration",
        "training_slides": len(ids),
        "normalized_families": len(set(families)),
        "folds": 5,
        "input_sha256": BINDS
        | {"e492_lock": binder.LOCK_SHA, "e90_metrics_witness": E90_METRICS_SHA},
        "archive_feature_values_decoded": [],
        "test_inputs": [],
        "raw_bag_inputs": [],
        "alpha": ALPHA,
        "fixed_zero_cutoff_cm5_calls": replay_metrics["cm5"],
        "descriptive_zero_cutoff_tissue_calls": replay_metrics["tissue"],
        "reference_parity": parity,
        "paired_family_bootstrap_draws": BOOTSTRAPS,
        "paired_family_bootstrap_seed": BOOTSTRAP_SEED,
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
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        EOFError,
        np.linalg.LinAlgError,
    ) as error:
        parser.exit(
            1, f"E527 stopped before publishing a result ({type(error).__name__})\n"
        )


if __name__ == "__main__":
    main()
