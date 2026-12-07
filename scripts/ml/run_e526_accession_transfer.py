"""Compare fixed CM5 ridge recipes across original-training accession cohorts."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import assemble_e492_train_inputs as binder
from scripts.ml import run_e492_nested_optimus_mitosis as e492
from scripts.ml.e147_cluster_feature_contract import canonical_sha, sealed
from scripts.ml.evaluate_e511_three_arm_endpoints import (
    answer_summary,
    fixed_coverage_mask,
)
from scripts.ml.fit_tiling_values_mask_pools import bootstrap_metrics, point_estimates
from scripts.ml.run_e492_protected_fit import FitStageError, sha256_file
from scripts.ml.run_e512_protected_density import E508_LOCK_SHA
from scripts.ml.run_e516_cross_scale_density import verify_parity, verify_reference
from scripts.ml.run_e520_h1_directional_loss import paired_index
from scripts.ml.run_e521_l2_dropout_expectation import directional_transitions
from scripts.ml.run_e523_h1_density_exposure import bind_inputs, stacker_predict


YEAR_COUNTS = {2023: 266, 2024: 485, 2025: 581, 2026: 96}
YEAR_SHA = "0cfdc29f01ff8da97725503b850e146d2b71bd8488d8e48b1b01ff5f08b67949"
E503_MANIFEST_SHA = "f27eb3d3029102f6e285fce35a54e4cf4e40e3c14fd7b563935c0ce67d91aa8e"
E503_TRAINING_SHA = "c5fdca2ae2c78365fb96fcc4032069cfc6994dd3c1fb8ca860eecfec8799c73b"
L2 = e492.INCUMBENT
H1 = "raw_h1_l1_cm5_normalized_alpha1"
H1_KEY = "l1_optimus_1"
STACK = e492.OPTIMUS
DENSITY = STACK + "_mitosis"
PARITY_ATOL = 1e-10
MIN_FAMILIES = 500
MIN_SIGN_FAMILIES = 100
MIN_STRONG_HIGH_FAMILIES = 40
MIN_AUROC_GAIN = 0.005
COVERAGE_NUMERATOR, COVERAGE_DENOMINATOR = 662, 1428
MATCHED_ANSWERS = 269


def witness_scores(lock_path, attestation_path, data):
    lock = json.loads(sealed(lock_path, E508_LOCK_SHA).read_bytes())
    if (
        lock["scope"] != "train_only"
        or lock["e503_source_manifest_sha256"] != E503_MANIFEST_SHA
        or lock["training_attestation_sha256"] != E503_TRAINING_SHA
    ):
        raise ValueError("Invalid E503 training witness lineage")
    with np.load(
        sealed(attestation_path, E503_TRAINING_SHA), allow_pickle=False
    ) as source:
        if sorted(source.files) != [
            "families",
            "folds",
            "ids",
            "scores",
            "target",
        ] or not all(
            np.array_equal(source[name], getattr(data, name))
            for name in ("families", "folds", "ids", "target")
        ):
            raise ValueError("E503 training witness does not match the bound E492 rows")
        return source["scores"]


def replay(data, reference):
    """Reproduce the two original score vectors before the forward comparison."""
    outputs = {arm: np.full(len(data.ids), np.nan) for arm in (L2, H1)}
    for arm, key in ((L2, "l2"), (H1, H1_KEY)):
        x = data.features[key].astype(np.float64)
        gram = x @ x.T
        for _, fit, held in e492.cross_validation(
            np.arange(len(data.ids)), data.folds, data.families, data.target
        ):
            outputs[arm][held] = e492.base_scores(key, x, gram, data.target, fit, held)
    parity = verify_parity(outputs, reference, data.ids)
    if parity["atol"] != PARITY_ATOL:
        raise ValueError("The fixed original parity tolerance changed")
    return parity


def partition(data, *, production=True):
    years = np.asarray(data.years, dtype="<i8")
    unique, counts = np.unique(years, return_counts=True)
    year_counts = dict(zip(unique.tolist(), counts.tolist(), strict=True))
    year_sha = binder.array_digest(years)
    if production and (year_counts != YEAR_COUNTS or year_sha != YEAR_SHA):
        raise ValueError("Original accession-year witness changed")
    held = np.flatnonzero(years == 2025)
    earlier = np.flatnonzero(np.isin(years, (2023, 2024)))
    fit = earlier[~np.isin(data.families[earlier], data.families[held])]
    if (
        not len(fit)
        or not len(held)
        or np.intersect1d(data.families[fit], data.families[held]).size
    ):
        raise ValueError("Empty or overlapping forward accession partitions")
    coverage = len(held) * COVERAGE_NUMERATOR // COVERAGE_DENOMINATOR
    if production and coverage != MATCHED_ANSWERS:
        raise ValueError("Original accession-2025 coverage changed")
    manifest = {
        "scope": "original_training_accession_2023_24_to_2025",
        "year_basis": "canonical_accession_family_prefix",
        "source_training_order_sha256": canonical_sha(data.ids.tolist()),
        "accession_year_array_sha256": year_sha,
        "accession_year_counts": year_counts,
        "family_purged_fit_rows": len(earlier) - len(fit),
        "matched_answers": coverage,
        "fit": split_witness(data, fit),
        "held": split_witness(data, held),
    }
    return fit, held, manifest


def split_witness(data, indices):
    families, y = data.families[indices], data.target[indices]
    return {
        "ordered_indices_sha256": binder.array_digest(np.asarray(indices, dtype="<i8")),
        "ordered_ids_sha256": canonical_sha(data.ids[indices].tolist()),
        "ordered_families_sha256": canonical_sha(families.tolist()),
        "rows": len(indices),
        "families": len(set(families)),
        "negative_index_families": len(set(families[y < 0])),
        "nonnegative_index_families": len(set(families[y >= 0])),
        "strong_high_risk_families": len(set(families[y <= -0.30])),
        "exact_zero_rows": int((y == 0).sum()),
    }


def support_gates(manifest):
    return {
        "fit_families": manifest["fit"]["families"] >= MIN_FAMILIES,
        "held_families": manifest["held"]["families"] >= MIN_FAMILIES,
        "fit_both_signs": min(
            manifest["fit"][f"{sign}_index_families"]
            for sign in ("negative", "nonnegative")
        )
        >= MIN_SIGN_FAMILIES,
        "held_both_signs": min(
            manifest["held"][f"{sign}_index_families"]
            for sign in ("negative", "nonnegative")
        )
        >= MIN_SIGN_FAMILIES,
        "held_strong_high_risk": manifest["held"]["strong_high_risk_families"]
        >= MIN_STRONG_HIGH_FAMILIES,
    }


def secondary(data, selected, fit, held, h1, gram, held_score):
    folds, families = data.folds[selected], data.families[selected]
    y = data.target[selected]
    original = e492.cross_validation(fit, folds, families, y)
    if {fold for fold, _, _ in original} != {1, 2, 3, 4, 5} or not np.array_equal(
        np.sort(np.concatenate([rows for _, _, rows in original])), fit
    ):
        raise ValueError("Incomplete fit-side family-purged stacker folds")
    oof = np.full(len(selected), np.nan)
    for _, inner_fit, inner_held in original:
        oof[inner_held] = e492.base_scores(H1_KEY, h1, gram, y, inner_fit, inner_held)
    formats, years = data.formats[selected], data.years[selected]
    levels = np.unique(formats[fit]), np.unique(years[fit])
    fit_x = e492.stacker_inputs(oof[fit], formats[fit], years[fit], *levels)
    held_x = e492.stacker_inputs(held_score, formats[held], years[held], *levels)
    density = np.log1p(data.density[selected])
    return {
        STACK: stacker_predict(fit_x, held_x, y[fit]),
        DENSITY: stacker_predict(
            np.column_stack((fit_x, density[fit])),
            np.column_stack((held_x, density[held])),
            y[fit],
        ),
    }


def forward_scores(data, fit_rows, held_rows):
    # Materialize only eligible rows before any forward covariance calculation.
    selected = np.r_[fit_rows, held_rows]
    fit, held = np.arange(len(fit_rows)), np.arange(len(fit_rows), len(selected))
    y = data.target[selected]
    l2 = data.features["l2"][selected].astype(np.float64)
    h1 = data.features[H1_KEY][selected].astype(np.float64)
    gram = h1 @ h1.T
    scores = {
        L2: e492.base_scores("l2", l2, l2 @ l2.T, y, fit, held),
        H1: e492.base_scores(H1_KEY, h1, gram, y, fit, held),
    }
    try:
        candidates = secondary(data, selected, fit, held, h1, gram, scores[H1])
        if not all(np.isfinite(score).all() for score in candidates.values()):
            raise ValueError("Nonfinite stacker scores")
    except (ValueError, np.linalg.LinAlgError):
        return scores, "insufficient_fit_side_stacker_support"
    return scores | candidates, "measured"


def tie_counts(score, mask):
    cutoff = np.abs(score[mask]).min()
    tied = np.abs(score) == cutoff
    return {
        "absolute_cutoff": float(cutoff),
        "ties_at_cutoff": int(tied.sum()),
        "selected_at_cutoff": int((tied & mask).sum()),
    }


def evaluate(target, ids, families, scores, *, draws_count=e492.DRAWS):
    if any(
        score.shape != target.shape or not np.isfinite(score).all()
        for score in scores.values()
    ):
        raise ValueError("Incomplete forward scores")
    draws = e492.stratified_record_draws(target >= 0, families, draws_count, e492.SEED)
    points = {arm: point_estimates(target, score) for arm, score in scores.items()}
    boot = {
        arm: bootstrap_metrics(target, score, draws) for arm, score in scores.items()
    }
    masks = {arm: fixed_coverage_mask(score, ids) for arm, score in scores.items()}
    output = {
        "arm_metrics": points,
        "contrasts": {},
        "matched_coverage": {},
        "mask_ties": {},
    }
    for arm, mask in masks.items():
        output["matched_coverage"][arm] = answer_summary(target, scores[arm], mask)
        output["mask_ties"][arm] = tie_counts(scores[arm], mask)
    contrasts = [(H1, L2)]
    if DENSITY in scores:
        contrasts.append((DENSITY, STACK))
    for candidate, baseline in contrasts:
        rows = {"paired": paired_index({candidate: 1, baseline: -1}, points, boot)}
        for policy, fixed in (("zero_cutoff", False), ("matched_coverage", True)):
            transitions = directional_transitions(
                target, scores[baseline], scores[candidate], ids, fixed_coverage=fixed
            )
            for risk in ("strong_high_risk", "strong_low_risk"):
                result = transitions[risk]
                for side in ("before", "after"):
                    result[f"{side}_correctly_answered"] = (
                        result[f"{side}_answered"] - result[f"{side}_misses"]
                    )
            rows[policy] = transitions
        output["contrasts"][f"{candidate}_vs_{baseline}"] = rows
    primary = output["contrasts"][f"{H1}_vs_{L2}"]
    paired = primary["paired"]
    gates = {
        "auroc_gain_and_positive_paired_lower": paired["auroc"]["delta"]
        >= MIN_AUROC_GAIN
        and paired["auroc"]["quantiles_025_500_975"][0] > 0,
        "nonworse_mae_paired_upper": paired["index_mae"]["quantiles_025_500_975"][2]
        <= 0,
    }
    for policy in ("zero_cutoff", "matched_coverage"):
        strong = primary[policy]["strong_high_risk"]
        gates[f"{policy}_no_net_strong_high_risk_increase"] = (
            strong["after_misses"] <= strong["before_misses"]
        )
    return output | {"primary_gates": gates, "passes_primary": all(gates.values())}


def run(config, output, scratch):
    if os.path.lexists(output) or not output.parent.is_dir():
        raise FitStageError("use_new_output_under_existing_parent")
    with TemporaryDirectory(prefix="e526-inputs-", dir=scratch) as root:
        work = Path(root)
        inputs, _, detector_witness = bind_inputs(config, work)
        data, lock_sha = e492.load_inputs(inputs)
        if lock_sha != binder.LOCK_SHA:
            raise ValueError("Bound data differs from E492")
        reference, provenance = verify_reference(Path(config["e492_fit"]), inputs, data)
        e503_scores = witness_scores(
            Path(config["e508_lock"]), Path(config["e503_training"]), data
        )
        fit, held, manifest = partition(data)
        split_lock = work / "forward-split.json"
        with split_lock.open("x", encoding="utf-8") as file:
            json.dump(manifest, file, sort_keys=True, allow_nan=False)
        split_sha = sha256_file(split_lock)
        support = support_gates(manifest)
        with threadpool_limits(limits=4, user_api="blas"):
            parity = replay(data, {L2: reference[L2], H1: e503_scores})
            report = {
                "experiment": "E526",
                "scope": manifest["scope"],
                "partition": manifest,
                "partition_sha256": split_sha,
                "archive_inputs": [],
                "test_inputs": [],
                "paired_family_bootstrap_draws": e492.DRAWS,
                "paired_family_bootstrap_seed": e492.SEED,
                "input_provenance": provenance
                | {
                    "e508_training_lock_sha256": E508_LOCK_SHA,
                    "e503_source_manifest_sha256": E503_MANIFEST_SHA,
                    "e503_training_witness_sha256": E503_TRAINING_SHA,
                    "detector_numeric_witness_sha256": detector_witness,
                },
                "original_grouped_oof_parity": parity,
                "support_gates": support,
                "forward_comparison": "insufficient_support",
                "passes_primary": False,
            }
            if all(support.values()):
                # Verify the on-disk split receipt before using its exact arrays.
                locked = json.loads(sealed(split_lock, split_sha).read_bytes())
                fit, held, current = partition(data)
                if json.loads(json.dumps(current)) != locked:
                    raise ValueError("Forward partition changed after sealing")
                scores, status = forward_scores(data, fit, held)
                report.update(
                    evaluate(
                        data.target[held], data.ids[held], data.families[held], scores
                    ),
                    forward_comparison="measured",
                    secondary_density_comparison=status,
                )
    encoded = json.dumps(report, allow_nan=False, sort_keys=True)
    with TemporaryDirectory(prefix=".e526-", dir=output.parent) as temp:
        staged = Path(temp) / "aggregate.json"
        staged.write_text(encoded + "\n", encoding="utf-8")
        os.link(staged, output)
    print(encoded, flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "output", "scratch"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(json.loads(args.config.read_bytes()), args.output, args.scratch)
    except (FitStageError, binder.BindingError):
        parser.exit(1, "E526 input binding or output precondition failed\n")
    except OSError as exc:
        parser.exit(1, f"E526 storage access failed with errno {exc.errno}\n")
    except (ValueError, KeyError, TypeError, AttributeError, np.linalg.LinAlgError):
        parser.exit(1, "E526 invalid input, score parity, fit or selection\n")


if __name__ == "__main__":
    main()
