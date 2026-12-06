"""Replay a fixed continuous tissue-overlap rule on the twelve already-scored E193 bags."""

import argparse
import importlib.util
import json
import os
import sys
from hashlib import sha256
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml.e147_cluster_feature_contract import sealed
from scripts.ml.e180_tissue_membership_contract import block_index, native_keys


LOCK_SHA = "2e918f103644130d4c4cb9c0224f02bf06219b1c87100d8a3cdd1b041e598e5f"
SEEDS = (20261208, 20261209, 20261210)
ARMS = ("intact", "strict", "soft", *(f"soft_sham_{seed}" for seed in SEEDS))
SHAMS = ARMS[3:]


def file_json(path, checksum):
    return json.loads(sealed(path, checksum).read_bytes())


def load_private_reader(args, pins):
    if sys.flags.optimize:
        raise ValueError("The original custody seam requires Python's assertion checks")
    file = sealed(args.e193_reader, pins["E193_private_reader_sha256"])
    sealed(args.e185_reader, pins["E185_private_reader_sha256"])
    spec = importlib.util.spec_from_file_location("e201_locked_e193_reader", file)
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    if Path(lib.e185.__file__).resolve() != args.e185_reader.resolve():
        raise ValueError("The E193 private seam resolved a different training source")
    return lib


def soft_weights(overlap):
    return 1.0 - 0.5 * np.clip((0.50 - overlap) / 0.25, 0.0, 1.0)


def matched_weight_shams(weights, spatial, cohort_ordinal, bag_ordinal):
    shuffled = {name: weights.copy() for name in SHAMS}
    rng = {
        name: np.random.Generator(
            np.random.PCG64(np.random.SeedSequence([seed, cohort_ordinal, bag_ordinal]))
        )
        for name, seed in zip(SHAMS, SEEDS, strict=True)
    }
    varying = 0
    for block in np.unique(spatial):
        loc = np.flatnonzero(spatial == block)
        original = weights[loc]
        if np.any(original != original[0]):
            varying += 1
            before = np.sort(original)
            for name in SHAMS:
                reassigned = rng[name].permutation(original)
                if not np.array_equal(before, np.sort(reassigned)) or fsum(
                    original
                ) != fsum(reassigned):
                    raise ValueError(
                        "A fixed spatial control changed the original block mass"
                    )
                shuffled[name][loc] = reassigned
    return shuffled, varying


def score_weighted(
    bag, weights, slope, intercept, original64, original32, original_frozen, z, training
):
    mass = fsum(weights)
    direct = np.einsum("i,ij->j", weights, bag, optimize=False) / mass
    separate = (weights @ bag) / mass
    mean_difference = float(np.max(np.abs(direct - separate)))
    if mean_difference > 1e-10:
        raise ValueError("Weighted embedding means disagree")
    p64 = float(direct @ slope + intercept)
    p32 = float(direct.astype(np.float32).astype(np.float64) @ slope + intercept)
    alternate32 = float(
        separate.astype(np.float32).astype(np.float64) @ slope + intercept
    )
    signed_delta = fsum((weights - 1.0) * z) / mass
    unrounded = p64 - original64
    rounding = (p32 - original32) - unrounded
    if abs(unrounded - signed_delta) > 1e-10 or abs(p32 - alternate32) > 1e-10:
        raise ValueError(
            "Independent affine score or original pooling representation differs"
        )
    estimate = original_frozen + (p32 - original32 if training else unrounded)
    return estimate, {
        "maximum_independent_weighted_embedding_coordinate_error": mean_difference,
        "weighted_signed_evidence_delta_error": abs(unrounded - signed_delta),
        "weighted_float32_independent_affine_agreement_error": abs(p32 - alternate32),
        "absolute_float32_representation_effect_on_delta": abs(rounding),
        "float32_independent_means_bitwise_equal": bool(
            np.array_equal(direct.astype(np.float32), separate.astype(np.float32))
        ),
    }


def evaluate_bag(row, prior, cohort_ordinal, bag_ordinal):
    if (
        row["label"] != prior["slide_label"]
        or row["stratum"] != prior["assessment_stratum"]
    ):
        raise ValueError("The original ordered E193 selected bags differ")
    overlap = np.asarray(row["score"], dtype=np.float64)
    xy = row["xy"]
    raw = np.asarray(row["x"], dtype=np.float64)
    head, bias = row["w"], row["b"]
    base, ref, sign = row["baseline"], row["reference"], row["sign"]
    if (
        len(overlap) != prior["tiles_original"]
        or not np.isfinite(overlap).all()
        or np.any((overlap <= 0.25) | (overlap > 1.0))
        or not np.isfinite([base, ref]).all()
        or (ref >= 0) != (sign > 0)
    ):
        raise ValueError("Original production scores or sign reference changed")
    old_mean = raw.mean(axis=0, dtype=np.float64)
    score64 = float(old_mean @ head + bias)
    score32 = float(old_mean.astype(np.float32).astype(np.float64) @ head + bias)
    evidence = raw @ head
    centered = evidence - fsum(evidence) / len(evidence)
    signed_ledger = row["z"] - fsum(row["z"]) / len(row["z"])
    ledger_error = float(np.max(np.abs(centered - signed_ledger)))
    if abs(score32 - base) > 1e-10 or ledger_error > 1e-10:
        raise ValueError(
            "The original float32 baseline or exact per-tile signed ledger differs"
        )
    keep = overlap > 0.50
    if np.count_nonzero(keep) != prior["tiles_retained_by_strict"]:
        raise ValueError("Original strict row membership differs")
    training = cohort_ordinal == 0
    if training and not np.array_equal(keep, row["E180_strict_bitset"]):
        raise ValueError("Enrolled strict rows differ from the original E180 package")
    strict_mean = raw[keep].mean(axis=0, dtype=np.float64)
    if training:
        strict_delta = (
            float(strict_mean.astype(np.float32).astype(np.float64) @ head + bias)
            - score32
        )
    else:
        strict_delta = float(strict_mean @ head + bias) - score64
    expected_delta = prior["prior_strict_estimator_raw_delta"]
    if abs(strict_delta - expected_delta) > 1e-10:
        raise ValueError("Frozen strict endpoint did not reproduce")
    soft = soft_weights(overlap)
    if not np.all((soft > 0.5) & (soft <= 1.0)) or not np.all(
        soft[overlap == 0.50] == 1.0
    ):
        raise ValueError(
            "A fixed soft weight violated original coverage or equality rule"
        )
    spatial = block_index(native_keys(xy))
    shams, varying = matched_weight_shams(soft, spatial, cohort_ordinal, bag_ordinal)
    original_mass = fsum(soft)
    if any(fsum(block) != original_mass for block in shams.values()):
        raise ValueError("A spatial control changed the original total soft mass")
    predictions = {"intact": base, "strict": base + expected_delta}
    audit = {}
    for name, weights in ({"soft": soft} | shams).items():
        predictions[name], audit[name] = score_weighted(
            raw, weights, head, bias, score64, score32, base, signed_ledger, training
        )
    n = len(overlap)
    common = {
        "existing_display_ordinal": row["label"],
        "assessment_stratum": row["stratum"],
        "recorded_index_sign": "negative" if sign < 0 else "positive",
        "original_tiles": n,
        "strict_retained_tiles": int(keep.sum()),
        "soft_retained_tiles": int(np.count_nonzero(soft)),
        "original_tiles_receiving_subunit_soft_weight": int(
            np.count_nonzero(soft < 1.0)
        ),
        "exact_ties_at_0_50": int(np.count_nonzero(overlap == 0.50)),
        "strict_pool_denominator": int(keep.sum()),
        "soft_pool_denominator_and_each_exact_control": original_mass,
        "soft_absolute_mass_loss": fsum(1.0 - soft),
        "soft_weight_range": [float(soft.min()), float(soft.max())],
        "soft_effective_mass_fraction": original_mass / n,
        "same_weight_multiset_within_every_spatial_block_for_all_three_controls": True,
        "spatial_blocks_with_nonconstant_weights": varying,
    }
    base_error = abs(base - ref)
    positive = sign > 0
    old_wrong = (base >= 0) != positive
    common["arms"] = {
        name: {
            "raw_index_delta_vs_intact": after - base,
            "toward_recorded_sign": sign * (after - base),
            "absolute_index_error_delta_vs_intact": abs(after - ref) - base_error,
            "corrected_error": bool(old_wrong and (after >= 0) == positive),
            "introduced_error": bool(not old_wrong and (after >= 0) != positive),
        }
        for name, after in predictions.items()
    }
    return (
        common,
        {"predictions": predictions, "ref": ref, "sign": sign},
        audit
        | {
            "original_parity": {
                "original_float32_mean_score_error": abs(score32 - base),
                "original_strict_estimator_error": abs(strict_delta - expected_delta),
                "largest_signed_tile_ledger_error": ledger_error,
            }
        },
    )


def grouped(rows, internal):
    n = len(rows)
    truth = np.asarray([row["ref"] for row in internal])
    sign = np.asarray([row["sign"] for row in internal])
    original_tiles = sum(row["original_tiles"] for row in rows)
    mass = fsum(row["soft_pool_denominator_and_each_exact_control"] for row in rows)
    predictions = {
        name: np.asarray([row["predictions"][name] for row in internal])
        for name in ARMS
    }
    absolute = {name: np.abs(value - truth) for name, value in predictions.items()}
    incorrect = {
        name: (value >= 0) != (sign > 0) for name, value in predictions.items()
    }
    changes = {
        name: sign * (value - predictions["intact"])
        for name, value in predictions.items()
    }
    return {
        "slides": n,
        "original_tiles": original_tiles,
        "strict_retained_tiles": sum(row["strict_retained_tiles"] for row in rows),
        "soft_retained_tiles": sum(row["soft_retained_tiles"] for row in rows),
        "soft_mass_summed_over_bags": mass,
        "soft_mass_fraction_of_original_tiles": mass / original_tiles,
        "unchanged_baseline_errors": int(incorrect["intact"].sum()),
        "arms": {
            name: {
                "index_mae": float(absolute[name].mean()),
                "index_mae_change_vs_intact": float(
                    (absolute[name] - absolute["intact"]).mean()
                ),
                "mean_move_toward_recorded_sign": float(changes[name].mean()),
                "moved_toward_recorded_sign": int(np.count_nonzero(changes[name] > 0)),
                "moved_away_from_recorded_sign": int(
                    np.count_nonzero(changes[name] < 0)
                ),
                "sign_errors": int(incorrect[name].sum()),
                "corrected": int(
                    np.count_nonzero(incorrect["intact"] & ~incorrect[name])
                ),
                "introduced": int(
                    np.count_nonzero(~incorrect["intact"] & incorrect[name])
                ),
            }
            for name in ARMS
        },
        "soft_vs_each_comparator": {
            name: {
                "paired_soft_minus_comparator_mae": float(
                    (absolute["soft"] - absolute[name]).mean()
                ),
                "slides_with_lower_error_for_soft": int(
                    np.count_nonzero(absolute["soft"] < absolute[name])
                ),
                "slides_with_higher_error_for_soft": int(
                    np.count_nonzero(absolute["soft"] > absolute[name])
                ),
                "signs_corrected_by_soft": int(
                    np.count_nonzero(incorrect[name] & ~incorrect["soft"])
                ),
                "signs_introduced_by_soft": int(
                    np.count_nonzero(~incorrect[name] & incorrect["soft"])
                ),
            }
            for name in ("strict", *SHAMS)
        },
    }


def run(args):
    config = file_json(args.lock, LOCK_SHA)
    pins = config["inputs"]
    prior_lock = file_json(args.e193_lock, pins["E193_parent_lock_sha256"])
    prior = file_json(args.e193_aggregate, pins["E193_aggregate_sha256"])
    e185 = file_json(args.e185_aggregate, pins["E185_aggregate_sha256"])
    seam = load_private_reader(args, pins)
    results = {}
    for cohort, (name, reader) in enumerate(
        (
            ("training_OOF", seam.training_inputs),
            ("reused_archive_positive", seam.archived_inputs),
        )
    ):
        reference = prior["outcomes"][name]
        rows, internal, numerical = [], [], []
        with threadpool_limits(limits=4, user_api="blas"):
            for i, (current, old) in enumerate(
                zip(
                    reader(prior_lock["inputs_sha256"]),
                    reference["slide_rows"],
                    strict=True,
                )
            ):
                row, scores, audit = evaluate_bag(current, old, cohort, i)
                rows.append(row)
                internal.append(scores)
                numerical.append(audit)
        if len(rows) != 6:
            raise ValueError("The original selected cohort size changed")
        groups = {"all_selected": grouped(rows, internal)}
        for stratum in sorted({row["assessment_stratum"] for row in rows}):
            selected = [
                (r, s)
                for r, s in zip(rows, internal, strict=True)
                if r["assessment_stratum"] == stratum
            ]
            groups[stratum] = grouped(
                [r for r, _ in selected], [s for _, s in selected]
            )
        if (
            groups["all_selected"]["original_tiles"]
            != reference["complete_original_rows"]
        ):
            raise ValueError("The selected complete row support changed")
        if cohort == 0:
            previous = e185["metrics"]
            parity = {
                "all_selected": "all selected",
                "recorded-negative misses": "recorded negative",
                "recorded-positive misses": "recorded positive",
            }
            for label, alias in parity.items():
                current_delta = groups[label]["arms"]["strict"][
                    "index_mae_change_vs_intact"
                ]
                previous_delta = previous[alias]["arms"]["tissue_gt_0_50"][
                    "delta_index_mae_vs_intact"
                ]
                if abs(current_delta - previous_delta) > 1e-10:
                    raise ValueError(
                        "E185 original three-group strict score did not replay"
                    )
        sample = next(iter(numerical))
        results[name] = {
            "deidentified_bags": rows,
            "strata": groups,
            "numeric_verification_maxima": {
                arm: {
                    k: (
                        all(row[arm][k] for row in numerical)
                        if type(v) is bool
                        else max(row[arm][k] for row in numerical)
                    )
                    for k, v in sample[arm].items()
                }
                for arm in sample
            },
        }
    out = {"experiment": "E201", "analysis_lock_sha256": LOCK_SHA, "results": results}
    if (
        args.output.exists()
        or args.output.is_symlink()
        or args.output.parent.stat().st_mode & 0o077
    ):
        raise ValueError("Expected new owner-only output")
    with TemporaryDirectory(prefix=".e201-", dir=args.output.parent) as temp:
        dest = Path(temp) / "aggregate.json"
        dest.write_text(
            json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        dest.rename(args.output)
    print(sha256(args.output.read_bytes()).hexdigest())


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "e193-lock",
        "e193-aggregate",
        "e193-reader",
        "e185-aggregate",
        "e185-reader",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
