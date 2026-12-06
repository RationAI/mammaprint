"""E63 short-range BEETLE support using only sealed regional probability grids."""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.compare_tcga_mask_models import (
    CONTEXT_UM,
    load_comparison,
    model_views,
    regression_counts,
)
from scripts.ml.evaluate_tcga_skrede_mask_reference import write_rows
from scripts.ml.run_tcga_beetle_mask_reference import load_manifest


RADII = (0, 8, 16)
EDGE = max(RADII)
CORE = 224
CONTEXT = 1344
RUN_PROTOCOL_SHA256 = "ac9e752709d14cc1eca083239ac2c02d3b4caf7ec25edbc3f6e57aa42df9c8ed"
E61_FIELDS_SHA256 = "9140c298fec0cd975699af991f3de25468f8538e6d1e3c512956e0b1d1599434"
E61_SKREDE_SHA256 = "07395684e46839f6b5320b77ac2b1c8a504ed9bf9fb2cd7aa2af9be497308a77"
E61_BEETLE_SHA256 = "583eff26c5d83b349ce056332f6c21551c39c60bede76724d736461758603085"
E62_THRESHOLD_LOCK_SHA256 = (
    "6c546eea96a3a3432cd22c87ed882e2612938b3297962c812b4e6f1a6610f194"
)


def interior(stack):
    return stack[..., EDGE:-EDGE, EDGE:-EDGE]


def expand(score, radius):
    pos = np.arange(-radius, radius + 1)
    disk = pos[:, None] ** 2 + pos[None, :] ** 2 <= radius**2
    return maximum_filter(
        score, footprint=disk[None, :, :], mode="constant", cval=-np.inf
    )


def fit_thresholds(labels, scores):
    positive = labels == 2
    negative = labels == 1
    npos, nneg = int(positive.sum()), int(negative.sum())
    if not npos or not nneg:
        raise ValueError("Both reference classes are required during calibration")
    values = scores[0][positive]
    needed = (95 * npos + 99) // 100
    raw_threshold = float(np.partition(values, npos - needed)[npos - needed])
    budget = int((scores[0][negative] >= raw_threshold).sum())
    thresholds = {}
    counts = {}
    for radius, grid in scores.items():
        negatives = grid[negative]
        if budget < nneg:
            index = nneg - budget - 1
            boundary = np.partition(negatives, index)[index]
            threshold = np.nextafter(boundary, np.float32(np.inf))
        else:
            threshold = np.float32(0)
        fp = int((negatives >= threshold).sum())
        if fp > budget:
            raise ValueError("Inclusive threshold would exceed the locked FP budget")
        thresholds[str(radius)] = float(threshold)
        counts[str(radius)] = fp
    if counts["0"] != budget:
        raise ValueError("No-expansion score failed to replay its own FP budget")
    return {
        "threshold_at_95_for_r0": raw_threshold,
        "max_false_positives": budget,
        "achieved_false_positives": counts,
        "positive_development_pixels": npos,
        "negative_development_pixels": nneg,
        "thresholds": thresholds,
    }


def calls_at(scores, lock):
    return {
        str(radius): grid >= lock["thresholds"][str(radius)]
        for radius, grid in scores.items()
    }


def coverage(labels, fields, cases):
    rows = []
    parts = {"pooled": list(range(len(fields)))} | cases
    parts.update({field["alias"]: [i] for i, field in enumerate(fields)})
    if len(parts) != 1 + len(cases) + len(fields):
        raise ValueError("Case and field aliases must be distinct")
    for name, ids in parts.items():
        full = labels[ids]
        crop = interior(full)
        for label in (1, 2):
            orig_n = int((full == label).sum())
            common_n = int((crop == label).sum())
            if name in cases and not common_n:
                raise ValueError(
                    f"{name} lost all reviewed pixels in one reference class"
                )
            rows.append(
                {
                    "scope": name,
                    "class": label,
                    "full": orig_n,
                    "interior": common_n,
                    "fraction_retained": common_n / orig_n if orig_n else None,
                }
            )
    return rows


def metrics(labels, calls, cases, scope):
    rows = []
    reference = calls["0"]
    groups = {"pooled": list(range(len(labels)))} | cases
    for name, ids in groups.items():
        subset = labels[ids]
        positive, negative = subset == 2, subset == 1
        npos, nneg = int(positive.sum()), int(negative.sum())
        for policy, values in calls.items():
            selected = values[ids]
            rows.append(
                {
                    "assessment": scope,
                    "case": name,
                    "policy": policy,
                    "malignant": npos,
                    "nonmalignant": nneg,
                    "sensitivity": float(selected[positive].mean()),
                    "specificity": float((~selected[negative]).mean()),
                    **regression_counts(subset, reference[ids], selected),
                }
            )
    return rows


def compare_primary(rows):
    by_key = {(row["case"], row["policy"]): row for row in rows}
    pairs = {}
    for case, policy in by_key:
        if policy != "0":
            continue
        alt = by_key[case, str(max(RADII))]
        ref = by_key[case, "0"]
        pairs[case] = {
            "delta_sensitivity": alt["sensitivity"] - ref["sensitivity"],
            "delta_specificity": alt["specificity"] - ref["specificity"],
        }
    case_pairs = [pair for name, pair in pairs.items() if name != "pooled"]
    pooled = pairs["pooled"]
    within = sum(pair["delta_sensitivity"] >= 0 for pair in case_pairs)
    min_change = min(pair["delta_sensitivity"] for pair in case_pairs)
    advance = (
        pooled["delta_sensitivity"] >= 0.02
        and pooled["delta_specificity"] >= -0.01
        and min_change >= -0.05
        and within >= (2 * len(case_pairs) + 2) // 3
    )
    return {
        "paired": pairs,
        "macro_delta": {
            metric: float(np.mean([row[metric] for row in case_pairs]))
            for metric in pooled
        },
        "cases_with_nonnegative_sensitivity": within,
        "cases": len(case_pairs),
        "min_case_sensitivity_delta": min_change,
        "meets_prespecified_advance_gate": advance,
    }


def run(args):
    os.umask(0o077)
    testing = args.mode == "replicate"
    load_manifest(args.protocol, RUN_PROTOCOL_SHA256)
    e62_cutoffs = load_manifest(args.e62_original, E62_THRESHOLD_LOCK_SHA256)
    if not testing and (
        args.e60_fields_sha256 != E61_FIELDS_SHA256
        or args.skrede_sha256 != E61_SKREDE_SHA256
        or args.beetle_sha256 != E61_BEETLE_SHA256
    ):
        raise ValueError("Only exact E61 sources may calibrate the distance thresholds")
    if testing:
        if args.e60_fields_sha256 == E61_FIELDS_SHA256:
            raise ValueError("Cannot use E61 reference as replication")
        cal = load_manifest(args.calibration, args.calibration_sha256)
        if (
            cal["source_fields_sha256"] != E61_FIELDS_SHA256
            or cal["protocol_sha256"] != RUN_PROTOCOL_SHA256
            or cal["mode"] != "calibrate"
        ):
            raise ValueError("Expected unmodified E61 calibration")
    if args.output.exists():
        raise FileExistsError(args.output)
    fields, labels, skrede, beetle = load_comparison(args)
    cases = defaultdict(list)
    for i, field in enumerate(fields):
        cases[field["case_alias"]].append(i)
    if len(cases) != (6 if testing else 4) or any(
        len(positions) != 4 for positions in cases.values()
    ):
        raise ValueError("Unexpected number of cases or fields")
    if labels.shape != (len(fields), CORE, CORE):
        raise ValueError("Unexpected regional geometry")
    if not set(np.unique(labels)) <= {0, 1, 2}:
        raise ValueError("Unexpected sparse reference class")
    coverage_rows = coverage(labels, fields, cases)
    k = CONTEXT_UM.index(CONTEXT)
    views = model_views(skrede[:, k], beetle[:, k])
    skrede_baseline = (
        interior(views[0][0]) >= e62_cutoffs["thresholds"]["skrede_tumour"]
    )
    raw = views[2][0]
    scores = {radius: interior(expand(raw, radius)) for radius in RADII}
    if not np.array_equal(scores[0], interior(raw)):
        raise ValueError("Radius zero must reproduce the unchanged score")
    labels = interior(labels)
    fit = cal["matched_budget"] if testing else fit_thresholds(labels, scores)
    evaluated = calls_at(scores, fit)
    evaluated["skrede_e62_cutoff"] = skrede_baseline
    rows = metrics(labels, evaluated, cases, args.mode)
    equal_cutoff = {
        str(radius): grid >= fit["threshold_at_95_for_r0"]
        for radius, grid in scores.items()
    }
    spillover = metrics(labels, equal_cutoff, cases, "unaltered_r0_cutoff")
    decisions = {args.mode: compare_primary(rows)}
    lopo = {}
    if not testing:
        combined = {str(r): np.empty_like(labels, dtype=bool) for r in RADII}
        for alias, held in cases.items():
            keep = np.ones(len(fields), dtype=bool)
            keep[held] = False
            lesson = fit_thresholds(
                labels[keep], {radius: grid[keep] for radius, grid in scores.items()}
            )
            held_calls = calls_at({r: grid[held] for r, grid in scores.items()}, lesson)
            for radius, values in held_calls.items():
                combined[radius][held] = values
            lopo[alias] = lesson
        crossfit = metrics(labels, combined, cases, "leave_one_e61_case_out")
        decisions["leave_one_e61_case_out"] = compare_primary(crossfit)
        rows.extend(crossfit)
    args.output.mkdir(mode=0o700)
    write_rows(args.output / "coverage.csv", coverage_rows)
    write_rows(args.output / "metrics.csv", rows + spillover)
    write_json(
        args.output / "manifest.json",
        {
            "mode": args.mode,
            "source_fields_sha256": args.e60_fields_sha256,
            "source_skrede_sha256": args.skrede_sha256,
            "source_beetle_sha256": args.beetle_sha256,
            "protocol_sha256": RUN_PROTOCOL_SHA256,
            "worker_sha256": file_digest(Path(__file__)),
            "e62_original_threshold_sha256": E62_THRESHOLD_LOCK_SHA256,
            "e61_calibration_sha256": args.calibration_sha256,
            "matched_budget": fit,
            "lopo_calibrations": lopo,
            "decisions": decisions,
            "artifacts": {
                name: file_digest(args.output / name)
                for name in ("coverage.csv", "metrics.csv")
            },
        },
    )


def self_test():
    impulse = np.zeros((2, CORE, CORE), dtype=np.float32)
    impulse[0, 110, 110] = 0.8
    for r in RADII:
        tested = expand(impulse, r)
        a, b = np.ogrid[:CORE, :CORE]
        expected = (a - 110) ** 2 + (b - 110) ** 2 <= r**2
        np.testing.assert_array_equal(tested[0] > 0, expected)
        assert not tested[1].any()
        assert interior(tested).shape == (2, 192, 192)
    labels = np.array([2, 2, 2, 1, 1, 1, 0])
    scores = {
        0: np.array([0.85, 0.8, 0.35, 0.2, 0.2, 0.55, 1], dtype=np.float32),
        8: np.array([0.9, 0.85, 0.45, 0.4, 0.5, 0.5, 1], dtype=np.float32),
    }
    fit = fit_thresholds(labels, scores)
    assert fit["max_false_positives"] == 1
    assert fit["achieved_false_positives"] == {"0": 1, "8": 0}
    assert fit["thresholds"]["8"] > 0.5
    assert calls_at(scores, fit)["8"][0]
    # A matched budget of zero disallows a negative at the largest possible input.
    zeros = fit_thresholds(
        np.array([2, 1]),
        {0: np.array([1, 0], np.float32), 8: np.array([1, 1], np.float32)},
    )
    assert zeros["thresholds"]["8"] > 1
    assert zeros["achieved_false_positives"] == {"0": 0, "8": 0}
    print("Synthetic disk, field isolation, common interior and inclusive ties passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["calibrate", "replicate", "self-test"])
    for name in (
        "protocol",
        "e62-original",
        "e60-fields",
        "skrede",
        "beetle",
        "output",
        "calibration",
    ):
        parser.add_argument(f"--{name}", type=Path)
    for name in (
        "e60-fields-sha256",
        "skrede-sha256",
        "beetle-sha256",
        "calibration-sha256",
    ):
        parser.add_argument(f"--{name}")
    args = parser.parse_args()
    if args.mode == "self-test":
        self_test()
        return
    required = (
        "protocol",
        "e62_original",
        "e60_fields",
        "skrede",
        "beetle",
        "output",
        "e60_fields_sha256",
        "skrede_sha256",
        "beetle_sha256",
    )
    if args.mode == "replicate":
        required += ("calibration", "calibration_sha256")
    missing = [name for name in required if getattr(args, name) is None]
    if missing:
        parser.error(f"Required arguments missing: {', '.join(missing)}")
    if args.mode == "calibrate" and (args.calibration or args.calibration_sha256):
        parser.error("Calibration accepts sealed E61 inputs only")
    run(args)


if __name__ == "__main__":
    main()
