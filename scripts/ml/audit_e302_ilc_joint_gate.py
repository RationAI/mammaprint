"""Calibrate and assess sealed same-support Serra ILC joint mask policies."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts.ml.audit_e103_ilc_mask_calibration import (
    ARMS,
    DONORS,
    calibrated_cutoff,
    independent_weights,
    load_donor,
)
from scripts.ml.audit_e106_ilc_cutoff_transfer import direct_retention
from scripts.ml.evaluate_e99_ilc_masks import FOOTPRINT, SPACING, integrated_classes


LOCK_SHA = "85372b5bc0f3d3134c380b9713996e6bb828e104fa8bfce95a0f265bb2308640"
HELD_BASELINE_SHA = "cb762bd7fecc18c33dff7e8f614bbe3ddd822b2e68c40852d56a52d394a80b25"
TARGETS = (0.95, 0.99)
JOINT = {"and": np.minimum, "or": np.maximum}
LABELS = ("tumor", "acellular_stroma", "cellular_stroma", "in_situ")
STAGES = ("primary", "boundary_5um")
SIDE = int(FOOTPRINT / SPACING[ARMS[0]])
CELL_AREA = SPACING[ARMS[0]] ** 2


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(payload):
    return sha256(payload).hexdigest()


def read(path, pin):
    raw = path.read_bytes()
    check(digest(raw) == pin, "Locked source changed")
    return json.loads(raw)


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def score_fields(fields, prior, include_secondary):
    baseline_points = {arm: prior["model_cutoffs"][arm]["targets"] for arm in ARMS}
    starts = [baseline_points[arm]["0.99"]["cutoff"] for arm in ARMS]
    widths = [
        baseline_points[arm]["0.95"]["cutoff"] - start
        for arm, start in zip(ARMS, starts, strict=True)
    ]
    check(
        all(width > 0 for width in widths), "Source scaling must be strictly monotone"
    )
    for path, low, high, rasters in fields:
        channels = []
        with np.load(path, allow_pickle=False) as arrays:
            for arm in ARMS:
                raw = arrays[arm]
                size = int(FOOTPRINT / SPACING[arm])
                check(
                    raw.dtype == np.float32
                    and raw.shape == (size, size)
                    and np.all(np.isfinite(raw) & (raw >= 0) & (raw <= 1)),
                    "Raw posterior grid changed",
                )
                factor = SIDE // size
                check(factor * size == SIDE, "Posterior boundaries do not nest")
                channels.append(raw.repeat(factor, axis=0).repeat(factor, axis=1))
        normalized = [
            (raw.astype(float) - start) / width
            for raw, start, width in zip(channels, starts, widths, strict=True)
        ]
        scores = {arm: raw.ravel() for arm, raw in zip(ARMS, channels, strict=True)}
        scores.update(
            {name: combine(*normalized).ravel() for name, combine in JOINT.items()}
        )
        stages = STAGES if include_secondary else STAGES[:1]
        weights = {}
        maximum_error = 0.0
        for i, stage in enumerate(stages):
            labels = rasters[i]
            exact = integrated_classes(labels, low, high, SIDE)
            alternate = independent_weights(labels, low, high, SIDE)
            maximum_error = max(
                maximum_error,
                max(
                    float(np.max(np.abs(exact[label] - alternate[label])))
                    for label in LABELS
                ),
            )
            weights[stage] = {
                label: (exact[label] * CELL_AREA).ravel() for label in LABELS
            }
        check(maximum_error < 1e-8, "Independent overlap calculation disagrees")
        yield scores, weights, maximum_error


def calibrate(args, protocol, baseline):
    inputs = read(args.sources, protocol["source_input_manifest_sha256"])
    check(set(inputs) == set(DONORS), "Calibration admits only the two source donors")
    joined = {policy: ([], []) for policy in JOINT}
    donors = []
    for donor in DONORS:
        groups, receipt = load_donor(donor, inputs[donor])
        check(receipt == baseline["source_receipts"][donor], "A source lineage changed")
        sections = list(
            score_fields(groups["mixed"], baseline, include_secondary=False)
        )
        tumor = np.concatenate([w["primary"]["tumor"] for _, w, _ in sections])
        keep = tumor > 0
        area = tumor[keep]
        check(area.sum() > 0, "A source has no mapped tumor")
        normalized = area / (2 * area.sum())
        for policy, (raw, mass) in joined.items():
            raw.append(np.concatenate([s[policy] for s, _, _ in sections])[keep])
            mass.append(normalized)
        donors.append(
            {"public_donor": donor, "mapped_tumor_area_um2": float(area.sum())}
        )
    result = {
        "experiment": "E302",
        "protocol_sha256": LOCK_SHA,
        "source_donors": donors,
        "held_reads": 0,
        "policies": {},
    }
    for policy, (raw, mass) in joined.items():
        scores = np.concatenate(raw)
        weights = np.concatenate(mass)
        values, bins = np.unique(scores, return_inverse=True)
        aggregated = np.bincount(bins, weights=weights, minlength=len(values))
        rules = {}
        for target in TARGETS:
            cutoff, tie = calibrated_cutoff(values, aggregated, target)
            per_source = [
                direct_retention(s, m, cutoff, tie)
                for s, m in zip(raw, mass, strict=True)
            ]
            check(abs(np.mean(per_source) - target) < 1e-10, "Unmatched calibration")
            native = {}
            for arm in ARMS:
                points = baseline["model_cutoffs"][arm]["targets"]
                start = points["0.99"]["cutoff"]
                native[arm] = start + cutoff * (points["0.95"]["cutoff"] - start)
            rules[str(target)] = {
                "cutoff": cutoff,
                "tie_fraction": tie,
                "source_retention": per_source,
                "interpretable_raw_channel_thresholds": native,
            }
        result["policies"][policy] = rules
    write(args.output, result)


def assess(args, protocol, baseline):
    frozen = read(args.calibration, args.calibration_sha256)
    check(
        frozen["protocol_sha256"] == LOCK_SHA and frozen["held_reads"] == 0,
        "The source-only cutoff seal changed",
    )
    held = protocol["held_source_receipts"]
    inputs = {
        "annotation": str(args.annotation),
        "selection": str(args.selection),
        "selection_sha256": held["selection_sha256"],
        "predictions": str(args.predictions),
        "predictions_sha256": held["prediction_manifest_sha256"],
    }
    groups, receipt = load_donor(protocol["held"], inputs)
    check(receipt == held, "The original held geometry and posterior pins changed")
    rules = {
        **{arm: baseline["model_cutoffs"][arm]["targets"] for arm in ARMS},
        **frozen["policies"],
    }
    summary = {}
    overlap_error = 0.0
    for group, fields in groups.items():
        running = {
            stage: {label: np.zeros(2 + len(rules) * len(TARGETS)) for label in LABELS}
            for stage in STAGES
        }
        for scores, weights, field_error in score_fields(
            fields, baseline, include_secondary=True
        ):
            overlap_error = max(overlap_error, field_error)
            for stage, classes in weights.items():
                for label in LABELS:
                    running[stage][label][0] += classes[label].sum()
                    running[stage][label][1] += classes[label].sum() > 1e-8
            i = 2
            for policy, targets in rules.items():
                values = scores[policy]
                for target in TARGETS:
                    rule = targets[str(target)]
                    weight = (values > rule["cutoff"]).astype(float)
                    weight += (values == rule["cutoff"]) * rule["tie_fraction"]
                    for stage, classes in weights.items():
                        for label in LABELS:
                            running[stage][label][i] += np.sum(classes[label] * weight)
                    i += 1
        summary[group] = {}
        for stage, classes in running.items():
            summary[group][stage] = {}
            for label, totals in classes.items():
                area = totals[0]
                estimates = {}
                for i, policy in enumerate(rules):
                    estimates[policy] = {
                        str(target): float(totals[2 + 2 * i + j] / area)
                        if area >= 1e-8
                        else None
                        for j, target in enumerate(TARGETS)
                    }
                summary[group][stage][label] = {
                    "mapped_area_um2": float(area),
                    "fields_with_support": int(totals[1]),
                    "retention": estimates,
                }
    original = read(args.held_baseline, HELD_BASELINE_SHA)
    balance = verify_baseline(summary, original)
    write(
        args.output,
        {
            "experiment": "E302",
            "protocol_sha256": LOCK_SHA,
            "calibration_sha256": args.calibration_sha256,
            "held_donor": protocol["held"],
            "held_fields_per_group": {k: len(v) for k, v in groups.items()},
            "legacy_retention_max_difference": balance,
            "overlap_cell_fraction_max_difference": overlap_error,
            "results": summary,
        },
    )


def verify_baseline(summary, original):
    historical = original["prospective_area_retention"]
    errors = []
    for group, stages in summary.items():
        for stage, classes in stages.items():
            for label, row in classes.items():
                if row["mapped_area_um2"] < 1e-8:
                    continue
                for arm in ARMS:
                    for target in TARGETS:
                        old = historical[arm][str(target)]["mapped_retention"][group][
                            stage
                        ][label]["retained_fraction"]
                        errors.append(abs(old - row["retention"][arm][str(target)]))
    check(max(errors) < 1e-8, "Common-grid single-channel legacy parity failed")
    return max(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("calibrate", "assess"), required=True)
    for name in (
        "lock",
        "baseline",
        "sources",
        "calibration",
        "annotation",
        "selection",
        "predictions",
        "held-baseline",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--calibration-sha256")
    args = parser.parse_args()
    protocol = read(args.lock, LOCK_SHA)
    baseline = read(args.baseline, protocol["baseline_e106_cutoff_lock_sha256"])
    if args.stage == "calibrate":
        calibrate(args, protocol, baseline)
    else:
        assess(args, protocol, baseline)


if __name__ == "__main__":
    main()
