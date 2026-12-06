"""Fit source-only affine whole-tile weights and replay the locked Serra reference."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts.ml.audit_e302_ilc_joint_gate import (
    ARMS,
    DONORS,
    LABELS,
    LOCK_SHA,
    TARGETS,
    check,
    read,
    write,
)
from scripts.ml.audit_e306_serra_l2_tiles import POLICIES, load_donor, tile_rows


SOURCE_HARD_SHA = "9b9c93d141e77fa220a0d5457dd53ecaff5f7789b6d394d0640532e3feb86576"
HELD_HARD_SHA = "235efebd92b91368791e24ed5675e5fbba7b78dd4c4313ba8758a26966fb749c"
TOLERANCE = 1e-10
STROMA = ("acellular_stroma", "cellular_stroma")


def class_weight(rows, label, weights):
    area = np.array([row["areas"][label] for row in rows])
    return float(np.dot(area, weights) / area.sum()) if area.sum() > 1e-8 else None


def source_tile_rows(args, protocol, baseline):
    inputs = read(args.sources, protocol["source_input_manifest_sha256"])
    check(set(inputs) == set(DONORS), "Expected only original source donors")
    result = {}
    for donor in DONORS:
        groups, receipt = load_donor(donor, inputs[donor])
        check(receipt == baseline["source_receipts"][donor], "Source lineage changed")
        rows = tile_rows({"mixed": groups["mixed"]}, baseline)["mixed"]
        check(len(rows) == 5, "The original source mixed fields changed")
        result[donor] = rows
    return result


def independent_source_mean(hard, arm):
    """Recover the same mean from the E306 cumulative tumor masses at exact scores."""
    options = hard["source_attainable_states"][arm]
    cumulative = np.array([option["source_retention_by_donor"] for option in options])
    score_masses = np.diff(cumulative, axis=0, prepend=0.0)
    scores = np.array([option["cutoff_inclusive"] for option in options])
    check(
        np.allclose(cumulative[-1], 1, atol=TOLERANCE), "Incomplete hard source curve"
    )
    return score_masses.T @ scores


def calibrate(args, protocol, baseline, hard):
    sources = source_tile_rows(args, protocol, baseline)
    fits = {}
    for arm in ARMS:
        by_donor = [
            class_weight(rows, "tumor", [row["scores"][arm] for row in rows])
            for rows in sources.values()
        ]
        check(
            all(val is not None and 0 <= val <= 1 for val in by_donor),
            "Invalid source score",
        )
        check(
            np.allclose(
                by_donor, independent_source_mean(hard, arm), atol=TOLERANCE, rtol=0
            ),
            "Cached tumor-weighted score fails the original cumulative source check",
        )
        loss = 1 - np.array(by_donor)
        fits[arm] = {
            "raw_tumor_weighted_score": dict(zip(DONORS, by_donor, strict=True))
        }
        for target in TARGETS:
            denominator = float(loss.mean())
            strength = (1 - target) / denominator if denominator > 0 else None
            if strength is None or not 0 <= strength <= 1:
                fits[arm][str(target)] = {"eligible": False, "lambda": strength}
                continue
            achieved = 1 - strength * loss
            check(
                abs(achieved.mean() - target) < TOLERANCE, "Source calibration failed"
            )
            fits[arm][str(target)] = {
                "eligible": True,
                "lambda": strength,
                "source_mean": float(achieved.mean()),
                "source_by_donor": dict(zip(DONORS, achieved.tolist(), strict=True)),
            }
    write(args.output, {"experiment": "E314", "held_reads": 0, "source_fits": fits})


def relative(rows, weights):
    classes = {label: class_weight(rows, label, weights) for label in LABELS}
    tumor = classes["tumor"]
    return {
        "relative_weights": {label: classes[label] for label in ("tumor", *STROMA)},
        "tumor_minus_stroma_pp": {
            label: 100 * (tumor - classes[label])
            if tumor is not None and classes[label] is not None
            else None
            for label in STROMA
        },
    }


def assess(args, protocol, baseline, source_hard):
    fitted = read(args.calibration, args.calibration_sha256)
    check(
        fitted["experiment"] == "E314" and fitted["held_reads"] == 0,
        "Missing source-only seal",
    )
    held_hard = read(args.held_hard, HELD_HARD_SHA)
    pins = protocol["held_source_receipts"]
    inputs = {
        "annotation": str(args.annotation),
        "selection": str(args.selection),
        "selection_sha256": pins["selection_sha256"],
        "predictions": str(args.predictions),
        "predictions_sha256": pins["prediction_manifest_sha256"],
    }
    groups, receipt = load_donor(protocol["held"], inputs)
    check(receipt == pins, "Held field lineage changed")
    outcomes = {}
    for group, rows in tile_rows(groups, baseline).items():
        check(len(rows) == 5, "The original held tile count changed")
        existing = held_hard["results"][group]
        area = {label: sum(row["areas"][label] for row in rows) for label in LABELS}
        check(
            all(
                abs(value - existing["mapped_area_um2"][k]) < 1e-6
                for k, value in area.items()
            ),
            "E306 class area replay failed",
        )
        result = {"tiles": len(rows), "mapped_area_um2": area}
        for target in TARGETS:
            point = str(target)
            fitted_target = {"uniform": relative(rows, np.full(len(rows), target))}
            for arm in ARMS:
                fit = fitted["source_fits"][arm][point]
                if fit["eligible"]:
                    weights = [
                        1 - fit["lambda"] * (1 - row["scores"][arm]) for row in rows
                    ]
                    fitted_target[arm] = relative(rows, weights)
            result[point] = fitted_target
        hard_summary = {}
        for policy in POLICIES:
            rules = source_hard["operating_points"][policy]
            rule = rules["0.99"]
            check(
                rule == rules["0.95"]
                and abs(rule["source_retention_after"] - 1) < TOLERANCE,
                "Hard rules do not collapse to the same achieved source point",
            )
            keep = [row["scores"][policy] >= rule["cutoff_inclusive"] for row in rows]
            expected = existing["operating_points"][policy]["0.99"]
            check(
                sum(keep) == expected["retained_whole_tiles"]
                and all(
                    abs(
                        sum(
                            row["areas"][k]
                            for row, yes in zip(rows, keep, strict=True)
                            if yes
                        )
                        - value
                    )
                    < 1e-6
                    for k, value in expected["whole_tile_retained_area_um2"].items()
                ),
                "E306 hard membership did not replay",
            )
            hard_summary[policy] = {
                "source_achieved": 1.0,
                "retained_tiles": sum(keep),
                **relative(rows, keep),
            }
        result["hard_e306"] = hard_summary
        outcomes[group] = result
    write(
        args.output,
        {
            "experiment": "E314",
            "held_donor": protocol["held"],
            "source_calibration_sha256": args.calibration_sha256,
            "source_fits": fitted["source_fits"],
            "e306_source_sha256": SOURCE_HARD_SHA,
            "e306_held_sha256": HELD_HARD_SHA,
            "held": outcomes,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("calibrate", "assess"), required=True)
    for name in (
        "protocol",
        "baseline",
        "sources",
        "source-hard",
        "held-hard",
        "calibration",
        "annotation",
        "selection",
        "predictions",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--calibration-sha256")
    args = parser.parse_args()
    protocol = read(args.protocol, LOCK_SHA)
    baseline = read(args.baseline, protocol["baseline_e106_cutoff_lock_sha256"])
    hard = read(args.source_hard, SOURCE_HARD_SHA)
    if args.stage == "calibrate":
        calibrate(args, protocol, baseline, hard)
    else:
        assess(args, protocol, baseline, hard)


if __name__ == "__main__":
    main()
