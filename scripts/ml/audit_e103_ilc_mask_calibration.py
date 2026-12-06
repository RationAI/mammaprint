"""Compare sealed ILC mask rankings at matched mapped-tumor retention."""

from __future__ import annotations

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.sparse import csr_array

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.evaluate_e99_ilc_masks import (
    CONTEXT,
    EDGE_UM,
    FOOTPRINT,
    GROUPS,
    LABELS,
    MODEL_SHA,
    RECIPE,
    SPACING,
    THRESHOLD_SHA,
    annotation_scope,
    boundary_cores,
    integrated_classes,
    lock,
    read_candidate,
)


ARMS = ("beetle_total_epithelium", "skrede_tumour")
DONORS = ("ST64", "ST55")
STAGES = ("primary", *(f"boundary_{margin}um" for margin in EDGE_UM))
TARGETS = (0.95, 0.99)
AREA_EPS = 1e-8


def axis_overlap(low, high, n, cells):
    edges = np.linspace(low, high, n + 1).clip(0, cells)
    rows, columns, weights = [], [], []
    for row, (left, right) in enumerate(pairwise(edges)):
        for column in range(int(np.floor(left)), int(np.ceil(right))):
            overlap = min(right, column + 1) - max(left, column)
            if overlap > 0:
                rows.append(row)
                columns.append(column)
                weights.append(overlap / (right - left))
    return csr_array((weights, (rows, columns)), shape=(n, cells))


def independent_weights(labels, low, high, n):
    x = axis_overlap(low[0], high[0], n, labels.shape[1])
    y = axis_overlap(low[1], high[1], n, labels.shape[0])
    return {
        label: (y @ (labels == code).astype(np.float64)) @ x.T
        for label, code in LABELS.items()
    }


def load_donor(donor, names):
    sel = lock(Path(names["selection"]), names["selection_sha256"])
    pred_path = Path(names["predictions"])
    pred = lock(pred_path, names["predictions_sha256"])
    ann_path = Path(names["annotation"])
    rows, geometry, registration_sha = annotation_scope(
        ann_path, sel["annotation_manifest_sha256"], donor
    )
    by_score = {row["alias"]: row for row in pred["fields"]}
    selected = {row["alias"]: row for row in sel["selected"]}
    groups = {pair[group]: group for pair in sel["pairs"] for group in GROUPS}
    if (
        sel["donor"] != donor
        or not sel["geometry_only"]
        or sel["mode"] != "paired_primary"
        or len(sel["pairs"]) != 5
        or len(sel["selected"]) != 10
        or len(pred["fields"]) != 10
        or set(groups) != set(by_score)
        or set(groups) != set(selected)
        or registration_sha != sel["registration_receipt_sha256"]
        or sel["threshold_lock_sha256"] != THRESHOLD_SHA
        or pred["geometry_lock_sha256"] != names["selection_sha256"]
        or pred["context_recipe"] != RECIPE
        or pred["context_um"] != CONTEXT
        or pred["footprint_um"] != FOOTPRINT
        or pred["posterior_spacing_um"] != SPACING
        or any(
            pred["model_pins"][arm]["checkpoint_sha256"] != MODEL_SHA[arm]
            for arm in MODEL_SHA
        )
    ):
        raise ValueError(
            f"Sealed field roster, geometry or model pins changed for {donor}"
        )
    fields = {group: [] for group in GROUPS}
    for alias, spec in selected.items():
        check, data = read_candidate(ann_path, rows[alias], *geometry)
        entry = by_score[alias]
        relative = Path(entry["posterior_file"])
        score = pred_path.parent / relative
        if (
            check != spec
            or groups[alias] != spec["group"]
            or relative.name != str(relative)
            or not np.allclose(
                spec["center_um_xy"], entry["center_um_xy"], rtol=0, atol=1e-8
            )
            or file_digest(score) != entry["posterior_sha256"]
        ):
            raise ValueError("Locked reference geometry or posterior identity changed")
        labels, low, high = data
        cores = boundary_cores(labels, geometry[0] * geometry[-1])
        fields[groups[alias]].append((score, low, high, [labels, *cores.values()]))
    return fields, {
        "annotation_sha256": sel["annotation_manifest_sha256"],
        "registration_sha256": registration_sha,
        "selection_sha256": names["selection_sha256"],
        "prediction_manifest_sha256": names["predictions_sha256"],
        "validated_posterior_files": len(selected),
    }


def histograms(fields, arm):
    n = int(FOOTPRINT / SPACING[arm])
    scores = []
    measured = {stage: {label: [] for label in LABELS} for stage in STAGES}
    max_pixel_weight_error = max_class_area_error = 0.0
    for path, low, high, rasters in fields:
        with np.load(path, allow_pickle=False) as arrays:
            p = arrays[arm]
        if (
            p.dtype != np.float32
            or p.shape != (n, n)
            or not np.isfinite(p).all()
            or p.min() < 0
            or p.max() > 1
        ):
            raise ValueError("Unexpected sealed posterior grid")
        scores.append(p.ravel())
        for stage, labels in zip(STAGES, rasters, strict=True):
            integrals = integrated_classes(labels, low, high, n)
            independent = independent_weights(labels, low, high, n)
            for label, weight in integrals.items():
                alternate = independent[label]
                max_pixel_weight_error = max(
                    max_pixel_weight_error, float(np.max(np.abs(weight - alternate)))
                )
                max_class_area_error = max(
                    max_class_area_error,
                    abs(float(weight.sum() - alternate.sum())) * SPACING[arm] ** 2,
                )
                measured[stage][label].append(weight.ravel())
    if max_pixel_weight_error >= 1e-8 or max_class_area_error >= 1e-6:
        raise ValueError("Independent original-cell physical overlap disagrees")
    values, inverse = np.unique(np.concatenate(scores), return_inverse=True)
    masses = {
        stage: {
            label: np.bincount(
                inverse, weights=np.concatenate(weights), minlength=len(values)
            )
            * SPACING[arm] ** 2
            for label, weights in stage_weights.items()
        }
        for stage, stage_weights in measured.items()
    }
    return (
        values,
        masses,
        {
            "max_abs_single_posterior_cell_fraction_error": max_pixel_weight_error,
            "max_abs_per_field_class_physical_area_error_um2": max_class_area_error,
        },
    )


def calibrated_cutoff(scores, tumor, target):
    goal = target * tumor.sum()
    indices = np.flatnonzero(tumor > 0)[::-1]
    cumulative = np.cumsum(tumor[indices])
    position = int(np.searchsorted(cumulative, goal, side="left"))
    index = indices[position]
    prior = float(cumulative[position - 1]) if position else 0.0
    fraction = (goal - prior) / tumor[index]
    if not 0 <= fraction <= 1:
        raise ValueError("Impossible fractional threshold")
    return float(scores[index]), float(fraction)


def retention(scores, mass, cutoff, tie_fraction):
    total = float(mass.sum())
    if total < AREA_EPS:
        return {
            "map_area_um2": 0.0,
            "retained_fraction": None,
            "strict_to_inclusive": None,
        }
    index = int(np.searchsorted(scores, cutoff))
    tied = index < len(scores) and scores[index] == cutoff
    above = float(mass[index + tied :].sum())
    tie = float(mass[index]) if tied else 0.0
    return {
        "map_area_um2": total,
        "retained_fraction": (above + tie_fraction * tie) / total,
        "strict_to_inclusive": [above / total, (above + tie) / total],
    }


def class_auc(positive, negative):
    denom = float(positive.sum() * negative.sum())
    if positive.sum() < AREA_EPS or negative.sum() < AREA_EPS:
        return None
    lower_negative = np.r_[0.0, np.cumsum(negative[:-1])]
    auc = float(np.sum(positive * (lower_negative + 0.5 * negative))) / denom
    tpr = np.r_[0.0, np.cumsum(positive[::-1])] / positive.sum()
    fpr = np.r_[0.0, np.cumsum(negative[::-1])] / negative.sum()
    if abs(auc - np.trapezoid(tpr, fpr)) > 1e-11:
        raise ValueError("Weighted Mann-Whitney and trapezoidal area disagree")
    return auc


def assess(hist, cutoff, fraction):
    return {
        donor: {
            group: {
                stage: {
                    label: retention(scores, mass, cutoff, fraction)
                    for label, mass in stage_masses.items()
                }
                for stage, stage_masses in masses.items()
            }
            for group, (scores, masses, _) in donor_groups.items()
        }
        for donor, donor_groups in hist.items()
    }


def report_arm(arm, fields, threshold):
    hist = {
        donor: {
            group: histograms(group_fields, arm) for group, group_fields in data.items()
        }
        for donor, data in fields.items()
    }
    output = {
        "frozen_threshold": threshold,
        "fixed_threshold_class_retention": assess(
            hist, float(np.float32(threshold)), 1.0
        ),
        "mixed_tumor_vs_acellular_auc": {},
        "matched_tumor_retention": {},
        "physical_overlap_verification": {
            donor: {group: record[2] for group, record in donor_groups.items()}
            for donor, donor_groups in hist.items()
        },
    }
    for donor, donor_groups in hist.items():
        scores, masses, _ = donor_groups["mixed"]
        output["mixed_tumor_vs_acellular_auc"][donor] = {
            stage: class_auc(stage_masses["tumor"], stage_masses["acellular_stroma"])
            for stage, stage_masses in masses.items()
        }
        cutoffs = {}
        for target in TARGETS:
            cutoff, fraction = calibrated_cutoff(
                scores, masses["primary"]["tumor"], target
            )
            impact = assess(hist, cutoff, fraction)
            check = impact[donor]["mixed"]["primary"]["tumor"]["retained_fraction"]
            if abs(check - target) > 1e-10:
                raise ValueError(
                    "Fractional cutoff does not reproduce its diagnostic target"
                )
            cutoffs[str(target)] = {
                "cutoff": cutoff,
                "tie_fraction": fraction,
                "retention": impact,
            }
        output["matched_tumor_retention"][donor] = cutoffs
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--inputs-sha256", required=True)
    parser.add_argument("--threshold-lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = lock(args.inputs, args.inputs_sha256)
    if set(source) != set(DONORS) or args.output.exists():
        raise ValueError("Require the two sealed donors and a new output file")
    loaded = {donor: load_donor(donor, source[donor]) for donor in DONORS}
    fields = {donor: pair[0] for donor, pair in loaded.items()}
    thresholds = lock(args.threshold_lock, THRESHOLD_SHA)["thresholds"]
    write_json(
        args.output,
        {
            "experiment": "E103",
            "scope": "diagnostic calibration on two donors and unchanged cross-donor threshold transfer",
            "input_manifest_sha256": args.inputs_sha256,
            "threshold_lock_sha256": THRESHOLD_SHA,
            "sealed_sources": {donor: pair[1] for donor, pair in loaded.items()},
            "calibration_targets": TARGETS,
            "arm_results": {
                arm: report_arm(arm, fields, thresholds[arm]) for arm in ARMS
            },
        },
    )


if __name__ == "__main__":
    main()
