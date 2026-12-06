"""Lock equal-donor ILC operating points and assess untouched native field pairs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.audit_e103_ilc_mask_calibration import (
    AREA_EPS,
    ARMS,
    DONORS,
    STAGES,
    TARGETS,
    calibrated_cutoff,
    class_auc,
    histograms,
    load_donor,
    retention,
)
from scripts.ml.audit_ilc_replication import (
    FILES,
    finite,
    rank_summary,
    read_fields,
)
from scripts.ml.evaluate_e99_ilc_masks import GROUPS, THRESHOLD_SHA, lock


HELD = "ST43"


def pooled_tumor_mass(hist):
    centers = np.unique(np.concatenate([hist[donor][0] for donor in DONORS]))
    combined = np.zeros(len(centers))
    totals = {}
    for donor in DONORS:
        values, masses, _ = hist[donor]
        area = masses["primary"]["tumor"]
        totals[donor] = float(area.sum())
        if totals[donor] <= 0:
            raise ValueError(f"No mapped training tumor support for {donor}")
        index = np.searchsorted(centers, values)
        combined[index] += (area / totals[donor]) / len(DONORS)
    np.testing.assert_allclose(combined.sum(), 1, atol=1e-14, rtol=0)
    return centers, combined, totals


def direct_retention(values, mass, cutoff, tie):
    if mass.sum() == 0:
        return None
    return float(
        (mass[values > cutoff].sum() + tie * mass[values == cutoff].sum()) / mass.sum()
    )


def compile_cutoffs(args):
    inputs = lock(args.inputs, args.inputs_sha256)
    legacy = lock(args.e61, THRESHOLD_SHA)["thresholds"]
    if set(inputs) != set(DONORS):
        raise ValueError("Cutoff derivation admits only the two sealed source donors")
    source_pairs, source_receipts = {}, {}
    for donor in DONORS:
        data, receipt = load_donor(donor, inputs[donor])
        source_pairs[donor], source_receipts[donor] = data["mixed"], receipt
    rules = {}
    for arm in ARMS:
        hist = {donor: histograms(source_pairs[donor], arm) for donor in DONORS}
        values, equal_weight, totals = pooled_tumor_mass(hist)
        points = {}
        for target in TARGETS:
            cutoff, tie = calibrated_cutoff(values, equal_weight, target)
            sources = {
                donor: direct_retention(score, masses["primary"]["tumor"], cutoff, tie)
                for donor, (score, masses, _) in hist.items()
            }
            modeled = direct_retention(values, equal_weight, cutoff, tie)
            separate = float(np.mean(list(sources.values())))
            np.testing.assert_allclose([modeled, separate], target, atol=1e-11, rtol=0)
            points[str(target)] = {
                "cutoff": cutoff,
                "cutoff_float32_hex": np.float32(cutoff).tobytes().hex(),
                "tie_fraction": tie,
                "equal_weight_retention": modeled,
                "equal_weight_retention_strict_to_inclusive": retention(
                    values, equal_weight, cutoff, tie
                )["strict_to_inclusive"],
                "source_retention_by_donor": sources,
            }
        rules[arm] = {"mapped_tumor_area_um2_by_source": totals, "targets": points}
    write_json(
        args.output,
        {
            "experiment": "E106",
            "schema_version": 1,
            "held_donor": HELD,
            "cutoff_source_donors_in_order": DONORS,
            "calibration_inputs_sha256": args.inputs_sha256,
            "source_receipts": source_receipts,
            "target_tumor_retentions": TARGETS,
            "source_fields_per_donor": 5,
            "source_weight": "original mixed-square mapped tumor area, normalized to 0.5 per donor",
            "rule": "retain scores strictly above the cutoff and assign the exact same prescribed fractional weight to all equality ties",
            "calibration_reads_of_held_donor": 0,
            "primary": "unchanged rule applied to all five fixed mixed and five fixed stroma-only ST43 score squares, with mapped-area pooling",
            "prespecified_report": "absolute achieved tumor rate and source-target difference, mixed and control cellular/acellular retention, E61 comparator, continuous regional and field ranking, and unchanged 5 and 10 um boundary sensitivity with mapped-area support",
            "analysis_code_sha256_at_cutoff_lock": file_digest(Path(__file__)),
            "legacy_e61_threshold_sha256": THRESHOLD_SHA,
            "legacy_e61_thresholds": legacy,
            "model_cutoffs": rules,
        },
    )


def retained_classes(groups, cutoff, tie, by_field=None):
    measured = {}
    max_error = 0.0
    for group, (scores, weighted, _) in groups.items():
        measured[group] = {}
        for stage, classes in weighted.items():
            measured[group][stage] = {}
            for label, mass in classes.items():
                result = retention(scores, mass, cutoff, tie)
                if mass.sum() >= AREA_EPS:
                    direct = direct_retention(scores, mass, cutoff, tie)
                    max_error = max(
                        max_error, abs(direct - result["retained_fraction"])
                    )
                if by_field is not None:
                    fields = [
                        direct_retention(p, w[stage][label], cutoff, tie)
                        for p, w, _ in by_field[group]
                        if w[stage][label].sum() >= AREA_EPS
                    ]
                    result["supporting_fields"] = len(fields)
                    result["equal_field_retained_fraction"] = (
                        float(np.mean(fields)) if fields else None
                    )
                measured[group][stage][label] = result
    if max_error > 1e-12:
        raise ValueError(
            "Direct strict-plus-tie replay differs from histogram retention"
        )
    return measured, max_error


def regional_rank(mixed, field_hist):
    comparison = {}
    for stage, classes in mixed[1].items():
        comparison[stage] = {}
        for label in ("cellular_stroma", "acellular_stroma"):
            auc = class_auc(classes["tumor"], classes[label])
            per_field = [
                class_auc(weights[stage]["tumor"], weights[stage][label])
                for _, weights, _ in field_hist
            ]
            available = [value for value in per_field if value is not None]
            comparison[stage][label] = {
                "mapped_area_auroc": auc,
                "mean_within_field_auroc": float(np.mean(available))
                if available
                else None,
                "supported_mixed_fields": len(available),
            }
    return comparison


def verify_legacy(rule_retention, rows, groups, arm):
    max_error = 0.0
    for group, stages in rule_retention.items():
        for stage, labels in stages.items():
            relevant = [
                rows[stage][field, arm] for field in groups if groups[field] == group
            ]
            for label, result in labels.items():
                source_area = sum(
                    finite(row, f"{label}_map_area_um2") for row in relevant
                )
                if abs(source_area - result["map_area_um2"]) > 1e-6:
                    raise ValueError(
                        "The legacy audit uses different class-area geometry"
                    )
                if source_area < AREA_EPS:
                    continue
                expected = (
                    sum(finite(row, f"{label}_retained_area_um2") for row in relevant)
                    / source_area
                )
                max_error = max(max_error, abs(expected - result["retained_fraction"]))
    if max_error > 1e-9:
        raise ValueError("The E61 legacy result does not replay")
    return max_error


def assess_transfer(args):
    rules = lock(args.cutoff_lock, args.cutoff_lock_sha256)
    selection = lock(args.selection, args.selection_sha256)
    legacy_report = lock(args.fixed_results / "report.json", args.fixed_report_sha256)
    if (
        rules["experiment"] != "E106"
        or rules["held_donor"] != HELD
        or rules["cutoff_source_donors_in_order"] != list(DONORS)
        or rules["target_tumor_retentions"] != list(TARGETS)
        or rules["legacy_e61_threshold_sha256"] != THRESHOLD_SHA
        or rules["calibration_reads_of_held_donor"] != 0
        or set(rules["model_cutoffs"]) != set(ARMS)
        or selection["replication_experiment"] != "E106"
        or selection["prospective_cutoff_lock_sha256"] != args.cutoff_lock_sha256
        or legacy_report["donor"] != HELD
        or legacy_report["replication_experiment"] != "E106"
        or legacy_report["selection_sha256"] != args.selection_sha256
        or legacy_report["prediction_sha256"] != args.predictions_sha256
        or legacy_report["threshold_sha256"] != THRESHOLD_SHA
    ):
        raise ValueError(
            "Prospective lock, registered selection and legacy replay differ"
        )
    fields, provenance = load_donor(
        HELD,
        {
            "annotation": str(args.annotation),
            "selection": str(args.selection),
            "selection_sha256": args.selection_sha256,
            "predictions": str(args.predictions),
            "predictions_sha256": args.predictions_sha256,
        },
    )
    groups = {pair[group]: group for pair in selection["pairs"] for group in GROUPS}
    rows = {
        stage: read_fields(args.fixed_results / FILES[stage], groups)
        for stage in STAGES
    }
    legacy_comparisons, prospective, ranking, numerical = {}, {}, {}, {}
    for arm, legacy_cutoff in rules["legacy_e61_thresholds"].items():
        aggregate = {
            group: histograms(group_fields, arm)
            for group, group_fields in fields.items()
        }
        by_field = {
            group: [histograms([spec], arm) for spec in group_fields]
            for group, group_fields in fields.items()
        }
        legacy_comparisons[arm], legacy_max = retained_classes(
            aggregate, float(np.float32(legacy_cutoff)), 1.0, by_field
        )
        e61_error = verify_legacy(legacy_comparisons[arm], rows, groups, arm)
        ranking[arm] = regional_rank(aggregate["mixed"], by_field["mixed"])
        numerical[arm] = {
            "legacy_direct_replay_max_abs_error": legacy_max,
            "legacy_e61_reference_max_abs_error": e61_error,
        }
        if arm not in ARMS:
            continue
        prospective[arm] = {}
        for target in TARGETS:
            point = rules["model_cutoffs"][arm]["targets"][str(target)]
            cutoff, tie = point["cutoff"], point["tie_fraction"]
            if (
                np.float32(cutoff).tobytes().hex() != point["cutoff_float32_hex"]
                or not 0 <= tie <= 1
            ):
                raise ValueError(
                    "Prespecified operating point has invalid precision or tie fraction"
                )
            retention_table, err = retained_classes(aggregate, cutoff, tie, by_field)
            held_tumor = retention_table["mixed"]["primary"]["tumor"][
                "retained_fraction"
            ]
            prospective[arm][str(target)] = {
                "target": target,
                "cutoff": cutoff,
                "tie_fraction": tie,
                "held_tumor_delta_from_target": held_tumor - target,
                "held_tumor_meets_source_target": held_tumor >= target,
                "mapped_retention": retention_table,
                "direct_fractional_replay_max_abs_error": err,
            }
    write_json(
        args.output,
        {
            "experiment": "E106",
            "status": "completed_exact_prospective_transfer",
            "held_donor": HELD,
            "independent_held_donors": 1,
            "pairs": len(selection["pairs"]),
            "fields": len(groups),
            "scope": "area-weighted original QuPath class retention and within-donor score ranking in selected registered fields",
            "cutoff_lock_sha256": args.cutoff_lock_sha256,
            "legacy_fixed_report_sha256": args.fixed_report_sha256,
            "held_input_receipt": provenance,
            "held_analysis_worker_sha256": file_digest(Path(__file__)),
            "legacy_e61_mapped_retention": legacy_comparisons,
            "prospective_area_retention": prospective,
            "mixed_within_donor_regional_ranking": ranking,
            "whole_field_ranking_descriptive": rank_summary(
                rows["primary"], selection["pairs"]
            ),
            "numerical_replay": numerical,
            "held_cutoff_recalibrated": False,
            "patient_level_model_performance_measured": False,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    compile_parser = subparsers.add_parser("compile")
    compile_parser.add_argument("--inputs", type=Path, required=True)
    compile_parser.add_argument("--inputs-sha256", required=True)
    compile_parser.add_argument("--e61", type=Path, required=True)
    compile_parser.add_argument("--output", type=Path, required=True)
    assess_parser = subparsers.add_parser("assess")
    for flag in (
        "annotation",
        "selection",
        "predictions",
        "cutoff-lock",
        "fixed-results",
        "output",
    ):
        assess_parser.add_argument(f"--{flag}", type=Path, required=True)
    for flag in ("selection", "predictions", "cutoff-lock", "fixed-report"):
        assess_parser.add_argument(f"--{flag}-sha256", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    {"compile": compile_cutoffs, "assess": assess_transfer}[args.action](args)


if __name__ == "__main__":
    main()
