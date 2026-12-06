"""Re-score the sealed E116 public candidates at equal false-positive and rank budgets."""

import argparse
import json
import math
import os
from itertools import groupby, pairwise
from pathlib import Path
from statistics import median

from scripts.ml import audit_e107_mitosis_points as matcher
from scripts.ml import audit_e109_midog_whole_rois as e109
from scripts.ml import audit_e116_public_detector_blur as e116
from scripts.ml import run_e109_nakamura_roi as detector
from scripts.ml import run_e116_public_detector_blur as inference


E116_RESULT_SHA = "c85871a02f3e80e2ddbbd88d764e1416860f8f7557ba7eebc1ed04a4a8e3a9f7"
FP_BUDGETS = (0, 1, 2, 4, 8)
RANK_COUNTS = (1, 2, 4, 8, 16, 24, 32)
ORIGINAL = "original"


def points_in_roi(rows, region):
    return [
        matcher.Point(x, y, index, confidence)
        for index, (_, _, x, y, confidence) in enumerate(rows, 2)
        if 0 <= x < region.size[0] and 0 <= y < region.size[1]
    ]


def summarize_point(region, labels, points):
    raw = matcher.evaluate_roi(region, labels, points, 0, ">")
    gap = e109.verify_case(points, labels, region.mpp, raw)
    return {
        "accepted": len(points),
        "tp": raw["tp"],
        "fp": raw["fp"],
        "recall": raw["recall"],
        "precision": raw["precision"],
        "hard_negative_hits": raw["fp_on_expert_hard_negative"],
        "matched_references": sorted(
            row["reference_csv_row"] for row in raw["true_positive_matches"]
        ),
        "independent_match_maximum_disagreement_um": gap,
    }


def rank_prefixes(region, labels, points):
    if any(first.value < second.value for first, second in pairwise(points)):
        raise ValueError("The published post-suppression point order is not descending")
    prefixes = [summarize_point(region, labels, []) | {"last_score": None}]
    accepted = []
    tie_groups = 0
    for score, group in groupby(points, key=lambda point: point.value):
        size = len(accepted)
        accepted.extend(group)
        prefixes.append(
            summarize_point(region, labels, accepted) | {"last_score": score}
        )
        tie_groups += len(accepted) - size > 1
    if any(a["tp"] > b["tp"] or a["fp"] > b["fp"] for a, b in pairwise(prefixes)):
        raise ValueError("An exact ranked prefix count must not decrease")
    return prefixes, tie_groups


def at_budget(prefixes, limit):
    return max(
        (row for row in prefixes if row["fp"] <= limit),
        key=lambda row: (row["tp"], -row["fp"], -row["accepted"]),
    )


def point_summary(row):
    return {key: row[key] for key in ("accepted", "tp", "fp", "hard_negative_hits")}


def paired(before, after):
    old, new = set(before["matched_references"]), set(after["matched_references"])
    return {
        "shared": len(old & new),
        "original_only": len(old - new),
        "blur_only": len(new - old),
    }


def group_area(prefixes):
    return sum(
        (b["recall"] - a["recall"]) * b["precision"] for a, b in pairwise(prefixes)
    )


def physical_distance(lhs, rhs, mpp):
    return math.hypot((lhs.x - rhs.x) * mpp[0], (lhs.y - rhs.y) * mpp[1])


def common_reference_ranks(region, references, points_by_arm):
    radius = matcher.RADIUS_UM
    rank_groups = {
        arm: {
            score: last_rank
            for last_rank, score in enumerate((p.value for p in points), 1)
        }
        for arm, points in points_by_arm.items()
    }
    snapshots = []
    ambiguous = 0
    for reference in references:
        if reference.value != "mitosis":
            continue
        if any(
            reference.row != other.row
            and physical_distance(reference, other, region.mpp) <= 2 * radius
            for other in references
        ):
            ambiguous += 1
            continue
        ranks = {
            arm: next(
                (
                    rank_groups[arm][p.value]
                    for p in points
                    if physical_distance(reference, p, region.mpp) <= radius
                ),
                None,
            )
            for arm, points in points_by_arm.items()
        }
        if all(value is not None for value in ranks.values()):
            snapshots.append({"reference_csv_row": reference.row, "ranks": ranks})
    differences = {}
    for arm in e116.ARMS[1:]:
        values = [row["ranks"][arm] - row["ranks"][ORIGINAL] for row in snapshots]
        differences[arm] = {
            "earlier": sum(value < 0 for value in values),
            "same": sum(value == 0 for value in values),
            "later": sum(value > 0 for value in values),
            "median_rank_change": median(values) if values else None,
        }
    return {
        "reference_disks_excluded_due_to_overlap": ambiguous,
        "positive_references_with_common_spatial_support": len(snapshots),
        "paired_earliest_eligible_rank": differences,
    }, snapshots


def compare_donor(region, labels, sources):
    traces, groups, post_points, coverage, fixed = {}, {}, {}, {}, {}
    for arm, (pre, post) in sources.items():
        post_points[arm] = points_in_roi(post, region)
        pre_points = points_in_roi(pre, region)
        traces[arm], groups[arm] = rank_prefixes(region, labels, post_points[arm])
        cutoff_count = sum(p.value > detector.THRESHOLD for p in post_points[arm])
        rank_index = {p["accepted"]: p for p in traces[arm]}
        fixed[arm] = rank_index[cutoff_count]
        before_nms = summarize_point(region, labels, pre_points)
        floor = traces[arm][-1]
        coverage[arm] = {
            "pre_nms_floor": point_summary(before_nms),
            "post_nms_floor": point_summary(floor),
            "post_nms_floor_recall": floor["recall"],
            "tie_groups": groups[arm],
            "saved_prefixes_including_empty": len(traces[arm]),
            "partial_grouped_precision_recall_area": group_area(traces[arm]),
        }
    fp_budget = fixed[ORIGINAL]["fp"]
    rank_count = fixed[ORIGINAL]["accepted"]
    budgets = {}
    for budget in sorted(set(FP_BUDGETS) | {fp_budget}):
        winners = {arm: at_budget(prefixes, budget) for arm, prefixes in traces.items()}
        budgets[budget] = {
            "arms": {arm: point_summary(row) for arm, row in winners.items()},
            "pair_to_original_envelope": {
                arm: paired(winners[ORIGINAL], winners[arm]) for arm in e116.ARMS[1:]
            },
            "pair_to_original_fixed_cutoff": {
                arm: paired(fixed[ORIGINAL], winners[arm]) for arm in e116.ARMS[1:]
            },
        }
    ranks = {}
    for count in sorted(set(RANK_COUNTS) | {rank_count}):
        compare = {
            arm: next((row for row in trace if row["accepted"] == count), None)
            for arm, trace in traces.items()
        }
        ranks[count] = {
            "count_available_in_all_arms": all(
                row is not None for row in compare.values()
            ),
            "arms": {
                arm: point_summary(row) if row is not None else None
                for arm, row in compare.items()
            },
        }
        if ranks[count]["count_available_in_all_arms"]:
            ranks[count]["pair_to_original_prefix"] = {
                arm: paired(compare[ORIGINAL], compare[arm]) for arm in e116.ARMS[1:]
            }
    common, snapshots = common_reference_ranks(region, labels, post_points)
    return {
        "area_mm2": region.area_mm2,
        "reference_mitoses": sum(point.value == "mitosis" for point in labels),
        "original_fixed_cutoff_fp_budget": fp_budget,
        "original_fixed_cutoff_accepted_count": rank_count,
        "fixed_cutoff_replay": {arm: point_summary(row) for arm, row in fixed.items()},
        "false_positive_budget_envelope": budgets,
        "common_rank_prefixes": ranks,
        "coverage": coverage,
        "common_reference_rank": common,
        "verified_prefixes": sum(map(len, traces.values())),
        "max_independent_distance_delta_um": max(
            row["independent_match_maximum_disagreement_um"]
            for trace in traces.values()
            for row in trace
        ),
        "froc_trace": {
            arm: [point_summary(row) for row in rows] for arm, rows in traces.items()
        },
    }, {"prefixes": traces, "common_positive_reference_ranks": snapshots}


def run(args):
    prior = detector.locked_json(args.e116_result, E116_RESULT_SHA)
    parity = inference.verify_parity(args.historical, args.original)
    regions, labels = e116.input_references(args.assets)
    base = json.loads((args.original / "manifest.json").read_text())
    baseline = {row["roi_id"]: row for row in base["rois"]}
    sources = {case: {} for case in regions}
    for arm, path in zip(
        e116.ARMS,
        (args.original, args.perturbed / "blur-0.5", args.perturbed / "blur-1.0"),
        strict=True,
    ):
        frozen = prior["inference_receipts"][arm]
        if detector.sha256(path / "manifest.json") != frozen["manifest_sha256"]:
            raise ValueError(
                "The score-only input is not the sealed E116 inference arm"
            )
        roster, final, pre, post, _ = e116.arm_inputs(
            path, regions, baseline, parity, prior["prospective_lock_sha256"]
        )
        for donor in regions:
            e116.audit_case(
                regions[donor],
                labels[donor],
                final[donor],
                pre[donor],
                post[donor],
                roster[donor],
            )
            sources[donor][arm] = (pre[donor], post[donor])
    results, private = {}, {}
    for donor, region in regions.items():
        results[donor], private[donor] = compare_donor(
            region, labels[donor], sources[donor]
        )
        fields = {
            "accepted": "evaluated_detections",
            "tp": "tp",
            "fp": "fp",
            "hard_negative_hits": "fp_on_expert_hard_negative",
        }
        for arm in e116.ARMS:
            original_score = prior["case_results"][arm][donor]["metrics"]
            if any(
                results[donor]["fixed_cutoff_replay"][arm][key] != original_score[value]
                for key, value in fields.items()
            ):
                raise ValueError("The frozen cutoff metrics did not replay exactly")
    args.output.mkdir(mode=0o700)
    exact = args.output / "reference-traces.private.json"
    e116.write_json(exact, private)
    e116.write_json(
        args.output / "aggregate.json",
        {
            "experiment": "E123",
            "scope": "Offline score-only rescoring of the sealed E116 two public donor ROIs",
            "e116_aggregate_sha256": E116_RESULT_SHA,
            "source_manifests_sha256": {
                arm: row["manifest_sha256"]
                for arm, row in prior["inference_receipts"].items()
            },
            "reference_geometries_sha256": e116.GEOMETRY_SHA,
            "reference_annotations_sha256": e116.LABELS_SHA,
            "prospective_lock_sha256": args.prospective_lock_sha256,
            "fixed_operating_threshold": detector.THRESHOLD,
            "logger_floor": detector.CANDIDATE_THRESHOLD,
            "predeclared_fp_budgets": FP_BUDGETS,
            "private_traces_sha256": detector.sha256(exact),
            "case_results": results,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "historical",
        "original",
        "assets",
        "e116-result",
        "perturbed",
        "prospective-lock",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--prospective-lock-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if detector.sha256(args.prospective_lock) != args.prospective_lock_sha256:
        parser.error("The predeclared E123 analysis lock does not match")
    run(args)


if __name__ == "__main__":
    main()
