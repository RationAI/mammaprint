"""Score prelocked same-field E226 boxes on the existing E229 centroid exports."""

import argparse
import json
import os
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.ml import audit_e222_compact_nucleus_geometry as graph


COUNT_METRICS = (
    "compact_anchors_per_mm2",
    "cancer_class_centroids_per_mm2",
    "predicted_tumor_area_fraction",
    "author_excluded_area_fraction",
    "compact_fraction_of_simple_cancer_centroids",
)


def load_json(path, expected):
    return json.loads(graph.verified(path, expected).read_bytes())


def write_new(path, data, mode=0o644):
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, mode)
    with os.fdopen(descriptor, "w") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def box_score(bounds, inside, xy, labels, region, edges):
    area, tumor, excluded = graph.area_measure(region, bounds)
    if area <= 0:
        raise ValueError("An eligible box has no area")
    cancer = labels == graph.CANCER
    observed, _ = graph.compact_counts(xy, edges, inside, cancer.reshape(1, -1))
    observed_count = int(observed[0])
    independent = graph.independent_observed_count(xy, region, inside, labels)
    if observed_count != independent:
        raise ValueError("Independent line and angle check disagrees with E222")
    simple = int(np.count_nonzero(cancer & inside))
    if observed_count > simple:
        raise ValueError("Compact count exceeds the simple cancer-class count")
    return {
        "area_mm2": area,
        "compact_anchors_per_mm2": observed_count / area,
        "cancer_class_centroids_per_mm2": simple / area,
        "predicted_tumor_area_fraction": tumor,
        "author_excluded_area_fraction": excluded,
        "compact_fraction_of_simple_cancer_centroids": (
            observed_count / simple if simple else None
        ),
    }


def score_pair(row, assets):
    field = {
        "field": row["model_field"],
        "labels_sha256": row["mask_sha256"],
        "nuclei_sha256": row["nuclei_sha256"],
        "central_xyxy_author_px": [0, 0, 1024, 1024],
        "valid_xyxy_author_px": [0, 0, 1024, 1024],
    }
    region, xy, labels, support = graph.read_field(field, assets)
    if not np.array_equal(support, [[40.0, 40.0], [984.0, 984.0]]):
        raise ValueError("Unexpected E222 support on the full export")
    case = np.asarray(row["case_author_xyxy"]).reshape(2, 2)
    control = np.asarray(row["control_author_xyxy"]).reshape(2, 2)
    for window in (case, control):
        if (
            not np.isfinite(window).all()
            or np.any(window[0] < support[0])
            or np.any(window[1] > support[1])
            or np.any(window[0] >= window[1])
        ):
            raise ValueError("A locked box leaves its valid full support")
    if np.all(np.minimum(case[1], control[1]) > np.maximum(case[0], control[0])):
        raise ValueError("A locked pair has overlapping boxes")
    case_centers = graph.inside_centers(xy, case)
    control_centers = graph.inside_centers(xy, control)
    edges = graph.candidate_edges(xy, region, case_centers | control_centers)
    return {
        "control_class": row["control_class"],
        "compact_nomination": box_score(case, case_centers, xy, labels, region, edges),
        "control_nomination": box_score(
            control, control_centers, xy, labels, region, edges
        ),
    }


def summarize_pairs(pairs):
    case = [row["compact_nomination"] for row in pairs]
    control = [row["control_nomination"] for row in pairs]
    metrics = {}
    for metric in COUNT_METRICS:
        defined = [
            (a[metric], b[metric])
            for a, b in zip(case, control, strict=True)
            if a[metric] is not None and b[metric] is not None
        ]
        deltas = [a - b for a, b in defined]
        tolerance = 1e-10
        metrics[metric] = {
            "comparable_fields": len(defined),
            "median_compact_nomination": (
                float(np.median([a for a, _ in defined])) if defined else None
            ),
            "median_control_nomination": (
                float(np.median([b for _, b in defined])) if defined else None
            ),
            "median_paired_difference": float(np.median(deltas)) if deltas else None,
            "higher_tied_lower": [
                sum(delta > tolerance for delta in deltas),
                sum(abs(delta) <= tolerance for delta in deltas),
                sum(delta < -tolerance for delta in deltas),
            ],
        }
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--aggregate", required=True, type=Path)
    parser.add_argument("--private-details", required=True, type=Path)
    parser.add_argument("--runtime", required=True, type=Path)
    args = parser.parse_args(argv)
    start = perf_counter()

    protocol = load_json(args.protocol, args.protocol_sha256)
    plan = load_json(args.plan, args.plan_sha256)
    if (
        protocol["experiment"] != "E234"
        or plan["protocol_sha256"] != args.protocol_sha256
    ):
        raise ValueError("The pair plan must bind the E234 prelock")
    graph.verified(Path(graph.__file__), protocol["inputs_sha256"]["E222 score worker"])
    if (
        graph.RADIUS_PX != 40
        or graph.MPP != 0.5
        or graph.TUMOR != 1
        or graph.CANCER != 1
    ):
        raise ValueError("E222 graph or label defaults changed")
    if len(plan["plan"]) != plan["pair_selection"].get("paired_fields", 0):
        raise ValueError("The plan count differs from the blinded match tally")
    if len({row["opaque_alias"] for row in plan["plan"]}) != len(plan["plan"]):
        raise ValueError("The plan contains more than one pair per field")
    pairs = [score_pair(row, args.assets) for row in plan["plan"]]
    details = {
        row["opaque_alias"]: result
        for row, result in zip(plan["plan"], pairs, strict=True)
    }
    aggregate = {
        "experiment": "E234",
        **{key: value for key, value in plan.items() if key != "plan"},
        "private_pair_plan_sha256": args.plan_sha256,
        "observed_box_checks_agree_with_independent_graph": 2 * len(pairs),
        "paired_metrics": summarize_pairs(pairs),
        "fields_with_higher_compact_density_but_no_higher_simple_density": sum(
            row["compact_nomination"]["compact_anchors_per_mm2"]
            > row["control_nomination"]["compact_anchors_per_mm2"] + 1e-10
            and row["compact_nomination"]["cancer_class_centroids_per_mm2"]
            <= row["control_nomination"]["cancer_class_centroids_per_mm2"] + 1e-10
            for row in pairs
        ),
        "new_h_and_e_assay_values_specialist_labels_or_inference": False,
    }
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    runtime = {
        "elapsed_seconds": perf_counter() - start,
        "peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
    }
    write_new(args.private_details, details, mode=0o400)
    write_new(args.aggregate, aggregate)
    write_new(args.runtime, runtime)
    print(
        json.dumps(
            {"paired_metrics": aggregate["paired_metrics"], **runtime}, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
