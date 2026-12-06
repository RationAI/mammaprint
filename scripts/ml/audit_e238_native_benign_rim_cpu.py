"""Describe frozen MuTILs output inside two sealed E237 exploratory rim boxes."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.ml import audit_e222_compact_nucleus_geometry as graph
from scripts.ml.audit_e234_nomination_mask_contrast import box_score, load_json


def score(bounds, xy, labels, region, edges):
    inside = graph.inside_centers(xy, bounds)
    output = box_score(bounds, inside, xy, labels, region, edges)
    normal_mask = region == 4
    normal, area_px = graph.overlap_sum(normal_mask, bounds, 1e-10)
    normal_check = graph.cumulative_sum(normal_mask, bounds)
    expected_area = float(np.prod(bounds[1] - bounds[0]))
    if abs(normal - normal_check) > 1e-7 or abs(area_px - expected_area) > 1e-8:
        raise ValueError("Two independent NORMAL area calculations disagree")
    normal_objects = int(np.count_nonzero(inside & (labels == 6)))
    cancer_objects = int(np.count_nonzero(inside & (labels == graph.CANCER)))
    compact = output["compact_anchors_per_mm2"] * output["area_mm2"]
    if abs(compact - round(compact)) > 1e-8:
        raise ValueError(
            "Compact count does not recover the checked integer graph result"
        )
    return {
        **output,
        "predicted_normal_area_fraction": float(normal / area_px),
        "normal_class_centroids_per_mm2": normal_objects / output["area_mm2"],
        "normal_class_centroids": normal_objects,
        "cancer_class_centroids": cancer_objects,
        "compact_anchors": round(compact),
    }


def score_field(field, cpu_run, cpu_output, number):
    key = field["field"]
    inputs = {
        "field": key,
        "labels_sha256": cpu_run["artifact_sha256"][f"{key}-mask.png"],
        "nuclei_sha256": cpu_run["artifact_sha256"][f"{key}-nuclei.csv"],
        "central_xyxy_author_px": [0, 0, 1024, 1024],
        "valid_xyxy_author_px": [0, 0, 1024, 1024],
    }
    region, xy, labels, support = graph.read_field(inputs, cpu_output)
    if not np.array_equal(support, [[40.0, 40.0], [984.0, 984.0]]):
        raise ValueError("The complete author neighborhood support changed")
    central = np.asarray(field["central_author_xyxy"]).reshape(2, 2)
    if not np.array_equal(central, [[294.0, 294.0], [730.0, 730.0]]):
        raise ValueError("The original expert-marked central rectangle changed")
    selections = {
        "exploratory_rim_bbox": field["target_author_xyxy"],
        "whole_central_context": field["central_author_xyxy"],
    }
    if field["control_author_xyxy"] is not None:
        selections["eligible_same_field_control"] = field["control_author_xyxy"]
    edges = graph.candidate_edges(xy, region, graph.inside_centers(xy, central))
    result = {}
    for role, coordinates in selections.items():
        bounds = np.asarray(coordinates).reshape(2, 2)
        if (
            not np.isfinite(bounds).all()
            or np.any(bounds[0] < central[0])
            or np.any(bounds[1] > central[1])
            or np.any(bounds[0] >= bounds[1])
        ):
            raise ValueError("A sealed box leaves exact central support")
        result[role] = score(bounds, xy, labels, region, edges)
    matched = "eligible_same_field_control" in result
    deltas = None
    if matched:
        a = result["exploratory_rim_bbox"]
        b = result["eligible_same_field_control"]
        deltas = {
            name: a[name] - b[name]
            for name in (
                "predicted_tumor_area_fraction",
                "predicted_normal_area_fraction",
                "author_excluded_area_fraction",
                "normal_class_centroids_per_mm2",
                "cancer_class_centroids_per_mm2",
                "compact_anchors_per_mm2",
            )
        }
    return {
        "field_ordinal": number,
        "strict_uninterrupted_complete_rim": False,
        "scout_concordant_high_confidence_near_complete_rim": True,
        "control_candidate_dispositions": field["control_candidate_dispositions"],
        "matched_control_class": field["control_class"],
        "matched_control_area_ratio": field["control_area_ratio"],
        "descriptors": result,
        "matched_target_minus_control": deltas,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "protocol",
        "plan",
        "input-lock",
        "reference-run",
        "cpu-output",
        "result",
    ):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--input-lock-sha256", required=True)
    parser.add_argument("--cpu-run-sha256", required=True)
    args = parser.parse_args(argv)
    start = perf_counter()
    protocol = load_json(args.protocol, args.protocol_sha256)
    verify = load_json(args.input_lock, args.input_lock_sha256)
    plan = load_json(args.plan, verify["native_plan_sha256"])
    if protocol["experiment"] != "E238" or not (
        verify["protocol_sha256"] == plan["protocol_sha256"] == args.protocol_sha256
    ):
        raise ValueError("Plan or input lock differs from protocol")
    pins = protocol["inputs_sha256"]
    graph.verified(Path(graph.__file__), pins["E222 geometry worker"])
    if len(plan["plan"]) != 2 or len({p["field"] for p in plan["plan"]}) != 2:
        raise ValueError("Expected the two distinct sealed native fields")
    if any(
        p["strict_uninterrupted_complete"] or not p["exp_near_complete_rim"]
        for p in plan["plan"]
    ):
        raise ValueError("Do not reinterpret the strict E237 status")

    cpu_run = load_json(args.cpu_output / "run.json", args.cpu_run_sha256)
    reference = load_json(args.reference_run, pins["E229 CPU replay receipt"])
    for key in (
        "device",
        "torch",
        "torch_threads",
        "torch_interop_threads",
        "mpp",
        "context_mpp",
        "normalization",
        "model_sha256",
        "region_codes",
        "nucleus_codes",
        "raw_mask_channels",
    ):
        if cpu_run[key] != reference[key]:
            raise ValueError(f"Frozen CPU runtime changed at {key}")
    if (
        cpu_run["fields"] != 2
        or cpu_run["manifest_sha256"] != verify["worker_manifest_sha256"]
    ):
        raise ValueError("CPU replay was not run on the two locked inputs")
    manifest = load_json(
        args.cpu_output / "input-manifest.json", verify["worker_manifest_sha256"]
    )
    expected = [
        {
            "id": row["field"],
            "sha256": row["sha256"],
            "author_mpp": 0.5,
            "valid_xyxy": [0, 0, 1024, 1024],
            "central_xyxy": [0, 0, 1024, 1024],
        }
        for row in plan["plan"]
    ]
    if manifest != {"fields": expected}:
        raise ValueError(
            "The replay manifest differs from the original full-resolution plan"
        )
    results = [
        score_field(row, cpu_run, args.cpu_output, n)
        for n, row in enumerate(plan["plan"], 1)
    ]
    result = {
        "experiment": "E238",
        "frozen_protocol_sha256": args.protocol_sha256,
        "protected_input_lock_sha256": args.input_lock_sha256,
        "private_native_plan_sha256": verify["native_plan_sha256"],
        "cpu_run_receipt_sha256": args.cpu_run_sha256,
        "cpu_wall_seconds": cpu_run["wall_seconds"],
        "cpu_peak_rss_bytes": cpu_run["peak_rss_bytes"],
        "strict_uninterrupted_complete_rims": 0,
        "exploratory_near_complete_fields": len(results),
        "fields_with_valid_matched_controls": sum(
            r["matched_target_minus_control"] is not None for r in results
        ),
        "independent_specialist_reference_fields": 0,
        "assay_or_held_out_prediction_values_used": 0,
        "fields": results,
    }
    descriptor = os.open(args.result, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o400)
    with os.fdopen(descriptor, "w") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {"seconds_scoring": perf_counter() - start, **result}, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
