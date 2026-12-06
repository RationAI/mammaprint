"""Evaluate frozen mitosis point detections in adjudicated, native-scale ROIs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from preprocessing.slide_statistics import file_digest, write_json


RADIUS_UM = 7.5
FRAME = "native_crop_pixel_edge_xy"
ROLES = {"candidate", "matched_control", "unpaired"}
LABELS = {"mitosis", "hard_negative", "uncertain"}
SHA256 = re.compile(r"[0-9a-f]{64}")
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Region:
    identifier: str
    case: str
    pair: str | None
    role: str
    size: tuple[float, float]
    mpp: tuple[float, float]
    reviewed: tuple[Box, ...]
    ignored: tuple[Box, ...]
    area_mm2: float


@dataclass(frozen=True)
class Point:
    x: float
    y: float
    row: int
    value: str | float


def finite(value):
    if isinstance(value, bool) or not math.isfinite(number := float(value)):
        raise ValueError(f"Expected a finite coordinate or score, got {value!r}")
    return number


def box(raw, size):
    a, b, c, d = (finite(value) for value in raw)
    if not (0 <= a < c <= size[0] and 0 <= b < d <= size[1]):
        raise ValueError("Every review rectangle needs positive area inside the crop")
    return a, b, c, d


def union_area(boxes):
    x_edges = sorted({x for a, _, c, _ in boxes for x in (a, c)})
    total = 0.0
    for left, right in pairwise(x_edges):
        spans = sorted((b, d) for a, b, c, d in boxes if a <= left and c >= right)
        low, high = 0.0, 0.0
        height = 0.0
        for bottom, top in spans:
            if bottom > high:
                height += high - low
                low = bottom
            high = max(high, top)
        total += (right - left) * (height + high - low)
    return total


def reviewed_area(reviewed, ignored):
    overlap = []
    for a, b, c, d in reviewed:
        for e, f, g, h in ignored:
            cross = max(a, e), max(b, f), min(c, g), min(d, h)
            if cross[0] < cross[2] and cross[1] < cross[3]:
                overlap.append(cross)
    return union_area(reviewed) - union_area(overlap)


def load_regions(manifest):
    if manifest["schema_version"] != 1 or manifest["coordinate_frame"] != FRAME:
        raise ValueError("Expected the locked local native pixel-edge frame")
    rois = {}
    pairs = defaultdict(list)
    for row in manifest["rois"]:
        identifier, case, pair, role = (
            row[k] for k in ("roi_id", "case_id", "pair_id", "role")
        )
        if (
            not isinstance(identifier, str)
            or not identifier.strip()
            or identifier in rois
            or not isinstance(case, str)
            or not case.strip()
            or role not in ROLES
            or (role == "unpaired" and pair is not None)
            or (role != "unpaired" and (not isinstance(pair, str) or not pair.strip()))
        ):
            raise ValueError("Invalid ROI identity, case or paired role")
        size = tuple(row["size_xy_px"])
        mpp = tuple(finite(value) for value in row["mpp_xy"])
        if (
            len(size) != 2
            or any(type(value) is not int or value <= 0 for value in size)
            or len(mpp) != 2
            or min(mpp) <= 0
        ):
            raise ValueError(
                "Require exact native crop dimensions and positive x/y µm/px"
            )
        reviewed = tuple(box(raw, size) for raw in row["reviewed_boxes_xyxy_px"])
        ignored = tuple(box(raw, size) for raw in row["ignored_boxes_xyxy_px"])
        area = reviewed_area(reviewed, ignored) * mpp[0] * mpp[1] / 1e6
        if not math.isfinite(area) or area <= 0:
            raise ValueError(f"ROI {identifier!r} has no evaluable physical area")
        rois[identifier] = Region(
            identifier, case, pair, role, size, mpp, reviewed, ignored, area
        )
        if pair is not None:
            pairs[case, pair].append(role)
    if not rois or any(
        sorted(roles) != ["candidate", "matched_control"] for roles in pairs.values()
    ):
        raise ValueError(
            "Every matched pair must contain one candidate and one control in the same case"
        )
    return rois


def load_points(path, rois, annotations):
    value_key = "label" if annotations else "score"
    data = defaultdict(list)
    empty = set()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        table = csv.DictReader(handle)
        if table.fieldnames != ["roi_id", "x_px", "y_px", value_key]:
            raise ValueError(f"Unexpected {value_key} CSV schema")
        for number, row in enumerate(table, 2):
            identifier = row["roi_id"]
            if (
                identifier not in rois
                or None in row
                or any(value is None for value in row.values())
            ):
                raise ValueError(f"Unknown ROI or malformed input row {number}")
            raw = row["x_px"], row["y_px"], row[value_key]
            if identifier in empty:
                raise ValueError("Empty-ROI marker is duplicated or mixed with data")
            if not any(raw):
                if data[identifier]:
                    raise ValueError("Empty-ROI marker is mixed with data")
                empty.add(identifier)
                continue
            if not all(raw):
                raise ValueError(f"Incomplete annotation or detection on row {number}")
            x, y = finite(raw[0]), finite(raw[1])
            w, h = rois[identifier].size
            if not (0 <= x < w and 0 <= y < h):
                raise ValueError(f"Point outside the declared crop on row {number}")
            value = raw[2] if annotations else finite(raw[2])
            if annotations and value not in LABELS:
                raise ValueError(f"Unknown reference label on row {number}")
            data[identifier].append(Point(x, y, number, value))
    if set(data) | empty != set(rois):
        raise ValueError("Every locked ROI needs rows or an explicit empty-ROI marker")
    for points in data.values():
        if annotations and len({(p.x, p.y) for p in points}) != len(points):
            raise ValueError(
                "Duplicate or conflicting expert labels at the same coordinate"
            )
        points.sort(key=lambda p: (p.x, p.y, p.row))
    return data


def in_boxes(point, boxes):
    return any(a <= point.x < c and b <= point.y < d for a, b, c, d in boxes)


def region_status(region, point):
    if in_boxes(point, region.ignored):
        return "ignored"
    return "reviewed" if in_boxes(point, region.reviewed) else "unreviewed"


def match_one_to_one(detections, references, mpp):
    """Maximize valid pairs, then minimize total Euclidean center distance."""
    if not detections or not references:
        return []
    det_x = np.array([(p.x, p.y) for p in detections])
    ref_x = np.array([(p.x, p.y) for p in references])
    # Subtract relative coordinates before scaling to preserve a small physical offset.
    origin = np.minimum(det_x.min(axis=0), ref_x.min(axis=0))
    distances = cdist((det_x - origin) * mpp, (ref_x - origin) * mpp)
    # A very small boundary allowance absorbs roundoff at exactly 7.5 µm.
    valid = distances <= RADIUS_UM + 1e-10
    det = np.flatnonzero(valid.any(axis=1))
    ref = np.flatnonzero(valid.any(axis=0))
    if not len(det):
        return []
    local = np.where(valid[np.ix_(det, ref)], distances[np.ix_(det, ref)], np.inf)
    transpose = len(det) > len(ref)
    if transpose:
        local = local.T
    n, m = local.shape
    # One omitted pair costs more than all localization costs combined.
    penalty = (n + 1) * (RADIUS_UM + 1)
    rr, cc = linear_sum_assignment(np.c_[local, np.full((n, n), penalty)])
    paired = [(int(r), int(c)) for r, c in zip(rr, cc, strict=True) if c < m]
    if transpose:
        paired = [(c, r) for r, c in paired]
    return sorted(
        (int(det[r]), int(ref[c]), float(distances[det[r], ref[c]])) for r, c in paired
    )


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


COUNTS = (
    "tp",
    "fp",
    "fn",
    "evaluated_detections",
    "reference_mitoses",
    "expert_hard_negatives",
    "fp_on_expert_hard_negative",
    "other_fp",
    "ignored_detections",
    "unreviewed_detections",
    "below_threshold_detections",
    "ignored_annotations",
    "unreviewed_annotations",
)


def summarize(stats):
    tp, fp, fn = (stats[key] for key in ("tp", "fp", "fn"))
    area = stats["evaluable_area_mm2"]
    return stats | {
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "fp_per_mm2": fp / area,
        "reference_mitoses_per_mm2": (tp + fn) / area,
        "detected_mitoses_per_mm2": (tp + fp) / area,
        "signed_density_error_per_mm2": (fp - fn) / area,
        "annotated_hard_negative_hit_fraction": ratio(
            stats["fp_on_expert_hard_negative"], stats["expert_hard_negatives"]
        ),
    }


def evaluate_roi(region, annotations, detections, threshold, operator):
    references, negatives = [], []
    stats = dict.fromkeys(COUNTS, 0)
    for point in annotations:
        status = region_status(region, point)
        if status != "reviewed":
            stats[f"{status}_annotations"] += 1
        elif point.value == "uncertain":
            raise ValueError(
                "Uncertain expert points in reviewed tissue require predeclared ignored geometry"
            )
        elif point.value == "mitosis":
            references.append(point)
        else:
            negatives.append(point)
    admitted = []
    for point in detections:
        score = float(point.value)
        accepted = score >= threshold if operator == ">=" else score > threshold
        if not accepted:
            stats["below_threshold_detections"] += 1
        else:
            status = region_status(region, point)
            if status == "reviewed":
                admitted.append(point)
            else:
                stats[f"{status}_detections"] += 1
    true = match_one_to_one(admitted, references, region.mpp)
    matched_dets = {p[0] for p in true}
    unmatched = [
        point for index, point in enumerate(admitted) if index not in matched_dets
    ]
    hard = match_one_to_one(unmatched, negatives, region.mpp)
    stats.update(
        {
            "tp": len(true),
            "fp": len(unmatched),
            "fn": len(references) - len(true),
            "reference_mitoses": len(references),
            "evaluated_detections": len(admitted),
            "expert_hard_negatives": len(negatives),
            "fp_on_expert_hard_negative": len(hard),
            "other_fp": len(unmatched) - len(hard),
            "evaluable_area_mm2": region.area_mm2,
        }
    )

    def identified(matches, left, right):
        return [
            {
                "detection_csv_row": left[i].row,
                "reference_csv_row": right[j].row,
                "distance_um": d,
            }
            for i, j, d in matches
        ]

    return {
        "roi_id": region.identifier,
        "case_id": region.case,
        "pair_id": region.pair,
        "role": region.role,
        **summarize(stats),
        "true_positive_matches": identified(true, admitted, references),
        "expert_hard_negative_links": identified(hard, unmatched, negatives),
    }


def aggregate(rows):
    totals = {key: sum(r[key] for r in rows) for key in (*COUNTS, "evaluable_area_mm2")}
    return summarize(totals) | {
        "rois": len(rows),
        "cases": len({r["case_id"] for r in rows}),
        "reference_positive_rois": sum(r["reference_mitoses"] > 0 for r in rows),
        "reference_positive_roi_fraction": sum(r["reference_mitoses"] > 0 for r in rows)
        / len(rows),
        "median_roi_absolute_density_error_per_mm2": float(
            np.median([abs(r["signed_density_error_per_mm2"]) for r in rows])
        ),
    }


def paired_results(rows):
    pairs = defaultdict(dict)
    for row in rows:
        if row["pair_id"] is not None:
            pairs[row["case_id"], row["pair_id"]][row["role"]] = row
    results = []
    for (case, pair), values in sorted(pairs.items()):
        a, b = values["candidate"], values["matched_control"]
        rec = {"case_id": case, "pair_id": pair}
        for key in (
            "reference_mitoses",
            "evaluated_detections",
            "reference_mitoses_per_mm2",
            "detected_mitoses_per_mm2",
            "fp_per_mm2",
            "evaluable_area_mm2",
        ):
            rec[f"candidate_minus_control_{key}"] = a[key] - b[key]
        for suffix, truth, score in (
            ("count", "reference_mitoses", "evaluated_detections"),
            ("density", "reference_mitoses_per_mm2", "detected_mitoses_per_mm2"),
        ):
            actual, predicted = (
                rec[f"candidate_minus_control_{key}"] for key in (truth, score)
            )
            rec[f"reference_{suffix}_tie"] = abs(actual) <= 1e-10
            rec[f"{suffix}_direction_agreement"] = bool(
                (abs(actual) <= 1e-10 and abs(predicted) <= 1e-10)
                or (actual * predicted > 0 and min(abs(actual), abs(predicted)) > 1e-10)
            )
        results.append(rec)
    summary = {"pairs": len(results)}
    for endpoint in ("count", "density"):
        distinct = [r for r in results if not r[f"reference_{endpoint}_tie"]]
        agreed = sum(r[f"{endpoint}_direction_agreement"] for r in distinct)
        summary[f"unequal_reference_{endpoint}_pairs"] = len(distinct)
        summary[f"agreed_{endpoint}_direction_pairs"] = agreed
        summary[f"{endpoint}_direction_agreement_on_unequal_pairs"] = ratio(
            agreed, len(distinct)
        )
    return summary, results


def checked_json(path, sha):
    check_digest(path, sha)
    return json.loads(path.read_bytes())


def check_digest(path, sha):
    if (
        not isinstance(sha, str)
        or not SHA256.fullmatch(sha)
        or file_digest(path) != sha
    ):
        raise ValueError(f"Unexpected SHA-256 for {path.name}")


def run(args):
    protocol = checked_json(args.protocol, args.protocol_sha256)
    if (
        protocol["schema_version"] != 1
        or protocol["experiment"] != "E107"
        or protocol["scope"] not in {"held_pilot", "synthetic_fixture"}
        or protocol["annotation_scope"] != "exhaustive_in_evaluable_regions"
        or protocol["coordinate_frame"] != FRAME
        or protocol["match_radius_um"] != RADIUS_UM
        or protocol["score_operator"] not in {">", ">="}
        or not isinstance(protocol["model_id"], str)
        or not protocol["model_id"].strip()
        or not SHA256.fullmatch(protocol["model_artifact_sha256"])
    ):
        raise ValueError(
            "Expected E107 exhaustive, locked point evaluation without threshold tuning"
        )
    threshold = finite(protocol["fixed_score_threshold"])
    regions = load_regions(checked_json(args.geometry, protocol["geometry_sha256"]))
    check_digest(args.annotations, protocol["annotations_sha256"])
    check_digest(args.detections, args.detections_sha256)
    refs = load_points(args.annotations, regions, annotations=True)
    predictions = load_points(args.detections, regions, annotations=False)
    rows = [
        evaluate_roi(
            roi, refs[key], predictions[key], threshold, protocol["score_operator"]
        )
        for key, roi in sorted(regions.items())
    ]
    cases = defaultdict(list)
    roles = defaultdict(list)
    for row in rows:
        cases[row["case_id"]].append(row)
        roles[row["role"]].append(row)
    pair_summary, pairs = paired_results(rows)
    write_json(
        args.output,
        {
            "experiment": "E107",
            "scope": protocol["scope"],
            "evaluation": "descriptive_in_selected_reviewed_areas",
            "model_id": protocol["model_id"],
            "model_artifact_sha256_declared": protocol["model_artifact_sha256"],
            "match_radius_um": RADIUS_UM,
            "score_operator": protocol["score_operator"],
            "score_threshold": threshold,
            "protocol_sha256": args.protocol_sha256,
            "geometry_sha256": protocol["geometry_sha256"],
            "annotations_sha256": protocol["annotations_sha256"],
            "detections_sha256": args.detections_sha256,
            "worker_sha256": file_digest(Path(__file__)),
            "aggregate": aggregate(rows),
            "by_case": {k: aggregate(v) for k, v in sorted(cases.items())},
            "by_role": {k: aggregate(v) for k, v in sorted(roles.items())},
            "matched_control_summary": pair_summary,
            "paired_fields": pairs,
            "by_roi": rows,
        },
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("protocol", "geometry", "annotations", "detections", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    for flag in ("protocol", "detections"):
        parser.add_argument(f"--{flag}-sha256", required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Require a new result filename under an existing directory")
    run(args)


if __name__ == "__main__":
    main()
