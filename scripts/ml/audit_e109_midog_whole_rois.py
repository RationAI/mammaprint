"""Prepare immutable MIDOG++ references and audit the sealed E109 whole-ROI run."""

from __future__ import annotations

import argparse
import csv
import math
import os
from collections import Counter, defaultdict
from functools import cache
from itertools import pairwise
from pathlib import Path

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.audit_e107_mitosis_points import (
    FRAME,
    RADIUS_UM,
    Point,
    aggregate,
    checked_json,
    evaluate_roi,
    load_points,
    load_regions,
    paired_results,
)


LOCK_SHA = "754f7e5874026f1281d8023ccca8be103d5ae07ee4f647e21811e6469bc2f6fb"
DIAGNOSTIC_SHA = "d8473cc1690b6f18e20ee376876fc509452c0eb2bdb754111c92c64ba24c212e"
ASSET_SHA = "31b4e20e9ca3f7948713740c94a453a492bb02878b0ea23e3b3d95065fd0131a"
CASE_IDS = ("006", "100")
TILE = 640


def read_references(args, frozen):
    calibration = checked_json(args.calibration, frozen["tiff_calibration_sha256"])[
        "objects"
    ]
    rois, annotations = [], []
    for case in CASE_IDS:
        spec = frozen["cases"][case]
        size = spec["native_size_xy_px"]
        mpp = spec["mpp_xy"]
        header = calibration[case]
        source = checked_json(
            args.source / f"{case}.json", spec["published_reference_sha256"]
        )
        if (
            source["name"] != case
            or source["split"] != "test"
            or [source["width"], source["height"]] != size
            or header["native_size_xy"] != size
            or header["native_mpp_xy"] != mpp
        ):
            raise ValueError(
                f"Published reference or native scanner calibration changed for {case}"
            )
        points = []
        for i, record in enumerate(source["truth"], start=len(annotations) + 2):
            x, y = float(record["x"]), float(record["y"])
            if not (0 <= x < size[0] and 0 <= y < size[1]) or record["cls"] not in (
                0,
                1,
            ):
                raise ValueError("Invalid native source centroid or class")
            points.append(
                (
                    case,
                    Point(x, y, i, {0: "mitosis", 1: "hard_negative"}[record["cls"]]),
                )
            )
        if len({(p.x, p.y) for _, p in points}) != len(points):
            raise ValueError(
                "The published source contains overlapping point coordinates"
            )
        if (
            sum(p.value == "mitosis" for _, p in points) != spec["reference_mitoses"]
            or len(points)
            != spec["reference_mitoses"] + spec["sampled_reference_hard_negatives"]
        ):
            raise ValueError("Published reference point counts changed")
        annotations.extend(points)
        rois.append(
            {
                "roi_id": case,
                "case_id": case,
                "pair_id": None,
                "role": "unpaired",
                "size_xy_px": size,
                "mpp_xy": mpp,
                "reviewed_boxes_xyxy_px": [[0, 0, *size]],
                "ignored_boxes_xyxy_px": [],
            }
        )
    return {"schema_version": 1, "coordinate_frame": FRAME, "rois": rois}, annotations


def validate_prior_fixture(args, frozen, all_points):
    manifest = checked_json(
        args.e107_fixture / "geometry.json", frozen["E107_core_geometry_sha256"]
    )
    rois = load_regions(manifest)
    annotations = args.e107_fixture / "annotations.csv"
    if (
        file_digest(annotations) != frozen["E107_core_annotations_sha256"]
        or len(rois) != 8
    ):
        raise ValueError("E107 geometry-locked core references changed")
    refs = load_points(annotations, rois, annotations=True)
    for item in manifest["rois"]:
        native_x, native_y = item["native_crop_origin_xy"]
        case, key = item["case_id"], item["roi_id"]
        if (
            item["mpp_xy"] != frozen["cases"][case]["mpp_xy"]
            or item["size_xy_px"] != [640, 640]
            or item["reviewed_boxes_xyxy_px"] != [[64, 64, 576, 576]]
            or item["ignored_boxes_xyxy_px"]
        ):
            raise ValueError(
                "Existing core does not preserve the published native frame"
            )
        expected = sorted(
            (p.x - native_x, p.y - native_y, p.value)
            for name, p in all_points
            if name == case
            and 64 <= p.x - native_x < 576
            and 64 <= p.y - native_y < 576
        )
        if expected != [(p.x, p.y, p.value) for p in refs[key]]:
            raise ValueError(
                "Whole-ROI source points do not exactly reproduce prior E107 annotation cores"
            )
    return manifest["rois"], rois, refs


def starts(n):
    """Use the publisher's last-context flush rule, requiring no ROI padding."""
    if n < TILE:
        raise ValueError(
            "E109 accepts only source axes containing a complete native patch"
        )
    positions = list(range(0, n - TILE + 1, TILE))
    if positions[-1] + TILE != n:
        positions.append(n - TILE)
    return positions


def patch_geometry(size):
    width, height = size
    x, y = starts(width), starts(height)
    for line, extent in ((x, width), (y, height)):
        if (
            line[0]
            or line[-1] + TILE != extent
            or any(b - a > TILE for a, b in pairwise(line))
        ):
            raise ValueError("Author patch geometry dropped native pixels")
    visible = width * height
    requested = len(x) * len(y) * TILE**2
    return {
        "x": x,
        "y": y,
        "windows": len(x) * len(y),
        "native_pixels": visible,
        "requested_patch_pixels": requested,
        "multiply_visited_pixel_instances": requested - visible,
        "padding_pixels": 0,
        "uncovered_pixels": 0,
    }


def prepare(args, frozen):
    shape, points = read_references(args, frozen)
    validate_prior_fixture(args, frozen, points)
    args.output.mkdir(mode=0o700)
    geometry = args.output / "geometry.json"
    annotations = args.output / "annotations.csv"
    write_json(geometry, shape)
    with annotations.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("roi_id", "x_px", "y_px", "label"))
        writer.writerows((case, p.x, p.y, p.value) for case, p in points)
    write_json(
        args.output / "manifest.json",
        {
            "experiment": "E109",
            "stage": "pre_outcome_geometry_and_reference_export",
            "score_lock_sha256": LOCK_SHA,
            "geometry_sha256": file_digest(geometry),
            "annotations_sha256": file_digest(annotations),
            "cases": {
                r["case_id"]: patch_geometry(r["size_xy_px"]) for r in shape["rois"]
            },
            "matched_core_annotation_geometry_exact": True,
        },
    )


def component_solution(edges, predictions, references):
    refs = {r: 1 << k for k, r in enumerate(sorted(references))}
    ds = tuple(sorted(predictions))

    @cache
    def find(index, used):
        if index >= len(ds):
            return 0, 0.0, ()
        p = ds[index]
        best = find(index + 1, used)
        for r, distance in edges[p].items():
            bit = refs[r]
            if not used & bit:
                count, cost, paths = find(index + 1, used | bit)
                best = min(
                    best, (count - 1, cost + distance, ((p, r, distance), *paths))
                )
        return best

    return find(0, 0)[2]


def independent_pairs(left, right, mpp):
    """Independent connected-component exact optimization in physical space."""
    edges = defaultdict(dict)
    targets = defaultdict(set)
    for p in left:
        for q in right:
            distance = math.hypot((p.x - q.x) * mpp[0], (p.y - q.y) * mpp[1])
            if distance <= RADIUS_UM:
                edges[p.row][q.row] = distance
                targets[q.row].add(p.row)
    assigned = []
    remaining = set(edges)
    while remaining:
        predictions, references = set(), set()
        queue = {min(remaining)}
        while queue:
            p = queue.pop()
            if p in predictions:
                continue
            predictions.add(p)
            references.update(edges[p])
            queue.update(
                other
                for r in edges[p]
                for other in targets[r]
                if other not in predictions
            )
        remaining -= predictions
        assigned.extend(component_solution(edges, predictions, references))
    return tuple(sorted(assigned))


def verify_case(predictions, labels, mpp, report):
    positives = [p for p in labels if p.value == "mitosis"]
    negatives = [p for p in labels if p.value == "hard_negative"]
    true = independent_pairs(predictions, positives, mpp)
    unmatched = [p for p in predictions if p.row not in {d for d, _, _ in true}]
    hard = independent_pairs(unmatched, negatives, mpp)
    if (len(true), len(unmatched), len(positives) - len(true), len(hard)) != tuple(
        report[k] for k in ("tp", "fp", "fn", "fp_on_expert_hard_negative")
    ):
        raise ValueError(
            "Independent physical point matching did not reproduce primary counts"
        )
    differences = []
    for independent, key in (
        (true, "true_positive_matches"),
        (hard, "expert_hard_negative_links"),
    ):
        exact = sorted(
            (m["detection_csv_row"], m["reference_csv_row"], m["distance_um"])
            for m in report[key]
        )
        if [r[:2] for r in exact] != [r[:2] for r in independent]:
            raise ValueError(
                "Independent point associations differ at the fixed radius"
            )
        differences.extend(
            abs(a[2] - b[2]) for a, b in zip(exact, independent, strict=True)
        )
    if max(differences, default=0) > 1e-10:
        raise ValueError("Independent physical match distances disagree")
    return max(differences, default=0)


def author_greedy(predictions, labels, u):
    preds = sorted(predictions, key=lambda p: p.row)
    used = set()
    positives = sorted((p for p in labels if p.value == "mitosis"), key=lambda p: p.row)
    for q in positives:
        choices = sorted(
            (math.hypot((p.x - q.x) * u, (p.y - q.y) * u), p.row)
            for p in preds
            if p.row not in used
        )
        if choices and choices[0][0] <= RADIUS_UM:
            used.add(choices[0][1])
    return {
        "tp": len(used),
        "fp": len(preds) - len(used),
        "fn": len(positives) - len(used),
    }


def border(region, labels, predictions, result, thickness):
    width, height = (n * p for n, p in zip(region.size, region.mpp, strict=True))
    area = (width * height - (width - 2 * thickness) * (height - 2 * thickness)) / 1e6

    def is_outer(point):
        x, y = point.x * region.mpp[0], point.y * region.mpp[1]
        return min(x, width - x, y, height - y) <= thickness

    true_refs = {r["reference_csv_row"] for r in result["true_positive_matches"]}
    true_dets = {r["detection_csv_row"] for r in result["true_positive_matches"]}
    hard_dets = {r["detection_csv_row"] for r in result["expert_hard_negative_links"]}
    regions = {}
    for key, exposed, support in (
        ("outer_ring", True, area),
        ("interior", False, region.area_mm2 - area),
    ):
        expert = [p for p in labels if is_outer(p) == exposed]
        detected = [p for p in predictions if is_outer(p) == exposed]
        positives = [p for p in expert if p.value == "mitosis"]
        fp = sum(p.row not in true_dets for p in detected)
        regions[key] = {
            "area_mm2": support,
            "reference_mitoses": len(positives),
            "reference_hard_negatives": sum(p.value == "hard_negative" for p in expert),
            "tp_by_reference_center": sum(p.row in true_refs for p in positives),
            "fn_by_reference_center": sum(p.row not in true_refs for p in positives),
            "emitted_points": len(detected),
            "tp_by_detection_center": len(detected) - fp,
            "fp_by_detection_center": fp,
            "fp_per_mm2": fp / support,
            "expert_hard_negative_hits_by_detection_center": sum(
                p.row in hard_dets for p in detected
            ),
        }
    return regions


def validate_inference(args, frozen):
    infer = checked_json(args.inference, args.inference_sha256)
    expected = {
        "experiment": "E109",
        "provider": "CPUExecutionProvider",
        "native_input_xy_px": [TILE, TILE],
        "asset_manifest_sha256": ASSET_SHA,
        "model_sha256": frozen["checkpoint_sha256"],
        "model_revision": frozen["model_revision"],
        "score_operator": frozen["score_operator"],
        "threshold": frozen["model_threshold"],
        "nms_distance_native_px": frozen["NMS_distance_native_px"],
        "mitosis_class": frozen["mitosis_class"],
        "coordinate_frame": frozen["prediction_coordinate_frame"],
        "predictions_sha256": file_digest(args.predictions),
    }
    if any(infer[k] != value for k, value in expected.items()):
        raise ValueError(
            "Published model, score threshold or detector export were not preserved"
        )
    assets = checked_json(args.assets, ASSET_SHA)
    image = {r["roi_id"]: r for r in assets["rois"]}
    rois = {r["roi_id"]: r for r in infer["rois"]}
    if len(infer["rois"]) != 2 or set(rois) != set(CASE_IDS):
        raise ValueError(
            "The detector receipt does not contain both complete native ROIs"
        )
    coverage = {}
    for case, info in rois.items():
        size = frozen["cases"][case]["native_size_xy_px"]
        native = patch_geometry(size)
        if (
            info["size_xy_px"] != size
            or image[case]["size_xy_px"] != size
            or image[case]["mpp_xy"] != frozen["cases"][case]["mpp_xy"]
            or info["rgb_sha256"] != image[case]["rgb_sha256"]
            or info["native_origin_xy"] != [0, 0]
            or image[case]["native_origin_xy"] != [0, 0]
            or info["patch_starts_xy_px"] != {k: native[k] for k in ("x", "y")}
            or info["patch_count"] != native["windows"]
            or info["padding_pixels"] != 0
            or info["out_of_roi_retained_points"] != 0
        ):
            raise ValueError(
                "Native patch, right/bottom overlap or padding audit failed"
            )
        coverage[case] = native | {"out_of_roi_retained_points": 0}
    return infer, coverage


def load_candidates(path, expected_sha, roster, floor):
    if file_digest(path) != expected_sha:
        raise ValueError("An immutable candidate log changed")
    candidates = {case: [] for case in CASE_IDS}
    with path.open(newline="") as handle:
        table = csv.DictReader(handle)
        if table.fieldnames != [
            "roi_id",
            "patch_x_px",
            "patch_y_px",
            "x_px",
            "y_px",
            "score",
        ]:
            raise ValueError("Unexpected native candidate CSV schema")
        for r in table:
            case = r["roi_id"]
            px, py = int(r["patch_x_px"]), int(r["patch_y_px"])
            allowed = roster[case]["patch_starts_xy_px"]
            x, y, score = (float(r[k]) for k in ("x_px", "y_px", "score"))
            if (
                px not in allowed["x"]
                or py not in allowed["y"]
                or not all(math.isfinite(v) for v in (x, y, score))
                or not floor < score <= 1
            ):
                raise ValueError(
                    "Candidate does not preserve native window or fixed floor"
                )
            candidates[case].append((px, py, x, y, score))
    return candidates


def missed_reference_reason(reference, pre, post, mpp, threshold, radius):
    def nearby(rows):
        return [
            r[4]
            for r in rows
            if math.hypot((r[2] - reference.x) * mpp[0], (r[3] - reference.y) * mpp[1])
            <= radius
        ]

    pre_neighbor = nearby(pre)
    if any(value > threshold for value in nearby(post)):
        return "emitted_neighborhood_candidate_consumed_by_other_reference"
    if any(value > threshold for value in pre_neighbor):
        return "neighbor_candidate_removed_by_global_nms"
    if pre_neighbor:
        return "only_below_or_equal_cutoff_neighbor_candidates"
    return "no_neighbor_candidate_above_publisher_floor"


def candidate_diagnostics(args, frozen, infer, regions, labels, points, raw):
    spec = checked_json(args.candidate_lock, DIAGNOSTIC_SHA)
    floor, threshold = spec["source_candidate_floor"], spec["primary_threshold"]
    if (
        spec["score_lock_sha256"] != LOCK_SHA
        or spec["miss_neighborhood_radius_um"] != RADIUS_UM
        or infer["candidate_score_floor"] != floor
        or infer["candidate_score_operator"] != ">"
        or threshold != frozen["model_threshold"]
    ):
        raise ValueError(
            "E109 candidate diagnostics must retain the locked floor and threshold"
        )
    by_case = {r["roi_id"]: r for r in infer["rois"]}
    first = load_candidates(
        args.pre_nms, infer["pre_nms_candidates_sha256"], by_case, floor
    )
    second = load_candidates(
        args.post_nms, infer["post_nms_candidates_sha256"], by_case, floor
    )
    results = {}
    for primary in raw:
        case = primary["case_id"]
        roi = regions[case]
        info = by_case[case]
        pre, post = first[case], second[case]
        if Counter(post) - Counter(pre):
            raise ValueError("A post-NMS entry was absent before suppression")
        w, h = roi.size
        in_pre = [r for r in pre if 0 <= r[2] < w and 0 <= r[3] < h]
        in_post = [r for r in post if 0 <= r[2] < w and 0 <= r[3] < h]
        above = [r for r in in_post if r[4] > threshold]
        if Counter(r[2:] for r in above) != Counter(
            (p.x, p.y, float(p.value)) for p in points[case]
        ):
            raise ValueError(
                "Final ROI score CSV differs from valid post-NMS candidates"
            )
        expected = {
            "class0_candidates_above_candidate_floor": len(pre),
            "class0_candidates_above_cutoff_before_nms": sum(
                r[4] > threshold for r in pre
            ),
            "global_nms_kept_before_cutoff": len(post),
            "above_cutoff_outside_original_roi": sum(r[4] > threshold for r in post)
            - len(above),
            "retained_points": len(above),
        }
        if any(info[k] != value for k, value in expected.items()):
            raise ValueError(
                "Independent candidate counts differ from the frozen inference receipt"
            )
        matched = {r["reference_csv_row"] for r in primary["true_positive_matches"]}
        reasons = Counter(
            missed_reference_reason(p, in_pre, in_post, roi.mpp, threshold, RADIUS_UM)
            for p in labels[case]
            if p.value == "mitosis" and p.row not in matched
        )
        if sum(reasons.values()) != primary["fn"]:
            raise ValueError("Miss diagnostics do not reconcile the primary counts")
        results[case] = expected | {
            "published_floor_outside_roi_pre_nms": len(pre) - len(in_pre),
            "published_floor_outside_roi_post_nms": len(post) - len(in_post),
            "miss_explanations": dict(reasons),
        }
    return results


def score(args, frozen):
    shape, refs = read_references(args, frozen)
    old_meta, old_rois, old_labels = validate_prior_fixture(args, frozen, refs)
    prior = checked_json(args.e107_result, frozen["E107_published_aggregate_sha256"])
    infer, coverage = validate_inference(args, frozen)
    prepared = checked_json(args.prepared / "manifest.json", args.prepared_sha256)
    if (
        prepared["score_lock_sha256"] != LOCK_SHA
        or checked_json(args.prepared / "geometry.json", prepared["geometry_sha256"])
        != shape
    ):
        raise ValueError("Frozen pre-outcome reference payload changed")
    rois = load_regions(shape)
    annotations = args.prepared / "annotations.csv"
    if file_digest(annotations) != prepared["annotations_sha256"]:
        raise ValueError("Frozen annotation export changed")
    labels = load_points(annotations, rois, annotations=True)
    truth = defaultdict(list)
    for case, point in refs:
        truth[case].append(point)
    if any(
        sorted(truth[k], key=lambda p: (p.x, p.y, p.row)) != labels[k] for k in CASE_IDS
    ):
        raise ValueError(
            "Annotation import differs from the original native coordinates"
        )
    points = load_points(args.predictions, rois, annotations=False)
    if not all(
        float(p.value) > frozen["model_threshold"]
        for row in points.values()
        for p in row
    ):
        raise ValueError(
            "Frozen full-ROI CSV should contain only post-threshold detections"
        )
    cases, raw = {}, []
    for case, region in rois.items():
        result = evaluate_roi(
            region, labels[case], points[case], frozen["model_threshold"], ">"
        )
        gap = verify_case(points[case], labels[case], region.mpp, result)
        raw.append(result)
        cases[case] = {
            "metrics": aggregate([result]),
            "by_border": border(
                region,
                labels[case],
                points[case],
                result,
                frozen["native_border_ring_um"],
            ),
            "author_greedy_single_axis_sensitivity": author_greedy(
                points[case], labels[case], region.mpp[0]
            ),
            "independent_optimal_assignment_matches_exact": True,
            "independent_max_distance_error_um": gap,
        }
    old_domain = []
    for row in old_meta:
        x, y = row["native_crop_origin_xy"]
        case, key = row["case_id"], row["roi_id"]
        contained = [
            Point(p.x - x, p.y - y, p.row, p.value)
            for p in points[case]
            if x <= p.x < x + 640 and y <= p.y < y + 640
        ]
        old_domain.append(
            evaluate_roi(
                old_rois[key],
                old_labels[key],
                contained,
                frozen["model_threshold"],
                ">",
            )
        )
    pair, _ = paired_results(old_domain)
    same_core_aggregate = aggregate(old_domain)
    if any(
        same_core_aggregate[k] != prior["aggregate"][k]
        for k in ("reference_mitoses", "expert_hard_negatives")
    ) or not math.isclose(
        same_core_aggregate["evaluable_area_mm2"],
        prior["aggregate"]["evaluable_area_mm2"],
        rel_tol=0,
        abs_tol=1e-14,
    ):
        raise ValueError("Enriched core comparison changed reference support")
    write_json(
        args.output,
        {
            "experiment": "E109",
            "scope": frozen["interpretation_scope"],
            "score_lock_sha256": LOCK_SHA,
            "worker_sha256": file_digest(Path(__file__)),
            "model_sha256": infer["model_sha256"],
            "predictions_sha256": infer["predictions_sha256"],
            "inference_sha256": args.inference_sha256,
            "source_manifest_sha256": infer["asset_manifest_sha256"],
            "prepared_references_manifest_sha256": args.prepared_sha256,
            "reference_source_sha256": {
                case: frozen["cases"][case]["published_reference_sha256"]
                for case in CASE_IDS
            },
            "cases": cases,
            "pooled_full_roi": aggregate(raw),
            "native_patch_coverage": coverage,
            "same_e107_core_reference_verified": True,
            "same_e107_core_full_roi_detector": same_core_aggregate,
            "same_e107_core_full_roi_pair_summary": pair,
            "same_e107_core_original_detector": prior["aggregate"],
            "candidate_diagnostic_lock_sha256": DIAGNOSTIC_SHA,
            "candidate_diagnostics": candidate_diagnostics(
                args, frozen, infer, rois, labels, points, raw
            ),
            "inference_resources": {
                k: infer[k]
                for k in (
                    "engine",
                    "provider",
                    "threads",
                    "worker_elapsed_seconds",
                    "session_load_seconds",
                    "peak_process_rss_bytes",
                )
            },
            "roi_inference_seconds": {
                r["roi_id"]: r["roi_seconds"] for r in infer["rois"]
            },
        },
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    children = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "score"):
        command = children.add_parser(action)
        for name in ("source", "calibration", "e107-fixture", "lock", "output"):
            command.add_argument(f"--{name}", type=Path, required=True)
    for name in ("inference", "predictions", "assets", "prepared", "e107-result"):
        command.add_argument(f"--{name}", type=Path, required=True)
    for name in ("candidate-lock", "pre-nms", "post-nms"):
        command.add_argument(f"--{name}", type=Path, required=True)
    for name in ("inference", "prepared"):
        command.add_argument(f"--{name}-sha256", required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Require new output under an existing protected directory")
    frozen = checked_json(args.lock, LOCK_SHA)
    {"prepare": prepare, "score": score}[args.action](args, frozen)


if __name__ == "__main__":
    main()
