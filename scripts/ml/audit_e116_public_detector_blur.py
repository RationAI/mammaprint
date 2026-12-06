"""Verify and score E116 after its baseline parity and complete blur runs."""

import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.ml import audit_e107_mitosis_points as matcher
from scripts.ml import audit_e109_midog_whole_rois as e109_audit
from scripts.ml import run_e109_nakamura_roi as detector
from scripts.ml import run_e116_public_detector_blur as infer


GEOMETRY_SHA = "1ba14cb3ae77c1cdaed0078b4afaf578768a3f243544c458e0ded295a76bae27"
LABELS_SHA = "95146b545eb455a10c9b6d4b602d88001bc2d9608f6e60f4ac28204c479b31aa"
ARMS = ("original", "blur-0.5", "blur-1.0")
REFERENCE_COUNTS = {"006": (6, 30), "100": (44, 40)}


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def input_references(root):
    geometry = detector.locked_json(root / "geometry.json", GEOMETRY_SHA)
    if detector.sha256(root / "annotations.csv") != LABELS_SHA:
        raise ValueError("Pinned public reference labels changed")
    regions = matcher.load_regions(geometry)
    labels = matcher.load_points(root / "annotations.csv", regions, annotations=True)
    for donor, expected in REFERENCE_COUNTS.items():
        counts = Counter(point.value for point in labels[donor])
        if (counts["mitosis"], counts["hard_negative"]) != expected:
            raise ValueError("Pinned public reference support changed")
    return regions, labels


def arm_inputs(path, regions, baseline, parity, lock_sha):
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    bounds = {
        "asset_manifest_sha256": infer.SOURCE_SHA256,
        "model_sha256": detector.MODEL_SHA256,
        "provider": "CPUExecutionProvider",
        "threads": infer.THREADS,
        "coordinate_frame": detector.COORDINATE_FRAME,
        "candidate_score_operator": ">",
        "candidate_score_floor": detector.CANDIDATE_THRESHOLD,
        "score_operator": ">",
        "threshold": detector.THRESHOLD,
        "nms_distance_native_px": detector.NMS_RADIUS_PX,
        "nms_scope": "whole ROI, Euclidean distance inclusive, descending confidence",
    }
    if any(manifest[key] != value for key, value in bounds.items()):
        raise ValueError("Inference arm drifted from the frozen detector contract")
    if path.name != "original" and any(
        (
            manifest["experiment"] != "E116",
            manifest["prospective_lock_sha256"] != lock_sha,
            manifest["parity"] != parity,
            manifest["dose_um"] != float(path.name.removeprefix("blur-")),
            manifest["e109_worker_sha256"] != infer.E109_WORKER_SHA256,
            manifest["worker_sha256"] != detector.sha256(Path(infer.__file__)),
        )
    ):
        raise ValueError("Wrong E116 Gaussian dose, lock or implementation receipt")
    roster = {row["roi_id"]: row for row in manifest["rois"]}
    if set(roster) != set(regions) or len(manifest["rois"]) != len(regions):
        raise ValueError("Inference did not cover each locked donor exactly once")
    fixed_fields = (
        "size_xy_px",
        "native_origin_xy",
        "patch_count",
        "padding_pixels",
        "patch_starts_xy_px",
    )
    for key, row in roster.items():
        if any(row[field] != baseline[key][field] for field in fixed_fields):
            raise ValueError("Gaussian arm changed the E109 patch geometry")
        if tuple(row["size_xy_px"]) != regions[key].size:
            raise ValueError("Inference and expert label ROI bounds differ")
        if path.name != "original":
            sigma, radius = infer.sigma_and_radius(
                regions[key].mpp, manifest["dose_um"]
            )
            if (
                row["source_rgb_sha256"] != baseline[key]["rgb_sha256"]
                or row["sigma_yx_px"] != list(sigma)
                or row["radius_yx_px"] != list(radius)
            ):
                raise ValueError(
                    "Gaussian arm changed source RGB or physical blur geometry"
                )
    for name, key in infer.FILES.items():
        if detector.sha256(path / name) != manifest[key]:
            raise ValueError("Candidate or prediction file changed")
    points = matcher.load_points(path / "predictions.csv", regions, annotations=False)
    source = e109_audit.load_candidates(
        path / "candidates-pre-nms.csv",
        manifest["pre_nms_candidates_sha256"],
        roster,
        detector.CANDIDATE_THRESHOLD,
    )
    kept = e109_audit.load_candidates(
        path / "candidates-post-nms.csv",
        manifest["post_nms_candidates_sha256"],
        roster,
        detector.CANDIDATE_THRESHOLD,
    )
    receipt = {
        "manifest_sha256": detector.sha256(manifest_path),
        "files": {name: manifest[key] for name, key in infer.FILES.items()},
        "wall_seconds": manifest.get(
            "wall_seconds", manifest.get("worker_elapsed_seconds")
        ),
        "peak_process_rss_bytes": manifest["peak_process_rss_bytes"],
        "roi_inference_seconds": {
            row["roi_id"]: row["roi_seconds"] for row in manifest["rois"]
        },
    }
    return roster, points, source, kept, receipt


def inside(point, size):
    return 0 <= point[2] < size[0] and 0 <= point[3] < size[1]


def confidence(point, rows, mpp):
    return max(
        (
            score
            for _, _, x, y, score in rows
            if math.hypot((x - point.x) * mpp[0], (y - point.y) * mpp[1])
            <= matcher.RADIUS_UM
        ),
        default=None,
    )


def audit_case(region, references, points, pre, post, row):
    ordered_candidates = np.asarray(
        [(x, y, score, px, py) for px, py, x, y, score in pre]
    ).reshape(-1, 5)
    ordered_kept = [
        (int(px), int(py), x, y, score)
        for x, y, score, px, py in detector.suppress(ordered_candidates)
    ]
    if ordered_kept != post:
        raise ValueError(
            "Whole-ROI suppression does not reproduce the saved candidate stream"
        )
    pre_inside = [candidate for candidate in pre if inside(candidate, region.size)]
    post_inside = [candidate for candidate in post if inside(candidate, region.size)]
    above = [
        candidate for candidate in post_inside if candidate[-1] > detector.THRESHOLD
    ]
    if Counter(candidate[2:] for candidate in above) != Counter(
        (p.x, p.y, p.value) for p in points
    ):
        raise ValueError(
            "Final candidate set differs from saved whole-ROI post-NMS points"
        )
    phases = {
        "class0_candidates_above_candidate_floor": len(pre),
        "class0_candidates_above_cutoff_before_nms": sum(
            p[-1] > detector.THRESHOLD for p in pre
        ),
        "global_nms_kept_before_cutoff": len(post),
        "above_cutoff_outside_original_roi": sum(
            p[-1] > detector.THRESHOLD for p in post
        )
        - len(above),
        "retained_points": len(above),
    }
    if any(row[key] != value for key, value in phases.items()):
        raise ValueError(
            "Independent candidate counts differ from the inference receipt"
        )
    raw = matcher.evaluate_roi(region, references, points, detector.THRESHOLD, ">")
    gap = e109_audit.verify_case(points, references, region.mpp, raw)
    hits = {
        record["reference_csv_row"]
        for key in ("true_positive_matches", "expert_hard_negative_links")
        for record in raw[key]
    }
    snapshots = []
    causes = Counter()
    for point in references:
        explanation = None
        if point.value == "mitosis" and point.row not in hits:
            explanation = e109_audit.missed_reference_reason(
                point,
                pre_inside,
                post_inside,
                region.mpp,
                detector.THRESHOLD,
                matcher.RADIUS_UM,
            )
            causes[explanation] += 1
        snapshots.append(
            {
                "reference_csv_row": point.row,
                "class": point.value,
                "hit": point.row in hits,
                "pre_nms_confidence": confidence(point, pre_inside, region.mpp),
                "post_nms_confidence": confidence(point, post_inside, region.mpp),
                "explanation": explanation,
            }
        )
    if sum(causes.values()) != raw["fn"]:
        raise ValueError(
            "Miss publication categories do not reconcile the exact reference assignment"
        )
    return (
        raw,
        {
            "phase_counts": phases
            | {
                "floor_candidates_outside_roi_pre_nms": len(pre) - len(pre_inside),
                "floor_candidates_outside_roi_post_nms": len(post) - len(post_inside),
            },
            "metrics": matcher.aggregate([raw]),
            "miss_explanations": dict(causes),
            "independent_match_maximum_disagreement_um": gap,
        },
        snapshots,
    )


def transition(before, after):
    return {
        "both": sum(a and b for a, b in zip(before, after, strict=True)),
        "original_only": sum(a and not b for a, b in zip(before, after, strict=True)),
        "after_blur_only": sum(not a and b for a, b in zip(before, after, strict=True)),
        "neither": sum(not a and not b for a, b in zip(before, after, strict=True)),
    }


def confidence_comparison(before, after):
    paired = [
        (a, b)
        for a, b in zip(before, after, strict=True)
        if a is not None and b is not None
    ]
    values = np.asarray([b - a for a, b in paired])
    return {
        "above_logger_floor": transition(
            [a is not None for a in before], [b is not None for b in after]
        ),
        "observed_in_both": len(paired),
        "median_original_in_both": float(np.median([a for a, _ in paired]))
        if paired
        else None,
        "median_blurred_in_both": float(np.median([b for _, b in paired]))
        if paired
        else None,
        "paired_delta_median": float(np.median(values)) if paired else None,
        "paired_delta_q25": float(np.quantile(values, 0.25)) if paired else None,
        "paired_delta_q75": float(np.quantile(values, 0.75)) if paired else None,
    }


def paired_results(before, after, references, mpp):
    if [row["reference_csv_row"] for row in before] != [
        row["reference_csv_row"] for row in after
    ]:
        raise ValueError("Paired reference roster changed between arms")
    ambiguous = set()
    for index, point in enumerate(references):
        for other in references[index + 1 :]:
            if (
                math.hypot((point.x - other.x) * mpp[0], (point.y - other.y) * mpp[1])
                <= 2 * matcher.RADIUS_UM
            ):
                ambiguous.update((point.row, other.row))
    result = {}
    for label in ("mitosis", "hard_negative"):
        pairs = [
            (a, b) for a, b in zip(before, after, strict=True) if a["class"] == label
        ]
        clean = [(a, b) for a, b in pairs if a["reference_csv_row"] not in ambiguous]
        result[label] = {
            "reference_count": len(pairs),
            "fixed_operating_point_hits": transition(
                [a["hit"] for a, _ in pairs], [b["hit"] for _, b in pairs]
            ),
            "overlapping_reference_disks_excluded_in_sensitivity": len(pairs)
            - len(clean),
            "pre_nms_confidence": confidence_comparison(
                [a["pre_nms_confidence"] for a, _ in pairs],
                [b["pre_nms_confidence"] for _, b in pairs],
            ),
            "pre_nms_confidence_nonoverlap": confidence_comparison(
                [a["pre_nms_confidence"] for a, _ in clean],
                [b["pre_nms_confidence"] for _, b in clean],
            ),
        }
    return result


def run(args):
    parity = infer.verify_parity(args.historical, args.original)
    regions, labels = input_references(args.assets)
    receipts, by_arm, snapshots, pooled = {}, {}, {}, {}
    source_manifest = json.loads((args.original / "manifest.json").read_text())
    baseline = {r["roi_id"]: r for r in source_manifest["rois"]}
    for arm, path in zip(
        ARMS,
        (args.original, args.perturbed / "blur-0.5", args.perturbed / "blur-1.0"),
        strict=True,
    ):
        roster, points, pre, post, receipts[arm] = arm_inputs(
            path, regions, baseline, parity, args.prospective_lock_sha256
        )
        by_arm[arm], snapshots[arm], all_metrics = {}, {}, []
        for donor in regions:
            raw, by_arm[arm][donor], snapshots[arm][donor] = audit_case(
                regions[donor],
                labels[donor],
                points[donor],
                pre[donor],
                post[donor],
                roster[donor],
            )
            all_metrics.append(raw)
        pooled[arm] = matcher.aggregate(all_metrics)
    paired = {
        arm: {
            donor: paired_results(
                snapshots["original"][donor],
                snapshots[arm][donor],
                labels[donor],
                regions[donor].mpp,
            )
            for donor in regions
        }
        for arm in ARMS[1:]
    }
    args.output.mkdir(mode=0o700)
    write_json(args.output / "score-snapshots.private.json", snapshots)
    write_json(
        args.output / "aggregate.json",
        {
            "experiment": "E116",
            "scope": "Two published E109 breast H&E ROIs; synthetic Gaussian blur; descriptive donor-specific replay",
            "prospective_lock_sha256": args.prospective_lock_sha256,
            "model_sha256": detector.MODEL_SHA256,
            "geometry_sha256": GEOMETRY_SHA,
            "annotations_sha256": LABELS_SHA,
            "parity": parity,
            "inference_receipts": receipts,
            "case_results": by_arm,
            "paired_results": paired,
            "pooled_descriptive": pooled,
            "snapshot_sha256": detector.sha256(
                args.output / "score-snapshots.private.json"
            ),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("historical", "original", "assets", "perturbed", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--prospective-lock-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    run(args)


if __name__ == "__main__":
    main()
