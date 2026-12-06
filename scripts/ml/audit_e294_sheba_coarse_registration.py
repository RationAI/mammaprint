"""Verify the frozen coarse Sheba landmark gate without opening native images."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from scripts.ml.read_e290_coarse_tiles import (
    COARSE_SCOPES,
    E290_PLAN_SHA256,
    FINER_SCOPE,
    validated_blocks,
)


R4_LANDMARK_ROLES = {
    "F1": "fit",
    "F2": "fit",
    "F3": "fit",
    "F4": "fit",
    "F5": "fit",
    "F6": "fit",
    "H1": "held",
    "H2": "held",
    "H3": "held",
}


def points(rows, key, dimensions):
    xy = np.asarray([row[key] for row in rows], dtype=float).reshape(-1, 2)
    if not np.all(np.isfinite(xy) & (xy >= 0) & (xy < dimensions)):
        raise ValueError(f"{key} landmarks outside their overview")
    if len(np.unique(xy, axis=0)) != len(xy):
        raise ValueError(f"Duplicated {key} landmarks")
    return xy


def check_r4_landmark_roles(landmarks):
    rows = landmarks["landmarks"]
    if not isinstance(landmarks["orientation_ambiguous"], bool):
        raise ValueError("Reader must explicitly record orientation ambiguity")
    if (
        len(rows) != len(R4_LANDMARK_ROLES)
        or {row["slot"]: row["role"] for row in rows} != R4_LANDMARK_ROLES
    ):
        raise ValueError("Reader slots must match the locked fit and holdout roles")
    if any(
        row["confidence"] not in {"unambiguous", "tentative", "absent"} for row in rows
    ):
        raise ValueError("Unrecognized reader confidence")


def affine_gate(landmarks, plan, level="r5"):
    scope, _ = COARSE_SCOPES[level]
    blocks = plan["scopes"][scope]["blocks"]
    if level == "r4":
        check_r4_landmark_roles(landmarks)
    native = plan["native_frame"]
    he_pages = plan["source"]["he"]["pyramid"]
    if_pages = plan["source"]["if2"]["pyramid"]
    dimensions = np.asarray([block["raster_xy"] for block in blocks], dtype=float)
    native_dimensions = np.asarray(
        [
            [page["width"], page["height"]]
            for page in [he_pages[native["he_ifd"]], if_pages[0]]
        ]
    )
    pitch = np.asarray([native["he_xy_um"], native["if_xy_um"]])
    coarse_pitch = pitch * native_dimensions / dimensions
    valid = [
        item for item in landmarks["landmarks"] if item["confidence"] == "unambiguous"
    ]
    fit = np.asarray([item["role"] == "fit" for item in valid], dtype=bool)
    if not all(item["role"] in {"fit", "held"} for item in valid):
        raise ValueError("Unrecognized landmark role")
    report = {
        "accepted": False,
        "fit_landmarks": int(fit.sum()),
        "held_landmarks": int((~fit).sum()),
        "coarse_pitch_um_xy": coarse_pitch.tolist(),
        "native_he_candidate_xy": None,
    }
    if landmarks["orientation_ambiguous"] or fit.sum() < 6 or (~fit).sum() < 3:
        report["decision"] = "insufficient_unambiguous_landmark_support"
        return report
    he = (points(valid, "he_xy", dimensions[0]) + 0.5) * coarse_pitch[0]
    dapi = (points(valid, "dapi_xy", dimensions[1]) + 0.5) * coarse_pitch[1]
    design = np.column_stack((he, np.ones(len(he))))
    affine, _, rank, _ = np.linalg.lstsq(design[fit], dapi[fit], rcond=None)
    if rank != 3:
        report["decision"] = "fit_landmarks_do_not_span_an_area"
        return report
    determinant = float(np.linalg.det(affine[:2]))
    residual = np.linalg.norm(design @ affine - dapi, axis=1)
    report.update(
        {
            "affine_determinant": determinant,
            "held_error_um_median": float(np.median(residual[~fit])),
            "held_error_um_maximum": float(residual[~fit].max()),
            "fit_error_um_median": float(np.median(residual[fit])),
        }
    )
    if determinant <= 0 or report["held_error_um_maximum"] > 100:
        report["decision"] = "held_landmark_or_orientation_gate_failed"
        return report
    target_dapi_um = (np.asarray(native["if_anchor_xy"]) + 0.5) * pitch[1]
    target_he_um = np.linalg.solve(affine[:2].T, target_dapi_um - affine[2])
    candidate = target_he_um / pitch[0] - 0.5
    hull_planes = ConvexHull(he[fit]).equations
    if not np.all(
        hull_planes[:, :2] @ target_he_um + hull_planes[:, 2] <= 0
    ) or not np.all((candidate >= 0) & (candidate < native_dimensions[0])):
        report["decision"] = "target_outside_fit_landmark_hull_or_he_extent"
        return report
    report.update(
        {
            "accepted": True,
            "decision": "coarse_navigation_only",
            "native_he_candidate_xy": candidate.tolist(),
        }
    )
    return report


def check_r4_transport(plan, receipt, lock):
    scope = plan["scopes"][FINER_SCOPE]
    if (
        lock["experiment"] != "E297"
        or lock["scope"] != FINER_SCOPE
        or lock["E290_range_plan_sha256"] != E290_PLAN_SHA256
        or receipt["scope"] != FINER_SCOPE
        or receipt["plan_sha256"] != E290_PLAN_SHA256
    ):
        raise ValueError("The continuation requires the original pinned r4 plan")
    blocks = validated_blocks(plan, receipt["count"], receipt["accepted_bytes"], "r4")
    if (lock["request_count"], lock["accepted_body_bytes"]) != (
        scope["request_count"],
        scope["accepted_body_bytes"],
    ) or set(receipt["outputs"]) != {block["selector"] for block in blocks}:
        raise ValueError("Transport scope does not match the authorized overviews")
    for block in blocks:
        output = receipt["outputs"][block["selector"]]
        width, height = block["raster_xy"]
        shape = [height, width] + ([3] if block["samples"] == 3 else [])
        if output["shape"] != shape or [tile["index"] for tile in output["tiles"]] != [
            tile["index"] for tile in block["payloads"]
        ]:
            raise ValueError(
                "Transport tile order or raster shape differs from the plan"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("plan", "receipt", "lock", "landmarks", "output"):
        parser.add_argument(f"--{item}", type=Path, required=True)
    parser.add_argument("--level", choices=COARSE_SCOPES, default="r5")
    args = parser.parse_args()
    lock, plan, landmarks, receipt = (
        path.read_bytes()
        for path in (args.lock, args.plan, args.landmarks, args.receipt)
    )
    expected = json.loads(lock)
    if args.level == "r5" and expected.get("experiment") == "E297":
        raise ValueError("The continuation lock requires explicit --level r4")
    if (
        sha256(plan).hexdigest() != expected["E290_range_plan_sha256"]
        or sha256(receipt).hexdigest() != expected["transport_receipt_sha256"]
    ):
        raise ValueError("Plan or transport receipt changed")
    plan_data = json.loads(plan)
    if args.level == "r4":
        check_r4_transport(plan_data, json.loads(receipt), expected)
    result = affine_gate(json.loads(landmarks), plan_data, args.level)
    with args.output.open("x") as stream:
        json.dump(
            {
                "experiment": "E297" if args.level == "r4" else "E294",
                "lock_sha256": sha256(lock).hexdigest(),
                "reader_landmarks_sha256": sha256(landmarks).hexdigest(),
                "geometry_evaluation": result,
            },
            stream,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        stream.write("\n")


if __name__ == "__main__":
    main()
