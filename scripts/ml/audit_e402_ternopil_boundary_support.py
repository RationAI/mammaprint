"""Verify frozen reviewer nominees against paired native author tumor masks."""

import argparse
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.ml.audit_e341_lyon_m2_native_structure import (
    hash_file,
    read,
    require,
    write,
)
from scripts.ml.audit_e393_p22_scorer_preflight import independent_weights


ROOT = Path(__file__).resolve().parents[2]
LOCK = (
    ROOT
    / "outputs/mask-error-driven-loop-20261205/e402-ternopil-blind-boundary-lock.json"
)
LOCK_SHA = "97e85c62c455baf92d4066ce09b76590d5b78f6cc78f37887fcff909bd79a22f"
E399_VERIFICATION_SHA = "8e75a743768247a66d469f293ddc135c4b90841733e591dd3d37100134e2ba24"
E399_OPERATOR_JOIN_SHA = "de74efc07059d8dc6cb99da74ec5a7ce9bbc5b25b77680d81718d48bf09d7f3c"
AREA_TOL_UM2 = 1e-8


def points(value):
    pair = np.asarray([value["cellular_xy"], value["collagen_xy"]], dtype=float)
    require(
        pair.shape == (2, 2) and np.all(np.isfinite(pair)),
        "Invalid candidate coordinates",
    )
    return pair


def resolve_geometry(pair, shape_xy, geometry):
    mpp = geometry["native_nominal_mpp"]
    half_image = geometry["nominal_context_um"] / (2 * mpp)
    half_core = geometry["centered_assessment_um"] / (2 * mpp)
    radius = geometry["paired_disk_diameter_um"] / (2 * mpp)
    shape = np.asarray(shape_xy, dtype=float)
    require(
        shape.shape == (2,) and np.all(shape > 0) and mpp > 0, "Invalid native shape"
    )
    center = np.clip(pair.mean(axis=0), half_image, shape - half_image)
    window_margins = np.r_[center - half_image, shape - center - half_image]
    core_margins = half_core - np.max(np.abs(pair - center), axis=1) - radius
    gap = np.linalg.norm(pair[0] - pair[1]) - 2 * radius
    return {
        "context_center_xy": center.tolist(),
        "minimum_context_margin_um": float(mpp * window_margins.min()),
        "minimum_disk_core_margin_um": float(mpp * core_margins.min()),
        "interdisk_gap_um": float(mpp * gap),
        "geometry_pass": bool(
            np.all(window_margins >= -1e-9)
            and np.all(core_margins >= -1e-9)
            and gap >= -1e-9
        ),
    }


def area_at(mask, point, radius, mpp):
    x0, y0 = np.floor(point - radius).astype(int)
    x1, y1 = np.ceil(point + radius).astype(int)
    require(
        0 <= x0 < x1 <= mask.shape[1] and 0 <= y0 < y1 <= mask.shape[0],
        "Disk exceeds native image",
    )
    region = (slice(y0, y1), slice(x0, x1))
    weights = independent_weights(point, radius, 1, region) * mpp**2
    area = math.pi * (mpp * radius) ** 2
    require(
        abs(weights.sum() - area) <= AREA_TOL_UM2,
        "Native disk area failed independent check",
    )
    positive = float(weights[mask[region]].sum())
    return {
        "authored_tumor_area_um2": positive,
        "area_um2": area,
        "authored_tumor_fraction": positive / area,
    }


def read_mask(path, sha, shape):
    require(
        hash_file(path) == sha and (path.stat().st_mode & 0o077) == 0,
        "Unbound private native author mask",
    )
    with Image.open(path, formats=["PNG"]) as image:
        require(
            image.size == tuple(shape) and image.mode in ("1", "L", "P", "RGB", "RGBA"),
            "Unexpected native mask shape or layout",
        )
        gray = np.asarray(image.convert("RGB"))
        require(
            (
                image.mode not in ("RGBA", "P")
                or np.all(np.asarray(image.convert("RGBA"))[..., 3] == 255)
            )
            and np.all(gray == gray[..., :1])
            and np.all((gray[..., 0] == 0) | (gray[..., 0] == 255)),
            "Author mask is not opaque binary white foreground",
        )
        return gray[..., 0] == 255


def verified_case(entry, geometry):
    review_path = Path(entry["review_json"])
    require(
        (review_path.stat().st_mode & 0o077) == 0,
        "Expected owner-only independent review",
    )
    review = read(review_path, entry["review_sha256"])
    require(
        review["alias"] == entry["blind_alias"]
        and review["he_sha256"] == entry["he_sha256"]
        and review["closed"] is True
        and review["author_mask_or_model_seen"] is False,
        "Expected an exact closed H&E-only review for each native field",
    )
    result = {
        "case": entry["case"],
        "independent_review_sha256": entry["review_sha256"],
        "finding": review["finding"],
        "limitations": review["limitations"],
        "pair_nominated": review["pair"] is not None,
    }
    if review["pair"] is None:
        return result | {"status": "abstained_in_blind_review"}
    pair = points(review["pair"])
    bounds = resolve_geometry(pair, entry["native_shape_xy"], geometry)
    if not bounds["geometry_pass"]:
        return result | bounds | {"status": "abstained_on_fixed_geometry"}
    mask = read_mask(
        Path(entry["author_mask_png"]),
        entry["author_mask_sha256"],
        entry["native_shape_xy"],
    )
    mpp = geometry["native_nominal_mpp"]
    radius = geometry["paired_disk_diameter_um"] / (2 * mpp)
    cellular, collagen = (area_at(mask, point, radius, mpp) for point in pair)
    support = (
        cellular["area_um2"] - cellular["authored_tumor_area_um2"] <= AREA_TOL_UM2
        and collagen["authored_tumor_area_um2"] <= AREA_TOL_UM2
    )
    return (
        result
        | bounds
        | {
            "cellular_disk": cellular,
            "collagen_candidate_disk": collagen,
            "status": "valid_geometry_and_author_mask_support"
            if support
            else "abstained_on_author_mask_support",
        }
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-join", required=True, type=Path)
    parser.add_argument("--private-join-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    require((args.private_join.stat().st_mode & 0o077) == 0, "Expected owner-only join")
    lock = read(LOCK, LOCK_SHA)
    join = read(args.private_join, args.private_join_sha256)
    aliases = [entry["case"] for entry in join["cases"]]
    require(
        aliases == ["ID0006", "ID0004", "ID0005", "ID0002"]
        and join["roster_sha256"] == lock["roster_sha256"]
        and join["e399_verification_sha256"] == E399_VERIFICATION_SHA
        and join["e399_operator_join_sha256"] == E399_OPERATOR_JOIN_SHA,
        "The original four-case comparison set changed",
    )
    results = [verified_case(entry, lock["geometry"]) for entry in join["cases"]]
    write(
        args.output,
        {
            "experiment": "E402",
            "protocol_sha256": LOCK_SHA,
            "worker_sha256": hash_file(Path(__file__)),
            "e399_verification_sha256": join["e399_verification_sha256"],
            "e399_operator_join_sha256": join["e399_operator_join_sha256"],
            "bound_private_join_sha256": args.private_join_sha256,
            "closed_reviews": len(results),
            "author_mask_supported_pairs": sum(
                r["status"] == "valid_geometry_and_author_mask_support" for r in results
            ),
            "independent_collagen_reference": False,
            "model_forwards": 0,
            "cases": results,
        },
    )


if __name__ == "__main__":
    main()
