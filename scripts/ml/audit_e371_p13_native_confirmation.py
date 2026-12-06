"""Fit exact P13 native landmarks before releasing the two held-out matches."""

import argparse
import gzip
import io
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from scripts.ml.audit_e341_lyon_m2_native_structure import hash_file, require, write
from scripts.ml.audit_e343_lyon_m2_registration import darkness
from scripts.ml.audit_e368_p13_preview_landmarks import get_json
from scripts.ml.audit_e370_p13_native_scout import load_matcher, pixels_in_rect


LOCK_SHA = "5a58a1e596b84cd858d740cd9c5cd31b650147167cf470439ecb9454f1dc064d"
FITS = ("fit_1", "fit_2")
HELD = ("holdout_1", "holdout_2")


def load(args):
    lock = get_json(args.lock, LOCK_SHA)
    pins = lock["pins"]
    e367 = get_json(args.e367, pins["e367_tile_index"])
    e368 = get_json(args.e368, pins["e368_preview"])
    e370 = get_json(args.e370, pins["e370_scout"])
    policy = get_json(args.e343, pins["e343_predeclared_matcher"])
    plan = e370["confirmation_plan"]
    require(
        e370["status"]
        == "qualified_scout_confirmation_abstained_under_original_combined_cap"
        and e370["passes_scout_gate"]
        and not plan["passes_original_cap"],
        "The original cap abstention must remain the immutable baseline",
    )
    require(
        e367["exact_publisher_head"]["native_canonical"]["url"] == lock["source"]
        and e367["exact_publisher_head"]["native_canonical"]["content_length"]
        == lock["size"],
        "Selected native TIFF changed",
    )
    for role, key, counter in (
        ("new_fit_ranges", "fit_intervals", "exact_new_fit_bytes"),
        (
            "new_holdout_only_ranges",
            "holdout_only_intervals",
            "exact_new_holdout_bytes",
        ),
    ):
        require(
            [[row["tile_id"], row["start"], row["end_inclusive"]] for row in plan[role]]
            == lock[key]
            and sum(row["bytes"] for row in plan[role]) == lock[counter],
            "Exact new confirmation intervals changed",
        )
    require(
        lock["exact_new_fit_bytes"] + lock["exact_new_holdout_bytes"]
        == lock["exact_new_total_bytes"]
        and lock["exact_new_total_bytes"] + e370["accepted_native_body_bytes"]
        == lock["exact_combined_with_e370_bytes"]
        == plan["combined_bytes_including_scout"],
        "Combined continuation byte scope changed",
    )
    require(
        hash_file(args.preview) == e368["accepted"]["preview"]["sha256"],
        "Exact author preview changed",
    )
    with gzip.open(args.preview, "rb") as stream:
        cap = policy["source"]["preview_max_expanded_bytes"]
        png = stream.read(cap + 1)
    require(len(png) <= cap, "Preview exceeded its original expanded limit")
    with Image.open(io.BytesIO(png)) as image:
        preview = darkness(np.asarray(image))
    native = e367["native_structure"]
    return lock, e368, e370, policy, plan, native, preview


def match_roles(args, payload, roles):
    lock, e368, e370, policy, plan, native, preview = payload
    scale = e368["loupe_geometry"]["geo_hires_scalef"]
    shape = e368["author_preview_dimensions_xy"]
    binding = {
        "source": {
            "native_shape_xy": native["ome_dimensions_xy"],
            "geo_hires_scalef": scale,
        },
        "landmarks": policy["landmarks"],
    }
    matcher = load_matcher(lock["pins"]["e346_matcher_worker"])
    matrix = np.asarray(e370["best_matrix"])
    position = np.asarray(e370["rounded_scout_translation_xy_preview_equivalent"])
    window = policy["geometry"][
        "later_max_translation_from_rounded_scout_preview_equivalent_px_per_axis"
    ]
    values, unique, coverage = {}, {}, {}
    for role in roles:
        tile_plan = plan["exact_landmark_plans"][role]
        rgb, ranges = pixels_in_rect(lock, args.raw, tile_plan, native)
        filtered = ndimage.gaussian_filter(
            darkness(rgb), sigma=0.45 / scale, truncate=3.0, mode="nearest"
        )
        landmark = e368["landmark_plan"]["landmarks"][role]["xy"]
        values[role] = matcher(
            binding,
            preview,
            shape,
            landmark,
            matrix,
            position,
            window,
            np.asarray(tile_plan["rect_inclusive_xyxy"]),
            filtered,
        )
        coverage[role] = rgb.shape[0] * rgb.shape[1]
        unique.update({x["tile_id"]: x for x in ranges})
    return values, unique, coverage


def fit_stage(args, payload):
    lock, e368, e370, policy, plan, native, _ = payload
    fitted, receipts, coverage = match_roles(args, payload, FITS)
    fit = {
        "scout_fit": e370["scores_by_matrix_index"][e370["best_matrix_index"]]
    } | fitted
    t = np.median(
        [row["translation_xy_preview_equivalent"] for row in fit.values()], axis=0
    )
    residuals = {
        key: float(
            np.linalg.norm(np.asarray(row["translation_xy_preview_equivalent"]) - t)
        )
        for key, row in fit.items()
    }
    thresholds = policy["registration"]
    qualified = max(residuals.values()) <= thresholds[
        "maximum_fit_residual_euclidean_preview_equivalent_px"
    ] and all(
        row["interior_peak"]
        and row["correlation"] >= thresholds["minimum_other_landmark_correlation"]
        for row in fitted.values()
    )
    matrix = np.asarray(e370["best_matrix"])
    scale = e368["loupe_geometry"]["geo_hires_scalef"]
    offset = (np.asarray(native["ome_dimensions_xy"]) - 1) / 2 + (
        t - matrix @ ((np.asarray(e368["author_preview_dimensions_xy"]) - 1) / 2)
    ) / scale
    require(
        len(receipts) == len(plan["new_fit_ranges"])
        and sum(r["bytes"] for r in receipts.values()) == lock["exact_new_fit_bytes"],
        "Prescribed fit-only tile bytes changed",
    )
    return {
        "experiment": "E371",
        "protocol_sha256": LOCK_SHA,
        "stage": "frozen_fit_before_holdout_access",
        "fit_passed": bool(qualified),
        "fit_scores_by_landmark": fit,
        "fit_residuals_preview_equivalent_px": residuals,
        "fitted_translation_preview_equivalent_xy": t.tolist(),
        "fit_only_candidate_geo_fullres_to_native_xy": {
            "matrix": matrix.tolist(),
            "offset_xy": offset.tolist(),
        },
        "fit_accepted_tile_receipts": list(receipts.values()),
        "fit_ncc_pixel_coverage": coverage,
        "holdout_image_bytes_read": 0,
    }


def holdout_stage(args, payload):
    lock, e368, e370, policy, plan, _, _ = payload
    fit = get_json(args.fit_seal, args.fit_seal_sha256)
    require(
        fit["experiment"] == "E371"
        and fit["protocol_sha256"] == LOCK_SHA
        and fit["stage"] == "frozen_fit_before_holdout_access"
        and fit["fit_passed"]
        and set(fit["fit_scores_by_landmark"]) == {"scout_fit", *FITS}
        and fit["holdout_image_bytes_read"] == 0,
        "Require the exact positive fit-only seal before held-out access",
    )
    held, receipts, coverage = match_roles(args, payload, HELD)
    t = fit["fitted_translation_preview_equivalent_xy"]
    residual = {
        role: math.dist(row["translation_xy_preview_equivalent"], t)
        for role, row in held.items()
    }
    gate = policy["registration"]
    passes = all(
        held[k]["interior_peak"]
        and held[k]["correlation"] >= gate["minimum_other_landmark_correlation"]
        and residual[k]
        <= gate["maximum_each_holdout_residual_euclidean_preview_equivalent_px"]
        for k in HELD
    )
    accepted_fit = {row["tile_id"]: row for row in fit["fit_accepted_tile_receipts"]}
    require(
        all(row == accepted_fit[k] for k, row in receipts.items() if k in accepted_fit),
        "Shared fit/holdout tile differs from the frozen fit receipt",
    )
    new = [row for i, row in receipts.items() if i not in accepted_fit]
    require(
        {row["tile_id"] for row in new}
        == {row["tile_id"] for row in plan["new_holdout_only_ranges"]}
        and sum(row["bytes"] for row in new) == lock["exact_new_holdout_bytes"],
        "Held-out-only tile set or byte count differs",
    )
    scale = e368["loupe_geometry"]["geo_hires_scalef"]
    return {
        "experiment": "E371",
        "protocol_sha256": LOCK_SHA,
        "e370_scout_sha256": lock["pins"]["e370_scout"],
        "e368_preview_sha256": lock["pins"]["e368_preview"],
        "stage": "verified_native_orientation_and_translation"
        if passes
        else "abstained_after_native_holdout",
        "native_axis_and_origin_verified": passes,
        "absolute_scanner_calibration_independently_verified": False,
        "fit_only_seal_sha256": args.fit_seal_sha256,
        "fit_only_common_transform": fit["fit_only_candidate_geo_fullres_to_native_xy"],
        "fit_scores": fit["fit_scores_by_landmark"],
        "holdout_scores": held,
        "fit_residuals_preview_equivalent_px": fit[
            "fit_residuals_preview_equivalent_px"
        ],
        "holdout_residuals_preview_equivalent_px": residual,
        "holdout_residuals_native_px": {k: v / scale for k, v in residual.items()},
        "maximum_heldout_residual_native_px": max(residual.values()) / scale,
        "accepted_scout_native_bytes": e370["accepted_native_body_bytes"],
        "fit_accepted_native_bytes": sum(r["bytes"] for r in accepted_fit.values()),
        "heldout_only_native_bytes": sum(r["bytes"] for r in new),
        "combined_native_bytes": lock["exact_combined_with_e370_bytes"],
        "fit_only_tile_receipts": list(accepted_fit.values()),
        "new_holdout_only_tile_receipts": new,
        "holdout_ncc_pixel_coverage": coverage,
        "independent_tiff_deflate_decode_matches_all_tiles": True,
        "witness": "Measured held-out image residual and not a statistical accuracy guarantee outside the presealed region.",
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "holdout"))
    for name in ("lock", "e367", "e368", "e370", "e343", "raw", "preview", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--fit-seal", type=Path)
    parser.add_argument("--fit-seal-sha256")
    args = parser.parse_args()
    payload = load(args)
    result = (
        fit_stage(args, payload)
        if args.stage == "fit"
        else holdout_stage(args, payload)
    )
    write(args.output, result)


if __name__ == "__main__":
    main()
