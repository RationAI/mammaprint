"""Score sealed Lyon M2 registration landmarks against exact TIFF row fragments."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from audit_e343_lyon_m2_registration import (
    darkness,
    offsets,
    rotated_template,
    row_plan,
    sha,
    write_json,
)
from PIL import Image
from scipy import ndimage


def load_native(plan, records, root, source):
    x0, y0, x1, y1 = plan["rect_inclusive_xyxy"]
    shape = (y1 - y0 + 1, x1 - x0 + 1)
    result = np.full(shape, np.nan, dtype=np.float32)
    side = source["native_tile_side"]
    for row in plan["ranges"]:
        name = row["file"]
        rec = records[name]
        path = root / name
        expected_range = (
            f"bytes {row['start']}-{row['end_inclusive']}/{source['native_bytes']}"
        )
        if (
            rec["status"] != 206
            or rec["content_range"] != expected_range
            or any(rec[key] != row[key] for key in ("bytes", "start", "end_inclusive"))
            or path.stat().st_size != row["bytes"]
            or sha(path) != rec["sha256"]
        ):
            raise ValueError(f"Native row receipt failed for {name}")
        tilex, tiley = row["tile_xy"]
        top = tiley * side + row["first_stored_row"]
        left = tilex * side
        xa, xb = max(x0, left), min(x1 + 1, left + side)
        row_count = row["last_stored_row"] - row["first_stored_row"] + 1
        data = np.fromfile(path, dtype=np.uint8).reshape(row_count, side, 3)
        dest = result[top - y0 : top - y0 + row_count, xa - x0 : xb - x0]
        if np.any(np.isfinite(dest)):
            raise ValueError("Unexpected overlap between row fragments")
        dest[:] = darkness(data[:, xa - left : xb - left])
    if not np.all(np.isfinite(result)):
        raise ValueError("Incomplete native rectangle")
    return result


def subpixel_offset(low, mid, high):
    denominator = low - 2 * mid + high
    if denominator >= 0:
        return 0.0
    return float(np.clip((low - high) / (2 * denominator), -0.5, 0.5))


def peak_match(image, template, search, origin_xy):
    surface = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
    y, x = np.unravel_index(np.argmax(surface), surface.shape)
    maximum = float(surface[y, x])
    interior = 0 < x < 2 * search and 0 < y < 2 * search
    px, py = float(x), float(y)
    if interior:
        px += subpixel_offset(*surface[y, x - 1 : x + 2])
        py += subpixel_offset(*surface[y - 1 : y + 2, x])
    mask = np.ones(surface.shape, dtype=bool)
    mask[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4] = False
    second = float(np.max(surface[mask]))
    translation_xy = np.add(origin_xy, [px - search, py - search])
    return {
        "correlation": maximum,
        "translation_xy_preview_equivalent": translation_xy.tolist(),
        "within_orientation_margin": maximum - second,
        "interior_peak": bool(interior),
    }


def score_landmark(lock, preview, shape, point, matrix, t0, search, rect, antialiased):
    radius = lock["landmarks"]["patch_side_preview_px"] // 2
    scale = lock["source"]["geo_hires_scalef"]
    center = offsets(lock, shape, [point], [matrix], t0)[0] - rect[:2]
    base = np.arange(-radius - search, radius + search + 1) / scale
    ys, xs = np.meshgrid(center[1] + base, center[0] + base, indexing="ij")
    if (
        min(np.min(xs), np.min(ys)) < 0
        or np.max(xs) >= antialiased.shape[1] - 1
        or np.max(ys) >= antialiased.shape[0] - 1
    ):
        raise ValueError("Search would extend beyond the sealed row fragments")
    image = ndimage.map_coordinates(antialiased, [ys, xs], order=1, prefilter=False)
    x, y = point
    template = preview[y - radius : y + radius + 1, x - radius : x + radius + 1]
    oriented = rotated_template(template, matrix)
    return peak_match(image, oriented, search, t0)


def registration_result(args):
    selection = json.loads(args.selection.read_text())
    lock = json.loads(args.protocol.read_text())
    if (
        selection["phase"] != "planned_scout"
        or sha(args.selection) != args.selection_sha
        or sha(args.protocol) != args.protocol_sha
        or sha(args.preview) != selection["preview_sha256"]
    ):
        raise ValueError("Frozen sources changed or did not qualify")
    transport = json.loads(args.receipt.read_text())
    records = {row["file"]: row for row in transport["ranges"]}
    if len(records) != len(transport["ranges"]):
        raise ValueError("Duplicate exact-range receipt")
    stage_plans = {"scout_fit": selection["scout"]}
    stage2 = None
    if args.stage2_plan:
        stage2 = json.loads(args.stage2_plan.read_text())
        if (
            stage2["phase"] != "qualified_scout_planned_confirmation"
            or stage2["selection_sha256"] != args.selection_sha
            or stage2["protocol_sha256"] != args.protocol_sha
            or sha(args.stage2_plan) != args.stage2_sha
        ):
            raise ValueError("Unsealed confirmation geometry")
        stage_plans = stage2["confirmation_plans"]

    if {r["file"] for p in stage_plans.values() for r in p["ranges"]} != set(records):
        raise ValueError("Receipt does not have exactly the requested ranges")
    with Image.open(args.preview) as im:
        preview = darkness(np.asarray(im))
    shape = selection["preview_shape_xy"]
    fixed = lock["registration"]
    geom = lock["geometry"]
    matrices = np.array(geom["candidate_matrices_xy_order"])
    landmarks = selection["landmarks"]
    sigma = 0.45 / lock["source"]["geo_hires_scalef"]
    base = {
        "experiment": "E346",
        "protocol_sha256": args.protocol_sha,
        "selection_sha256": args.selection_sha,
        "native_receipt_sha256": sha(args.receipt),
        "native_read_bytes": sum(row["bytes"] for row in records.values()),
        "native_ranges_completed": len(records),
        "physical_scanner_calibration_verified": False,
    }
    if not stage2:
        plan = stage_plans["scout_fit"]
        native = load_native(plan, records, args.receipt.parent, lock["source"])
        filtered = ndimage.gaussian_filter(
            native, sigma=sigma, truncate=3.0, mode="nearest"
        )
        search = geom["scout_max_translation_preview_equivalent_px_per_axis"]
        point = landmarks["scout_fit"]["xy"]
        scores = [
            score_landmark(
                lock,
                preview,
                shape,
                point,
                matrix,
                np.zeros(2),
                search,
                np.array(plan["rect_inclusive_xyxy"]),
                filtered,
            )
            for matrix in matrices
        ]
        ranking = sorted(
            range(len(scores)), key=lambda i: (-scores[i]["correlation"], i)
        )
        best, runner_up = ranking[:2]
        winner = scores[best]
        delta = winner["correlation"] - scores[runner_up]["correlation"]
        eligible = (
            winner["interior_peak"]
            and winner["correlation"] >= fixed["minimum_scout_correlation"]
            and delta >= fixed["minimum_scout_margin_over_next_orientation"]
            and winner["within_orientation_margin"]
            >= fixed["minimum_scout_margin_over_next_position_outside_3_px_chebyshev"]
        )
        output = base | {
            "scout_scores_by_matrix_index": scores,
            "scout_best_matrix_index": best,
            "scout_margin_over_next_orientation": delta,
            "scout_qualified": eligible,
        }
        if not eligible:
            write_json(
                args.output,
                output
                | {
                    "phase": "abstained_after_native_scout",
                    "native_axis_and_origin_verified": False,
                },
            )
            return
        translation = np.rint(winner["translation_xy_preview_equivalent"]).astype(int)
        search = geom[
            "later_max_translation_from_rounded_scout_preview_equivalent_px_per_axis"
        ]
        radius = lock["landmarks"]["patch_side_preview_px"] // 2 + search + 3
        plans = {}
        for role, details in landmarks.items():
            if role == "scout_fit":
                continue
            center = offsets(
                lock, shape, [details["xy"]], [matrices[best]], translation
            )
            plans[role] = row_plan(
                lock, center, radius / lock["source"]["geo_hires_scalef"], role
            )
        count = len(plan["ranges"]) + sum(len(p["ranges"]) for p in plans.values())
        size = plan["bytes"] + sum(p["bytes"] for p in plans.values())
        if (
            count > lock["transport"]["max_combined_native_ranges"]
            or size > lock["transport"]["max_combined_native_bytes"]
        ):
            write_json(
                args.output,
                output
                | {
                    "phase": "abstained_confirmation_budget",
                    "native_axis_and_origin_verified": False,
                },
            )
            return
        write_json(
            args.output,
            output
            | {
                "phase": "qualified_scout_planned_confirmation",
                "confirmation_plans": plans,
                "rounded_scout_translation_xy_preview_equivalent": translation.tolist(),
                "combined_native_ranges": count,
                "combined_native_bytes": size,
                "native_axis_and_origin_verified": False,
            },
        )
        return

    best = stage2["scout_best_matrix_index"]
    matrix = matrices[best]
    t0 = np.array(stage2["rounded_scout_translation_xy_preview_equivalent"])
    search = geom[
        "later_max_translation_from_rounded_scout_preview_equivalent_px_per_axis"
    ]
    scores = {"scout_fit": stage2["scout_scores_by_matrix_index"][best]}
    for role, plan in stage_plans.items():
        native = load_native(plan, records, args.receipt.parent, lock["source"])
        filtered = ndimage.gaussian_filter(
            native, sigma=sigma, truncate=3.0, mode="nearest"
        )
        scores[role] = score_landmark(
            lock,
            preview,
            shape,
            landmarks[role]["xy"],
            matrix,
            t0,
            search,
            np.array(plan["rect_inclusive_xyxy"]),
            filtered,
        )
    fits = ["scout_fit", "fit_1", "fit_2"]
    field = "translation_xy_preview_equivalent"
    translation = np.median([scores[role][field] for role in fits], axis=0)
    residuals = {
        role: float(np.linalg.norm(np.array(point[field]) - translation))
        for role, point in scores.items()
    }
    fits_pass = (
        max(residuals[r] for r in fits)
        <= fixed["maximum_fit_residual_euclidean_preview_equivalent_px"]
    )
    held_pass = (
        max(residuals[r] for r in ("holdout_1", "holdout_2"))
        <= fixed["maximum_each_holdout_residual_euclidean_preview_equivalent_px"]
    )
    loc_pass = all(
        v["interior_peak"]
        and v["correlation"] >= fixed["minimum_other_landmark_correlation"]
        for k, v in scores.items()
        if k != "scout_fit"
    )
    eligible = fits_pass and held_pass and loc_pass
    scale = lock["source"]["geo_hires_scalef"]
    dest_center = (np.array(lock["source"]["native_shape_xy"]) - 1) / 2
    src_center = (np.array(shape) - 1) / 2
    offset = dest_center + (translation - matrix @ src_center) / scale
    output = base | {
        "phase": "verified_native_orientation_and_translation"
        if eligible
        else "abstained_after_native_confirmation",
        "scout_receipt_sha256": stage2["native_receipt_sha256"],
        "combined_native_bytes": stage2["combined_native_bytes"],
        "combined_native_ranges": stage2["combined_native_ranges"],
        "native_axis_and_origin_verified": eligible,
        "scout_best_matrix_index": best,
        "scores_by_landmark": scores,
        "residuals_preview_equivalent_px": residuals,
        "fit_translation_xy_preview_equivalent": translation.tolist(),
        "native_xy_from_geo_fullres_col_row": {
            "matrix": matrix.tolist(),
            "offset_xy": offset.tolist(),
        }
        if eligible
        else None,
    }
    write_json(args.output, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("selection", "protocol", "preview", "receipt", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("selection-sha", "protocol-sha"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--stage2-plan", type=Path)
    parser.add_argument("--stage2-sha")
    registration_result(parser.parse_args())


if __name__ == "__main__":
    main()
