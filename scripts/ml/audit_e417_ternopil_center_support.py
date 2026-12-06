"""Verify how much author-component support was visible near the crop center."""

import argparse
import os
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import ndimage

from scripts.ml.audit_e341_lyon_m2_native_structure import (
    hash_file,
    read,
    require,
    write,
)
from scripts.ml.audit_e402_ternopil_boundary_support import read_mask


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "outputs/mask-error-driven-loop-20261205"
LOCK_NAME = "e417-ternopil-center-support-lock.json"
LOCK_SHA = "cb38b0153050b684512c496f354b00d297204ae7fa55fc8c530789ec67438dd9"


def verify_view(labels, objects, role, side, mpp):
    component = role["component_native_label"]
    crop = objects[component - 1]
    ys, xs = np.nonzero(labels[crop] == component)
    ys, xs = ys + crop[0].start, xs + crop[1].start
    require(len(xs) > 0, "Empty expected native component")
    exact_center = [
        Fraction(2 * int(cells.sum()) + len(cells), 2 * len(cells))
        for cells in (xs, ys)
    ]
    x0, y0, x1, y1 = role["outward_native_export_bounds_xyxy"]
    cx, cy = x0 + (x1 - x0 - side) // 2, y0 + (y1 - y0 - side) // 2
    mid = labels[cy : cy + side, cx : cx + side]
    bbox = [crop[1].start, crop[0].start, crop[1].stop, crop[0].stop]
    require(
        exact_center == [Fraction(x) for x in role["centroid_native_xy_rational"]]
        and bbox == role["native_component_bbox_xyxy"]
        and len(xs) * round(mpp * 1000) ** 2
        == role["exact_component_native_area_quanta2"]
        and mid.shape == (side, side),
        "Original component label, area, extent or exact centroid changed",
    )
    center_x, center_y = map(float, exact_center)
    x_distance = np.maximum(0, np.maximum(xs - center_x, center_x - (xs + 1)))
    y_distance = np.maximum(0, np.maximum(ys - center_y, center_y - (ys + 1)))
    distance_um = mpp * float(np.hypot(x_distance, y_distance).min())
    positive = int(np.count_nonzero(mid == component))
    require(
        positive
        == int(
            np.count_nonzero(
                (xs >= cx) & (xs < cx + side) & (ys >= cy) & (ys < cy + side)
            )
        ),
        "Independent component intersection with the center window disagrees",
    )
    return {
        "centroid_touches_selected_component": distance_um == 0,
        "centroid_distance_to_selected_component_um": distance_um,
        "selected_component_fraction_of_center_square": positive / mid.size,
        "selected_component_fraction_in_center_square": positive / len(xs),
        "any_authored_label_fraction_of_center_square": float(np.mean(mid > 0)),
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("native-binding", "view-binding", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    args = parser.parse_args()
    lock = read(REPORT / LOCK_NAME, LOCK_SHA)
    source = {
        row["case"]: row
        for row in read(args.native_binding, lock["e399_native_case_binding_sha256"])
    }
    views = read(args.view_binding, lock["e411_private_view_binding_sha256"])[
        "owner_only_role_and_source_mapping"
    ]
    review = read(
        REPORT / "e414-ternopil-opening-blind-review.json",
        lock["e414_closed_aggregate_sha256"],
    )
    require(
        set(views) == set(source) == set(review["source_cases"]),
        "The original four closed case pairs must agree",
    )
    results = {}
    for case in sorted(views):
        study = source[case]
        mask = read_mask(
            Path(study["normalized_mask"]),
            study["normalized_mask_sha256"],
            (4096, 3286),
        )
        labels, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.int8))
        objects = ndimage.find_objects(labels)
        results[case] = {}
        for role, binding in views[case]["role_mapping"].items():
            measured = verify_view(
                labels,
                objects,
                binding,
                lock["central_square_native_pixels"],
                lock["native_nominal_mpp"],
            )
            reading = review["source_cases"][case]["matched_views"][role]
            results[case][role] = measured | {
                "closed_visual_pattern": reading["central_pattern"]
            }
    write(
        args.output,
        {
            "experiment": "E417",
            "protocol_sha256": LOCK_SHA,
            "worker_sha256": hash_file(Path(__file__)),
            "scored_center_square_native_px": lock["central_square_native_pixels"],
            "component_support": results,
            "h_and_e_pixels_read": 0,
            "model_forwards": 0,
        },
    )


if __name__ == "__main__":
    main()
