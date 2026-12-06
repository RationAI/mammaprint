"""Count native same-field public BCSS compartment support without scoring images."""

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.ml.e264_nbt_bcss_controls import (
    ROOT,
    check,
    common_area,
    digest,
    indexed_support,
    load_json,
    write_json,
)


PLAN_SHA = "f83ebc0e1aa494775762824021a7197c48ac3e58703073c7649130ebbaebc809"


def audit(plan, cache, manifest, geometry):
    results = {}
    for entry in manifest:
        case = entry["case"]
        geom = geometry[case]
        capture = entry["level_zero_capture_xyxy"]
        bounds = geom["mask_native_bounds_xyxy"]
        pitch_x, pitch_y = entry["native_um_per_pixel"]
        width = math.floor(plan["native_window_nominal_micrometers"] / pitch_x)
        height = math.floor(plan["native_window_nominal_micrometers"] / pitch_y)
        if (
            capture != geom["context_native_capture_xyxy"]
            or [
                pitch_x,
                pitch_y,
            ]
            != geom["native_um_per_pixel"]
        ):
            raise ValueError("The original public geometry records disagree")
        image_path = cache / Path(entry["source_rgb_path"]).name
        if image_path.stat().st_size != entry["source_rgb_size_bytes"]:
            raise ValueError(
                "The cached RGB body size differs from the original capture"
            )
        check(image_path, entry["source_rgb_sha256"])
        label_path = cache / Path(entry["source_mask_path"]).name
        with Image.open(check(label_path, entry["source_mask_sha256"])) as image:
            mask = np.asarray(image)
        if mask.shape != (bounds[3] - bounds[1], bounds[2] - bounds[0]):
            raise ValueError(
                "The indexed labels differ from the original native bounds"
            )

        per_class = dict.fromkeys(plan["classes"], 0)
        endpoints = dict.fromkeys(plan["endpoints"], 0)
        first = {}
        n_boxes = 0
        min_pixels = math.ceil(plan["minimum_native_area_fraction"] * width * height)
        x0, y0, x1, y1 = common_area(capture, bounds)
        for y in range(y0, y1 - height + 1, height):
            for x in range(x0, x1 - width + 1, width):
                box = [x, y, x + width, y + height]
                counts = indexed_support(mask, box, bounds)
                present = {
                    label for label in per_class if counts.get(label, 0) >= min_pixels
                }
                n_boxes += 1
                for label in present:
                    per_class[label] += 1
                for name, labels in plan["endpoints"].items():
                    if present.issuperset(labels):
                        endpoints[name] += 1
                        first.setdefault(
                            name, {"level_zero_xyxy": box, "label_pixels": counts}
                        )
        results[case] = {
            "native_pitch_micrometers_xy": [pitch_x, pitch_y],
            "native_window_shape_xy": [width, height],
            "physical_window_size_micrometers_xy": [width * pitch_x, height * pitch_y],
            "fixed_common_geometry_level_zero_xyxy": [x0, y0, x1, y1],
            "matched_image_sha256": entry["source_rgb_sha256"],
            "matched_original_mask_sha256": entry["source_mask_sha256"],
            "eligible_full_grid_boxes": n_boxes,
            "minimum_native_class_pixels": min_pixels,
            "box_counts_per_class": per_class,
            "box_counts_per_endpoint": endpoints,
            "first_box_per_endpoint": first,
        }
    return {
        "experiment": plan["experiment"],
        "plan_sha256": PLAN_SHA,
        "donors": results,
        "total_full_grid_boxes": sum(
            row["eligible_full_grid_boxes"] for row in results.values()
        ),
        "per_endpoint": {
            name: {
                "qualifying_footprints": sum(
                    row["box_counts_per_endpoint"][name] for row in results.values()
                ),
                "qualifying_donors": sum(
                    row["box_counts_per_endpoint"][name] > 0 for row in results.values()
                ),
            }
            for name in plan["endpoints"]
        },
        "new_image_bytes_transferred": 0,
        "native_rgb_decodes": 0,
        "prediction_reads": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = load_json(ROOT / "e266-cached-region-support-plan.json", PLAN_SHA)
    manifest = load_json(
        ROOT / "bcss-vessel-check/score-ready-manifest.json",
        plan["e72_manifest_sha256"],
    )["fields"]
    geometry = load_json(
        ROOT / "bcss-vessel-check/geometry-preflight.json", plan["e72_geometry_sha256"]
    )["review_cases"]
    write_json(args.out, audit(plan, args.cache, manifest, geometry))
    print(digest(args.out))


if __name__ == "__main__":
    main()
