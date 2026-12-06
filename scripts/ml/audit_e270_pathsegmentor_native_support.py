"""Audit all full native 1024-pixel BCSS fields against the E270 label gate."""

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
    load_json,
    write_json,
)


PLAN_SHA = "8337265389be21d489ff7bf5b261c42e193c35903caa3364689ec3a6b6f8163b"


def areas(prefix, side, begin, end):
    bottom = prefix[begin + side : end + side]
    top = prefix[begin:end]
    return (bottom[:, side:] - top[:, side:]) - (bottom[:, :-side] - top[:, :-side])


def count_positions(indexed, plan, origin):
    side = plan["native_patch_size_pixels"]
    least = math.ceil(plan["minimum_native_area_fraction"] * side**2)
    height, width = indexed.shape
    valid_height, valid_width = height - side + 1, width - side + 1
    states = np.zeros((valid_height, valid_width), dtype=np.uint8)
    bits = {label: 1 << bit for bit, label in enumerate(plan["classes"])}
    by_label = {}
    deterministic_checks = [
        (y, x)
        for y in (0, valid_height // 2, valid_height - 1)
        for x in (0, valid_width // 2, valid_width - 1)
    ]
    for label, bit in bits.items():
        target = indexed == int(label)
        prefix = np.zeros((height + 1, width + 1), dtype=np.uint32)
        summed = prefix[1:, 1:]
        np.cumsum(target, axis=0, dtype=np.uint32, out=summed)
        np.cumsum(summed, axis=1, dtype=np.uint32, out=summed)
        for y, x in deterministic_checks:
            count = int(areas(prefix, side, y, y + 1)[0, x])
            if count != np.count_nonzero(target[y : y + side, x : x + side]):
                raise ValueError("Summed-area result differs from the native mask")
        n_qualify = largest = 0
        for begin in range(0, valid_height, 128):
            end = min(begin + 128, valid_height)
            footprint_count = areas(prefix, side, begin, end)
            present = footprint_count >= least
            states[begin:end] |= present.astype(np.uint8) * bit
            n_qualify += int(np.count_nonzero(present))
            largest = max(largest, int(footprint_count.max()))
        by_label[label] = {
            "qualifying_positions": n_qualify,
            "maximum_pixels_in_any_native_footprint": largest,
        }

    by_endpoint = {}
    for name, labels in plan["endpoints"].items():
        pattern = sum(bits[label] for label in labels)
        passing = (states & pattern) == pattern
        n_qualify = int(np.count_nonzero(passing))
        first = None
        if n_qualify:
            y, x = np.unravel_index(int(passing.argmax()), passing.shape)
            measured = {
                label: int(
                    np.count_nonzero(indexed[y : y + side, x : x + side] == int(label))
                )
                for label in bits
            }
            if min(measured[label] for label in labels) < least:
                raise ValueError(
                    "The chosen first window does not meet the locked gate"
                )
            first = {
                "level_zero_xyxy": [
                    int(x + origin[0]),
                    int(y + origin[1]),
                    int(x + side + origin[0]),
                    int(y + side + origin[1]),
                ],
                "source_label_pixel_counts": measured,
            }
        by_endpoint[name] = {
            "qualifying_positions": n_qualify,
            "first_row_major_window": first,
        }
    return {
        "total_full_native_positions": int(states.size),
        "required_pixels_per_class": least,
        "direct_count_checks": len(bits) * len(deterministic_checks),
        "classes": by_label,
        "endpoints": by_endpoint,
    }


def audit(plan, cache):
    manifest = load_json(
        ROOT / "bcss-vessel-check/score-ready-manifest.json",
        plan["e72_manifest_sha256"],
    )["fields"]
    geometry = load_json(
        ROOT / "bcss-vessel-check/geometry-preflight.json", plan["e72_geometry_sha256"]
    )["review_cases"]
    output = {}
    for field in manifest:
        case = field["case"]
        geom = geometry[case]
        capture = field["level_zero_capture_xyxy"]
        pitch = field["native_um_per_pixel"]
        if (
            capture != geom["context_native_capture_xyxy"]
            or pitch != geom["native_um_per_pixel"]
        ):
            raise ValueError("Pinned public source geometry disagrees")
        image_path = check(
            cache / Path(field["source_rgb_path"]).name, field["source_rgb_sha256"]
        )
        if image_path.stat().st_size != field["source_rgb_size_bytes"]:
            raise ValueError("Cached RGB capture size differs from its fixed source")
        mask_path = check(
            cache / Path(field["source_mask_path"]).name, field["source_mask_sha256"]
        )
        with Image.open(mask_path) as image:
            mask = np.asarray(image)
        bounds = geom["mask_native_bounds_xyxy"]
        if mask.shape != (bounds[3] - bounds[1], bounds[2] - bounds[0]):
            raise ValueError("Decoded mask shape differs from its source bounds")
        x0, y0, x1, y1 = common_area(capture, bounds)
        indexed = mask[y0 - bounds[1] : y1 - bounds[1], x0 - bounds[0] : x1 - bounds[0]]
        output[case] = {
            "native_pitch_micrometers_xy": pitch,
            "patch_width_height_micrometers": [
                plan["native_patch_size_pixels"] * axis for axis in pitch
            ],
            "source_rgb_sha256": field["source_rgb_sha256"],
            "source_indexed_mask_sha256": field["source_mask_sha256"],
            **count_positions(indexed, plan, (x0, y0)),
        }
    return {
        "experiment": plan["experiment"],
        "plan_sha256": PLAN_SHA,
        "total_full_native_crop_positions": sum(
            row["total_full_native_positions"] for row in output.values()
        ),
        "per_endpoint": {
            name: {
                "qualifying_positions": sum(
                    row["endpoints"][name]["qualifying_positions"]
                    for row in output.values()
                ),
                "qualifying_donors": sum(
                    row["endpoints"][name]["qualifying_positions"] > 0
                    for row in output.values()
                ),
            }
            for name in plan["endpoints"]
        },
        "native_rgb_decodes": 0,
        "model_predictions": 0,
        "donors": output,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = load_json(ROOT / "e270-pathsegmentor-native-plan.json", PLAN_SHA)
    write_json(args.out, audit(plan, args.cache))
    print(digest(args.out))


if __name__ == "__main__":
    main()
