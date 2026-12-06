"""Verify three already-downloaded NCBI785 display tiles without network I/O."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


EXPECTED_JPEGS = {
    "he": (64413, "6ada1ff36a2a60588b922d842b7b74115f9355aa5de16a6fb31f751558f90e4a"),
    "gt": (94606, "28fff03b6eca6386b3f8a30931a2bf3aadb832a8df9bcb7e33f21d146b25a98b"),
    "pred": (95370, "e2e999fe32e920f7fc2175c358afd77372f9d3e6ad89d02ccbf4217a232628ac"),
}
TILE_SIZE = 514
MARGIN = 8
CENTER_STOP = TILE_SIZE - MARGIN
HALF_SUPPORT = (CENTER_STOP - MARGIN) // 2
QUADRANTS = {
    "upper_left": (slice(0, HALF_SUPPORT), slice(0, HALF_SUPPORT)),
    "upper_right": (slice(0, HALF_SUPPORT), slice(HALF_SUPPORT, None)),
    "lower_left": (slice(HALF_SUPPORT, None), slice(0, HALF_SUPPORT)),
    "lower_right": (slice(HALF_SUPPORT, None), slice(HALF_SUPPORT, None)),
}


def load_tile(directory, name):
    path = directory / f"{name}.jpg"
    payload = path.read_bytes()
    observed = (len(payload), hashlib.sha256(payload).hexdigest())
    if observed != EXPECTED_JPEGS[name]:
        raise ValueError(f"{name} JPEG bytes do not match the verifiable input")
    with Image.open(path) as image:
        if (image.format, image.mode, image.size) != (
            "JPEG",
            "RGB",
            (TILE_SIZE, TILE_SIZE),
        ):
            raise ValueError(f"{name} JPEG is not the expected RGB interior tile")
        return np.asarray(image, dtype=np.int16)


def summarize(values, *, maximize=False):
    opt = max if maximize else min
    best = opt(values.values())
    return {
        "zero_displacement": values[(0, 0)],
        "best_displacements_xy": [offset for offset, v in values.items() if v == best],
        "best": best,
        "best_nonzero": opt(v for offset, v in values.items() if offset != (0, 0)),
    }


def align(reference, layer):
    fixed_center = reference[MARGIN:CENTER_STOP, MARGIN:CENTER_STOP]
    primary = {}
    secondary = {}
    local_secondary = {name: {} for name in QUADRANTS}
    for dy in range(-MARGIN, MARGIN + 1):
        for dx in range(-MARGIN, MARGIN + 1):
            displacement = (dx, dy)
            moved = layer[
                MARGIN + dy : CENTER_STOP + dy, MARGIN + dx : CENTER_STOP + dx
            ]
            rgb_sum = np.abs(moved - fixed_center).sum(axis=-1, dtype=np.int16)
            concordant = rgb_sum <= 15
            primary[displacement] = float(np.quantile(rgb_sum, 0.25)) / 3
            secondary[displacement] = float(concordant.mean())
            for name, region in QUADRANTS.items():
                local_secondary[name][displacement] = float(concordant[region].mean())
    return {
        "absolute_rgb_difference_25th_percentile": summarize(primary),
        "rgb_difference_at_most_five_fraction": summarize(secondary, maximize=True),
        "quadrant_rgb_difference_at_most_five_fraction": {
            name: summarize(values, maximize=True)
            for name, values in local_secondary.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tile-dir", required=True, type=Path)
    args = parser.parse_args()
    layers = {name: load_tile(args.tile_dir, name) for name in EXPECTED_JPEGS}
    reference = layers["he"]
    control_xy = (-3, 4)
    control = np.roll(reference, shift=control_xy[::-1], axis=(0, 1))
    control_result = align(reference, control)
    primary_control = control_result["absolute_rgb_difference_25th_percentile"]
    if primary_control["best_displacements_xy"] != [control_xy]:
        raise ValueError("The method did not recover the declared synthetic shift")
    receipt = {
        "input_sha256": {name: digest for name, (_, digest) in EXPECTED_JPEGS.items()},
        "tile_shape_rgb": [TILE_SIZE, TILE_SIZE, 3],
        "body_bytes_total": sum(size for size, _ in EXPECTED_JPEGS.values()),
        "candidate_offsets": (2 * MARGIN + 1) ** 2,
        "constant_support_pixels": (CENTER_STOP - MARGIN) ** 2,
        "synthetic_shift_control_xy": list(control_xy),
        "synthetic_shift_recovered_xy": primary_control["best_displacements_xy"],
        "comparison_with_he": {
            name: align(reference, layers[name]) for name in ("gt", "pred")
        },
    }
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
