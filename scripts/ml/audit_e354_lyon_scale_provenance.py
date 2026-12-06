"""Compare nominal Visium lattice scales and deposited Space Ranger support sizes."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np


DIRECTIONS = ((0, 2), (1, 1), (1, -1))
POSITION_PINS = {
    "M2": "55566975bfc15a3c3f0bc8903e53ccae7fc9ab1b41fcae25f13829e91a1b701b",
    "M5": "b96f7fc623bd34ba0411d5d075293aadf3a979f44da9e0b6bd76e6111eb1b364",
}
SCALE_PINS = {
    "M2": "1b6512c79b47895a4c24a567b0705adc98e3e2db1fa8ca2f2b2382002a76c3eb",
    "M5": "1d1e7e49327541b81580cc014756a4cb6905630b779ad0bd35e590c83c25d32e",
}
PITCH_UM = 100.0
CAPTURE_DIAMETER_UM = 55.0
VISUALIZATION_COMPARISON_DIAMETER_UM = 65.0


def verified_payload(path, expected):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"Pinned compressed byte digest changed ({path.name})")
    return gzip.decompress(payload)


def read_positions(path, expected):
    positions = {}
    barcodes = set()
    for barcode, in_tissue, row, col, y, x in csv.reader(
        verified_payload(path, expected).decode("ascii").splitlines()
    ):
        tissue, row, col, y, x = map(int, (in_tissue, row, col, y, x))
        lattice = row, col
        if (
            lattice in positions
            or barcode in barcodes
            or tissue not in (0, 1)
            or row % 2 != col % 2
            or not (0 <= row < 78 and 0 <= col < 128)
        ):
            raise ValueError("Invalid Visium position roster")
        barcodes.add(barcode)
        positions[lattice] = (tissue, x, y)
    if len(positions) != 4_992:
        raise ValueError("Incomplete Visium position roster")
    return positions


def lattice_summary(positions):
    directional = []
    for dr, dc in DIRECTIONS:
        lengths = [
            math.dist(xy, positions[row + dr, col + dc])
            for (row, col), xy in positions.items()
            if (row + dr, col + dc) in positions
        ]
        median = statistics.median(lengths)
        directional.append(
            {
                "grid_step": [dr, dc],
                "edges": len(lengths),
                "median_distance_geo_pixels": median,
                "nominal_um_per_geo_pixel": PITCH_UM / median,
            }
        )
    nominal = PITCH_UM / statistics.median(
        row["median_distance_geo_pixels"] for row in directional
    )
    ideal_grid = np.asarray(
        [
            (PITCH_UM * col / 2, PITCH_UM * math.sqrt(3) * row / 2, 1)
            for row, col in positions
        ]
    )
    coordinates = np.asarray(list(positions.values()))
    transform = np.linalg.lstsq(ideal_grid, coordinates, rcond=None)[0]
    residual = np.linalg.norm(ideal_grid @ transform - coordinates, axis=1)
    return {
        "spots": len(positions),
        "directions": directional,
        "nominal_um_per_geo_pixel_from_direction_medians": nominal,
        "nominal_um_per_geo_pixel_principal_affine": sorted(
            (1 / np.linalg.svd(transform[:2], compute_uv=False)).tolist()
        ),
        "ideal_affine_coordinate_residual_p50_p95_max_geo_pixels": np.quantile(
            residual, (0.50, 0.95, 1.0)
        ).tolist(),
    }


def support_summary(path, expected, nominal):
    values = json.loads(verified_payload(path, expected))
    spot = float(values["spot_diameter_fullres"])
    fiducial = float(values["fiducial_diameter_fullres"])
    if min(spot, fiducial) <= 0 or not all(math.isfinite(x) for x in (spot, fiducial)):
        raise ValueError("Invalid Space Ranger support sizes")
    capture_pixels = CAPTURE_DIAMETER_UM / nominal
    return {
        "compressed_sha256": expected,
        "space_ranger_values": values,
        "capture_diameter_geo_pixels_at_nominal_scale": capture_pixels,
        "deposited_display_diameter_nominal_um": spot * nominal,
        "display_to_nominal_capture_disk_area_ratio": (spot / capture_pixels) ** 2,
        "nominal_um_per_geo_pixel_if_display_diameter_is_65_um": (
            VISUALIZATION_COMPARISON_DIAMETER_UM / spot
        ),
        "apparent_um_per_geo_pixel_if_display_diameter_is_mistaken_for_55_um": (
            CAPTURE_DIAMETER_UM / spot
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--position-dir", type=Path, required=True)
    for capture in SCALE_PINS:
        parser.add_argument(f"--{capture.lower()}-scale", type=Path, required=True)
    args = parser.parse_args()
    rows = {}
    for capture, pin in POSITION_PINS.items():
        roster = read_positions(
            args.position_dir / f"{capture}-visium_positions.csv.gz", pin
        )
        on_tissue = lattice_summary(
            {rc: (x, y) for rc, (t, x, y) in roster.items() if t}
        )
        row = rows[capture] = {
            "compressed_position_sha256": pin,
            "all_positions": lattice_summary(
                {rc: (x, y) for rc, (_, x, y) in roster.items()}
            ),
            "on_tissue_positions": on_tissue,
        }
        if capture in SCALE_PINS:
            row["display_support"] = support_summary(
                getattr(args, f"{capture.lower()}_scale"),
                SCALE_PINS[capture],
                on_tissue["nominal_um_per_geo_pixel_from_direction_medians"],
            )
    report = {
        "experiment": "E354",
        "nominal_capture_diameter_um": CAPTURE_DIAMETER_UM,
        "nominal_center_to_center_pitch_um": PITCH_UM,
        "physical_pitch_verified": False,
        "captures": rows,
    }
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
