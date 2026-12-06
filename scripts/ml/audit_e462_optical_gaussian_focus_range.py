"""Extend the pinned E129 polygons to all 21 optical planes on each scanner."""

import argparse
import json
import os
from itertools import pairwise
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage

from scripts.ml import audit_e129_bifocal_local_focus as previous


optics = previous.optics
ROOT = Path("outputs/mask-error-driven-loop-20261205")
PROTOCOL_SHA = "b773660c16359d38efa1f24239b71e47f3223b206db0c65b4580dd4f8ffaba5a"
SOURCE_SHA = "f90ebe449f2e3125b25bd422beea0816069638451e4502acd7361f6193d9ad63"
PREVIOUS_SHA = "f4fd8ee556bb9edb8a39f6a21468088b758119e5fbc0bcc7421f1a444cb5fc4a"
GEOMETRY_SHA = "144d7b42bb476399e978eacbbff183646b24d8893fcf50dc54141a3d7c8c7d0a"
REUSED_WORKER_SHA = "2f4c77231e121fc987f7dd817fb5bc16c9b75bc8efde40bd089ec6889c76dcef"
STRENGTH = tuple(index / 8 for index in range(9))
TOL = 1e-12


def independent_energy(gray, mpp):
    p = np.pad(gray, 1, mode="symmetric")
    x = p[:-2, 2:] - p[:-2, :-2] + 2 * (p[1:-1, 2:] - p[1:-1, :-2])
    x += p[2:, 2:] - p[2:, :-2]
    y = p[2:, :-2] - p[:-2, :-2] + 2 * (p[2:, 1:-1] - p[:-2, 1:-1])
    y += p[2:, 2:] - p[:-2, 2:]
    return (x / (8 * mpp[0])) ** 2 + (y / (8 * mpp[1])) ** 2


def measure(image, mpp, context, regions, baseline, selected):
    expected = previous.measure_plane(image, mpp, context, regions, baseline, selected)
    energy = independent_energy(image, mpp)
    checks = [
        abs(
            previous.weighted(energy, bounds, context, weights)
            / baseline[name]["z0_energy_per_um2"]
            - expected[name]
        )
        for name, (bounds, weights, _) in regions.items()
        if name in expected
    ]
    error = max(checks)
    if error > TOL:
        raise ValueError("Independent gradient stencil disagrees")
    return expected, error


def bracket(optical, curve):
    if any(right > left + TOL for left, right in pairwise(curve)):
        return "nonmonotone_gaussian", None
    if optical > curve[0] + TOL:
        return "above_nominal", None
    if optical < curve[-1] - TOL:
        return "below_largest_sigma_energy", None
    matching = [
        sigma
        for sigma, value in zip(STRENGTH, curve, strict=True)
        if abs(optical - value) <= TOL
    ]
    if len(matching) > 1:
        return "gaussian_plateau_tie", [matching[0], matching[-1]]
    if matching:
        return "exact_sampled_sigma", [matching[0], matching[0]]
    for i, (left, right) in enumerate(pairwise(curve)):
        if left > optical > right:
            return "bracketed_sigma", list(STRENGTH[i : i + 2])
    raise ValueError("Expected a complete bracket on the fixed sigma grid")


def summarize_rows(rows):
    optical_planes = optics.Z_OFFSETS
    out = {}
    for through in (2, 5):
        limited = [str(z) for z in optical_planes if abs(z) <= through]
        minima = [min(row["optical"][z] for z in limited) for row in rows.values()]
        out[f"within_z{through}_um"] = {
            "median_minimum_ratio": float(np.median(minima)),
            "squares_optical_minimum_at_or_below_gaussian": {
                str(dose): sum(
                    margin <= row["gaussian"][str(dose)] + TOL
                    for margin, row in zip(minima, rows.values(), strict=True)
                )
                for dose in previous.BLURS
            },
        }
    out["peak_at_edge_of_stack"] = sum(
        any(abs(z) == 5 for z in row["peak_axial_um"]) for row in rows.values()
    )
    out["gaussian_monotone_square_count"] = sum(
        all(status != "nonmonotone_gaussian" for status, _ in row["brackets"].values())
        for row in rows.values()
    )
    out["minimum_axial_um_by_square"] = {
        square: row["minimum_axial_um"] for square, row in rows.items()
    }
    return out


def score(prepared, geometry, expected):
    scanned, worst = {}, 0
    selected = geometry["eligible_squares"]
    for scanner, (path, spec, mpp, context, regions, gray) in prepared.items():
        baseline = geometry["native_support_by_scanner"][scanner]
        measured, gaussian = {}, {}
        with tifffile.TiffFile(path, _multifile=False, _useframes=False) as stack:
            for index, z in enumerate(optics.Z_OFFSETS):
                image = optics.luma(optics.read_roi(stack, index, spec, context))
                measured[str(z)], error = measure(
                    image, mpp, context, regions, baseline, selected
                )
                worst = max(worst, error)
        for sigma in STRENGTH:
            image = (
                gray
                if sigma == 0
                else ndimage.gaussian_filter(
                    gray, tuple(sigma / value for value in reversed(mpp)), truncate=4
                )
            )
            gaussian[str(sigma)], error = measure(
                image, mpp, context, regions, baseline, selected
            )
            worst = max(worst, error)
        squares = {}
        for name in selected:
            axial = {z: table[name] for z, table in measured.items()}
            lateral = {sigma: table[name] for sigma, table in gaussian.items()}
            historic = expected[scanner][name]
            old_axial = [
                axial[str(float(z))] == historic[f"optical_{z:+d}"]
                for z in previous.Z_LEVELS
            ]
            old_gaussian = [
                lateral[str(sigma)] == historic[f"gaussian_{sigma:.1f}"]
                for sigma in previous.BLURS
            ]
            if (
                not all(old_axial + old_gaussian)
                or not axial["0.0"] == lateral["0.0"] == 1.0
            ):
                raise ValueError(
                    "E129 exact original ratios or nominal identity did not reproduce"
                )
            peak, minimum = max(axial.values()), min(axial.values())
            squares[name] = {
                "optical": axial,
                "gaussian": lateral,
                "brackets": {
                    z: bracket(value, list(lateral.values()))
                    for z, value in axial.items()
                },
                "peak_axial_um": [
                    float(z) for z, value in axial.items() if abs(peak - value) <= TOL
                ],
                "minimum_axial_um": [
                    float(z)
                    for z, value in axial.items()
                    if abs(minimum - value) <= TOL
                ],
            }
        scanned[scanner] = squares
    return scanned, worst


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "geometry", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    args = p.parse_args()
    os.umask(0o077)
    old = ROOT / "e129-bifocal-local-focus-sensitivity.json"
    protocol = ROOT / "e462-optical-gaussian-focus-range.md"
    for path, digest in (
        (args.manifest, SOURCE_SHA),
        (old, PREVIOUS_SHA),
        (protocol, PROTOCOL_SHA),
        (args.geometry, GEOMETRY_SHA),
        (Path(previous.__file__), REUSED_WORKER_SHA),
    ):
        if optics.sha256(path) != digest:
            raise ValueError("Frozen experiment source differs")
    truth = json.loads(old.read_bytes())
    prepared, geometry = previous.supports(
        args.manifest,
        ROOT / "e127-bifocal-cross-scanner-registration.json",
        truth["geometry"]["protocol_sha256"],
    )
    if (
        geometry != json.loads(args.geometry.read_bytes())
        or len(geometry["eligible_squares"]) != 16
    ):
        raise ValueError("Nominal animal tissue geometry or eligibility changed")
    data, error = score(prepared, geometry, truth["normalized_square_results"])
    out = {
        "experiment": "E462",
        "protocol_sha256": PROTOCOL_SHA,
        "original_e129_sha256": PREVIOUS_SHA,
        "worker_sha256": optics.sha256(Path(__file__)),
        "independent_max_abs_ratio_error": error,
        "summary": {name: summarize_rows(rows) for name, rows in data.items()},
        "optical_and_gaussian_by_square": data,
    }
    with args.output.open("x") as stream:
        json.dump(out, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
