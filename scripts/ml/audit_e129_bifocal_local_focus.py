"""Compare optical and Gaussian response on fixed matched native polygons."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage

from scripts.ml import audit_e126_bifocal_optics as optics
from scripts.ml import audit_e127_bifocal_registration as registration


REGISTRATION_SHA = "091d85c6e19955291b98763f1c54ff04fbd1f34efa991eba3917cc4207c6330b"
CENTERS = (-45, -15, 15, 45)
SIDE = 20
Z_LEVELS = (-2, -1, 1, 2)
BLURS = (0.5, 1.0)
TISSUE_MIN = 0.80
ENERGY_MIN = 1e-4


def area(vertices):
    p = np.asarray(vertices, dtype=float).reshape(-1, 2)
    if len(p) < 3:
        return 0.0
    p = p - p[0]
    return (
        abs(float(p[:, 0] @ np.roll(p[:, 1], -1) - p[:, 1] @ np.roll(p[:, 0], -1))) / 2
    )


def clip(vertices, axis, boundary, sign):
    result = []
    for front, back in zip(vertices, np.roll(vertices, 1, axis=0), strict=True):
        a = sign * (front[axis] - boundary)
        b = sign * (back[axis] - boundary)
        if (a >= 0) != (b >= 0):
            result.append(front + (back - front) * a / (a - b))
        if a >= 0:
            result.append(front)
    return np.asarray(result, dtype=float).reshape(-1, 2)


def fractional_pixel_weights(polygon):
    lo = np.floor(polygon.min(axis=0)).astype(int)
    hi = np.ceil(polygon.max(axis=0)).astype(int)
    xs, ys = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]))
    full = np.ones(xs.shape, dtype=bool)
    outside = np.zeros(xs.shape, dtype=bool)
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0), strict=True):
        dx, dy = b - a
        signed = dx * (ys + 0.5 - a[1]) - dy * (xs + 0.5 - a[0])
        extent = (abs(dx) + abs(dy)) / 2
        full &= signed >= extent
        outside |= signed <= -extent
    weights = full.astype(float)
    for i, j in zip(*np.nonzero(~full & ~outside), strict=True):
        x, y = xs[i, j], ys[i, j]
        cut = polygon
        for axis, bound, sign in ((0, x, 1), (0, x + 1, -1), (1, y, 1), (1, y + 1, -1)):
            cut = clip(cut, axis, bound, sign)
        weights[i, j] = area(cut)
    if np.any(weights > 1 + 1e-11) or not np.isclose(
        weights.sum(), area(polygon), atol=1e-8, rtol=0
    ):
        raise ValueError(
            "Fractional pixels do not reproduce the complete scoring footprint"
        )
    return [int(value) for value in (*lo, *hi)], weights


def image_support(shape, mpp, transform):
    regions = {}
    for row, y in enumerate(CENTERS, 1):
        for col, x in enumerate(CENTERS, 1):
            xy = np.array([x, y]) + SIDE / 2 * np.array(
                [[-1, -1], [1, -1], [1, 1], [-1, 1]]
            )
            mapped = registration.forward(transform, xy) / mpp + np.asarray(shape) / 2
            bounds, weights = fractional_pixel_weights(mapped)
            footprint = float(weights.sum() * math.prod(mpp))
            if not np.isclose(
                footprint, SIDE**2 * abs(transform[0]) ** 2, atol=1e-8, rtol=0
            ):
                raise ValueError(
                    "Matched polygon area differs from the E127 physical mapping"
                )
            regions[f"r{row}c{col}"] = (bounds, weights, footprint)
    halo = np.array([math.ceil(4 * max(BLURS) / pitch) + 1 for pitch in mpp])
    boxes = np.asarray([row[0] for row in regions.values()])
    start = boxes[:, :2].min(axis=0) - halo
    stop = boxes[:, 2:].max(axis=0) + halo
    if np.any(start < 0) or np.any(stop > shape):
        raise ValueError("Missing complete native Sobel and Gaussian support")
    return tuple(int(value) for value in (*start, *stop)), regions


def crop(array, bounds, context):
    x0, y0, x1, y1 = bounds
    return array[y0 - context[1] : y1 - context[1], x0 - context[0] : x1 - context[0]]


def gradient_energy(gray, mpp):
    gy = ndimage.sobel(gray, axis=0) / (8 * mpp[1])
    gx = ndimage.sobel(gray, axis=1) / (8 * mpp[0])
    return gx * gx + gy * gy


def weighted(image, bounds, context, weights):
    values = crop(image, bounds, context)
    return float(np.sum(values * weights) / weights.sum())


def supports(manifest, verified, lock_sha):
    if optics.sha256(verified) != REGISTRATION_SHA:
        raise ValueError("E127 verified association checksum mismatch")
    registered = json.loads(verified.read_text())
    if not registered["registration"]["passes_geometry_gate"] or registered[
        "acquisition_manifest_sha256"
    ] != optics.sha256(manifest):
        raise ValueError(
            "This scoring protocol requires the exact passed z0 registration"
        )
    fit = registered["registration"]["full_field_similarity"]
    transform = (
        fit["scale"] * np.exp(1j * np.deg2rad(fit["angle_degrees"])),
        complex(*fit["translation_xy_um"]),
    )
    assets = registration.read_sources(manifest)
    prepared, receipts = {}, {}
    for name, (path, spec) in assets.items():
        with tifffile.TiffFile(path, _multifile=False, _useframes=False) as stack:
            mpp, positioned = optics.read_ome(stack, spec)
            full = optics.read_roi(stack, optics.Z0, spec, (0, 0, *spec.shape_xy))
        mpp = mpp[:2]
        plane = registered["planes"][name]
        pixel_sha = hashlib.sha256(full.tobytes()).hexdigest()
        if (
            not positioned
            or list(mpp) != plane["mpp_xy"]
            or pixel_sha != plane["native_z0_rgb_sha256"]
        ):
            raise ValueError("E127 source z0 positions, scale or pixels changed")
        mapping = (1, 0) if name == "hamamatsu_s60" else transform
        context, regions = image_support(spec.shape_xy, mpp, mapping)
        rgb = crop(full, context, (0, 0))
        mask = (rgb.min(axis=-1) < 220) & (np.ptp(rgb, axis=-1) >= 12)
        gray = optics.luma(rgb)
        baseline = gradient_energy(gray, mpp)
        prepared[name] = (path, spec, mpp, context, regions, gray)
        receipts[name] = {
            square: {
                "polygon_area_um2": footprint,
                "native_bounds_xyxy": bounds,
                "native_fractional_weights_sha256": hashlib.sha256(
                    weights.tobytes()
                ).hexdigest(),
                "z0_tissue_fraction": weighted(mask, bounds, context, weights),
                "z0_energy_per_um2": weighted(baseline, bounds, context, weights),
            }
            for square, (bounds, weights, footprint) in regions.items()
        }
    eligible = [
        key
        for key in next(iter(receipts.values()))
        if all(
            squares[key]["z0_tissue_fraction"] >= TISSUE_MIN
            and squares[key]["z0_energy_per_um2"] >= ENERGY_MIN
            for squares in receipts.values()
        )
    ]
    return prepared, {
        "protocol_sha256": lock_sha,
        "e127_sha256": REGISTRATION_SHA,
        "eligible_squares": eligible,
        "native_support_by_scanner": receipts,
        "scoring_domain": "entire native physical polygon with exact fractional boundary weights",
    }


def measure_plane(image, mpp, context, regions, baseline, selected):
    energy = gradient_energy(image, mpp)
    values = {}
    for square in selected:
        bounds, weight, _ = regions[square]
        values[square] = (
            weighted(energy, bounds, context, weight)
            / baseline[square]["z0_energy_per_um2"]
        )
    return values


def score(prepared, geometry):
    if not geometry["eligible_squares"]:
        raise ValueError(
            "No jointly eligible z0 squares, so the off-z replay is unwarranted"
        )
    result = {}
    for name, (path, spec, mpp, context, regions, gray) in prepared.items():
        selected = geometry["eligible_squares"]
        baseline = geometry["native_support_by_scanner"][name]
        planes = {}

        with tifffile.TiffFile(path, _multifile=False, _useframes=False) as stack:
            for z in Z_LEVELS:
                index = optics.Z_OFFSETS.index(z)
                plane = optics.luma(optics.read_roi(stack, index, spec, context))
                planes[f"optical_{z:+d}"] = measure_plane(
                    plane, mpp, context, regions, baseline, selected
                )
        for sigma in BLURS:
            blurred = ndimage.gaussian_filter(
                gray, tuple(sigma / value for value in reversed(mpp)), truncate=4
            )
            planes[f"gaussian_{sigma:.1f}"] = measure_plane(
                blurred, mpp, context, regions, baseline, selected
            )
        rows = {
            square: {name: plane[square] for name, plane in planes.items()}
            for square in selected
        }
        for row in rows.values():
            row["minimum_optical"] = min(row[f"optical_{z:+d}"] for z in Z_LEVELS)
            for sigma in BLURS:
                row[f"optical_minus_gaussian_{sigma:.1f}"] = (
                    row["minimum_optical"] - row[f"gaussian_{sigma:.1f}"]
                )
        result[name] = rows
    return result


def summarize(results):
    by_scanner = {}
    for name, rows in results.items():
        keys = next(iter(rows.values()), {})
        by_scanner[name] = {
            "distributions": {
                label: dict(
                    zip(
                        ("min", "p10", "median", "p90", "max"),
                        np.quantile(
                            [row[label] for row in rows.values()], [0, 0.1, 0.5, 0.9, 1]
                        ).tolist(),
                        strict=True,
                    )
                )
                for label in keys
            },
            "squares_minimum_optical_exceeds_gaussian": {
                f"{sigma:.1f}": sum(
                    row[f"optical_minus_gaussian_{sigma:.1f}"] > 0
                    for row in rows.values()
                )
                for sigma in BLURS
            },
        }
    both = {
        f"{sigma:.1f}": sum(
            all(row[f"optical_minus_gaussian_{sigma:.1f}"] > 0 for row in pair)
            for pair in zip(*(rows.values() for rows in results.values()), strict=True)
        )
        for sigma in BLURS
    }
    return by_scanner, both


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "score"))
    for name in ("manifest", "registration", "protocol", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--geometry-sha256")
    args = parser.parse_args()
    os.umask(0o077)
    if optics.sha256(args.protocol) != args.protocol_sha256:
        raise ValueError("Prospective E129 protocol mismatch")
    prepared, locked = supports(args.manifest, args.registration, args.protocol_sha256)
    if args.stage == "lock":
        payload = locked
    else:
        if (
            args.geometry is None
            or optics.sha256(args.geometry) != args.geometry_sha256
            or json.loads(args.geometry.read_text()) != locked
        ):
            raise ValueError("Original z0 support, eligibility or weight lock mismatch")
        results = score(prepared, locked)
        summaries, joint = summarize(results)
        payload = {
            "experiment": "E129",
            "z0_geometry_sha256": args.geometry_sha256,
            "geometry": locked,
            "worker_sha256": optics.sha256(Path(__file__)),
            "normalized_square_results": results,
            "summary_by_scanner": summaries,
            "squares_agreeing_on_both_scanners": joint,
        }
    with args.output.open("x") as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
