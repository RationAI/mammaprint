"""Verify whole-field BIFOCAL cross-scanner tissue geometry from the two z0 pages."""

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from itertools import combinations, product
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage, signal

from scripts.ml import audit_e126_bifocal_optics as ome


FIELD_MANIFEST_SHA = "f90ebe449f2e3125b25bd422beea0816069638451e4502acd7361f6193d9ad63"
PITCH_UM = 0.5
NATIVE_SMOOTH_UM = 0.65
ANCHORS_UM = (-105, -75, -45, 45, 75, 105)
SIGNS = list(product((-1, 1), repeat=2))
TEMPLATE_RADIUS = 30
SEARCH_RADIUS = 40
INLIER_UM = 3.0
MIN_STD = 0.010


def physical_coordinates(length, native_pitch):
    max_index = int((length - 1) * native_pitch / (2 * PITCH_UM))
    return np.arange(-max_index, max_index + 1, dtype=float) * PITCH_UM


def channels(rgb, mpp_xy):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or min(mpp_xy) <= 0:
        raise ValueError("Expected uint8 RGB and positive native x/y spacing")
    native = -np.log((rgb.astype(float) + 1) / 256).mean(axis=-1)
    mpp_x, mpp_y = mpp_xy
    antialias = ndimage.gaussian_filter(
        native, (NATIVE_SMOOTH_UM / mpp_y, NATIVE_SMOOTH_UM / mpp_x)
    )
    height, width = native.shape
    x = physical_coordinates(width, mpp_x) / mpp_x + (width - 1) / 2
    y = physical_coordinates(height, mpp_y) / mpp_y + (height - 1) / 2
    yy, xx = np.meshgrid(y, x, indexing="ij")
    density = ndimage.map_coordinates(
        antialias, (yy, xx), order=1, mode="constant", cval=np.nan
    )
    feature = ndimage.gaussian_filter(density, 1 / PITCH_UM) - ndimage.gaussian_filter(
        density, 5 / PITCH_UM
    )
    morphology = ndimage.gaussian_filter(density, 1.5 / PITCH_UM)
    gy, gx = np.gradient(morphology, PITCH_UM)
    return feature, morphology, np.hypot(gx, gy)


def region_square(feature, point_xy, radius):
    x, y = np.rint(
        np.asarray(point_xy) / PITCH_UM + (np.array(feature.shape[::-1]) - 1) / 2
    ).astype(int)
    if (
        x - radius < 0
        or y - radius < 0
        or x + radius >= feature.shape[1]
        or y + radius >= feature.shape[0]
    ):
        return None
    return feature[y - radius : y + radius + 1, x - radius : x + radius + 1]


def best_shift(template, search):
    if (
        template is None
        or search is None
        or not np.isfinite(template).all()
        or not np.isfinite(search).all()
    ):
        return None, "outside"
    if np.std(template) < MIN_STD:
        return None, "low_texture"
    box = np.ones_like(template)
    template = template - template.mean()
    sums = signal.fftconvolve(search, box, mode="valid")
    variance = (
        signal.fftconvolve(search * search, box, mode="valid") - sums * sums / box.size
    )
    dot = signal.fftconvolve(search, template[::-1, ::-1], mode="valid")
    valid = variance >= box.size * MIN_STD**2
    values = np.full(dot.shape, -np.inf)
    values[valid] = dot[valid] / np.sqrt(variance[valid] * np.sum(template**2))
    iy, ix = np.unravel_index(values.argmax(), values.shape)
    peak = values[iy, ix]
    if peak < 0.40:
        return None, "weak_correlation"
    if iy in (0, values.shape[0] - 1) or ix in (0, values.shape[1] - 1):
        return None, "search_boundary"
    yy, xx = np.indices(values.shape)
    runner_up = np.max(values[(yy - iy) ** 2 + (xx - ix) ** 2 >= (4 / PITCH_UM) ** 2])
    if peak - runner_up < 0.025:
        return None, "ambiguous_peak"
    shift = (np.array([ix, iy]) - (np.asarray(values.shape[::-1]) - 1) / 2) * PITCH_UM
    return (shift, float(peak)), None


def reciprocal_landmarks(fixed, moving):
    records = []
    rejected = Counter()
    for point in product(ANCHORS_UM, repeat=2):
        found, issue = best_shift(
            region_square(fixed, point, TEMPLATE_RADIUS),
            region_square(moving, point, TEMPLATE_RADIUS + SEARCH_RADIUS),
        )
        if found is None:
            rejected[f"forward_{issue}"] += 1
            continue
        delta, score = found
        target = np.asarray(point) + delta
        returned, issue = best_shift(
            region_square(moving, target, TEMPLATE_RADIUS),
            region_square(fixed, target, TEMPLATE_RADIUS + SEARCH_RADIUS),
        )
        if returned is None:
            rejected[f"reverse_{issue}"] += 1
            continue
        back, reverse_score = returned
        if np.linalg.norm(target + back - point) > 1.5:
            rejected["roundtrip_error"] += 1
            continue
        records.append((np.asarray(point), target, min(score, reverse_score)))
    duplicates = {
        index
        for i, j in combinations(range(len(records)), 2)
        if np.linalg.norm(records[i][1] - records[j][1]) < 12
        for index in (i, j)
    }
    if duplicates:
        rejected["duplicate_target"] = len(duplicates)
    return [record for i, record in enumerate(records) if i not in duplicates], dict(
        rejected
    )


def pack(points):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    return points[:, 0] + 1j * points[:, 1]


def allowed(transform):
    slope, offset = transform
    return (
        0.98 <= abs(slope) <= 1.02
        and abs(np.angle(slope, deg=True)) <= 5
        and max(abs(offset.real), abs(offset.imag)) <= 20
    )


def robust_fit(records):
    if len(records) < 12:
        return None
    source = pack([row[0] for row in records])
    target = pack([row[1] for row in records])
    scores = []
    for i, j in combinations(range(len(source)), 2):
        slope = (target[j] - target[i]) / (source[j] - source[i])
        offset = target[i] - slope * source[i]
        if allowed((slope, offset)):
            residual = np.abs(slope * source + offset - target)
            member = residual <= INLIER_UM
            count = int(member.sum())
            if count:
                scores.append(
                    (-count, float(np.median(residual[member])), i, j, member)
                )
    if not scores:
        return None
    *_, member = min(scores, key=lambda row: row[:4])
    if member.sum() < max(12, math.ceil(0.75 * len(records))):
        return None
    fit, *_ = np.linalg.lstsq(
        np.c_[source[member], np.ones(member.sum())], target[member], rcond=None
    )
    residual = np.abs(fit[0] * source + fit[1] - target)
    inliers = int(np.count_nonzero(residual <= INLIER_UM))
    if not allowed(fit) or inliers < max(12, math.ceil(0.75 * len(records))):
        return None
    return fit, inliers


def forward(transform, xy):
    match = transform[0] * pack(xy) + transform[1]
    return np.column_stack((match.real, match.imag))


def sample(channel, xy):
    xx, yy = (xy / PITCH_UM + (np.asarray(channel.shape[::-1]) - 1) / 2).T
    return ndimage.map_coordinates(
        channel, (yy, xx), order=1, mode="constant", cval=np.nan
    )


def correlation(left, right):
    left = left - left.mean()
    right = right - right.mean()
    norm = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.dot(left, right) / norm) if norm > 0 else None


def held_correlations(fixed, moving, transform, signs):
    axis = np.arange(-24, 25) * PITCH_UM
    grid = np.column_stack(
        [coordinate.ravel() for coordinate in np.meshgrid(axis, axis)]
    )
    output = []
    for coords in product((55, 95), repeat=2):
        xy = grid + np.array(signs) * np.asarray(coords)
        target = forward(transform, xy)
        paired = [
            (sample(ref, xy), sample(test, target), sample(test, xy))
            for ref, test in zip(fixed, moving, strict=True)
        ]
        density = paired[0]
        if (
            any(not np.isfinite(v).all() for triple in paired for v in triple)
            or min(np.std(v) for v in density[:2]) < MIN_STD
        ):
            continue
        aligned = [correlation(ref, registered) for ref, registered, _ in paired]
        if None not in aligned:
            output.append(
                (aligned, [correlation(ref, identity) for ref, _, identity in paired])
            )
    return output


def serialize_fit(result):
    if result is None:
        return None
    (slope, offset), inliers = result
    return {
        "scale": float(abs(slope)),
        "angle_degrees": float(np.angle(slope, deg=True)),
        "translation_xy_um": [float(offset.real), float(offset.imag)],
        "inliers": inliers,
    }


def bounds(values):
    clean = [value for value in values if value is not None]
    return float(np.median(clean)) if clean else None


def evaluate(native):
    ordered = list(native.values())
    if ordered[0][0].shape == ordered[1][0].shape and np.array_equal(
        ordered[0][0], ordered[1][0]
    ):
        return {"passes_geometry_gate": False, "reason": "exact_duplicate_native_rgb"}
    fixed, moving = [channels(image, mpp) for image, mpp in ordered]
    landmarks, rejected = reciprocal_landmarks(fixed[0], moving[0])
    scored = {}
    for signs in SIGNS:
        label = f"x{signs[0]:+d}y{signs[1]:+d}"
        held = [row for row in landmarks if tuple(np.sign(row[0])) == signs]
        fitting = [row for row in landmarks if tuple(np.sign(row[0])) != signs]
        fit = robust_fit(fitting)
        summary = {
            "fit": serialize_fit(fit),
            "fitting_landmarks": len(fitting),
            "held_landmarks": len(held),
            "passes": False,
        }
        scored[label] = summary
        if fit is None or not held:
            continue
        source, target, _ = zip(*held, strict=True)
        errors = np.linalg.norm(forward(fit[0], source) - target, axis=1)
        morph = held_correlations(fixed[1:], moving[1:], fit[0], signs)
        median_shape = bounds([aligned[0] for aligned, _ in morph])
        median_gradient = bounds([aligned[1] for aligned, _ in morph])
        summary.update(
            {
                "held_error_median_um": float(np.median(errors)),
                "held_error_p90_um": float(np.quantile(errors, 0.9)),
                "held_within_4_um": int(np.count_nonzero(errors <= 4)),
                "held_median_landmark_ncc": bounds([score for _, _, score in held]),
                "qualified_held_correlation_windows": len(morph),
                "registered_shape_ncc_median": median_shape,
                "registered_gradient_ncc_median": median_gradient,
                "identity_shape_ncc_median": bounds(
                    [identity[0] for _, identity in morph]
                ),
                "identity_gradient_ncc_median": bounds(
                    [identity[1] for _, identity in morph]
                ),
            }
        )
        summary["passes"] = bool(
            len(held) >= 4
            and summary["held_error_median_um"] <= 2
            and summary["held_error_p90_um"] <= 4
            and summary["held_within_4_um"] >= math.ceil(0.80 * len(held))
            and len(morph) >= 2
            and median_shape >= 0.55
            and median_gradient >= 0.35
        )
    final = robust_fit(landmarks)
    return {
        "passes_geometry_gate": final is not None
        and all(row["passes"] for row in scored.values()),
        "anchor_sites": len(ANCHORS_UM) ** 2,
        "reciprocal_landmarks": len(landmarks),
        "rejected_landmark_reasons": rejected,
        "full_field_similarity": serialize_fit(final),
        "held_quadrants": scored,
    }


def read_sources(manifest):
    if ome.sha256(manifest) != FIELD_MANIFEST_SHA:
        raise ValueError("The acquired two-object manifest digest differs")
    expected = json.loads(manifest.read_text())
    if expected["revision"] != ome.RELEASE:
        raise ValueError("The exact BIFOCAL field source revision differs")
    by_name = {row["filename"]: row for row in expected["files"]}
    if set(by_name) != {key.replace("_", "-") + ".ome.tif" for key in ome.SCANNERS}:
        raise ValueError(
            "The pinned first field must have exactly the two expected scanner artifacts"
        )
    assets = {}
    for key, spec in ome.SCANNERS.items():
        filename = key.replace("_", "-") + ".ome.tif"
        row = by_name[filename]
        if (
            row["bytes"] != spec.bytes
            or row["sha256"] != spec.sha256
            or not row["url"].endswith(f"/{ome.FIELD}.ome.tif")
        ):
            raise ValueError("The manifest scanner geometry or bytes differ")
        path = manifest.parent / filename
        ome.verify_asset(path, spec)
        assets[key] = (path, spec)
    return assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "lock", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--lock-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if ome.sha256(args.lock) != args.lock_sha256:
        raise ValueError("Prospective E127 protocol digest differs")
    sources = read_sources(args.manifest)
    native, receipt = {}, {}
    for key, (path, spec) in sources.items():
        with tifffile.TiffFile(path) as stack:
            mpp, position_verified = ome.read_ome(stack, spec)
            raster = ome.read_roi(stack, ome.Z0, spec, (0, 0, *spec.shape_xy))
        native[key] = (raster, mpp[:2])
        receipt[key] = {
            "source_sha256": spec.sha256,
            "native_z0_rgb_sha256": hashlib.sha256(raster.tobytes()).hexdigest(),
            "shape_xy_px": spec.shape_xy,
            "mpp_xy": mpp[:2],
            "z0_page": ome.Z0,
            "position_from_embedded_ome": position_verified,
        }
    aggregate = {
        "experiment": "E127",
        "field": ome.FIELD,
        "acquisition_manifest_sha256": FIELD_MANIFEST_SHA,
        "protocol_sha256": args.lock_sha256,
        "worker_sha256": ome.sha256(Path(__file__)),
        "ome_verifier_sha256": ome.sha256(Path(ome.__file__)),
        "direction": "Hamamatsu centered local physical xy to Olympus centered local physical xy",
        "planes": receipt,
        "registration": evaluate(native),
    }
    with args.output.open("x") as handle:
        handle.write(json.dumps(aggregate, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
