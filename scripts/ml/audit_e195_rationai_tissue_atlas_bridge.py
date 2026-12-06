"""Replay the exact production-library tissue detector on two public atlas views."""

import argparse
import inspect
import io
import json
import os
from hashlib import sha256
from importlib.metadata import distribution
from itertools import pairwise
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pyvips
from PIL import Image
from scipy import ndimage

from scripts.ml.audit_e192_atlas_double_pass import (
    ANNOTATION,
    DONORS,
    XY,
    author_bins,
    paired_states,
    sealed,
    ten_micrometre_grid,
)


LOCK_SHA = "43ea3379bea3b5bccee7c29b769d80a5e1526500a8696f04ad5bb4d3e149936e"
STAGES = (
    "opencv_otsu",
    "vips_saturation_opencv_otsu",
    "rationai_raw",
    "rationai_closed",
    "rationai_final",
)


def permit_installed_function(pin):
    from rationai.masks import tissue_mask

    wheel = distribution(pin["library_distribution"])
    provenance = json.loads(wheel.read_text("direct_url.json"))
    path = Path(inspect.getsourcefile(tissue_mask))
    if (
        wheel.version != pin["library_version"]
        or provenance.get("vcs_info", {}).get("commit_id") != pin["library_git_commit"]
        or path != Path(wheel.locate_file("rationai/masks/tissue_mask.py"))
        or inspect.signature(tissue_mask).parameters["disk_factor"].default != 10
    ):
        raise ValueError("The installed detector does not match the reviewed source")
    sealed(path, pin["tissue_mask_source_sha256"])
    return tissue_mask


def independent_otsu_splits(histogram):
    counts = [int(x) for x in histogram]
    n = sum(counts)
    total = sum(x * f for x, f in enumerate(counts))
    best_top, best_bottom = -1, 1
    selected = []
    left, weighted_left = 0, 0
    for candidate in range(1, len(counts)):
        left += counts[candidate - 1]
        weighted_left += (candidate - 1) * counts[candidate - 1]
        if left == 0 or left == n:
            continue
        top = (n * weighted_left - total * left) ** 2
        bottom = left * (n - left)
        if top * best_bottom > best_top * bottom:
            best_top, best_bottom = top, bottom
            selected = [candidate]
        elif top * best_bottom == best_top * bottom:
            selected.append(candidate)
    return selected


def raw_otsu(saturation):
    threshold, mask = cv2.threshold(
        saturation, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )
    if not np.array_equal(mask > 0, saturation > threshold):
        raise ValueError("The exact E192 Otsu comparator failed")
    return int(threshold), mask


def stages(rgb, mpp, expected_radius, tissue_mask):
    height, width = rgb.shape[:2]
    base_threshold, base = raw_otsu(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1])
    slide = pyvips.Image.new_from_memory(rgb.tobytes(), width, height, 3, "uchar").copy(
        interpretation="srgb"
    )
    final = tissue_mask(slide, mpp=mpp).numpy().squeeze()
    saturation = slide.sRGB2HSV().bandsplit()[1]
    values = saturation.numpy().squeeze()
    cv_on_vips_threshold, cv_on_vips = raw_otsu(values)
    histogram = saturation.colourspace("b-w").hist_find().numpy().squeeze()
    if not np.array_equal(histogram, np.bincount(values.ravel(), minlength=256)):
        raise ValueError("Exact source saturation histogram could not be reproduced")
    threshold = tissue_mask.__globals__["_otsu"](histogram)
    ties = independent_otsu_splits(histogram)
    if threshold is None or threshold not in ties:
        raise ValueError(
            "The authored Otsu split differs from independent exact arithmetic"
        )
    binary = saturation > threshold
    raw = binary.numpy().squeeze()
    if not np.array_equal(raw > 0, values > threshold):
        raise ValueError(
            "The authored strict saturation threshold could not be reproduced"
        )
    radius = int(10 // mpp)
    if radius != expected_radius:
        raise ValueError(
            "The authored disk radius differs from the frozen physical scale"
        )
    disk = pyvips.Image.black(2 * radius + 1, 2 * radius + 1) + 128
    disk = disk.draw_circle(255, radius, radius, radius, fill=True)
    pixels = disk.numpy().squeeze()
    if not np.isin(pixels, [128, 255]).all():
        raise ValueError("Unexpected topology in the source disk")
    footprint = pixels == 255
    if not np.array_equal(footprint, footprint[::-1, ::-1]):
        raise ValueError("Source disk no longer has symmetric offsets")
    dilate = pyvips.enums.OperationMorphology.DILATE
    erode = pyvips.enums.OperationMorphology.ERODE
    close = binary.morph(disk, dilate).morph(disk, erode)
    closed = close.numpy().squeeze()
    opened = close.morph(disk, erode).morph(disk, dilate).numpy().squeeze()
    if not np.array_equal(final, opened):
        raise ValueError(
            "The traced terminal raster differs from the returned package mask"
        )
    kwargs = {"footprint": footprint, "mode": "nearest"}
    independent_closed = ndimage.minimum_filter(
        ndimage.maximum_filter(raw, **kwargs), **kwargs
    )
    independent_opened = ndimage.maximum_filter(
        ndimage.minimum_filter(independent_closed, **kwargs), **kwargs
    )
    if not np.array_equal(closed, independent_closed) or not np.array_equal(
        final, independent_opened
    ):
        raise ValueError("Independent source-footprint min/max filters disagree")
    data = dict(zip(STAGES, (base, cv_on_vips, raw, closed, final), strict=True))
    if not all(
        mask.shape == (height, width) and np.isin(mask, [0, 255]).all()
        for mask in data.values()
    ):
        raise ValueError("A predicted mask is not an exact aligned binary raster")
    return {name: mask > 0 for name, mask in data.items()}, {
        "disk_radius_px": radius,
        "disk_active_grid_cells": int(np.count_nonzero(footprint)),
        "disk_mpp_argument": float(mpp),
        "opencv_plain_threshold": base_threshold,
        "vips_saturation_opencv_threshold": cv_on_vips_threshold,
        "pinned_rationai_strict_threshold": int(threshold),
        "independent_exact_optimal_rationai_split_values": ties,
        "grid_sha256": sha256(rgb.tobytes()).hexdigest(),
        "binary_stage_mask_sha256": {
            name: sha256(mask.tobytes()).hexdigest() for name, mask in data.items()
        },
    }


def common_weights(shape, mpp, limit):
    axes = tuple(
        np.clip(
            np.minimum(np.arange(1, n + 1) * step, stop) - np.arange(n) * step, 0, step
        )
        for n, step, stop in zip(shape[::-1], mpp, limit, strict=True)
    )
    if not np.allclose([x.sum() for x in axes], limit, rtol=0, atol=1e-8):
        raise ValueError("Pixel areas do not cover the exact common physical support")
    return axes


def measure(mask, mpp, limit, weights):
    wx, wy = weights
    area = np.einsum("yx,y,x->", mask, wy, wx)
    nx, ny = np.floor(limit / mpp).astype(int)
    rx, ry = limit - [nx, ny] * mpp
    count = np.count_nonzero(mask[:ny, :nx]) * mpp[0] * mpp[1]
    if rx > 0:
        count += np.count_nonzero(mask[:ny, nx]) * rx * mpp[1]
    if ry > 0:
        count += np.count_nonzero(mask[ny, :nx]) * ry * mpp[0]
    if rx > 0 and ry > 0:
        count += int(mask[ny, nx]) * rx * ry
    if abs(area - count) > 1e-5:
        raise ValueError("Independent interior and fractional-edge areas differ")
    return float(area)


def area_report(masks, mpp, limit):
    weights = common_weights(next(iter(masks.values())).shape, mpp, limit)
    area = float(np.prod(limit))

    def measurement(mask):
        return measure(mask, mpp, limit, weights)

    foreground = {name: measurement(mask) for name, mask in masks.items()}
    adjacent = {}
    for before, after in pairwise(STAGES):
        a, b = masks[before], masks[after]
        removed, added = measurement(a & ~b), measurement(~a & b)
        if abs(foreground[before] - removed + added - foreground[after]) > 1e-5:
            raise ValueError(
                "Independent area transitions fail to reconstruct the endpoint"
            )
        adjacent[after] = {
            "from_stage": before,
            "removed_um2": removed,
            "added_um2": added,
        }
    return {
        "common_area_um2": area,
        "foreground_area_um2_by_stage": foreground,
        "foreground_fraction_by_stage": {
            name: value / area for name, value in foreground.items()
        },
        "stage_transitions": adjacent,
    }


def indices(centers, mpp, shape):
    xy = np.floor(centers / mpp).astype(np.int64)
    span = shape[::-1]
    other = np.column_stack(
        [
            np.searchsorted(np.arange(n + 1) * step, centers[:, i], side="right") - 1
            for i, (n, step) in enumerate(zip(span, mpp, strict=True))
        ]
    )
    if not np.array_equal(np.clip(xy, [-1, -1], span), other):
        raise ValueError("Independent half-open pixel position arithmetic differs")
    valid = (xy >= 0).all(axis=1) & (xy < span).all(axis=1)
    return xy, valid


def positive_report(masks, bins, xy, valid, named):
    x, y = xy[valid].T
    sampled = {name: mask[y, x] for name, mask in masks.items()}
    selection = {name: bins[ANNOTATION].eq(name).to_numpy()[valid] for name in named}
    selection["all_named"] = bins[ANNOTATION].notna().to_numpy()[valid]
    results = {}
    for label, rows in selection.items():
        initial = int(rows.sum())
        points = {name: hit[rows] for name, hit in sampled.items()}
        count = {name: int(values.sum()) for name, values in points.items()}
        adjacent = {}
        for before, after in pairwise(STAGES):
            neither, added, removed, both = paired_states(points[before], points[after])
            adjacent[after] = {
                "from_stage": before,
                "removed": removed,
                "added": added,
                "both": both,
                "neither": neither,
            }
        results[label] = {
            "evaluated": initial,
            "retained_by_stage": count,
            "retained_fraction_by_stage": {
                name: value / initial if initial else None
                for name, value in count.items()
            },
            "stage_transitions": adjacent,
        }
    return results


def run(args):
    lock = json.loads(sealed(args.lock, LOCK_SHA))
    pins = lock["inputs"]
    reference_lock = json.loads(sealed(args.e192_lock, pins["e192_lock_sha256"]))
    reference = json.loads(sealed(args.e192_aggregate, pins["e192_aggregate_sha256"]))
    old = reference_lock["source_sha256"]
    source_meta = json.loads(
        sealed(args.e77 / "hd-metadata-receipt.json", old["e77_metadata"])
    )
    e77 = json.loads(
        sealed(args.e77 / "hd-join-preflight" / "viability.json", old["e77_viability"])
    )["donors"]
    geometry = json.loads(
        sealed(args.e175 / "cache_geometry.private.json", old["e175_geometry"])
    )
    routing = json.loads(
        sealed(args.e175 / "reader-routing.private.json", old["e175_routing"])
    )
    tissue_mask = permit_installed_function(pins)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    output = {
        "experiment": "E195",
        "lock_sha256": LOCK_SHA,
        "native_and_10um_prediction_runtime": {
            "package_version": pins["library_version"],
            "package_git_commit": pins["library_git_commit"],
            "tissue_mask_source_sha256": pins["tissue_mask_source_sha256"],
            "pyvips": pyvips.__version__,
            "libvips": ".".join(str(pyvips.version(i)) for i in range(3)),
            "opencv": cv2.__version__,
        },
        "donors": {},
    }
    for donor in DONORS:
        g = geometry[donor]
        route = next(
            item for item in routing["display_routing"] if item["donor"] == donor
        )
        mapped = route["display"]
        rgb_bytes = sealed(
            Path(route["directory"]) / mapped["image"],
            mapped["png_sha256"],
        )
        with Image.open(io.BytesIO(rgb_bytes)) as f:
            if f.mode != "RGB" or f.format != "PNG" or list(f.size) != g["hires_xy"]:
                raise ValueError("The cached author RGB overview changed on decode")
            rgb = np.asarray(f)
        native_mpp = np.asarray(lock["method"]["native_mpp_xy"][donor])
        if (
            sha256(rgb.tobytes()).hexdigest() != mapped["decoded_rgb_sha256"]
            or native_mpp.tolist() != g["hires_mpp_xy"]
        ):
            raise ValueError("Exact native source RGB or MPP differs")
        grid, raw_mpp, _, _ = ten_micrometre_grid(
            rgb, g, reference_lock["method"]["shape_xy"][donor]
        )
        limit = np.asarray(grid.shape[:2][::-1], dtype=float) * 10
        files = {item["kind"]: item for item in source_meta if item["case"] == donor}
        bins = author_bins(files, g, e77[donor]["geometry"])
        centers = (bins[XY].to_numpy(dtype=float) + 0.5) * raw_mpp
        mm10 = np.asarray([10.0, 10.0])
        xy_native, valid_native = indices(centers, native_mpp, rgb.shape[:2])
        xy_comparison, valid_comparison = indices(centers, mm10, grid.shape[:2])
        valid = valid_native & valid_comparison
        record = {
            "common_physical_extent_xy_um": limit.tolist(),
            "exact_in_tissue_centers": len(bins),
            "exact_common_in_tissue_centers": int(valid.sum()),
            "exact_common_centers_without_expert_class": int(
                np.count_nonzero(valid & bins[ANNOTATION].isna())
            ),
        }
        options = (
            (
                "native_author_overview",
                rgb,
                native_mpp,
                lock["method"]["native_disk_radius_px"][donor],
                xy_native,
            ),
            (
                "e192_10um",
                grid,
                mm10,
                lock["method"]["comparison_disk_radius_px"],
                xy_comparison,
            ),
        )
        for name, image, steps, radius, xy in options:
            masks, diagnostic = stages(
                image, float(np.mean(steps)), radius, tissue_mask
            )
            record[name] = diagnostic | {
                "shape_xy": list(image.shape[:2][::-1]),
                "mpp_xy": steps.tolist(),
                "common_area": area_report(masks, steps, limit),
                "common_positive_centers": positive_report(
                    masks, bins, xy, valid, reference_lock["method"]["classes"]
                ),
            }
        comparison = record["e192_10um"]
        old_donor = reference["donors"][donor]
        if (
            comparison["grid_sha256"] != old_donor["input_sha256"]
            or comparison["binary_stage_mask_sha256"]["opencv_otsu"]
            != old_donor["saturation_otsu_mask_sha256"]
            or not all(
                values["evaluated"]
                == old_donor["class_tissue_retention"][name]["evaluated"]
                and values["retained_by_stage"]["opencv_otsu"]
                == old_donor["class_tissue_retention"][name]["saturation_otsu_retained"]
                for name, values in comparison["common_positive_centers"].items()
            )
        ):
            raise ValueError(
                "E192 comparator or tissue reference did not replay bitwise and count for count"
            )
        record["locked_e192_double_pass_named_reference_and_area"] = {
            "common_positive_centers": {
                name: old_donor["class_tissue_retention"][name]["double_pass_retained"]
                for name in comparison["common_positive_centers"]
            },
            "common_area_fraction": old_donor["posthoc_delivered_grid_area_context"][
                "double_pass_foreground_fraction"
            ],
        }
        output["donors"][donor] = record
    labels = [*reference_lock["method"]["classes"], "all_named"]
    output["equal_donor_point_means_for_positive_retention"] = {
        view: {
            label: {
                stage: mean(
                    row[view]["common_positive_centers"][label][
                        "retained_fraction_by_stage"
                    ][stage]
                    for row in output["donors"].values()
                )
                for stage in STAGES
            }
            for label in labels
        }
        for view in ("native_author_overview", "e192_10um")
    }
    if (
        args.output.exists()
        or args.output.is_symlink()
        or args.output.parent.stat().st_mode & 0o077
    ):
        raise ValueError("Expected new owner-only result destination")
    with TemporaryDirectory(prefix=".e195-", dir=args.output.parent) as temp:
        dest = Path(temp) / "aggregate.json"
        dest.write_text(
            json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        dest.rename(args.output)
    print(sha256(args.output.read_bytes()).hexdigest())


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "e192-lock", "e192-aggregate", "e77", "e175", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
