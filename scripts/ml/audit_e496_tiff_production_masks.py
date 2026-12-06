#!/usr/bin/env python3
"""Replay the two original overlap columns for E486 TIFF training slot 3."""

import argparse
import hashlib
import json
import math
import os
import resource
import sys
import time
from contextlib import ExitStack
from fractions import Fraction
from importlib.metadata import distribution
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import openslide
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import tifffile
import zarr
from ratiopath.openslide import OpenSlide
from ratiopath.tiling.overlays import _tile_overlay

from scripts.ml import audit_e484_uncensored_piqe_mask as e484
from scripts.ml import fetch_e496_original_tiff_masks as source
from scripts.ml.audit_e479_production_qc_report import AuditError
from scripts.ml.e180_tissue_membership_contract import coordinate_digest, native_keys


STRIPE_ROWS = 256
ROI_SIZE = {"qc": 224, "tissue": 112}
ROI_ORIGIN = {"qc": 0, "tissue": 56}
PROJECTED = {"qc": (154, 154), "tissue": (77, 77)}
TIFF_UNIT_UM = {2: 25_400, 3: 10_000, 4: 1_000, 5: 1}
MAX_NATIVE_CHUNK_BYTES = 8 * 1024 * 1024
EDGE_HALF_WINDOW = 4
EDGE_SENTINEL = 251
SAFE_INPUT_ERRORS = (
    OSError,
    TypeError,
    ValueError,
    KeyError,
    AttributeError,
    ArithmeticError,
    pa.ArrowException,
    openslide.OpenSlideError,
)


def score_digest(values):
    return hashlib.sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


def witness_key(role):
    return {
        "qc": "original_ordered_stored_QC_clean_float64_sha256",
        "tissue": "original_ordered_stored_tissue_positive_float64_sha256",
    }[role]


def cached_coordinates(case, assets):
    prior = e484.prior
    paths, pins, slides, _, families, counts, digests = prior.load_scope()
    ordinal = case["original_training_ordinal"]
    expected = case["stored_overlap_witness"]
    if (
        not 0 < ordinal < len(slides)
        or str(families[ordinal]) != case["accession_family"]
        or counts[ordinal] != source.ROWS
        or digests[ordinal].decode() != expected["exact_original_coordinate_digest"]
    ):
        raise AuditError("original_training_coordinate_witness_mismatch")
    wsi_path = (
        Path("/mnt") / case["original_production_raster_locators"]["wsi"]
    ).as_posix()
    table_path = prior.native.pinned(
        paths["original_tiling"] / "slides.parquet", pins["original_tiling_slides"]
    )
    columns = [
        "id",
        "path",
        "level",
        "mpp_x",
        "mpp_y",
        "extent_x",
        "extent_y",
        "tile_extent_x",
        "tile_extent_y",
        "stride_x",
        "stride_y",
        "downsample",
    ]
    rows = pq.read_table(
        table_path, columns=columns, filters=[("path", "=", wsi_path)]
    ).to_pylist()
    if len(rows) != 1 or Path(wsi_path).stem != str(slides[ordinal]):
        raise AuditError("frozen_original_tiff_tiler_row_not_unique")
    row = rows[0]
    original = case["geometry_evidence"]
    extent = (row["extent_x"], row["extent_y"])
    mpp = (float(row["mpp_x"]), float(row["mpp_y"]))
    factor = row["downsample"]
    wsi = assets["wsi"]
    if (
        [
            row[name]
            for name in (
                "level",
                "tile_extent_x",
                "tile_extent_y",
                "stride_x",
                "stride_y",
            )
        ]
        != [2, 224, 224, 112, 112]
        or extent != tuple(original["archived_l2_extent_xy"])
        or mpp != tuple(original["archived_l2_pitch_um_xy"])
        or factor != original["archived_l2_downsample"]
        or not all(
            abs(base / factor - reduced) < 1
            and math.isclose(native_pitch * factor, pitch, rel_tol=1e-8)
            for base, reduced, native_pitch, pitch in zip(
                wsi["base_extent_xy"], extent, wsi["base_pitch_um_xy"], mpp, strict=True
            )
        )
    ):
        raise AuditError("original_tiff_l2_projection_mismatch")

    tiles = prior.native.pinned(
        paths["original_tiling"] / "tiles.parquet", pins["original_tiling_tiles"]
    )
    table = ds.dataset(tiles).to_table(
        columns=["x", "y", "tissue_overlap", "blur_overlap"],
        filter=ds.field("slide_id") == row["id"],
        use_threads=False,
    )
    xy = np.column_stack([table[key].to_numpy() for key in ("x", "y")])
    keys = native_keys(xy)
    order = np.argsort(keys)
    ordered_digest = coordinate_digest(keys[order])
    if (
        len(keys) != source.ROWS
        or ordered_digest != expected["exact_original_coordinate_digest"]
        or np.any(xy >= np.asarray(extent))
        or np.any((xy - xy[0]) % 112)
    ):
        raise AuditError("original_retained_coordinate_membership_mismatch")
    cached = {
        role: table[column].to_numpy()[order].astype("<f8")
        for role, column in (("qc", "blur_overlap"), ("tissue", "tissue_overlap"))
    }
    for role, values in cached.items():
        cutoff = 0.50 if role == "qc" else 0.25
        if (
            not np.all(np.isfinite(values) & (values > cutoff) & (values <= 1))
            or np.min(values) == np.max(values)
            or score_digest(values) != expected[witness_key(role)]
        ):
            raise AuditError("original_ordered_overlap_witness_mismatch")
    return xy[order], mpp, cached, ordered_digest


def checked_ratiopath():
    metadata = distribution("ratiopath").read_text("direct_url.json")
    if json.loads(metadata)["vcs_info"]["commit_id"] != e484.RATIOPATH_COMMIT:
        raise AuditError("production_ratiopath_commit_mismatch")


def first_ifd_pitch(page):
    tags = page.tags
    unit = TIFF_UNIT_UM.get(int(tags["ResolutionUnit"].value))
    if unit is None:
        raise AuditError("first_ifd_resolution_unit_unsupported")
    result = []
    for name in ("XResolution", "YResolution"):
        numerator, denominator = tags[name].value
        if numerator <= 0 or denominator <= 0:
            raise AuditError("first_ifd_nonpositive_rational_resolution")
        result.append(Fraction(unit * denominator, numerator))
    return tuple(result)


def audited_raster(stack, path, expected, wsi, l2_mpp):
    array, frame, summary = e484.audited_base(
        stack,
        path,
        {
            "extent_xy": expected["base_extent_xy"],
            "pitch_nm_xy": [value * 1000 for value in expected["base_pitch_um_xy"]],
        },
        wsi,
    )
    if (
        array.dtype not in (np.dtype("bool"), np.dtype("uint8"))
        or tuple(array.shape[:2]) != (frame.height, frame.width)
        or (array.ndim == 3 and array.shape[-1] != 3)
        or math.prod(array.chunks) * array.dtype.itemsize > MAX_NATIVE_CHUNK_BYTES
    ):
        raise AuditError("native_mask_dtype_shape_or_decode_chunk_outside_scope")
    with tifffile.TiffFile(path) as image:
        pitch = first_ifd_pitch(image.pages[0])
        levels = image.series[0].levels
        level_dimensions = [
            (level.pages[0].imagewidth, level.pages[0].imagelength) for level in levels
        ]
        if (
            len(levels) != expected["pyramid_level_count"]
            or not all(
                level.pages[0].is_tiled
                and level.pages[0].compression in e484.LOSSLESS_TIFF
                for level in levels
            )
            or any(
                abs(old - 2 * new) > 1
                for a, b in pairwise(level_dimensions)
                for old, new in zip(a, b, strict=True)
            )
            or not np.allclose(
                [float(p) for p in pitch],
                [frame.mpp_x, frame.mpp_y],
                rtol=1e-12,
                atol=0,
            )
        ):
            raise AuditError("actual_lossless_tiff_pyramid_or_rational_pitch_mismatch")
    with OpenSlide(str(path)) as slide:
        if (
            list(slide.level_dimensions) != level_dimensions
            or slide.closest_level(l2_mpp) != 0
            or not np.allclose(
                slide.slide_resolution(0), [float(p) for p in pitch], rtol=1e-8, atol=0
            )
        ):
            raise AuditError("native_openslide_pyramid_or_resolution_mismatch")
    info = summary | {
        "native_pyramid_levels": len(level_dimensions),
        "lossless": True,
        "native_resolution_um_rational_xy": [
            [p.numerator, p.denominator] for p in pitch
        ],
        "selected_level": 0,
    }
    return array, frame, pitch, info


def native_windows(xy, l2_mpp, pitch, role):
    ratios = (np.asarray(l2_mpp) / [float(value) for value in pitch]).astype(np.float32)
    origin = np.maximum(0, np.rint((xy + ROI_ORIGIN[role]).astype(np.float32) * ratios))
    size = np.rint(np.float32(ROI_SIZE[role]) * ratios)
    return origin.astype(np.int64), tuple(map(int, size))


def direct_window(array, start, size):
    x, y = map(int, start)
    width, height = map(int, size)
    end_x = min(x + width, array.shape[1])
    end_y = min(y + height, array.shape[0])
    out = np.zeros((height, width), dtype=np.uint8)
    if x < end_x and y < end_y:
        values = e484.grayscale(array[y:end_y, x:end_x])
        out[: end_y - y, : end_x - x] = values
        if values.dtype.kind == "b":
            out *= 255
    return out


def edge_padding_proof(path, array, frame, l2_mpp):
    """Verify clipped support and compositing separately from native pixel color."""
    half = EDGE_HALF_WINDOW
    size = (2 * half, 2 * half)
    starts = {
        "corner": (frame.width - half, frame.height - half),
        "right": (frame.width - half, frame.height // 2),
        "bottom": (frame.width // 2, frame.height - half),
    }
    windows = {}
    with OpenSlide(str(path)) as slide:
        if slide.closest_level(l2_mpp) != 0:
            raise AuditError("edge_probe_not_on_native_base")
        for name, (x, y) in starts.items():
            width, height = size
            expected = direct_window(array, (x, y), size)
            cols = x + np.arange(width)
            rows = y + np.arange(height)
            inside = (rows[:, None] < frame.height) & (cols[None, :] < frame.width)
            outside = ~inside
            if not np.any(inside) or not np.any(outside):
                raise AuditError("edge_probe_does_not_cross_native_extent")
            rgba = np.asarray(slide.read_region((x, y), 0, size))
            zero = slide.read_tile(x, y, width, height, 0, background=0)
            sentinel = slide.read_tile(x, y, width, height, 0, background=EDGE_SENTINEL)
            alpha = rgba[..., 3]
            outside_wrong = outside & (
                (alpha != 0)
                | np.any(zero != 0, axis=-1)
                | np.any(sentinel != EDGE_SENTINEL, axis=-1)
            )
            inside_wrong = inside & (
                ((alpha != 0) & (alpha != 255))
                | ((alpha == 0) & (expected != 0))
                | np.any(zero != expected[..., None], axis=-1)
            )
            windows[name] = {
                "in_bounds_cells": int(np.count_nonzero(inside)),
                "in_bounds_transparent_cells": int(
                    np.count_nonzero(inside & (alpha == 0))
                ),
                "in_bounds_pixel_disagreements": int(np.count_nonzero(inside_wrong)),
                "out_of_bounds_cells": int(np.count_nonzero(outside)),
                "out_of_bounds_padding_disagreements": int(
                    np.count_nonzero(outside_wrong)
                ),
            }
    padding_exact = all(
        not row["out_of_bounds_padding_disagreements"] for row in windows.values()
    )
    inside_exact = all(
        not row["in_bounds_pixel_disagreements"] for row in windows.values()
    )
    return {
        "fixed_crossing_windows": windows,
        "out_of_bounds_padding_exact": padding_exact,
        "independent_tiff_in_bounds_pixels_exact": inside_exact,
    }


def direct_proof(path, role, record, xy, l2_mpp, previous, replay):
    array, frame, pitch, _ = record
    ordinals = [0, len(xy) // 2, len(xy) - 1]
    sample = xy[ordinals]
    starts, size = native_windows(sample, l2_mpp, pitch, role)
    if size != PROJECTED[role]:
        raise AuditError("independent_float32_window_size_mismatch")
    historical = _tile_overlay(
        e484.ROIS[role],
        pa.repeat(str(path), len(sample)),
        pa.array(sample[:, 0]),
        pa.array(sample[:, 1]),
        pa.repeat(l2_mpp[0], len(sample)),
        pa.repeat(l2_mpp[1], len(sample)),
    )
    for index, position, original_pixels in zip(
        ordinals, starts, historical, strict=True
    ):
        pixels = direct_window(array, position, size)
        zeros = int(np.count_nonzero(pixels == 0)) / pixels.size
        value = zeros if role == "qc" else 1.0 - zeros
        if (
            original_pixels.shape != (*pixels.shape, 3)
            or np.any(np.ma.getmaskarray(original_pixels))
            or not np.array_equal(
                original_pixels.data,
                np.broadcast_to(pixels[..., None], original_pixels.shape),
            )
            or value != previous[index]
            or value != replay[index]
        ):
            raise AuditError("independent_native_zero_origin_window_mismatch")
    return {
        "independent_windows_exact": len(ordinals),
        "projected_window_xy": list(size),
        "native_edge_padding": edge_padding_proof(path, array, frame, l2_mpp),
    }


def role_proof(path, role, record, xy, mpp, expected):
    replay = e484.production_fractions(path, role, xy, mpp)
    if not np.all(np.isfinite(replay) & (replay >= 0) & (replay <= 1)):
        raise AuditError("production_overlap_outside_numeric_domain")
    previous_sha = score_digest(expected)
    fresh_sha = score_digest(replay)
    result = {
        "original_rows": len(expected),
        "exact_overlaps": int(np.count_nonzero(replay == expected)),
        "max_abs_difference": float(np.max(np.abs(replay - expected))),
        "cached_overlap_sha256": previous_sha,
        "replayed_overlap_sha256": fresh_sha,
        "digest_exact": previous_sha == fresh_sha,
        "native_tiff": record[3],
    }
    if not result["digest_exact"]:
        return result | {
            "status": "abstain",
            "reason": "original_overlap_digest_mismatch",
        }
    try:
        result.update(direct_proof(path, role, record, xy, mpp, expected, replay))
    except AuditError as error:
        return result | {"status": "abstain", "reason": str(error)}
    edge = result["native_edge_padding"]
    if not edge["out_of_bounds_padding_exact"]:
        return result | {
            "status": "abstain",
            "reason": "native_outside_alpha_or_background_padding_mismatch",
        }
    if not edge["independent_tiff_in_bounds_pixels_exact"]:
        return result | {
            "status": "abstain",
            "reason": "edge_open_slide_and_lossless_tiff_pixels_differ",
        }
    return result | {"status": "pass"}


def stripe_counts(qc, tissue):
    histogram = {role: np.zeros(256, dtype=np.int64) for role in source.ROLES}
    intersection = 0
    for start in range(0, qc.shape[0], STRIPE_ROWS):
        stripe = slice(start, min(start + STRIPE_ROWS, qc.shape[0]))
        q = e484.grayscale(qc[stripe]).astype(np.uint8, copy=False)
        t = e484.grayscale(tissue[stripe]).astype(np.uint8, copy=False)
        for role, values in (("qc", q), ("tissue", t)):
            histogram[role] += np.bincount(values.ravel(), minlength=256)
        intersection += int(np.count_nonzero((q != 0) & (t != 0)))
    pixels = {role: int(values[1:].sum()) for role, values in histogram.items()}
    return pixels, intersection, histogram


def area_summary(qc, tissue, wsi):
    q, qframe, qpitch, _ = qc
    t, tframe, tpitch, _ = tissue
    if qframe != tframe or qpitch != tpitch:
        raise AuditError("decoded_native_lattices_differ")
    canvas = qframe.width * qframe.height
    mask_span = (qframe.width * qpitch[0], qframe.height * qpitch[1])
    wsi_span = tuple(
        extent * Fraction(str(pitch))
        for extent, pitch in ((wsi.width, wsi.mpp_x), (wsi.height, wsi.mpp_y))
    )
    edges = [native - mask for native, mask in zip(wsi_span, mask_span, strict=True)]
    if any(edge < 0 for edge in edges):
        raise AuditError("native_mask_footprint_not_contained_by_wsi")

    pixels, active, values = stripe_counts(q, t)
    if (
        not 0 < active < pixels["tissue"] < canvas
        or not active <= pixels["qc"] < canvas
        or any(int(hist.sum()) != canvas for hist in values.values())
    ):
        raise AuditError("native_area_or_encoding_not_informative")
    pixel_um2 = qpitch[0] * qpitch[1]
    unknown_um2 = math.prod(wsi_span) - math.prod(mask_span)
    fg_um2 = pixels["tissue"] * pixel_um2
    piqe_fg_um2 = active * pixel_um2
    return {
        "native_canvas_cells": canvas,
        "native_counts": {
            "tissue_positive": pixels["tissue"],
            "piqe_positive": pixels["qc"],
            "tissue_and_piqe_positive": active,
        },
        "native_positive_intensity_codes": {
            role: (np.flatnonzero(hist[1:] > 0) + 1).tolist()
            for role, hist in values.items()
        },
        "native_areas_mm2": {
            "tissue_positive": float(fg_um2 / 1_000_000),
            "piqe_positive": float(pixels["qc"] * pixel_um2 / 1_000_000),
            "tissue_and_piqe_positive": float(piqe_fg_um2 / 1_000_000),
        },
        "tissue_coverage_of_mask_canvas": pixels["tissue"] / canvas,
        "piqe_active_fraction_of_mask_covered_tissue": active / pixels["tissue"],
        "unrepresented_wsi_xy_edge_um": [float(value) for value in edges],
        "unrepresented_wsi_area_mm2": float(unknown_um2 / 1_000_000),
        "geometric_mask_canvas_coverage_of_wsi": float(
            math.prod(mask_span) / math.prod(wsi_span)
        ),
        "tissue_piqe_fraction_worst_case_bounds_including_missing_wsi_edge": [
            float(piqe_fg_um2 / (fg_um2 + unknown_um2)),
            float((piqe_fg_um2 + unknown_um2) / (fg_um2 + unknown_um2)),
        ],
    }


def audit(directory, assets, xy, mpp, cached, coordinate_sha):
    sources, hashes = source.verified_local(directory)
    checked_ratiopath()
    wsi_info = assets["wsi"]
    wsi = SimpleNamespace(
        width=wsi_info["base_extent_xy"][0],
        height=wsi_info["base_extent_xy"][1],
        mpp_x=wsi_info["base_pitch_um_xy"][0],
        mpp_y=wsi_info["base_pitch_um_xy"][1],
    )
    result = {
        "experiment": "E496",
        "case_slot": source.SLOT,
        "source_format": "tiff",
        "ratiopath_commit": e484.RATIOPATH_COMMIT,
        "openslide_library": openslide.__library_version__,
        "original_coordinate_sha256": coordinate_sha,
        "input_tiff_bytes_and_sha256": hashes,
        "original_overlap_parity": {},
        "area": None,
    }
    with (
        zarr.config.set({"async.concurrency": 2, "threading.max_workers": 2}),
        ExitStack() as stack,
    ):
        records = {}
        for role, path in sources.items():
            try:
                record = audited_raster(stack, path, assets[role], wsi, mpp)
                proof = role_proof(path, role, record, xy, mpp, cached[role])
                records[role] = record
            except AuditError as error:
                proof = {"status": "abstain", "reason": str(error)}
            except SAFE_INPUT_ERRORS:
                proof = {
                    "status": "abstain",
                    "reason": "native_tiff_or_projection_unavailable",
                }
            result["original_overlap_parity"][role] = proof
        if not all(
            row["status"] == "pass"
            for row in result["original_overlap_parity"].values()
        ):
            result["area_blocked_reason"] = "both_original_overlap_proofs_required"
            return result
        try:
            first = area_summary(records["qc"], records["tissue"], wsi)
            second = area_summary(records["qc"], records["tissue"], wsi)
            if first != second:
                raise AuditError("native_area_repeat_disagrees")
            result.update(area=first, repeated_native_reductions_equal=True)
        except AuditError as error:
            result["area_blocked_reason"] = str(error)
        except SAFE_INPUT_ERRORS:
            result["area_blocked_reason"] = "bounded_native_area_decode_failed"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-cache", action="store_true")
    mode.add_argument("--input", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    wall, cpu = time.perf_counter(), time.process_time()
    try:
        case, assets = source.frozen_scope()
        xy, mpp, cached, coordinate = cached_coordinates(case, assets)
        if args.verify_cache:
            result = {
                "experiment": "E496",
                "case_slot": source.SLOT,
                "original_rows": len(xy),
                "coordinate_and_both_cached_scorings_exact": True,
                "mask_or_wsi_reads": 0,
            }
        else:
            result = audit(args.input, assets, xy, mpp, cached, coordinate)
    except AuditError as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        return 2
    except SAFE_INPUT_ERRORS:
        print(
            json.dumps({"error": "unavailable_or_invalid_sealed_local_input"}),
            file=sys.stderr,
        )
        return 2
    result["runtime"] = {
        "elapsed_seconds": time.perf_counter() - wall,
        "cpu_seconds": time.process_time() - cpu,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
    }
    print(json.dumps(result, indent=2))
    return 0 if args.verify_cache or result["area"] is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
