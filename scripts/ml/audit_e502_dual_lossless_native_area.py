#!/usr/bin/env python3
"""Verify original mask geometry, lossless overlap replay and native area offline."""

import hashlib
import json
import math
import os
import resource
import sys
import time
import zlib
from contextlib import ExitStack
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import numpy as np
import pyarrow as pa
import tifffile
import zarr
from ratiopath.tiling.overlays import _scale_overlay

from ml.explainability.dataset_mask_assets import _tiff_frame
from scripts.ml import audit_e484_uncensored_piqe_mask as e484
from scripts.ml import audit_e496_tiff_production_masks as e496
from scripts.ml import fetch_e496_original_tiff_masks as tiff_source
from scripts.ml.audit_e479_production_qc_report import AuditError
from scripts.ml.e180_tissue_membership_contract import coordinate_digest, native_keys


ROOT = Path(__file__).resolve().parents[2] / "outputs/mask-error-driven-loop-20261205"
PROTOCOL = ROOT / "e502-dual-lossless-native-area-protocol-r1.json"
PROTOCOL_SHA = "d8ee1afdff461a56d8f086afd7a538a4d34e6b056e4e525ee4f838525c0c2113"
MRXS_DIR = Path("/private/tmp/e484-production-qc.kpgi7uaj")
TIFF_DIR = Path("/private/tmp/e496-tiff-production-qc._cedxqsy")
CONTROL_RECEIPT = ROOT / "e484-uncensored-piqe-one-slide-result.json"
TIFF_RECEIPT = Path("/private/tmp/e496-native-edge.6QgDjYBe/component-audit.json")
EDGE_RECEIPT = Path("/private/tmp/e496-edge-diagnosis.mS2b5E1X/aggregate.json")
ROLES = ("qc", "tissue")
BLOCK = 512
MAX_COMPRESSED_BLOCK_BYTES = BLOCK * BLOCK * 2
MAX_CACHE_TILES = 32


def pinned_document(path, sha, cap=128 * 1024):
    with path.open("rb") as stream:
        body = stream.read(cap + 1)
    if len(body) > cap or hashlib.sha256(body).hexdigest() != sha:
        raise AuditError("sealed_protocol_or_prior_receipt_digest_mismatch")
    return json.loads(body)


@dataclass(frozen=True)
class NativeGrid:
    width: int
    height: int
    pitch: tuple[Fraction, Fraction]
    pyramid_count: int

    @property
    def cells(self):
        return self.width * self.height


def base_grid(image, expected_extent, expected_pitch, expected_levels):
    page = image.pages[0]
    frame = _tiff_frame(image, mask=True)
    pitch = e496.first_ifd_pitch(page)
    levels = image.series[0].levels
    dimensions = [
        (level.pages[0].imagewidth, level.pages[0].imagelength) for level in levels
    ]
    if (
        frame is None
        or [frame.width, frame.height] != expected_extent
        or not all(
            math.isclose(float(native), frame_pitch, rel_tol=1e-12)
            for native, frame_pitch in zip(
                pitch, (frame.mpp_x, frame.mpp_y), strict=True
            )
        )
        or not all(
            math.isclose(float(native), witness, rel_tol=1e-8)
            for native, witness in zip(pitch, expected_pitch, strict=True)
        )
        or len(levels) != expected_levels
        or levels[0].pages[0].offset != page.offset
        or dimensions[0] != (frame.width, frame.height)
        or any(
            not (fine_x - coarse_x > 0 and fine_y - coarse_y > 0)
            for (fine_x, fine_y), (coarse_x, coarse_y) in pairwise(dimensions)
        )
        or page.axes != "YX"
        or page.photometric != tifffile.PHOTOMETRIC.MINISBLACK
        or page.dtype != np.uint8
        or page.bitspersample != 8
        or page.samplesperpixel != 1
        or int(page.fillorder) != 1
        or int(page.predictor) not in (1, 2)
        or int(page.compression) not in (8, 32946)
        or not page.is_tiled
        or (page.tilelength, page.tilewidth) != (BLOCK, BLOCK)
    ):
        raise AuditError("first_ifd_geometry_or_canonical_lossless_encoding_mismatch")
    return NativeGrid(frame.width, frame.height, pitch, len(levels))


class EncodedRaster:
    """Direct byte-offset, zlib, predictor and clipped tile reconstruction."""

    def __init__(self, path, stack, page, grid):
        self.grid = grid
        self.device = stack.enter_context(path.open("rb", buffering=0))
        self.offsets = page.dataoffsets
        self.lengths = page.databytecounts
        self.predictor = int(page.predictor)
        self.columns = math.ceil(grid.width / BLOCK)
        rows = math.ceil(grid.height / BLOCK)
        size = os.fstat(self.device.fileno()).st_size
        if (
            len(self.offsets) != len(self.lengths)
            or len(self.offsets) != self.columns * rows
        ):
            raise AuditError("incomplete_first_ifd_physical_tile_table")
        spans = []
        for offset, length in zip(self.offsets, self.lengths, strict=True):
            if offset == length == 0:
                continue
            if not (
                0 < length <= MAX_COMPRESSED_BLOCK_BYTES
                and 8 <= offset <= size - length
            ):
                raise AuditError("encoded_tile_range_outside_original_body")
            spans.append((offset, offset + length))
        spans.sort()
        if any(
            end > following_start for (_, end), (following_start, _) in pairwise(spans)
        ):
            raise AuditError("first_ifd_encoded_segments_overlap")
        self._cached_tile = lru_cache(maxsize=MAX_CACHE_TILES)(self.tile)

    def tile(self, row, column):
        index = row * self.columns + column
        offset, length = self.offsets[index], self.lengths[index]
        if offset == length == 0:
            return np.zeros((BLOCK, BLOCK), dtype=np.uint8)
        self.device.seek(offset)
        body = self.device.read(length)
        if len(body) != length:
            raise AuditError("incomplete_local_encoded_tile")
        decoder = zlib.decompressobj()
        raw = decoder.decompress(body, BLOCK * BLOCK + 1)
        if (
            len(raw) != BLOCK * BLOCK
            or not decoder.eof
            or decoder.unused_data
            or decoder.unconsumed_tail
        ):
            raise AuditError("encoded_tile_deflate_length_or_envelope_invalid")
        tile = np.frombuffer(raw, dtype=np.uint8).reshape((BLOCK, BLOCK))
        if self.predictor == 2:
            return np.cumsum(tile, axis=1, dtype=np.uint8)
        return tile

    def window(self, x, y, width, height):
        end_x, end_y = (
            min(x + width, self.grid.width),
            min(y + height, self.grid.height),
        )
        out = np.zeros((height, width), dtype=np.uint8)
        if x >= end_x or y >= end_y:
            return out
        for row in range(y // BLOCK, (end_y - 1) // BLOCK + 1):
            for col in range(x // BLOCK, (end_x - 1) // BLOCK + 1):
                tile = self._cached_tile(row, col)
                tx, ty = col * BLOCK, row * BLOCK
                a, b = max(x, tx), max(y, ty)
                c, d = min(end_x, tx + BLOCK), min(end_y, ty + BLOCK)
                out[b - y : d - y, a - x : c - x] = tile[
                    b - ty : d - ty, a - tx : c - tx
                ]
        return out

    def stripe(self, y):
        rows = min(BLOCK, self.grid.height - y)
        stripe = np.empty((rows, self.grid.width), dtype=np.uint8)
        for col in range(self.columns):
            x = col * BLOCK
            cols = min(BLOCK, self.grid.width - x)
            stripe[:, x : x + cols] = self.tile(y // BLOCK, col)[:rows, :cols]
        return stripe

    def clear_cache(self):
        self._cached_tile.cache_clear()


class LibraryRaster:
    """Read canonical first-IFD samples via tifffile/imagecodecs/Zarr."""

    def __init__(self, stack, page, grid):
        self.grid = grid
        store = page.aszarr(read_only=True, maxworkers=2)
        stack.callback(store.close)
        self.array = zarr.open_array(store, mode="r")
        if (
            self.array.dtype != np.uint8
            or self.array.shape != (grid.height, grid.width)
            or self.array.chunks != (BLOCK, BLOCK)
        ):
            raise AuditError("library_native_shape_or_dtype_differs_from_ifd")
        self._cached_tile = lru_cache(maxsize=MAX_CACHE_TILES)(self.tile)

    def tile(self, row, column):
        y, x = row * BLOCK, column * BLOCK
        return self.array[y : y + BLOCK, x : x + BLOCK]

    def window(self, x, y, width, height):
        """Stitch canonical library chunks using clipped absolute rectangles."""
        limit_x, limit_y = (
            min(x + width, self.grid.width),
            min(y + height, self.grid.height),
        )
        out = np.zeros((height, width), dtype=np.uint8)
        if x >= limit_x or y >= limit_y:
            return out
        for row in range(y // BLOCK, (limit_y - 1) // BLOCK + 1):
            for col in range(x // BLOCK, (limit_x - 1) // BLOCK + 1):
                block = self._cached_tile(row, col)
                origin_y, origin_x = row * BLOCK, col * BLOCK
                slice_y = slice(
                    max(y, origin_y), min(limit_y, origin_y + block.shape[0])
                )
                slice_x = slice(
                    max(x, origin_x), min(limit_x, origin_x + block.shape[1])
                )
                out[
                    slice_y.start - y : slice_y.stop - y,
                    slice_x.start - x : slice_x.stop - x,
                ] = block[
                    slice_y.start - origin_y : slice_y.stop - origin_y,
                    slice_x.start - origin_x : slice_x.stop - origin_x,
                ]
        return out

    def stripe(self, y):
        return self.array[y : y + BLOCK, :]

    def clear_cache(self):
        self._cached_tile.cache_clear()


@dataclass(frozen=True)
class BaseProjection:
    pitch: tuple[Fraction, Fraction]

    def closest_level(self, requested):
        if not all(
            0 < float(value) < float(pitch)
            for value, pitch in zip(requested, self.pitch, strict=True)
        ):
            raise AuditError("historical_pitch_does_not_select_native_base")
        return 0

    def slide_resolution(self, level):
        if level != 0:
            raise AuditError("historical_nonbase_projection")
        return tuple(map(float, self.pitch))


def projected(xy, mpp, grid, role, expected):
    starts, size = e496.native_windows(xy, mpp, grid.pitch, role)
    n = len(xy)
    shift = e496.ROI_ORIGIN[role]
    extent = e496.ROI_SIZE[role]
    arrow = _scale_overlay(
        BaseProjection(grid.pitch),
        pa.array(xy[:, 0] + shift),
        pa.array(xy[:, 1] + shift),
        pa.repeat(extent, n),
        pa.repeat(extent, n),
        pa.repeat(mpp[0], n),
        pa.repeat(mpp[1], n),
    )
    expected_fields = {
        "tile_x": starts[:, 0],
        "tile_y": starts[:, 1],
        "tile_extent_x": np.full(n, size[0]),
        "tile_extent_y": np.full(n, size[1]),
        "level": np.zeros(n, dtype=np.int8),
    }
    if list(size) != expected or any(
        not np.array_equal(arrow[key].to_numpy(), field)
        for key, field in expected_fields.items()
    ):
        raise AuditError("original_arrow_and_numpy_native_projected_windows_differ")
    return starts, size


def overlap_proof(decoders, grid, role, xy, mpp, expected, size):
    starts, (width, height) = projected(xy, mpp, grid, role, size)
    cached = np.asarray(expected, dtype="<f8")
    a_score, b_score = np.empty(len(xy), dtype="<f8"), np.empty(len(xy), dtype="<f8")
    interior = frozenset((0, len(xy) // 2, len(xy) - 1))
    pixel_exact, interior_exact = 0, 0
    denominator = width * height
    for i, (x, y) in enumerate(starts):
        a = decoders[0].window(int(x), int(y), width, height)
        b = decoders[1].window(int(x), int(y), width, height)
        if np.array_equal(a, b):
            pixel_exact += 1
            interior_exact += int(i in interior)
        for values, patch in ((a_score, a), (b_score, b)):
            zero = int(np.count_nonzero(patch == 0)) / denominator
            values[i] = zero if role == "qc" else 1.0 - zero
    for decoder in decoders:
        decoder.clear_cache()
    stored_sha = e496.score_digest(cached)
    digests = {
        name: e496.score_digest(scores)
        for name, scores in (("encoded", a_score), ("library", b_score))
    }
    return {
        "windows": len(xy),
        "projected_shape_xy": [width, height],
        "arrow_numpy_all_projected_windows_exact": True,
        "whole_window_pixel_matches": pixel_exact,
        "three_fixed_archived_windows_pixel_matches": interior_exact,
        "cached_overlap_sha256": stored_sha,
        "decoder_overlap_sha256": digests,
        "decoder_exact_cached_scores": {
            "encoded": int(np.count_nonzero(a_score == cached)),
            "library": int(np.count_nonzero(b_score == cached)),
        },
        "max_cached_score_abs_difference": {
            "encoded": float(np.max(np.abs(a_score - cached))),
            "library": float(np.max(np.abs(b_score - cached))),
        },
        "pass": pixel_exact == len(xy)
        and interior_exact == 3
        and set(digests.values()) == {stored_sha},
    }


class NativeTotals:
    def __init__(self):
        self.hashes = {role: hashlib.sha256() for role in ROLES}
        self.hist = {role: np.zeros(256, dtype=np.int64) for role in ROLES}
        self.joint = 0

    def accumulate(self, stripes):
        for role, values in stripes.items():
            native = np.ascontiguousarray(values)
            self.hashes[role].update(memoryview(native).cast("B"))
            self.hist[role] += np.bincount(native.ravel(), minlength=256)
        self.joint += int(
            np.count_nonzero((stripes["qc"] != 0) & (stripes["tissue"] != 0))
        )

    def result(self, cells):
        if any(sum(hist) != cells for hist in self.hist.values()):
            raise AuditError("native_cell_histogram_does_not_cover_rectangle")
        return {
            "native_row_sha256": {
                role: digest.hexdigest() for role, digest in self.hashes.items()
            },
            "native_histogram": {
                role: {str(code): int(hist[code]) for code in np.flatnonzero(hist)}
                for role, hist in self.hist.items()
            },
            "native_positive_intensity_codes": {
                role: (np.flatnonzero(hist[1:] > 0) + 1).tolist()
                for role, hist in self.hist.items()
            },
            "native_counts": {
                "tissue_positive": int(self.hist["tissue"][1:].sum()),
                "piqe_positive": int(self.hist["qc"][1:].sum()),
                "tissue_and_piqe_positive": self.joint,
            },
        }


def native_streams(pairs, grid):
    totals = [NativeTotals(), NativeTotals()]
    for y in range(0, grid.height, BLOCK):
        stripes = [{role: pairs[role][i].stripe(y) for role in ROLES} for i in range(2)]
        if any(
            not np.array_equal(stripes[0][role], stripes[1][role]) for role in ROLES
        ):
            raise AuditError("independent_native_stream_pixel_mismatch")
        for total, stripe in zip(totals, stripes, strict=True):
            total.accumulate(stripe)
    first, second = [total.result(grid.cells) for total in totals]
    if first != second:
        raise AuditError("independent_native_stream_digest_or_counts_mismatch")
    return first | {"both_native_row_digests_histograms_and_counts_exact": True}


def registered(case, grid, original_wsi_extent, original_wsi_pitch):
    if case == "e484_mrxs_control":
        if (grid.width, grid.height) != tuple(i // 8 for i in original_wsi_extent):
            raise AuditError("e484_original_eightfold_native_extent_differs")
        wsi_pitch = tuple(p / 8 for p in grid.pitch)
        if not all(
            # The original control registers an exact eightfold pixel lattice
            # while admitting the recorded WSI/TIFF calibration rounding.
            math.isclose(float(p), observed, rel_tol=1e-6)
            for p, observed in zip(wsi_pitch, original_wsi_pitch, strict=True)
        ):
            raise AuditError("e484_original_eightfold_native_spacing_differs")
    else:
        wsi_pitch = tuple(Fraction(str(p)) for p in original_wsi_pitch)
    wsi_span = tuple(n * p for n, p in zip(original_wsi_extent, wsi_pitch, strict=True))
    mask_span = (grid.width * grid.pitch[0], grid.height * grid.pitch[1])
    gaps = tuple(a - b for a, b in zip(wsi_span, mask_span, strict=True))
    if any(
        not 0 <= gap < spacing for gap, spacing in zip(gaps, grid.pitch, strict=True)
    ):
        raise AuditError(
            "native_rectangle_not_contained_within_registered_source_support"
        )
    return wsi_span, mask_span, gaps


def physical_area(case, grid, streams, registration, original_wsi):
    wsi_span, mask_span, gaps = registration
    counts = streams["native_counts"]
    foreground, piqe, joint = (
        counts[k]
        for k in ("tissue_positive", "piqe_positive", "tissue_and_piqe_positive")
    )
    if not 0 < foreground < grid.cells or not 0 <= joint <= min(foreground, piqe):
        raise AuditError("native_tissue_denominator_or_piqe_count_invalid")
    spacing = math.prod(grid.pitch)
    unknown = math.prod(wsi_span) - math.prod(mask_span)
    unknown_area_um2 = unknown
    if case == "e484_mrxs_control":
        # Preserve E484's area conversion for the missing whole WSI pixels.
        original_extent, original_pitch = original_wsi
        missing_pixels = math.prod(original_extent) - 64 * grid.cells
        unknown_area_um2 = missing_pixels * math.prod(
            Fraction(str(pitch)) for pitch in original_pitch
        )
    area = {key: count * spacing for key, count in counts.items()}
    denominator = foreground * spacing + unknown
    return {
        "counted_native_mask_cells": grid.cells,
        "native_areas_mm2": {
            key: float(value / 1_000_000) for key, value in area.items()
        },
        "tissue_coverage_of_mask_canvas": foreground / grid.cells,
        "piqe_active_fraction_of_mask_covered_tissue": joint / foreground,
        "unrepresented_wsi_xy_edge_um": [float(x) for x in gaps],
        "unrepresented_wsi_area_mm2": float(unknown_area_um2 / 1_000_000),
        "geometric_mask_canvas_coverage_of_wsi": float(
            math.prod(mask_span) / math.prod(wsi_span)
        ),
        "tissue_piqe_fraction_worst_case_bounds_including_missing_wsi_edge": [
            float(joint * spacing / denominator),
            float((joint * spacing + unknown) / denominator),
        ],
    }


def control_matches(extent, streams, area, expected):
    target = expected["area"]
    w, h = extent
    scalars = (
        "tissue_coverage_of_mask_canvas",
        "piqe_active_fraction_of_mask_covered_tissue",
        "unrepresented_wsi_area_mm2",
        "geometric_mask_canvas_coverage_of_wsi",
    )

    def close(a, b):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=0.0)

    name = "tissue_piqe_fraction_worst_case_bounds_including_missing_wsi_edge"
    if (
        streams["native_counts"] != target["native_counts"]
        or area["counted_native_mask_cells"] != target["counted_native_mask_cells"]
        or w * h - 64 * area["counted_native_mask_cells"]
        != target["unrepresented_wsi_l0_cells"]
        or [w % 8, h % 8] != target["unrepresented_wsi_xy_edge_pixels_at_l0"]
        or any(not close(area[key], target[key]) for key in scalars)
        or any(
            not close(value, target["native_areas_mm2"][key])
            for key, value in area["native_areas_mm2"].items()
        )
        or not all(close(a, b) for a, b in zip(area[name], target[name], strict=True))
    ):
        raise AuditError(
            "e484_native_counts_physical_areas_or_missing_denominator_mismatch"
        )


def case_sources(case):
    if case == "e484_mrxs_control":
        files, sha = e484.verified_sources(MRXS_DIR)
        geometry = e484.fetch.geometry_receipt()["file_info"]["geometry"]
        expected = {
            role: (
                geometry[role]["extent_xy"],
                [x / 1000 for x in geometry[role]["pitch_nm_xy"]],
                7,
            )
            for role in ROLES
        }
        wsi = (
            geometry["wsi"]["extent_xy"],
            [x / 1000 for x in geometry["wsi"]["pitch_nm_xy"]],
        )
        xy, mpp, cached = e484.cached_coordinates(geometry)
        witness = coordinate_digest(native_keys(xy))
    else:
        files, sha = tiff_source.verified_local(TIFF_DIR)
        case_info, geometry = tiff_source.frozen_scope()
        expected = {
            role: (
                geometry[role]["base_extent_xy"],
                geometry[role]["base_pitch_um_xy"],
                geometry[role]["pyramid_level_count"],
            )
            for role in ROLES
        }
        wsi = geometry["wsi"]["base_extent_xy"], geometry["wsi"]["base_pitch_um_xy"]
        xy, mpp, cached, witness = e496.cached_coordinates(case_info, geometry)
    return files, sha, expected, wsi, xy, mpp, cached, witness


def audit_case(case, protocol, prior, result):
    files, hashes, expected, wsi, xy, mpp, cached, witness = case_sources(case)
    if {role: row["sha256"] for role, row in hashes.items()} != protocol[
        "input_tiff_sha256"
    ][case] or len(xy) != protocol["retained_windows_per_role"][case]:
        raise AuditError("pinned_original_payload_or_retained_row_counts_differ")
    result.update(
        input_tiff_bytes_and_sha256=hashes, original_coordinate_sha256=witness
    )
    with ExitStack() as stack:
        grids, pairs = {}, {}
        for role in ROLES:
            image = stack.enter_context(tifffile.TiffFile(files[role]))
            grid = base_grid(image, *expected[role])
            page = image.pages[0]
            pairs[role] = (
                EncodedRaster(files[role], stack, page, grid),
                LibraryRaster(stack, page, grid),
            )
            grids[role] = grid
        grid = grids["qc"]
        if grid != grids["tissue"]:
            raise AuditError("qc_and_tissue_native_lattices_differ")
        registration = registered(case, grid, *wsi)
        result["geometry"] = {
            "native_extent_xy": [grid.width, grid.height],
            "native_pyramid_levels": grid.pyramid_count,
            "native_pixel_size_um_rational_xy": [
                [p.numerator, p.denominator] for p in grid.pitch
            ],
            "coincident_calibrated_zero_origin_and_contained": True,
        }
        result["original_overlap_proof"] = {
            role: overlap_proof(
                pairs[role],
                grid,
                role,
                xy,
                mpp,
                cached[role],
                protocol["native_window_shape_xy"][case][role],
            )
            for role in ROLES
        }
        if not all(
            value["pass"] for value in result["original_overlap_proof"].values()
        ):
            raise AuditError("independent_lossless_retained_overlaps_differ")
        streams = native_streams(pairs, grid)
        area = physical_area(case, grid, streams, registration, wsi)
        if case == "e484_mrxs_control":
            control_matches(wsi[0], streams, area, prior)
            result["matches_previous_e484_counts_areas_and_denominators"] = True
        result.update(native_streams=streams, area=area)


def main():
    os.umask(0o077)
    begin = time.perf_counter()
    output = {
        "experiment": "E502",
        "protocol_sha256": PROTOCOL_SHA,
        "cases": {},
        "area_released": False,
    }
    try:
        protocol = pinned_document(PROTOCOL, PROTOCOL_SHA)
        sources = protocol["prior_receipts"]
        control = pinned_document(
            CONTROL_RECEIPT, sources["e484_published_result_sha256"]
        )
        tiff = pinned_document(
            TIFF_RECEIPT, sources["e496_cached_overlap_component_sha256"]
        )
        edge = pinned_document(
            EDGE_RECEIPT, sources["e496_offline_edge_diagnostic_sha256"]
        )
        if tiff["area"] is not None or edge["verified_distinct_processes"] != 6:
            raise AuditError(
                "existing_e496_abstention_or_offline_diagnostic_does_not_match"
            )
        e496.checked_ratiopath()
        with zarr.config.set({"async.concurrency": 2, "threading.max_workers": 2}):
            for case in protocol["case_order"]:
                row = output["cases"][case] = {"status": "in_progress"}
                audit_case(case, protocol, control, row)
                row["status"] = "passed"
        output.update(status="passed", area_released=True)
    except AuditError as error:
        output.update(status="abstained", reason=str(error))
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        ArithmeticError,
        zlib.error,
        pa.ArrowException,
    ):
        output.update(
            status="abstained", reason="unavailable_or_invalid_sealed_native_raster"
        )
    for case in output["cases"].values():
        if case["status"] == "in_progress":
            case.update(status="abstained", reason=output["reason"])
    output["runtime"] = {
        "wall_seconds": time.perf_counter() - begin,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
    }
    print(json.dumps(output, indent=2))
    return 0 if output["area_released"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
