#!/usr/bin/env python3
"""Replay production mask overlaps and count tissue-conditioned PIQE area locally."""

import argparse
import hashlib
import json
import math
import os
import re
import stat
import sys
from contextlib import ExitStack
from importlib.metadata import distribution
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
from ratiopath.tiling import tile_overlay_overlap
from shapely.geometry import box

from ml.explainability.dataset_mask_assets import _require_registration, _tiff_frame
from scripts.ml import audit_e473_original_piqe_covariates as prior
from scripts.ml import fetch_e484_original_qc_tiffs as fetch
from scripts.ml.audit_e479_production_qc_report import AuditError
from scripts.ml.e180_tissue_membership_contract import coordinate_digest, native_keys


RATIOPATH_COMMIT = "8eb007e86388767193e73e89a0743f60254af9ec"
ROW_STRIPE = 256
PARITY_BATCH = 128
LOSSLESS_TIFF = {1, 5, 8, 32773, 32946, 50000}
ROIS = {"qc": box(0, 0, 224, 224), "tissue": box(56, 56, 168, 168)}


def owner_only(path, *, directory=False):
    info = path.lstat()
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if not expected(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise AuditError("source_not_owner_only")
    return info


def verified_sources(root):
    if (
        root.parent != Path("/private/tmp")
        or re.fullmatch(r"e484-production-qc\.[A-Za-z0-9_-]+", root.name) is None
    ):
        raise AuditError("unexpected_source_directory")
    owner_only(root, directory=True)
    receipt = root / "retrieval.private.json"
    if owner_only(receipt).st_size > 4096:
        raise AuditError("retrieval_receipt_exceeds_limit")
    document = json.loads(receipt.read_bytes())
    if (
        document["geometry_sha256"] != fetch.GEOMETRY_SHA256
        or document["exact_path_triplet_sha256"]
        != fetch.e482.TRAINING_PATH_TRIPLET_SHA256
        or document["total_tiff_bytes"] != fetch.TOTAL_BYTES
        or set(document["sources"]) != set(fetch.BYTES)
    ):
        raise AuditError("retrieval_receipt_identity_mismatch")
    sources = {}
    fingerprints = {}
    for role, size in fetch.BYTES.items():
        entry = document["sources"][role]
        path = root / f"{role}.tiff"
        if (
            entry["file"] != path.name
            or entry["size"] != size
            or owner_only(path).st_size != size
        ):
            raise AuditError("local_tiff_path_or_size_mismatch")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                raise AuditError("local_tiff_digest_mismatch")
        sources[role] = path
        fingerprints[role] = {"size_bytes": size, "sha256": entry["sha256"]}
    return sources, fingerprints


def cached_coordinates(geometry):
    paths, witness, slides, _, _, counts, digests = prior.load_scope()
    ordinal = fetch.e482.TRAINING_ORDINAL
    slide = str(slides[ordinal])
    tiling = paths["original_tiling"]
    table_path = prior.native.pinned(
        tiling / "slides.parquet", witness["original_tiling_slides"]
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
    rows = pq.read_table(table_path, columns=columns).to_pylist()
    matches = [row for row in rows if Path(row["path"]).stem == slide]
    if len(matches) != 1:
        raise AuditError("original_training_tiler_row_not_unique")
    row = matches[0]
    exp_geometry = geometry["wsi"]
    mpp = (float(row["mpp_x"]), float(row["mpp_y"]))
    if (
        [
            row[key]
            for key in (
                "level",
                "tile_extent_x",
                "tile_extent_y",
                "stride_x",
                "stride_y",
            )
        ]
        != [2, 224, 224, 112, 112]
        or row["downsample"] != 4
        or any(
            not math.isclose(value, expected * 4 / 1000, rel_tol=1e-9)
            for value, expected in zip(mpp, exp_geometry["pitch_nm_xy"], strict=True)
        )
        or not all(
            abs(row[f"extent_{axis}"] * 4 - expected) < 4
            for axis, expected in zip(
                ("x", "y"), exp_geometry["extent_xy"], strict=True
            )
        )
    ):
        raise AuditError("original_l2_grid_mismatch")
    tiles = prior.native.pinned(
        tiling / "tiles.parquet", witness["original_tiling_tiles"]
    )
    table = ds.dataset(tiles).to_table(
        columns=["x", "y", "tissue_overlap", "blur_overlap"],
        filter=ds.field("slide_id") == row["id"],
    )
    xy = np.column_stack([table[key].to_numpy() for key in ("x", "y")])
    keys = native_keys(xy)
    order = np.argsort(keys)
    if (
        len(keys) != counts[ordinal]
        or coordinate_digest(keys[order]) != digests[ordinal].decode()
    ):
        raise AuditError("frozen_original_coordinate_membership_mismatch")
    previous = {
        "qc": table["blur_overlap"].to_numpy()[order],
        "tissue": table["tissue_overlap"].to_numpy()[order],
    }
    return xy[order], mpp, previous


def production_fractions(path, role, xy, mpp):
    native = tile_overlay_overlap._original_fn
    output = np.empty(len(xy), dtype=np.float64)
    for start in range(0, len(xy), PARITY_BATCH):
        indexes = xy[start : start + PARITY_BATCH]
        rows = native(
            ROIS[role],
            pa.repeat(str(path), len(indexes)),
            pa.array(indexes[:, 0]),
            pa.array(indexes[:, 1]),
            pa.repeat(mpp[0], len(indexes)),
            pa.repeat(mpp[1], len(indexes)),
        ).to_pylist()
        zeros = np.asarray([float((row or {}).get("0", 0.0) or 0.0) for row in rows])
        output[start : start + len(indexes)] = zeros if role == "qc" else 1.0 - zeros
    return output


def overlap_proof(sources, geometry):
    source = distribution("ratiopath").read_text("direct_url.json")
    if json.loads(source)["vcs_info"]["commit_id"] != RATIOPATH_COMMIT:
        raise AuditError("production_ratiopath_commit_mismatch")
    xy, mpp, cached = cached_coordinates(geometry)
    proof = {}
    for role, path in sources.items():
        expected = np.asarray(cached[role], dtype=np.float64)
        replay = production_fractions(path, role, xy, mpp)
        repeated = production_fractions(path, role, xy[[0, len(xy) // 2, -1]], mpp)
        if not np.array_equal(replay[[0, len(xy) // 2, -1]], repeated):
            raise AuditError("production_overlap_replay_nondeterministic")
        matches = int(np.count_nonzero(replay == expected))
        proof[role] = {
            "exact_overlaps": matches,
            "total_original_retained_tiles": len(xy),
            "max_abs_difference": float(np.max(np.abs(replay - expected))),
            "digest_exact": hashlib.sha256(replay.astype("<f8").tobytes()).digest()
            == hashlib.sha256(expected.astype("<f8").tobytes()).digest(),
            "nonconstant_cached_values": bool(np.min(expected) < np.max(expected)),
        }
    return proof


def audited_base(stack, path, expected, wsi):
    image = stack.enter_context(tifffile.TiffFile(path))
    frame = _tiff_frame(image, mask=True)
    if frame is None:
        raise AuditError("tiff_calibrated_frame_missing")
    _require_registration(frame, wsi)
    page = image.pages[0]
    if (
        [frame.width, frame.height] != expected["extent_xy"]
        or not all(
            math.isclose(measured, prior_nm / 1000, rel_tol=1e-6)
            for measured, prior_nm in zip(
                (frame.mpp_x, frame.mpp_y), expected["pitch_nm_xy"], strict=True
            )
        )
        or page.compression not in LOSSLESS_TIFF
        or page.photometric
        not in {tifffile.PHOTOMETRIC.MINISBLACK, tifffile.PHOTOMETRIC.RGB}
        or page.axes not in {"YX", "YXS"}
        or page.dtype.kind not in {"u", "b"}
    ):
        raise AuditError("tiff_geometry_or_lossless_encoding_mismatch")
    store = page.aszarr()
    stack.callback(store.close)
    array = zarr.open_array(store, mode="r")
    tags = page.tags
    summary = {
        "shape_xy": [frame.width, frame.height],
        "mpp_xy": [frame.mpp_x, frame.mpp_y],
        "compression": page.compression.name,
        "layout": page.axes,
        "bits_per_sample": page.bitspersample,
        "explicit_orientation_tag": "Orientation" in tags,
        "explicit_xy_position_tags": [
            tag in tags for tag in ("XPosition", "YPosition")
        ],
    }
    return array, frame, summary


def grayscale(values):
    if values.ndim == 3:
        if values.shape[-1] != 3 or not all(
            np.array_equal(values[..., 0], values[..., channel]) for channel in (1, 2)
        ):
            raise AuditError("native_mask_rgb_not_replicated_grayscale")
        return values[..., 0]
    if values.ndim != 2:
        raise AuditError("unexpected_native_mask_dimensions")
    return values


def edge_probe(path, array, frame, pitch):
    with OpenSlide(str(path)) as slide:
        x, y = frame.width - 1, frame.height - 1
        chosen = slide.closest_level(pitch)
        edge = slide.read_tile(x, y, 2, 2, 0, background=0)
    expected = int(grayscale(array[y : y + 1, x : x + 1])[0, 0])
    expected = expected * 255 if array.dtype.kind == "b" else expected
    return bool(
        chosen == 0
        and np.all(edge[0, 0] == expected)
        and np.all(edge[0, 1:] == 0)
        and np.all(edge[1:, :] == 0)
    )


def native_area(sources, geometry, proof):
    if any(
        not (entry["digest_exact"] and entry["nonconstant_cached_values"])
        for entry in proof.values()
    ):
        raise AuditError("production_overlap_parity_failed")
    w, h = geometry["wsi"]["extent_xy"]
    pitch_x, pitch_y = (v / 1000 for v in geometry["wsi"]["pitch_nm_xy"])
    wsi = SimpleNamespace(width=w, height=h, mpp_x=pitch_x, mpp_y=pitch_y)

    with ExitStack() as stack:
        records = {
            role: audited_base(stack, path, geometry[role], wsi)
            for role, path in sources.items()
        }
        qc, qframe, _ = records["qc"]
        tissue, tframe, _ = records["tissue"]
        if qframe != tframe:
            raise AuditError("source_raster_frames_differ")
        if (
            (qframe.width, qframe.height) != (w // 8, h // 8)
            or not math.isclose(qframe.mpp_x, 8 * pitch_x, rel_tol=1e-6)
            or not math.isclose(qframe.mpp_y, 8 * pitch_y, rel_tol=1e-6)
        ):
            raise AuditError("wsi_edge_not_an_eightfold_floored_grid")
        padding = {
            role: edge_probe(
                sources[role], record[0], record[1], (pitch_x * 4, pitch_y * 4)
            )
            for role, record in records.items()
        }
        if not all(padding.values()):
            raise AuditError("production_mask_edge_probe_failed")

        counts = {
            "tissue_positive": 0,
            "piqe_positive": 0,
            "tissue_and_piqe_positive": 0,
        }
        for start in range(0, qframe.height, ROW_STRIPE):
            region = slice(start, min(start + ROW_STRIPE, qframe.height))
            positive = grayscale(qc[region]) != 0
            foreground = grayscale(tissue[region]) != 0
            counts["piqe_positive"] += int(np.count_nonzero(positive))
            counts["tissue_positive"] += int(np.count_nonzero(foreground))
            counts["tissue_and_piqe_positive"] += int(
                np.count_nonzero(positive & foreground)
            )

    canvas = qframe.width * qframe.height
    foreground = counts["tissue_positive"]
    active = counts["tissue_and_piqe_positive"]
    if (
        not 0 < active < foreground < canvas
        or not active <= counts["piqe_positive"] < canvas
    ):
        raise AuditError("noninformative_native_mask_area")
    pixel_mm2 = qframe.mpp_x * qframe.mpp_y / 1e6
    missing_wsi_pixels = w * h - 64 * canvas
    missing_equivalent_cells = missing_wsi_pixels / 64
    return {
        "native_tiff": {role: record[2] for role, record in records.items()},
        "zero_padding_beyond_mask_reproduced": padding,
        "counted_native_mask_cells": canvas,
        "native_counts": counts,
        "native_areas_mm2": {name: count * pixel_mm2 for name, count in counts.items()},
        "tissue_coverage_of_mask_canvas": foreground / canvas,
        "piqe_active_fraction_of_mask_covered_tissue": active / foreground,
        "unrepresented_wsi_xy_edge_pixels_at_l0": [w % 8, h % 8],
        "unrepresented_wsi_l0_cells": missing_wsi_pixels,
        "unrepresented_wsi_area_mm2": missing_wsi_pixels * pitch_x * pitch_y / 1e6,
        "geometric_mask_canvas_coverage_of_wsi": 64 * canvas / (w * h),
        "tissue_piqe_fraction_worst_case_bounds_including_missing_wsi_edge": [
            active / (foreground + missing_equivalent_cells),
            (active + missing_equivalent_cells)
            / (foreground + missing_equivalent_cells),
        ],
    }


def audit(root):
    sources, fingerprints = verified_sources(root)
    geometry = fetch.geometry_receipt()["file_info"]["geometry"]
    proof = overlap_proof(sources, geometry)
    result = {
        "training_ordinal_zero_based": fetch.e482.TRAINING_ORDINAL,
        "ratiopath_commit": RATIOPATH_COMMIT,
        "openslide_library": openslide.__library_version__,
        "input_tiff_bytes_and_sha256": fingerprints,
        "original_overlap_parity": proof,
    }
    try:
        result["area"] = native_area(sources, geometry, proof)
    except AuditError as exc:
        result["area"] = None
        result["area_blocked_reason"] = str(exc)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = audit(args.input)
    except (AuditError, ValueError, OSError, TypeError, KeyError) as exc:
        code = (
            str(exc)
            if isinstance(exc, AuditError)
            else "unavailable_or_invalid_local_inputs"
        )
        print(json.dumps({"error": code}), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0 if result["area"] is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
