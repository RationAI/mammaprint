"""Audit two authored atlas overviews with released Double-Pass and saturation Otsu."""

import abc
import argparse
import ast
import gzip
import io
import json
import os
import struct
import zlib
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy
import skimage
from PIL import Image
from scipy import ndimage


LOCK_SHA = "acc9b17a8c6dedcb69e18302ba6d89eec5ca11c925d69da781d6fe53265e1dfb"
READOUT_SHA = "2240b7bc11a17286d963fd2471ea431874524665ae091bbe899b6f4c5228fc5e"
DONORS = ("P27_HD", "P29_HD")
TISSUE = "in_tissue"
ANNOTATION = "annotation"
XY = ["pxl_col_in_fullres", "pxl_row_in_fullres"]
CLASS_NAMES = {
    "TissueDetector",
    "FilterGrays",
    "DownsampleKMeansDetector",
    "DoublePass",
}


def sealed(path, sha):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Sealed source {path.name} is not a regular file")
    data = path.read_bytes()
    if sha256(data).hexdigest() != sha:
        raise ValueError(f"Sealed source {path.name} changed")
    return data


def published_small_objects(mask, *, min_size):
    """Retain the inclusive minimum-size boundary of scikit-image 0.21."""
    if mask.dtype != np.bool_ or mask.ndim != 2 or min_size != 5000:
        raise ValueError(
            "Unexpected call to the original 5000-pixel morphology operation"
        )
    labels, _ = ndimage.label(mask)
    return mask & (np.bincount(labels.ravel())[labels] >= min_size)


def verify_morphology_boundary():
    sizes = np.zeros((55, 210), dtype=bool)
    sizes[:50, :100] = sizes[:50, 110:] = True
    sizes[0, 0] = False
    kept = published_small_objects(sizes, min_size=5000)
    if kept[:, :100].any() or np.count_nonzero(kept[:, 110:]) != 5000:
        raise ValueError("The published strict morphology boundary failed its fixture")


def decode_author_seam(raw):
    tree = ast.parse(raw, filename="upstream/combined_detector_algorithm.py")
    classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name in CLASS_NAMES
    ]
    if (
        len(classes) != len(CLASS_NAMES)
        or {node.name for node in classes} != CLASS_NAMES
    ):
        raise ValueError("The exact authored detector classes were not found")
    # Keep authored detector classes untouched and exclude their WSI/plot CLI.
    namespace = {
        "abc": abc,
        "cv2": cv2,
        "np": np,
        "sk_morphology": SimpleNamespace(remove_small_objects=published_small_objects),
        "Optional": Optional,
    }
    exec(
        compile(
            ast.Module(body=classes, type_ignores=[]),
            "upstream/combined_detector_algorithm.py",
            "exec",
        ),
        namespace,
    )
    return namespace["DoublePass"]


def read_labels(record, receipt):
    sig, _, flags, method, _, _, _, _, _, ln, extra = struct.unpack_from(
        "<4s5H3I2H", record
    )
    if (
        sig != b"PK\x03\x04"
        or flags & 1
        or method != 8
        or record[30 : 30 + ln].decode() != receipt["remote_path"]
    ):
        raise ValueError("Expert annotation ZIP member differs")
    start = 30 + ln + extra
    text = zlib.decompress(record[start : start + receipt["compressed_data_size"]], -15)
    if (
        len(text) != receipt["uncompressed_size"]
        or f"{zlib.crc32(text):08x}" != receipt["crc32"]
    ):
        raise ValueError("Expert annotation member size or CRC differs")
    return pd.read_csv(io.BytesIO(text), names=["barcode", ANNOTATION], header=0)


def author_bins(files, geometry, e77):
    data = {
        kind: sealed(Path(files[kind]["local"]), files[kind]["sha256"])
        for kind in ("expert-labels", "tissue-positions", "scale")
    }
    expert = read_labels(data["expert-labels"], files["expert-labels"])
    scales = json.loads(gzip.decompress(data["scale"]))
    if (
        scales["bin_size_um"] != 8
        or scales["tissue_hires_scalef"] != geometry["hires_iso_scale"]
    ):
        raise ValueError("Frozen 8 µm bins or author overview scale changed")
    positions = pq.read_table(
        io.BytesIO(gzip.decompress(data["tissue-positions"])),
        columns=["barcode", TISSUE, *XY, "array_row", "array_col"],
    ).to_pandas()
    merged = expert.merge(
        positions, on="barcode", how="left", validate="one_to_one", indicator=True
    )
    in_tissue = merged[TISSUE].eq(1)
    if (
        len(positions) != e77["positions_total"]
        or len(merged) != e77["expert_rows"]
        or not merged["_merge"].eq("both").all()
        or positions.duplicated(["array_row", "array_col"]).any()
        or not positions[TISSUE].isin([0, 1]).all()
        or int(in_tissue.sum()) != geometry["in_tissue_position_count"]
        or int((~in_tissue).sum()) != geometry["out_tissue_position_count"]
        or merged.loc[in_tissue, ANNOTATION].value_counts().to_dict()
        != geometry["labels_within_capture"]
    ):
        raise ValueError(
            "Exact author annotation and capture join differs from E77/E175"
        )
    return merged.loc[in_tissue].reset_index(drop=True)


def moving_area(values, edges, axis):
    # Evaluate the primitive of a piecewise-constant source axis at target edges.
    src = np.moveaxis(values, axis, 0)
    n = len(src)
    if edges[0] != 0 or np.any(np.diff(edges) <= 0) or edges[-1] > n:
        raise ValueError("The 10 µm output leaves genuine overview support")
    index = np.floor(edges).astype(int)
    fraction = (edges - index).reshape((-1,) + (1,) * (src.ndim - 1))
    prefix = np.concatenate(
        (np.zeros((1, *src.shape[1:])), np.cumsum(src, axis=0, dtype=np.float64))
    )
    samples = prefix[index] + fraction * src[np.minimum(index, n - 1)]
    width = np.diff(edges).reshape((-1,) + (1,) * (src.ndim - 1))
    return np.moveaxis(np.diff(samples, axis=0) / width, 0, axis)


def independent_area(rgb, xcuts, ycuts, x, y):
    x0, x1 = xcuts[x : x + 2]
    y0, y1 = ycuts[y : y + 2]
    cols = np.arange(int(np.floor(x0)), int(np.ceil(x1)))
    rows = np.arange(int(np.floor(y0)), int(np.ceil(y1)))
    w = np.minimum(x1, cols + 1) - np.maximum(x0, cols)
    h = np.minimum(y1, rows + 1) - np.maximum(y0, rows)
    return np.einsum("i,j,ijc->c", h, w, rgb[np.ix_(rows, cols)]) / (h.sum() * w.sum())


def ten_micrometre_grid(rgb, geometry, expected_xy):
    mpp = np.asarray(geometry["native_mpp_xy"], dtype=float)
    scale = geometry["hires_iso_scale"]
    overview_mpp = mpp / scale
    source_xy = np.asarray(geometry["shape_xy"], dtype=np.int64)
    overview_xy = np.asarray(rgb.shape[:2][::-1], dtype=np.int64)
    extent = np.minimum(source_xy * mpp, overview_xy * overview_mpp)
    width, height = np.floor(extent / 10).astype(np.int64)
    if [width, height] != expected_xy or overview_xy.tolist() != geometry["hires_xy"]:
        raise ValueError("Author overview support or exact 10µm dimensions differ")
    xcuts, ycuts = tuple(
        np.arange(n + 1) * 10.0 / mp
        for n, mp in zip((width, height), overview_mpp, strict=True)
    )
    area = moving_area(moving_area(rgb, xcuts, 1), ycuts, 0)
    probes = {
        (0, 0),
        (1, 1),
        (int(width // 2), int(height // 2)),
        (int(width - 1), int(height - 1)),
        (int(width * 3 // 7), int(height * 4 // 7)),
        (int(width - 2), 0),
    }
    error = max(
        float(np.max(np.abs(area[y, x] - independent_area(rgb, xcuts, ycuts, x, y))))
        for x, y in probes
    )
    if error > 1e-8 or not np.isfinite(area).all():
        raise ValueError("Independent weighted source overlaps disagree")
    return np.rint(area).astype(np.uint8), mpp, extent.tolist(), error


def paired_states(a, b):
    states = np.bincount(a.astype(np.uint8) * 2 + b, minlength=4)
    independent = [
        np.count_nonzero(a == 0) - np.count_nonzero((a == 0) & b),
        np.count_nonzero((a == 0) & b),
        np.count_nonzero(a & (b == 0)),
        np.count_nonzero(a & b),
    ]
    if not np.array_equal(states, independent) or int(states.sum()) != len(a):
        raise ValueError("Independent paired tissue counts disagree")
    return map(int, states)


def paired(reference, valid, dbl, otsu):
    denominator = int(reference.sum())
    selected = valid & reference
    a, b = dbl[selected], otsu[selected]
    neither, only_otsu, only_double, both = paired_states(a, b)
    return {
        "total_in_tissue_reference_centers": denominator,
        "evaluated": len(a),
        "excluded_outside_full_cells": denominator - len(a),
        "double_pass_retained": only_double + both,
        "saturation_otsu_retained": only_otsu + both,
        "both_retained": both,
        "neither_retained": neither,
        "double_pass_only": only_double,
        "saturation_otsu_only": only_otsu,
        "double_pass_fraction": (only_double + both) / len(a) if len(a) else None,
        "otsu_fraction": (only_otsu + both) / len(a) if len(a) else None,
        "double_minus_otsu": (only_double - only_otsu) / len(a) if len(a) else None,
    }


def area_context(dbl, otsu):
    neither, only_otsu, only_double, both = paired_states(
        (dbl > 0).ravel(), (otsu > 0).ravel()
    )
    union = only_otsu + only_double + both
    return {
        "valid_area_cells": dbl.size,
        "both_foreground_cells": both,
        "neither_foreground_cells": neither,
        "double_pass_only_cells": only_double,
        "saturation_otsu_only_cells": only_otsu,
        "union_foreground_cells": union,
        "double_pass_foreground_fraction": (only_double + both) / dbl.size,
        "saturation_otsu_foreground_fraction": (only_otsu + both) / dbl.size,
        "fraction_of_valid_area_both_foreground": both / dbl.size,
        "foreground_intersection_over_union": both / union if union else None,
    }


def score(grid, bins, mpp, detector, seed, classes):
    cv2.setRNGSeed(seed)
    dbl = detector().detect_tissue(grid)
    s = cv2.cvtColor(grid, cv2.COLOR_RGB2HSV)[:, :, 1]
    threshold, otsu = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if any(
        mask.shape != grid.shape[:2] or not np.isin(mask, [0, 255]).all()
        for mask in (dbl, otsu)
    ):
        raise ValueError(
            "The authored output or comparator is not an aligned binary raster"
        )
    if not np.array_equal(otsu > 0, s > threshold):
        raise ValueError("Saturation comparator's published local rule changed")
    centers = bins[XY].to_numpy(dtype=np.float64) + 0.5
    output = np.floor(centers * mpp / 10).astype(np.int64)
    width, height = grid.shape[:2][::-1]
    alternate = np.column_stack(
        [
            np.searchsorted(np.arange(n + 1) * 10.0 / mp, centers[:, i], side="right")
            - 1
            for i, (n, mp) in enumerate(zip((width, height), mpp, strict=True))
        ]
    )
    if not np.isfinite(centers).all() or not np.array_equal(
        np.clip(output, [-1, -1], [width, height]), alternate
    ):
        raise ValueError("Independent half-open barcode center mapping disagrees")
    valid = (output >= 0).all(axis=1) & (output < [width, height]).all(axis=1)
    x, y = output[valid].T
    aa, bb = [np.zeros(len(bins), dtype=bool) for _ in range(2)]
    aa[valid], bb[valid] = dbl[y, x] > 0, otsu[y, x] > 0
    classes_ = {name: bins[ANNOTATION].eq(name).to_numpy() for name in classes}
    classes_["all_named"] = bins[ANNOTATION].notna().to_numpy()
    return {
        "input_sha256": sha256(grid.tobytes()).hexdigest(),
        "threshold_hsv_s": threshold,
        "double_pass_mask_sha256": sha256(dbl.tobytes()).hexdigest(),
        "saturation_otsu_mask_sha256": sha256(otsu.tobytes()).hexdigest(),
        "num_missing_expert_label_in_positive_capture": int(
            bins[ANNOTATION].isna().sum()
        ),
        "num_in_tissue_positions_joined": len(bins),
        "num_in_tissue_positions_excluded_outside_full_cells": int((~valid).sum()),
        "class_tissue_retention": {
            name: paired(mask, valid, aa, bb) for name, mask in classes_.items()
        },
        "posthoc_delivered_grid_area_context": area_context(dbl, otsu),
    }


def run(args):
    lock = json.loads(sealed(args.lock, LOCK_SHA))
    amendment = json.loads(sealed(args.readout, READOUT_SHA))
    if amendment["source_analysis_lock_sha256"] != LOCK_SHA:
        raise ValueError("Area amendment does not match the prelocked analysis")
    verify_morphology_boundary()
    pins = lock["source_sha256"]
    src = args.e77
    metadata = json.loads(
        sealed(src / "hd-metadata-receipt.json", pins["e77_metadata"])
    )
    geometry_native = json.loads(
        sealed(src / "hd-native-geometry.json", pins["e77_native_geometry"])
    )
    e77 = json.loads(
        sealed(src / "hd-join-preflight" / "viability.json", pins["e77_viability"])
    )["donors"]
    geometry = json.loads(
        sealed(args.e175 / "cache_geometry.private.json", pins["e175_geometry"])
    )
    route = json.loads(
        sealed(args.e175 / "reader-routing.private.json", pins["e175_routing"])
    )
    authored = decode_author_seam(
        sealed(
            args.source / "combined_detector_algorithm.py", pins["double_pass_source"]
        )
    )
    sealed(args.source / "get_thumbnail.py", pins["double_pass_thumbnail_source"])
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    methods = lock["method"]
    actual = {}
    for name in DONORS:
        g = geometry[name]
        native = geometry_native[name + ".ome.tif"]
        e77geom = e77[name]["geometry"]
        files = {item["kind"]: item for item in metadata if item["case"] == name}
        mapped = next(
            item for item in route["display_routing"] if item["donor"] == name
        )
        info = mapped["display"]
        if (
            native["shape"][:2][::-1] != g["shape_xy"]
            or e77geom["native_width_height_px"] != g["shape_xy"]
            or info["width_height_px"] != g["hires_xy"]
            or info["mpp_xy"] != g["hires_mpp_xy"]
            or e77geom["space_ranger_hires_scalef"] != g["hires_iso_scale"]
            or e77geom["source_native_mpp_xy"] != g["native_mpp_xy"]
        ):
            raise ValueError("E77, E175 and exact display coordinate receipts disagree")
        rgb_bytes = sealed(
            Path(mapped["directory"]) / info["image"], info["png_sha256"]
        )
        with Image.open(io.BytesIO(rgb_bytes)) as f:
            if f.mode != "RGB" or f.format != "PNG" or list(f.size) != g["hires_xy"]:
                raise ValueError("The cached author RGB overview changed on decode")
            rgb = np.asarray(f)
        if sha256(rgb.tobytes()).hexdigest() != info["decoded_rgb_sha256"]:
            raise ValueError("The native overview RGB digest differs")
        bins = author_bins(files, g, e77geom)
        grid, mpp, extent, error = ten_micrometre_grid(
            rgb, g, methods["shape_xy"][name]
        )
        actual[name] = score(
            grid, bins, mpp, authored, methods["cv2_seed"], methods["classes"]
        ) | {
            "delivered_shared_extent_um": extent,
            "model_grid_shape_xy": methods["shape_xy"][name],
            "independent_exact_area_probes_max_intensity_error_before_rounding": error,
        }
    aggregate = {
        "experiment": "E192",
        "analysis_lock_sha256": LOCK_SHA,
        "readout_amendment_sha256": READOUT_SHA,
        "strict_morphology_default_synthetic_fixture_passed": True,
        "runtime_versions": {
            "cv2": cv2.__version__,
            "skimage_installed_legacy_min_size_reproduced_via_scipy": skimage.__version__,
            "scipy": scipy.__version__,
            "numpy": np.__version__,
        },
        "donors": actual,
        "equal_donor_point_means": {},
    }
    for name in [*methods["classes"], "all_named"]:
        donors = [row["class_tissue_retention"][name] for row in actual.values()]
        present = [row for row in donors if row["evaluated"]]
        aggregate["equal_donor_point_means"][name] = {
            "number_of_donors": len(present),
            **{
                metric: float(np.mean([row[metric] for row in present]))
                if present
                else None
                for metric in (
                    "double_pass_fraction",
                    "otsu_fraction",
                    "double_minus_otsu",
                )
            },
        }
    if (
        args.output.exists()
        or args.output.is_symlink()
        or args.output.parent.stat().st_mode & 0o077
    ):
        raise ValueError("Expected a new owner-only result destination")
    with TemporaryDirectory(prefix=".e192-", dir=args.output.parent) as temp:
        dest = Path(temp) / "aggregate.json"
        dest.write_text(
            json.dumps(aggregate, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        dest.rename(args.output)
    print(sha256(args.output.read_bytes()).hexdigest())


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "readout", "e77", "e175", "source", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
