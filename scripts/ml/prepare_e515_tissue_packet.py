"""Build outcome-blind E515 measurements from a sealed private artifact inventory."""

import argparse
import json
import os
import sys
from contextlib import contextmanager
from dataclasses import astuple
from math import floor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
import tifffile
import zarr

from ml.explainability.dataset_mask_assets import (
    _Frame,
    _require_registration,
    _tiff_frame,
)
from scripts.ml import assemble_e492_train_inputs as binding
from scripts.ml.e147_cluster_feature_contract import canonical_sha, sealed
from scripts.ml.e180_tissue_membership_contract import coordinate_digest, native_keys
from scripts.ml.recount_fcos_tissue import recount


TIFF_LOSSLESS = {1, 5, 8, 32773, 32946, 50000}
TISSUE_RUN = "1d67612f123e46f6a3c6183257106512"
CM5_RUN = "70b1c915966d43e3b5be46668075bd93"
ORIGINAL_L2_TILER = "698ec2dcda3a4b7aa57b250dbbbfaec0"
E486_SELECTION_SHA256 = (
    "fddd8e3062a92f7027fed6ea2b5b1d54726305c556e2d294935c9b820f84fa4b"
)
HEATMAP_MAX_CELL = 32
ROLES = ("fields", "detections", "cm5", "tissue")
MEASUREMENTS = ("original_count", "original_area", "tissue_count", "tissue_area")


class Grayscale:
    def __init__(self, array):
        self.array = array
        self.shape = array.shape[:2]
        self.ndim = 2

    def __getitem__(self, key):
        pixels = self.array[key]
        if self.array.ndim == 2:
            return pixels
        mono = pixels[..., 0]
        if not (
            np.array_equal(mono, pixels[..., 1])
            and np.array_equal(mono, pixels[..., 2])
        ):
            raise ValueError("Tissue mask channels differ in a measured field")
        return mono


@contextmanager
def native_tissue(path, wsi):
    with tifffile.TiffFile(path) as image:
        tissue = _tiff_frame(image, mask=True)
        page = image.pages[0]
        if (
            tissue is None
            or page.compression not in TIFF_LOSSLESS
            or page.dtype not in (np.dtype("uint8"), np.dtype("bool"))
            or (page.axes != "YX" and (page.axes != "YXS" or page.shape[-1] != 3))
            or not page.is_tiled
        ):
            raise ValueError("Unexpected native tissue raster encoding")
        _require_registration(tissue, wsi)
        store = page.aszarr()
        try:
            native = zarr.open_array(store, mode="r")
            yield Grayscale(native), (tissue.mpp_x, tissue.mpp_y)
        finally:
            store.close()


def original_cm5(path, wsi):
    from ratiopath.openslide import OpenSlide

    with OpenSlide(str(path)) as slide:
        level = 0
        for index, (width, _) in enumerate(slide.level_dimensions):
            if wsi.width / width <= HEATMAP_MAX_CELL:
                level = index
        dimensions = slide.level_dimensions[level]
        pixels = np.asarray(slide.read_region((0, 0), level, dimensions))
    return np.ascontiguousarray(pixels[..., 0])


def local_asset(root, item):
    path = (root / item["file"]).resolve(strict=True)
    if not path.is_relative_to(root) or path.stat().st_size != item["bytes"]:
        raise ValueError("A source file differs from its sealed inventory")
    return sealed(path, item["sha256"])


def bounds(roi, shape):
    x, y, width, height = roi
    if (
        any(type(value) is not int for value in roi)
        or min(width, height) <= 0
        or not (0 <= x < x + width <= shape[1] and 0 <= y < y + height <= shape[0])
    ):
        raise ValueError("A qualification window is outside the actual native raster")
    return x, y, x + width, y + height


def source_member_sha256(row):
    return binding.digest_bytes(
        json.dumps(
            row, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    )


def verify_control(root, row, control, e486_member):
    if control["source_member_sha256"] != source_member_sha256(row):
        raise ValueError(
            "Qualification evidence names different source bytes or geometry"
        )
    wsi = _Frame(*row["wsi_dimensions"], *row["wsi_pitch"])
    tissue_file = local_asset(root, row["artifacts"]["tissue"])

    landmark = control["landmark"]
    x0, y0, x1, y1 = bounds(landmark["l0_roi"], (wsi.height, wsi.width))
    if landmark["wsi_source"] != row["wsi_source"]:
        raise ValueError("The reviewed H&E crop source does not match the WSI")
    rgb = np.load(local_asset(root, landmark["rgb"]), allow_pickle=False)
    if (
        rgb.shape != (y1 - y0, x1 - x0, 3)
        or rgb.dtype != np.uint8
        or not np.any(rgb != rgb[0, 0])
    ):
        raise ValueError("Landmark evidence lacks a nonconstant native H&E crop")

    with native_tissue(tissue_file, wsi) as (tissue, pitch):
        points = landmark["foreground_and_background_l0"]
        if (
            len(points) != 2
            or points[0] == points[1]
            or any(not (x0 <= x < x1 and y0 <= y < y1) for x, y in points)
        ):
            raise ValueError(
                "Require one independent foreground and background landmark"
            )
        for expected, (x, y) in zip((True, False), points, strict=True):
            tx, ty = floor(x * wsi.mpp_x / pitch[0]), floor(y * wsi.mpp_y / pitch[1])
            if bool(tissue[ty, tx]) != expected:
                raise ValueError("The reviewed tissue landmarks do not align")

        edges = control["near_boundary"]
        if set(edges) != {"right", "bottom"}:
            raise ValueError(
                "Require independent lossless right and bottom edge samples"
            )
        for axis, evidence in edges.items():
            x, y, x1, y1 = bounds(evidence["native_roi"], tissue.shape)
            touches_edge = (
                x1 == tissue.shape[1] if axis == "right" else y1 == tissue.shape[0]
            )
            expected = np.load(
                local_asset(root, evidence["samples"]), allow_pickle=False
            )
            if (
                not touches_edge
                or expected.dtype not in (np.dtype("uint8"), np.dtype("bool"))
                or not np.array_equal(tissue[y:y1, x:x1], expected)
            ):
                raise ValueError(
                    "The checked native raster edge differs from the independent samples"
                )

        overlap = control["overlap"]
        if overlap["source"] not in (
            ORIGINAL_L2_TILER,
            "independent_lossless_native_tissue",
        ):
            raise ValueError(
                "Expected an archived or independent native tissue-overlap witness"
            )
        witness = json.loads(local_asset(root, overlap["scores"]).read_bytes())
        if witness["source_member_sha256"] != control["source_member_sha256"]:
            raise ValueError("Overlap witness does not bind the same original source")
        scores = witness["windows"]
        fractions = {item["foreground_fraction"] for item in scores}
        if len(fractions) < 2 or not all(0 <= fraction <= 1 for fraction in fractions):
            raise ValueError(
                "The overlap witness must include nonconstant tissue geometry"
            )
        archived = overlap["source"] == ORIGINAL_L2_TILER
        if archived:
            e486 = e486_member["stored_overlap_witness"]
            l2_coordinates = np.array([item["l2_xy"] for item in scores])
            l2_pitch = e486_member["geometry_evidence"]["archived_l2_pitch_um_xy"]
            ratio = (np.array(l2_pitch) / pitch).astype(np.float32)
            starts = np.maximum(
                0, np.rint((l2_coordinates + 56).astype(np.float32) * ratio)
            )
            width, height = np.rint(np.float32(112) * ratio).astype(int).tolist()
            archived_rois = [
                [*start, width, height] for start in starts.astype(int).tolist()
            ]
            if (
                len(scores) != e486["original_retained_coordinate_rows"]
                or coordinate_digest(native_keys(l2_coordinates))
                != e486["exact_original_coordinate_digest"]
                or binding.array_digest(
                    np.array(
                        [item["foreground_fraction"] for item in scores], dtype="<f8"
                    )
                )
                != e486["original_ordered_stored_tissue_positive_float64_sha256"]
                or archived_rois != [item["native_roi"] for item in scores]
            ):
                raise ValueError(
                    "Archived overlaps or projected windows differ from the E486 proof"
                )
        for item in scores:
            x, y, x1, y1 = bounds(item["native_roi"], tissue.shape)
            pixels = tissue[y:y1, x:x1]
            if not archived:
                independent = np.load(
                    local_asset(root, item["samples"]), allow_pickle=False
                )
                if not np.array_equal(pixels, independent):
                    raise ValueError(
                        "Independent native overlap samples differ from the original raster"
                    )
            measured = np.count_nonzero(pixels) / pixels.size
            if abs(measured - item["foreground_fraction"]) > 2e-15:
                raise ValueError(
                    "The exact tissue raster does not reproduce the checked overlaps"
                )


def verify_qualification(root, qualification, rows, inventory_sha256, e486):
    if (
        qualification["experiment"] != "E515"
        or qualification["inventory_sha256"] != inventory_sha256
        or qualification["source_lock_sha256"] != binding.LOCK_SHA
        or qualification["e486_selection_sha256"] != E486_SELECTION_SHA256
    ):
        raise ValueError(
            "Qualification does not bind the exact inventory and control selection"
        )
    controls = qualification["controls"]
    ordinals = {control["training_ordinal"] for control in controls}
    original_controls = {
        "/mnt/" + member["original_production_raster_locators"]["wsi"]: member
        for member in e486["members"]
    }
    if (
        len(controls) != 6
        or len(ordinals) != 6
        or e486["experiment"] != "E486"
        or any(type(i) is not int or not 0 <= i < len(rows) for i in ordinals)
        or set(original_controls) != {rows[i]["wsi_source"] for i in ordinals}
    ):
        raise ValueError(
            "Expected the six original outcome-blind mixed-format controls"
        )
    for control in controls:
        row = rows[control["training_ordinal"]]
        verify_control(root, row, control, original_controls[row["wsi_source"]])


def read_member(root, row, shard):
    slide = row["id"]
    if not slide or Path(slide).name != slide or row["format"] not in {"mrxs", "tiff"}:
        raise ValueError(
            "Expected an exact original training slide identifier and format"
        )
    wsi_source = Path(row["wsi_source"])
    if (
        wsi_source.stem != slide
        or wsi_source.suffix.casefold() != f".{row['format']}"
        or wsi_source.parent != binding.FORMAT_ROOTS[wsi_source.suffix.casefold()]
    ):
        raise ValueError("Expected the bound original WSI path")
    artifacts = row["artifacts"]
    expected = {
        "fields": (shard["run_id"], f"slides/{slide}/fields.parquet"),
        "detections": (shard["run_id"], f"slides/{slide}/detections.parquet"),
        "cm5": (CM5_RUN, f"heatmaps/{slide}.tiff"),
        "tissue": (TISSUE_RUN, f"tissue_masks/{slide}.tiff"),
    }
    if set(artifacts) != set(ROLES) or any(
        (artifacts[role]["run_id"], artifacts[role]["artifact"]) != expected[role]
        for role in ROLES
    ):
        raise ValueError("Source locators differ from the frozen original artifacts")
    files = {role: local_asset(root, artifacts[role]) for role in ROLES}
    wsi = _Frame(*row["wsi_dimensions"], *row["wsi_pitch"])
    if min(wsi.width, wsi.height) < 1024 or not 0.20 <= wsi.mpp_x <= 0.30:
        raise ValueError(
            "The sealed WSI geometry is outside the original detector scope"
        )
    fields = pq.read_table(files["fields"]).to_pylist()
    detections = pq.read_table(files["detections"]).to_pylist()
    cancer = original_cm5(files["cm5"], wsi)
    with native_tissue(files["tissue"], wsi) as (tissue, tissue_pitch):
        return recount(
            fields,
            detections,
            cancer,
            tissue,
            wsi_dimensions=(wsi.width, wsi.height),
            wsi_pitch=(wsi.mpp_x, wsi.mpp_y),
            tissue_pitch=tissue_pitch,
        )


def run(args):
    source_lock = binding.load_lock(args.e492_source_lock)
    inventory = json.loads(sealed(args.inventory, args.inventory_sha256).read_bytes())
    rows = inventory["training_rows"]
    ids = np.asarray([row["id"] for row in rows])
    if (
        inventory["experiment"] != "E515"
        or inventory["scope"] != "original_training_without_outcomes"
        or inventory["source_lock_sha256"] != binding.LOCK_SHA
        or canonical_sha(ids.tolist()) != source_lock["canonical_training_order_sha256"]
    ):
        raise ValueError("Input inventory differs from the E492 training-only lock")
    formats = np.asarray([row["format"] for row in rows], dtype="<U4")
    years = np.asarray([int(row["year"]) for row in rows], dtype="<i8")
    if (
        binding.array_digest(formats) != source_lock["format_array_sha256"]
        or binding.array_digest(years) != source_lock["accession_year_array_sha256"]
    ):
        raise ValueError("Inventory format and year values differ from E492")
    qualification = json.loads(
        sealed(args.qualification, args.qualification_sha256).read_bytes()
    )
    e486 = json.loads(
        sealed(args.control_selection, E486_SELECTION_SHA256).read_bytes()
    )
    root = args.sources.resolve(strict=True)
    verify_qualification(root, qualification, rows, args.inventory_sha256, e486)
    measurements = []
    for ordinal, row in enumerate(rows):
        try:
            quantities = read_member(
                root, row, source_lock["detector_shards"][ordinal % 32]
            )
        except Exception as error:
            raise ValueError(
                f"Source qualification failed at training row {ordinal}"
            ) from error
        measurements.append(astuple(quantities))
    columns = list(zip(*measurements, strict=True))
    (
        original_count,
        original_area,
        tissue_count,
        tissue_area,
        physical_area,
        physical_tissue_area,
    ) = (
        np.asarray(column, dtype=kind)
        for column, kind in zip(
            columns, ("<i8", "<f8", "<i8", "<f8", "<f8", "<f8"), strict=True
        )
    )
    baseline = np.empty(len(ids), dtype=binding.DETECTOR_DTYPE)
    baseline["count"], baseline["sample_area"] = original_count, original_area
    baseline["density"] = original_count / original_area
    if (
        binding.array_digest(baseline)
        != source_lock["detector_training_numeric_witness_sha256"]
    ):
        raise ValueError("The full original detector count and area witness changed")
    for shard in source_lock["detector_shards"]:
        if (
            binding.array_digest(baseline[shard["shard"] :: 32])
            != shard["numeric_witness_sha256"]
        ):
            raise ValueError(
                f"The original detector values did not reproduce in shard {shard['shard']}"
            )

    def quantiles(values):
        return np.quantile(values, [0, 0.01, 0.05, 0.5, 0.95, 1]).tolist()

    def summary(selected):
        return {
            "training_rows": int(np.count_nonzero(selected)),
            "original_area_mm2_quantiles": quantiles(original_area[selected]),
            "tissue_area_mm2_quantiles": quantiles(tissue_area[selected]),
            "retained_fraction_quantiles": quantiles(
                (tissue_area / original_area)[selected]
            ),
            "removed_counts": int(np.sum((original_count - tissue_count)[selected])),
            "zero_tissue_rows": int(np.count_nonzero(tissue_area[selected] == 0)),
            "physical_cancer_area_mm2_quantiles": quantiles(physical_area[selected]),
            "physical_tissue_cancer_area_mm2_quantiles": quantiles(
                physical_tissue_area[selected]
            ),
        }

    with TemporaryDirectory(prefix=".e515-features-", dir=args.output.parent) as temp:
        stage = Path(temp) / "packet"
        stage.mkdir(mode=0o700)
        packet = stage / "measurements.npz"
        np.savez(
            packet,
            ids=ids,
            **dict(
                zip(
                    MEASUREMENTS,
                    (original_count, original_area, tissue_count, tissue_area),
                    strict=True,
                )
            ),
        )
        report = {
            "experiment": "E515",
            "scope": "original_training_without_outcomes",
            "training_rows": len(ids),
            "source_lock_sha256": binding.LOCK_SHA,
            "inventory_sha256": args.inventory_sha256,
            "registration_qualification_sha256": args.qualification_sha256,
            "measurements_sha256": binding.digest_bytes(packet.read_bytes()),
            "baseline_detector_numeric_witness_sha256": binding.array_digest(baseline),
            "all": summary(np.ones(len(ids), dtype=bool)),
            "formats": {
                name: summary(formats == name) for name in sorted(set(formats))
            },
            "years": {int(year): summary(years == year) for year in sorted(set(years))},
        }
        (stage / "receipt.json").write_text(
            json.dumps(report, sort_keys=True, indent=2) + "\n"
        )
        stage.rename(args.output)
    print(
        json.dumps(
            {
                "training_rows": len(ids),
                "measurements_sha256": report["measurements_sha256"],
            }
        )
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "e492-source-lock",
        "inventory",
        "sources",
        "qualification",
        "control-selection",
        "output",
    ):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--qualification-sha256", required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("The protected output directory must be unused")
    try:
        run(args)
    except (ValueError, KeyError, OSError, TypeError) as error:
        if str(error).startswith("Source qualification failed at training row "):
            print(str(error), file=sys.stderr)
        else:
            print("Source packet validation failed", file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
