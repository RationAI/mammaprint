"""Build outcome-blind E515 measurements from a sealed private artifact inventory."""

import argparse
import json
import os
import sys
from contextlib import contextmanager
from dataclasses import astuple
from importlib.metadata import distribution
from math import floor, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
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
from scripts.ml.e180_tissue_membership_contract import native_keys
from scripts.ml.prepare_e515_control_panel import (
    PANEL_RULE,
    original_training_rows,
    panel_document,
)
from scripts.ml.recount_fcos_tissue import recount


TIFF_LOSSLESS = {1, 5, 8, 32773, 32946, 50000}
TISSUE_RUN = "1d67612f123e46f6a3c6183257106512"
CM5_RUN = "70b1c915966d43e3b5be46668075bd93"
ORIGINAL_L2_TILER = "698ec2dcda3a4b7aa57b250dbbbfaec0"
L2_TILING = "mou_2_224_cancer_mask"
L2_ARTIFACT_BYTES = {"slides": 171_598, "tiles": 67_490_364}
RATIOPATH_COMMIT = "8eb007e86388767193e73e89a0743f60254af9ec"
L2_SLIDE_COLUMNS = (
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
)
HEATMAP_MAX_CELL = 32
NATIVE_EDGE_WINDOW = 64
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


def l2_sources(root, assets, controls):
    if set(assets) != set(L2_ARTIFACT_BYTES) or any(
        assets[role]["run_id"] != ORIGINAL_L2_TILER
        or assets[role]["artifact"] != f"{L2_TILING}/{role}.parquet"
        or assets[role]["bytes"] != size
        for role, size in L2_ARTIFACT_BYTES.items()
    ):
        raise ValueError("Expected the pinned original L2 production tiler tables")
    sources = {role: local_asset(root, item) for role, item in assets.items()}
    expected_paths = sorted(row["wsi_source"] for row in controls)
    geometry = pq.read_table(
        sources["slides"],
        columns=list(L2_SLIDE_COLUMNS),
        filters=[("path", "in", expected_paths)],
    ).to_pylist()
    if sorted(row["path"] for row in geometry) != expected_paths or len(
        {row["id"] for row in geometry}
    ) != len(controls):
        raise ValueError(
            "Original L2 geometry must uniquely match the sealed control slides"
        )
    tiles = pq.read_table(
        sources["tiles"],
        columns=["slide_id", "x", "y", "tissue_overlap"],
        filters=[("slide_id", "in", [row["id"] for row in geometry])],
    )
    ids, x, y, fractions = (tiles[name].to_numpy() for name in tiles.column_names)
    result = {}
    for row in geometry:
        selected = ids == row["id"]
        xy = np.column_stack((x[selected], y[selected]))
        fraction = fractions[selected].astype(float)
        keys = native_keys(xy)
        if (
            not len(xy)
            or len(np.unique(keys)) != len(xy)
            or not np.isfinite(fraction).all()
            or np.any((fraction <= 0.25) | (fraction > 1))
        ):
            raise ValueError(
                "Invalid original retained L2 coordinates or tissue overlaps"
            )
        order = np.argsort(keys)
        result[row["path"]] = row, xy[order], fraction[order]
    return result


def historical_l2_overlap(path, xy, pitch):
    from ratiopath.tiling import tile_overlay_overlap
    from shapely.geometry import box

    installed = distribution("ratiopath").read_text("direct_url.json")
    if (
        not installed
        or json.loads(installed)["vcs_info"]["commit_id"] != RATIOPATH_COMMIT
    ):
        raise ValueError("Expected the exact production RationAI overlap reader")
    overlay = tile_overlay_overlap._original_fn
    roi = box(56, 56, 168, 168)
    fractions = []
    for start in range(0, len(xy), 128):
        batch = xy[start : start + 128]
        result = overlay(
            roi,
            pa.repeat(str(path), len(batch)),
            pa.array(batch[:, 0]),
            pa.array(batch[:, 1]),
            pa.repeat(pitch[0], len(batch)),
            pa.repeat(pitch[1], len(batch)),
        ).to_pylist()
        fractions.extend(retained_tissue_fractions(result))
    return np.asarray(fractions)


def retained_tissue_fractions(histograms):
    if any(not histogram for histogram in histograms):
        raise ValueError("An archived retained tile has no readable tissue overlap")
    return 1.0 - np.array(
        [float(histogram.get("0", 0.0) or 0.0) for histogram in histograms]
    )


def native_edge_windows(shape):
    height, width = shape
    size = NATIVE_EDGE_WINDOW
    if min(height, width) <= size:
        raise ValueError(
            "The mask canvas is too small for distinct native edge windows"
        )
    return {
        "right": [width - size, (height - size) // 2, size, size],
        "bottom": [(width - size) // 2, height - size, size, size],
    }


def verify_archived_l2(wsi, tissue_file, l2):
    geometry, xy, fractions = l2
    pitch = geometry["mpp_x"], geometry["mpp_y"]
    factor = geometry["downsample"]
    if (
        tuple(
            geometry[key]
            for key in (
                "level",
                "tile_extent_x",
                "tile_extent_y",
                "stride_x",
                "stride_y",
            )
        )
        != (2, 224, 224, 112, 112)
        or not isfinite(factor)
        or factor <= 0
        or not np.allclose(
            pitch, (factor * wsi.mpp_x, factor * wsi.mpp_y), rtol=1e-8, atol=0
        )
        or abs(wsi.width / factor - geometry["extent_x"]) >= 1
        or abs(wsi.height / factor - geometry["extent_y"]) >= 1
    ):
        raise ValueError("Archived L2 control geometry disagrees with the original WSI")
    replay = historical_l2_overlap(tissue_file, xy, pitch)
    if not np.array_equal(replay, fractions):
        raise ValueError("Archived L2 tissue overlaps did not reproduce exactly")


def verify_control(root, row, control, l2):
    if control["source_member_sha256"] != source_member_sha256(row):
        raise ValueError(
            "Qualification evidence names different source bytes or geometry"
        )
    wsi = _Frame(*row["wsi_dimensions"], *row["wsi_pitch"])
    tissue_file = local_asset(root, row["artifacts"]["tissue"])
    verify_archived_l2(wsi, tissue_file, l2)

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
    review = json.loads(local_asset(root, landmark["blinded_review"]).read_bytes())
    if (
        review["scope"] != "native_he_then_masks_no_outcomes"
        or review["source_member_sha256"] != control["source_member_sha256"]
        or review["rgb_sha256"] != landmark["rgb"]["sha256"]
        or review["l0_roi"] != landmark["l0_roi"]
    ):
        raise ValueError(
            "Expected the sealed blinded review of the original landmark crop"
        )

    with native_tissue(tissue_file, wsi) as (tissue, pitch):
        points = review["foreground_and_background_l0"]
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
            if not (0 <= tx < tissue.shape[1] and 0 <= ty < tissue.shape[0]):
                raise ValueError(
                    "A reviewed landmark is outside the native tissue canvas"
                )
            if bool(tissue[ty, tx]) != expected:
                raise ValueError("The reviewed tissue landmarks do not align")

        windows = control["first_ifd"]
        if set(windows) != {"interior", "right", "bottom"}:
            raise ValueError(
                "Require independent lossless interior, right and bottom first-IFD samples"
            )
        edge_rois = native_edge_windows(tissue.shape)
        for region, evidence in windows.items():
            roi = evidence["native_roi"]
            x, y, x1, y1 = bounds(roi, tissue.shape)
            if region in edge_rois and roi != edge_rois[region]:
                raise ValueError(
                    "Expected the two distinct preregistered native edge windows"
                )
            if region == "interior" and not (
                0 < x < x1 < tissue.shape[1] and 0 < y < y1 < tissue.shape[0]
            ):
                raise ValueError("Expected a fully interior first-IFD window")
            expected = np.load(
                local_asset(root, evidence["samples"]), allow_pickle=False
            )
            if expected.dtype not in (
                np.dtype("uint8"),
                np.dtype("bool"),
            ) or not np.array_equal(tissue[y:y1, x:x1], expected):
                raise ValueError(
                    "The native first-IFD window differs from the independent samples"
                )

        overlap = control["overlap"]
        if overlap["source"] != "independent_lossless_native_tissue":
            raise ValueError("Expected an independent first-IFD tissue-overlap witness")
        witness = json.loads(local_asset(root, overlap["scores"]).read_bytes())
        if witness["source_member_sha256"] != control["source_member_sha256"]:
            raise ValueError("Overlap witness does not bind the same original source")
        scores = witness["windows"]
        fractions = {item["foreground_fraction"] for item in scores}
        if len(fractions) < 2 or not all(0 <= fraction <= 1 for fraction in fractions):
            raise ValueError(
                "The overlap witness must include nonconstant tissue geometry"
            )
        for item in scores:
            x, y, x1, y1 = bounds(item["native_roi"], tissue.shape)
            pixels = tissue[y:y1, x:x1]
            independent = np.load(
                local_asset(root, item["samples"]), allow_pickle=False
            )
            if not np.array_equal(pixels, independent):
                raise ValueError(
                    "Independent native overlap samples differ from the original raster"
                )
            if (
                abs(
                    np.count_nonzero(pixels) / pixels.size - item["foreground_fraction"]
                )
                > 2e-15
            ):
                raise ValueError(
                    "The exact tissue raster does not reproduce the checked overlaps"
                )


def verify_qualification(
    root, qualification, rows, inventory_sha256, panel, panel_sha256
):
    if (
        qualification["experiment"] != "E515"
        or qualification["inventory_sha256"] != inventory_sha256
        or qualification["source_lock_sha256"] != binding.LOCK_SHA
        or qualification["control_panel_sha256"] != panel_sha256
    ):
        raise ValueError(
            "Qualification does not bind the exact inventory and control selection"
        )
    controls = qualification["controls"]
    ordinals = [control["training_ordinal"] for control in controls]
    if (
        len(ordinals) != 6
        or any(type(i) is not int for i in ordinals)
        or ordinals != [row["training_ordinal"] for row in panel["controls"]]
    ):
        raise ValueError(
            "Expected the six original outcome-blind mixed-format controls"
        )
    l2 = l2_sources(root, qualification["production_l2"], panel["controls"])
    for control in controls:
        row = rows[control["training_ordinal"]]
        verify_control(root, row, control, l2[row["wsi_source"]])
    return sum(len(xy) for _, xy, _ in l2.values())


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
    original_rows = original_training_rows(
        args.e492_roster, args.fcos_selection, source_lock
    )
    panel = json.loads(
        sealed(args.control_panel, args.control_panel_sha256).read_bytes()
    )
    if panel != panel_document(original_rows, source_lock):
        raise ValueError(
            "The sealed panel does not reproduce the preregistered training selection"
        )
    inventory = json.loads(sealed(args.inventory, args.inventory_sha256).read_bytes())
    rows = inventory["training_rows"]
    ids = np.asarray([row["id"] for row in rows])
    if (
        inventory["experiment"] != "E515"
        or inventory["scope"] != "original_training_without_outcomes"
        or inventory["source_lock_sha256"] != binding.LOCK_SHA
        or canonical_sha(ids.tolist()) != source_lock["canonical_training_order_sha256"]
        or [row["wsi_source"] for row in rows]
        != [row["wsi_source"] for row in original_rows]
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
    root = args.sources.resolve(strict=True)
    archived_tiles = verify_qualification(
        root,
        qualification,
        rows,
        args.inventory_sha256,
        panel,
        args.control_panel_sha256,
    )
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
            "control_panel_sha256": args.control_panel_sha256,
            "control_panel_rule": PANEL_RULE,
            "registration_qualification_sha256": args.qualification_sha256,
            "qualified_controls": len(panel["controls"]),
            "verified_original_l2_tissue_overlaps": archived_tiles,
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
        "e492-roster",
        "fcos-selection",
        "inventory",
        "sources",
        "qualification",
        "control-panel",
        "output",
    ):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--control-panel-sha256", required=True)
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
