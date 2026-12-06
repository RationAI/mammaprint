"""Re-read frozen TCGA reference fields from native SVS at 0.5 µm/px."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.ml.prepare_tcga_mask_reference_fields import (
    InputError,
    SlideGeometry,
    center_slice,
    context_bounds,
    read_large_context,
    read_lock,
    save_png,
    sha256_file,
)


OUTPUT_MPP = 0.5
CONTEXTS = (1344, 2688)
FOOTPRINT = 448
DEFAULT_CASE_COUNT = 4
FIELDS_PER_CASE = 4


def original_artifact(
    folder: Path, entry: dict, expected_name: str, side: int, mode: str
) -> np.ndarray:
    if entry["path"] != expected_name or (entry["width"], entry["height"]) != (
        side,
        side,
    ):
        raise InputError("E60 artifact geometry differs from the frozen field scope")
    path = folder / expected_name
    if sha256_file(path) != entry["sha256"]:
        raise InputError("E60 artifact differs from its manifest digest")
    with Image.open(path) as image:
        if (image.mode, image.size) != (mode, (side, side)):
            raise InputError("E60 artifact has an unexpected PNG mode or shape")
        return np.asarray(image)


def roi_and_margins(side: int, footprint: int) -> tuple[list[int], list[int]]:
    roi = center_slice(side, footprint)
    return (
        [roi.start, roi.start, roi.stop, roi.stop],
        [roi.start, roi.start, side - roi.stop, side - roi.stop],
    )


def compare_registration(new: np.ndarray, original: np.ndarray) -> dict[str, int]:
    # A two-by-two mean of the unrounded 0.5 µm area averages is the 1 µm area
    # average over the same native pixels. The exported 0.5 µm uint8 values
    # can each deviate from their unrounded averages by at most 0.5. After
    # final integer rounding the two rasters may differ by at most one LSB.
    height, width = original.shape[:2]
    reconstructed = cv2.resize(new, (width, height), interpolation=cv2.INTER_AREA)
    delta = cv2.absdiff(reconstructed, original)
    max_delta = int(delta.max())
    if max_delta > 1:
        raise InputError("Native 0.5 µm RGB disagrees with E60 beyond uint8 rounding")
    return {
        "max_absolute_rgb_delta": max_delta,
        "one_lsb_rgb_components": int(np.count_nonzero(delta)),
        "total_rgb_components": int(delta.size),
    }


def prepare_field(
    folder: Path, output: Path, slide, geometry: SlideGeometry, source: dict
) -> dict:
    alias = source["alias"]
    center = tuple(source["center_um_xy"])
    context_bounds_l0 = context_bounds(
        center, CONTEXTS[-1], geometry, output_mpp=OUTPUT_MPP
    )
    tile_bounds_l0 = context_bounds(center, FOOTPRINT, geometry, output_mpp=OUTPUT_MPP)
    if (
        tuple(source["large_context_level0_bounds_xyxy"]) != context_bounds_l0
        or tuple(source["tile_level0_bounds_xyxy"]) != tile_bounds_l0
    ):
        raise InputError("Resampling would change the frozen E60 physical placement")
    large = read_large_context(
        slide,
        geometry,
        center,
        side=CONTEXTS[-1],
        output_mpp=OUTPUT_MPP,
    )
    sizes = {}
    registration = {}
    original_large = None
    for side in reversed(CONTEXTS):
        e60_side = side // 2
        e60_entry = source["size"][str(e60_side)]
        if (
            e60_entry["context_pixels"] != e60_side
            or e60_entry["roi_xyxy"] != roi_and_margins(e60_side, FOOTPRINT // 2)[0]
        ):
            raise InputError("E60 ROI or center margins are inconsistent")
        original = original_artifact(
            folder, e60_entry, f"{alias}-{e60_side}.png", e60_side, "RGB"
        )
        crop = center_slice(CONTEXTS[-1], side)
        region = large[crop, crop]
        registration[str(side)] = compare_registration(region, original)
        if original_large is None:
            original_large = original
        else:
            e60_crop = center_slice(CONTEXTS[-1] // 2, e60_side)
            if not np.array_equal(original_large[e60_crop, e60_crop], original):
                raise InputError(
                    "E60 context RGB is inconsistent across the paired sizes"
                )
        roi, margins = roi_and_margins(side, FOOTPRINT)
        sizes[str(side)] = {
            **save_png(output, f"{alias}-{side}.png", region),
            "context_pixels": side,
            "physical_size_um": side * OUTPUT_MPP,
            "roi_xyxy": roi,
            "margin_pixels_xyxy": margins,
        }
    original_tile = original_artifact(
        folder, source["tile"], f"{alias}-tile.png", FOOTPRINT // 2, "RGB"
    )
    assert original_large is not None
    e60_crop = center_slice(CONTEXTS[-1] // 2, FOOTPRINT // 2)
    if not np.array_equal(original_large[e60_crop, e60_crop], original_tile):
        raise InputError("E60 tile RGB is inconsistent with its paired contexts")
    tile_crop = center_slice(CONTEXTS[-1], FOOTPRINT)
    tile = large[tile_crop, tile_crop]
    registration["tile"] = compare_registration(tile, original_tile)
    labels = original_artifact(
        folder, source["labels"], f"{alias}-labels.png", FOOTPRINT // 2, "L"
    )
    if not np.isin(labels, (0, 1, 2)).all():
        raise InputError("E60 labels do not use the frozen sparse-label values")
    return {
        "alias": alias,
        "case_alias": source["case_alias"],
        "center_um_xy": list(center),
        "tile_level0_bounds_xyxy": tile_bounds_l0,
        "large_context_level0_bounds_xyxy": context_bounds_l0,
        "size": sizes,
        "tile": save_png(output, f"{alias}-tile.png", tile),
        "e60_labels": source["labels"],
        "e60_rgb_registration": registration,
    }


def run(
    lock: Path,
    source_manifest: Path,
    source_sha256: str,
    output: Path,
    *,
    expected_case_count: int = DEFAULT_CASE_COUNT,
) -> dict:
    import openslide

    if expected_case_count < 1:
        raise InputError("Expected case count must be positive")
    expected_field_count = FIELDS_PER_CASE * expected_case_count
    raw_manifest = source_manifest.read_bytes()
    if hashlib.sha256(raw_manifest).hexdigest() != source_sha256:
        raise InputError("E60 manifest differs from its pinned digest")
    source = json.loads(raw_manifest)
    cases, _, lock_sha256 = read_lock(lock)
    if (
        source["schema_version"] != 1
        or source["lock_sha256"] != lock_sha256
        or source["output_mpp_xy"] != [1.0, 1.0]
        or source["label_values"]
        != {"0": "unannotated", "1": "nonmalignant", "2": "malignant"}
        or len(cases) != expected_case_count
        or len(source["fields"]) != expected_field_count
        or len(source["cases"]) != expected_case_count
    ):
        raise InputError(
            f"The sampling lock and E60 manifest do not define the frozen {expected_field_count} fields"
        )
    by_case = {case.alias: [] for case in cases}
    old_cases = {case["alias"]: case for case in source["cases"]}
    if set(by_case) != set(old_cases) or len(source["cases"]) != len(old_cases):
        raise InputError("The E60 manifest and sampling lock disagree on case scope")
    seen = set()
    for field in source["fields"]:
        case_alias, alias = field["case_alias"], field["alias"]
        if (
            case_alias not in by_case
            or not re.fullmatch(rf"{re.escape(case_alias)}-[0-9]{{2}}", alias)
            or alias in seen
        ):
            raise InputError("E60 field aliases disagree with the frozen scope")
        seen.add(alias)
        by_case[case_alias].append(field)
    if any(len(fields) != FIELDS_PER_CASE for fields in by_case.values()):
        raise InputError("Expected four E60 fields per frozen case")
    result = {
        "schema_version": 1,
        "lock_sha256": lock_sha256,
        "e60_manifest_sha256": source_sha256,
        "output_mpp_xy": [OUTPUT_MPP, OUTPUT_MPP],
        "label_values": source["label_values"],
        "evaluation_label_source": "e60_manifest_directory",
        "footprint_pixels": FOOTPRINT,
        "cases": [],
        "fields": [],
    }
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    try:
        for case in cases:
            old_case = old_cases[case.alias]
            with openslide.OpenSlide(case.svs) as slide:
                geometry = SlideGeometry.from_slide(slide, output_mpp=OUTPUT_MPP)
                if (
                    (old_case["svs_sha256"], old_case["geojson_sha256"])
                    != (case.svs_sha256, case.geojson_sha256)
                    or tuple(old_case["level0_mpp_xy"]) != geometry.mpp
                    or tuple(old_case["level0_dimensions_xy"]) != geometry.dimensions
                    or old_case["native_level"] != geometry.level
                    or old_case["native_downsample"] != geometry.downsample
                ):
                    raise InputError(
                        "The native slide geometry or digest differs from the E60 receipt"
                    )
                for field in by_case[case.alias]:
                    result["fields"].append(
                        prepare_field(
                            source_manifest.parent, output, slide, geometry, field
                        )
                    )
            result["cases"].append(
                {
                    key: value
                    for key, value in old_case.items()
                    if key
                    in {
                        "alias",
                        "svs_sha256",
                        "geojson_sha256",
                        "level0_mpp_xy",
                        "level0_dimensions_xy",
                        "native_level",
                        "native_downsample",
                    }
                }
            )
        manifest_path = output / "manifest.json"
        manifest_path.write_text(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        (output / "manifest.sha256").write_text(
            f"{sha256_file(manifest_path)}  manifest.json\n", encoding="ascii"
        )
    except BaseException:
        shutil.rmtree(output)
        raise
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lock", required=True, type=Path, help="Verified E60 slide and GeoJSON lock"
    )
    parser.add_argument("--e60-manifest", required=True, type=Path)
    parser.add_argument("--e60-manifest-sha256", required=True)
    parser.add_argument(
        "--expected-case-count",
        type=int,
        default=DEFAULT_CASE_COUNT,
        help="Expected number of locked cases, each with four fields (default: %(default)s)",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="New directory for alias-only crops"
    )
    args = parser.parse_args()
    try:
        result = run(
            args.lock,
            args.e60_manifest,
            args.e60_manifest_sha256,
            args.output,
            expected_case_count=args.expected_case_count,
        )
    except InputError as error:
        parser.exit(1, f"{error}.\n")
    except Exception as error:
        parser.exit(
            1, f"Could not prepare locked BEETLE fields ({type(error).__name__}).\n"
        )
    print(
        f"Sealed {len(result['fields'])} fields at 0.5 µm/px across {len(result['cases'])} locked slides."
    )


if __name__ == "__main__":
    main()
