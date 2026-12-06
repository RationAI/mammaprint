"""Prepare locked, geometry-selected TCGA breast H&E and sparse label fields.

The version-1 JSON lock contains "slides" entries with an alias and "svs" and
"geojson" objects, each with a path (absolute or relative to the lock) and a
SHA-256. An optional top-level "classification_map" extends the official
Tumor / Non-tumor mapping. Unclassified geometry is unreviewed.

For each class, consider a slide-origin 56 µm grid and one interior point per
polygon. A candidate requires an in-bounds 1344 µm context, a center in the
target's exclusive region, and a 224 µm tile at least 75% reviewed and 60%
target class. The first field maximizes target coverage, then reviewed
coverage. A second nonoverlapping same-class tile targets 85% reviewed
coverage among contours at most 95% reviewed, or takes the most distant
eligible tile when no such contour is available. Ties use stable geometry and
row/column order. Coverage excludes all malignant/nonmalignant overlap.

OpenSlide reads the finest eligible native level. RGB uses box-area
resampling at exactly 1 µm/px (OpenCV INTER_AREA on integer-aligned spans,
with exact fractional sample weights otherwise). The 672 px context and 224
px tile are direct crops of the resulting 1344 px image. Labels test the
same 224² pixel centers against the level-zero polygons, including holes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import shapely
from PIL import Image
from shapely.geometry import Polygon, shape


CONTEXTS = (672, 1344)
FOOTPRINT = 224
OUTPUT_MPP = 1.0
GRID_UM = 56
MIN_REVIEWED = 0.75
MIN_TARGET = 0.60
CONTOUR_MAX_REVIEWED = 0.95
CONTOUR_TARGET_REVIEWED = 0.85
CLASSES = {"nonmalignant": 1, "malignant": 2}
DEFAULT_CLASSIFICATIONS = {
    "tumor": "malignant",
    "non-tumor": "nonmalignant",
    "malignant": "malignant",
    "nonmalignant": "nonmalignant",
    "non-malignant": "nonmalignant",
}


class InputError(ValueError):
    """A validation message safe to print without source identifiers."""


@dataclass(frozen=True)
class LockedSlide:
    alias: str
    svs: Path
    svs_sha256: str
    geojson: Path
    geojson_sha256: str


@dataclass(frozen=True)
class SlideGeometry:
    dimensions: tuple[int, int]
    mpp: tuple[float, float]
    level: int
    downsample: float

    @classmethod
    def from_slide(cls, slide, *, output_mpp: float = OUTPUT_MPP) -> SlideGeometry:
        mpp = tuple(float(slide.properties[f"openslide.mpp-{axis}"]) for axis in "xy")
        downsample = tuple(float(factor) for factor in slide.level_downsamples)
        if not all(math.isfinite(value) and value > 0 for value in (*mpp, *downsample)):
            raise InputError("Invalid native slide calibration")
        eligible = [
            level
            for level, factor in enumerate(downsample)
            if max(mpp) * factor <= output_mpp
        ]
        if not eligible:
            raise InputError(
                f"No native level can supply {output_mpp:g} µm/px without upsampling"
            )
        level = min(eligible, key=downsample.__getitem__)
        return cls(tuple(slide.dimensions), mpp, level, downsample[level])


@dataclass(frozen=True)
class Candidate:
    x: float
    y: float
    target: float
    reviewed: float


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def locked_file(root: Path, entry: dict) -> tuple[Path, str]:
    path = root / entry["path"]
    digest = entry["sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise InputError("Input locks require lowercase SHA-256 digests")
    if sha256_file(path) != digest:
        raise InputError("An input differs from its SHA-256 lock")
    return path, digest


def read_lock(path: Path) -> tuple[list[LockedSlide], dict[str, str], str]:
    payload = path.read_bytes()
    data = json.loads(payload)
    if data["schema_version"] != 1 or not data["slides"]:
        raise InputError("Expected a nonempty version-1 slide lock")
    mapping = DEFAULT_CLASSIFICATIONS.copy()
    for source, target in data.get("classification_map", {}).items():
        if target not in {*CLASSES, "ignore"} or not source.strip():
            raise InputError("Invalid classification map entry")
        mapping[source.strip().casefold()] = target
    cases = []
    aliases = set()
    svs_digests = set()
    for entry in data["slides"]:
        alias = entry["alias"]
        if (
            not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,15}", alias)
            or "tcga" in alias.lower()
        ):
            raise InputError("Use short case aliases")
        if alias.casefold() in aliases:
            raise InputError("The case lock has duplicate aliases")
        svs, svs_sha256 = locked_file(path.parent, entry["svs"])
        geojson, geojson_sha256 = locked_file(path.parent, entry["geojson"])
        if svs_sha256 in svs_digests:
            raise InputError("The case lock repeats a whole slide")
        cases.append(LockedSlide(alias, svs, svs_sha256, geojson, geojson_sha256))
        aliases.add(alias.casefold())
        svs_digests.add(svs_sha256)
    return cases, mapping, hashlib.sha256(payload).hexdigest()


def polygon_parts(geometry):
    if geometry.is_empty:
        return
    if geometry.geom_type == "Polygon":
        yield geometry
    elif geometry.geom_type in {"GeometryCollection", "MultiPolygon"}:
        for part in geometry.geoms:
            yield from polygon_parts(part)


def load_annotations(
    path: Path, mapping: dict[str, str], dimensions: tuple[int, int]
) -> tuple[dict, dict[str, int]]:
    data = json.loads(path.read_bytes())
    if data["type"] != "FeatureCollection":
        raise InputError("Expected a QuPath GeoJSON FeatureCollection")
    polygons = {name: [] for name in CLASSES}
    counts = dict.fromkeys(
        (*CLASSES, "unclassified", "ignored", "non_annotation", "repaired"), 0
    )
    for feature in data["features"]:
        if feature["type"] != "Feature":
            raise InputError("Expected GeoJSON features")
        properties = feature["properties"]
        if (
            properties.get("object_type", properties.get("objectType", "annotation"))
            != "annotation"
        ):
            counts["non_annotation"] += 1
            continue
        classification = properties.get("classification")
        if isinstance(classification, dict):
            classification = classification.get("name")
        if classification is None:
            counts["unclassified"] += 1
            continue
        name = mapping.get(classification.strip().casefold())
        if name is None:
            raise InputError(
                "Unmapped annotation classification. Update the classification map"
            )
        if name == "ignore":
            counts["ignored"] += 1
            continue
        geometry = shape(feature["geometry"])
        if (
            geometry.geom_type not in {"Polygon", "MultiPolygon"}
            or geometry.is_empty
            or not np.isfinite(shapely.get_coordinates(geometry)).all()
        ):
            raise InputError("A classified annotation has invalid polygon geometry")
        x1, y1, x2, y2 = geometry.bounds
        if min(x1, y1) < 0 or x2 > dimensions[0] or y2 > dimensions[1]:
            raise InputError(
                "An annotation falls outside the locked slide's level-zero extent"
            )
        if not geometry.is_valid:
            geometry = shapely.make_valid(geometry)
            counts["repaired"] += 1
        parts = list(polygon_parts(geometry))
        if not parts:
            raise InputError("A classified annotation has no polygon area")
        polygons[name].extend(parts)
        counts[name] += 1
    return {
        name: shapely.union_all(parts) if parts else Polygon()
        for name, parts in polygons.items()
    }, counts


def context_bounds(
    center: tuple[float, float],
    width: int,
    geometry: SlideGeometry,
    *,
    output_mpp: float = OUTPUT_MPP,
) -> tuple[float, float, float, float]:
    x, y = center
    mpp_x, mpp_y = geometry.mpp
    half = width * output_mpp / 2
    return (
        (x - half) / mpp_x,
        (y - half) / mpp_y,
        (x + half) / mpp_x,
        (y + half) / mpp_y,
    )


def candidate_centers(target, geometry: SlideGeometry) -> list[tuple[float, float]]:
    points = set()
    half = CONTEXTS[-1] * OUTPUT_MPP / 2
    mpp_x, mpp_y = geometry.mpp
    max_x = geometry.dimensions[0] * mpp_x - half
    max_y = geometry.dimensions[1] * mpp_y - half
    for polygon in polygon_parts(target):
        x1, y1, x2, y2 = polygon.bounds
        left, top = max(x1 * mpp_x, half), max(y1 * mpp_y, half)
        right, bottom = min(x2 * mpp_x, max_x), min(y2 * mpp_y, max_y)
        for y in range(
            math.ceil(top / GRID_UM) * GRID_UM, math.floor(bottom) + 1, GRID_UM
        ):
            points.update(
                (float(x), float(y))
                for x in range(
                    math.ceil(left / GRID_UM) * GRID_UM, math.floor(right) + 1, GRID_UM
                )
            )
        point = polygon.representative_point()
        x, y = point.x * mpp_x, point.y * mpp_y
        if half <= x <= max_x and half <= y <= max_y:
            points.add((x, y))
    return sorted(points, key=lambda point: (point[1], point[0]))


def choose_fields(
    target, reviewed, geometry: SlideGeometry
) -> tuple[list, dict[str, int]]:
    if target.is_empty:
        return [], {"candidate_centers": 0, "eligible": 0}
    shapely.prepare(target)
    shapely.prepare(reviewed)
    eligible = []
    centered = 0
    for x, y in candidate_centers(target, geometry):
        if not shapely.contains_xy(target, x / geometry.mpp[0], y / geometry.mpp[1]):
            continue
        centered += 1
        tile = shapely.box(*context_bounds((x, y), FOOTPRINT, geometry))
        area = tile.area
        target_fraction = (
            1.0 if target.covers(tile) else target.intersection(tile).area / area
        )
        if target_fraction < MIN_TARGET:
            continue
        reviewed_fraction = (
            1.0 if reviewed.covers(tile) else reviewed.intersection(tile).area / area
        )
        if reviewed_fraction >= MIN_REVIEWED:
            eligible.append(Candidate(x, y, target_fraction, reviewed_fraction))
    counts = {"candidate_centers": centered, "eligible": len(eligible)}
    if not eligible:
        return [], counts
    first = min(eligible, key=lambda p: (-p.target, -p.reviewed, p.y, p.x))
    distinct = [
        p
        for p in eligible
        if max(abs(p.x - first.x), abs(p.y - first.y)) >= FOOTPRINT * OUTPUT_MPP
    ]
    if not distinct:
        return [first], counts

    def distance_squared(p: Candidate) -> float:
        return (p.x - first.x) ** 2 + (p.y - first.y) ** 2

    contours = [p for p in distinct if p.reviewed <= CONTOUR_MAX_REVIEWED]
    if contours:
        second = min(
            contours,
            key=lambda p: (
                round(abs(p.reviewed - CONTOUR_TARGET_REVIEWED), 12),
                -round(p.target, 12),
                -distance_squared(p),
                p.y,
                p.x,
            ),
        )
    else:
        second = min(
            distinct,
            key=lambda p: (-distance_squared(p), -p.target, -p.reviewed, p.y, p.x),
        )
    return [first, second], counts


def resize_area_axis(rgb: np.ndarray, edges: np.ndarray, axis: int) -> np.ndarray:
    """Apply the exact normalized overlap of each output bin and source pixel."""
    src = np.moveaxis(rgb, axis, 0)
    result = np.empty((len(edges) - 1, *src.shape[1:]), dtype=np.float32)
    for i in range(0, len(result), 64):
        output = result[i : i + 64]
        left, right = edges[i : i + len(output)], edges[i + 1 : i + len(output) + 1]
        first = np.floor(left).astype(int)
        output.fill(0)
        for offset in range(int(np.max(np.ceil(right) - first))):
            index = first + offset
            weight = np.maximum(
                0, np.minimum(right, index + 1) - np.maximum(left, index)
            )
            weight = (weight / (right - left)).astype(np.float32)
            output += src[np.minimum(index, len(src) - 1)] * weight[:, None, None]
    return np.moveaxis(result, 0, axis)


def read_large_context(
    slide,
    geometry: SlideGeometry,
    center: tuple[float, float],
    *,
    side: int = CONTEXTS[-1],
    output_mpp: float = OUTPUT_MPP,
) -> np.ndarray:
    x1, y1, x2, y2 = context_bounds(center, side, geometry, output_mpp=output_mpp)
    origin = math.floor(x1), math.floor(y1)
    factor = geometry.downsample
    edges_x = np.linspace(
        (x1 - origin[0]) / factor, (x2 - origin[0]) / factor, side + 1
    )
    edges_y = np.linspace(
        (y1 - origin[1]) / factor, (y2 - origin[1]) / factor, side + 1
    )
    raw_size = math.ceil(edges_x[-1]), math.ceil(edges_y[-1])
    if (
        min(origin) < 0
        or origin[0] + raw_size[0] * factor > geometry.dimensions[0]
        or origin[1] + raw_size[1] * factor > geometry.dimensions[1]
    ):
        raise InputError("The native context read would extend outside the slide")
    region = slide.read_region(origin, geometry.level, raw_size)
    if (
        region.mode != "RGBA"
        or region.size != raw_size
        or region.getchannel("A").getextrema() != (255, 255)
    ):
        raise InputError(
            "The native context read contains unexpected transparent or missing pixels"
        )
    rgb = np.asarray(region.convert("RGB"))
    if (edges_x[0], edges_y[0], edges_x[-1], edges_y[-1]) == (0, 0, *raw_size):
        return cv2.resize(rgb, (side, side), interpolation=cv2.INTER_AREA)
    sampled = resize_area_axis(resize_area_axis(rgb, edges_x, axis=1), edges_y, axis=0)
    return np.clip(np.rint(sampled), 0, 255).astype(np.uint8)


def rasterize_labels(
    regions: dict, geometry: SlideGeometry, center: tuple[float, float]
) -> np.ndarray:
    x1, y1, _, _ = context_bounds(center, FOOTPRINT, geometry)
    offsets = (np.arange(FOOTPRINT) + 0.5) * OUTPUT_MPP
    x, y = np.meshgrid(x1 + offsets / geometry.mpp[0], y1 + offsets / geometry.mpp[1])
    # Include polygon boundaries. A shared boundary or cross-class overlap is unreviewed.
    nonmalignant = shapely.intersects_xy(regions["nonmalignant"], x, y)
    malignant = shapely.intersects_xy(regions["malignant"], x, y)
    labels = np.zeros(x.shape, dtype=np.uint8)
    labels[nonmalignant & ~malignant] = CLASSES["nonmalignant"]
    labels[malignant & ~nonmalignant] = CLASSES["malignant"]
    return labels


def center_slice(outer: int, inner: int) -> slice:
    start = (outer - inner) // 2
    return slice(start, start + inner)


def save_png(folder: Path, name: str, data: np.ndarray) -> dict:
    path = folder / name
    Image.fromarray(data).save(path, format="PNG")
    height, width = data.shape[:2]
    return {"path": name, "sha256": sha256_file(path), "width": width, "height": height}


def write_field(
    output: Path,
    alias: str,
    case_alias: str,
    category: str,
    field: Candidate,
    slide,
    geometry: SlideGeometry,
    regions: dict,
) -> dict:
    center = field.x, field.y
    large = read_large_context(slide, geometry, center)
    sizes = {}
    for side in CONTEXTS:
        crop = center_slice(CONTEXTS[-1], side)
        roi = center_slice(side, FOOTPRINT)
        sizes[str(side)] = {
            **save_png(output, f"{alias}-{side}.png", large[crop, crop]),
            "context_pixels": side,
            "roi_xyxy": [roi.start, roi.start, roi.stop, roi.stop],
        }
    crop = center_slice(CONTEXTS[-1], FOOTPRINT)
    tile = save_png(output, f"{alias}-tile.png", large[crop, crop])
    labels = rasterize_labels(regions, geometry, center)
    return {
        "alias": alias,
        "case_alias": case_alias,
        "selection_class": category,
        "center_um_xy": list(center),
        "tile_level0_bounds_xyxy": context_bounds(center, FOOTPRINT, geometry),
        "large_context_level0_bounds_xyxy": context_bounds(
            center, CONTEXTS[-1], geometry
        ),
        "reviewed_area_fraction": field.reviewed,
        "selection_class_area_fraction": field.target,
        "size": sizes,
        "tile": tile,
        "labels": {
            **save_png(output, f"{alias}-labels.png", labels),
            "pixel_counts": {
                str(value): int(np.count_nonzero(labels == value))
                for value in (0, 1, 2)
            },
        },
    }


def prepare_case(
    case: LockedSlide, slide, mapping: dict[str, str], output: Path
) -> tuple[dict, list]:
    geometry = SlideGeometry.from_slide(slide)
    regions, counts = load_annotations(case.geojson, mapping, geometry.dimensions)
    clean = {
        "nonmalignant": regions["nonmalignant"].difference(regions["malignant"]),
        "malignant": regions["malignant"].difference(regions["nonmalignant"]),
    }
    reviewed = shapely.union_all(list(clean.values()))
    for region in regions.values():
        shapely.prepare(region)
    fields = []
    selections = {}
    for name in CLASSES:
        chosen, candidates = choose_fields(clean[name], reviewed, geometry)
        if counts[name] == 0:
            status = "missing_class"
        elif not chosen:
            status = "no_eligible_field"
        else:
            status = "selected"
        selections[name] = {**candidates, "selected": len(chosen), "status": status}
        for field in chosen:
            alias = f"{case.alias}-{len(fields) + 1:02d}"
            fields.append(
                write_field(
                    output, alias, case.alias, name, field, slide, geometry, regions
                )
            )
    receipt = {
        "alias": case.alias,
        "svs_sha256": case.svs_sha256,
        "geojson_sha256": case.geojson_sha256,
        "level0_mpp_xy": list(geometry.mpp),
        "level0_dimensions_xy": list(geometry.dimensions),
        "native_level": geometry.level,
        "native_downsample": geometry.downsample,
        "annotation_counts": counts,
        "selection_counts": selections,
    }
    return receipt, fields


def run(lock: Path, output: Path) -> dict:
    import openslide

    cases, mapping, lock_digest = read_lock(lock)
    manifest = {
        "schema_version": 1,
        "lock_sha256": lock_digest,
        "output_mpp_xy": [OUTPUT_MPP, OUTPUT_MPP],
        "label_values": {"0": "unannotated", "1": "nonmalignant", "2": "malignant"},
        "selection": {
            "grid_um": GRID_UM,
            "minimum_reviewed_fraction": MIN_REVIEWED,
            "minimum_selection_class_fraction": MIN_TARGET,
            "second_field_contour_max_reviewed_fraction": CONTOUR_MAX_REVIEWED,
            "second_field_contour_target_reviewed_fraction": CONTOUR_TARGET_REVIEWED,
        },
        "cases": [],
        "fields": [],
    }
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        for case in cases:
            with openslide.OpenSlide(case.svs) as slide:
                receipt, fields = prepare_case(case, slide, mapping, output)
            manifest["cases"].append(receipt)
            manifest["fields"].extend(fields)
        manifest_path = output / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (output / "manifest.sha256").write_text(
            f"{sha256_file(manifest_path)}  manifest.json\n", encoding="ascii"
        )
    except BaseException:
        shutil.rmtree(output)
        raise
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--lock", required=True, type=Path, help="Version-1 JSON input lock"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="New directory for anonymized fields"
    )
    args = parser.parse_args()
    try:
        manifest = run(args.lock, args.output)
    except InputError as error:
        parser.exit(1, f"{error}.\n")
    except Exception as error:
        # Exceptions from readers may contain original slide paths or IDs.
        parser.exit(
            1, f"Could not prepare locked reference fields ({type(error).__name__}).\n"
        )
    print(
        f"Sealed {len(manifest['fields'])} fields from {len(manifest['cases'])} locked slides."
    )
    for category in CLASSES:
        statuses = [
            case["selection_counts"][category]["status"] for case in manifest["cases"]
        ]
        print(
            f"{category} slides missing class: {statuses.count('missing_class')}. "
            f"Slides with no eligible field: {statuses.count('no_eligible_field')}."
        )


if __name__ == "__main__":
    main()
