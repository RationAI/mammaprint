"""Validate a blinded E119 QuPath GeoJSON contour return in native coordinates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from shapely import box, get_coordinate_dimension, get_coordinates, union_all
from shapely.geometry import shape


ALIASES = ("C01", "C02", "C03", "C04")
SIZE = (1344, 1344)
FRAME = "native_pixel_edges_first_center_0.5"
PRIMARY = (
    "epithelial_looking_definite",
    "cohesive_unresolved",
    "collagen_rich_stroma",
    "background_other",
)
QUALITY = "artifact_ungradable"
CLASSES = (*PRIMARY, QUALITY)
STATUS_HEADER = ("field_id", "review_status", "notes")
ROI = box(0, 0, *SIZE)


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def load_field(raw: bytes, *, classes=CLASSES, primary=PRIMARY, roi=ROI) -> dict:
    data = json.loads(raw)
    if data.get("type") != "FeatureCollection" or not isinstance(
        data.get("features"), list
    ):
        raise ValueError("Expected a QuPath GeoJSON FeatureCollection")
    grouped = {name: [] for name in classes}
    for feature in data["features"]:
        properties = feature.get("properties") or {}
        kind = properties.get("object_type", properties.get("objectType", "annotation"))
        if feature.get("type") != "Feature" or kind != "annotation":
            raise ValueError("Return only annotation features")
        classification = properties.get("classification")
        if isinstance(classification, dict):
            classification = classification.get("name")
        if classification not in grouped:
            raise ValueError("Assign each annotation one of the packet classes")
        geometry = shape(feature["geometry"])
        if (
            geometry.geom_type not in {"Polygon", "MultiPolygon"}
            or geometry.is_empty
            or get_coordinate_dimension(geometry) != 2
            or not np.isfinite(get_coordinates(geometry)).all()
            or not geometry.is_valid
            or geometry.area <= 0
            or not roi.covers(geometry)
        ):
            raise ValueError("Use valid in-bounds 2D polygons in native coordinates")
        grouped[classification].append(geometry)
    unions = {name: union_all(polygons) for name, polygons in grouped.items()}
    if any(
        unions[a].intersection(unions[b]).area > 1e-8
        for a, b in combinations(primary, 2)
    ):
        raise ValueError("Mutually exclusive tissue contours overlap by positive area")
    return unions


def read_status(path: Path) -> dict:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        if tuple(rows.fieldnames or ()) != STATUS_HEADER:
            raise ValueError("review.csv headers differ from the packet template")
        statuses = {}
        for row in rows:
            field, status = row["field_id"], row["review_status"]
            if (
                field not in ALIASES
                or field in statuses
                or status not in {"reviewed", "ungradable"}
            ):
                raise ValueError(
                    "Each field requires one reviewed or ungradable status"
                )
            if None in row or row["notes"] is None:
                raise ValueError("Malformed review.csv row")
            statuses[field] = status
    if set(statuses) != set(ALIASES):
        raise ValueError("All four field statuses are required")
    return statuses


def validate(packet: Path, manifest_sha256: str, returned: Path) -> dict:
    for folder in (packet, returned):
        if not folder.is_dir() or folder.is_symlink() or folder.stat().st_mode & 0o077:
            raise ValueError(
                "An owner-only local packet and return directory are required"
            )
    raw_manifest = (packet / "manifest.json").read_bytes()
    manifest = json.loads(raw_manifest)
    if (
        sha256(raw_manifest) != manifest_sha256
        or manifest.get("schema_version") != 1
        or manifest.get("coordinate_frame") != FRAME
        or manifest.get("native_size_xy") != list(SIZE)
        or manifest.get("classes") != list(CLASSES)
        or set(manifest["images_sha256"])
        != {f"images/{alias}.png" for alias in ALIASES}
    ):
        raise ValueError("The blinded packet and native geometry changed")
    for image, digest in manifest["images_sha256"].items():
        if sha256((packet / image).read_bytes()) != digest:
            raise ValueError("A blinded packet image changed")

    status_path = returned / "review.csv"
    status = read_status(status_path)
    fields = {}
    for alias in ALIASES:
        raw = (returned / f"{alias}.geojson").read_bytes()
        polygons = load_field(raw)
        excluded = ROI if status[alias] == "ungradable" else polygons[QUALITY]
        gradable = ROI.difference(excluded)
        if status[alias] == "reviewed" and gradable.area <= 0:
            raise ValueError(f"{alias} has no gradable area. Mark it ungradable.")
        by_class = {
            name: gradable.intersection(polygons[name]).area for name in PRIMARY
        }
        unlabeled = gradable.difference(
            union_all([polygons[name] for name in PRIMARY])
        ).area
        fields[alias] = {
            "review_status": status[alias],
            "geojson_sha256": sha256(raw),
            "excluded_px2": excluded.area,
            "gradable_px2": gradable.area,
            "primary_class_gradable_px2": by_class,
            "unannotated_gradable_px2": unlabeled,
        }
    return {
        "experiment": "E119",
        "status": "blinded_contour_geometry_validated",
        "packet_manifest_sha256": manifest_sha256,
        "review_csv_sha256": sha256(status_path.read_bytes()),
        "fields": fields,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--packet-sha256", required=True)
    parser.add_argument("--return-dir", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.packet, args.packet_sha256, args.return_dir)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
