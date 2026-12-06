"""Validate the two-field E240 specialist GeoJSON return without opening any model data."""

import argparse
import csv
import io
import json
import re
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from shapely import GeometryCollection, box, union_all

from scripts.ml.validate_e119_contour_return import load_field
from scripts.ml.validate_e224_native_specialist_return import (
    area_only,
    local_file,
    owner_directory,
    unique_keys,
    valid_sha256,
    verified,
)


APPEARANCES = (
    "epithelial_appearance",
    "lumen",
    "rim_gap_or_open_boundary",
    "other_appearance",
    "uncertain_appearance",
)
QUALITY = "artifact_ungradable"
BACKGROUND = "background"
CLASSES = (*APPEARANCES, QUALITY, BACKGROUND)
STATUS_HEADER = ("alias", "image_sha256", "review_status", "notes")
FRAME = "native_pixel_edges_first_center_0.5"
VIEW = (0, 0, 1024, 1024)
CENTRAL = (294, 294, 730, 730)
CENTRAL_ANCHOR = (334, 334, 690, 690)
FULL_ANCHOR = (40, 40, 984, 984)
WINDOWS = {
    "central_218um": CENTRAL,
    "full_512um": VIEW,
    "central_178um_anchor": CENTRAL_ANCHOR,
    "full_472um_anchor": FULL_ANCHOR,
}
PIXEL_AREA_UM2 = 0.25


def read_packet(packet, packet_sha, support, support_sha):
    owner_directory(packet)
    index = json.loads(
        verified(packet / "manifest.json", packet_sha), object_pairs_hook=unique_keys
    )
    if (
        index.get("schema_version") != 1
        or index.get("experiment") != "E240"
        or index.get("coordinate_frame") != FRAME
        or index.get("native_size_xy") != [1024, 1024]
        or index.get("pixel_pitch_um_xy") != [0.5, 0.5]
        or index.get("classes") != list(CLASSES)
        or index.get("review_status_header") != list(STATUS_HEADER)
        or len(index.get("images", {})) != 2
    ):
        raise ValueError("The sealed two-field native packet is required")

    owner_directory(packet / "images")
    images = {}
    for alias, item in index["images"].items():
        if (
            re.fullmatch(r"F[A-F0-9]{12}", alias) is None
            or item["file"] != f"images/{alias}.png"
            or not valid_sha256(item["sha256"])
        ):
            raise ValueError("An opaque native image binding differs")
        verified(packet / item["file"], item["sha256"])
        images[alias] = item["sha256"]

    lock = json.loads(verified(support, support_sha), object_pairs_hook=unique_keys)
    if (
        lock.get("schema_version") != 1
        or lock.get("experiment") != "E240"
        or lock.get("specialist_manifest_sha256") != packet_sha
        or lock.get("coordinate_frame") != FRAME
        or lock.get("windows_xyxy_native_px")
        != {key: list(window) for key, window in WINDOWS.items()}
        or lock.get("image_sha256_by_alias") != images
    ):
        raise ValueError("The original native and central support lock differs")
    return images


def read_status(raw, images):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    if tuple(reader.fieldnames or ()) != STATUS_HEADER:
        raise ValueError("review.csv headers differ from the packet template")

    statuses = {}
    for row in reader:
        alias, state = row["alias"], row["review_status"]
        if (
            alias not in images
            or alias in statuses
            or row["image_sha256"] != images[alias]
            or state not in {"reviewed", "ungradable"}
            or None in row
            or row["notes"] is None
        ):
            raise ValueError("Each alias requires its exact image hash and status")
        statuses[alias] = (state, row["notes"])
    if set(statuses) != set(images):
        raise ValueError("Both original fields require a review status")
    return statuses


def window_areas(window, contours, state):
    gradable = (
        window.difference(contours[QUALITY])
        if state == "reviewed"
        else GeometryCollection()
    )
    background = area_only(gradable.intersection(contours[BACKGROUND]))
    eligible = gradable.difference(background)
    appearances = {
        name: area_only(eligible.intersection(contours[name])) for name in APPEARANCES
    }
    marked = union_all(list(appearances.values()))
    originally_marked = union_all([contours[name] for name in APPEARANCES])
    intersections = {}
    for first, second in combinations(appearances, 2):
        area = appearances[first].intersection(appearances[second]).area
        if area:
            intersections[f"{first}|{second}"] = area * PIXEL_AREA_UM2

    return {
        "window_area_um2": window.area * PIXEL_AREA_UM2,
        "quality_excluded_area_um2": (window.area - gradable.area) * PIXEL_AREA_UM2,
        "gradable_area_um2": gradable.area * PIXEL_AREA_UM2,
        "explicit_background_area_um2": background.area * PIXEL_AREA_UM2,
        "eligible_area_um2": eligible.area * PIXEL_AREA_UM2,
        "appearance_area_um2": {
            name: geometry.area * PIXEL_AREA_UM2
            for name, geometry in appearances.items()
        },
        "appearance_overlap_area_um2": intersections,
        "background_appearance_overlap_area_um2": (
            background.intersection(originally_marked).area * PIXEL_AREA_UM2
        ),
        "unannotated_eligible_area_um2": (
            eligible.difference(marked).area * PIXEL_AREA_UM2
        ),
    }


def measure(raw, state, notes):
    contours = load_field(raw, classes=CLASSES, primary=(), roi=box(*VIEW))
    has_contours = any(not geometry.is_empty for geometry in contours.values())
    if state == "ungradable" and (has_contours or not notes.strip()):
        raise ValueError(
            "A wholly ungradable field needs an empty GeoJSON and a reason"
        )
    if state == "reviewed" and not has_contours and not notes.strip():
        raise ValueError(
            "An empty reviewed field requires a note stating what was assessed"
        )
    windows = {
        key: window_areas(box(*bounds), contours, state)
        for key, bounds in WINDOWS.items()
    }
    if state == "reviewed" and not windows["full_512um"]["gradable_area_um2"]:
        raise ValueError("Mark an entirely ungradable field as ungradable")
    return {
        "review_status": state,
        "contours_sha256": sha256(raw).hexdigest(),
        "windows": windows,
    }


def validate(packet, packet_sha, support, support_sha, returned):
    images = read_packet(packet, packet_sha, support, support_sha)
    owner_directory(returned)
    raw_status = local_file(returned / "review.csv")
    statuses = read_status(raw_status, images)
    fields = {}
    for alias, (state, notes) in statuses.items():
        data = local_file(returned / f"{alias}.geojson")
        fields[alias] = {"image_sha256": images[alias], **measure(data, state, notes)}
    return {
        "experiment": "E240",
        "scope": "blind contour geometry and support only",
        "specialist_manifest_sha256": packet_sha,
        "support_manifest_sha256": support_sha,
        "review_csv_sha256": sha256(raw_status).hexdigest(),
        "fields": fields,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--packet-sha256", required=True)
    parser.add_argument("--support", type=Path, required=True)
    parser.add_argument("--support-sha256", required=True)
    parser.add_argument("--return-dir", type=Path, required=True)
    args = parser.parse_args()
    out = validate(
        args.packet,
        args.packet_sha256,
        args.support,
        args.support_sha256,
        args.return_dir,
    )
    print(json.dumps(out, indent=2, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
