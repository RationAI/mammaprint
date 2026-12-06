"""Prepare two blinded native contour packets and check their returns offline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import secrets
from decimal import Decimal
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image
from shapely import box, union_all
from shapely.affinity import translate

from scripts.ml.validate_e119_contour_return import STATUS_HEADER, load_field


SOURCE_SHA = "5ec399dfc77ac9fec43dbefd5da36a80e00a570d7c6943aa3007c4f43a1c496d"
LOCK_SHA = "99ba532a34c741bc1d73bc89b64926d8641c1c3cb265c405aae148d0bf71349d"
FRAME = "native_pixel_edges_first_center_0.5"
MPP = 0.50
CLASSES = (
    "ordinary_dense_intact",
    "pale_intact",
    "clear_gap_or_cleft",
    "visible_fold_or_overlap",
    "uncertain",
)
ROLES = ("dense upper cellular groups", "ragged pale discontinuities")
ALIAS_PATTERN = re.compile(r"field-[a-f0-9]{12}")

GUIDE = """# H&E contour review

Review the two views independently of any other reader. Use only visible H&E morphology. Both RGB views use the original pixels and the same nominal 0.50 µm/px in x and y. Dimensions and file hashes are in `manifest.json`.

1. Open each PNG under `images/` as a separate brightfield H&E image in a local QuPath project. If calibrating the QuPath display, use 0.50 µm/px in both axes. Preserve the PNG dimensions, orientation and pixel grid. The export should use pixel coordinates, with x right and y down from the top left pixel edge. The first pixel center is (0.5, 0.5).
2. Draw and classify polygons over areas where you can support a label. Trace the extent you see inside the view and keep different classes disjoint. Shared borders and holes are allowed. Leave uninterpretable areas unmarked or outline them as `uncertain`. For this task use the exact class names below.

| Class | Visible appearance |
| --- | --- |
| `ordinary_dense_intact` | Intact tissue with ordinary dense staining or cellular profiles. |
| `pale_intact` | Lightly stained tissue with continuous visible material, matrix, or cellular profiles. |
| `clear_gap_or_cleft` | A visible discontinuity or optically clear space. Record any apparent lining in the field notes. |
| `visible_fold_or_overlap` | Direct visual evidence of folded or superposed tissue. |
| `uncertain` | The boundary or a morphology label cannot be assigned confidently on this view. |

A visible space may have multiple causes. Please describe the visible appearance and report uncertainty about lining, continuity, or cause. No diagnostic or preparation mechanism assignment is required.

3. Use QuPath's object-data export to save annotations as a GeoJSON FeatureCollection. Include QuPath classifications, export annotation polygons only, and use the exact filename already present in `return-template/`. Keep an empty FeatureCollection for a view with no contours. Do not export detections or change coordinate units. Use one Polygon or MultiPolygon feature per annotation.
4. Copy `return-template/` to a separate private folder. Replace the GeoJSON files there and fill `review.csv` for both views. Use `reviewed` after a usable view has been considered, or `ungradable` with an empty GeoJSON if the whole view cannot be reviewed. An empty usable return records a completed view with zero marked area. Unmarked area remains unresolved. Notes are optional. An editor or QuPath should preserve the two file aliases and CSV header as supplied.

Return the three files together with the SHA-256 of your original `manifest.json`. Retain the original packet. Close the other reader's workspace if one is available and complete this review independently.
"""


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def file_bytes(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file: {path.name}")
    return path.read_bytes()


def verified_json(path: Path, expected: str, **kwargs):
    raw = file_bytes(path)
    if digest(raw) != expected:
        raise ValueError(f"Sealed JSON changed: {path.name}")
    return json.loads(raw, **kwargs)


def write_json(path: Path, value) -> str:
    raw = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(raw)
    path.chmod(0o600)
    return digest(raw)


def private_directory(path: Path):
    if path.is_symlink() or not path.is_dir() or path.stat().st_mode & 0o077:
        raise ValueError("An owner-only directory is required")


def geometry(region_lock):
    (regions,) = (r["regions"] for r in region_lock["readers"] if r["alias"] == "D02")
    selected = {row["label"]: row["box"] for row in regions if row["label"] in ROLES}
    width, height = 1214, 1178
    bounds = {}
    for role in ROLES:
        x0, y0, x1, y1 = (
            v * s for v, s in zip(selected[role], (width, height) * 2, strict=True)
        )
        bounds[role] = (math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1))
    margin = 32
    w = max(r[2] - r[0] for r in bounds.values()) + 2 * margin
    h = max(r[3] - r[1] for r in bounds.values()) + 2 * margin
    crops = {}
    for role, (x0, y0, x1, y1) in bounds.items():
        x = min(max((x0 + x1 - w) // 2, 0), width - w)
        y = min(max((y0 + y1 - h) // 2, 0), height - h)
        if min(x0 - x, y0 - y, x + w - x1, y + h - y1) < margin:
            raise ValueError("Insufficient surrounding context at the source edge")
        crops[role] = (x, y, x + w, y + h)
    if box(*bounds[ROLES[0]]).intersection(box(*bounds[ROLES[1]])).area:
        raise ValueError("Original assessment boxes must be disjoint")
    return bounds, crops, [w, h]


def prepare(source: Path, region_lock: Path, output: Path):
    if digest(file_bytes(source)) != SOURCE_SHA:
        raise ValueError("Cached source image changed")
    bounds, crops, size = geometry(
        verified_json(region_lock, LOCK_SHA, parse_float=Decimal)
    )
    with Image.open(source) as image:
        if image.mode != "RGB" or image.size != (1214, 1178):
            raise ValueError("Unexpected source image geometry")
        rgb = np.asarray(image).copy()
    private_directory(output)
    used = set()
    routes = []
    for reader in (1, 2):
        packet = output / f"reader-{reader}"
        packet.mkdir(mode=0o700)
        (packet / "images").mkdir(mode=0o700)
        template = packet / "return-template"
        template.mkdir(mode=0o700)
        (packet / "README.md").write_text(GUIDE, encoding="utf-8")
        manifest = {
            "schema_version": 1,
            "coordinate_frame": FRAME,
            "native_size_xy": size,
            "nominal_mpp_xy": [MPP, MPP],
            "classes": list(CLASSES),
            "fields": {},
        }
        mapping = {}
        order = list(ROLES)
        secrets.SystemRandom().shuffle(order)
        for role in order:
            alias = f"field-{secrets.token_hex(6)}"
            if alias in used:
                raise ValueError("Duplicate random alias")
            used.add(alias)
            x0, y0, x1, y1 = crops[role]
            tile = rgb[y0:y1, x0:x1]
            display = packet / "images" / f"{alias}.png"
            Image.fromarray(tile).save(display)
            with Image.open(display) as image:
                if image.info or not np.array_equal(np.asarray(image), tile):
                    raise ValueError(
                        "Reader display changed pixels or retained PNG metadata"
                    )
            manifest["fields"][alias] = {
                "image_sha256": digest(file_bytes(display)),
                "decoded_rgb_sha256": digest(tile.tobytes()),
            }
            write_json(
                template / f"{alias}.geojson",
                {"type": "FeatureCollection", "features": []},
            )
            mapping[alias] = {
                "role": role,
                "source_crop_xyxy": crops[role],
                "source_assessment_xyxy": bounds[role],
            }
        with (template / "review.csv").open(
            "x", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(STATUS_HEADER)
            writer.writerows((alias, "", "") for alias in mapping)
        packet_sha = write_json(packet / "manifest.json", manifest)
        archive = output / f"reader-{reader}.zip"
        with ZipFile(archive, "x", compression=ZIP_DEFLATED) as zipped:
            for path in sorted(packet.rglob("*")):
                if path.is_file():
                    zipped.write(path, path.relative_to(packet))
        archive.chmod(0o600)
        routes.append(
            {
                "manifest_sha256": packet_sha,
                "archive_sha256": digest(file_bytes(archive)),
                "fields": mapping,
            }
        )
    return write_json(
        output / "geometry.private.json",
        {
            "schema_version": 1,
            "source_png_sha256": SOURCE_SHA,
            "region_lock_sha256": LOCK_SHA,
            "native_size_xy": size,
            "nominal_mpp_xy": [MPP, MPP],
            "packets": routes,
        },
    )


def load_packet(packet, packet_sha):
    private_directory(packet)
    manifest = verified_json(packet / "manifest.json", packet_sha)
    fields = manifest["fields"]
    if (
        manifest["schema_version"] != 1
        or manifest["coordinate_frame"] != FRAME
        or manifest["nominal_mpp_xy"] != [MPP, MPP]
        or manifest["classes"] != list(CLASSES)
        or len(fields) != 2
        or any(not ALIAS_PATTERN.fullmatch(alias) for alias in fields)
    ):
        raise ValueError("Packet geometry or classes differ from the reviewer template")
    for alias, field in fields.items():
        display = packet / "images" / f"{alias}.png"
        if digest(file_bytes(display)) != field["image_sha256"]:
            raise ValueError("Packet image hash mismatch")
        with Image.open(display) as image:
            if (
                list(image.size) != manifest["native_size_xy"]
                or image.mode != "RGB"
                or image.info
                or digest(image.tobytes()) != field["decoded_rgb_sha256"]
            ):
                raise ValueError("Packet image geometry or pixels differ")
    return manifest


def verify_return(packet, packet_sha, returned):
    manifest = load_packet(packet, packet_sha)
    private_directory(returned)
    aliases = set(manifest["fields"])
    expected = {f"{alias}.geojson" for alias in aliases} | {"review.csv"}
    if {p.name for p in returned.iterdir()} != expected:
        raise ValueError("Return filenames differ from the packet template")
    hashes = {name: digest(file_bytes(returned / name)) for name in sorted(expected)}
    with (returned / "review.csv").open(newline="", encoding="utf-8-sig") as handle:
        rows = csv.DictReader(handle)
        if tuple(rows.fieldnames or ()) != STATUS_HEADER:
            raise ValueError("Review CSV headers differ from the packet template")
        statuses = {}
        for row in rows:
            alias, status = row["field_id"], row["review_status"]
            if (
                alias not in aliases
                or alias in statuses
                or status not in {"reviewed", "ungradable"}
                or None in row
                or row["notes"] is None
            ):
                raise ValueError(
                    "Use exactly one explicit status for each packet field"
                )
            statuses[alias] = status
    if set(statuses) != aliases:
        raise ValueError("Missing field status")
    parsed = {}
    for alias, status in statuses.items():
        path = returned / f"{alias}.geojson"
        raw = file_bytes(path)
        if digest(raw) != hashes[path.name]:
            raise ValueError("Return changed during verification")
        shapes = load_field(
            raw,
            classes=CLASSES,
            primary=CLASSES,
            roi=box(0, 0, *manifest["native_size_xy"]),
        )
        if status == "ungradable" and any(
            not shape.is_empty for shape in shapes.values()
        ):
            raise ValueError("Ungradable views require an empty GeoJSON")
        parsed[alias] = {"status": status, "shapes": shapes}
    if digest(file_bytes(returned / "review.csv")) != hashes["review.csv"]:
        raise ValueError("Return status changed during verification")
    return parsed, {"packet_manifest_sha256": packet_sha, "return_files_sha256": hashes}


def route_assessment_fields(lock, readers):
    routes = lock["packets"]
    if (
        lock["source_png_sha256"] != SOURCE_SHA
        or lock["region_lock_sha256"] != LOCK_SHA
        or len(routes) != 2
        or len(readers) != 2
        or set(routes[0]["fields"]) & set(routes[1]["fields"])
    ):
        raise ValueError("Incorrect independent packet routing or source geometry")
    by_role = {role: [] for role in ROLES}
    for route, fields in zip(routes, readers, strict=True):
        if set(route["fields"]) != set(fields):
            raise ValueError("Return does not bind to its original aliases")
        for alias, entry in route["fields"].items():
            field = fields[alias]
            x, y, right, bottom = entry["source_crop_xyxy"]
            roi = box(*entry["source_assessment_xyxy"])
            if [right - x, bottom - y] != lock["native_size_xy"] or not box(
                x, y, right, bottom
            ).covers(roi):
                raise ValueError("Source transform changed")
            shapes = {
                c: translate(g, xoff=x, yoff=y).intersection(roi)
                for c, g in field["shapes"].items()
            }
            by_role[entry["role"]].append((field["status"], roi, shapes))
    return by_role


def compare_routed_fields(by_role):
    result = {}
    pixel_area = MPP**2
    for role, rows in by_role.items():
        (first, roi, left), (second, other_roi, right) = rows
        if not roi.equals(other_roi):
            raise ValueError("Same-region readers have different source bounds")
        entry = {
            "assessment_um2": roi.area * pixel_area,
            "reader_statuses": [first, second],
            "readers": [],
        }
        for status, shapes in ((first, left), (second, right)):
            entry["readers"].append(
                None
                if status != "reviewed"
                else {
                    "class_area_um2": {
                        c: g.area * pixel_area for c, g in shapes.items()
                    },
                    "unmarked_um2": roi.difference(
                        union_all(list(shapes.values()))
                    ).area
                    * pixel_area,
                }
            )
        entry["paired"] = None
        if first == second == "reviewed":
            paired = {}
            for name in CLASSES:
                inter = left[name].intersection(right[name]).area
                union = left[name].union(right[name]).area
                paired[name] = {
                    "intersection_um2": inter * pixel_area,
                    "union_um2": union * pixel_area,
                    "iou": inter / union if union else None,
                }
            unresolved = entry["assessment_um2"] - sum(
                row["intersection_um2"]
                for name, row in paired.items()
                if name != "uncertain"
            )
            entry["paired"] = {
                "classes": paired,
                "no_clear_same_class_agreement_um2": unresolved,
            }
        result[role] = entry
    return result


def compare(lock, readers):
    return compare_routed_fields(route_assessment_fields(lock, readers))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("prepare")
    for name in ("source", "region-lock", "output"):
        make.add_argument(f"--{name}", type=Path, required=True)
    check = commands.add_parser("check-return")
    check.add_argument("--packet", type=Path, required=True)
    check.add_argument("--packet-sha256", required=True)
    check.add_argument("--returned", type=Path, required=True)
    check.add_argument("--receipt", type=Path, required=True)
    join = commands.add_parser("compare")
    join.add_argument("--geometry", type=Path, required=True)
    join.add_argument("--geometry-sha256", required=True)
    for index in (1, 2):
        for name in ("packet", "returned", "receipt"):
            join.add_argument(f"--{name}-{index}", type=Path, required=True)
        join.add_argument(f"--receipt-sha256-{index}", required=True)
    join.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(args.source, args.region_lock, args.output))
    elif args.command == "check-return":
        private_directory(args.receipt.parent)
        _, receipt = verify_return(args.packet, args.packet_sha256, args.returned)
        print(write_json(args.receipt, receipt))
    else:
        private_directory(args.geometry.parent)
        private_directory(args.output.parent)
        lock = verified_json(args.geometry, args.geometry_sha256)
        readers = []
        receipts = []
        for index, route in enumerate(lock["packets"], start=1):
            path = getattr(args, f"receipt_{index}")
            expected = getattr(args, f"receipt_sha256_{index}")
            receipt = verified_json(path, expected)
            fields, actual = verify_return(
                getattr(args, f"packet_{index}"),
                route["manifest_sha256"],
                getattr(args, f"returned_{index}"),
            )
            if receipt != actual:
                raise ValueError("The sealed review return changed or is misrouted")
            readers.append(fields)
            receipts.append(expected)
        print(
            write_json(
                args.output,
                {
                    "geometry_sha256": args.geometry_sha256,
                    "return_receipt_sha256": receipts,
                    "agreement": compare(lock, readers),
                },
            )
        )


if __name__ == "__main__":
    main()
