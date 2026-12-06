"""Derive local E111 point-capture viewers without modifying the E110 packets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image


SIZE = (1344, 1344)
TEMPLATE = Path(__file__).with_name("e111_point_review.html")
TEMPLATE_FILES = (
    "fields.csv",
    "marks.csv",
    "review_status.csv",
    "ungradable_regions.csv",
    "README.md",
)
HEADERS = {
    "fields.csv": (
        "field_id",
        "image_file",
        "width_px",
        "height_px",
        "mpp_x",
        "mpp_y",
        "nominal_full_area_mm2",
    ),
    "marks.csv": (
        "field_id",
        "x_native_px",
        "y_native_px",
        "category",
        "mimic_type",
        "notes",
    ),
    "review_status.csv": (
        "field_id",
        "review_status",
        "viable_appearing_tissue_pct",
        "qc_notes",
    ),
    "ungradable_regions.csv": ("field_id", "region_kind", "polygon_xy_json", "reason"),
}
OPERATOR_GUIDE = """# Point capture viewer

Open `index.html` from this reader's folder. Keep the `images` folder alongside it.

Choose a field and a tool. Click a candidate centroid to mark it. Drag a rectangle around ungradable support and enter a reason beside the saved rectangle. Choose the field's review status even when it contains zero marks. Use the existing `README.md` for the review definitions.

Use **Save draft** before closing the viewer. Use **Restore draft** inside this same packet to continue. Drafts and exports download to the browser's selected destination. Keep them with this reader's private return files.

After all fields are assessed, enter your assigned reader code. Export all three CSV files and the reader-code receipt. Keep the existing `fields.csv` alongside the three completed CSVs for the separate intake seal. The reader-code receipt associates the local export with your code. The intake operator uses your independent attestation to seal the return.
"""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def locked(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if path.is_symlink() or sha256(data) != expected:
        raise ValueError(f"Pinned E110 packet asset differs: {path.name}")
    return data


def owner_only(folder: Path) -> bool:
    return (
        folder.is_dir()
        and not folder.is_symlink()
        and folder.stat().st_mode & 0o077 == 0
    )


def csv_rows(data: bytes, filename: str) -> list[dict]:
    csv_file = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""))
    if tuple(csv_file.fieldnames or ()) != HEADERS[filename]:
        raise ValueError(f"E110 template columns differ: {filename}")
    return list(csv_file)


def packet_fields(original: dict, aliases: list[str]) -> list[dict]:
    for filename in ("marks.csv", "ungradable_regions.csv"):
        if csv_rows(original[filename], filename):
            raise ValueError(
                "Build the derived folders from the empty sealed reader packets"
            )
    status = csv_rows(original["review_status.csv"], "review_status.csv")
    if status != [
        dict.fromkeys(HEADERS["review_status.csv"], "") | {"field_id": alias}
        for alias in aliases
    ]:
        raise ValueError("The sealed review status roster differs")
    expected = [
        {
            "field_id": alias,
            "image_file": f"images/{alias}.png",
            "width_px": "1344",
            "height_px": "1344",
            "mpp_x": "0.2427974",
            "mpp_y": "0.2427974",
            "nominal_full_area_mm2": "0.10648455",
        }
        for alias in aliases
    ]
    if csv_rows(original["fields.csv"], "fields.csv") != expected:
        raise ValueError(
            "The sealed field geometry, alias order or calibration differs"
        )
    return [
        {
            "id": row["field_id"],
            "image": row["image_file"],
            "width": int(row["width_px"]),
            "height": int(row["height_px"]),
            "mppX": float(row["mpp_x"]),
        }
        for row in expected
    ]


def build_packet(
    source: Path, target: Path, route: dict, decoded_sources: dict, template: str
) -> dict:
    if not owner_only(source) or not owner_only(source / "images"):
        raise ValueError("The original packet and its images must remain owner-only")
    stored_hashes = route["files_sha256"]
    roster = route["roster"]
    aliases = [row["field_id"] for row in roster]
    if aliases != [f"{target.name[-1].upper()}{index:02}" for index in range(1, 13)]:
        raise ValueError(
            "Expected the locked reader-specific aliases in their original order"
        )
    original = {
        name: locked(source / name, stored_hashes[name]) for name in TEMPLATE_FILES
    }
    locked(source / "index.html", stored_hashes["index.html"])
    fields = packet_fields(original, aliases)
    target.mkdir(mode=0o700)
    (target / "images").mkdir(mode=0o700)
    for name, raw in original.items():
        (target / name).write_bytes(raw)
    for field, row in zip(fields, roster, strict=True):
        name = field["image"]
        native = decoded_sources[row["native_source_ordinal"]]
        raw = locked(source / name, stored_hashes[name])
        with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
            if (
                image.mode != "RGB"
                or image.size != SIZE
                or image.info
                or sha256(image.tobytes()) != native["native_rgb_sha256"]
            ):
                raise ValueError("The sealed PNG's decoded native RGB differs")
        if sha256(raw) != native["reviewer_image_sha256"]:
            raise ValueError("Encoded E110 PNG differs from its source registration")
        target_png = target / name
        target_png.write_bytes(raw)
        if target_png.read_bytes() != raw:
            raise ValueError("The derived packet PNG is not byte-identical to E110")
    fingerprint = sha256(json.dumps(stored_hashes, sort_keys=True).encode())
    packet = {"id": target.name, "fingerprint": fingerprint, "fields": fields}
    (target / "index.html").write_text(
        template.replace("__PACKET_DATA__", json.dumps(packet)), encoding="utf-8"
    )
    (target / "VIEWER.md").write_text(OPERATOR_GUIDE, encoding="utf-8")
    return {
        "field_count": len(fields),
        "copied_templates_and_reference_sha256": {
            name: sha256(value) for name, value in original.items()
        },
        "derived_viewer_sha256": sha256((target / "index.html").read_bytes()),
        "verified_native_rgb_pngs": len(fields),
    }


def build(source_root: Path, router_sha256: str, output: Path) -> None:
    if output.exists() or not owner_only(output.parent) or not owner_only(source_root):
        raise ValueError(
            "Use a new child directory within a private local output parent"
        )
    if output.resolve().is_relative_to(source_root.resolve()):
        raise ValueError(
            "Choose a separate output directory outside the sealed E110 packets"
        )
    if not re.fullmatch(r"[a-f0-9]{64}", router_sha256):
        raise ValueError("Supply the pinned E110 private router digest")
    router = json.loads(
        locked(source_root / "router-private/key.private.json", router_sha256)
    )
    native = {
        row["native_source_ordinal"]: row for row in router["protected_source_map"]
    }
    if set(native) != set(range(1, 13)) or set(router["packets"]) != {
        "reader-a",
        "reader-b",
    }:
        raise ValueError("Expected the frozen E110 two-reader native registry")
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count("__PACKET_DATA__") != 1:
        raise ValueError("The offline viewer needs one roster placeholder")
    with TemporaryDirectory(prefix=".e111-packets-", dir=output.parent) as temp:
        stage = Path(temp) / "derived"
        stage.mkdir(mode=0o700)
        receipts = {
            name: build_packet(
                source_root / name,
                stage / name,
                router["packets"][name],
                native,
                template,
            )
            for name in ("reader-a", "reader-b")
        }
        receipt = {
            "experiment": "E111",
            "original_e110_router_sha256": router_sha256,
            "viewer_template_sha256": sha256(template.encode()),
            "readers": receipts,
            "annotations_created": False,
            "external_release": False,
        }
        (stage / "verification.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--router-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    build(args.source_root, args.router_sha256, args.output)


if __name__ == "__main__":
    main()
