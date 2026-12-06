"""Build two local, blinded review packets from the frozen E81 native fields."""

from __future__ import annotations

import argparse
import csv
import json
import random
import secrets
from collections import defaultdict
from hashlib import file_digest, sha256
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
from PIL import Image


E81_SHA = "422859dca997950b866c2a62a46c5fcca082f3d7c61ced6dc934c2d1ff7a06bc"
SCORING_UM = 672
TEMPLATE = Path(__file__).with_name("e97_pathologist_review.html")
CSV_FIELDS = (
    "packet_id",
    "reviewer_code",
    "slide_alias",
    "field_alias",
    "gradable",
    "matrix_percent",
    "cellular_stroma_percent",
    "epithelial_nest_percent",
    "narrow_cord_percent",
    "lumen_cleft",
    "geometry_status",
    "pairs_json",
    "comment",
)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def checked_json(path, expected):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != expected:
        raise ValueError(f"Frozen receipt identity changed: {path.name}")
    return json.loads(payload)


def native_view(path, expected, mpp, origin, end, center):
    if sha(path) != expected:
        raise ValueError(f"Native view checksum differs: {path.name}")
    mpp, origin, end, center = map(np.array, (mpp, origin, end, center))
    half = SCORING_UM / 2
    roi = np.r_[(center - half) / mpp - origin, (center + half) / mpp - origin]
    with Image.open(path) as image:
        dim = tuple(end - origin)
        if image.mode != "RGB" or image.size != dim or image.info:
            raise ValueError("Expected a sealed metadata-free RGB native view")
        if np.any(roi[:2] < 0) or np.any(roi[2:] > image.size):
            raise ValueError("The score square leaves native raster coverage")
        checksum = sha256(image.tobytes()).hexdigest()
    return {
        "source": path,
        "source_sha256": expected,
        "rgb_sha256": checksum,
        "width": int(dim[0]),
        "height": int(dim[1]),
        "mpp": mpp.tolist(),
        "roi": roi.tolist(),
        "native_origin": origin.tolist(),
    }


def seal_fields(root):
    registered = checked_json(root / "registered/ready-manifest.json", E81_SHA)
    plan = checked_json(
        root / "request-plan.private.json", registered["request_plan_sha256"]
    )
    receipts = {item["field"]: item for item in registered["fields"]}
    groups = defaultdict(list)
    for row in plan["fields"]:
        f, slot, center = row["field"], row["alias"], row["center_um"]
        sealed = receipts[f]
        if (slot, center) != (sealed["alias"], sealed["center_um"]):
            raise ValueError("Field roster or anchor differs from E81")
        np.testing.assert_allclose(
            np.array(center) - SCORING_UM / 2,
            sealed["core_origin_um"],
            rtol=0,
            atol=1e-8,
        )
        l1 = native_view(
            root / "registered" / f"{f}-original.png",
            sealed["source_sha256"],
            row["l1_mpp"],
            row["l1_origin_xy"],
            row["l1_end_xy"],
            center,
        )
        l2 = native_view(
            Path(row["old_l2_path"]),
            row["old_l2_sha256"],
            row["l2_mpp"],
            row["old_l2_xyxy"][:2],
            row["old_l2_xyxy"][2:],
            center,
        )
        groups[slot].append({"field": f, "detail": l1, "context": l2})
    if (
        len(receipts) != 12
        or len(groups) != 6
        or any(len(fields) != 2 for fields in groups.values())
    ):
        raise ValueError(
            "Expected exactly six matched slide sets with two native fields each"
        )
    if {record["field"] for records in groups.values() for record in records} != set(
        receipts
    ):
        raise ValueError("A source field is missing from the packet")
    return groups


def reader_view(view, path):
    with Image.open(view["source"]) as original:
        # A fresh RGB Pillow object strips metadata without changing pixel bytes.
        Image.frombytes("RGB", original.size, original.tobytes()).save(path)
    with Image.open(path) as sealed:
        if sealed.info or sha256(sealed.tobytes()).hexdigest() != view["rgb_sha256"]:
            raise ValueError("Reader image contains metadata or altered pixels")
    return {
        **{k: view[k] for k in ("width", "height", "mpp", "roi")},
        "image": f"assets/{path.name}",
    }


def build_reader(directory, groups, rng, packet_id):
    directory.mkdir(mode=0o700)
    assets = directory / "assets"
    assets.mkdir(mode=0o700)
    slots, sources = list(groups), set()
    rng.shuffle(slots)
    private, cases = {}, []

    def alias(prefix):
        while True:
            value = f"{prefix}{rng.getrandbits(24):06X}"
            if value not in sources:
                sources.add(value)
                return value

    for slot in slots:
        slide = alias("R")
        entries = list(groups[slot])
        rng.shuffle(entries)
        fields = []
        for entry in entries:
            field = alias("V")
            views = {
                name: reader_view(entry[name], assets / f"{field}-{name}.png")
                for name in ("detail", "context")
            }
            fields.append({"alias": field, **views})
            native = entry["detail"]
            private[field] = {
                "slide": slide,
                "source_slot": slot,
                "source_field": entry["field"],
                "detail_origin_native_xy": native["native_origin"],
                "detail_mpp_xy": native["mpp"],
                "roi_native_xyxy": native["roi"],
                "source_l1_sha256": native["source_sha256"],
                "source_l2_sha256": entry["context"]["source_sha256"],
            }
        cases.append({"alias": slide, "fields": fields})

    marker = "/*PACKET_DATA*/null"
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count(marker) != 1:
        raise ValueError("Reader template interpolation marker changed")
    packet = {
        "schema_version": 1,
        "packet_id": packet_id,
        "cases": cases,
        "columns": CSV_FIELDS,
        "scoring_square_um": SCORING_UM,
    }
    page = template.replace(marker, json.dumps(packet, separators=(",", ":")))
    (directory / "index.html").write_text(page, encoding="utf-8")
    (directory / "README.txt").write_text(
        "Extract this entire folder and open index.html in your browser. The form works offline.\n"
        "Review independently, then return the exported JSON and optional CSV through the agreed private route.\n"
        "The response template also works for manual grades. Use the HTML to capture native polygon geometry.\n",
        encoding="utf-8",
    )
    with (directory / "response-template.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for case in cases:
            for f in case["fields"]:
                writer.writerow(
                    {
                        "packet_id": packet_id,
                        "slide_alias": case["alias"],
                        "field_alias": f["alias"],
                    }
                )
    archive = directory.with_suffix(".zip")
    allowed = ("index.html", "README.txt", "response-template.csv")
    with ZipFile(archive, "x", compression=ZIP_STORED) as zipped:
        for file in sorted(directory.rglob("*")):
            if file.is_file():
                name = str(file.relative_to(directory))
                if name not in allowed and not (
                    file.parent == assets and file.suffix == ".png"
                ):
                    raise ValueError("An unexpected file would leave the blind packet")
                zipped.write(file, name)
    with ZipFile(archive) as zipped:
        if zipped.testzip() is not None or len(zipped.namelist()) != 27:
            raise ValueError("Reader packet is incomplete")
    return private, {
        "archive_sha256": sha(archive),
        "assets": 24,
        "fields": 12,
        "slide_sets": 6,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registered-e81-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(mode=0o700)
    groups = seal_fields(args.registered_e81_root)
    joins, verification = {}, {}
    for slot in ("reader-a", "reader-b"):
        packet_id = secrets.token_hex(12)
        rng = random.Random(secrets.randbits(128))
        joins[packet_id], verification[slot] = build_reader(
            args.output / slot, groups, rng, packet_id
        )
    all_aliases = [
        {*keys, *[field["slide"] for field in keys.values()]} for keys in joins.values()
    ]
    if all_aliases[0] & all_aliases[1]:
        raise ValueError("Both reader packets must use distinct blind aliases")
    private = args.output / "router-private"
    private.mkdir(mode=0o700)
    key = {"schema_version": 1, "e81_registration_sha256": E81_SHA, "packets": joins}
    (private / "key.json").write_text(
        json.dumps(key, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "packets": verification,
                "source_registration_sha256": E81_SHA,
                "router_key_excluded_from_both_packets": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
