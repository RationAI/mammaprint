"""Verify bounded TIFF metadata and plan fixed public P13 regions without RGB."""

import argparse
import hashlib
import json
import math
import os
import statistics
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from itertools import pairwise
from pathlib import Path
from urllib.request import Request, build_opener

from scripts.ml.acquire_e336_lyon_sidecars import NoRedirect
from scripts.ml.audit_e341_lyon_m2_native_structure import (
    byte_range,
    hash_file,
    parse_tiff_structure,
    require,
    write,
)


LOCK_SHA = "599b041ba544eae503e5fd338f96b5b164f7367d0c9b13839c4733ecf6ae4f83"
NUMBERS = {1: "B", 3: "H", 4: "I", 5: "II", 13: "I", 16: "Q", 18: "Q"}


class Source:
    def __init__(self, lock, raw, *, acquire):
        self.lock = lock
        self.raw = raw
        self.acquire = acquire
        self.requests = []
        self.attempted = 0
        self.opener = build_opener(NoRedirect()) if acquire else None
        self.size = lock["native_length"]

    def head(self, key):
        name = f"{key}.head.json"
        path = self.raw / name
        url = self.lock[f"{key}_url"]
        size = self.lock[f"{key.removesuffix('_canonical')}_length"]
        if self.acquire and not path.exists():
            request = Request(
                url, method="HEAD", headers={"Accept-Encoding": "identity"}
            )
            with self.opener.open(request, timeout=18) as reply:
                result = {
                    "url": reply.url,
                    "status": reply.status,
                    "content_length": int(reply.headers.get("Content-Length", "-1")),
                    "accept_ranges": reply.headers.get("Accept-Ranges"),
                }
            write(path, result)
        result = json.loads(path.read_bytes())
        require(
            result["url"] == url
            and result["status"] == 200
            and result["content_length"] == size,
            "HEAD does not match exact publisher metadata",
        )
        return result

    def read(self, span, purpose):
        lo, hi, size = (span[k] for k in ("start", "end_inclusive", "bytes"))
        require(
            size == hi - lo + 1 and 0 <= lo <= hi < self.size,
            "Invalid structural interval",
        )
        self.attempted += size
        require(
            self.attempted <= self.lock["native_maximum_structural_attempted_bytes"],
            "Structural byte budget exhausted",
        )
        path = self.raw / f"r{len(self.requests) + 1:02d}-{lo}-{hi}.bin"
        receipt = path.with_suffix(".json")
        url = self.lock["native_canonical_url"]
        expected = f"bytes {lo}-{hi}/{self.size}"
        if self.acquire and not path.exists() and not receipt.exists():
            with tempfile.TemporaryDirectory(dir=self.raw) as work:
                root = Path(work)
                output, headers = root / "body", root / "headers"
                subprocess.run(
                    [
                        "curl",
                        "--ipv4",
                        "--fail",
                        "--silent",
                        "--show-error",
                        "--max-time",
                        "18",
                        "--max-filesize",
                        str(size),
                        "--header",
                        "Accept-Encoding: identity",
                        "--range",
                        f"{lo}-{hi}",
                        "--dump-header",
                        str(headers),
                        "--output",
                        str(output),
                        url,
                    ],
                    check=True,
                )
                response = headers.read_text().splitlines()
                fields = dict(
                    line.lower().split(": ", 1) for line in response if ": " in line
                )
                require(
                    response[0].split()[1] == "206"
                    and fields.get("content-range") == expected
                    and fields.get("content-length") == str(size)
                    and fields.get("content-encoding", "identity") == "identity",
                    "Exact structural 206 response failed",
                )
                data = output.read_bytes()
            require(len(data) == size, "Truncated TIFF structural data")
            with path.open("xb") as stream:
                stream.write(data)
            write(
                receipt,
                {
                    "status": 206,
                    "content_range": expected,
                    "sha256": hashlib.sha256(data).hexdigest(),
                },
            )
        data = path.read_bytes()
        meta = json.loads(receipt.read_bytes())
        require(
            len(data) == size
            and meta
            == {
                "status": 206,
                "content_range": expected,
                "sha256": hashlib.sha256(data).hexdigest(),
            },
            "Accepted structural-range receipt mismatch",
        )
        self.requests.append(span | meta | {"purpose": purpose})
        return data


class Directory:
    def __init__(self, source):
        self.source = source
        self.header = source.read(byte_range(0, 8, source.size), "base TIFF header")
        parsed = parse_tiff_structure(self.header, source.size)
        self.big = parsed["kind"] == "BigTIFF"
        if self.big:
            self.header += source.read(
                parsed["next_structure_range"], "BigTIFF first pointer"
            )
        self.root = parse_tiff_structure(self.header, source.size)["first_ifd_offset"]
        self.endian = "<" if self.header[:2] == b"II" else ">"
        self.counter = 8 if self.big else 2
        self.entry = 20 if self.big else 12
        self.pointer = 8 if self.big else 4

    def open(self, offset, level):
        pointer = struct.pack(self.endian + ("Q" if self.big else "I"), offset)
        fake_header = self.header[: -self.pointer] + pointer
        parsed = parse_tiff_structure(fake_header, self.source.size)
        count = self.source.read(parsed["next_structure_range"], f"IFD {level} count")
        parsed = parse_tiff_structure(fake_header, self.source.size, count)
        require(
            5 <= parsed["directory_entries"] <= 80, "Unexpected number of TIFF entries"
        )
        directory = self.source.read(
            parsed["next_structure_range"], f"IFD {level} entries and sibling pointer"
        )
        parsed = parse_tiff_structure(fake_header, self.source.size, count, directory)
        inlines = {}
        for i in range(parsed["directory_entries"]):
            entry = directory[i * self.entry : (i + 1) * self.entry]
            tag = struct.unpack_from(self.endian + "H", entry)[0]
            inlines[tag] = entry[-self.pointer :]
        return parsed, inlines

    def value(self, directory, tag, *, maximum, default=None):
        parsed, inlines = directory
        info = parsed["first_ifd_tags"].get(str(tag))
        if info is None and default is not None:
            return default
        require(
            info is not None and 1 <= info["count"] <= maximum,
            "Missing or oversized TIFF tag",
        )
        count, kind = info["count"], info["type_code"]
        span = info.get("declared_external_tag_value_range")
        raw = (
            self.source.read(span, f"structural TIFF tag {tag} values")
            if span
            else inlines[tag]
        )
        if kind == 2:
            return raw[:count].rstrip(b"\0")
        return struct.unpack_from(self.endian + NUMBERS[kind] * count, raw)

    def layer(self, directory, index, *, read_subifds=True):
        def val(tag, *, maximum=1, default=None):
            return self.value(directory, tag, maximum=maximum, default=default)

        x, y = val(256)[0], val(257)[0]
        w, h = val(322)[0], val(323)[0]
        columns, rows = (x + w - 1) // w, (y + h - 1) // h
        n = columns * rows
        require(0 < n <= 2048, "Unexpected tile array size")
        offsets, counts = val(324, maximum=n), val(325, maximum=n)
        require(len(offsets) == len(counts) == n, "Incomplete TIFF tile vectors")
        require(
            val(258, maximum=3) == (8, 8, 8)
            and val(277) == (3,)
            and val(262) == (2,)
            and val(284, default=(1,)) == (1,)
            and val(274, default=(1,)) == (1,),
            "Expected oriented interleaved eight-bit RGB",
        )
        require(
            all(
                o >= self.pointer and c > 0 and o + c <= self.source.size
                for o, c in zip(offsets, counts, strict=True)
            ),
            "Tile index exceeds archive bounds",
        )
        return {
            "level": index,
            "dimensions_xy": [x, y],
            "tile_size_xy": [w, h],
            "tile_grid_xy": [columns, rows],
            "tile_offsets": offsets,
            "tile_bytecounts": counts,
            "compression_code": val(259)[0],
            "predictor_code": val(317, default=(1,))[0],
            "subifds": val(330, maximum=16, default=()) if read_subifds else (),
            "ifd_offset": directory[0]["first_ifd_offset"],
            "next_ifd_offset": directory[0]["next_sibling_ifd_pointer"],
        }


def native_geometry(source, *, base_only=False):
    tif = Directory(source)
    root = tif.open(tif.root, 0)
    levels = [tif.layer(root, 0, read_subifds=False)]
    tags = root[0]["first_ifd_tags"]
    xml, vector = (tags[str(k)] for k in (270, 330))
    a, b = (tag["declared_external_tag_value_range"] for tag in (xml, vector))
    require(
        xml["type_code"] == 2
        and vector["type_code"] in (4, 13, 16, 18)
        and a["end_inclusive"] + 1 == b["start"]
        and b["end_inclusive"] + 1 == source.size,
        "Expected adjacent exact OME XML and SubIFD vectors at EOF",
    )
    combined = source.read(
        byte_range(a["start"], a["bytes"] + b["bytes"], source.size),
        "contiguous EOF OME XML and SubIFD pointers",
    )
    ome = combined[: a["bytes"]].rstrip(b"\0")
    offsets = struct.unpack(
        tif.endian + NUMBERS[vector["type_code"]] * vector["count"],
        combined[a["bytes"] :],
    )
    levels[0]["subifds"] = offsets
    require(
        len(offsets) == len(set(offsets)) and tif.root not in offsets,
        "TIFF SubIFD tree contains duplicates",
    )
    for level, offset in enumerate(() if base_only else offsets, start=1):
        row = tif.layer(tif.open(offset, level), level)
        require(
            all(
                a < b
                for a, b in zip(
                    row["dimensions_xy"], levels[-1]["dimensions_xy"], strict=True
                )
            ),
            "Expected strictly coarser TIFF levels",
        )
        require(
            set(row["subifds"]).issubset(offsets[level:]),
            "An unexpected nested SubIFD leaves the indexed pyramid",
        )
        levels.append(row)
    require(
        all(row["next_ifd_offset"] in {0, *offsets} for row in levels),
        "Unaccounted-for TIFF sibling image",
    )
    attrs = ET.fromstring(ome).find(".//{*}Pixels").attrib
    native = levels[0]["dimensions_xy"]
    require(
        [int(attrs[f"Size{axis}"]) for axis in "XY"] == native
        and all(attrs[f"PhysicalSize{axis}Unit"] == "µm" for axis in "XY"),
        "No compatible physical OME/native metadata",
    )
    spacing = [float(attrs[f"PhysicalSize{axis}"]) for axis in "XY"]
    require(
        all(math.isfinite(x) and 0 < x < 5 for x in spacing),
        "Unexpected OME pixel spacing",
    )
    resolutions = (
        None
        if base_only
        else [tif.value(root, key, maximum=1, default=()) for key in (282, 283, 296)]
    )
    tiles = sorted(
        (o, o + c)
        for row in levels
        for o, c in zip(row["tile_offsets"], row["tile_bytecounts"], strict=True)
    )
    require(
        all(a[1] <= b[0] for a, b in pairwise(tiles)),
        "Declared image tile payloads overlap",
    )
    require(
        not any(
            a["start"] < t[1] and t[0] <= a["end_inclusive"]
            for a in source.requests
            for t in tiles
        ),
        "A metadata request intersects image tile bytes",
    )
    return {
        "levels": levels,
        "pyramid_tile_vectors_verified": not base_only,
        "ome_spacing_um_xy": spacing,
        "ome_dimensions_xy": native,
        "tiff_xy_resolution_and_unit": resolutions,
        "tiff_kind": root[0]["kind"],
        "verified_payload_disjoint_ranges": len(source.requests),
        "image_tile_payload_read_bytes": 0,
    }


def plan(native, previous, size_um):
    row = native["levels"][0]
    dims, tile, grid = (
        row[k] for k in ("dimensions_xy", "tile_size_xy", "tile_grid_xy")
    )
    pair = previous["chosen_interface_geo_fullres_xy"]
    centers = [
        tuple((a + b) / 2 for a, b in zip(*pair, strict=True)),
        *previous["chosen_controls_geo_fullres_xy"],
    ]
    fields = []
    ids = set()
    for role, center in zip(
        ("interface", "invasive_control", "fibrous_control"), centers, strict=True
    ):
        radius = [size_um / 2 / mpp for mpp in native["ome_spacing_um_xy"]]
        start = [math.floor(c + 0.5 - r) for c, r in zip(center, radius, strict=True)]
        stop = [math.ceil(c + 0.5 + r) for c, r in zip(center, radius, strict=True)]
        require(
            all(
                0 <= lo < hi <= length
                for lo, hi, length in zip(start, stop, dims, strict=True)
            ),
            "A sealed region lies outside the TIFF identity candidate",
        )
        field_ids = [
            ty * grid[0] + tx
            for ty in range(start[1] // tile[1], (stop[1] - 1) // tile[1] + 1)
            for tx in range(start[0] // tile[0], (stop[0] - 1) // tile[0] + 1)
        ]
        fields.append(
            {"role": role, "source_bounds_xyxy": [*start, *stop], "tile_ids": field_ids}
        )
        ids.update(field_ids)
    ordered = sorted(
        (row["tile_offsets"][i], row["tile_bytecounts"][i], i) for i in ids
    )
    return {
        "side_um": size_um,
        "fields": fields,
        "tile_count": len(ids),
        "compressed_rgb_bytes": sum(n for _, n, _ in ordered),
        "ranges": [
            {"start": o, "end_inclusive": o + n - 1, "bytes": n, "native_tile_id": i}
            for o, n, i in ordered
        ],
        "candidate_tiff_identity_subject_to_rgb_verification": True,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("lock", "e363", "raw", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--acquire", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--base-only", action="store_true")
    args = parser.parse_args()
    require(hash_file(args.lock) == LOCK_SHA, "P13 source geometry lock changed")
    lock = json.loads(args.lock.read_bytes())
    require(
        hash_file(args.e363) == lock["e363_coordinate_receipt_sha256"],
        "P13 coordinate-only seal changed",
    )
    previous = json.loads(args.e363.read_bytes())
    require(
        previous["selected"]["image"]
        == {"url": lock["native_index_url"], "bytes": lock["native_length"]},
        "Exact capture index mapping changed",
    )
    require(
        not args.resume or args.acquire,
        "A continuation requires an explicit acquisition flag",
    )
    if args.acquire and not args.resume:
        args.raw.mkdir(mode=0o700)
    source = Source(lock, args.raw, acquire=args.acquire)
    hea = {key: source.head(key) for key in ("native_canonical", "author_preview")}
    geometry = native_geometry(source, base_only=args.base_only)
    spot_geometry = previous["coordinate_only_eligibility"]
    nominal = statistics.median(
        x["scale_um_per_pixel_assuming_nominal_100_um_pitch"]
        for x in spot_geometry["nominal_100_um_calibration_from_exact_lattice"]
    )
    result = {
        "experiment": "E367",
        "protocol_sha256": LOCK_SHA,
        "exact_publisher_head": hea,
        "native_structure": geometry,
        "requests": source.requests,
        "accepted_native_structural_response_bytes": source.attempted,
        "absolute_scanner_calibration_independently_verified": False,
        "native_identity_to_geo_fullres_independently_verified": False,
        "nominal_100_um_lattice_spacing": nominal,
        "ome_spacing_vs_nominal_lattice_fraction_xy": [
            abs(x / nominal - 1) for x in geometry["ome_spacing_um_xy"]
        ],
        "e363_frozen_core_only_candidate": plan(geometry, spot_geometry, 217.5),
        "e363_frozen_512_um_candidate_cost_only": plan(geometry, spot_geometry, 512),
        "e363_frozen_model_context_candidate": plan(geometry, spot_geometry, 1344),
        "author_preview_bytes_read": 0,
    }
    write(args.output, result)


if __name__ == "__main__":
    main()
