"""Read exact Lyon M5 TIFF metadata and the GEO scale factors without image payloads."""

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import struct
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


LOCK_SHA = "e7297837fd76debdaec4f96b6f046c3bad85a306c01033ea0bb0231a9bc909fa"


def stage_tiff(fetch, file_size, allowed_tail):
    lead = fetch(byte_range(0, 8, file_size))
    structure = parse_tiff_structure(lead, file_size)
    if structure["kind"] == "BigTIFF":
        lead += fetch(structure["next_structure_range"])
        structure = parse_tiff_structure(lead, file_size)
    if structure["first_ifd_offset"] < file_size - allowed_tail:
        raise ValueError("The first IFD is outside the authorized TIFF metadata tail")
    count = fetch(structure["next_structure_range"])
    structure = parse_tiff_structure(lead, file_size, count)
    directory = fetch(structure["next_structure_range"])
    structure = parse_tiff_structure(lead, file_size, count, directory)
    require(
        structure["kind"] == "classic TIFF"
        and structure["next_sibling_ifd_pointer"] == 0,
        "Expected a single classic TIFF directory",
    )
    tags = structure["first_ifd_tags"]
    dims = [tags[str(t)]["inline_value"] for t in (256, 257, 322, 323)]
    width, height, tw, th = dims
    require(min(dims) > 0 and "330" not in tags, "Expected one valid image level")
    require(
        [tags[str(t)]["inline_value"] for t in (259, 262, 277, 284, 296)]
        == [1, 2, 3, 1, 2],
        "Expected uncompressed interleaved RGB with inch resolution unit",
    )
    grid = [math.ceil(width / tw), math.ceil(height / th)]
    ntiles = math.prod(grid)
    payload_per_tile = tw * th * 3
    require(
        structure["first_ifd_offset"] == 8 + ntiles * payload_per_tile,
        "Exact file position does not match the calculated RGB payload end",
    )
    typed = {
        258: (3, "3H"),
        282: (5, "2I"),
        283: (5, "2I"),
        324: (4, f"{ntiles}I"),
        325: (4, f"{ntiles}I"),
    }
    endian = "<" if structure["header_byte_order"] == "little" else ">"
    past_table = structure["first_ifd_offset"] + len(count) + len(directory)
    values = {}
    for tag, (kind, form) in typed.items():
        taginfo = tags[str(tag)]
        span = taginfo["declared_external_tag_value_range"]
        require(
            taginfo["type_code"] == kind
            and span["bytes"] == struct.calcsize(endian + form)
            and span["start"] == past_table,
            "Required arrays must be exact, sequential structural values after the directory",
        )
        values[tag] = struct.unpack(endian + form, fetch(span))
        past_table = span["end_inclusive"] + 1
    require(past_table == file_size, "Tag value arrays do not account for exact EOF")
    require(values[258] == (8, 8, 8), "Expected eight-bit channels")
    require(
        all(num > 0 and den > 0 for num, den in (values[282], values[283])),
        "Invalid resolution rationals",
    )
    require(
        values[324] == tuple(8 + tile * payload_per_tile for tile in range(ntiles))
        and all(count == payload_per_tile for count in values[325]),
        "Declared arrays do not match uncompressed full-padded RGB tiles",
    )
    return structure | {
        "native_dims_xy": [width, height],
        "tile_dims_xy": [tw, th],
        "tile_grid_count_xy": grid,
        "tile_count": ntiles,
        "bits_per_sample": values[258],
        "xy_resolution_tag_pixels_per_inch": [values[282], values[283]],
        "xy_resolution_tag_implied_um_per_pixel": [
            25400 * den / num for num, den in (values[282], values[283])
        ],
        "raw_rgb_layout": {
            "first": 8,
            "last_tile_start": values[324][-1],
            "per_tile_bytes": payload_per_tile,
            "per_stored_row_bytes": 3 * tw,
        },
        "verified_image_level_count": 1,
    }


def fetch_exact(opener, item, span=None):
    size = item["compressed_bytes"]
    expected_bytes = span["bytes"] if span else size
    headers = {"Accept-Encoding": "identity"}
    if span:
        headers["Range"] = f"bytes={span['start']}-{span['end_inclusive']}"
    with opener.open(Request(item["url"], headers=headers), timeout=30) as reply:
        require(reply.url == item["url"], "Unexpected source URL")
        require(
            reply.headers.get("Content-Encoding", "identity") == "identity",
            "Unexpected HTTP content encoding",
        )
        require(
            reply.headers.get("Content-Length") == str(expected_bytes),
            "Unexpected Content-Length",
        )
        if span:
            lo, hi = span["start"], span["end_inclusive"]
            require(
                reply.status == 206
                and reply.headers.get("Content-Range") == f"bytes {lo}-{hi}/{size}",
                "Exact Range response was rejected",
            )
        else:
            require(
                reply.status == 200 and reply.headers.get("Content-Range") is None,
                "Unexpected scale response",
            )
        value = reply.read(expected_bytes)
    require(len(value) == expected_bytes, "Truncated exact response")
    return value


def acquire(lock, raw):
    opener = build_opener(NoRedirect())
    archive = lock["native_tiff"]
    max_bytes = archive["accepted_body_cap_bytes"]
    seen = []

    def fetch(span):
        require(
            sum(x["bytes"] for x in seen) + span["bytes"] <= max_bytes,
            "TIFF metadata cap reached",
        )
        value = fetch_exact(opener, archive, span)
        seen.append(span | {"sha256": hashlib.sha256(value).hexdigest()})
        with (raw / f"tiff-{len(seen):02}.bin").open("xb") as stream:
            stream.write(value)
        return value

    structure = stage_tiff(fetch, archive["compressed_bytes"], max_bytes)
    scale_bytes = fetch_exact(opener, lock["geo_scale"])
    with gzip.GzipFile(fileobj=io.BytesIO(scale_bytes)) as stream:
        metadata = stream.read(1025)
    require(len(metadata) <= 1024, "GEO metadata expansion exceeds bound")
    scale = json.loads(metadata)
    require(
        set(scale)
        == {
            "spot_diameter_fullres",
            "fiducial_diameter_fullres",
            "tissue_hires_scalef",
            "tissue_lowres_scalef",
        }
        and all(
            isinstance(v, (int, float)) and math.isfinite(v) and v > 0
            for v in scale.values()
        ),
        "Unexpected exact GEO scales",
    )
    with (raw / "scale.json.gz").open("xb") as stream:
        stream.write(scale_bytes)
    return {
        "experiment": lock["experiment"],
        "lock_sha256": LOCK_SHA,
        "native_tiff": archive
        | structure
        | {
            "accepted_structural_bytes": sum(x["bytes"] for x in seen),
            "ordered_structural_ranges": seen,
        },
        "geo_scale": lock["geo_scale"]
        | {
            "values": scale,
            "compressed_sha256": hashlib.sha256(scale_bytes).hexdigest(),
        },
        "hires_preview_body_bytes_read": 0,
        "native_image_payload_bytes_read": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for param in ("lock", "scratch", "output"):
        parser.add_argument(f"--{param}", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    require(hash_file(args.lock) == LOCK_SHA, "Source or structural read scope changed")
    lock = json.loads(args.lock.read_bytes())
    args.scratch.mkdir(mode=0o700)
    write(args.output, acquire(lock, args.scratch))


if __name__ == "__main__":
    main()
