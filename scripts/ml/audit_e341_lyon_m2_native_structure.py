"""Freeze an exact Lyon spot geometry or parse bounded TIFF directory metadata."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import struct
from pathlib import Path


LOCK_SHA = "51103bdfe3444c9f3d119d6aeedc14135a63464a1266f35da183c4e9df024077"
MAX_IFD_ENTRIES = 512


def require(condition, message):
    if not condition:
        raise ValueError(message)


def hash_file(path):
    from hashlib import file_digest

    require(not path.is_symlink() and path.is_file(), "Expected local regular input")
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path, expected):
    require(hash_file(path) == expected, "Pinned source changed")
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x") as out:
        json.dump(data, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")


def distance2(a, b):
    """Squared distance multiplied by four, in nominal lattice pitch units."""
    return 3 * (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def choose_points(tumor, fibrous):
    near_offsets = ((0, -2), (0, 2), (-1, -1), (-1, 1), (1, -1), (1, 1))
    independent = []
    for own, opposite in ((tumor, fibrous), (fibrous, tumor)):
        local = {}
        for s in own:
            same = sum(distance2(s, p) <= 16 for p in own)
            if same >= 3 and not any(distance2(s, p) <= 16 for p in opposite):
                local[s] = same
        independent.append(local)
    interfaces = []
    for s in tumor:
        for dr, dc in near_offsets:
            f = s[0] + dr, s[1] + dc
            if f not in fibrous:
                continue
            midpoint2 = s[0] + f[0], s[1] + f[1]
            support = [
                sum(distance2((p[0] * 2, p[1] * 2), midpoint2) <= 64 for p in arm)
                for arm in (tumor, fibrous)
            ]
            if min(support) >= 3:
                interfaces.append(
                    ((-min(support), -sum(support), s, f), midpoint2, support)
                )
    for rank, midpoint2, supports in sorted(interfaces):
        guarded = [
            [
                (s, n, distance2((s[0] * 2, s[1] * 2), midpoint2))
                for s, n in points.items()
                if distance2((s[0] * 2, s[1] * 2), midpoint2) >= 256
            ]
            for points in independent
        ]
        choices = [
            (-min(t_n, f_n), -(t_n + f_n), t_d + f_d, t, f, [t_n, f_n], [t_d, f_d])
            for t, t_n, t_d in guarded[0]
            for f, f_n, f_d in guarded[1]
            if distance2(t, f) >= 64
        ]
        if choices:
            pair = min(choices)
            return (
                (rank[2], rank[3]),
                supports,
                (pair[3], pair[4]),
                pair[5],
                pair[6],
                len(interfaces),
                list(map(len, independent)),
            )
    raise ValueError("No fully qualified named pair and separated controls")


def nominal_native_scale(index, native):
    result = []
    for dr, dc in ((0, 2), (1, 1), (1, -1)):
        distances = [
            math.dist(native[k][3:5], native[index[r + dr, c + dc]][3:5])
            for (r, c), k in index.items()
            if (r + dr, c + dc) in index
        ]
        median = statistics.median(distances)
        result.append(
            {
                "geo_grid_direction": [dr, dc],
                "edge_count": len(distances),
                "median_native_pixel_distance": median,
                "scale_um_per_pixel_assuming_nominal_100_um_pitch": 100 / median,
            }
        )
    return result


def select(args, lock):
    from openpyxl import load_workbook

    from scripts.ml.audit_e336_lyon_spot_sidecars import (
        FIBROUS,
        TUMOR,
        labels_and_positions,
        native_positions,
        orientation,
    )

    old = read(args.e336_result, lock["e336_result_sha256"])
    require(
        old["lock_sha256"] == lock["e336_sidecar_join_lock_sha256"],
        "Latest same-section evidence lineage changed",
    )
    evidence = read(args.e329_catalog, lock["e329_catalog_sha256"])
    eligible = set(
        old["capture_candidates_with_adjacent_and_spatially_separated_named_spots"]
    )
    archive = min(
        (
            m
            for m in evidence["head_entries"]
            if m["kind"] == "native_tiff" and m["name"] in eligible
        ),
        key=lambda m: (m["content_length"], m["name"]),
    )
    capture = archive["name"]
    asset = {
        "capture": capture,
        "url": archive["url"],
        "bytes": archive["content_length"],
        "publisher_md5": archive["publisher_md5"],
    }
    require(
        asset == lock["smallest_possible_expected_public_file"],
        "Smallest eligible native file changed",
    )
    receipts = {r["basename"]: r["sha256"] for r in old["source_files"]}
    for name in (
        f"{capture}-annotations.csv.gz",
        f"{capture}-visium_positions.csv.gz",
        "full_resolution_positions.xlsx",
    ):
        require(
            hash_file(args.sidecars / name) == receipts[name],
            "Original sidecar differed from E336 hash",
        )
    labels, geo = labels_and_positions(args.sidecars, capture)
    book = load_workbook(
        args.sidecars / "full_resolution_positions.xlsx",
        read_only=True,
        data_only=True,
        keep_links=False,
    )
    try:
        native = native_positions(book, capture)
    finally:
        book.close()
    require(
        set(labels) == set(geo) == set(native), "Author native spot identity changed"
    )
    orientation(capture, geo, native)
    index = {v[1:3]: k for k, v in geo.items()}
    tumor = {p for p, k in index.items() if labels[k].casefold() in TUMOR}
    fibrous = {p for p, k in index.items() if labels[k].casefold() in FIBROUS}
    (
        endpoints,
        support,
        controls,
        control_support,
        interface_distance,
        candidates,
        eligible_controls,
    ) = choose_points(tumor, fibrous)

    def describe(p):
        k = index[p]
        return {
            "barcode": k,
            "geo_array_xy": list(p),
            "exact_author_name": labels[k],
            "native_workbook_pixel_axis_values": list(native[k][3:5]),
        }

    a, b = [native[index[p]][3:5] for p in endpoints]
    private = {
        "experiment": "E341",
        "asset": asset,
        "exact_near_interface_spots": [describe(p) for p in endpoints],
        "interface_workbook_axis_midpoint": [
            (i + j) / 2 for i, j in zip(a, b, strict=True)
        ],
        "separated_named_controls": [describe(p) for p in controls],
        "native_xy_orientation": "Do not assign workbook pixel_x/pixel_y to delivered TIFF width and height until structure and independent registrations are verified",
    }
    write(args.private_output, private)
    return {
        "experiment": "E341",
        "status": "named_spots_sealed_for_native_structure_only",
        "lock_sha256": LOCK_SHA,
        "exact_asset": asset,
        "interface_candidates_with_at_least_three_named_each_in_2_pitches": candidates,
        "selected_interface_neighbor_distance_nominal_pitches": 1,
        "selected_interface_support_tumor_fibrous_2_pitches": support,
        "each_class_spatially_separated_controls_available_before_interface_guard": eligible_controls,
        "selected_control_same_named_support_2_pitches": control_support,
        "selected_controls_opposite_named_spots_2_pitches": [0, 0],
        "selected_control_distance_from_interface_pitches": [
            x**0.5 / 4 for x in interface_distance
        ],
        "selected_control_pair_spacing_pitches": distance2(*controls) ** 0.5 / 2,
        "private_selection_sha256": hash_file(args.private_output),
        "coordinate_only_native_scale_estimate": nominal_native_scale(index, native),
        "next_exact_structure_range": {
            "start": 0,
            "end_inclusive": 7,
            "bytes": 8,
            "expected_http_status": 206,
        },
        "image_bytes_read": 0,
    }


def byte_range(start, length, file_size):
    require(
        start >= 0 and length > 0 and start + length <= file_size,
        "Requested structural range falls outside exact file",
    )
    return {"start": start, "end_inclusive": start + length - 1, "bytes": length}


def parse_tiff_structure(header, file_size, count=None, directory=None):
    require(len(header) in (8, 16), "Only exact TIFF structural prefixes are accepted")
    require(header[:2] in (b"II", b"MM"), "Unexpected TIFF endian indicator")
    endian = "<" if header[:2] == b"II" else ">"
    kind = struct.unpack_from(endian + "H", header, 2)[0]
    if kind == 43:
        require(
            struct.unpack_from(endian + "HH", header, 4) == (8, 0),
            "Invalid fixed BigTIFF header fields",
        )
        if len(header) == 8:
            require(count is directory is None, "BigTIFF offset still unknown")
            return {
                "kind": "BigTIFF",
                "next_structure_range": byte_range(8, 8, file_size),
            }
        offset = struct.unpack_from(endian + "Q", header, 8)[0]
        minimum, counter, entry, pointer = 16, 8, 20, 8
    else:
        require(
            kind == 42 and len(header) == 8, "Expected classic TIFF or BigTIFF header"
        )
        offset = struct.unpack_from(endian + "I", header, 4)[0]
        minimum, counter, entry, pointer = 8, 2, 12, 4
    require(offset >= minimum, "First directory overlaps classic or BigTIFF header")
    result = {
        "kind": "BigTIFF" if kind == 43 else "classic TIFF",
        "header_byte_order": "little" if endian == "<" else "big",
        "first_ifd_offset": offset,
        "next_structure_range": byte_range(offset, counter, file_size),
    }
    if count is None:
        require(
            directory is None, "Directory body requires independently bounded count"
        )
        return result
    require(len(count) == counter, "Unexpected exact directory count width")
    n = struct.unpack(endian + ("Q" if kind == 43 else "H"), count)[0]
    require(
        0 < n <= MAX_IFD_ENTRIES,
        "First directory count exceeds reviewed structural cap",
    )
    table_range = byte_range(offset + counter, n * entry + pointer, file_size)
    result.update(directory_entries=n, next_structure_range=table_range)
    if directory is None:
        return result
    require(
        len(directory) == table_range["bytes"], "Unexpected bounded directory length"
    )
    tags = {}
    inline_formats = {1: "B", 3: "H", 4: "I", 13: "I", 16: "Q", 18: "Q"}
    tiff_type_bytes = {
        1: 1,
        2: 1,
        3: 2,
        4: 4,
        5: 8,
        6: 1,
        7: 1,
        8: 2,
        9: 4,
        10: 8,
        11: 4,
        12: 8,
        13: 4,
        16: 8,
        17: 8,
        18: 8,
    }
    pointer_format = endian + ("Q" if kind == 43 else "I")
    for i in range(n):
        rec = directory[entry * i : entry * (i + 1)]
        tag, spec, length = struct.unpack_from(
            endian + ("HHQ" if kind == 43 else "HHI"), rec
        )
        require(str(tag) not in tags, "Duplicate first-IFD tag")
        row = {"type_code": spec, "count": length}
        if spec in tiff_type_bytes:
            value_bytes = length * tiff_type_bytes[spec]
            if value_bytes > pointer:
                # This points to an IFD tag's stored value vector, not to an image tile.
                # Its declared span remains scope information and is not dereferenced.
                value_offset = struct.unpack(pointer_format, rec[-pointer:])[0]
                row["declared_external_tag_value_range"] = byte_range(
                    value_offset, value_bytes, file_size
                )
        if spec in inline_formats and tag in {
            256,
            257,
            259,
            262,
            277,
            278,
            284,
            296,
            322,
            323,
        }:
            fmt = inline_formats[spec]
            if length == 1 and struct.calcsize(endian + fmt) <= pointer:
                row["inline_value"] = struct.unpack(
                    endian + fmt, rec[-pointer:][: struct.calcsize(endian + fmt)]
                )[0]
        tags[str(tag)] = row
    sibling = struct.unpack(pointer_format, directory[-pointer:])[0]
    require(
        not sibling or minimum <= sibling < file_size,
        "Next IFD pointer is outside exact archive",
    )
    result.update(
        first_ifd_tags=tags,
        next_sibling_ifd_pointer=sibling,
        next_structure_range=None,
        image_data_decoded=False,
    )
    return result


def exact_blob(path, expected):
    if path is None:
        require(expected is None, "Unexpected digest for missing structure")
        return None
    require(hash_file(path) == expected, "Exact structural read digest changed")
    return path.read_bytes()


def tag_value_tail(structure, tag_bytes, archive_bytes):
    tags = structure["first_ifd_tags"]
    kept = {
        tag: tags[tag]["declared_external_tag_value_range"]
        for tag in ("258", "282", "283", "324", "325")
    }
    lengths = [x["bytes"] for x in kept.values()]
    lo, hi = kept["258"]["start"], kept["325"]["end_inclusive"]
    require(
        lengths == [6, 8, 8, 576, 576]
        and hi + 1 == archive_bytes
        and hi - lo + 1 == sum(lengths)
        and lo
        == structure["first_ifd_offset"] + 2 + 12 * structure["directory_entries"] + 4,
        "IFD external vector span does not match exact EOF metadata",
    )
    require(
        all(
            a["end_inclusive"] + 1 == b["start"]
            for a, b in zip(
                list(kept.values())[:-1], list(kept.values())[1:], strict=True
            )
        ),
        "Declared tag values are no longer adjacent",
    )
    planned = byte_range(lo, hi - lo + 1, archive_bytes)
    if tag_bytes is None:
        return {"next_structure_range": planned}
    require(len(tag_bytes) == planned["bytes"], "Exact tag value range differs")
    endian = "<" if structure["header_byte_order"] == "little" else ">"

    def unpack(tag, form):
        return struct.unpack_from(endian + form, tag_bytes, kept[tag]["start"] - lo)

    bits = unpack("258", "3H")
    xres, yres = [unpack(k, "2I") for k in ("282", "283")]
    offsets, counts = [unpack(k, "144I") for k in ("324", "325")]
    dims = [tags[str(t)]["inline_value"] for t in (256, 257, 322, 323)]
    width, height, tw, th = dims
    stride = tw * 3
    require(
        bits == (8, 8, 8) and all(a > 0 and b > 0 for a, b in (xres, yres)),
        "Bits per sample or rational resolution differ",
    )
    require(
        [tags[str(t)]["inline_value"] for t in (259, 262, 277, 284, 296)]
        == [1, 2, 3, 1, 2],
        "Expected contiguous uncompressed RGB and inch metadata",
    )
    require(
        math.ceil(width / tw) * math.ceil(height / th) == len(offsets) == 144
        and all(c == stride * th for c in counts),
        "Full-padded TIFF tile layout differs",
    )
    require(
        offsets == tuple(8 + i * counts[0] for i in range(len(offsets)))
        and offsets[-1] + counts[-1] == structure["first_ifd_offset"],
        "Absolute tile byte layout fails ordered, contiguous payload boundary",
    )
    return {
        "next_structure_range": None,
        "verified_tag_values_range": planned,
        "native_image_dims_xy": [width, height],
        "tile_dims_xy": [tw, th],
        "tile_grid_count_xy": [math.ceil(width / tw), math.ceil(height / th)],
        "bits_per_sample": bits,
        "pixels_per_inch_rationals_xy": [xres, yres],
        "resolution_tag_um_per_pixel_xy": [
            25_400 * den / num for num, den in (xres, yres)
        ],
        "uncompressed_rgb_tile_byte_layout": {
            "first": offsets[0],
            "last": offsets[-1],
            "per_tile_bytes": counts[0],
            "per_stored_row_bytes": stride,
            "all_tile_payload_precedes_ifd": True,
        },
        "image_data_decoded": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("select", "structure"), required=True)
    for name in (
        "lock",
        "e336-result",
        "e329-catalog",
        "sidecars",
        "private-output",
        "header",
        "ifd-count",
        "directory",
        "tag-values",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=name in {"lock", "output"})
    for name in ("header", "ifd-count", "directory", "tag-values"):
        parser.add_argument(f"--{name}-sha256")
    args = parser.parse_args()
    os.umask(0o077)
    lock = read(args.lock, LOCK_SHA)
    if args.stage == "select":
        result = select(args, lock)
    else:
        parts = [
            exact_blob(getattr(args, n), getattr(args, f"{n}_sha256"))
            for n in ("header", "ifd_count", "directory")
        ]
        require(parts[0] is not None, "First exact TIFF header scope is required")
        archive_bytes = lock["smallest_possible_expected_public_file"]["bytes"]
        result = parse_tiff_structure(
            parts[0],
            lock["smallest_possible_expected_public_file"]["bytes"],
            parts[1],
            parts[2],
        )
        values = exact_blob(args.tag_values, args.tag_values_sha256)
        if parts[2] is not None:
            result.update(tag_value_tail(result, values, archive_bytes))
        else:
            require(values is None, "Exact tag-value span requires verified first IFD")
        result.update(
            experiment="E341", lock_sha256=LOCK_SHA, new_image_payload_bytes_read=0
        )
    write(args.output, result)


if __name__ == "__main__":
    main()
