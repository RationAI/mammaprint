"""Join official BCARC conventional Visium pathology to one exact spot lattice."""

import argparse
import csv
import gzip
import io
import json
import math
import os
import re
import struct
import zlib
from collections import Counter
from itertools import pairwise
from pathlib import Path

from scripts.ml.audit_e341_lyon_m2_native_structure import (
    choose_points,
    distance2,
    hash_file,
    nominal_native_scale,
    require,
    write,
)


LOCK_SHA = "aa02870e9d9537d4c753d2531b8a0472f798a8856ee8ee585bb9d7c92a2f9dc9"
IMAGE_PREFIX = "https://www.ebi.ac.uk/biostudies/files/S-BIAD3080/"
SEEN_HD = {"P26", "P27", "P29", "P32"}
LABEL_COLS = (
    "",
    "epithelial",
    "immune",
    "stroma",
    "additional_features",
    "single_layer",
)
POSITION_COLS = (
    "barcode",
    "in_tissue",
    "array_row",
    "array_col",
    "pxl_row_in_fullres",
    "pxl_col_in_fullres",
)


def archive_members(tail, chunk, policy):
    start = policy["first_byte"]
    require(
        len(chunk) == policy["last_byte_inclusive"] + 1 - start, "Byte span changed"
    )
    footer = len(tail) - 22
    signature, disk, disk_cd, n_local, n_total, size, offset, comment = (
        struct.unpack_from("<4s4H2LH", tail, footer)
    )
    pos = offset - (policy["zip_length"] - len(tail))
    require(
        signature == b"PK\x05\x06"
        and disk == disk_cd == comment == 0
        and n_local == n_total
        and pos + size == footer
        and pos >= 0,
        "ZIP central directory does not bind to the pinned source file",
    )
    members = {}
    used = []
    for _ in range(n_total):
        values = struct.unpack_from("<4s6H3I5H2I", tail, pos)
        require(values[0] == b"PK\x01\x02", "Bad ZIP directory entry")
        size_name, size_extra, size_comment = values[10:13]
        filename = tail[pos + 46 : pos + 46 + size_name].decode("utf-8")
        pos += 46 + size_name + size_extra + size_comment
        match = re.fullmatch(
            r"pathology_annotations/visium/(P\d{2}_Vis(?:_Rep[12])?)_pathology_annotations\.csv",
            filename,
        )
        if match is None:
            continue
        section = match[1]
        local = values[-1] - start
        require(
            local >= 0 and section not in members, "Wrong conventional range/member"
        )
        local_header = struct.unpack_from("<4s5H3I2H", chunk, local)
        crc, compressed, length = values[7:10]
        require(
            local_header[0] == b"PK\x03\x04"
            and local_header[2:4] == (2, 8)
            and local_header[6:9] == (crc, compressed, length),
            "ZIP local header disagrees with author CRC or lengths",
        )
        nl, el = local_header[-2:]
        begin = local + 30 + nl + el
        end = begin + compressed
        require(
            0 <= local < begin < end <= len(chunk)
            and chunk[local + 30 : local + 30 + nl].decode() == filename,
            "ZIP escaped exact member scope or filename",
        )
        decoded = zlib.decompress(chunk[begin:end], -15)
        require(
            len(decoded) == length and zlib.crc32(decoded) == crc, "ZIP CRC mismatch"
        )
        reader = csv.DictReader(io.StringIO(decoded.decode("utf-8"), newline=""))
        require(
            tuple(reader.fieldnames) == LABEL_COLS, "Unexpected author label columns"
        )
        rows = list(reader)
        require(
            len(rows) == len({row[""] for row in rows})
            and all(row[""] for row in rows),
            "Nonunique source pathology barcodes",
        )
        members[section] = rows
        used.append((local, end))
    used.sort()
    require(
        pos == footer
        and len(members) == 33
        and used[0][0] == 0
        and used[-1][1] == len(chunk)
        and all(a[1] == b[0] for a, b in pairwise(used)),
        "Exact contiguous scope must contain the 33 complete conventional members",
    )
    return members


def spot_role(row):
    if (
        row["single_layer"] == row["epithelial"] == "invasive"
        and row["stroma"] != "fibrous"
    ):
        return "invasive"
    if row["single_layer"] == row["stroma"] == "fibrous" and not row["epithelial"]:
        return "fibrous"
    return None


def source_index(path):
    groups = {}
    for line in path.read_text().splitlines():
        fields = line.split("\t")
        if fields[0] != "File":
            continue
        match = re.match(r"(GSM\d+)_(P\d{2}_Vis(?:_Rep[12])?)_(.+)$", fields[1])
        if match is not None:
            gsm, capture, key = match.groups()
            require(
                key not in groups.setdefault(capture, {}), "Duplicate GEO source row"
            )
            groups[capture][key] = {
                "gsm": gsm,
                "bytes": int(fields[3]),
                "url": f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{gsm[:-3]}nnn/{gsm}/suppl/{fields[1]}",
            }
    return groups


def analyze(args, lock):
    for key, value in lock["pinned_files"].items():
        require(hash_file(getattr(args, key)) == value, f"Pinned input changed: {key}")
    policy = lock["source"]
    headers = args.range_headers.read_text().splitlines()
    require(
        headers[0].startswith("HTTP/1.1 206 ")
        and f"content-range: bytes {policy['first_byte']}-{policy['last_byte_inclusive']}/{policy['zip_length']}"
        in {s.lower() for s in headers},
        "Publisher range response did not establish exact source scope",
    )
    members = archive_members(
        args.zip_tail.read_bytes(), args.annotation_range.read_bytes(), policy
    )
    with args.sample_sheet.open(newline="") as handle:
        roster = {
            row["section_id"]: row
            for row in csv.DictReader(handle)
            if row["data_type"] == "Visium" and row["tissue_type"] == "Primary tumor"
        }
    require(
        set(roster) == set(members), "Publication primary roster and ZIP member differ"
    )
    geo = source_index(args.geo_filelist)
    bia = json.loads(args.bia_index.read_bytes())["items"]
    summary = {}
    ranked = []
    for section, rows in sorted(members.items()):
        donor = roster[section]["donor_id"]
        by_arm = Counter(spot_role(row) for row in rows)
        stroma = Counter(row["stroma"] for row in rows)
        image = [
            f
            for f in bia
            if f["Name"] == f"{section}.ome.tif" and f["Type"] == "aligned H&E image"
        ]
        sidecars = geo.get(section, {})
        expected = (
            "spatial_tissue_positions.csv.gz",
            "spatial_scalefactors_json.json.gz",
        )
        summary[section] = {
            "donor": donor,
            "slide_size": roster[section]["slide_size"],
            "all_annotation_rows": len(rows),
            "invasive": by_arm["invasive"],
            "fibrous": by_arm["fibrous"],
            "stroma_categories": dict(stroma),
            "unique_published_aligned_he": len(image) == 1,
            "both_geo_sidecars_listed": all(key in sidecars for key in expected),
        }
        arm_min = min(by_arm["invasive"], by_arm["fibrous"])
        if (
            roster[section]["slide_size"] == "6.5 mm"
            and donor not in SEEN_HD
            and len(image) == 1
            and all(key in sidecars for key in expected)
            and arm_min >= 3
        ):
            ranked.append(
                (
                    -arm_min,
                    -by_arm["invasive"] - by_arm["fibrous"],
                    donor,
                    section,
                    image[0],
                )
            )
    require(len(ranked) > 0, "No candidate meets locked metadata screen")
    ranked.sort()
    _, _, donor, section, image = ranked[0]
    chosen = {
        "section": section,
        "donor": donor,
        "files": geo[section],
        "image": {"url": IMAGE_PREFIX + image["path"], "bytes": image["Size"]},
    }
    return members[section], {
        "experiment": "E363",
        "protocol_sha256": LOCK_SHA,
        "source_scope": policy,
        "conventional_sections": len(members),
        "distinct_donors": len({d["donor"] for d in summary.values()}),
        "metadata_eligible_ranked_sections": [row[3] for row in ranked],
        "raw_not_in_tissue_filtered": summary,
        "selected": chosen,
        "accepted_archive_range_bytes": args.annotation_range.stat().st_size,
        "image_payload_bytes_read": 0,
    }


def spot_geometry(path, labels):
    with gzip.open(path, "rt", newline="") as stream:
        reader = csv.DictReader(stream)
        require(
            tuple(reader.fieldnames) == POSITION_COLS, "Unexpected GEO position schema"
        )
        rows = list(reader)
    coords = {}
    index = {}
    for row in rows:
        key = row["barcode"]
        site = int(row["array_row"]), int(row["array_col"])
        require(key not in coords and site not in index, "Nonunique exact GEO lattice")
        coords[key] = (site, int(row["in_tissue"]))
        index[site] = tuple(int(row[field]) for field in POSITION_COLS[-2:])
    require(
        len(coords) == 4992
        and {k for k, (_, tissue) in coords.items() if tissue == 1}
        == {row[""] for row in labels}
        and all(tissue in (0, 1) for _, tissue in coords.values()),
        "Original expert barcodes differ from exact in-tissue barcode set",
    )
    classified = [(coords[row[""]][0], spot_role(row)) for row in labels]
    arms = [
        {site for site, got in classified if got == label}
        for label in ("invasive", "fibrous")
    ]
    adjacent, support, separated, same, to_mid, qualified_edges, own = choose_points(
        *arms
    )
    actual_pixels = math.dist(*(index[s] for s in adjacent))
    adjacent_distance = 0.5 * math.sqrt(distance2(*adjacent))
    require(adjacent_distance == 1, "No exact one-pitch adjacency")
    directions = nominal_native_scale(
        {site: site for site in index},
        {site: (0, 0, 0, *yx) for site, yx in index.items()},
    )
    return {
        "original_coordinate_rows": len(rows),
        "in_tissue_coordinates": len(classified),
        "eligible_in_tissue_by_role": dict(
            zip(("invasive", "fibrous"), map(len, arms), strict=True)
        ),
        "qualified_one_pitch_interfaces": qualified_edges,
        "isolated_same_role_centers": own,
        "chosen_interface_array_row_col": adjacent,
        "chosen_controls_array_row_col": separated,
        "chosen_interface_geo_fullres_xy": [index[s][::-1] for s in adjacent],
        "chosen_controls_geo_fullres_xy": [index[s][::-1] for s in separated],
        "interface_local_named_support_by_role": support,
        "separated_local_named_support_by_role": same,
        "adjacent_measured_fullres_distance_px": actual_pixels,
        "adjacent_array_pitches": adjacent_distance,
        "separated_controls_to_interface_pitches": [math.sqrt(d) / 4 for d in to_mid],
        "separated_controls_pair_pitches": math.sqrt(distance2(*separated)) / 2,
        "nominal_100_um_calibration_from_exact_lattice": directions,
        "geo_fullres_centers_are_native_tiff_registered": False,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "annotation-range",
        "range-headers",
        "zip-tail",
        "sample-sheet",
        "geo-filelist",
        "bia-index",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--positions", type=Path)
    parser.add_argument("--scales", type=Path)
    args = parser.parse_args()
    require(hash_file(args.lock) == LOCK_SHA, "Source policy changed")
    lock = json.loads(args.lock.read_bytes())
    rows, result = analyze(args, lock)
    if args.positions or args.scales:
        files = result["selected"]["files"]
        for key, path in (
            ("spatial_tissue_positions.csv.gz", args.positions),
            ("spatial_scalefactors_json.json.gz", args.scales),
        ):
            require(
                path
                and path.name == files[key]["url"].rsplit("/", 1)[-1]
                and path.stat().st_size == files[key]["bytes"],
                "Exact selected GEO asset changed",
            )
            files[key]["sha256"] = hash_file(path)
        result["coordinate_only_eligibility"] = spot_geometry(args.positions, rows)
        result["official_geo_scales"] = json.loads(
            gzip.decompress(args.scales.read_bytes())
        )
    write(args.output, result)


if __name__ == "__main__":
    main()
