"""Validate already acquired Ternopil ZIP metadata and tally eligible H&E fields."""

import argparse
import hashlib
import io
import json
import re
import struct
import zipfile
import zlib
from collections import Counter
from email.parser import BytesParser
from pathlib import Path


STEM = "dataset_images_AHIHCI/"
SOURCE_SHA = "f5040a310cc414e3d3f8f20b3354df7423f945f2e9d8c2d5c7be29fa3b8dd11d"
SCOPE_SHA = "073744306f3153e9e7f9433994ea63b91aa88613b004a202566aad8ecc446315"
DIRECTORY_SCOPE_SHA = "e5be1287d5e92b2d2acde8bfa24728c4a826ac734f308f714737b7098e675877"
METADATA_URL = "https://zenodo.org/api/records/21487212/files/dataset_images_AHIHCI.zip"
CONTENT_URL = f"{METADATA_URL}/content"
ARCHIVE_LENGTH = 518528624
LAST_MODIFIED = "Wed, 22 Jul 2026 14:21:49 GMT"
CENTRAL_HEADER = struct.Struct("<4s6H3I5H2I")
LOCAL_HEADER = struct.Struct("<4s5H3I2H")
EOCD = struct.Struct("<4s4H2LH")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pinned(path, expected):
    raw = path.read_bytes()
    require(sha(raw) == expected, f"Unexpected digest for {path.name}")
    return raw


def response(cache, alias, start, end, suffix="bin"):
    status, _, values = (cache / f"{alias}.headers").read_bytes().partition(b"\r\n")
    header = BytesParser().parsebytes(values)
    n = end - start + 1
    require(
        status.split()[1] == b"206"
        and header.get_all("Content-Range") == [f"bytes {start}-{end}/{ARCHIVE_LENGTH}"]
        and header.get_all("Content-Length") == [str(n)]
        and header.get("Content-Encoding", "identity") == "identity"
        and header.get("Last-Modified") in (None, LAST_MODIFIED)
        and header.get("Location") is None,
        f"Unexpected partial-content headers for {alias}",
    )
    raw = (cache / f"{alias}.{suffix}").read_bytes()
    require(len(raw) == n, f"Wrong body length for {alias}")
    return raw


def central_projection(directory, footer, directory_offset):
    """Independently reconcile a fixed-format directory parser with zipfile."""
    cursor, members = 0, {}
    while cursor < len(directory):
        fields = CENTRAL_HEADER.unpack_from(directory, cursor)
        name_n, extra_n, comment_n = fields[10:13]
        local = fields[-1]
        name_start = cursor + CENTRAL_HEADER.size
        name = directory[name_start : name_start + name_n].decode("utf-8")
        cursor = name_start + name_n + extra_n + comment_n
        require(
            fields[0] == b"PK\x01\x02"
            and fields[13] == 0
            and cursor <= len(directory)
            and 0 <= local < directory_offset
            and name not in members,
            "Invalid central-directory entry",
        )
        members[name] = (local, fields[3], fields[4], *fields[7:10])
    with zipfile.ZipFile(io.BytesIO(directory + footer)) as archive:
        second = {
            item.filename: (
                item.header_offset + directory_offset,
                item.flag_bits,
                item.compress_type,
                item.CRC,
                item.compress_size,
                item.file_size,
            )
            for item in archive.infolist()
        }
    require(members == second, "ZIP parsers disagree on names, offsets or checksums")
    return members


def unpack_json(raw, central_name, n_compressed, n_expanded, crc):
    fields = LOCAL_HEADER.unpack_from(raw)
    name_n, extra_n = fields[-2:]
    start = LOCAL_HEADER.size + name_n + extra_n
    require(
        fields[0] == b"PK\x03\x04"
        and fields[2:4] == (0, 8)
        and fields[6:9] == (crc, n_compressed, n_expanded)
        and raw[LOCAL_HEADER.size : LOCAL_HEADER.size + name_n].decode("utf-8")
        == central_name
        and extra_n == 0
        and start + n_compressed == len(raw)
        and 0 < n_expanded <= 8192,
        "Local ZIP header does not match the authorized JSON member",
    )
    decoder = zlib.decompressobj(-15)
    decoded = decoder.decompress(raw[start:], n_expanded + 1)
    require(
        decoder.eof
        and not decoder.unused_data
        and not decoder.unconsumed_tail
        and len(decoded) == n_expanded
        and zlib.crc32(decoded) == crc,
        "JSON deflate stream failed its complete-member CRC",
    )
    return decoded


def attachment(members, next_local_offset, expected, permit_case_only):
    matches = [name for name in members if name.casefold() == expected.casefold()]
    require(len(matches) == 1, "Image inventory name is missing or ambiguous")
    official = matches[0]
    require(
        official == expected
        or (
            permit_case_only and official == expected.replace("_mask.png", "_MASK.png")
        ),
        "Attachment path changed beyond the known case-only mask suffix",
    )
    offset, flags, compression, crc, compressed, expanded = members[official]
    envelope_bytes = next_local_offset[offset] - offset
    require(
        flags == 0
        and envelope_bytes == LOCAL_HEADER.size + len(official.encode()) + compressed,
        "Attachment does not have a tightly bounded local envelope",
    )
    return {
        "archive_member": official,
        "archive_envelope_range_inclusive": [offset, next_local_offset[offset] - 1],
        "archive_envelope_bytes": envelope_bytes,
        "compressed_bytes": compressed,
        "expanded_bytes": expanded,
        "compression": compression,
        "crc32": f"{crc:08x}",
        "exact_case_sensitive_match_to_json": official == expected,
    }


def case_projection(record, case, members, next_local_offset):
    require(record["case_id"] == case, "Case JSON identifier changed")
    images = [row for row in record["images"] if row["stain_type"] == "H&E"]
    require(
        len(images) == 1 and images[0]["mask_type"] == "tumor_cells",
        "Unexpected H&E reference rows",
    )
    row = images[0]
    expect_image = f"images/{case}/ID{case}_H&E_1.jpg"
    expect_mask = f"masks/{case}/ID{case}_H&E_1_mask.png"
    require(
        row["file_path"] == expect_image and row["mask_path"] == expect_mask,
        "Case JSON H&E linkage changed",
    )
    image = attachment(members, next_local_offset, STEM + expect_image, False)
    mask = attachment(members, next_local_offset, STEM + expect_mask, True)
    status = record["tumor_profile"]["invasion_type"]
    description = record["tumor_profile"]["histological_type"].casefold()
    require(
        (
            status == "invasive"
            and "invasive" in description
            and "metastatic" not in description
        )
        or (status == "metastatic" and "metastatic" in description),
        "Diagnosis field and reported invasion status disagree",
    )
    magnification = row["magnification"]
    require(magnification in ("x10", "x20"), "Unexpected H&E magnification")
    return {
        "public_case_alias": f"ID{case}",
        "author_invasion_status": status,
        "author_he_magnification": magnification,
        "metadata_eligible_for_primary_512um_context": status == "invasive"
        and magnification == "x10",
        "he_image_inventory": image,
        "he_mask_inventory": mask,
        "he_mask_kind": row["mask_type"],
    }


def execute(args):
    scope = json.loads(pinned(args.json_scope, SCOPE_SHA))
    prior = json.loads(pinned(args.directory_scope, DIRECTORY_SCOPE_SHA))
    source = json.loads(pinned(args.cache / "file-metadata.json", SOURCE_SHA))
    require(
        source["links"]["self"] == METADATA_URL
        and source["links"]["content"] == scope["content_url"] == CONTENT_URL
        and source["size"] == scope["object_length"] == ARCHIVE_LENGTH
        and source["checksum"] == prior["official_file_checksum"]
        and source["version_id"] == prior["official_file_version_id"],
        "Publisher identity and exact file extent differ",
    )
    footer = response(args.cache, "eocd", *prior["eocd_range_inclusive"])
    directory = response(
        args.cache, "directory", *prior["central_directory_range_inclusive"]
    )
    signature, disk, disk_cd, n_local, n_total, size, offset, comment = EOCD.unpack(
        footer
    )
    require(
        sha(footer) == prior["eocd_sha256"]
        and sha(directory) == scope["central_directory_sha256"]
        and signature == b"PK\x05\x06"
        and disk == disk_cd == comment == 0
        and offset == prior["central_directory_range_inclusive"][0]
        and size == len(directory)
        and offset + size == ARCHIVE_LENGTH - EOCD.size,
        "EOCD and exact directory do not bind",
    )
    members = central_projection(directory, footer, offset)
    require(
        len(members) == n_local == n_total == scope["central_directory_entries"],
        "Wrong member count",
    )
    offsets = sorted(row[0] for row in members.values())
    require(len(set(offsets)) == len(offsets), "Non-unique local member offsets")
    next_local_offset = dict(zip(offsets, [*offsets[1:], offset], strict=True))
    cases, total = [], 0
    for name, lo, hi, compressed, expanded, crc in scope["members_in_case_order"]:
        match = re.fullmatch(r"ID(00(?:0[1-9]|1[01]))\.json", name)
        require(
            match is not None, "Scope contains a file other than an exact case JSON"
        )
        central_name = STEM + name
        require(
            members[central_name] == (lo, 0, 8, crc, compressed, expanded),
            "JSON directory scope mismatch",
        )
        require(
            next_local_offset[lo] == hi + 1,
            "JSON range crosses the next member",
        )
        raw = response(args.cache, name, lo, hi, suffix="blob")
        total += len(raw)
        decoded = unpack_json(raw, central_name, compressed, expanded, crc)
        require(
            decoded == (args.cache / name).read_bytes(),
            "Independent expanded JSON disagrees",
        )
        record = case_projection(
            json.loads(decoded), match[1], members, next_local_offset
        )
        record["json_sha256"] = sha(decoded)
        cases.append(record)
    require(
        len(cases) == 11 and total == scope["total_member_bytes"],
        "Wrong exact JSON body accounting",
    )
    eligible = [
        row for row in cases if row["metadata_eligible_for_primary_512um_context"]
    ]
    ranked = sorted(
        eligible,
        key=lambda r: (
            r["he_image_inventory"]["archive_envelope_bytes"]
            + r["he_mask_inventory"]["archive_envelope_bytes"],
            r["public_case_alias"],
        ),
    )
    smallest = ranked[:4]
    return {
        "experiment": "E397",
        "status": "verified_metadata_only",
        "zip_content_url": CONTENT_URL,
        "file_metadata_sha256": SOURCE_SHA,
        "file_version_id": source["version_id"],
        "publisher_checksum_reported_not_full_archive_verified": source["checksum"],
        "object_length": ARCHIVE_LENGTH,
        "range_etag_exposed": False,
        "directory_parser_independent_parity": True,
        "json_scope_sha256": SCOPE_SHA,
        "case_rows": cases,
        "he_magnification_counts": dict(
            Counter(r["author_he_magnification"] for r in cases)
        ),
        "invasion_status_counts": dict(
            Counter(r["author_invasion_status"] for r in cases)
        ),
        "metadata_eligible_primary_cases": len(eligible),
        "inexact_mask_case_suffix_rows": sum(
            not r["he_mask_inventory"]["exact_case_sensitive_match_to_json"]
            for r in cases
        ),
        "candidate_order_rule": "Ascending combined JPEG + PNG local ZIP envelope bytes, ties by ascending public case alias. Use metadata eligible cases only. Order favors low transfer size and does not use any pixels, annotations or scores.",
        "ordered_metadata_eligible_primary_cases": [
            r["public_case_alias"] for r in ranked
        ],
        "provisional_candidate_order": [r["public_case_alias"] for r in smallest],
        "provisional_candidate_total_jpeg_png_envelope_bytes": sum(
            r[arm]["archive_envelope_bytes"]
            for r in smallest
            for arm in ("he_image_inventory", "he_mask_inventory")
        ),
        "pixel_data_retrieved_or_verified": False,
        "eocd_body_bytes": len(footer),
        "directory_body_bytes": len(directory),
        "case_json_envelope_and_payload_bytes": total,
        "total_zip_bytes": len(footer) + len(directory) + total,
        "official_metadata_bytes": prior["official_file_metadata_bytes"],
        "image_mask_or_model_payload_bytes": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "directory-scope", "json-scope", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = execute(args)
    with args.output.open("x") as output:
        output.write(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
