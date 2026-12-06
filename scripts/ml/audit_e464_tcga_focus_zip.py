"""Pin the public TCGA@Focus archive and read ZIP structure only."""

import argparse
import hashlib
import http.client
import io
import json
import re
import struct
import zipfile
from contextlib import closing
from datetime import timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import unquote, urlsplit
from uuid import UUID


HOST = "zenodo.org"
PUBLISHER = f"https://{HOST}"
FILE_ROUTE = "/api/records/3910757/files/TCGA%40Focus.zip"
CONTENT_ROUTE = FILE_ROUTE + "/content"
PUBLISHER_MD5 = "md5:295ab3858cd72bae812f48b5f45bce6a"
JSON_LIMIT = 65536
DIRECTORY_LIMIT = 8 * 1024**2
EOCD = struct.Struct("<4s4H2IH")
ZIP64_LOCATOR = struct.Struct("<4sIQI")
ZIP64_END = struct.Struct("<4sQ2H2I4Q")
CENTRAL = struct.Struct("<4s6H3I5H2I")
LOCAL = struct.Struct("<4s5H3I2H")
MAX_ARCHIVE_REQUESTS = 4
MAX_ARCHIVE_BYTES = DIRECTORY_LIMIT + EOCD.size + ZIP64_LOCATOR.size + ZIP64_END.size
MANIFEST_SHA = "7ff8a5718917fe00850eb81744b5cacf27620b25"
TARGETS = (
    (
        "TCGA-A1-A0SN-01Z-00-DX1.5E9B85AE-AFB7-41DC-8A1B-BD6DA39B6540",
        "patch_i_30125_j_62305.png",
        "patch_i_28371_j_77887.png",
    ),
    (
        "TCGA-A7-A13G-01Z-00-DX1.C258C545-8C1F-41D4-846F-962A746CBDFB",
        "patch_i_17055_j_7435.png",
        "patch_i_17720_j_8767.png",
    ),
    (
        "TCGA-A7-A6VW-01Z-00-DX1.1BC4790C-DB45-4A3D-9C97-92C92C03FF60",
        "patch_i_21461_j_62515.png",
        "patch_i_13862_j_62459.png",
    ),
)
PATHS = tuple(
    f"{label}/Breast/{slide}/{patch}"
    for slide, out_patch, in_patch in TARGETS
    for label, patch in (("Out of Focus", out_patch), ("In Focus", in_patch))
)
AUTHOR_ROOTS = ("", "TCGA@Focus/", "Image Patches Database/", "TCGA@Focus/Image Patches Database/")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def header(headers, name):
    values = headers.get_all(name, [])
    require(len(values) <= 1, f"Duplicate {name} header")
    return values[0] if values else None


def content_length(headers):
    length = header(headers, "Content-Length")
    require(length is not None and re.fullmatch(r"(?:0|[1-9][0-9]{0,12})", length),
            "Missing or malformed Content-Length")
    return int(length)


def validate_transport(response, status):
    headers = response.headers
    require(response.status == status, f"Expected HTTP {status}, got {response.status}")
    require(header(headers, "Location") is None, "Redirect is outside the pinned transport")
    require(header(headers, "Content-Encoding") in (None, "identity"),
            "Unexpected Content-Encoding")
    require(header(headers, "Transfer-Encoding") is None, "Unexpected Transfer-Encoding")
    return headers


def response_body(response, n):
    body = response.read(n)
    require(len(body) == n, "Truncated body")
    return body


def request(method, route, handle, headers=None):
    require(route in (FILE_ROUTE, CONTENT_ROUTE) and method in ("GET", "HEAD"),
            "Unexpected origin route")
    if route == CONTENT_ROUTE and method == "GET":
        require(headers and "Range" in headers, "Unbounded archive GET prohibited")
    with closing(http.client.HTTPSConnection(HOST, timeout=30)) as conn:
        conn.request(method, route, headers={
            "Accept-Encoding": "identity",
            "User-Agent": "E464-TCGA-Focus-metadata/1",
            **(headers or {}),
        })
        with conn.getresponse() as response:
            return handle(response)


def parse_file_metadata(response):
    headers = validate_transport(response, 200)
    require(header(headers, "Content-Range") is None, "Unexpected file metadata range")
    content_type = header(headers, "Content-Type") or ""
    require(content_type.partition(";")[0] == "application/json", "Expected publisher JSON")
    body_bytes = content_length(headers)
    require(0 < body_bytes <= JSON_LIMIT, "Publisher JSON exceeds the body cap")
    raw = response_body(response, body_bytes)
    source = json.loads(raw)
    require(source.get("key") == "TCGA@Focus.zip"
            and source.get("checksum") == PUBLISHER_MD5
            and source.get("status") == "completed",
            "Publisher file name, checksum, or status changed")
    require(type(source.get("size")) is int and 2**32 < source["size"] <= 30_000_000_000,
            "Unexpected exact archive size")
    version_id = str(UUID(source["version_id"]))
    for link, route in (("self", FILE_ROUTE), ("content", CONTENT_ROUTE)):
        url = urlsplit(source["links"][link])
        require(url.scheme == "https" and url.netloc == HOST and not url.query
                and not url.fragment and unquote(url.path) == unquote(route),
                f"Publisher link {link!r} departs from the reviewed origin route")
    return {
        "archive_length": source["size"],
        "publisher_checksum": PUBLISHER_MD5,
        "publisher_file_version": version_id,
        "publisher_file_metadata_sha256": sha256(raw),
        "publisher_file_metadata_bytes": body_bytes,
        "publisher_file_metadata_url": PUBLISHER + FILE_ROUTE,
        "archive_url": PUBLISHER + CONTENT_ROUTE,
    }


def parse_head(response, size):
    headers = validate_transport(response, 200)
    require(header(headers, "Content-Range") is None and content_length(headers) == size,
            "Archive HEAD disagrees with publisher size")
    require(header(headers, "Accept-Ranges") in (None, "bytes"),
            "Publisher HEAD disallows byte ranges")
    etag = header(headers, "ETag")
    modified = header(headers, "Last-Modified")
    if etag and re.fullmatch(r'"[!#-~]+"', etag):
        return {"header": "ETag", "value": etag, "precondition": "If-Match"}
    date = header(headers, "Date")
    require(modified and date, "Archive HEAD has no strong ETag or usable Last-Modified")
    require(parsedate_to_datetime(date) - parsedate_to_datetime(modified)
            >= timedelta(seconds=60), "Archive date validator is not sufficiently strong")
    return {"header": "Last-Modified", "value": modified,
            "precondition": "If-Unmodified-Since"}


def pin_source():
    source = request("GET", FILE_ROUTE, parse_file_metadata, {"Accept": "application/json"})
    source["validator"] = request("HEAD", CONTENT_ROUTE,
                                  lambda response: parse_head(response, source["archive_length"]))
    return {"experiment": "E464", "author_manifest_git_blob": MANIFEST_SHA,
            "targets_from_manifest": PATHS, **source}


def read_archive_range(response, size, offset, count, validator):
    headers = validate_transport(response, 206)
    content_type = header(headers, "Content-Type") or ""
    require(not content_type.casefold().startswith("multipart/"), "Unexpected multipart range")
    require(header(headers, "Content-Range") == f"bytes {offset}-{offset + count - 1}/{size}"
            and content_length(headers) == count,
            "Archive range, total, or Content-Length differs from pin")
    require(header(headers, validator["header"]) == validator["value"],
            "Archive partial response does not echo the pinned validator")
    return response_body(response, count)


def make_range_fetch(source):
    receipt = []
    bytes_requested = 0
    size = source["archive_length"]
    validator = source["validator"]

    def fetch(offset, count, purpose):
        nonlocal bytes_requested
        require(0 <= offset < offset + count <= size, "Range outside the pinned archive")
        require(len(receipt) < MAX_ARCHIVE_REQUESTS
                and bytes_requested + count <= MAX_ARCHIVE_BYTES,
                "Archive request budget exceeded")
        bytes_requested += count
        body = request(
            "GET", CONTENT_ROUTE,
            lambda response: read_archive_range(response, size, offset, count, validator),
            {"Range": f"bytes={offset}-{offset + count - 1}",
             "If-Range": validator["value"], validator["precondition"]: validator["value"]},
        )
        receipt.append({"purpose": purpose, "range_inclusive": [offset, offset + count - 1],
                        "body_bytes": len(body), "sha256": sha256(body), "status": 206})
        return body

    return fetch, receipt


def read_footer(size, fetch):
    """Use exactly fixed footer records. A commented or extended archive abstains."""
    footer_offset = size - EOCD.size
    require(footer_offset > 0, "Archive is smaller than the fixed ZIP footer")
    footer = fetch(footer_offset, EOCD.size, "fixed_eocd")
    signature, disk, cd_disk, count_disk, count, length, offset, comment = EOCD.unpack(footer)
    require(signature == b"PK\x05\x06" and disk == cd_disk == comment == 0
            and count == count_disk,
            "Missing strict no-comment, single-disk EOCD")
    directory_end = footer_offset
    if count == 0xFFFF or length == 0xFFFFFFFF or offset == 0xFFFFFFFF:
        locator_offset = footer_offset - ZIP64_LOCATOR.size
        locator = fetch(locator_offset, ZIP64_LOCATOR.size, "zip64_locator")
        marker, record_disk, record_offset, total_disks = ZIP64_LOCATOR.unpack(locator)
        require(marker == b"PK\x06\x07" and record_disk == 0 and total_disks == 1
                and 0 < record_offset == locator_offset - ZIP64_END.size,
                "ZIP64 locator does not point to the fixed adjacent EOCD record")
        record = fetch(record_offset, ZIP64_END.size, "fixed_zip64_eocd")
        marker, record_length, _, _, disk, cd_disk, count_disk, n, span, start = ZIP64_END.unpack(record)
        require(marker == b"PK\x06\x06" and record_length == 44 and disk == cd_disk == 0
                and count_disk == n and count in (n, 0xFFFF)
                and length in (span, 0xFFFFFFFF) and offset in (start, 0xFFFFFFFF),
                "ZIP64 EOCD invalid or disagrees with classic EOCD")
        count, length, offset = n, span, start
        directory_end = record_offset
        footer = record + locator + footer
    require(0 < length <= DIRECTORY_LIMIT and 0 < count <= length // CENTRAL.size
            and offset > 0 and offset + length == directory_end,
            "Central directory exceeds the cap or does not end at the validated footer")
    return offset, length, count, footer


def zip64_overrides(extra, ordinary):
    bounds = (0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFF)
    required = [(i, fmt) for i, (value, limit, fmt) in enumerate(
        zip(ordinary, bounds, ("Q", "Q", "Q", "I"), strict=True)) if value == limit]
    cursor, values, found = 0, list(ordinary), False
    while cursor < len(extra):
        require(cursor + 4 <= len(extra), "Truncated ZIP extra header")
        tag, length = struct.unpack_from("<HH", extra, cursor)
        start = cursor + 4
        cursor = start + length
        require(cursor <= len(extra), "Truncated ZIP extra body")
        if tag == 1:
            require(not found, "Duplicate ZIP64 extra item")
            found = True
            if required:
                form = "<" + "".join(fmt for _, fmt in required)
                require(length == struct.calcsize(form), "Ambiguous ZIP64 extra fields")
                for (field, _), value in zip(required, struct.unpack_from(form, extra, start), strict=True):
                    values[field] = value
    require(found or not required, "Missing ZIP64 extra fields")
    return values


class DirectoryView(io.RawIOBase):
    """Expose the received tail at original offsets without allocating the missing prefix."""

    def __init__(self, offset, tail):
        self.offset = offset
        self.tail = tail
        self.position = 0

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        bases = (0, self.position, self.offset + len(self.tail))
        require(0 <= whence < len(bases) and bases[whence] + offset >= 0,
                "Invalid seek in ZIP directory view")
        self.position = bases[whence] + offset
        return self.position

    def read(self, size=-1):
        start = self.position - self.offset
        require(start >= 0, "ZIP read outside the received directory and footer")
        end = len(self.tail) if size < 0 else start + size
        data = self.tail[start:end]
        self.position += len(data)
        return data


def project_directory(directory, footer, count, directory_offset):
    """Project the central index and cross-check its interpretations with zipfile."""
    cursor, members, raw_name_sizes = 0, {}, {}
    while cursor < len(directory):
        require(cursor + CENTRAL.size <= len(directory), "Truncated central header")
        fields = CENTRAL.unpack_from(directory, cursor)
        n_name, n_extra, n_comment, disk = fields[10:14]
        start = cursor + CENTRAL.size
        end_name = start + n_name
        end_extra = end_name + n_extra
        cursor = end_extra + n_comment
        require(fields[0] == b"PK\x01\x02" and cursor <= len(directory) and n_name > 0,
                "Invalid central entry extent or signature")
        _, _, _, flags, method, _, _, crc, compressed, expanded, *_ = fields
        name = directory[start:end_name].decode("utf-8" if flags & 0x800 else "cp437")
        require(name not in members and "\0" not in name and "\\" not in name
                and all(part not in ("", ".", "..") for part in name.removesuffix("/").split("/")),
                "Duplicate, ambiguous or non-canonical archive member path")
        expanded, compressed, local, disk = zip64_overrides(
            directory[end_name:end_extra], (expanded, compressed, fields[-1], disk))
        require(disk == 0 and 0 <= local < directory_offset, "Invalid local member offset")
        members[name] = (local, flags, method, crc, compressed, expanded)
        raw_name_sizes[name] = n_name
    require(len(members) == count, "Incorrect central-directory entry count")
    offsets = sorted(row[0] for row in members.values())
    require(len(set(offsets)) == count, "Duplicate local member offset")
    next_offsets = dict(zip(offsets, [*offsets[1:], directory_offset], strict=True))
    for name, (local, _, _, _, compressed, _) in members.items():
        require(local + LOCAL.size + raw_name_sizes[name] + compressed <= next_offsets[local],
                "Local member minimum envelope overlaps another record")
    with zipfile.ZipFile(DirectoryView(directory_offset, directory + footer)) as archive:
        second = {
            row.filename: (row.header_offset, row.flag_bits,
                           row.compress_type, row.CRC, row.compress_size, row.file_size)
            for row in archive.infolist()
        }
    require(members == second, "ZIP parsers disagree on names, offsets, sizes or CRC")
    return members, next_offsets


def project_targets(members, next_offsets, paths=PATHS):
    folded_names = [(name, name.casefold()) for name in members]
    results, roots = [], set()
    for relative in paths:
        folded = relative.casefold()
        candidates = [name for name, lower in folded_names
                      if lower == folded or lower.endswith("/" + folded)]
        require(len(candidates) == 1, f"Expected one unambiguous exact target: {relative}")
        name = candidates[0]
        require(name.endswith(relative), f"The exact target path case changed: {relative}")
        root = name[:-len(relative)]
        require(root in AUTHOR_ROOTS, f"Unexpected archive root prefix for: {relative}")
        roots.add(root)
        local, flags, method, crc, compressed, expanded = members[name]
        require(flags & ~0x808 == 0 and method in (0, 8) and compressed > 0 and expanded > 0,
                "Unexpected target member format")
        results.append({"archive_member": name, "local_header_offset": local,
                        "next_member_or_directory_offset": next_offsets[local],
                        "member_envelope_upper_bound_bytes": next_offsets[local] - local,
                        "compressed_bytes": compressed, "expanded_bytes": expanded,
                        "crc32": f"{crc:08x}", "compression_method": method, "flags": flags})
    require(len(roots) == 1, "Targets use inconsistent archive root prefixes")
    return results


def scan_source(scope, expected_sha):
    raw = scope.read_bytes()
    require(sha256(raw) == expected_sha, "Source receipt must match the reviewed SHA-256")
    source = json.loads(raw)
    require(source["experiment"] == "E464" and source["publisher_checksum"] == PUBLISHER_MD5
            and source["archive_url"] == PUBLISHER + CONTENT_ROUTE
            and source["publisher_file_metadata_url"] == PUBLISHER + FILE_ROUTE
            and source["author_manifest_git_blob"] == MANIFEST_SHA
            and tuple(source["targets_from_manifest"]) == PATHS,
            "Source receipt differs from the reviewed publisher or target specification")
    require(type(source["archive_length"]) is int and 2**32 < source["archive_length"] <= 30_000_000_000,
            "Source receipt has an implausible archive extent")
    validator = source["validator"]
    require((validator["header"], validator["precondition"]) in
            (("ETag", "If-Match"), ("Last-Modified", "If-Unmodified-Since"))
            and re.fullmatch(r"[ -~]{1,256}", validator["value"]),
            "Source receipt has an invalid archive precondition")
    fetch, receipt = make_range_fetch(source)
    start, length, entries, footer = read_footer(source["archive_length"], fetch)
    directory = fetch(start, length, "central_directory")
    members, next_offsets = project_directory(directory, footer, entries, start)
    targets = project_targets(members, next_offsets)
    return {"experiment": "E464", "status": "directory_metadata_only",
            "source_receipt_sha256": expected_sha, "archive_source": source,
            "archive_requests": receipt, "archive_body_bytes": sum(r["body_bytes"] for r in receipt),
            "central_directory_entries": entries, "central_parser_parity": True,
            "target_entries": targets,
            "target_member_payload_read": False, "source_mpp_and_patch_mapping_verified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pin = commands.add_parser("pin", help="Publisher JSON and archive HEAD only")
    pin.add_argument("--output", type=Path, required=True)
    scan = commands.add_parser("scan", help="Fixed archive footer and directory byte ranges")
    scan.add_argument("--scope", type=Path, required=True)
    scan.add_argument("--scope-sha256", required=True)
    scan.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Receipt output already exists")
    result = pin_source() if args.command == "pin" else scan_source(args.scope, args.scope_sha256)
    raw = (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
    with args.output.open("xb") as output:
        output.write(raw)
    print(sha256(raw), args.output)


if __name__ == "__main__":
    main()
