"""Read only the exact public ACROBAT validation ZIP64 index."""

from __future__ import annotations

import argparse
import http.client
import json
import re
from collections import Counter
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

from scripts.ml import audit_e464_tcga_focus_zip as zipmeta
from scripts.ml import audit_e481_staged_acrobat_documents as snd


ROOT = Path(__file__).resolve().parents[2] / "outputs/mask-error-driven-loop-20261205"
ORIGIN = "api.researchdata.se"
ORIGIN_ROUTE = "/dataset/2022-190-1/1/file/data/valid.zip"
CARRIER = "ki.open.care.snd.se"
CARRIER_PATH_SHA = "3784c7be245b0ec0a892a7c468be079675c0ec8a91edd597fa71045b174dfdfe"
HEAD_SHA = "212d078b4bd313c006836429c8dda4b134a1ee63467a7d49868e07a61ccdccc7"
TAIL_SHA = "7b2d7ce2f594b7ed345f1ef3566f68093df05b625a7e044c6c0014d05e7d4415"
LISTING_SHA = "cf6399c7836190174565dd23f3efc8357e7d127303d5dd55df1e570574781906"
CASES_SHA = "be7a093f3e734ca1f9f610e54dff4922d14051fa52b537773f715a4eea343035"
SIZE = 23_401_027_210
COUNT = 201
DIRECTORY_BYTES = 19_962
SENTINEL = 0xFFFFFFFF
TAIL_OFFSET = SIZE - zipmeta.EOCD.size
LOCATOR_OFFSET = TAIL_OFFSET - zipmeta.ZIP64_LOCATOR.size
RECORD_OFFSET = LOCATOR_OFFSET - zipmeta.ZIP64_END.size
DIRECTORY_OFFSET = RECORD_OFFSET - DIRECTORY_BYTES
RANGES = (
    ("ZIP64 locator", LOCATOR_OFFSET, zipmeta.ZIP64_LOCATOR.size),
    ("ZIP64 end record", RECORD_OFFSET, zipmeta.ZIP64_END.size),
    ("central directory", DIRECTORY_OFFSET, DIRECTORY_BYTES),
)
BODY_CAP = sum(n for _, _, n in RANGES)
BINARY = {
    "application/zip",
    "application/x-zip-compressed",
    "application/octet-stream",
    "binary/octet-stream",
}
require, sha256, header = zipmeta.require, zipmeta.sha256, zipmeta.header


def previous_observations():
    raw_head = (ROOT / "e494-acrobat-public-zip-head.json").read_bytes()
    raw_tail = (ROOT / "e494-acrobat-zip-tail-result.json").read_bytes()
    require(
        sha256(raw_head) == HEAD_SHA and sha256(raw_tail) == TAIL_SHA,
        "Historical HEAD or tail receipt changed",
    )
    head, tail = json.loads(raw_head), json.loads(raw_tail)
    footer = zipmeta.EOCD.pack(
        b"PK\x05\x06", 0, 0, COUNT, COUNT, DIRECTORY_BYTES, SENTINEL, 0
    )
    require(
        head["method"] == "HEAD"
        and head["request_count"] == 2
        and head["body_bytes_read"] == 0
        and head["official_origin"]["http"] == 302
        and head["carrier"]["http"] == 200
        and head["carrier"]["content_length"] == tail["public_zip_length"] == SIZE
        and head["carrier"]["advertises_byte_ranges"]
        and head["carrier_path_sha256"]
        == tail["carrier_path_sha256"]
        == CARRIER_PATH_SHA
        and tail["http"] == 206
        and tail["body_bytes_read"] == len(footer)
        and tail["requested_range"] == f"bytes={TAIL_OFFSET}-{SIZE - 1}"
        and tail["exact_range_headers"]
        and tail["exact_uncommented_eocd"]
        and tail["tail_sha256"] == sha256(footer)
        and tail["classic_eocd"]
        == {
            "record_count": COUNT,
            "directory_bytes": DIRECTORY_BYTES,
            "directory_start_or_zip64_sentinel": SENTINEL,
            "needs_zip64": True,
        },
        "The fixed single-disk EOCD cannot be reconstructed from the prior receipt",
    )
    return footer


def owner_index(listing, crosswalk):
    entries, length = snd.validation_index(
        snd.secure.read_private(listing, LISTING_SHA, limit=10_301)
    )
    owner = json.loads(snd.secure.read_private(crosswalk, CASES_SHA, limit=20_000))
    names = {
        r["exact_archive_member"]: r["uncompressed_TIFF_member_bytes"]
        for r in entries.values()
    }
    rows = owner["case_rows"]
    candidates = {
        r["exact_archive_member"]: r["uncompressed_TIFF_member_bytes"] for r in rows
    }
    require(
        owner["experiment"] == "E481"
        and owner["source_body_sha256s"]["valid_zip_listing.txt"] == LISTING_SHA
        and len(rows) == len(candidates) == 6
        and all(
            r["catalogue_set_token"] == "val" and r["catalogue_stain"] == "HE"
            for r in rows
        )
        and all(names.get(name) == n for name, n in candidates.items())
        and len(names) == COUNT - 1
        and sum(names.values()) == length == 24_898_544_190
        and sum(candidates.values()) == 838_262_060,
        "The exact six cases or published 200-member index changed",
    )
    return names, candidates


def reply_headers(response, status):
    require(response.status == status, f"Expected HTTP {status}, got {response.status}")
    return response.headers


def carrier_route(response, expected_path_sha):
    h = reply_headers(response, 302)
    location = header(h, "Location")
    require(
        isinstance(location, str)
        and 0 < len(location) <= 8192
        and all(0x21 <= ord(c) <= 0x7E and c != "\\" for c in location),
        "Unexpected origin redirect framing",
    )
    route = urlsplit(location)
    require(
        route.scheme == "https"
        and route.netloc == CARRIER
        and not route.query
        and not route.fragment
        and "?" not in location
        and "#" not in location
        and route.path.startswith("/")
        and sha256(route.path.encode("ascii")) == expected_path_sha,
        "Origin did not bind the exact queryless carrier and encoded path",
    )
    return route.path


def carrier_head(response):
    h = reply_headers(response, 200)
    require(
        header(h, "Location") is None
        and header(h, "Content-Range") is None
        and zipmeta.content_length(h) == SIZE
        and header(h, "Accept-Ranges") == "bytes"
        and (header(h, "Content-Type") or "").partition(";")[0].strip().lower()
        in BINARY,
        "Carrier HEAD differs from the original archive size, range or media scope",
    )
    etag = header(h, "ETag")
    return etag if etag and re.fullmatch(r'"[!#-~]+"', etag) else None


def range_body(response, offset, count, etag):
    h = reply_headers(response, 206)
    require(
        header(h, "Location") is None
        and header(h, "Content-Encoding") in (None, "identity")
        and header(h, "Transfer-Encoding") is None
        and header(h, "Content-Range") == f"bytes {offset}-{offset + count - 1}/{SIZE}"
        and zipmeta.content_length(h) == count
        and not (header(h, "Content-Type") or "").casefold().startswith("multipart/")
        and (etag is None or header(h, "ETag") == etag),
        "Partial response does not match the exact bound before its body",
    )
    return zipmeta.response_body(response, count)


def request(host, method, route, handle, headers=None):
    with closing(http.client.HTTPSConnection(host, timeout=30)) as conn:
        conn.request(
            method,
            route,
            headers={
                "Accept-Encoding": "identity",
                "User-Agent": "E494-ACROBAT-ZIP64-index/1",
                **(headers or {}),
            },
        )
        with conn.getresponse() as response:
            return handle(response)


def validate_locator(raw):
    sig, disk, pointer, disks = zipmeta.ZIP64_LOCATOR.unpack(raw)
    require(
        (sig, disk, pointer, disks) == (b"PK\x06\x07", 0, RECORD_OFFSET, 1),
        "ZIP64 locator is not a single-disk pointer to the adjacent fixed record",
    )


def validate_record(raw):
    sig, length, _, needed, disk, index_disk, disk_count, count, span, start = (
        zipmeta.ZIP64_END.unpack(raw)
    )
    require(
        sig == b"PK\x06\x06"
        and length == 44
        and needed >= 45
        and disk == index_disk == 0
        and disk_count == count == COUNT
        and span == DIRECTORY_BYTES
        and start == DIRECTORY_OFFSET
        and start + span == RECORD_OFFSET,
        "ZIP64 end record does not match the adjacent fixed directory extent",
    )


def reconcile(directory, footer, names, candidates):
    members, _ = zipmeta.project_directory(directory, footer, COUNT, DIRECTORY_OFFSET)
    require(
        set(members) == set(names) | {"valid/"}
        and members["valid/"][-1] == 0
        and all(members[name][-1] == n for name, n in names.items())
        and all(members[name][-2] > 0 for name in names)
        and all(names.get(name) == n for name, n in candidates.items()),
        "Archive names or uncompressed TIFF byte lengths disagree with the SND index",
    )
    methods = {0: "stored", 8: "deflate"}

    def modes(scope):
        return dict(
            Counter(
                methods.get(members[name][2], f"other_method_{members[name][2]}")
                for name in scope
            )
        )

    def stored_unencrypted(scope):
        return sum(
            members[name][2] == 0
            and members[name][1] & ~(0x8 | 0x800) == 0
            and members[name][-2] == members[name][-1]
            for name in scope
        )

    return {
        "directory_entries": len(members),
        "published_TIFF_names_and_lengths_verified": len(names),
        "E481_candidate_names_and_lengths_verified": len(candidates),
        "all_TIFF_compression_modes": modes(names),
        "six_case_TIFF_compression_modes": modes(candidates),
        "all_TIFF_stored_unencrypted_length_matches": stored_unencrypted(names),
        "six_case_TIFF_stored_unencrypted_length_matches": stored_unencrypted(
            candidates
        ),
        "six_case_members_potentially_addressable_after_separate_local_header_check": stored_unencrypted(
            candidates
        ),
        "verified_TIFF_header_ranges": 0,
    }


def audit(
    names, candidates, classic, *, transport=request, carrier_sha=CARRIER_PATH_SHA
):
    route = transport(
        ORIGIN, "HEAD", ORIGIN_ROUTE, lambda r: carrier_route(r, carrier_sha)
    )
    etag = transport(CARRIER, "HEAD", route, carrier_head)
    accepted = []

    def fetch(expected):
        purpose, offset, size = RANGES[len(accepted)]
        require(purpose == expected, "Unexpected ZIP64 request order")
        headers = {"Range": f"bytes={offset}-{offset + size - 1}"}
        if etag is not None:
            headers.update({"If-Match": etag, "If-Range": etag})
        raw = transport(
            CARRIER, "GET", route, lambda r: range_body(r, offset, size, etag), headers
        )
        accepted.append(
            {
                "purpose": purpose,
                "inclusive_range": [offset, offset + size - 1],
                "body_bytes": len(raw),
                "body_sha256": sha256(raw),
                "http": 206,
            }
        )
        return raw

    locator = fetch("ZIP64 locator")
    validate_locator(locator)
    record = fetch("ZIP64 end record")
    validate_record(record)
    directory = fetch("central directory")
    result = reconcile(directory, record + locator + classic, names, candidates)
    return {
        "experiment": "E494",
        "status": "index_only_verified",
        "official_and_carrier_HEAD_body_bytes": 0,
        "carrier_path_sha256": carrier_sha,
        "carrier_strong_ETag_available": etag is not None,
        "public_ZIP_bytes": SIZE,
        "accepted_body_bytes": sum(r["body_bytes"] for r in accepted),
        "range_receipts": accepted,
        "TIFF_member_or_local_ZIP_header_body_requests": 0,
        **result,
    }


def proposal():
    previous_observations()
    return {
        "experiment": "E494",
        "scope": "public_validation_zip64_index_only",
        "origin": f"https://{ORIGIN}{ORIGIN_ROUTE}",
        "carrier": CARRIER,
        "carrier_path_sha256": CARRIER_PATH_SHA,
        "head_requests": 2,
        "body_bytes_max": BODY_CAP,
        "ranges": [
            [name, f"bytes={start}-{start + n - 1}"] for name, start, n in RANGES
        ],
        "TIFF_member_or_local_ZIP_header_body_requests": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--proposal", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--listing", type=Path)
    parser.add_argument("--crosswalk", type=Path)
    args = parser.parse_args()
    if args.execute and (args.listing is None or args.crosswalk is None):
        parser.error("--execute requires the pinned --listing and --crosswalk")
    if args.proposal:
        result = proposal()
    else:
        old = previous_observations()
        names, candidates = owner_index(args.listing, args.crosswalk)
        result = audit(names, candidates, old)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
