"""Verify exact P22 conventional Visium TIFF root and OME metadata."""

import argparse
import json
import os
import statistics
import struct
import subprocess
import tempfile
from pathlib import Path

from scripts.ml import audit_e367_p13_native_structure as baseline
from scripts.ml.audit_e341_lyon_m2_native_structure import (
    hash_file,
    read,
    require,
    write,
)


LOCK_SHA = "60c689b59061758fc3c88743249cdb258c93c17c045fb3aaab46ccd059071435"


class PinnedStructuralRanges:
    def __init__(self, lock, raw, acquire):
        self.lock = lock
        self.raw = raw
        self.acquire = acquire
        self.size = lock["native_length"]
        self.requests = []
        self.attempted = 0
        self.failed_range = None

    def accept(self, output, headers, expected, size):
        lines = headers.read_text().strip().splitlines()
        response = {
            name.lower(): value.strip()
            for line in lines[1:]
            for name, delimiter, value in [line.partition(":")]
            if delimiter
        }
        require(
            lines[0].split()[1] == "206"
            and sum(line.startswith("HTTP/") for line in lines) == 1
            and response.get("content-range") == expected
            and response.get("content-length") == str(size)
            and response.get("content-encoding", "identity") == "identity"
            and response.get("etag") == self.lock["native_expected_etag"]
            and output.stat().st_size == size,
            "Exact structural 206 response or archive ETag changed",
        )

    def read(self, span, purpose):
        lo, hi, size = (span[key] for key in ("start", "end_inclusive", "bytes"))
        require(
            0 <= lo <= hi < self.size and size == hi - lo + 1,
            "Invalid structural interval",
        )
        self.attempted += size
        require(
            self.attempted <= self.lock["native_maximum_structural_attempted_bytes"],
            "Structural request cap exceeded",
        )
        name = f"r{len(self.requests) + 1:02d}-{lo}-{hi}"
        doc, artifact = self.raw / f"{name}.json", self.raw / f"{name}.bin"
        expected = f"bytes {lo}-{hi}/{self.size}"
        self.failed_range = span | {"purpose": purpose}
        if self.acquire:
            require(
                not (artifact.exists() or doc.exists()),
                "Fresh acquisition requires empty scope",
            )
            with tempfile.TemporaryDirectory(dir=self.raw) as path:
                root = Path(path)
                output, headers = root / "body.bin", root / "headers.txt"
                proc = subprocess.run(
                    [
                        "curl",
                        "--noproxy",
                        "*",
                        "--ipv4",
                        "--fail",
                        "--silent",
                        "--show-error",
                        "--proto",
                        "=https",
                        "--max-redirs",
                        "0",
                        "--retry",
                        "0",
                        "--connect-timeout",
                        "15",
                        "--max-time",
                        "40",
                        "--max-filesize",
                        str(size),
                        "--header",
                        "Accept-Encoding: identity",
                        "--header",
                        f"If-Match: {self.lock['native_expected_etag']}",
                        "--range",
                        f"{lo}-{hi}",
                        "--dump-header",
                        str(headers),
                        "--output",
                        str(output),
                        self.lock["native_canonical_url"],
                    ],
                    capture_output=True,
                    check=False,
                    text=True,
                )
                require(
                    proc.returncode == 0,
                    proc.stderr.strip() or "Structural transport failed",
                )
                self.accept(output, headers, expected, size)
                artifact.write_bytes(output.read_bytes())
            write(
                doc,
                {
                    "status": 206,
                    "etag": self.lock["native_expected_etag"],
                    "content_range": expected,
                    "sha256": hash_file(artifact),
                },
            )
        receipt = json.loads(doc.read_bytes())
        require(
            artifact.stat().st_size == size
            and receipt
            == {
                "status": 206,
                "etag": self.lock["native_expected_etag"],
                "content_range": expected,
                "sha256": hash_file(artifact),
            },
            "Cached structural receipt, bytes or source ETag changed",
        )
        self.requests.append(
            span | receipt | {"purpose": purpose, "file": artifact.name}
        )
        self.failed_range = None
        return artifact.read_bytes()


def independent_root(scope, geometry):
    """Interpret cached TIFF tile vectors without the structural parser."""
    data = {
        (r["start"], r["bytes"]): (scope.raw / r["file"]).read_bytes()
        for r in scope.requests
    }
    head = data[0, 8]
    byteorder = "little" if head[:2] == b"II" else "big"
    magic = int.from_bytes(head[2:4], byteorder)
    require(magic in (42, 43), "Independent root header is unrecognized")
    ncount, nentry, nsize = (2, 12, 4) if magic == 42 else (8, 20, 8)
    if magic == 42:
        first = int.from_bytes(head[4:8], byteorder)
    else:
        first = int.from_bytes(data[8, 8], byteorder)
    n = int.from_bytes(data[first, ncount], byteorder)
    root = data[first + ncount, n * nentry + nsize]
    vectors = {}
    for i in range(n):
        entry = root[i * nentry : (i + 1) * nentry]
        tag = int.from_bytes(entry[:2], byteorder)
        if tag not in (324, 325):
            continue
        dtype = int.from_bytes(entry[2:4], byteorder)
        count = int.from_bytes(entry[4:-nsize], byteorder)
        offset = int.from_bytes(entry[-nsize:], byteorder)
        token, width = {3: ("H", 2), 4: ("I", 4), 16: ("Q", 8)}[dtype]
        endian = "<" if byteorder == "little" else ">"
        payload = (
            data[offset, count * width]
            if count * width > nsize
            else entry[-nsize:][: count * width]
        )
        vectors[tag] = list(struct.unpack(endian + str(count) + token, payload))
    table = geometry["levels"][0]
    require(
        vectors[324] == list(table["tile_offsets"])
        and vectors[325] == list(table["tile_bytecounts"]),
        "Independent level-zero vectors changed",
    )
    return {
        "byteorder": byteorder,
        "root_ifd_offset": first,
        "root_tag_count": n,
        "tile_offsets_and_counts_independently_reproduced": len(vectors[324]),
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("lock", "e377", "raw", "output"):
        parser.add_argument(f"--{item}", type=Path, required=True)
    parser.add_argument("--acquire", action="store_true")
    args = parser.parse_args()
    lock = read(args.lock, LOCK_SHA)
    require(
        hash_file(Path(baseline.__file__)) == lock["e367_source_parser_sha256"],
        "E367 parser changed",
    )
    parent = read(args.e377, lock["e377_coordinate_receipt_sha256"])
    require(
        parent["status"] == "qualified_exact_held_roles_native_registration_pending",
        "P22 roles did not qualify",
    )
    heads = parent["transport"]["zero_body_heads"]
    image, preview = heads["native_aligned_tiff"], heads["author_hires_preview"]
    require(
        image["url"] == lock["native_canonical_url"]
        and image["content_length"] == lock["native_length"]
        and image["etag"] == lock["native_expected_etag"]
        and preview["url"] == lock["author_preview_url"]
        and preview["content_length"] == lock["author_preview_length"],
        "Publisher HEAD scope changed from E377",
    )
    if args.acquire:
        args.raw.mkdir(mode=0o700)
    scope = PinnedStructuralRanges(lock, args.raw, args.acquire)
    try:
        geometry = baseline.native_geometry(scope, base_only=True)
    except (ValueError, KeyError) as exc:
        if not args.acquire:
            raise
        write(
            args.output,
            {
                "experiment": "E379",
                "protocol_sha256": LOCK_SHA,
                "status": "abstained_structural_qualification_incomplete",
                "attempted_native_structural_bytes": scope.attempted,
                "accepted_exact_structural_bytes": sum(
                    r["bytes"] for r in scope.requests
                ),
                "image_payload_bytes_read": 0,
                "error": str(exc),
                "failed_scope": scope.failed_range,
                "accepted_ranges": scope.requests,
            },
        )
        raise
    checks = independent_root(scope, geometry)
    spots = parent["coordinate_only_eligibility"]
    nominal = statistics.median(
        x["scale_um_per_pixel_assuming_nominal_100_um_pitch"]
        for x in spots["nominal_100_um_calibration_from_exact_lattice"]
    )
    write(
        args.output,
        {
            "experiment": "E379",
            "protocol_sha256": LOCK_SHA,
            "status": "verified_level_zero_and_ome_metadata",
            "exact_publisher_head_predecessor": heads,
            "native_structure": geometry,
            "independent_root_verification": checks,
            "attempted_native_structural_bytes": scope.attempted,
            "accepted_exact_structural_bytes": sum(r["bytes"] for r in scope.requests),
            "accepted_exact_structural_ranges": scope.requests,
            "image_payload_bytes_read": 0,
            "nominal_100_um_GEO_lattice_spacing": nominal,
            "ome_spacing_vs_nominal_GEO_lattice_fraction_xy": [
                abs(x / nominal - 1) for x in geometry["ome_spacing_um_xy"]
            ],
            "native_identity_to_geo_fullres_independently_verified": False,
            "author_OME_export_pitch_is_independent_optical_calibration": False,
            "conditional_full_context_tile_plan_if_identity": baseline.plan(
                geometry, spots, 1344
            ),
            "conditional_next_metadata_plus_preview_exact_bytes": lock[
                "author_alignment_length"
            ]
            + lock["author_preview_length"],
            "conditional_next_alignment_asset": {
                "url": lock["author_alignment_url"],
                "bytes": lock["author_alignment_length"],
            },
            "conditional_next_preview_asset": {
                "url": lock["author_preview_url"],
                "bytes": lock["author_preview_length"],
            },
        },
    )


if __name__ == "__main__":
    main()
