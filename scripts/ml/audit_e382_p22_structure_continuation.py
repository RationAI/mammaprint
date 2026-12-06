"""Continue the same E379 P22 structure-only range scope without image bodies."""

import argparse
import hashlib
import http.client
import json
import os
import shutil
import statistics
from pathlib import Path
from urllib.parse import urlsplit

from scripts.ml import audit_e367_p13_native_structure as baseline
from scripts.ml import audit_e379_p22_native_structure as original
from scripts.ml.audit_e341_lyon_m2_native_structure import (
    hash_file,
    read,
    require,
    write,
)


LOCK_SHA = "6a38518b4d2c82fbe70691690330e50572151c9b26c394f868b221bc9bf1c264"
RESULT_DIR = Path("outputs/mask-error-driven-loop-20261205")


class Continuation:
    def __init__(self, previous, lock, raw, acquire):
        self.lock = lock
        self.raw = raw
        self.size = previous["native_length"]
        self.requests = []
        self.attempted = lock["prior_structural_attempt_bytes"]
        self.failed_range = None
        self.e_tag = previous["native_expected_etag"]
        self.endpoint = urlsplit(previous["native_canonical_url"])
        self.acquire = acquire
        require(
            self.endpoint.scheme == "https"
            and self.endpoint.netloc == "ftp.ebi.ac.uk"
            and not self.endpoint.query
            and not self.endpoint.fragment,
            "Same exact public EBI HTTPS origin is required",
        )
        self.connection = (
            http.client.HTTPSConnection(self.endpoint.netloc, timeout=35)
            if acquire
            else None
        )

    def read(self, span, purpose):
        lo, hi, size = (span[k] for k in ("start", "end_inclusive", "bytes"))
        require(
            0 <= lo <= hi < self.size and size == hi - lo + 1,
            "Invalid structural interval",
        )
        reused = not self.requests
        if reused:
            require(
                (lo, hi, size)
                == (0, 7, self.lock["prior_structural_accepted_bytes_to_reuse"]),
                "Only E379's exact accepted header can be reused",
            )
        else:
            if len(self.requests) == 1:
                require(
                    [lo, hi] == self.lock["exact_pending_root_ifd_count_range"],
                    "Unexpected continuation start",
                )
            self.attempted += size
            require(
                self.attempted <= self.lock["cumulative_attempted_byte_cap"],
                "Cumulative structural budget exceeded",
            )
        name = f"r{len(self.requests) + 1:02d}-{lo}-{hi}"
        path, meta = self.raw / f"{name}.bin", self.raw / f"{name}.json"
        expected = f"bytes {lo}-{hi}/{self.size}"
        self.failed_range = span | {"purpose": purpose}
        if self.acquire and not reused:
            require(
                not (path.exists() or meta.exists()),
                "Fresh continuation requires unused exact output",
            )
            self.connection.request(
                "GET",
                self.endpoint.path,
                headers={
                    "Range": f"bytes={lo}-{hi}",
                    "If-Match": self.e_tag,
                    "Accept-Encoding": "identity",
                },
            )
            with self.connection.getresponse() as response:
                require(
                    response.status == 206
                    and response.getheader("Content-Range") == expected
                    and response.getheader("Content-Length") == str(size)
                    and response.getheader("Content-Encoding", "identity") == "identity"
                    and response.getheader("ETag") == self.e_tag,
                    "Same-origin conditional exact 206 refused before accepting any response body",
                )
                body = response.read(size)
            require(len(body) == size, "Exact structural response body is truncated")
            path.write_bytes(body)
            write(
                meta,
                {
                    "status": 206,
                    "etag": self.e_tag,
                    "content_range": expected,
                    "sha256": hashlib.sha256(body).hexdigest(),
                },
            )
        body = path.read_bytes()
        receipt = json.loads(meta.read_bytes())
        require(
            len(body) == size
            and receipt
            == {
                "status": 206,
                "etag": self.e_tag,
                "content_range": expected,
                "sha256": hashlib.sha256(body).hexdigest(),
            },
            "Exact structural replay receipt changed",
        )
        self.requests.append(
            span
            | receipt
            | {"purpose": purpose, "file": path.name, "reused_e379_bytes": reused}
        )
        self.failed_range = None
        return body


def stage_header(parent_dir, raw, failure):
    accepted = failure["accepted_ranges"]
    require(len(accepted) == 1, "Original E379 acquired exactly one span")
    r = accepted[0]
    require(
        (r["start"], r["end_inclusive"], r["bytes"], r["file"])
        == (0, 7, 8, "r01-0-7.bin"),
        "Unexpected E379 accepted scope",
    )
    binary = parent_dir / r["file"]
    meta = binary.with_suffix(".json")
    require(
        hash_file(binary) == r["sha256"] and binary.stat().st_size == 8,
        "Original cached E379 first bytes changed",
    )
    raw.mkdir(mode=0o700)
    shutil.copyfile(binary, raw / binary.name)
    shutil.copyfile(meta, raw / meta.name)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("lock", "e379-raw", "raw", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--acquire", action="store_true")
    args = parser.parse_args()
    lock = read(args.lock, LOCK_SHA)
    pins = lock["pins"]
    require(
        hash_file(Path(original.__file__)) == pins["e379_worker"]
        and hash_file(Path(baseline.__file__)) == pins["e367_parser"],
        "Inherited parser changed",
    )
    e377 = read(RESULT_DIR / "e377-p22-held-spot-selection.json", pins["e377"])
    e379 = read(RESULT_DIR / "e379-p22-native-structure.json", pins["e379_failure"])
    previous = read(
        RESULT_DIR / "e379-p22-native-structure-lock.json", pins["e379_scope"]
    )
    failed = e379["failed_scope"]
    require(
        e379["status"] == "abstained_structural_qualification_incomplete"
        and e379["image_payload_bytes_read"] == 0
        and e379["attempted_native_structural_bytes"]
        == lock["prior_structural_attempt_bytes"]
        and e379["accepted_exact_structural_bytes"]
        == lock["prior_structural_accepted_bytes_to_reuse"]
        and lock["prior_structural_attempt_bytes"]
        + lock["remaining_attempted_byte_cap"]
        == lock["cumulative_attempted_byte_cap"]
        == previous["native_maximum_structural_attempted_bytes"]
        and [failed["start"], failed["end_inclusive"]]
        == lock["exact_pending_root_ifd_count_range"],
        "Original E379 stopped scope or cumulative limit changed",
    )
    if args.acquire:
        stage_header(args.e379_raw, args.raw, e379)
    scope = Continuation(previous, lock, args.raw, args.acquire)
    evidence = {
        "experiment": "E382",
        "protocol_sha256": LOCK_SHA,
        "original_abstention_receipt_sha256": pins["e379_failure"],
        "image_payload_bytes_read": 0,
        "exact_source_url": previous["native_canonical_url"],
        "exact_source_etag": previous["native_expected_etag"],
    }
    try:
        geometry = baseline.native_geometry(scope, base_only=True)
    except (ValueError, KeyError, OSError, http.client.HTTPException) as exc:
        if not args.acquire:
            raise
        write(
            args.output,
            evidence
            | {
                "status": "abstained_structural_qualification_incomplete",
                "error": str(exc),
                "failed_scope": scope.failed_range,
                "verified_ranges": scope.requests,
                "cumulative_attempted_native_structural_bytes": scope.attempted,
                "new_accepted_structural_bytes": sum(
                    r["bytes"] for r in scope.requests if not r["reused_e379_bytes"]
                ),
            },
        )
        raise
    finally:
        if scope.connection is not None:
            scope.connection.close()
    checks = original.independent_root(scope, geometry)
    spots = e377["coordinate_only_eligibility"]
    nominal = statistics.median(
        x["scale_um_per_pixel_assuming_nominal_100_um_pitch"]
        for x in spots["nominal_100_um_calibration_from_exact_lattice"]
    )
    write(
        args.output,
        evidence
        | {
            "status": "verified_level_zero_and_ome_metadata",
            "native_structure": geometry,
            "independent_root_verification": checks,
            "verified_ranges": scope.requests,
            "new_accepted_structural_bytes": sum(
                r["bytes"] for r in scope.requests if not r["reused_e379_bytes"]
            ),
            "cumulative_attempted_native_structural_bytes": scope.attempted,
            "nominal_100_um_GEO_lattice_spacing": nominal,
            "ome_spacing_vs_nominal_GEO_lattice_fraction_xy": [
                abs(x / nominal - 1) for x in geometry["ome_spacing_um_xy"]
            ],
            "native_identity_to_geo_fullres_independently_verified": False,
            "author_OME_export_pitch_is_independent_optical_calibration": False,
            "conditional_full_context_tile_plan_if_identity": baseline.plan(
                geometry, spots, 1344
            ),
            "conditional_next_metadata_plus_preview_exact_bytes": previous[
                "author_alignment_length"
            ]
            + previous["author_preview_length"],
            "conditional_next_alignment_asset": {
                "url": previous["author_alignment_url"],
                "bytes": previous["author_alignment_length"],
            },
            "conditional_next_preview_asset": {
                "url": previous["author_preview_url"],
                "bytes": previous["author_preview_length"],
            },
        },
    )


if __name__ == "__main__":
    main()
