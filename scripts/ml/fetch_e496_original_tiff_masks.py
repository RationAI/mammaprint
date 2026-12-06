#!/usr/bin/env python3
"""Verify or acquire exactly two original E486 TIFF-source mask artifacts."""

import argparse
import hashlib
import http.client
import json
import os
import re
import stat
import sys
import tempfile
from pathlib import Path, PurePosixPath
from urllib.parse import urlencode

from scripts.ml import audit_e487_mixed_format_qc_metadata as e487
from scripts.ml import fetch_e484_original_qc_tiffs as e484
from scripts.ml.audit_e479_production_qc_report import AuditError


SLOT = 3
ROWS = 1464
ROLES = ("qc", "tissue")
SIZES = {"qc": 5_450_488, "tissue": 2_382_300}
PAYLOAD_CAP = 7_832_789
RECEIPTS = Path("/private/tmp/e487-mixed-mask-metadata.zvR8bnDU")
GEOMETRY_SHA = "1139efdd006622dcf18445792381258ae1dabba1361692bbe4150ed25e97d28d"
HEADS_SHA = "f3088702dc6af3d383337b1910813c9d01455873d5d7b1afee1ea30b4874b0b8"


def frozen_scope():
    cases = e487.frozen_cases()
    case = cases[SLOT - 1]
    evidence = case["stored_overlap_witness"]
    geometry = slot_receipt(
        e484.private_receipt(RECEIPTS / "geometry.json", 11_454, GEOMETRY_SHA)
    )
    heads = slot_receipt(
        e484.private_receipt(RECEIPTS / "heads.json", 2_413, HEADS_SHA)
    )
    assets = geometry["raster_roles"]
    if (
        case["source_format"] != "tiff"
        or case["process_control"]
        or evidence["original_retained_coordinate_rows"] != ROWS
        or not evidence["nonconstant_original_QC_overlap"]
        or not evidence["nonconstant_original_tissue_overlap"]
        or not geometry["wsi_format_matches_original"]
        or not geometry["archived_l2_geometry_matches_original"]
        or not geometry["qc_and_tissue_share_base_shape_and_pitch"]
        or assets["wsi"]["base_extent_xy"] != [104_274, 221_210]
        or any(
            assets[role]["status"] != "metadata_available"
            or assets[role]["base_extent_xy"] != [17_920, 38_016]
            or assets[role]["pyramid_level_count"] != 8
            or assets[role]["closest_level_to_archive_l2"] != 0
            or assets[role]["projected_l2_center_112_xy"] != [77, 77]
            or assets[role]["projected_l2_full_224_xy"] != [154, 154]
            or heads[role]["status"] != 200
            or heads[role]["content_length"] != SIZES[role]
            or heads[role]["image_or_binary_type"] is not True
            for role in ROLES
        )
        or sum(SIZES.values()) + 1 != PAYLOAD_CAP
    ):
        raise AuditError("frozen_tiff_slot_evidence_mismatch")
    return case, assets


def slot_receipt(document):
    if (
        document["experiment"] != "E487"
        or document["e486_inventory_sha256"] != e487.MANIFEST_SHA
        or document["raw_raster_body_bytes_read"] != 0
        or len(document["case_results"]) != 5
    ):
        raise AuditError("metadata_or_head_receipt_scope_mismatch")
    row = document["case_results"][SLOT - 1]
    if row["case_slot"] != SLOT or row["source_format"] != "tiff":
        raise AuditError("metadata_or_head_receipt_slot_mismatch")
    return row


def exact_routes(case):
    source = case["original_production_raster_locators"]
    name = PurePosixPath(source["tissue"]).name
    return {
        "qc": (
            e487.e482.XOPAT,
            "/api/raw?" + urlencode({"path": "/" + source["qc"]}),
            None,
        ),
        "tissue": (
            e487.e482.HOST,
            f"/api/2.0/mlflow-artifacts/artifacts/3/{e487.e482.TISSUE_RUN}/artifacts/tissue_masks/{name}",
            e487.e482.authorization(),
        ),
    }


class ExactSocketStream:
    def __init__(self, stream):
        self.stream = stream

    def readline(self, limit):
        return self.stream.readline(limit)

    def read(self, length):
        # A single TLS read can be shorter than the requested length. Do not
        # read past the caller's exact body limit to fill a buffered stream.
        data = bytearray()
        while len(data) < length:
            piece = self.stream.read(length - len(data))
            if not piece:
                break
            data.extend(piece)
        return bytes(data)

    def close(self):
        self.stream.close()

    def flush(self):
        self.stream.flush()


class UnbufferedSocket:
    def __init__(self, socket):
        self.socket = socket

    def makefile(self, mode):
        return ExactSocketStream(self.socket.makefile(mode, buffering=0))


class ExactResponse(http.client.HTTPResponse):
    """Prevent Python's response header reader from buffering a TIFF body."""

    def __init__(self, socket, *args, **kwargs):
        super().__init__(UnbufferedSocket(socket), *args, **kwargs)


def bounded_body(role, route, size, connect=http.client.HTTPSConnection):
    host, path, auth = route
    request = {
        "Accept-Encoding": "identity",
        "Accept": "image/tiff, application/octet-stream",
        "Connection": "close",
    }
    if auth is not None:
        request["Authorization"] = auth
    connection = connect(host, timeout=30)
    connection.response_class = ExactResponse
    try:
        connection.request("GET", path, headers=request)
        with connection.getresponse() as response:
            headers = response.headers
            length = headers.get_all("Content-Length")
            encoding = headers.get_all("Transfer-Encoding")
            fixed = length == [str(size)] and encoding is None
            chunked = (
                role == "tissue"
                and length is None
                and encoding is not None
                and [item.strip().casefold() for item in encoding] == ["chunked"]
                and response.chunked
            )
            if (
                response.status != 200
                or headers.get_all("Content-Encoding", ["identity"]) != ["identity"]
                or headers.get_content_type() not in e484.MIME_TYPES
                or not (fixed or chunked)
            ):
                raise AuditError(f"{role}_headers_fail_exact_tiff_scope")
            body = response.read(size + int(chunked))
            if (
                len(body) != size
                or body[:4] not in e484.TIFF_MAGIC
                or not response.isclosed()
            ):
                raise AuditError(f"{role}_body_fail_exact_tiff_scope")
            return body, "chunked" if chunked else "content_length"
    finally:
        connection.close()


def identity():
    return {
        "experiment": "E496",
        "case_slot": SLOT,
        "e486_inventory_sha256": e487.MANIFEST_SHA,
        "geometry_sha256": GEOMETRY_SHA,
        "head_sha256": HEADS_SHA,
        "total_tiff_bytes": sum(SIZES.values()),
    }


def save_exact(directory, routes):
    receipt = identity() | {"sources": {}}
    for role, size in SIZES.items():
        body, framing = bounded_body(role, routes[role], size)
        name = f"{role}.tiff"
        partial = directory / f".{name}.partial"
        with partial.open("xb") as stream:
            stream.write(body)
        partial.rename(directory / name)
        receipt["sources"][role] = {
            "file": name,
            "size": size,
            "sha256": hashlib.sha256(body).hexdigest(),
            "framing": framing,
        }
    with (directory / "retrieval.private.json").open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")


def owner_only(path, predicate):
    attrs = path.lstat()
    if (
        not predicate(attrs.st_mode)
        or attrs.st_uid != os.getuid()
        or stat.S_IMODE(attrs.st_mode) & 0o077
    ):
        raise AuditError("local_source_not_owner_only")
    return attrs.st_size


def verified_local(directory):
    if (
        directory.parent != Path("/private/tmp")
        or re.fullmatch(r"e496-tiff-production-qc\.[A-Za-z0-9_-]+", directory.name)
        is None
    ):
        raise AuditError("unexpected_source_directory")
    owner_only(directory, stat.S_ISDIR)
    receipt_path = directory / "retrieval.private.json"
    if owner_only(receipt_path, stat.S_ISREG) > 4096:
        raise AuditError("local_source_receipt_exceeds_limit")
    receipt = json.loads(receipt_path.read_bytes())
    if any(receipt.get(key) != value for key, value in identity().items()):
        raise AuditError("local_source_receipt_identity_mismatch")
    if set(receipt["sources"]) != set(ROLES):
        raise AuditError("local_source_receipt_roles_mismatch")
    sources, fingerprints = {}, {}
    for role, size in SIZES.items():
        member = receipt["sources"][role]
        path = directory / f"{role}.tiff"
        if (
            member["file"] != path.name
            or member["size"] != size
            or member["framing"]
            not in (
                ("content_length", "chunked")
                if role == "tissue"
                else ("content_length",)
            )
            or owner_only(path, stat.S_ISREG) != size
        ):
            raise AuditError("local_tiff_path_size_or_framing_mismatch")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != member["sha256"]:
                raise AuditError("local_tiff_digest_mismatch")
        sources[role] = path
        fingerprints[role] = {"size_bytes": size, "sha256": member["sha256"]}
    return sources, fingerprints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("scope", "fetch"))
    args = parser.parse_args()
    os.umask(0o077)
    directory = None
    try:
        case, _ = frozen_scope()
        result = identity() | {
            "requested_role_sizes": SIZES,
            "maximum_payload_bytes_with_chunked_sentinel": PAYLOAD_CAP,
            "maximum_fetch_requests": 2,
        }
        if args.mode == "fetch":
            routes = exact_routes(case)
            directory = Path(
                tempfile.mkdtemp(prefix="e496-tiff-production-qc.", dir="/private/tmp")
            )
            save_exact(directory, routes)
            result["owner_only_directory"] = str(directory)
    except (
        AuditError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        http.client.HTTPException,
    ) as error:
        result = {
            "error": str(error)
            if isinstance(error, AuditError)
            else "unavailable_private_input_or_transport"
        }
        if directory is not None:
            result["owner_only_directory"] = str(directory)
        print(json.dumps(result), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
