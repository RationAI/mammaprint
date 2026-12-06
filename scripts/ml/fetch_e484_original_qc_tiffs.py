#!/usr/bin/env python3
"""Fetch only the two exact E482 production mask TIFFs into private scratch."""

import argparse
import hashlib
import http.client
import json
import os
import stat
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlencode

from scripts.ml import audit_e482_production_qc_provenance as e482
from scripts.ml.audit_e479_production_qc_report import AuditError


GEOMETRY = Path("/private/tmp/e482-production-qc.Q9XO7VUm/geometry.json")
GEOMETRY_SHA256 = "b81816b7cf4f79f638689d55337f298509cbb1abc98553699490cedcfbf9be35"
HEADER_PROOF = Path("/private/tmp/e484-get-headers.7jvy6RpT/header-proof.json")
HEADER_PROOF_SHA256 = "f58898434b23781447e4182a48d762e95173c09483d93e78e6c5a53da21d9198"
BYTES = {"qc": 3_968_062, "tissue": 1_282_694}
TOTAL_BYTES = 5_250_756
TIFF_MAGIC = {b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"}
MIME_TYPES = {"application/octet-stream", "image/tiff", "image/x-tiff"}


def private_receipt(path, size, digest):
    for member, check_type in ((path, stat.S_ISREG), (path.parent, stat.S_ISDIR)):
        source = member.lstat()
        if (
            not check_type(source.st_mode)
            or source.st_uid != os.getuid()
            or stat.S_IMODE(source.st_mode) & 0o077
        ):
            raise AuditError("source_receipt_not_owner_only")
    if path.stat().st_size != size:
        raise AuditError("source_receipt_size_mismatch")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise AuditError("source_receipt_digest_mismatch")
    return json.loads(raw)


def geometry_receipt():
    receipt = private_receipt(GEOMETRY, 1229, GEOMETRY_SHA256)
    if (
        receipt["exact_path_triplet_sha256"] != e482.TRAINING_PATH_TRIPLET_SHA256
        or receipt["file_info"]["same_qc_tissue_shape_and_pitch"] is not True
        or any(
            receipt[f"{role}_raw_head"]["status"] != 200
            or receipt[f"{role}_raw_head"]["content_length"] != size
            or receipt[f"{role}_raw_head"]["image_or_binary_type"] is not True
            for role, size in BYTES.items()
        )
    ):
        raise AuditError("geometry_receipt_evidence_mismatch")
    return receipt


def chunked_receipt():
    proof = private_receipt(HEADER_PROOF, 793, HEADER_PROOF_SHA256)
    if proof["body_bytes_read"] != 0:
        raise AuditError("header_only_proof_contains_body_reads")
    for role, size in BYTES.items():
        expected = proof["source_headers"][role]
        if (
            expected["expected_length"] != size
            or expected["status"] != 200
            or expected["tiff_or_binary"] is not True
            or expected["identity_encoding"] is not True
            or expected["length_header_present"] != (role == "qc")
            or expected["chunked"] != (role == "tissue")
        ):
            raise AuditError("header_only_proof_scope_mismatch")


def exact_reads():
    geometry_receipt()
    paths, filename = e482.owner_selection()
    e482.case_receipt(paths)
    return {
        "qc": (
            e482.XOPAT,
            "/api/raw?" + urlencode({"path": "/" + paths["qc"]}),
            None,
        ),
        "tissue": (
            e482.HOST,
            f"/api/2.0/mlflow-artifacts/artifacts/3/{e482.TISSUE_RUN}/artifacts/tissue_masks/{filename}",
            e482.authorization(),
        ),
    }


def fetch_one(host, route, auth, size, *, chunked_tissue=False):
    headers = {
        "Accept-Encoding": "identity",
        "Accept": "image/tiff, application/octet-stream",
    }
    if auth is not None:
        headers["Authorization"] = auth
    connection = http.client.HTTPSConnection(host, timeout=30)
    try:
        connection.request("GET", route, headers=headers)
        with connection.getresponse() as response:
            if response.status != 200:
                raise AuditError(f"source_http_status_{response.status}")
            content_length = response.headers.get("Content-Length")
            transfer_encoding = response.headers.get("Transfer-Encoding")
            framing_ok = (
                content_length is None
                and transfer_encoding is not None
                and transfer_encoding.casefold().strip() == "chunked"
                and response.chunked
                if chunked_tissue
                else content_length == str(size) and transfer_encoding is None
            )
            if (
                not framing_ok
                or response.headers.get("Content-Encoding", "identity") != "identity"
                or response.headers.get_content_type() not in MIME_TYPES
            ):
                raise AuditError("source_headers_do_not_match_exact_tiff_receipt")
            body = response.read(size + int(chunked_tissue))
            if (
                len(body) != size
                or (chunked_tissue and not response.isclosed())
                or body[:4] not in TIFF_MAGIC
            ):
                raise AuditError("source_body_does_not_match_exact_tiff_receipt")
            return body
    finally:
        connection.close()


def diagnose_headers():
    result = {}
    for role, (host, route, auth) in exact_reads().items():
        headers = {
            "Accept-Encoding": "identity",
            "Accept": "image/tiff, application/octet-stream",
        }
        if auth is not None:
            headers["Authorization"] = auth
        connection = http.client.HTTPSConnection(host, timeout=30)
        try:
            connection.request("GET", route, headers=headers)
            with connection.getresponse() as response:
                content_length = response.headers.get("Content-Length")
                declared_size = (
                    int(content_length)
                    if content_length
                    and content_length.isascii()
                    and content_length.isdecimal()
                    else None
                )
                media = response.headers.get_content_type()
                result[role] = {
                    "status": response.status,
                    "expected_length": BYTES[role],
                    "declared_length": declared_size,
                    "length_header_present": content_length is not None,
                    "length_matches_head": declared_size == BYTES[role],
                    "tiff_or_binary": media in MIME_TYPES,
                    "html_or_json": media in {"text/html", "application/json"},
                    "identity_encoding": response.headers.get(
                        "Content-Encoding", "identity"
                    )
                    == "identity",
                    "transfer_encoding_present": response.headers.get(
                        "Transfer-Encoding"
                    )
                    is not None,
                    "chunked": response.chunked,
                    "range_advertised": response.headers.get("Accept-Ranges", "")
                    .casefold()
                    .strip()
                    == "bytes",
                }
        finally:
            connection.close()
    return {"body_bytes_read": 0, "source_headers": result}


def fetch(directory, requests, *, retry_chunked_tissue=False):
    if sum(BYTES.values()) != TOTAL_BYTES:
        raise AuditError("total_payload_scope_mismatch")
    receipt = {
        "geometry_sha256": GEOMETRY_SHA256,
        "exact_path_triplet_sha256": e482.TRAINING_PATH_TRIPLET_SHA256,
        "total_tiff_bytes": TOTAL_BYTES,
        "sources": {},
    }
    if retry_chunked_tissue:
        receipt["tissue_chunked_header_proof_sha256"] = HEADER_PROOF_SHA256
    for role, size in BYTES.items():
        body = fetch_one(
            *requests[role],
            size,
            chunked_tissue=retry_chunked_tissue and role == "tissue",
        )
        name = f"{role}.tiff"
        partial = directory / f".{name}.partial"
        with partial.open("xb") as stream:
            stream.write(body)
        partial.rename(directory / name)
        receipt["sources"][role] = {
            "file": name,
            "size": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
        }
    with (directory / "retrieval.private.json").open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--headers-only", action="store_true")
    mode.add_argument("--reviewed-chunked-retry", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    directory = None
    try:
        if args.headers_only:
            result = diagnose_headers()
        else:
            if args.reviewed_chunked_retry:
                chunked_receipt()
            requests = exact_reads()
            directory = Path(
                tempfile.mkdtemp(prefix="e484-production-qc.", dir="/private/tmp")
            )
            fetch(directory, requests, retry_chunked_tissue=args.reviewed_chunked_retry)
            result = {"owner_only_directory": str(directory), "tiff_bytes": TOTAL_BYTES}
    except AuditError as exc:
        result = {"error": str(exc)}
        if directory is not None:
            result["owner_only_directory"] = str(directory)
        print(json.dumps(result), file=sys.stderr)
        return 2
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        result = {"error": "unavailable_private_input_or_transport"}
        if directory is not None:
            result["owner_only_directory"] = str(directory)
        print(json.dumps(result), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
