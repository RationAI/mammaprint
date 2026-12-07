"""Verify the compact H1 tile-budget coordinate packet in disposable CPU scratch."""

import json
import os
import re
import stat
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import BadZipFile

import numpy as np
import pyarrow as pa

from preprocessing.slide_statistics import file_digest
from scripts.ml import h1_l2_tile_budget_inputs as compiler


SCOPE = "original_training_cm5_coordinates_e180_parity_only"
HOST = "mlflow-s3.rationai-mlflow"
ARTIFACT_ROOT = "/api/2.0/mlflow-artifacts/artifacts/3/698ec2dcda3a4b7aa57b250dbbbfaec0/artifacts/mou_2_224_cancer_mask"
SOCKET_TIMEOUT = 15
TRANSFER_SECONDS = 240
CHUNK_SIZE = 256 * 1024
TILER = {
    "slides.parquet": (171_598, compiler.TILER_SLIDES_SHA),
    "tiles.parquet": (67_490_364, compiler.TILER_TILES_SHA),
}
PROTECTED = {
    "roster": Path("/inputs/roster.csv"),
    "mapping": Path("/inputs/data_mapping.csv"),
    "membership_manifest": Path("/inputs/membership/manifest.json"),
    "membership_packet": Path("/inputs/membership/membership.npz"),
}
SCRATCH = Path("/scratch")
OUTPUT = SCRATCH / "e536-coordinate-parity.json"
PACKET_LIMIT = 100_000_000


class ProjectionError(Exception):
    """The reason code can be published without including an input identity."""


def require(condition, reason):
    if not condition:
        raise ProjectionError(reason)


def protected_inputs(paths):
    for path in paths.values():
        try:
            details = path.lstat()
        except OSError:
            raise ProjectionError("protected_source_unavailable") from None
        require(stat.S_ISREG(details.st_mode), "protected_source_not_regular")
    for role in ("membership_manifest", "membership_packet"):
        details = paths[role].stat()
        require(
            details.st_uid == os.geteuid() and details.st_mode & 0o077 == 0,
            "protected_membership_custody",
        )
    try:
        lock = compiler.binder.load_lock(compiler.LOCK)
        for role, expected in (
            ("roster", lock["original_roster_sha256"]),
            ("mapping", lock["original_mapping_sha256"]),
            ("membership_manifest", compiler.E180_MANIFEST_SHA),
        ):
            compiler.sealed(paths[role], expected)
        receipt = json.loads(paths["membership_manifest"].read_bytes())
        packet = paths["membership_packet"]
        require(
            packet.stat().st_size == receipt["membership_bytes"],
            "protected_source_digest_or_size",
        )
        compiler.sealed(packet, receipt["membership_sha256"])
    except (OSError, ValueError, TypeError, KeyError):
        raise ProjectionError("protected_source_digest_or_size") from None

    try:
        roster = compiler.binder.load_reference_roster(
            {
                "reference_roster": {
                    "path": str(paths["roster"]),
                    "sha256": lock["original_roster_sha256"],
                }
            }
        )
        ids = sorted(slide for slide, row in roster.items() if row["split"] == "train")
        require(
            len(ids) == compiler.TRAIN_SLIDES
            and compiler.canonical_sha(ids) == lock["canonical_training_order_sha256"],
            "protected_training_join",
        )
        training_paths = compiler.training_paths(paths["mapping"], lock, roster, ids)
    except (OSError, ValueError, TypeError, KeyError, pa.ArrowException):
        raise ProjectionError("protected_training_join") from None

    try:
        counts, digests = compiler.e180_geometry(packet.parent, ids)
        require(
            all(re.fullmatch(rb"[a-f0-9]{64}", digest) for digest in digests),
            "protected_membership_geometry",
        )
    except (OSError, ValueError, TypeError, KeyError, BadZipFile):
        raise ProjectionError("protected_membership_geometry") from None
    return (
        training_paths,
        counts,
        digests,
        {
            "roster_sha256": lock["original_roster_sha256"],
            "mapping_sha256": lock["original_mapping_sha256"],
            "canonical_training_order_sha256": lock["canonical_training_order_sha256"],
            "e180_manifest_sha256": compiler.E180_MANIFEST_SHA,
            "e180_membership_sha256": receipt["membership_sha256"],
            "e180_membership_bytes": receipt["membership_bytes"],
        },
    )


def fetch_object(name, destination, deadline, transport, connect=HTTPConnection):
    size, expected_sha = TILER[name]
    require(monotonic() < deadline, "tiler_transfer_timeout")
    connection = connect(HOST, timeout=SOCKET_TIMEOUT)
    try:
        transport["requests"] += 1
        connection.request(
            "GET",
            f"{ARTIFACT_ROOT}/{name}",
            headers={"Accept-Encoding": "identity", "Connection": "close"},
        )
        with connection.getresponse() as response:
            headers = response.headers
            length = headers.get_all("Content-Length")
            transfer_encoding = headers.get_all("Transfer-Encoding")
            content_length = (
                length == [str(size)]
                and transfer_encoding is None
                and not response.chunked
            )
            chunked = (
                length is None and transfer_encoding == ["chunked"] and response.chunked
            )
            require(
                response.status == 200
                and (content_length or chunked)
                and headers.get_all("Content-Range") is None
                and headers.get_all("Content-Encoding") in (None, ["identity"]),
                "tiler_transport_headers",
            )
            transport["accepted_framing"][
                "chunked" if chunked else "content_length"
            ] += 1
            digest = sha256()
            remaining = size
            with destination.open("xb") as output:
                while remaining:
                    require(monotonic() < deadline, "tiler_transfer_timeout")
                    block = response.read1(min(CHUNK_SIZE, remaining))
                    require(block and len(block) <= remaining, "tiler_transfer_length")
                    transport["body_bytes_read"] += len(block)
                    output.write(block)
                    digest.update(block)
                    remaining -= len(block)
            if chunked:
                require(monotonic() < deadline, "tiler_transfer_timeout")
                overrun = response.read1(1)
                transport["body_bytes_read"] += len(overrun)
                transport["chunked_overrun_bytes"] += len(overrun)
                require(not overrun, "tiler_transfer_length")
            require(monotonic() < deadline, "tiler_transfer_timeout")
            require(digest.hexdigest() == expected_sha, "tiler_source_digest")
            transport["verified_body_bytes"] += size
    except TimeoutError:
        raise ProjectionError("tiler_transfer_timeout") from None
    except (HTTPException, OSError):
        raise ProjectionError("tiler_transport_error") from None
    finally:
        connection.close()


def projection(slide_file, tile_file, paths, counts, digests):
    try:
        tiler_keys = compiler.train_tiler_keys(slide_file, paths)
        return compiler.project_tiles(tile_file, tiler_keys, counts, digests)
    except (OSError, ValueError, TypeError, KeyError, pa.ArrowException):
        raise ProjectionError("tiler_training_geometry") from None


def packet_receipt(path, offsets, coordinates):
    try:
        with path.open("xb") as stream:
            np.savez(stream, offsets=offsets, native_keys=coordinates)
        packet_bytes = path.stat().st_size
        require(packet_bytes <= PACKET_LIMIT, "coordinate_packet_size")
        return {
            "bytes": packet_bytes,
            "sha256": file_digest(path),
            "offsets_sha256": sha256(memoryview(offsets)).hexdigest(),
            "native_keys_sha256": sha256(memoryview(coordinates)).hexdigest(),
            "offsets_dtype": offsets.dtype.str,
            "native_keys_dtype": coordinates.dtype.str,
        }
    except (OSError, ValueError):
        raise ProjectionError("coordinate_packet_write") from None


def run(scratch, paths=PROTECTED, connect=HTTPConnection):
    started = monotonic()
    transport = {
        "requests": 0,
        "body_bytes_read": 0,
        "verified_body_bytes": 0,
        "accepted_framing": {"content_length": 0, "chunked": 0},
        "chunked_overrun_bytes": 0,
    }
    durations = {}
    report = {
        "experiment": "E536",
        "scope": SCOPE,
        "status": "blocked",
        "tiler_transport": transport,
        "elapsed_seconds_by_completed_stage": durations,
        "h1_l2_inputs": [],
        "embedding_inputs": [],
        "image_or_mask_inputs": [],
        "assay_values_decoded": [],
        "nontraining_coordinates_materialized": [],
        "project_writes": [],
        "coordinate_packet_retained": None,
    }
    try:
        training_paths, counts, digests, provenance = protected_inputs(paths)
        durations["protected_inputs"] = monotonic() - started
        report["protected_source_pins"] = provenance
        with TemporaryDirectory(prefix="e536-", dir=scratch) as area:
            work = Path(area)
            transferred = monotonic()
            deadline = transferred + TRANSFER_SECONDS
            for name in TILER:
                fetch_object(name, work / name, deadline, transport, connect)
            durations["exact_tiler_transfer"] = monotonic() - transferred
            projected = monotonic()
            offsets, coordinates = projection(
                work / "slides.parquet",
                work / "tiles.parquet",
                training_paths,
                counts,
                digests,
            )
            durations["training_projection"] = monotonic() - projected
            saved = monotonic()
            report["packet"] = packet_receipt(
                work / "coordinates.npz", offsets, coordinates
            )
            durations["packet_write_and_hash"] = monotonic() - saved
        report.update(
            status="verified",
            coordinate_packet_retained=False,
            verified_training_bags=len(counts),
            verified_e180_bag_digests=len(digests),
            training_coordinates=int(offsets[-1]),
            verified_tiler_objects={
                name: {"bytes": size, "sha256": digest}
                for name, (size, digest) in TILER.items()
            },
        )
    except ProjectionError as err:
        report["reason"] = str(err)
    except OSError:
        report["reason"] = "private_scratch_unavailable"
    report["elapsed_seconds"] = monotonic() - started
    return report


def main():
    os.umask(0o077)
    report = run(SCRATCH)
    line = json.dumps(report, sort_keys=True, allow_nan=False)
    with OUTPUT.open("x", encoding="utf-8") as output:
        output.write(line + "\n")
    print(line, flush=True)
    return int(report["status"] != "verified")


if __name__ == "__main__":
    raise SystemExit(main())
