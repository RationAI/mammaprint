"""Verify E537 tiler custody and scorer geometry without fitting or retaining arrays."""

import json
import os
import stat
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import pyarrow as pa

from scripts.ml import h1_l2_tile_budget_e537_inputs as scorer
from scripts.ml import run_e536_coordinate_parity as transport


SCOPE = "original_training_cm5_tiler_custody_e537_scorer_geometry_only"
PROTECTED = {role: transport.PROTECTED[role] for role in ("roster", "mapping")}
SCRATCH = Path("/scratch")
OUTPUT = SCRATCH / "e538-tiler-custody.json"
SOURCE_ERRORS = (OSError, ValueError, TypeError, KeyError, pa.ArrowException)


def bind_inputs(paths):
    require = transport.require
    require(set(paths) == set(PROTECTED), "protected_input_allowlist")
    for role, path in paths.items():
        try:
            details = path.lstat()
        except OSError:
            raise transport.ProjectionError(f"protected_{role}_unavailable") from None
        require(stat.S_ISREG(details.st_mode), f"protected_{role}_not_regular")
    original = scorer.original
    try:
        lock = original.binder.load_lock(original.LOCK)
        roster = original.binder.load_reference_roster(
            {
                "reference_roster": {
                    "path": str(paths["roster"]),
                    "sha256": lock["original_roster_sha256"],
                }
            }
        )
        ids = sorted(slide for slide, row in roster.items() if row["split"] == "train")
        original.training_paths(paths["mapping"], lock, roster, ids)
    except SOURCE_ERRORS:
        raise transport.ProjectionError(
            "protected_original_roster_or_mapping"
        ) from None
    try:
        scorer.verify_receipt(lock, ids)
    except SOURCE_ERRORS:
        raise transport.ProjectionError("sealed_e537_geometry_receipt") from None
    return lock, roster, ids


def run(scratch, paths=PROTECTED, connect=HTTPConnection):
    started = monotonic()
    durations = {}
    network = {
        "requests": 0,
        "body_bytes_read": 0,
        "verified_body_bytes": 0,
        "accepted_framing": {"content_length": 0, "chunked": 0},
        "chunked_overrun_bytes": 0,
    }
    report = {
        "experiment": "E538",
        "scope": SCOPE,
        "status": "blocked",
        "tiler_transport": network,
        "elapsed_seconds_by_completed_stage": durations,
        "assay_values_decoded": False,
        "embedding_values_decoded": False,
        "nontraining_coordinates_materialized": False,
        "coordinate_packet_persisted": False,
        "project_writes": False,
        "model_fit_run": False,
        "staged_tiler_cleanup_verified": False,
    }
    try:
        lock, roster, ids = bind_inputs(paths)
        durations["protected_inputs"] = monotonic() - started
        report["protected_source_pins"] = {
            key: lock[key]
            for key in (
                "original_roster_sha256",
                "original_mapping_sha256",
                "canonical_training_order_sha256",
            )
        } | {"e537_aggregate_sha256": scorer.E537_AGGREGATE_SHA}
        with TemporaryDirectory(prefix="e538-", dir=scratch) as area:
            stage = Path(area)
            transfer_started = monotonic()
            deadline = transfer_started + transport.TRANSFER_SECONDS
            for name in transport.TILER:
                transport.fetch_object(name, stage / name, deadline, network, connect)
            durations["exact_tiler_transfer"] = monotonic() - transfer_started
            projection_started = monotonic()
            try:
                offsets, keys, proof = scorer.load_geometry(
                    {
                        "tiler_slides": stage / "slides.parquet",
                        "tiler_tiles": stage / "tiles.parquet",
                    },
                    paths["mapping"],
                    lock,
                    roster,
                    ids,
                )
            except SOURCE_ERRORS:
                raise transport.ProjectionError(
                    "e537_full_path_or_coordinate_parity"
                ) from None
            durations["scorer_geometry_projection"] = monotonic() - projection_started
            bags = len(offsets) - 1
            tiles = len(keys)
            del offsets, keys
            cleanup_started = monotonic()
        durations["staged_tiler_cleanup"] = monotonic() - cleanup_started
        transport.require(not stage.exists(), "private_scratch_cleanup")
        report.update(
            status="verified",
            staged_tiler_cleanup_verified=True,
            verified_training_bags=bags,
            training_coordinates=tiles,
            scorer_geometry_proof=proof,
            verified_tiler_objects={
                name: {"bytes": size, "sha256": digest}
                for name, (size, digest) in transport.TILER.items()
            },
        )
    except transport.ProjectionError as error:
        report["reason"] = str(error)
    except OSError:
        report["reason"] = "private_scratch_unavailable_or_cleanup_failed"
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
