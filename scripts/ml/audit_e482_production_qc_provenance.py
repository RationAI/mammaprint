#!/usr/bin/env python3
"""Verify exact historical run and mask metadata without reading artifact bodies."""

import argparse
import hashlib
import http.client
import json
import math
import re
import sys
from pathlib import Path
from urllib.parse import urlencode

from scripts.ml.audit_e479_production_qc_report import (
    API,
    EXPERIMENT_ID,
    HOST,
    RUN_NAME,
    AuditError,
    authorization,
    json_request,
)


WRITER = "500450e0eafa4b0e83dac0bf148885ce"
TILER = "698ec2dcda3a4b7aa57b250dbbbfaec0"
TISSUE_RUN = "1d67612f123e46f6a3c6183257106512"
XOPAT = "xopat.rationai.cloud.trusted.e-infra.cz"
RUN_BODY_LIMIT = 65_536
FILE_INFO_LIMIT = 131_072
TRAINING_ORDINAL = 0
TRAINING_PATH_TRIPLET_SHA256 = (
    "2047d860a70a482637646e9e8906ecd6b42102f13f3c43c008c0eacbc63aa7bf"
)
STATUSES = {"RUNNING", "SCHEDULED", "FINISHED", "FAILED", "KILLED"}
ROOT_FILE_TYPES = {
    ".html",
    ".json",
    ".jsonl",
    ".csv",
    ".tsv",
    ".parquet",
    ".yaml",
    ".yml",
}
ROOT_FOLDER_NAMES = {"reports", "report", "metrics", "quality", "qc", "summary"}
SIDECAR_NAME = re.compile(r"[a-z0-9][a-z0-9_.-]{0,80}", re.IGNORECASE | re.ASCII)
QC_NAME = re.compile(
    r"metrics?|quality|piqe|blur|report|denominator|summary|(^|[_-])qc"
)


def exact_run(run_id):
    payload = json_request(
        "GET", f"{API}/runs/get?run_id={run_id}", limit=RUN_BODY_LIMIT
    )
    run = payload["run"]
    info = run["info"]
    if info["run_id"] != run_id or info["experiment_id"] != EXPERIMENT_ID:
        raise AuditError("run_identity_mismatch")
    if run_id == WRITER and info["run_name"] != RUN_NAME:
        raise AuditError("writer_run_name_mismatch")
    status = info["status"]
    if status not in STATUSES:
        raise AuditError("invalid_run_status")
    result = {"run_id": run_id, "status": status}
    for key in ("start_time", "end_time"):
        value = info.get(key)
        if value is not None and (type(value) is not int or value < 1):
            raise AuditError("invalid_run_timestamp")
        result[f"{key}_unix_ms"] = value
    return result


def writer_artifact_metadata():
    response = json_request(
        "GET",
        f"{API}/artifacts/list?{urlencode({'run_id': WRITER, 'path': ''})}",
        limit=RUN_BODY_LIMIT,
    )
    if response.get("next_page_token"):
        raise AuditError("writer_root_listing_paginated")
    entries = response.get("files", [])
    if not isinstance(entries, list):
        raise AuditError("invalid_root_listing")
    files = []
    directories = []
    for item in entries:
        name = item["path"]
        if not isinstance(name, str) or SIDECAR_NAME.fullmatch(name) is None:
            continue
        if item.get("is_dir") is True:
            if name.casefold() in ROOT_FOLDER_NAMES:
                directories.append(name)
            continue
        suffix = Path(name).suffix.casefold()
        if suffix in ROOT_FILE_TYPES and QC_NAME.search(name.casefold()):
            size = item.get("file_size")
            if type(size) is not int or size < 0:
                raise AuditError("invalid_sidecar_size")
            files.append({"name": name, "size_bytes": size, "suffix": suffix})
    return {
        "total_listing_entries": len(entries),
        "candidate_root_files": sorted(files, key=lambda x: x["name"]),
        "candidate_root_directories": sorted(directories),
    }


def provenance():
    writer, tiler = map(exact_run, (WRITER, TILER))
    writer_end = writer["end_time_unix_ms"]
    tiler_start = tiler["start_time_unix_ms"]
    return {
        "production_writer": writer,
        "original_tiler": tiler,
        "writer_finished_before_tiler_started": (
            writer_end <= tiler_start if writer_end and tiler_start else None
        ),
        "writer_root_listing": writer_artifact_metadata(),
    }


def owner_selection():
    # Import the existing sealed E473 provenance only for the local selection.
    import pyarrow.parquet as pq

    from scripts.ml import audit_e473_original_piqe_covariates as prior

    paths, witness, slides, *_ = prior.load_scope()
    slide = str(slides[TRAINING_ORDINAL])
    source = prior.native.pinned(
        paths["original_tiling"] / "slides.parquet", witness["original_tiling_slides"]
    )
    columns = [
        "path",
        "level",
        "stride_x",
        "stride_y",
        "tile_extent_x",
        "tile_extent_y",
    ]
    rows = pq.read_table(source, columns=columns).to_pylist()
    matching = [row for row in rows if Path(row["path"]).stem == slide]
    if len(matching) != 1:
        raise AuditError("training_case_path_not_unique")
    row = matching[0]
    path = Path(row["path"])
    if (
        path.parent != Path("/mnt/data/MOU/breast/mammaprint")
        or path.suffix.casefold() != ".mrxs"
        or re.fullmatch(r"[A-Za-z0-9_-]{1,48}", slide) is None
        or [row[key] for key in columns[1:]] != [2, 112, 112, 224, 224]
    ):
        raise AuditError("training_case_geometry_or_path_mismatch")
    filename = path.with_suffix(".tiff").name
    return (
        {
            "wsi": path.relative_to("/mnt").as_posix(),
            "qc": f"projects/mammaprint/qc_masks/Piqe_piqe_median_activity_mask_{filename}",
            "tissue": f"secure_mlflow/3/{TISSUE_RUN}/artifacts/tissue_masks/{filename}",
        },
        filename,
    )


def case_receipt(paths):
    route_digest = hashlib.sha256(
        json.dumps(paths, sort_keys=True).encode()
    ).hexdigest()
    if route_digest != TRAINING_PATH_TRIPLET_SHA256:
        raise AuditError("training_case_path_triplet_digest_mismatch")
    return {
        "training_ordinal_zero_based": TRAINING_ORDINAL,
        "verified_original_training_source_format": "MRXS",
        "exact_path_triplet_sha256": route_digest,
        "source_count": len(paths),
    }


def xopat_file_info(paths):
    route = "/wsi-service/v3/files/info?" + urlencode(
        {"paths": ",".join(paths.values())}
    )
    connection = http.client.HTTPSConnection(XOPAT, timeout=15)
    try:
        connection.request("GET", route, headers={"Accept-Encoding": "identity"})
        with connection.getresponse() as response:
            if (
                response.status != 200
                or response.headers.get_content_type() != "application/json"
                or response.headers.get("Content-Encoding", "identity") != "identity"
            ):
                return {"http_status": response.status, "geometry": None}
            advertised = response.headers.get("Content-Length")
            if advertised and int(advertised) > FILE_INFO_LIMIT:
                raise AuditError("file_info_advertised_body_exceeds_limit")
            raw = response.read(FILE_INFO_LIMIT + 1)
            if len(raw) > FILE_INFO_LIMIT:
                raise AuditError("file_info_received_body_exceeds_limit")
            metadata = json.loads(raw)
    finally:
        connection.close()

    if not isinstance(metadata, list) or len(metadata) > len(paths):
        raise AuditError("unexpected_file_info_response")
    by_id = {item["id"]: item for item in metadata}
    if len(by_id) != len(metadata) or set(by_id) - set(paths.values()):
        raise AuditError("file_info_ids_outside_exact_path_set")
    geometry = {}
    for role, value in paths.items():
        if value not in by_id:
            geometry[role] = None
            continue
        data = by_id[value]
        extent = [data["extent"][axis] for axis in ("x", "y")]
        pitch = [data["pixel_size_nm"][axis] for axis in ("x", "y")]
        levels = data["num_levels"]
        if (
            not all(type(size) is int and size > 0 for size in extent)
            or not all(
                type(nm) in (int, float) and math.isfinite(nm) and nm > 0
                for nm in pitch
            )
            or type(levels) is not int
            or levels < 1
        ):
            raise AuditError("invalid_raster_geometry")
        geometry[role] = {"extent_xy": extent, "pitch_nm_xy": pitch, "levels": levels}
    qc, tissue = geometry["qc"], geometry["tissue"]
    equal_shape_pitch = (
        qc["extent_xy"] == tissue["extent_xy"]
        and all(
            math.isclose(a, b, rel_tol=1e-6)
            for a, b in zip(qc["pitch_nm_xy"], tissue["pitch_nm_xy"], strict=True)
        )
        if qc and tissue
        else None
    )
    return {
        "http_status": 200,
        "geometry": geometry,
        "same_qc_tissue_shape_and_pitch": equal_shape_pitch,
    }


def head_only(host, route, auth=None):
    connection = http.client.HTTPSConnection(host, timeout=15)
    request_headers = {"Accept-Encoding": "identity"}
    if auth is not None:
        request_headers["Authorization"] = auth
    try:
        connection.request("HEAD", route, headers=request_headers)
        with connection.getresponse() as response:
            size = response.headers.get("Content-Length")
            data_type = response.headers.get_content_type()
            return {
                "status": response.status,
                "content_length": int(size)
                if size and size.isascii() and size.isdecimal()
                else None,
                "bytes_range_advertised": response.headers.get("Accept-Ranges", "")
                .casefold()
                .strip()
                == "bytes",
                "image_or_binary_type": data_type
                in {"application/octet-stream", "image/tiff", "image/x-tiff"},
            }
    finally:
        connection.close()


def geometry():
    paths, filename = owner_selection()
    receipt = case_receipt(paths)
    receipt["file_info"] = xopat_file_info(paths)
    receipt["qc_raw_head"] = head_only(
        XOPAT, "/api/raw?" + urlencode({"path": "/" + paths["qc"]})
    )
    receipt["tissue_raw_head"] = head_only(
        HOST,
        f"/api/2.0/mlflow-artifacts/artifacts/3/{TISSUE_RUN}/artifacts/tissue_masks/{filename}",
        authorization(),
    )
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("selection", "provenance", "geometry"))
    stage = parser.parse_args().stage
    try:
        if stage == "provenance":
            result = provenance()
        elif stage == "geometry":
            result = geometry()
        else:
            paths, _ = owner_selection()
            result = case_receipt(paths)
    except AuditError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    except (OSError, http.client.HTTPException):
        print('{"error":"private_http_transport_failed"}', file=sys.stderr)
        return 2
    except (ValueError, KeyError, TypeError, AttributeError):
        print('{"error":"invalid_local_input_or_private_response"}', file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
