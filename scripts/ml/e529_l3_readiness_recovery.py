"""Attest E529's exact footer and mapping metadata in separate environments."""

import argparse
import json
import re
import socket
import ssl
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPException
from itertools import batched
from pathlib import Path, PurePosixPath
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, build_opener

from scripts.ml import e529_l3_readiness as frozen


INTERNAL_MLFLOW = "http://mlflow-s3.rationai-mlflow/api/2.0/mlflow/artifacts/list"
MAPPING_PATH = Path("/input/data-mapping.csv")
LISTING_PATH = re.compile(r"embeddings_(?:train|val)/[A-Za-z0-9._-]+\.parquet\Z")

KNOWN_VALUE_ERRORS = {
    "bag_maximum_changed",
    "byte_budget",
    "coordinate_type",
    "embedding_type",
    "empty_bag",
    "footer_count_or_maximum",
    "incomplete_listing",
    "incomplete_scan",
    "index_mapping_header",
    "listing_body_length",
    "listing_count_or_pagination",
    "listing_digest",
    "listing_duplicates",
    "listing_framing",
    "listing_path_or_size",
    "listing_status",
    "listing_type",
    "mapping_byte_limit",
    "mapping_column_count",
    "mapping_csv_framing",
    "mapping_digest",
    "mapping_header_duplicate",
    "mapping_incomplete_join",
    "mapping_request_budget",
    "mapping_split_or_duplicate",
    "overlapping_train_val",
    "parquet_trailer",
    "range_body_length",
    "range_headers",
    "request_budget",
    "request_range",
    "schema_columns",
    "schema_types",
    "trailer_changed",
    "validator_changed",
    "wall_budget",
}


class StageError(Exception):
    def __init__(self, stage, split, kind, status=None):
        self.detail = {"stage": stage, "error_class": kind}
        if split is not None:
            self.detail["split"] = split
        if status is not None:
            self.detail["http_status"] = status


def classify(error):
    if isinstance(error, URLError):
        error = error.reason
    if isinstance(error, TimeoutError):
        return "socket_timeout"
    if isinstance(error, socket.gaierror):
        return "dns_error"
    if isinstance(error, ssl.SSLError):
        return "tls_error"
    if isinstance(error, ConnectionError):
        return "connection_error"
    if isinstance(error, HTTPException):
        return "http_protocol"
    if type(error) is ValueError:
        diagnostic = str(error)
        if diagnostic in KNOWN_VALUE_ERRORS:
            return diagnostic
        if re.fullmatch(r"range_status_[1-5][0-9]{2}", diagnostic):
            return "unexpected_range_status"
    if isinstance(error, OSError):
        return "io_error"
    return "invalid_metadata"


@contextmanager
def stage(name, split=None):
    try:
        yield
    except HTTPError as error:
        error.close()
        raise StageError(name, split, "http_status", error.code) from None
    except (
        OSError,
        ValueError,
        HTTPException,
        KeyError,
        TypeError,
        StopIteration,
    ) as error:
        raise StageError(name, split, classify(error)) from None


class MappingBudget(frozen.Budget):
    def before_request(self, reserve):
        frozen.require(
            self.requests < 2
            and self.bytes_reserved + reserve <= 2 * frozen.MAX_LISTING_BYTES,
            "mapping_request_budget",
        )
        return super().before_request(reserve)


def listing_inventory(opener, base, split, budget):
    run, count = frozen.SPLITS[split]
    folder = f"embeddings_{split}"
    url = base + "?" + urlencode({"run_id": run, "path": folder})
    with frozen.get(opener, url, {}, budget, frozen.MAX_LISTING_BYTES) as response:
        frozen.require(
            response.status == 200 and response.geturl() == url, "listing_status"
        )
        frozen.require(
            response.headers.get_content_type() == "application/json", "listing_type"
        )
        length = response.headers.get_all("Content-Length")
        frozen.require(
            length is not None
            and len(length) == 1
            and length[0].isdigit()
            and 0 < int(length[0]) <= frozen.MAX_LISTING_BYTES
            and response.headers.get_all("Content-Encoding") in (None, ["identity"])
            and response.headers.get("Transfer-Encoding") is None,
            "listing_framing",
        )
        body = budget.body(response, int(length[0]))
    frozen.require(len(body) == int(length[0]), "listing_body_length")
    result = json.loads(body)
    files = result["files"]
    frozen.require(
        not result.get("next_page_token") and len(files) == count,
        "listing_count_or_pagination",
    )
    rows = []
    for item in files:
        path, nbytes = item["path"], item["file_size"]
        frozen.require(
            item["is_dir"] is False
            and bool(LISTING_PATH.fullmatch(path))
            and path.startswith(folder + "/")
            and type(nbytes) is int
            and nbytes > 12,
            "listing_path_or_size",
        )
        rows.append((path, nbytes))
    rows.sort()
    frozen.require(len({path for path, _ in rows}) == count, "listing_duplicates")
    frozen.require(
        frozen.canonical_sha(rows) == frozen.LIST_SHA[split], "listing_digest"
    )
    return rows


def listings(mode, budget):
    if mode == "mapping":
        # The existing service DNS name is used directly, with no external proxy.
        opener = build_opener(ProxyHandler({}), frozen.NoRedirect())
        base = INTERNAL_MLFLOW
    else:
        opener = build_opener(frozen.NoRedirect())
        base = frozen.MLFLOW
    result = {}
    for split in frozen.SPLITS:
        with stage("listing", split):
            result[split] = listing_inventory(opener, base, split, budget)
    with stage("split_inventory"):
        stems = {
            split: {PurePosixPath(path).stem for path, _ in rows}
            for split, rows in result.items()
        }
        frozen.require(not stems["train"] & stems["val"], "overlapping_train_val")
    return result, stems


def summary(rows, split):
    return {
        "file_count": len(rows),
        "listed_bytes": sum(item[1] for item in rows),
        "list_sha256": frozen.LIST_SHA[split],
        "ordered_listing_stems_sha256": frozen.canonical_sha(
            [PurePosixPath(path).stem for path, _ in rows]
        ),
    }


def scan_footer(run, split, path, total, budget):
    with stage("parquet_footer", split):
        return frozen.footer(run, path, total, budget)


def footer_phase(budget):
    inventories, _ = listings("footer", budget)
    summaries = {}
    with ThreadPoolExecutor(max_workers=frozen.MAX_WORKERS) as pool:
        for split, rows in inventories.items():
            items = []
            run, _ = frozen.SPLITS[split]
            for block in batched(rows, frozen.MAX_WORKERS):
                futures = [
                    pool.submit(scan_footer, run, split, path, total, budget)
                    for path, total in block
                ]
                items.extend(future.result() for future in futures)
            counts = [item[2] for item in items]
            with stage("footer_inventory", split):
                frozen.require(
                    len(items) == len(rows) and max(counts) == frozen.MAX_ROWS[split],
                    "footer_count_or_maximum",
                )
            summaries[split] = summary(rows, split) | {
                "min_tiles": min(counts),
                "max_tiles": max(counts),
                "total_tiles": sum(counts),
                "ordered_footer_inventory_sha256": frozen.canonical_sha(
                    [item[:4] for item in items]
                ),
                "strong_validator_files": sum(item[4] for item in items),
            }
    with stage("footer_inventory"):
        frozen.require(budget.requests == frozen.MAX_REQUESTS, "incomplete_scan")
    return {
        "status": "verified_footer_metadata",
        "splits": summaries,
        "schema": {"x": "int32", "y": "int32", "embedding": "list<float32>"},
        "whole_file_hash_verified": False,
        "per_row_embedding_width_verified": False,
    }


def mapping_phase(mapping, budget):
    inventories, stems = listings("mapping", budget)
    with stage("mapping"):
        with mapping.open("rb") as stream:
            raw = stream.read(frozen.MAX_MAPPING_BYTES + 1)
        frozen.require(len(raw) <= frozen.MAX_MAPPING_BYTES, "mapping_byte_limit")
        hashes = frozen.verify_mapping(raw, stems)
        frozen.require(budget.requests == 2, "incomplete_listing")
    return {
        "status": "verified_mapping_metadata",
        "mapping_sha256": frozen.MAPPING_SHA,
        "index_mapping_column_present": True,
        "splits": {
            split: summary(rows, split)
            | {"ordered_mapping_stems_sha256": hashes[split]}
            for split, rows in inventories.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("footer", "mapping"))
    args = parser.parse_args()
    budget = MappingBudget() if args.phase == "mapping" else frozen.Budget()
    try:
        result = (
            mapping_phase(MAPPING_PATH, budget)
            if args.phase == "mapping"
            else footer_phase(budget)
        )
        with stage("final_deadline"):
            budget.remaining()
    except StageError as error:
        result = {"status": "blocked"} | error.detail
    result.update(
        phase=args.phase,
        requests=budget.requests,
        body_bytes=budget.bytes_read,
        elapsed_seconds=round(monotonic() - budget.started, 3),
        decoded_assay_values=False,
        data_feature_pages_read=False,
    )
    print("e529_recovery_result=" + json.dumps(result, sort_keys=True), flush=True)
    return int(result["status"] == "blocked")


if __name__ == "__main__":
    raise SystemExit(main())
