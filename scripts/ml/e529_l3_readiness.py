"""Verify the locked L3 split inventories with HTTP metadata and Parquet footers."""

import argparse
import json
import re
import struct
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPException
from itertools import batched
from pathlib import Path, PurePosixPath
from threading import Lock
from time import monotonic
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

import pyarrow as pa
import pyarrow.parquet as pq


MLFLOW = (
    "https://mlflow-s3.rationai.cloud.trusted.e-infra.cz/api/2.0/mlflow/artifacts/list"
)
XOPAT = "https://xopat.rationai.cloud.trusted.e-infra.cz/api/raw"
SPLITS = {
    "train": ("7bda595fa2b24f618d2476468c564368", 1429),
    "val": ("d74838d175b342569af851b7a36f31e9", 305),
}
MAX_FOOTER_BYTES = 64 * 1024
MAX_LISTING_BYTES = 1024 * 1024
MAX_MAPPING_BYTES = 16 * 1024 * 1024
MAX_REQUESTS = 2 + 2 * sum(count for _, count in SPLITS.values())
MAX_BODY_BYTES = 2 * MAX_LISTING_BYTES + (MAX_FOOTER_BYTES + 16) * sum(
    count for _, count in SPLITS.values()
)
MAX_WORKERS = 4
SCAN_SECONDS = 3000
REQUEST_SECONDS = 12
MAPPING_SHA = "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"
LIST_SHA = {
    "train": "8f01205f74f53bb0553fc8a6e80df0ef8c5f0d6bd2dfc6b54fabc7df2ab48fe1",
    "val": "de85ed31f29a7f0a2187235c1de99f5f1b8bd2cd65ac5f5a021c948e307f4100",
}
MAX_ROWS = {"train": 10766, "val": 7617}
CSV_FIELD = re.compile(rb'("(?:[^"]|"")*"|[^,"\r\n]*)(,|\r?\n|\Z)')


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def require(condition, diagnostic):
    if not condition:
        raise ValueError(diagnostic)


class Budget:
    def __init__(self):
        self.lock = Lock()
        self.requests = 0
        self.bytes_read = 0
        self.bytes_reserved = 0
        self.started = monotonic()

    def before_request(self, reserve):
        with self.lock:
            self.requests += 1
            self.bytes_reserved += reserve
            require(self.requests <= MAX_REQUESTS, "request_budget")
            require(self.bytes_reserved <= MAX_BODY_BYTES, "byte_budget")
            return min(REQUEST_SECONDS, self.remaining())

    def remaining(self):
        remaining = SCAN_SECONDS - (monotonic() - self.started)
        require(remaining > 0, "wall_budget")
        return remaining

    def body(self, response, maximum):
        with self.lock:
            require(self.bytes_read + maximum <= MAX_BODY_BYTES, "byte_budget")
        body = response.read(maximum)
        with self.lock:
            self.bytes_read += len(body)
        return body


def get(opener, url, headers, budget, reserve):
    return opener.open(
        Request(url, headers={"Accept-Encoding": "identity"} | headers),
        timeout=budget.before_request(reserve),
    )


def inventory(opener, split, run, n_files, budget):
    folder = f"embeddings_{split}"
    url = MLFLOW + "?" + urlencode({"run_id": run, "path": folder})
    with get(opener, url, {}, budget, MAX_LISTING_BYTES) as response:
        require(response.status == 200 and response.geturl() == url, "listing_status")
        require(
            response.headers.get_content_type() == "application/json", "listing_type"
        )
        length = response.headers.get_all("Content-Length")
        require(
            length is not None
            and len(length) == 1
            and length[0].isdigit()
            and 0 < int(length[0]) <= MAX_LISTING_BYTES
            and response.headers.get("Content-Encoding") in (None, "identity")
            and response.headers.get("Transfer-Encoding") is None,
            "listing_length_or_encoding",
        )
        body = budget.body(response, int(length[0]))
    require(len(body) == int(length[0]), "listing_body_length")
    listing = json.loads(body)
    files = listing["files"]
    require(
        not listing.get("next_page_token") and len(files) == n_files, "inventory_count"
    )
    rows = []
    for item in files:
        p = PurePosixPath(item["path"])
        require(
            item["is_dir"] is False
            and p.parent.as_posix() == folder
            and bool(re.fullmatch(r"[A-Za-z0-9._-]+\.parquet", p.name))
            and type(item["file_size"]) is int
            and item["file_size"] > 12,
            "inventory_path_or_size",
        )
        rows.append((p.as_posix(), item["file_size"]))
    require(len({p for p, _ in rows}) == len(rows), "duplicate_paths")
    rows.sort()
    require(canonical_sha(rows) == LIST_SHA[split], "listing_digest")
    return rows


def read_range(opener, url, total, start, num, budget, validator=None):
    end = start + num - 1
    require(
        0 < num <= MAX_FOOTER_BYTES + 8 and 0 <= start <= end < total, "request_range"
    )
    headers = {"Range": f"bytes={start}-{end}"}
    if validator:
        headers["If-Match"] = validator
        headers["If-Range"] = validator
    with get(opener, url, headers, budget, num) as response:
        require(
            response.status == 206 and response.geturl() == url,
            f"range_status_{response.status}",
        )
        require(
            response.headers.get_all("Content-Range")
            == [f"bytes {start}-{end}/{total}"]
            and response.headers.get_all("Content-Length") == [str(num)]
            and response.headers.get("Content-Encoding") in (None, "identity")
            and response.headers.get("Transfer-Encoding") is None,
            "range_headers",
        )
        etag = response.headers.get("ETag", "")
        if not re.fullmatch(r'"[\x21\x23-\x7e]*"', etag):
            etag = None
        require(validator is None or validator == etag, "validator_changed")
        body = budget.body(response, num)
        require(len(body) == num, "range_body_length")
        return body, etag


def footer(run, path, total, budget):
    opener = build_opener(NoRedirect())
    url = XOPAT + "?" + urlencode({"path": f"/secure_mlflow/3/{run}/artifacts/{path}"})
    length_trailer, etag = read_range(opener, url, total, total - 8, 8, budget)
    footer_bytes, magic = struct.unpack("<I4s", length_trailer)
    require(
        magic == b"PAR1"
        and 0 < footer_bytes <= MAX_FOOTER_BYTES
        and total - 8 - footer_bytes >= 4,
        "parquet_trailer",
    )
    raw, observed_etag = read_range(
        opener, url, total, total - 8 - footer_bytes, footer_bytes + 8, budget, etag
    )
    require(raw[-8:] == length_trailer, "trailer_changed")
    require(etag == observed_etag, "validator_changed")
    metadata = pq.read_metadata(pa.BufferReader(b"PAR1" + raw))
    schema = metadata.schema.to_arrow_schema()
    require(schema.names == ["x", "y", "embedding"], "schema_columns")
    require(
        all(schema.field(k).type == pa.int32() for k in ("x", "y"))
        and schema.field("embedding").type == pa.list_(pa.float32()),
        "schema_types",
    )
    require(metadata.num_rows > 0, "empty_bag")
    return path, total, metadata.num_rows, sha256(raw).hexdigest(), etag is not None


def canonical_sha(rows):
    return sha256(
        json.dumps(rows, separators=(",", ":"), ensure_ascii=True).encode()
    ).hexdigest()


def csv_spans(raw):
    """Parse CSV framing without decoding cells, including quoted multiline fields."""
    offset = 0
    fields = []
    while offset < len(raw):
        match = CSV_FIELD.match(raw, offset)
        require(match is not None and match.end() > offset, "mapping_csv_framing")
        fields.append(match.span(1))
        offset = match.end()
        if match[2] == b",":
            if offset < len(raw):
                continue
            fields.append((offset, offset))
        yield fields
        fields = []
    require(not fields, "mapping_csv_framing")


def csv_cell(raw, span):
    start, end = span
    field = raw[start:end]
    if field.startswith(b'"'):
        field = field[1:-1].replace(b'""', b'"')
    return field


def verify_mapping(raw, expected):
    require(sha256(raw).hexdigest() == MAPPING_SHA, "mapping_digest")
    raw = raw.removeprefix(b"\xef\xbb\xbf")
    records = csv_spans(raw)
    header = [csv_cell(raw, span).decode("utf-8") for span in next(records)]
    require(len(set(header)) == len(header), "mapping_header_duplicate")
    require(
        {"path", "split", "mammaprint_index"}.issubset(header), "index_mapping_header"
    )
    split_index, path_index = header.index("split"), header.index("path")
    ordered = {split: [] for split in SPLITS}
    seen = set()
    for fields in records:
        require(len(fields) == len(header), "mapping_column_count")
        split = csv_cell(raw, fields[split_index])
        if split not in (b"train", b"val"):
            continue
        split = split.decode("ascii")
        path = csv_cell(raw, fields[path_index]).decode("utf-8")
        stem = PurePosixPath(path).stem
        if stem not in expected["train"] and stem not in expected["val"]:
            continue
        require(
            stem in expected[split] and stem not in seen, "mapping_split_or_duplicate"
        )
        seen.add(stem)
        ordered[split].append(stem)
    require(
        all(set(ordered[split]) == expected[split] for split in SPLITS),
        "mapping_incomplete_join",
    )
    return {split: canonical_sha(stems) for split, stems in ordered.items()}


def scan(mapping, budget):
    opener = build_opener(NoRedirect())
    listings = {
        split: inventory(opener, split, run, n, budget)
        for split, (run, n) in SPLITS.items()
    }
    expected = {
        split: {PurePosixPath(path).stem for path, _ in rows}
        for split, rows in listings.items()
    }
    require(not expected["train"] & expected["val"], "overlapping_train_val")
    with mapping.open("rb") as stream:
        raw = stream.read(MAX_MAPPING_BYTES + 1)
    require(len(raw) <= MAX_MAPPING_BYTES, "mapping_byte_limit")
    mapping_order_sha = verify_mapping(raw, expected)
    del raw
    summaries = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for split, (run, _) in SPLITS.items():
            items = []
            for block in batched(listings[split], MAX_WORKERS):
                futures = [
                    pool.submit(footer, run, path, total, budget)
                    for path, total in block
                ]
                items.extend(future.result() for future in futures)
            row_counts = [item[2] for item in items]
            require(max(row_counts) == MAX_ROWS[split], "bag_maximum_changed")
            summaries[split] = {
                "file_count": len(items),
                "listed_bytes": sum(item[1] for item in items),
                "min_tiles": min(row_counts),
                "max_tiles": max(row_counts),
                "total_tiles": sum(row_counts),
                "list_sha256": LIST_SHA[split],
                "ordered_footer_inventory_sha256": canonical_sha(
                    [item[:4] for item in items]
                ),
                "strong_validator_files": sum(item[4] for item in items),
                "ordered_mapping_stems_sha256": mapping_order_sha[split],
            }
    require(
        budget.requests == MAX_REQUESTS and set(summaries) == set(SPLITS),
        "incomplete_scan",
    )
    return {
        "status": "verified_metadata",
        "splits": summaries,
        "mapping_sha256": MAPPING_SHA,
        "index_mapping_column_present": True,
        "decoded_assay_values": False,
        "data_feature_pages_read": False,
        "whole_file_hash_verified": False,
        "per_row_embedding_width_verified": False,
        "schema": {"x": "int32", "y": "int32", "embedding": "list<float32>"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", type=Path, required=True)
    args = parser.parse_args()
    budget = Budget()
    try:
        result = scan(args.mapping, budget)
        budget.remaining()
    except HTTPError as error:
        result = {
            "status": "blocked",
            "diagnostic": "http_transport",
            "http_status": error.code,
        }
        error.close()
    except HTTPException:
        result = {"status": "blocked", "diagnostic": "http_protocol"}
    except (OSError, ValueError, KeyError, TypeError, StopIteration) as error:
        diagnostic = str(error) if type(error) is ValueError else type(error).__name__
        if not re.fullmatch(r"[a-z0-9_]+", diagnostic):
            diagnostic = "invalid_metadata"
        result = {"status": "blocked", "diagnostic": diagnostic}
    result.update(
        requests=budget.requests,
        body_bytes=budget.bytes_read,
        elapsed_seconds=round(monotonic() - budget.started, 3),
    )
    print("e529_metadata_result=" + json.dumps(result, sort_keys=True), flush=True)
    return 0 if result["status"] == "verified_metadata" else 1


if __name__ == "__main__":
    raise SystemExit(main())
