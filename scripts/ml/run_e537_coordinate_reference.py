"""Verify the original CM5 train coordinates through explicit read-only ranges."""

import argparse
import bisect
import io
import json
import os
import re
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPException
from itertools import batched, pairwise
from pathlib import Path, PurePosixPath
from threading import Lock
from time import monotonic
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from scripts.ml import e529_l3_readiness as transport
from scripts.ml import h1_l2_tile_budget_inputs as compiler
from scripts.ml.audit_e509_p1_pairing import (
    ROSTER_SHA,
    SOURCES,
    WIDTH,
    verify_inventory,
)
from scripts.ml.pool_magnification_masks import Archive


SCOPE = "original_training_cm5_archive_coordinates_vs_original_tiler"
CM5 = SOURCES["cm5"]
_, RUN, _, FOLDER = CM5["uri"].removeprefix("mlflow-artifacts:/").split("/")
PATH_ROOT = f"/secure_mlflow/3/{RUN}/artifacts/{FOLDER}/"
LOCAL = {
    "roster": ("roster.csv", ROSTER_SHA),
    "slides": ("l2-slides.parquet", compiler.TILER_SLIDES_SHA),
    "tiles": ("l2-tiles.parquet", compiler.TILER_TILES_SHA),
}
LOCAL_SIZES = {"roster": 54_910, "slides": 171_598, "tiles": 67_490_364}
WORKERS = 4
MAX_ROW_GROUPS = 4
MAX_ROWS_PER_BAG = 65_535
MAX_UNCOMPRESSED_COORDINATE_CHUNK = 2 * 1024**2
MAX_FOOTER_BYTES = 180_000
MAX_PAGE_BYTES = 400_000
MAX_LISTING_BYTES = 1024 * 1024
MAX_BYTES = 256 * 1024**2
MAX_REQUESTS = 1 + compiler.TRAIN_SLIDES * (3 + 2 * MAX_ROW_GROUPS)
INACTIVITY_SECONDS = 12
WORK_SECONDS = 1160
DEADLINE_SECONDS = 1200
STRONG_ETAG = re.compile(r'"[\x21\x23-\x7e]*"\Z')
PARQUET_NAME = re.compile(r"[A-Za-z0-9._-]+\.parquet\Z")


class ReferenceError(Exception):
    """Use a fixed redacted failure reason."""


def require(condition, reason):
    if not condition:
        raise ReferenceError(reason)


class Budget:
    def __init__(self):
        self.lock = Lock()
        self.start = monotonic()
        self.requests = 0
        self.reserved = 0
        self.read = 0

    def remaining(self):
        remaining = WORK_SECONDS - (monotonic() - self.start)
        require(remaining > 0, "wall_budget")
        return min(INACTIVITY_SECONDS, remaining)

    def take(self, maximum):
        with self.lock:
            require(self.requests < MAX_REQUESTS, "request_budget")
            require(self.reserved + maximum <= MAX_BYTES, "body_budget")
            self.requests += 1
            self.reserved += maximum
        return self.remaining()

    def body(self, response, size, *, check_eof=False):
        blocks = []
        remaining = size
        while remaining:
            self.remaining()
            block = response.read1(min(65_536, remaining))
            if not block:
                break
            require(len(block) <= remaining, "body_length")
            with self.lock:
                self.read += len(block)
            blocks.append(block)
            remaining -= len(block)
        if check_eof:
            require(remaining > 0, "listing_body_limit")
        else:
            require(remaining == 0, "body_length")
        return b"".join(blocks)


def request(opener, budget, url, headers, maximum):
    timeout = budget.take(maximum)
    return opener.open(
        Request(url, headers={"Accept-Encoding": "identity"} | headers),
        timeout=timeout,
    )


def listing(opener, budget, roster):
    url = transport.MLFLOW + "?" + urlencode({"run_id": RUN, "path": FOLDER})
    with request(opener, budget, url, {}, MAX_LISTING_BYTES + 1) as response:
        headers = response.headers
        length = headers.get_all("Content-Length")
        transfer = headers.get_all("Transfer-Encoding")
        require(
            response.status == 200
            and response.geturl() == url
            and headers.get_content_type() == "application/json"
            and headers.get_all("Content-Encoding") in (None, ["identity"]),
            "listing_headers",
        )
        if (
            length is not None
            and len(length) == 1
            and length[0].isdigit()
            and 0 < int(length[0]) <= MAX_LISTING_BYTES
            and transfer is None
        ):
            raw = budget.body(response, int(length[0]))
        elif length is None and transfer == ["chunked"]:
            raw = budget.body(response, MAX_LISTING_BYTES + 1, check_eof=True)
        else:
            raise ReferenceError("listing_framing")
    document = json.loads(raw)
    require(not document.get("next_page_token"), "listing_pagination")
    observed = {}
    for row in document["files"]:
        path = PurePosixPath(row["path"])
        require(
            row["is_dir"] is False
            and path.parent.as_posix() == FOLDER
            and row["path"] == f"{FOLDER}/{path.name}"
            and PARQUET_NAME.fullmatch(path.name)
            and path.stem not in observed,
            "listing_paths",
        )
        observed[path.stem] = {"name": path.name, "bytes": row["file_size"]}
    try:
        verify_inventory(Archive(CM5["uri"], None, observed), CM5, roster)
    except ValueError:
        raise ReferenceError("listing_inventory") from None
    return {
        slide: observed[slide] for slide in roster if roster[slide]["split"] == "train"
    }


def read_range(opener, budget, url, total, start, size, validator=None):
    require(0 < size <= MAX_PAGE_BYTES and 0 <= start <= total - size, "range_bounds")
    end = start + size - 1
    headers = {"Range": f"bytes={start}-{end}"}
    if validator is not None and validator[0] is not None:
        headers |= {"If-Match": validator[0], "If-Range": validator[0]}
    with request(opener, budget, url, headers, size) as response:
        values = response.headers
        require(
            response.status == 206
            and response.geturl() == url
            and values.get_all("Content-Range") == [f"bytes {start}-{end}/{total}"]
            and values.get_all("Content-Length") == [str(size)]
            and values.get_all("Content-Encoding") in (None, ["identity"])
            and values.get_all("Transfer-Encoding") is None,
            "range_framing",
        )
        tags = values.get_all("ETag")
        modified = values.get_all("Last-Modified")
        require(
            (tags is None or len(tags) == 1)
            and (modified is None or len(modified) == 1),
            "range_validator",
        )
        etag = tags[0] if tags and STRONG_ETAG.fullmatch(tags[0]) else None
        current = etag, modified[0] if modified else None
        require(validator is None or validator == current, "range_validator")
        return budget.body(response, size), current


class ProjectedObject(io.RawIOBase):
    """Expose only in-memory x/y ranges to Arrow and reject all missing bytes."""

    def __init__(self, total, ranges):
        self.total = total
        self.ranges = sorted(ranges)
        self.starts = [start for start, _ in self.ranges]
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        result = (
            offset
            + {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.total}[
                whence
            ]
        )
        require(0 <= result <= self.total, "local_projection_seek")
        self.position = result
        return result

    def readinto(self, buffer):
        if not len(buffer) or self.position == self.total:
            return 0
        idx = bisect.bisect_right(self.starts, self.position) - 1
        require(idx >= 0, "local_unprojected_page")
        start, data = self.ranges[idx]
        lo = self.position - start
        hi = lo + len(buffer)
        require(hi <= len(data), "local_unprojected_page")
        buffer[:] = data[lo:hi]
        self.position += len(buffer)
        return len(buffer)


def select_spans(metadata, end_of_pages):
    schema = metadata.schema.to_arrow_schema()
    require(schema.names == ["x", "y", "embedding"], "parquet_schema_or_rows")
    vector = schema.field("embedding").type
    require(
        all(pa.types.is_integer(schema.field(k).type) for k in ("x", "y"))
        and (
            pa.types.is_list(vector)
            or pa.types.is_large_list(vector)
            or pa.types.is_fixed_size_list(vector)
        )
        and vector.value_type == pa.float32()
        and (not pa.types.is_fixed_size_list(vector) or vector.list_size == WIDTH)
        and 0 < metadata.num_rows <= MAX_ROWS_PER_BAG
        and 0 < metadata.num_row_groups <= MAX_ROW_GROUPS,
        "parquet_schema_or_rows",
    )
    all_spans = []
    selected = []
    rows = 0
    for i in range(metadata.num_row_groups):
        group = metadata.row_group(i)
        rows += group.num_rows
        require(group.num_rows > 0 and group.num_columns == 3, "row_group_schema")
        seen = set()
        for col in range(group.num_columns):
            chunk = group.column(col)
            path = chunk.path_in_schema
            name = "embedding" if path.startswith("embedding.") else path
            require(
                name in {"x", "y", "embedding"}
                and name not in seen
                and not chunk.file_path,
                "row_group_column",
            )
            seen.add(name)
            offsets = [
                value
                for value in (chunk.dictionary_page_offset, chunk.data_page_offset)
                if value is not None
            ]
            require(bool(offsets), "row_group_page_offset")
            start = min(offsets)
            end = start + chunk.total_compressed_size
            require(
                4 <= start < end <= end_of_pages
                and all(start <= value < end for value in offsets),
                "row_group_page_bounds",
            )
            all_spans.append((start, end))
            if name in {"x", "y"}:
                require(
                    0
                    < chunk.total_uncompressed_size
                    <= MAX_UNCOMPRESSED_COORDINATE_CHUNK,
                    "coordinate_chunk_size",
                )
                selected.append((start, end))
    all_spans.sort()
    require(
        all(left[1] <= right[0] for left, right in pairwise(all_spans)),
        "overlapping_column_chunks",
    )
    require(
        rows == metadata.num_rows
        and len(selected) == 2 * metadata.num_row_groups
        and sum(end - start for start, end in selected) <= MAX_PAGE_BYTES,
        "coordinate_page_budget",
    )
    return sorted(selected)


def archive_bag(opener, budget, info):
    total = info["bytes"]
    url = transport.XOPAT + "?" + urlencode({"path": PATH_ROOT + info["name"]})
    tail, validator = read_range(opener, budget, url, total, total - 8, 8)
    footer_size, magic = struct.unpack("<I4s", tail)
    pages_end = total - 8 - footer_size
    require(
        magic == b"PAR1" and 0 < footer_size <= MAX_FOOTER_BYTES and pages_end > 4,
        "parquet_footer",
    )
    footer, _ = read_range(
        opener, budget, url, total, pages_end, footer_size, validator
    )
    metadata = pq.read_metadata(pa.BufferReader(b"PAR1" + footer + tail))
    selected = select_spans(metadata, pages_end)
    payload = [(0, b"PAR1")]
    for start, end in selected:
        block, _ = read_range(opener, budget, url, total, start, end - start, validator)
        payload.append((start, block))
    if validator[0] is None:
        repeated, _ = read_range(
            opener, budget, url, total, pages_end, footer_size + 8, validator
        )
        require(repeated == footer + tail, "parquet_footer_changed")
    with (
        pa.PythonFile(ProjectedObject(total, payload), mode="r") as source,
        pq.ParquetFile(
            source, metadata=metadata, pre_buffer=False, buffer_size=0
        ) as parquet,
    ):
        table = parquet.read(columns=["x", "y"], use_threads=False)
    x, y = [table[key].combine_chunks() for key in ("x", "y")]
    require(
        not (x.null_count or y.null_count) and len(x) == metadata.num_rows,
        "coordinate_row_count",
    )
    coordinates = np.column_stack((x.to_numpy(), y.to_numpy()))
    require(not np.any(coordinates % compiler.STRIDE), "coordinate_lattice")
    keys = np.sort(compiler.native_keys(coordinates))
    return (
        len(keys),
        compiler.coordinate_digest(keys),
        sha256(footer + tail).hexdigest(),
        validator[0] is not None,
    )


def tiler_paths(slides, ids):
    paths = ds.dataset(slides, format="parquet").to_table(
        columns=["path"], use_threads=False
    )
    wanted = set(ids)
    selected = {}
    for value in paths["path"].to_pylist():
        require(isinstance(value, str) and value.startswith("/"), "tiler_path_metadata")
        stem = PurePosixPath(value).stem
        if stem not in wanted:
            continue
        require(stem not in selected, "tiler_stem_alias")
        selected[stem] = value
    require(set(selected) == wanted, "tiler_training_paths")
    return [selected[slide] for slide in ids]


def local_inputs(sources):
    require(
        sources.is_absolute()
        and sources.is_dir()
        and not sources.is_symlink()
        and sources.stat().st_uid == os.geteuid()
        and sources.stat().st_mode & 0o077 == 0,
        "local_source_directory_custody",
    )
    for role, (filename, digest) in LOCAL.items():
        path = sources / filename
        require(
            path.is_file()
            and not path.is_symlink()
            and path.stat().st_uid == os.geteuid()
            and path.stat().st_mode & 0o077 == 0
            and path.stat().st_size == LOCAL_SIZES[role],
            "local_source_custody",
        )
        compiler.sealed(path, digest)
    lock = compiler.binder.load_lock(compiler.LOCK)
    roster = compiler.binder.load_reference_roster(
        {
            "reference_roster": {
                "path": str(sources / LOCAL["roster"][0]),
                "sha256": ROSTER_SHA,
            }
        }
    )
    ids = sorted(slide for slide, row in roster.items() if row["split"] == "train")
    require(
        len(ids) == compiler.TRAIN_SLIDES
        and compiler.canonical_sha(ids) == lock["canonical_training_order_sha256"],
        "training_roster",
    )
    return roster, ids


def run(sources, budget):
    roster, ids = local_inputs(sources)
    slide_file = sources / LOCAL["slides"][0]
    tiler_ids = compiler.train_tiler_keys(slide_file, tiler_paths(slide_file, ids))
    opener = build_opener(ProxyHandler({}), transport.NoRedirect())
    files = listing(opener, budget, roster)
    rows = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for batch in batched(ids, WORKERS):
            rows.extend(
                pool.map(lambda slide: archive_bag(opener, budget, files[slide]), batch)
            )
    counts, digests, footers, validators = zip(*rows, strict=True)
    require(sum(counts) == compiler.TRAIN_L2_TILES, "original_train_tile_total")
    offsets, keys = compiler.project_tiles(
        sources / LOCAL["tiles"][0],
        tiler_ids,
        np.asarray(counts, dtype="<i8"),
        np.asarray(digests, dtype="S64"),
    )
    return {
        "training_bags": len(rows),
        "training_coordinates": int(offsets[-1]),
        "exact_sorted_coordinate_digest_matches": len(rows),
        "canonical_training_order_sha256": compiler.canonical_sha(ids),
        "canonical_offsets_sha256": sha256(memoryview(offsets)).hexdigest(),
        "canonical_native_keys_sha256": sha256(memoryview(keys)).hexdigest(),
        "ordered_archive_geometry_sha256": compiler.canonical_sha(
            list(zip(counts, digests, footers, strict=True))
        ),
        "archive_strong_validator_bags": int(sum(validators)),
        "archive_inventory_sha256": CM5["inventory_sha256"],
        "input_hashes": {name: pin for name, (_, pin) in LOCAL.items()},
    }


RECEIPT_SCOPE = {
    "experiment": "E537",
    "scope": SCOPE,
    "embedding_values_decoded": False,
    "assay_values_decoded": False,
    "coordinate_packet_persisted": False,
}


def execute(sources):
    budget = Budget()
    receipt = RECEIPT_SCOPE.copy()
    try:
        receipt |= {"status": "verified"} | run(sources, budget)
    except ReferenceError as error:
        receipt |= {"status": "blocked", "reason": str(error)}
    except (
        OSError,
        EOFError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        HTTPException,
        URLError,
        pa.ArrowException,
    ):
        receipt |= {"status": "blocked", "reason": "source_or_projection_failed"}
    print(
        json.dumps(
            receipt
            | {
                "requests": budget.requests,
                "body_bytes": budget.read,
                "body_bytes_reserved": budget.reserved,
                "elapsed_seconds": monotonic() - budget.start,
            },
            sort_keys=True,
        )
    )
    if receipt["status"] != "verified":
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import sys; from pathlib import Path; "
                "from scripts.ml.run_e537_coordinate_reference import execute; execute(Path(sys.argv[1]))",
                str(args.sources),
            ],
            cwd=Path(__file__).resolve().parents[2],
            timeout=DEADLINE_SECONDS,
            capture_output=True,
            text=True,
            check=False,
        )
    except subprocess.TimeoutExpired:
        print(
            json.dumps(
                RECEIPT_SCOPE | {"status": "blocked", "reason": "hard_deadline"},
                sort_keys=True,
            )
        )
        raise SystemExit(124) from None
    if result.stdout:
        print(result.stdout, end="")
    else:
        print(
            json.dumps(
                RECEIPT_SCOPE
                | {"status": "blocked", "reason": "worker_output_missing"},
                sort_keys=True,
            )
        )
        raise SystemExit(1)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
