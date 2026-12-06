"""Pool development L1 bags only after matching tile coordinates across encoders."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from preprocessing.slide_statistics import (
    _matrix,
    _staged_file,
    digest,
    file_digest,
    write_json,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import Archive, coordinates


ROSTER_SHA256 = "04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54"
SPLIT_COUNTS = {"train": 1428, "val": 304}
DIMENSIONS = {"virchow2": 2560, "h_optimus_0": 1536, "h_optimus_1": 1536}
GROUPS = ("cm5", "tissue")
STRIDE = 224
BLOCK_ROWS = 512
COLUMNS = ["x", "y", "embedding"]
ARCHIVE_URI = re.compile(
    r"mlflow-artifacts:/3/[a-f0-9]{32}/artifacts/(?:[a-zA-Z0-9_-]+/)*([a-zA-Z0-9_-]+)"
)
SPEC_KEYS = {
    "uri",
    "inventory_sha256",
    "compressed_listed_bytes",
    "largest_listed_file",
    "exact_roster_matches",
}


def load_plan(path: Path, checksum: str, group: str) -> dict:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError("Optimus input lock checksum mismatch")
    lock = json.loads(raw)
    if (
        set(lock) != {"card_commit", "roster_sha256", "groups"}
        or not re.fullmatch(r"[a-f0-9]{40}", lock["card_commit"])
        or lock["roster_sha256"] != ROSTER_SHA256
        or set(lock["groups"]) != set(GROUPS)
        or group not in GROUPS
    ):
        raise ValueError("Optimus lock does not bind the fixed cards and cohort")
    sources = lock["groups"][group]
    if set(sources) != set(DIMENSIONS):
        raise ValueError("Expected one archive configuration per encoder")
    seen = set()
    for encoder, scopes in sources.items():
        if set(scopes) != set(SPLIT_COUNTS) and (
            encoder == "virchow2" or set(scopes) != {"all"}
        ):
            raise ValueError(f"Incorrect archive scopes for {encoder}")
        for scope, spec in scopes.items():
            if set(spec) != SPEC_KEYS:
                raise ValueError(f"Incomplete inventory lock for {encoder} {scope}")
            uri = spec["uri"]
            match = ARCHIVE_URI.fullmatch(uri)
            valid_leaf = match and (
                match[1] == "embeddings"
                if scope == "all"
                else (
                    match[1] == scope or match[1].endswith((f"_{scope}", f"-{scope}"))
                )
            )
            expected_rows = (
                sum(SPLIT_COUNTS.values()) if scope == "all" else SPLIT_COUNTS[scope]
            )
            if (
                not valid_leaf
                or any(part.lower() == "test" for part in uri.split("/"))
                or uri in seen
                or not re.fullmatch(r"[a-f0-9]{64}", spec["inventory_sha256"])
                or type(spec["exact_roster_matches"]) is not int
                or spec["exact_roster_matches"] != expected_rows
                or type(spec["largest_listed_file"]) is not int
                or type(spec["compressed_listed_bytes"]) is not int
                or not 0
                < spec["largest_listed_file"]
                <= spec["compressed_listed_bytes"]
            ):
                raise ValueError(
                    f"Invalid distinct development archive for {encoder} {scope}"
                )
            seen.add(uri)
    return {"card_commit": lock["card_commit"], "sources": sources}


def verified_archives(sources, roster):
    by_split = {
        split: {name for name, row in roster.items() if row["split"] == split}
        for split in SPLIT_COUNTS
    }
    archives, receipts = {}, []
    for encoder in DIMENSIONS:
        for scope, spec in sorted(sources[encoder].items()):
            archive = Archive.open(spec["uri"])
            expected = set(roster) if scope == "all" else by_split[scope]
            missing = expected - archive.files.keys()
            wrong = (
                set()
                if scope == "all"
                else (archive.files.keys() & roster.keys()) - expected
            )
            if missing or wrong:
                by_reason = {
                    split: {
                        "missing": len(missing & names),
                        "wrong_split": len(wrong & names),
                    }
                    for split, names in by_split.items()
                }
                raise ValueError(
                    f"{encoder} {scope} development roster mismatch {by_reason}"
                )
            allowed = {name: archive.files[name] for name in sorted(expected)}
            inventory = {
                name: {"name": entry["name"], "bytes": entry["bytes"]}
                for name, entry in allowed.items()
            }
            sizes = [row["bytes"] for row in inventory.values()]
            if (
                any(type(size) is not int or size <= 0 for size in sizes)
                or len(sizes) != spec["exact_roster_matches"]
                or sum(sizes) != spec["compressed_listed_bytes"]
                or max(sizes) != spec["largest_listed_file"]
                or digest(inventory) != spec["inventory_sha256"]
            ):
                raise ValueError(f"{encoder} {scope} development inventory changed")
            # Keep the loader's addressable member list restricted even for mixed archives.
            archives[encoder, scope] = Archive(archive.uri, archive.directory, allowed)
            receipts.append({"encoder": encoder, "scope": scope, **spec})
    return archives, receipts


def embedding_mean(archive: Archive, slide: str, width: int, scratch: Path):
    info = archive.files[slide]
    total = np.zeros(width, dtype=np.float64)
    location_chunks = []
    with (
        _staged_file(
            archive.uri, archive.directory, info["name"], info["bytes"], scratch
        ) as staged,
        pq.ParquetFile(staged) as source,
    ):
        schema = source.schema_arrow
        if any(schema.names.count(name) != 1 for name in COLUMNS):
            raise ValueError("Missing or ambiguous x, y or embedding field")
        embedding = schema.field("embedding").type
        if (
            not (
                pa.types.is_list(embedding)
                or pa.types.is_large_list(embedding)
                or pa.types.is_fixed_size_list(embedding)
            )
            or embedding.value_type != pa.float32()
            or (pa.types.is_fixed_size_list(embedding) and embedding.list_size != width)
        ):
            raise ValueError(f"Expected float32 embeddings with width {width}")
        for batch in source.iter_batches(
            batch_size=BLOCK_ROWS, columns=COLUMNS, use_threads=False
        ):
            total += _matrix(batch["embedding"], width).sum(axis=0, dtype=np.float64)
            location_chunks.append(batch.select(["x", "y"]))
    if not location_chunks:
        raise ValueError("Empty development embedding bag")
    xy = coordinates(pa.Table.from_batches(location_chunks), STRIDE, "development bag")
    return xy, (total / len(xy)).astype(np.float32)


def run(args):
    plan = load_plan(args.input_lock, args.input_lock_sha256, args.group)
    roster = load_reference_roster(
        {"reference_roster": {"path": str(args.roster), "sha256": ROSTER_SHA256}}
    )
    if (
        roster is None
        or Counter(row["split"] for row in roster.values()) != SPLIT_COUNTS
    ):
        raise ValueError("Development roster counts differ from the frozen split")
    output = args.output
    if output.exists() or not output.parent.is_dir() or not args.scratch.is_dir():
        raise ValueError(
            "Use a new output directory and existing output parent and scratch"
        )
    archives, receipts = verified_archives(plan["sources"], roster)
    counts = np.empty(len(roster), dtype=np.int64)
    means = {
        encoder: np.empty((len(roster), width), dtype=np.float32)
        for encoder, width in DIMENSIONS.items()
    }
    order_differences = {
        encoder: dict.fromkeys(SPLIT_COUNTS, 0) for encoder in DIMENSIONS
    }
    coordinate_hash = hashlib.sha256()
    for position, (slide, row) in enumerate(roster.items()):
        split = row["split"]
        reference = None
        for encoder, width in DIMENSIONS.items():
            scope = split if (encoder, split) in archives else "all"
            try:
                xy, means[encoder][position] = embedding_mean(
                    archives[encoder, scope], slide, width, args.scratch
                )
                ordered = xy[np.lexsort((xy[:, 1], xy[:, 0]))]
                if reference is None:
                    reference, original = ordered, xy
                    coordinate_hash.update(
                        json.dumps([slide, len(xy)], separators=(",", ":")).encode()
                    )
                    coordinate_hash.update(ordered.astype("<i8", copy=False).tobytes())
                    counts[position] = len(xy)
                elif not np.array_equal(reference, ordered):
                    raise ValueError(
                        f"Coordinate set differs from Virchow2 ({len(xy)} versus {len(reference)} tiles)"
                    )
                else:
                    order_differences[encoder][split] += int(
                        not np.array_equal(original, xy)
                    )
            except (OSError, ValueError) as error:
                raise ValueError(
                    f"{encoder} {split} at roster position {position + 1}: {error}"
                ) from error
        done = position + 1
        if done % 100 == 0 or done == len(roster):
            print(
                f"Matched {done}/{len(roster)} {args.group} development slides.",
                flush=True,
            )
    _, checked = verified_archives(plan["sources"], roster)
    if checked != receipts:
        raise ValueError("Development inventory receipts changed during pooling")
    splits = np.array([row["split"] for row in roster.values()])
    with TemporaryDirectory(prefix=".optimus-pool-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        pooled = stage / "pooled.npz"
        np.savez(
            pooled,
            slide_ids=list(roster),
            splits=splits,
            records=[row["record_num"] for row in roster.values()],
            folds=[row["fold"] for row in roster.values()],
            counts=counts,
            **means,
        )
        write_json(
            stage / "manifest.json",
            {
                "schema_version": 1,
                "group": args.group,
                "dimensions": DIMENSIONS,
                "split_counts": SPLIT_COUNTS,
                "tiles_by_split": {
                    split: int(counts[splits == split].sum()) for split in SPLIT_COUNTS
                },
                "coordinate_match": "exact_set",
                "coordinate_set_sha256": coordinate_hash.hexdigest(),
                "coordinate_order_differences": order_differences,
                "stride_pixels": STRIDE,
                "inventory": receipts,
                "archive_members_read": len(roster) * len(DIMENSIONS),
                "card_commit": plan["card_commit"],
                "input_lock_sha256": args.input_lock_sha256,
                "roster_sha256": ROSTER_SHA256,
                "worker_sha256": file_digest(Path(__file__)),
                "pooled_sha256": file_digest(pooled),
            },
        )
        if output.exists():
            raise FileExistsError(output)
        os.rename(stage, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--input-lock-sha256", required=True)
    for flag in ("input-lock", "roster", "scratch", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    os.umask(0o077)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
