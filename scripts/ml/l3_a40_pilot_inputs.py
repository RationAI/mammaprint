"""Verify staged L3 sources and project only the permitted index rows."""

import argparse
import csv
import io
import json
import math
import re
import struct
from hashlib import sha256
from pathlib import Path, PurePosixPath

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.ml import e529_l3_readiness as e529


LAYOUT = ("x", "y", "embedding")
SCHEMA = {"x": "int32", "y": "int32", "embedding": "list<float32>"}
FILE_NAME = re.compile(r"[A-Za-z0-9._-]+\.parquet\Z")
LIST_FIELDS = (
    "file_count",
    "listed_bytes",
    "list_sha256",
    "ordered_listing_stems_sha256",
)
FOOTER_FIELDS = (
    *LIST_FIELDS,
    "min_tiles",
    "max_tiles",
    "total_tiles",
    "ordered_footer_inventory_sha256",
)
E529_LINE = b"e529_recovery_result="


class PilotInputError(ValueError):
    """A message safe to emit in aggregate pilot logs."""


def require(condition, diagnostic):
    if not condition:
        raise PilotInputError(diagnostic)


def read_receipt(path, expected_sha, phase):
    with path.open("rb") as stream:
        raw = stream.read(1024 * 1024 + 1)
    require(len(raw) <= 1024 * 1024, "receipt exceeds size bound")
    require(sha256(raw).hexdigest() == expected_sha, "receipt digest differs")
    receipt = json.loads(raw.removeprefix(E529_LINE))
    require(
        receipt["phase"] == phase
        and receipt["status"] == f"verified_{phase}_metadata"
        and receipt["decoded_assay_values"] is False
        and receipt["data_feature_pages_read"] is False
        and set(receipt["splits"]) == set(e529.SPLITS),
        "unexpected E529 receipt scope",
    )
    return receipt


def match_receipts(mapping, footer):
    require(
        mapping["mapping_sha256"] == e529.MAPPING_SHA
        and mapping["index_mapping_column_present"] is True
        and mapping["requests"] == 2
        and footer["requests"] == e529.MAX_REQUESTS
        and footer["schema"] == SCHEMA
        and footer["whole_file_hash_verified"] is False
        and footer["per_row_embedding_width_verified"] is False,
        "unexpected E529 metadata guarantees",
    )
    for split, (_, expected_count) in e529.SPLITS.items():
        mapped, stated = mapping["splits"][split], footer["splits"][split]
        require(
            all(mapped[name] == stated[name] for name in LIST_FIELDS)
            and stated["file_count"] == expected_count
            and stated["list_sha256"] == e529.LIST_SHA[split]
            and stated["max_tiles"] == e529.MAX_ROWS[split],
            "E529 mapping and footer metadata do not agree",
        )


def local_footer(path):
    """Read the same footer/trailer byte span that E529 hashed remotely."""
    with path.open("rb") as stream:
        require(stream.read(4) == b"PAR1", "invalid Parquet header")
        stream.seek(0, 2)
        total = stream.tell()
        require(total > 12, "invalid staged Parquet size")
        stream.seek(-8, 2)
        trailer = stream.read(8)
        length, magic = struct.unpack("<I4s", trailer)
        require(
            magic == b"PAR1"
            and 0 < length <= e529.MAX_FOOTER_BYTES
            and total - 8 - length >= 4,
            "invalid staged Parquet trailer",
        )
        stream.seek(-8 - length, 2)
        raw = stream.read(length + 8)
    require(
        len(raw) == length + 8 and raw[-8:] == trailer,
        "staged Parquet trailer changed",
    )
    metadata = pq.read_metadata(pa.BufferReader(b"PAR1" + raw))
    schema = metadata.schema.to_arrow_schema()
    require(
        tuple(schema.names) == LAYOUT
        and all(schema.field(axis).type == pa.int32() for axis in ("x", "y"))
        and schema.field("embedding").type == pa.list_(pa.float32())
        and metadata.num_rows > 0,
        "staged Parquet schema or bag size differs",
    )
    return total, metadata.num_rows, sha256(raw).hexdigest()


def scan_split(directory, split, expected):
    require(
        not directory.is_symlink() and directory.is_dir(),
        "staged split must be a regular directory",
    )
    paths = sorted(directory.iterdir())
    require(len(paths) == expected["file_count"], "staged split file count differs")
    inventory, counts = [], {}
    for path in paths:
        require(
            not path.is_symlink() and path.is_file() and FILE_NAME.fullmatch(path.name),
            "unexpected entry in the staged split",
        )
        require(
            PurePosixPath(path.stem).with_suffix(".parquet").name == path.name,
            "staged filename is incompatible with SpatialScaleDataset",
        )
        total, rows, footer_sha = local_footer(path)
        inventory.append((f"embeddings_{split}/{path.name}", total, rows, footer_sha))
        counts[path.stem] = rows
    require(bool(counts), "staged split has no bags")
    summary = {
        "file_count": len(paths),
        "listed_bytes": sum(item[1] for item in inventory),
        "list_sha256": e529.canonical_sha([item[:2] for item in inventory]),
        "ordered_listing_stems_sha256": e529.canonical_sha(list(counts)),
        "ordered_footer_inventory_sha256": e529.canonical_sha(inventory),
        "min_tiles": min(counts.values()),
        "max_tiles": max(counts.values()),
        "total_tiles": sum(counts.values()),
    }
    require(
        summary == {key: expected[key] for key in FOOTER_FIELDS},
        "staged split metadata differs from E529",
    )
    return counts, summary


def project_mapping(raw, counts, expected_order):
    require(
        sha256(raw).hexdigest() == e529.MAPPING_SHA, "original mapping digest differs"
    )
    raw = raw.removeprefix(b"\xef\xbb\xbf")
    fields = e529.csv_spans(raw)
    header = [e529.csv_cell(raw, span).decode("utf-8") for span in next(fields)]
    required = ("path", "split", "mammaprint_index")
    require(
        len(set(header)) == len(header) and set(required) <= set(header),
        "mapping header differs",
    )
    path_index, split_index, label_index = (header.index(name) for name in required)
    expected = {stem: split for split, items in counts.items() for stem in items}
    require(
        len(expected) == sum(map(len, counts.values())), "staged split rosters overlap"
    )
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(required)
    seen = set()
    ordered = {split: [] for split in counts}
    for record in fields:
        require(len(record) == len(header), "mapping row framing differs")
        split_cell = e529.csv_cell(raw, record[split_index])
        if split_cell not in (b"train", b"val"):
            continue
        split = split_cell.decode("ascii")
        stem = PurePosixPath(
            e529.csv_cell(raw, record[path_index]).decode("utf-8")
        ).stem
        if stem not in expected:
            continue
        require(
            expected[stem] == split and stem not in seen,
            "mapping split or uniqueness differs",
        )
        label = e529.csv_cell(raw, record[label_index]).decode("ascii")
        try:
            valid = math.isfinite(float(label))
        except ValueError:
            valid = False
        require(valid, "admitted index label is missing or nonfinite")
        writer.writerow((f"{stem}.parquet", split, label))
        ordered[split].append(stem)
        seen.add(stem)
    for split, stems in ordered.items():
        require(
            set(stems) == set(counts[split])
            and e529.canonical_sha(stems) == expected_order[split],
            "projected mapping roster or order differs from E529",
        )
    return output.getvalue().encode(), ordered


def bind_inputs(staged, original_mapping, map_receipt, footer_receipt, output):
    match_receipts(map_receipt, footer_receipt)
    require(
        not output.exists() and not output.is_symlink(),
        "pilot input receipt path already exists",
    )
    require(
        not staged.is_symlink()
        and {entry.name for entry in staged.iterdir()} == set(e529.SPLITS),
        "expected only staged train and validation directories",
    )
    counts, summaries = {}, {}
    for split in e529.SPLITS:
        counts[split], summaries[split] = scan_split(
            staged / split, split, footer_receipt["splits"][split]
        )
    with original_mapping.open("rb") as stream:
        raw = stream.read(e529.MAX_MAPPING_BYTES + 1)
    require(len(raw) <= e529.MAX_MAPPING_BYTES, "original mapping exceeds size bound")
    expected_order = {
        split: row["ordered_mapping_stems_sha256"]
        for split, row in map_receipt["splits"].items()
    }
    projected, ordered = project_mapping(raw, counts, expected_order)
    lock = {
        "projection_sha256": sha256(projected).hexdigest(),
        "splits": {
            split: {
                "stems": ordered[split],
                "rows": [counts[split][stem] for stem in ordered[split]],
            }
            for split in ordered
        },
    }
    encoded = json.dumps(
        lock, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    output.mkdir(mode=0o700)
    (output / "mapping.csv").write_bytes(projected)
    (output / "input-lock.private.json").write_bytes(encoded)
    return {
        "status": "verified_staged_metadata",
        "splits": summaries,
        "projected_mapping_sha256": lock["projection_sha256"],
        "input_lock_sha256": sha256(encoded).hexdigest(),
        "per_row_embedding_width_verified": False,
        "whole_file_hash_verified": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "staged",
        "original-mapping",
        "map-receipt",
        "footer-receipt",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("map-receipt-sha", "footer-receipt-sha"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    try:
        result = bind_inputs(
            args.staged,
            args.original_mapping,
            read_receipt(args.map_receipt, args.map_receipt_sha, "mapping"),
            read_receipt(args.footer_receipt, args.footer_receipt_sha, "footer"),
            args.output,
        )
    except PilotInputError as error:
        parser.exit(1, f"L3 pilot input gate failed: {error}\n")
    except (OSError, ValueError, TypeError, KeyError, StopIteration, struct.error):
        parser.exit(1, "L3 pilot input gate failed on invalid data or receipt\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
