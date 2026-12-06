"""Pool verified E84 L2 training views and convert the historical clean CM5 pool.

Use the augment command within a read-only mount of the project directory
containing l2-augmentation-v1. The clean command only needs the locked
historical development NPZ. Both commands require the exact E84 readiness
receipt and its frozen development roster. Outputs follow the input contract
in run_e87_l2_augmentation_ridge.py. There are no test, MLflow, or WSI reads.
"""

from __future__ import annotations

import argparse
import json
from hashlib import file_digest as stream_digest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from preprocessing.embedding_selection import EMBED_DIM
from preprocessing.slide_statistics import _matrix, digest, file_digest, write_json
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.run_e84_tiling_values_card_coverage import (
    AUG_ROOT,
    COORDINATES,
    EMBEDDING,
    SHA256,
    VIEW_NAMES,
    frozen_coordinates,
    load_selection,
    view_inventory,
)


BATCH_ROWS = 2048
VIEW_RECEIPT_KEYS = ("sha256", "tiles", "selection_digest")
CLEAN_KEYS = {
    "slide_ids",
    "splits",
    "records",
    "indices",
    "labels",
    "policy_ids",
    "features",
    "counts",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def load_scope(args):
    payload = args.e84_receipt.read_bytes()
    require(
        sha256(payload).hexdigest() == args.e84_sha256, "E84 receipt checksum mismatch"
    )
    receipt = json.loads(payload)
    require(
        receipt["stage"] == "e84_local_augmentation_card_coverage"
        and receipt["status"] == "ready",
        "Expected a ready E84 coverage receipt",
    )
    pin = {"path": str(args.roster), "sha256": receipt["reference_roster_sha256"]}
    roster = load_reference_roster({"reference_roster": pin})
    require(roster is not None, "Missing frozen development roster")
    partitions = {
        split: sorted(stem for stem, row in roster.items() if row["split"] == split)
        for split in ("train", "val")
    }
    require(
        {split: len(ids) for split, ids in partitions.items()}
        == receipt["expected_slides"],
        "Roster counts differ from E84",
    )
    require(
        receipt["verified_frozen_coordinate_slides"] == len(partitions["train"]),
        "E84 frozen training coordinates are incomplete",
    )
    return receipt, pin, roster, partitions


def checked_inventory(root, card, stems):
    inventory = view_inventory(root, card, stems)
    require(
        card["ready"]
        and card["verified_bags"]
        == card["parquet_slides"]
        == card["receipts"]
        == len(stems)
        and not any(
            card[k]
            for k in (
                "failed_bags",
                "missing_files",
                "extra_files",
                "missing_receipts",
                "extra_receipts",
            )
        )
        and all(card[k] == value for k, value in inventory.summary.items())
        and inventory.run_sha256 == card["production_run_json_sha256"]
        and inventory.registration == card["production_runtime"],
        "Production run or Parquet size inventory differs from E84",
    )
    return inventory


def completion_index(root, slides, expected_index_sha256):
    embedding_hashes, receipt_hashes = {}, {}
    for stem, row in slides.items():
        path = root / "complete" / f"{stem}.json"
        payload = path.read_bytes()
        receipt = json.loads(payload)
        require(
            all(k in receipt for k in VIEW_RECEIPT_KEYS)
            and receipt["tiles"] == row["tile_count"]
            and receipt["selection_digest"] == row["selection_digest"]
            and isinstance(receipt["sha256"], str)
            and SHA256.fullmatch(receipt["sha256"]),
            "Per-slide completion receipt differs from the frozen selection",
        )
        embedding_hashes[stem] = receipt["sha256"]
        receipt_hashes[stem] = sha256(payload).hexdigest()
    require(
        digest(embedding_hashes) == expected_index_sha256,
        "Embedding receipt hash index differs from E84",
    )
    return embedding_hashes, digest(receipt_hashes)


def pool_bag(path, expected_sha, coordinate_table, largest_bytes):
    expected_rows = len(coordinate_table)
    require(expected_rows > 0, "Cannot pool an empty bag")
    size = path.stat().st_size
    require(0 < size <= largest_bytes, "Embedding file size exceeds the E84 inventory")
    with path.open("rb") as stream:
        payload = stream.read(size + 1)
    require(
        len(payload) == size and sha256(payload).hexdigest() == expected_sha,
        "Embedding Parquet differs from its pinned completion checksum",
    )
    offset = 0
    total = np.zeros(EMBED_DIM, dtype=np.float64)
    columns = [*COORDINATES, "embedding"]
    with pq.ParquetFile(pa.BufferReader(payload)) as source:
        schema = source.schema_arrow
        require(
            source.metadata.num_rows == expected_rows
            and set(columns) <= set(schema.names)
            and all(pa.types.is_integer(schema.field(key).type) for key in COORDINATES)
            and schema.field("embedding").type == EMBEDDING,
            "Embedding footer differs from frozen coordinates or expected float32 vectors",
        )
        for batch in source.iter_batches(
            batch_size=BATCH_ROWS, columns=columns, use_threads=False
        ):
            coords = pa.Table.from_arrays(
                [batch[name] for name in COORDINATES], names=COORDINATES
            )
            require(
                coords.cast(coordinate_table.schema).equals(
                    coordinate_table.slice(offset, len(batch))
                ),
                "Embedding contains different ordered x,y rows",
            )
            total += _matrix(batch["embedding"], EMBED_DIM).sum(
                axis=0, dtype=np.float64
            )
            offset += len(batch)
    require(
        offset == expected_rows,
        "Decoded bag row count differs from the frozen selection",
    )
    return (total / expected_rows).astype(np.float32), size


def pool_view(root, card, selection, slides, stems, output, name):
    before = checked_inventory(root, card, set(stems))
    index, receipt_snapshot = completion_index(
        before.root, slides, card["recorded_embedding_sha256_index_sha256"]
    )
    n = len(stems)
    means = np.empty((n, EMBED_DIM), dtype=np.float32)
    counts = np.empty(n, dtype=np.int64)
    bytes_read = 0
    started = perf_counter()
    for i, stem in enumerate(stems):
        slide = slides[stem]
        coords = frozen_coordinates(
            selection.parent / "tiles" / f"{stem}.parquet", slide
        )
        file = before.root / "embeddings" / f"{stem}.parquet"
        means[i], size = pool_bag(
            file, index[stem], coords, card["largest_parquet_bytes"]
        )
        counts[i] = len(coords)
        bytes_read += size
        if (i + 1) % 100 == 0:
            print(f"E87 {name}: pooled {i + 1}/{n} bags", flush=True)
    after = checked_inventory(root, card, set(stems))
    after_index, after_snapshot = completion_index(
        after.root, slides, card["recorded_embedding_sha256_index_sha256"]
    )
    require(
        before == after and index == after_index and receipt_snapshot == after_snapshot,
        "View metadata changed during streaming",
    )
    require(
        bytes_read == card["known_parquet_bytes"]
        and int(counts.sum()) == card["verified_tile_rows"],
        "Decoded dataset mass differs from E84",
    )
    path = output / f"{name}.npz"
    np.savez_compressed(path, slide_ids=np.array(stems), features=means, counts=counts)
    return {
        "slides": n,
        "tiles": int(counts.sum()),
        "source_parquet_bytes": bytes_read,
        "elapsed_seconds": perf_counter() - started,
        "output_file": path.name,
        "sha256": file_digest(path),
        "size_inventory_sha256": card["size_inventory_sha256"],
        "production_run_json_sha256": before.run_sha256,
        "all_parquet_content_hashes_verified": True,
        "recorded_embedding_sha256_index_sha256": digest(index),
        "completion_receipt_bytes_index_sha256": receipt_snapshot,
    }


def pool_augmented(args, receipt, partitions, stage):
    views = receipt["views"]
    names = VIEW_NAMES if args.view == "all" else (args.view,)
    require(set(views) == set(VIEW_NAMES), "E84 view roster differs")
    root = args.project_root / AUG_ROOT
    train = partitions["train"]
    selection, slides, mapping_sha = load_selection(
        root,
        set(train),
        views[names[0]],
        {"expected_tiles": receipt["training_manifest_tile_rows"]},
    )
    selection_sha = receipt["training_selection_manifest_sha256"]
    require(
        file_digest(selection) == selection_sha
        and mapping_sha
        == receipt["selection_creation_mapping_sha256"]
        == receipt["mapping_sha256"]
        and all(
            views[name]["metadata"]["manifest_digest"]
            == receipt["training_selection_manifest_digest"]
            for name in names
        ),
        "Selection metadata differs from E84",
    )
    summaries = {
        name: pool_view(root, views[name], selection, slides, train, stage, name)
        for name in names
    }
    require(
        file_digest(selection) == selection_sha,
        "Training selection manifest changed during pooling",
    )
    return {
        "views": summaries,
        "training_selection_manifest_sha256": selection_sha,
        "encoder_parity": "unresolved",
    }


def export_clean(args, receipt, roster, partitions, stage):
    with args.source.open("rb") as stream:
        require(
            stream_digest(stream, "sha256").hexdigest() == args.source_sha256,
            "Historical clean pool checksum mismatch",
        )
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            require(
                set(archive.files) == CLEAN_KEYS,
                "Unexpected historical development cache columns",
            )
            ids, splits = archive["slide_ids"], archive["splits"]
            require(
                ids.shape == splits.shape == (len(roster),)
                and ids.dtype.kind == "U"
                and len(set(ids)) == len(ids),
                "Invalid historical development identities",
            )
            require(
                set(ids) == set(roster)
                and all(
                    roster[s]["split"] == t for s, t in zip(ids, splits, strict=True)
                ),
                "Historical pool differs from the frozen development roster",
            )
            records = archive["records"]
            require(
                records.shape == ids.shape
                and all(
                    roster[s]["record_num"] == r
                    for s, r in zip(ids, records, strict=True)
                ),
                "Historical pool record numbers differ",
            )
            policies = archive["policy_ids"]
            cm5 = np.flatnonzero(policies == "cm5")
            require(len(cm5) == 1, "Expected one archived CM5 policy")
            features, counts = archive["features"], archive["counts"]
            require(
                features.shape == (len(policies), len(ids), EMBED_DIM)
                and counts.shape == features.shape[:2],
                "Invalid historical CM5 dimensions",
            )
            x, count = features[cm5[0]], counts[cm5[0]]
            indices, labels = archive["indices"], archive["labels"]
    require(
        x.dtype == np.float32
        and np.isfinite(x).all()
        and count.dtype.kind in "iu"
        and (count > 0).all(),
        "Historical CM5 means or tile counts are invalid",
    )
    require(
        indices.shape == labels.shape == ids.shape
        and indices.dtype.kind == "f"
        and np.isfinite(indices).all()
        and np.array_equal(indices >= 0, labels),
        "Historical numeric index or sign is invalid",
    )
    lookup = {stem: i for i, stem in enumerate(ids)}
    arrays = {}
    for split, stems in partitions.items():
        order = np.array([lookup[s] for s in stems], dtype=np.intp)
        columns = {
            "slide_ids": ids[order],
            "features": x[order],
            "counts": count[order],
            "indices": indices[order],
        }
        arrays.update({f"{split}_{key}": value for key, value in columns.items()})
    require(
        int(arrays["train_counts"].sum()) == receipt["training_manifest_tile_rows"],
        "Historical clean training tile total differs from E84",
    )
    path = stage / "clean.npz"
    np.savez_compressed(path, **arrays)
    return {
        "source_sha256": args.source_sha256,
        "output_file": path.name,
        "sha256": file_digest(path),
        "slides": receipt["expected_slides"],
        "tile_counts": {
            split: int(arrays[f"{split}_counts"].sum()) for split in partitions
        },
        "encoder_parity": "unresolved",
    }


def run(args):
    if args.output.exists() or not args.output.parent.is_dir():
        raise ValueError("Use a new private output directory under an existing parent")
    started = perf_counter()
    receipt, pin, roster, partitions = load_scope(args)
    with TemporaryDirectory(prefix=".e87-pool-", dir=args.output.parent) as tmp:
        output = Path(tmp) / "result"
        output.mkdir(mode=0o700)
        details = (
            pool_augmented(args, receipt, partitions, output)
            if args.mode == "augment"
            else export_clean(args, receipt, roster, partitions, output)
        )
        write_json(
            output / "manifest.json",
            {
                "experiment": "E87",
                "stage": args.mode,
                "e84_receipt_sha256": args.e84_sha256,
                "roster_sha256": pin["sha256"],
                "test_inputs": [],
                "worker_sha256": file_digest(Path(__file__)),
                "elapsed_seconds": perf_counter() - started,
                **details,
            },
        )
        for file in output.iterdir():
            file.chmod(0o600)
        if args.output.exists():
            raise FileExistsError("Output appeared during E87 pooling")
        output.rename(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    augment = modes.add_parser(
        "augment", help="Stream verified local augmented Parquet bags"
    )
    augment.add_argument("--project-root", type=Path, required=True)
    augment.add_argument("--view", choices=(*VIEW_NAMES, "all"), required=True)
    clean = modes.add_parser(
        "clean", help="Convert the locked historical clean development pool"
    )
    clean.add_argument("--source", type=Path, required=True)
    clean.add_argument("--source-sha256", required=True)
    for mode in (augment, clean):
        mode.add_argument("--e84-receipt", type=Path, required=True)
        mode.add_argument("--e84-sha256", required=True)
        mode.add_argument("--roster", type=Path, required=True)
        mode.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
