"""Bind optional, equivalent H1 tile-budget inputs and project original L2 keys."""

import argparse
import json
import os
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
import pyarrow.dataset as ds

from preprocessing.slide_statistics import file_digest
from scripts.ml import assemble_e492_train_inputs as binder
from scripts.ml.e147_cluster_feature_contract import canonical_sha, sealed
from scripts.ml.e180_tissue_membership_contract import LOCK_SHA as E180_LOCK_SHA
from scripts.ml.e180_tissue_membership_contract import (
    STRIDE,
    coordinate_digest,
    native_keys,
)
from scripts.ml.run_e526_accession_transfer import witness_scores
from scripts.ml.run_e527_h1_mask_corroboration import training_pool
from scripts.ml.run_h1_l1_cap_ridge import (
    TRAIN_ARCHIVE,
    TRAIN_INVENTORY_SHA256,
    TRAIN_SLIDES,
    TRAIN_TILES,
)


ROOT = Path(__file__).resolve().parents[2]
LOCK = (
    ROOT
    / "outputs/experiment-overview/evidence/e492-training-source-lock-20261206.json"
)
E180_MANIFEST_SHA = "7cc8a26d2711bb336caa1b1fe8eb5855dfb725d8b201d5b2391cf44acba43f2b"
E492_RECEIPT_SHA = "4b6dfbe171eadf86f1527ab4cedbe8d0f283f197a5c6853805264dfb33714eae"
TILER_SLIDES_SHA = "cf047512a9775b69d67c61b8b5256e5297fa855dfdb3adc9ac27f8a6534af46d"
TILER_TILES_SHA = "7bd55001d46782e8a9e63c5a1eb430257bce7c1f60a29a1ce1f7aa74d5de1c02"
TRAIN_L2_TILES = 11_436_024
COMPACT_FIELDS = {
    "e90_pool",
    "e90_manifest",
    "e492_training_receipt",
    "e508_lock",
    "e503_training",
    "e180_membership",
    "l2_cm5_coordinates",
}


def training_paths(mapping, lock, roster, ids):
    wanted = set(ids)
    observed = {}
    fields = ["path", "split", "record_num"]
    with csv.open_csv(
        sealed(mapping, lock["original_mapping_sha256"]),
        convert_options=csv.ConvertOptions(
            include_columns=fields, column_types={name: pa.string() for name in fields}
        ),
    ) as reader:
        for batch in reader:
            training = batch.filter(pc.equal(batch["split"], "train"))
            for row in training.to_pylist():
                path = Path(row["path"])
                slide = path.stem
                if slide not in wanted:
                    continue
                if (
                    slide in observed
                    or row["record_num"].strip() != roster[slide]["record_num"]
                ):
                    raise ValueError(
                        "Original training path is ambiguous or has another record"
                    )
                observed[slide] = row["path"]
    if set(observed) != wanted or len(set(observed.values())) != len(ids):
        raise ValueError("Training paths do not bijectively cover the sealed roster")
    return [observed[slide] for slide in ids]


def e180_geometry(directory, ids):
    path = directory / "membership.npz"
    manifest_path = directory / "manifest.json"
    for member in (path, manifest_path):
        if (
            member.is_symlink()
            or not member.is_file()
            or member.stat().st_uid != os.geteuid()
            or member.stat().st_mode & 0o077
        ):
            raise ValueError(
                "Original E180 witnesses require their protected regular files"
            )
    receipt = json.loads(sealed(manifest_path, E180_MANIFEST_SHA).read_bytes())
    if (
        receipt["lock_sha256"] != E180_LOCK_SHA
        or receipt["scope"] != "train_only"
        or receipt["training_bags"] != len(ids)
        or receipt["original_training_rows"] != TRAIN_L2_TILES
        or receipt["canonical_slide_order_sha256"] != canonical_sha(list(ids))
        or receipt["coordinate_values_or_slide_ids_embedded"] is not False
        or path.stat().st_size != receipt["membership_bytes"]
    ):
        raise ValueError("Original E180 roster and coordinate witness manifest changed")
    with np.load(
        sealed(path, receipt["membership_sha256"]), allow_pickle=False
    ) as archive:
        if set(archive.files) != {
            "original_counts",
            "retained_counts",
            "coordinate_sha256",
            "packed",
            "offsets",
        }:
            raise ValueError("Unexpected E180 byte layout")
        # Do not decode restricted or sham tile membership; only original geometry is used.
        counts, hashes = archive["original_counts"], archive["coordinate_sha256"]
    if (
        counts.dtype != np.dtype("<i8")
        or counts.shape != (len(ids),)
        or np.any(counts <= 0)
        or int(counts.sum()) != TRAIN_L2_TILES
        or hashes.dtype != np.dtype("S64")
        or hashes.shape != counts.shape
    ):
        raise ValueError("E180 per-bag coordinate witness layout changed")
    return counts, hashes


def train_tiler_keys(slides, paths):
    expected = ("level", "stride_x", "stride_y", "tile_extent_x", "tile_extent_y")
    source = ds.dataset(slides, format="parquet")
    rows = source.to_table(
        columns=["id", "path", *expected],
        filter=ds.field("path").isin(paths),
        use_threads=False,
    ).to_pylist()
    by_path = {}
    for row in rows:
        if (
            row["path"] in by_path
            or not row["id"]
            or tuple(row[k] for k in expected) != (2, 112, 112, 224, 224)
        ):
            raise ValueError(
                "Original CM5 training tiler geometry is ambiguous or changed"
            )
        by_path[row["path"]] = row["id"]
    if set(by_path) != set(paths) or len(set(by_path.values())) != len(paths):
        raise ValueError(
            "Original tiler keys do not exclusively map onto the exact training paths"
        )
    selected = [by_path[path] for path in paths]
    if source.count_rows(filter=ds.field("id").isin(selected)) != len(selected):
        raise ValueError(
            "An original training tiler key is shared outside its exact path"
        )
    return selected


def verify_coordinates(offsets, keys, counts, hashes):
    expected = np.r_[0, np.cumsum(counts, dtype="<i8")]
    if (
        offsets.dtype != np.dtype("<i8")
        or not np.array_equal(offsets, expected)
        or keys.dtype != np.dtype("<u8")
        or keys.shape != (int(expected[-1]),)
    ):
        raise ValueError(
            "Original coordinate packet shapes, widths or bag counts changed"
        )
    for ordinal, (lo, hi) in enumerate(pairwise(offsets)):
        bag = keys[lo:hi]
        if coordinate_digest(bag) != hashes[ordinal].decode("ascii"):
            raise ValueError("Original L2 per-bag coordinate digest differs")
        x, y = (
            (bag >> np.uint64(32)).astype(np.int64),
            (bag & np.uint64(0xFFFFFFFF)).astype(np.int64),
        )
        if np.any((x - x[0]) % STRIDE) or np.any((y - y[0]) % STRIDE):
            raise ValueError(
                "Original L2 coordinates differ from the 112-pixel lattice"
            )


def project_tiles(tiles, tiler_keys, counts, hashes):
    offsets = np.r_[0, np.cumsum(counts, dtype="<i8")]
    values = np.empty(int(offsets[-1]), dtype="<u8")
    used = np.zeros(len(counts), dtype=np.int64)
    value_set = pa.array(tiler_keys)
    scan = ds.dataset(tiles, format="parquet").scanner(
        columns=["slide_id", "x", "y"],
        filter=ds.field("slide_id").isin(tiler_keys),
        use_threads=False,
        batch_size=131_072,
        batch_readahead=1,
        fragment_readahead=1,
    )
    for batch in scan.to_batches():
        if not batch.num_rows:
            continue
        mapped = pc.index_in(batch["slide_id"], value_set=value_set)
        if mapped.null_count or any(col.null_count for col in batch.columns):
            raise ValueError(
                "Unexpected or null row in original training coordinate projection"
            )
        ordinals = mapped.to_numpy()
        keys = native_keys(np.column_stack([batch[k].to_numpy() for k in ("x", "y")]))
        order = np.argsort(ordinals, kind="stable")
        splits = np.flatnonzero(np.diff(ordinals[order])) + 1
        for members in np.split(order, splits):
            ordinal = ordinals[members[0]]
            lo = offsets[ordinal] + used[ordinal]
            hi = lo + len(members)
            if hi > offsets[ordinal + 1]:
                raise ValueError(
                    "Original training tiler exceeds a frozen per-bag count"
                )
            values[lo:hi] = keys[members]
            used[ordinal] += len(members)
    if not np.array_equal(used, counts):
        raise ValueError("Original training tiler omitted a sealed coordinate")
    for lo, hi in pairwise(offsets):
        values[lo:hi].sort()
    verify_coordinates(offsets, values, counts, hashes)
    return offsets, values


def compile_coordinates(args):
    lock = binder.load_lock(LOCK)
    roster = binder.load_reference_roster(
        {
            "reference_roster": {
                "path": str(args.roster),
                "sha256": lock["original_roster_sha256"],
            }
        }
    )
    ids = sorted(slide for slide, row in roster.items() if row["split"] == "train")
    if (
        len(ids) != TRAIN_SLIDES
        or canonical_sha(ids) != lock["canonical_training_order_sha256"]
    ):
        raise ValueError("Original E492 training roster differs")
    parent = args.output.parent
    if (
        not parent.is_dir()
        or parent.is_symlink()
        or parent.stat().st_uid != os.geteuid()
        or parent.stat().st_mode & 0o077
        or os.path.lexists(args.output)
    ):
        raise ValueError("Use a new owner-only coordinate output")
    counts, hashes = e180_geometry(args.e180_membership, ids)
    paths = training_paths(args.mapping, lock, roster, ids)
    slide_file = sealed(args.tiler_slides, TILER_SLIDES_SHA)
    tile_file = sealed(args.tiler_tiles, TILER_TILES_SHA)
    keys = train_tiler_keys(slide_file, paths)
    offsets, coordinates = project_tiles(tile_file, keys, counts, hashes)
    with args.output.open("xb") as stream:
        np.savez(stream, offsets=offsets, native_keys=coordinates)
    return {
        "scope": "original_training_coordinates_only",
        "slides": len(ids),
        "tiles": int(offsets[-1]),
        "coordinate_packet_sha256": file_digest(args.output),
        "e180_manifest_sha256": E180_MANIFEST_SHA,
    }


def load_compact(config_path, roster, ids, families, folds, target):
    raw = json.loads(config_path.read_bytes())
    if set(raw) != COMPACT_FIELDS or not all(
        isinstance(value, str) and Path(value).is_absolute() for value in raw.values()
    ):
        raise ValueError("Expected the exact optional local source document")
    config = {k: Path(v) for k, v in raw.items()}
    lock = binder.load_lock(LOCK)
    if canonical_sha(list(ids)) != lock["canonical_training_order_sha256"]:
        raise ValueError("Optional input row ordering differs from E492")
    manifest = json.loads(
        sealed(config["e90_manifest"], lock["e90_cm5_manifest_sha256"]).read_bytes()
    )
    matching = [
        row
        for row in manifest["inventory"]
        if row["encoder"] == "h_optimus_1" and row["scope"] == "train"
    ]
    if (
        len(matching) != 1
        or matching[0]["inventory_sha256"] != TRAIN_INVENTORY_SHA256
        or manifest["tiles_by_split"]["train"] != TRAIN_TILES
    ):
        raise ValueError("E90 H1 pool does not bind the exact published capped bags")
    if matching[0]["uri"] != TRAIN_ARCHIVE:
        raise ValueError("E90 H1 train artifact differs")
    features = training_pool(
        sealed(config["e90_pool"], lock["e90_cm5_pool_sha256"]),
        config["e90_manifest"],
        "cm5",
        roster,
        np.asarray(ids),
        families,
        folds,
    ).astype("<f4")
    receipt = json.loads(
        sealed(config["e492_training_receipt"], E492_RECEIPT_SHA).read_bytes()
    )
    expected = {
        "sha256": binder.array_digest(features),
        "shape": list(features.shape),
        "dtype": features.dtype.str,
    }
    if (
        receipt["scope"] != "train_only"
        or receipt["source_lock_sha256"] != binder.LOCK_SHA
        or receipt["canonical_training_order_sha256"]
        != lock["canonical_training_order_sha256"]
        or receipt["arrays"]["l1_optimus_1"] != expected
    ):
        raise ValueError("Exact E492 H1 train matrix did not replay")
    data = SimpleNamespace(
        ids=np.asarray(ids), families=families, folds=folds, target=target
    )
    oof = witness_scores(config["e508_lock"], config["e503_training"], data)
    counts, hashes = e180_geometry(config["e180_membership"], ids)
    packet = config["l2_cm5_coordinates"]
    if (
        packet.is_symlink()
        or not packet.is_file()
        or packet.stat().st_uid != os.geteuid()
        or packet.stat().st_mode & 0o077
        or packet.stat().st_size > 100_000_000
    ):
        raise ValueError("Expected the bounded owner-only training coordinate packet")
    with np.load(packet, allow_pickle=False) as archive:
        if set(archive.files) != {"offsets", "native_keys"}:
            raise ValueError("Unexpected training coordinate packet layout")
        offsets, keys = archive["offsets"], archive["native_keys"]
    verify_coordinates(offsets, keys, counts, hashes)
    return (
        features,
        oof,
        offsets,
        keys,
        {
            "e90_pool_sha256": lock["e90_cm5_pool_sha256"],
            "e492_training_receipt_sha256": E492_RECEIPT_SHA,
            "e180_manifest_sha256": E180_MANIFEST_SHA,
            "l2_cm5_coordinate_packet_sha256": file_digest(packet),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "roster",
        "mapping",
        "e180-membership",
        "tiler-slides",
        "tiler-tiles",
        "output",
    ):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        print(json.dumps(compile_coordinates(args), sort_keys=True))
    except (OSError, ValueError, TypeError, KeyError):
        parser.exit(
            1, "Original training coordinate projection or witness check failed\n"
        )


if __name__ == "__main__":
    main()
