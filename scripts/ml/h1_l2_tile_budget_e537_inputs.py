"""Bind the E537 geometry proof to the original H1 tile-budget training inputs."""

import json
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

from scripts.ml import h1_l2_tile_budget_inputs as original
from scripts.ml.audit_e509_p1_pairing import SOURCES


E537_AGGREGATE = (
    original.ROOT
    / "outputs/experiment-overview/evidence/e537-direct-coordinate-reference-aggregate.json"
)
E537_AGGREGATE_SHA = "ac498d810252ec9d7f841a4ab3c40f4dcf2baaeb40b33b90d49ac0c7ad28892c"
E537_FIELDS = original.COMPACT_FIELDS - {"e180_membership", "l2_cm5_coordinates"} | {
    "tiler_slides",
    "tiler_tiles",
}
TILER_BYTES = {"slides": 171_598, "tiles": 67_490_364}


def verify_receipt(lock, ids):
    report = json.loads(
        original.sealed(E537_AGGREGATE, E537_AGGREGATE_SHA).read_bytes()
    )
    expected = {
        "experiment": "E537",
        "scope": "original_training_cm5_archive_coordinates_vs_original_tiler",
        "status": "verified",
        "training_bags": original.TRAIN_SLIDES,
        "exact_sorted_coordinate_digest_matches": original.TRAIN_SLIDES,
        "training_coordinates": original.TRAIN_L2_TILES,
        "canonical_training_order_sha256": lock["canonical_training_order_sha256"],
        "archive_inventory_sha256": SOURCES["cm5"]["inventory_sha256"],
        "input_hashes": {
            "roster": lock["original_roster_sha256"],
            "slides": original.TILER_SLIDES_SHA,
            "tiles": original.TILER_TILES_SHA,
        },
    }
    if (
        len(ids) != original.TRAIN_SLIDES
        or original.canonical_sha(list(ids)) != lock["canonical_training_order_sha256"]
        or any(report[k] != value for k, value in expected.items())
        or any(
            report[k] is not False
            for k in (
                "assay_values_decoded",
                "embedding_values_decoded",
                "coordinate_packet_persisted",
            )
        )
    ):
        raise ValueError("Exact E537 geometry provenance differs")
    return report


def sealed_tiler(path, role, receipt):
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size != TILER_BYTES[role]
    ):
        raise ValueError("Original E537 tiler input changed in size or type")
    return original.sealed(path, receipt["input_hashes"][role])


def project_geometry(tile_file, tiler_keys):
    value_set = pa.array(tiler_keys)
    expected_rows = original.TRAIN_L2_TILES
    keys = np.empty(expected_rows, dtype="<u8")
    bags = np.empty(expected_rows, dtype=np.int16)
    observed = 0
    scan = ds.dataset(tile_file, format="parquet").scanner(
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
        ordinals = pc.index_in(batch["slide_id"], value_set=value_set)
        end = observed + batch.num_rows
        if (
            end > expected_rows
            or ordinals.null_count
            or any(column.null_count for column in batch.columns)
        ):
            raise ValueError("Unexpected original training coordinate projection")
        coordinates = np.column_stack([batch[key].to_numpy() for key in ("x", "y")])
        if np.any(coordinates % original.STRIDE):
            raise ValueError(
                "Original L2 coordinates differ from the 112-pixel lattice"
            )
        keys[observed:end] = original.native_keys(coordinates)
        bags[observed:end] = ordinals.to_numpy()
        observed = end
    if observed != expected_rows:
        raise ValueError("Original E537 training tile count differs")
    counts = np.bincount(bags, minlength=len(tiler_keys))
    if np.any(counts <= 0):
        raise ValueError("Original E537 training tiler omitted a training bag")
    offsets = np.empty(len(counts) + 1, dtype="<i8")
    offsets[0] = 0
    np.cumsum(counts, dtype="<i8", out=offsets[1:])
    sorted_keys = keys[np.lexsort((keys, bags))]
    for lo, hi in pairwise(offsets):
        bag = sorted_keys[lo:hi]
        if np.any(bag[1:] <= bag[:-1]):
            raise ValueError("Original L2 training coordinate keys are not unique")
    return offsets, sorted_keys


def load_geometry(config, mapping, lock, roster, ids):
    report = verify_receipt(lock, ids)
    paths = original.training_paths(mapping, lock, roster, ids)
    tile_file = sealed_tiler(config["tiler_tiles"], "tiles", report)
    slide_file = sealed_tiler(config["tiler_slides"], "slides", report)
    tiler_keys = original.train_tiler_keys(slide_file, paths)
    offsets, keys = project_geometry(tile_file, tiler_keys)
    if (
        offsets.dtype != np.dtype("<i8")
        or offsets.shape != (len(ids) + 1,)
        or keys.dtype != np.dtype("<u8")
        or keys.shape != (original.TRAIN_L2_TILES,)
    ):
        raise ValueError("E537 coordinate array layout differs")
    for name, array in (("offsets", offsets), ("native_keys", keys)):
        if sha256(memoryview(array)).hexdigest() != report[f"canonical_{name}_sha256"]:
            raise ValueError(f"Original training coordinate {name} differ from E537")
    return (
        offsets,
        keys,
        {
            "e537_aggregate_sha256": E537_AGGREGATE_SHA,
            "e537_canonical_offsets_sha256": report["canonical_offsets_sha256"],
            "e537_canonical_native_keys_sha256": report["canonical_native_keys_sha256"],
            "original_training_tiler_sha256": {
                key: report["input_hashes"][key] for key in TILER_BYTES
            },
        },
    )


def load_compact(config_path, mapping, roster, ids, families, folds, target):
    raw = json.loads(config_path.read_bytes())
    if isinstance(raw, dict) and set(raw) == original.COMPACT_FIELDS:
        return original.load_compact(config_path, roster, ids, families, folds, target)
    if (
        not isinstance(raw, dict)
        or set(raw) != E537_FIELDS
        or not all(
            isinstance(value, str) and Path(value).is_absolute()
            for value in raw.values()
        )
    ):
        raise ValueError("Expected the exact optional local source document")
    config = {name: Path(path) for name, path in raw.items()}
    lock = original.binder.load_lock(original.LOCK)
    offsets, keys, geometry_proof = load_geometry(config, mapping, lock, roster, ids)
    # Keep the protected L1 binding identical to the frozen E180 compiler route.
    manifest_path = original.sealed(
        config["e90_manifest"], lock["e90_cm5_manifest_sha256"]
    )
    manifest = json.loads(manifest_path.read_bytes())
    matching = [
        row
        for row in manifest["inventory"]
        if row["encoder"] == "h_optimus_1" and row["scope"] == "train"
    ]
    if (
        len(matching) != 1
        or matching[0]["inventory_sha256"] != original.TRAIN_INVENTORY_SHA256
        or matching[0]["uri"] != original.TRAIN_ARCHIVE
        or manifest["tiles_by_split"]["train"] != original.TRAIN_TILES
    ):
        raise ValueError("E90 H1 pool does not bind the exact published capped bags")
    features = original.training_pool(
        original.sealed(config["e90_pool"], lock["e90_cm5_pool_sha256"]),
        manifest_path,
        "cm5",
        roster,
        np.asarray(ids),
        families,
        folds,
    ).astype("<f4")
    witness = json.loads(
        original.sealed(
            config["e492_training_receipt"], original.E492_RECEIPT_SHA
        ).read_bytes()
    )
    if (
        witness["scope"] != "train_only"
        or witness["source_lock_sha256"] != original.binder.LOCK_SHA
        or witness["canonical_training_order_sha256"]
        != lock["canonical_training_order_sha256"]
        or witness["arrays"]["l1_optimus_1"]
        != {
            "sha256": original.binder.array_digest(features),
            "shape": list(features.shape),
            "dtype": features.dtype.str,
        }
    ):
        raise ValueError("Exact E492 H1 train matrix did not replay")
    data = SimpleNamespace(
        ids=np.asarray(ids), families=families, folds=folds, target=target
    )
    oof = original.witness_scores(config["e508_lock"], config["e503_training"], data)
    return (
        features,
        oof,
        offsets,
        keys,
        {
            "e90_pool_sha256": lock["e90_cm5_pool_sha256"],
            "e492_training_receipt_sha256": original.E492_RECEIPT_SHA,
            **geometry_proof,
        },
    )
