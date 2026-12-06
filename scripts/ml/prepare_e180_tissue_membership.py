"""Prepare the exact train-only E180 ordinal membership handoff from cached raw metadata."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.ml.audit_e161_tiger_held_regions import digest, write_json
from scripts.ml.e147_cluster_feature_contract import canonical_sha, sealed
from scripts.ml.e180_tissue_membership_contract import (
    ARMS,
    LOCK_SHA,
    coordinate_digest,
    memberships,
)
from scripts.ml.run_e178_l2_tissue_fraction_oof import (
    exact_tile_scan,
    original_roster,
    pool_prefix,
    raw_training_route,
)
from scripts.preprocessing.acquire_e161_tiger_roi_pairs import load_pinned


def prepare(args):
    locked = load_pinned(args.lock, LOCK_SHA)
    e178 = load_pinned(
        args.e178_lock, locked["pins"]["e178_original_tissue_and_training_lock_sha256"]
    )
    receipt = load_pinned(
        args.e178_stage / "manifest.json",
        locked["pins"]["e178_verified_scalar_stage_sha256"],
    )
    data = pool_prefix(args, e178, original_roster(args, e178))
    path, raw_ids, extents, _ = raw_training_route(args, e178, data)
    rows = len(data["counts"])
    offsets = np.concatenate(
        ([0], np.cumsum((data["counts"] + 7) // 8, dtype=np.int64))
    )
    bits = np.empty((len(ARMS) - 1, offsets[-1]), dtype=np.uint8)
    hashes = np.empty(rows, dtype="S64")
    kept = np.zeros(rows, dtype=np.int64)
    moved = np.zeros(rows, dtype=np.int64)

    def observe(row, keys, drop):
        b, kept[row], moved[row] = memberships(keys, drop, row)
        bits[:, offsets[row] : offsets[row + 1]] = b
        hashes[row] = coordinate_digest(keys)

    actual, low, ties, overhang, _ = exact_tile_scan(
        path,
        raw_ids,
        extents,
        data["counts"],
        e178,
        observe_bag=observe,
    )
    with np.load(
        sealed(args.e178_stage / "scalar.private.npz", receipt["scalar_sha256"]),
        allow_pickle=False,
    ) as earlier:
        for key, new in (
            ("slide_ids", data["slide_ids"]),
            ("counts", actual),
            ("low_counts", low),
            ("ties", ties),
        ):
            if not np.array_equal(earlier[key], new):
                raise ValueError(
                    "Original raw training rows or restrictions differ from the E178 seal"
                )
    if (
        not np.array_equal(actual - low, kept)
        or overhang != receipt["source_footprint_overhangs_kept"]
    ):
        raise ValueError(
            "Exact raw target/control or geometry denominators do not reconcile"
        )
    if args.output.exists() or args.output.parent.stat().st_mode & 0o077:
        raise ValueError("Expect a new owner-only handoff directory")
    with TemporaryDirectory(prefix=".e180-membership-", dir=args.output.parent) as temp:
        stage = Path(temp) / "ready"
        stage.mkdir()
        array = stage / "membership.npz"
        np.savez(
            array,
            original_counts=actual,
            retained_counts=kept,
            coordinate_sha256=hashes,
            packed=bits,
            offsets=offsets,
        )
        out = {
            "schema_version": 1,
            "lock_sha256": LOCK_SHA,
            "scope": "train_only",
            "canonical_slide_order_sha256": canonical_sha(data["slide_ids"].tolist()),
            "membership_sha256": digest(array),
            "membership_bytes": array.stat().st_size,
            "training_bags": rows,
            "original_training_rows": int(actual.sum()),
            "restricted_training_rows_per_arm": int(kept.sum()),
            "exact_half_overlap_excluded": int(ties.sum()),
            "mixed_spatial_blocks_train_total": int(moved.sum()),
            "exact_original_tissue_count_sha256": locked["pins"][
                "e178_verified_scalar_stage_sha256"
            ],
            "arms": ARMS,
            "coordinate_values_or_slide_ids_embedded": False,
        }
        write_json(stage / "manifest.json", out)
        stage.rename(args.output)
    print(digest(args.output / "manifest.json"))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "lock",
        "e178-lock",
        "e178-stage",
        "pool",
        "roster",
        "mapping",
        "raw-l2",
        "output",
    ):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    prepare(parser.parse_args())
