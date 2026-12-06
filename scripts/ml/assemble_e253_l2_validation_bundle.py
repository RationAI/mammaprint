"""Seal the exact archived E241 validation bundle from a protected local stage."""

import argparse
import csv
import hashlib
import json
import os
import stat
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow.parquet as pq

from scripts.ml import replay_e241_l2_validation as replay


SEED = "validation-roster-seed.private.csv"
SEED_SHA256 = "d16790210324315cf9e5aa01a709060f7768b1242e9866c628e333589401a2bc"
MEMBERSHIP = "membership.private.json"
MEMBERSHIP_SHA256 = "058526bf9f8b6149b7b2d500d49f2365dc2462316237d3684fe21e0b47381888"
ARMS_PINS = "arms-pins.private.json"
BAGS = "val_bags"
ROSTER = "roster.private.csv"
BUNDLE = "bundle.json"
SEED_FIELDS = ("slide_id", "normalized_family", "target", "split")


def load_seed(path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        replay.require(
            tuple(next(reader, ())) == SEED_FIELDS, "Invalid roster seed header"
        )
        rows = list(reader)
    replay.require(len(rows) == replay.EXPECTED_ROWS, "Invalid roster seed row count")
    replay.require(
        all(len(row) == len(SEED_FIELDS) and row[3] == "val" for row in rows),
        "Malformed or non-validation roster seed row",
    )
    ids = replay.unique_ids([row[0] for row in rows], "roster seed")
    return sorted(rows, key=lambda row: row[0]), ids


def check_arms(stage, arms_sha256):
    pins = replay.pinned_file(stage, {"path": ARMS_PINS, "sha256": arms_sha256})
    arms = json.loads(pins.read_bytes())
    replay.keys(arms, replay.ARMS, "fit roster")
    input_paths = set()
    checkpoint_hashes = set()
    for name, arm in replay.ARMS.items():
        spec = arms[name]
        replay.keys(spec, ("run_id", "recipe", "checkpoint"), "arm")
        replay.require(
            spec["run_id"] == arm.run_id, "Run ID differs from the E235 plan"
        )
        recipe = replay.pinned_file(stage, spec["recipe"])
        checkpoint = replay.pinned_file(stage, spec["checkpoint"])
        replay.require(
            recipe != checkpoint
            and recipe not in input_paths
            and checkpoint not in input_paths,
            "The staged arms must each have separate recipe and checkpoint paths",
        )
        input_paths.update((recipe, checkpoint))
        checkpoint_hashes.add(spec["checkpoint"]["sha256"])
        replay.read_recipe(recipe, arm)
    replay.require(
        len(checkpoint_hashes) == len(replay.ARMS),
        "Checkpoint digests are reused across arms",
    )
    return arms


def bag_digest(path):
    with path.open("rb") as handle:
        before = os.fstat(handle.fileno())
        try:
            parquet = pq.ParquetFile(handle)
            rows, columns = parquet.metadata.num_rows, parquet.schema_arrow.names
        except (OSError, ValueError, TypeError):
            raise ValueError("Cannot read staged bag Parquet footer") from None
        replay.require(
            rows > 0 and {"x", "y", "embedding"} <= set(columns),
            "Staged bag needs nonempty Parquet rows and the required columns",
        )
        handle.seek(0)
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
        after = path.stat(follow_symlinks=False)
        fingerprints = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        replay.require(
            all(
                getattr(before, field) == getattr(after, field)
                for field in fingerprints
            ),
            "Staged bag changed during hashing",
        )
    return digest


def validate_destination(destination, digest, *, storage_owner=None):
    replay.require(
        not destination.is_symlink(),
        "An existing bundle output cannot be a symbolic link",
    )
    if destination.exists():
        metadata = destination.stat()
        owner = os.geteuid() if storage_owner is None else storage_owner
        replay.require(
            stat.S_ISREG(metadata.st_mode)
            and metadata.st_uid == owner
            and stat.S_IMODE(metadata.st_mode) == 0o600,
            "Existing bundle output must be an owner-only regular file",
        )
        with destination.open("rb") as handle:
            replay.verify_digest(handle, digest)


def publish(source, destination, digest, *, storage_owner=None):
    # Linking a complete file cannot replace another writer's output.
    try:
        os.link(source, destination)
    except FileExistsError:
        validate_destination(destination, digest, storage_owner=storage_owner)


def assemble(stage, arms_sha256, *, storage_owner=None):
    stage = stage.absolute()
    replay.require(
        stage.is_dir() and stage.resolve() == stage,
        "Stage must be an existing canonical directory",
    )
    metadata = stage.stat()
    owner = os.geteuid() if storage_owner is None else storage_owner
    replay.require(
        metadata.st_uid == owner and stat.S_IMODE(metadata.st_mode) == 0o700,
        "Stage must match the verified owner with mode 0700",
    )
    seed = replay.pinned_file(stage, {"path": SEED, "sha256": SEED_SHA256})
    member_pin = {"path": MEMBERSHIP, "sha256": MEMBERSHIP_SHA256}
    member = replay.pinned_file(stage, member_pin)
    rows, ids = load_seed(seed)
    matches, count = replay.check_membership(member, ids)
    replay.require(
        matches and count == len(ids),
        "E243 membership differs from the exact roster seed",
    )
    paths = replay.check_bag_stage(replay.local_path(stage, BAGS, directory=True), ids)
    arms = check_arms(stage, arms_sha256)

    with (
        NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", prefix=".e253-roster-", dir=stage
        ) as staged_roster,
        NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix=".e253-bundle-", dir=stage
        ) as staged_bundle,
    ):
        writer = csv.writer(staged_roster, lineterminator="\n")
        writer.writerow((*SEED_FIELDS, "bag_sha256"))
        for row in rows:
            writer.writerow((*row, bag_digest(paths[row[0]])))
        staged_roster.flush()
        roster = Path(staged_roster.name)
        replay.load_roster(roster)
        roster_sha256 = hashlib.sha256(roster.read_bytes()).hexdigest()
        staged_bundle.write(
            json.dumps(
                {
                    "schema_version": 1,
                    "cohort": replay.COHORT,
                    "val_bags": BAGS,
                    "roster": {"path": ROSTER, "sha256": roster_sha256},
                    "membership": member_pin,
                    "arms": arms,
                },
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n",
        )
        staged_bundle.flush()
        bundle = Path(staged_bundle.name)
        bundle_sha256 = hashlib.sha256(bundle.read_bytes()).hexdigest()

        validate_destination(stage / ROSTER, roster_sha256, storage_owner=storage_owner)
        validate_destination(stage / BUNDLE, bundle_sha256, storage_owner=storage_owner)
        publish(roster, stage / ROSTER, roster_sha256, storage_owner=storage_owner)
        publish(bundle, stage / BUNDLE, bundle_sha256, storage_owner=storage_owner)
    return {
        "cohort": replay.COHORT,
        "validation_rows": len(ids),
        "checkpoint_pins_verified": len(arms),
        "roster_sha256": roster_sha256,
        "bundle_sha256": bundle_sha256,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--arms-pins-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(assemble(args.stage, args.arms_pins_sha256), sort_keys=True))


if __name__ == "__main__":
    main()
