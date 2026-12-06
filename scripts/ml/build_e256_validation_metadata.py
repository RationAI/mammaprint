"""Reproduce the two sealed E244 metadata inputs from pinned local sources."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import stat
from pathlib import Path
from tempfile import NamedTemporaryFile

from scripts.ml.record_families import canonical_family


SOURCE_URI = (
    "mlflow-artifacts:/3/d47d498ad0524ad2b14a140779a66e4f"
    "/artifacts/l2_cancer_mask_5_embed_val"
)
ROSTER_SHA = "04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54"
SCREEN_SHA = "a7aaa669d82795babb173eb6fa890749e1fc2d7a2761cae455817d1b7abe5fdc"
FOLLOWUP_SHA = "8c625423ff879155be00c538f076e546d3c4f89115c7cd2459517d4e9ea66d59"
LISTING_SHA = "b0053149942a378bf6a6c1ad57f74722cb8643d82b3ee4d72b788393ff168500"
PROOF_SHA = "7443fec1c8c550d3ca89cc636fe5580b1621e41bd44a6d6f5d38e6a52cdf3d4d"
MEMBERSHIP_SHA = "058526bf9f8b6149b7b2d500d49f2365dc2462316237d3684fe21e0b47381888"
SEED_SHA = "d16790210324315cf9e5aa01a709060f7768b1242e9866c628e333589401a2bc"
MEMBERSHIP = "membership.private.json"
SEED = "validation-roster-seed.private.csv"
VALIDATION_ROWS = 304
FAMILIES = 302
EMPTY_OBJECT_BYTES = 1805
SLIDE = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def regular_bytes(path):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("A metadata source is not a regular file")
    return path.read_bytes()


def pinned_bytes(path, expected, role):
    contents = regular_bytes(path)
    if sha256(contents) != expected:
        raise ValueError(f"{role} source digest differs from its fixed pin")
    return contents


def csv_rows(contents):
    return csv.DictReader(io.StringIO(contents.decode("utf-8"), newline=""))


def validation_roster(contents):
    rows = {}
    for row in csv_rows(contents):
        if row["split"] != "val":
            continue
        slide = row["slide_id"]
        if not SLIDE.fullmatch(slide) or slide in rows or not row["record_num"]:
            raise ValueError("A validation roster identity is invalid or duplicated")
        rows[slide] = row["record_num"]
    if len(rows) != VALIDATION_ROWS:
        raise ValueError("The fixed original validation roster is incomplete")
    return rows


def label_tokens(contents, roster):
    tokens = {}
    for row in csv_rows(contents):
        slide, record, target = row["slide_id"], row["record_num"], row["target"]
        if (
            roster.get(slide) != record
            or not math.isfinite(float(target))
            or tokens.setdefault(slide, target) != target
        ):
            raise ValueError("A validation ledger identity or target differs")
    if tokens.keys() != roster.keys():
        raise ValueError("A validation ledger does not cover the fixed roster")
    return tokens


def no_duplicate_keys(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Duplicate key in the canonical archive metadata")
        value[key] = item
    return value


def archive_members(contents, roster):
    inventory = json.loads(contents, object_pairs_hook=no_duplicate_keys)
    canonical = json.dumps(
        inventory, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()
    if sha256(canonical) != LISTING_SHA:
        raise ValueError("Canonical archive metadata digest differs")
    if not isinstance(inventory, dict) or not roster.keys() <= inventory.keys():
        raise ValueError("Canonical archive metadata is missing validation identities")
    for slide, item in inventory.items():
        if (
            not SLIDE.fullmatch(slide)
            or not isinstance(item, dict)
            or set(item) != {"name", "bytes"}
            or item["name"] != f"{slide}.parquet"
            or type(item["bytes"]) is not int
            or item["bytes"] <= 0
        ):
            raise ValueError("Invalid archive object metadata")
    omitted = inventory.keys() - roster.keys()
    if (
        len(omitted) != 1
        or inventory[next(iter(omitted))]["bytes"] != EMPTY_OBJECT_BYTES
    ):
        raise ValueError("Archive metadata does not match the E243 empty-bag exclusion")
    return sorted(inventory)


def check_destination(path, expected, *, storage_owner=None):
    if not path.exists() and not path.is_symlink():
        return
    metadata = path.lstat()
    owner = os.geteuid() if storage_owner is None else storage_owner
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_uid != owner
        or stat.S_IMODE(metadata.st_mode) != 0o600
        or path.read_bytes() != expected
    ):
        raise ValueError("An existing protected metadata output does not match")


def publish(stage, outputs, *, storage_owner=None):
    info = stage.lstat()
    owner = os.geteuid() if storage_owner is None else storage_owner
    if (
        stage.resolve() != stage
        or not stat.S_ISDIR(info.st_mode)
        or info.st_uid != owner
        or stat.S_IMODE(info.st_mode) != 0o700
    ):
        raise ValueError(
            "Stage must be an owner-only canonical directory with mode 0700"
        )
    for name, data in outputs.items():
        check_destination(stage / name, data, storage_owner=storage_owner)
    for name, data in outputs.items():
        path = stage / name
        with NamedTemporaryFile(mode="wb", prefix=".e256-", dir=stage) as draft:
            draft.write(data)
            draft.flush()
            try:
                os.link(draft.name, path)
            except FileExistsError:
                check_destination(path, data, storage_owner=storage_owner)


def build(
    roster_path,
    screen_path,
    followup_path,
    inventory_path,
    proof_path,
    stage,
    *,
    storage_owner=None,
):
    roster = validation_roster(pinned_bytes(roster_path, ROSTER_SHA, "Roster"))
    screen = label_tokens(
        pinned_bytes(screen_path, SCREEN_SHA, "Original ledger"), roster
    )
    followup = label_tokens(
        pinned_bytes(followup_path, FOLLOWUP_SHA, "Follow-up ledger"), roster
    )
    if screen != followup:
        raise ValueError("The original validation ledgers disagree on target tokens")
    listed = archive_members(regular_bytes(inventory_path), roster)
    pinned_bytes(proof_path, PROOF_SHA, "E243 filter proof")
    membership = {
        "source_uri": SOURCE_URI,
        "listed_slide_ids": listed,
        "historical_eligible_slide_ids": sorted(roster),
        "archive_listing_sha256": LISTING_SHA,
        "historical_filter_receipt_sha256": PROOF_SHA,
    }

    seed = io.StringIO(newline="")
    writer = csv.writer(seed, lineterminator="\n")
    writer.writerow(("slide_id", "normalized_family", "target", "split"))
    families = {record: canonical_family(record) for record in set(roster.values())}
    if len(set(families.values())) != FAMILIES:
        raise ValueError("The normalized validation family count differs")
    for slide, record in sorted(roster.items()):
        family = f"f_{families[record].encode('utf-8').hex()}"
        writer.writerow((slide, family, followup[slide], "val"))
    output_membership = (json.dumps(membership, indent=2) + "\n").encode()
    output_seed = seed.getvalue().encode()
    if sha256(output_membership) != MEMBERSHIP_SHA or sha256(output_seed) != SEED_SHA:
        raise ValueError("Reconstructed metadata differs from its E243 or E248 pin")
    publish(
        stage.absolute(),
        {MEMBERSHIP: output_membership, SEED: output_seed},
        storage_owner=storage_owner,
    )
    return {
        "scope": "archived_val_304",
        "validation_rows": VALIDATION_ROWS,
        "normalized_families": FAMILIES,
        "archive_listing_sha256": LISTING_SHA,
        "membership_sha256": MEMBERSHIP_SHA,
        "roster_seed_sha256": SEED_SHA,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in (
        "roster",
        "screen-ledger",
        "followup-ledger",
        "archive-listing",
        "historical-filter-proof",
        "stage",
    ):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                args.roster,
                args.screen_ledger,
                args.followup_ledger,
                args.archive_listing,
                args.historical_filter_proof,
                args.stage,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
