"""Acquire the sealed M5 confirmation rows and score the fixed held-out landmarks."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from scripts.ml.audit_e341_lyon_m2_native_structure import hash_file, require, write
from scripts.ml.audit_e358_lyon_m5_native_scout import (
    GEOMETRY,
    MATCHER,
    PLAN,
    REPORTS,
    ROOT,
    TIFF_STRUCTURE,
    fetch_ranges,
    get_json,
    verify_ranges,
)


LOCK_SHA = "1768d5c1b192717c60f9e9a67702653c9e3f366563a9961ed1aa3df53965a878"
SCOUT = REPORTS / "e358-lyon-m5-native-scout.json"
SCOUT_TRANSPORT = REPORTS / "e358-lyon-m5-native-scout-transport.json"


def match(args, lock, frame, ranges):
    require(
        hash_file(MATCHER) == lock["e346_matcher_sha256"]
        and hash_file(GEOMETRY) == lock["e343_geometric_worker_sha256"],
        "Fixed E346 matcher or geometry changed",
    )
    protocol = get_json(args.protocol, lock["m5_adapted_e343_policy_sha256"])
    require(
        protocol["source"]["native_url"] == lock["author_tiff"]["url"]
        and hash_file(args.preview) == frame["preview_sha256"],
        "Preview or native source changed",
    )
    transport = json.loads(args.receipt.read_bytes())
    keys = ("file", "start", "end_inclusive", "bytes")
    require(
        transport["asset"] == lock["author_tiff"]
        and [{k: row[k] for k in keys} for row in transport["ranges"]]
        == [{k: row[k] for k in keys} for row in ranges],
        "Exact confirmation receipt changed",
    )
    inherited = args.scratch / "inherited.json"
    subprocess.run(
        [
            sys.executable,
            str(MATCHER),
            "--protocol",
            str(args.protocol),
            "--protocol-sha",
            lock["m5_adapted_e343_policy_sha256"],
            "--selection",
            str(PLAN),
            "--selection-sha",
            lock["e356_scout_plan_sha256"],
            "--stage2-plan",
            str(SCOUT),
            "--stage2-sha",
            lock["e358_scout_sha256"],
            "--preview",
            str(args.preview),
            "--receipt",
            str(args.receipt),
            "--output",
            str(inherited),
        ],
        check=True,
        cwd=ROOT,
    )
    result = json.loads(inherited.read_bytes())
    scale = protocol["source"]["geo_hires_scalef"]
    residuals = result["residuals_preview_equivalent_px"]
    write(
        args.scratch / "confirmation.json",
        result
        | {
            "experiment": lock["experiment"],
            "lock_sha256": LOCK_SHA,
            "max_independent_holdout_residual_native_px": max(
                residuals[r] for r in ("holdout_1", "holdout_2")
            )
            / scale,
            "geo_hires_scale": scale,
            "context_crop_rgb_bytes_read": 0,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fetch", "match"))
    for name in ("lock", "scratch", "protocol", "preview", "receipt"):
        parser.add_argument(
            f"--{name}", type=Path, required=name in {"lock", "scratch"}
        )
    args = parser.parse_args()
    os.umask(0o077)
    lock = get_json(args.lock, LOCK_SHA)
    frame = get_json(PLAN, lock["e356_scout_plan_sha256"])
    geometry = get_json(TIFF_STRUCTURE, lock["e353_structural_sha256"])["native_tiff"]
    scout = get_json(SCOUT, lock["e358_scout_sha256"])
    require(
        hash_file(SCOUT_TRANSPORT) == lock["e358_transport_sha256"],
        "Scout transport changed",
    )
    require(
        scout["phase"] == "qualified_scout_planned_confirmation"
        and scout["scout_qualified"]
        and scout["selection_sha256"] == lock["e356_scout_plan_sha256"]
        and scout["protocol_sha256"] == lock["m5_adapted_e343_policy_sha256"]
        and scout["native_receipt_sha256"] == lock["e358_transport_sha256"]
        and scout["combined_native_ranges"] == lock["exact_combined_range_count"]
        and scout["combined_native_bytes"] == lock["exact_combined_bytes"],
        "Original qualified scout or scope changed",
    )
    require(
        all(v == geometry[k] for k, v in lock["author_tiff"].items()),
        "Native source changed",
    )
    ranges = [r for p in scout["confirmation_plans"].values() for r in p["ranges"]]
    verify_ranges(
        ranges,
        geometry,
        lock["exact_confirmation_range_count"],
        lock["exact_confirmation_bytes"],
    )
    args.scratch.mkdir(mode=0o700)
    if args.stage == "fetch":
        fetch_ranges(args.scratch, ranges, lock["author_tiff"])
    else:
        require(
            all([args.protocol, args.preview, args.receipt]),
            "Entrypoint requires pinned local inputs",
        )
        match(args, lock, frame, ranges)


if __name__ == "__main__":
    main()
