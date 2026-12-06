"""Acquire the sealed M5 native scout fragments and run the fixed E346 matcher."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.request import build_opener

from scripts.ml.acquire_e336_lyon_sidecars import NoRedirect
from scripts.ml.audit_e341_lyon_m2_native_structure import hash_file, require, write
from scripts.ml.audit_e353_lyon_m5_structure import fetch_exact


LOCK_SHA = "fa766d439f2bc087329436bb9842f2b7f4a9cd1cd643d2149f23f0ddea5d5568"
ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "outputs/mask-error-driven-loop-20261205"
PLAN = REPORTS / "e356-lyon-m5-roi-scout.json"
TIFF_STRUCTURE = REPORTS / "e353-lyon-m5-structural.json"
MATCHER = ROOT / "scripts/ml/audit_e346_lyon_m2_native_registration.py"
GEOMETRY = ROOT / "scripts/ml/audit_e343_lyon_m2_registration.py"


def get_json(path, expected):
    require(hash_file(path) == expected, "Pinned input changed")
    return json.loads(path.read_bytes())


def verify_ranges(ranges, geometry, expected_count, expected_bytes):
    require(
        len(ranges) == len({row["file"] for row in ranges}) == expected_count,
        "Exact range count changed",
    )
    require(
        sum(row["bytes"] for row in ranges) == expected_bytes,
        "Exact range byte total changed",
    )
    width, height = geometry["tile_grid_count_xy"]
    tile_height = geometry["tile_dims_xy"][1]
    layout = geometry["raw_rgb_layout"]
    for row in ranges:
        require(
            Path(row["file"]).name == row["file"] and row["file"].endswith(".rgb"),
            "Unexpected fragment filename",
        )
        x, y = row["tile_xy"]
        a, b = row["first_stored_row"], row["last_stored_row"]
        require(
            0 <= x < width and 0 <= y < height and 0 <= a <= b < tile_height,
            "Tile or row outside source",
        )
        stride = layout["per_stored_row_bytes"]
        base = layout["first"] + (x + width * y) * layout["per_tile_bytes"]
        require(
            row["start"] == base + a * stride
            and row["end_inclusive"]
            == base + (b + 1) * stride - 1
            < geometry["first_ifd_offset"]
            and row["bytes"] == (b - a + 1) * stride,
            "Native range does not reproduce from independently verified metadata",
        )


def fetch_ranges(destination, ranges, asset):
    opener = build_opener(NoRedirect())
    receipts = []
    for row in ranges:
        value = fetch_exact(opener, asset, row)
        path = destination / row["file"]
        with path.open("xb") as stream:
            stream.write(value)
        receipts.append(
            row
            | {
                "status": 206,
                "content_range": f"bytes {row['start']}-{row['end_inclusive']}/{asset['compressed_bytes']}",
                "sha256": hash_file(path),
            }
        )
    write(destination / "transport.json", {"asset": asset, "ranges": receipts})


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
    subset = ("file", "start", "end_inclusive", "bytes")
    require(
        transport["asset"] == lock["author_tiff"]
        and [{k: row[k] for k in subset} for row in transport["ranges"]]
        == [{k: row[k] for k in subset} for row in ranges],
        "Exact scout receipt changed",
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
    confirmation = [
        r for p in result.get("confirmation_plans", {}).values() for r in p["ranges"]
    ]
    write(
        args.scratch / "scout.json",
        result
        | {
            "experiment": lock["experiment"],
            "lock_sha256": LOCK_SHA,
            "confirmation_ranges_planned": len(confirmation),
            "confirmation_bytes_planned": sum(row["bytes"] for row in confirmation),
            "confirmation_rgb_bytes_read": 0,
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
    require(
        frame["phase"] == "planned_scout" and frame["analysis_center_hull_qualified"],
        "Unqualified scout",
    )
    require(
        all(v == geometry[k] for k, v in lock["author_tiff"].items()),
        "Native source changed",
    )
    approved = lock["approved_manifest_bounds"]
    ranges = frame["scout"]["ranges"]
    verify_ranges(
        ranges, geometry, approved["range_count"], approved["exact_body_bytes"]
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
