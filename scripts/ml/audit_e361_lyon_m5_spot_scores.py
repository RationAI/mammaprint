"""Bind the exact assembled M5 context scope to the blinded BEETLE scorer."""

import argparse
import os
from pathlib import Path

from scripts.ml import audit_e348_lyon_m2_spot_scores as scoring
from scripts.ml import audit_e360_lyon_m5_contexts as contexts
from scripts.ml.audit_e341_lyon_m2_native_structure import hash_file, require, write


EXACT_PLAN_SHA256 = "edd28d00255f8d4a465fb9fa4532b7bfaf7fd030799c9a8698bfc3e081b46c73"
EXACT_E348_METHOD_SHA256 = (
    "60df01f3af32044c7399ea494125ef6e8bc92bfb2c5b8d8c25867d5ac51def12"
)


def freeze(args, lock):
    plan = scoring.private_read(args.geometry, EXACT_PLAN_SHA256)
    scoring.validate_geometry(
        plan, lock, experiment="E360", geometry_lock_sha256=contexts.LOCK_SHA
    )
    manifest = scoring.private_read(args.crop_manifest, args.crop_manifest_sha256)
    receipt = scoring.private_read(
        args.transport_receipt, args.transport_receipt_sha256
    )
    source = plan["source"]
    require(
        manifest["experiment"] == "E360"
        and manifest["geometry_sha256"]
        == receipt["geometry_sha256"]
        == EXACT_PLAN_SHA256
        and manifest["transport_receipt_sha256"] == args.transport_receipt_sha256
        and receipt["source_url"] == source["native_url"]
        and receipt["source_publisher_md5"] == source["archive_md5"]
        and receipt["source_size"] == source["native_bytes"]
        and receipt["body_bytes"] == plan["native_bytes"]
        and set(manifest["contexts"]) == set(scoring.CONTEXT_IDS),
        "Exact E360 crop assembly is required for the E361 release scope",
    )
    actual_ranges = receipt["ranges"]
    require(
        len(actual_ranges) == len(plan["ranges"]),
        "Exact M5 assembly receipt range count changed",
    )
    for actual, expected in zip(actual_ranges, plan["ranges"], strict=True):
        start, end = expected["start"], expected["end_inclusive"]
        require(
            all(actual[key] == expected[key] for key in expected)
            and actual["status"] == 206
            and actual["content_range"]
            == f"bytes {start}-{end}/{source['native_bytes']}"
            and scoring.HEX64.fullmatch(actual["sha256"]),
            "Assembled image receipt differs from the exact M5 TIFF ranges",
        )
    for name in scoring.CONTEXT_IDS:
        expected = plan["contexts"][name]["maximum_bounds_xyxy"]
        row = manifest["contexts"][name]
        require(
            row["native_context_png"] == f"{name}.png"
            and scoring.HEX64.fullmatch(row["native_context_sha256"])
            and row["maximum_bounds_xyxy"] == expected
            and row["rgb_dimensions_xy"]
            == [expected[2] - expected[0], expected[3] - expected[1]]
            and row["native_tile_row_registration_verified"] is True,
            "Assembled image context differs from the E360 registered bounds",
        )
    return {
        "experiment": "E361",
        "stage": "exact_assembly_frozen_before_independent_scoring_release",
        "geometry_sha256": EXACT_PLAN_SHA256,
        "crop_manifest_sha256": args.crop_manifest_sha256,
        "transport_receipt_sha256": args.transport_receipt_sha256,
        "e360_protocol_sha256": contexts.LOCK_SHA,
        "e348_numerical_method_sha256": EXACT_E348_METHOD_SHA256,
        "worker_sha256": hash_file(Path(__file__)),
    }


def score(args, lock):
    release = scoring.private_read(args.run_lock, args.run_lock_sha256)
    require(
        release["experiment"] == "E361"
        and release["stage"]
        == "exact_assembly_frozen_before_independent_scoring_release"
        and release["e360_protocol_sha256"] == contexts.LOCK_SHA
        and release["e348_numerical_method_sha256"] == EXACT_E348_METHOD_SHA256
        and release["geometry_sha256"] == EXACT_PLAN_SHA256
        and release["crop_manifest_sha256"] == args.crop_manifest_sha256
        and release["worker_sha256"] == hash_file(Path(__file__)),
        "Expected exact E361 pre-score assembly freeze",
    )
    args.geometry_sha256 = EXACT_PLAN_SHA256
    result = scoring.score_frozen(
        args,
        lock,
        experiment="E361",
        geometry_experiment="E360",
        protocol_sha256=contexts.LOCK_SHA,
        geometry_lock_sha256=contexts.LOCK_SHA,
        exact_geometry_sha256=EXACT_PLAN_SHA256,
        exact_crop_manifest_sha256=release["crop_manifest_sha256"],
    )
    return result | {
        "e361_run_scope_sha256": args.run_lock_sha256,
        "e359_registration_sha256": lock["pins"]["e359_registration"],
        "e348_numerical_method_sha256": EXACT_E348_METHOD_SHA256,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    for name, paths, hashes in (
        ("freeze-assembly", ("transport-receipt",), ("transport-receipt-sha256",)),
        (
            "score",
            ("run-lock", "quality-seal", "assets"),
            ("run-lock-sha256", "quality-seal-sha256"),
        ),
    ):
        sub = modes.add_parser(name)
        for path in ("geometry", "crop-manifest", "output", *paths):
            sub.add_argument(f"--{path}", type=Path, required=True)
        for digest in ("crop-manifest-sha256", *hashes):
            sub.add_argument(f"--{digest}", required=True)
    args = parser.parse_args()
    lock = contexts.load_lock()
    original = scoring.load_lock()
    require(
        scoring.LOCK_SHA == EXACT_E348_METHOD_SHA256
        and original["model"] == lock["model"],
        "Lyon M2 frozen scoring provenance or BEETLE model changed",
    )
    args.threads = 4
    worker = freeze if args.command == "freeze-assembly" else score
    write(args.output, worker(args, lock))


if __name__ == "__main__":
    main()
