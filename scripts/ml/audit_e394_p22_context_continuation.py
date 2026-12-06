"""Verify the sealed E390 prefix and acquire its exact eight missing P22 ranges once."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from scripts.ml import audit_e390_p22_native_contexts as context
from scripts.ml.audit_e341_lyon_m2_native_structure import (
    hash_file,
    read,
    require,
    write,
)


MODULE = "scripts.ml.audit_e390_p22_native_contexts"


def load_scope(args, lock):
    p = lock["pins"]
    e390_lock = read(args.e390_lock, p["e390_lock"])
    for path, digest in e390_lock["code_sha256"].items():
        require(hash_file(Path(path)) == digest, "Pinned E390 worker or method changed")
    _, _, full, cached = context.load_scope(
        SimpleNamespace(
            scout_cache=args.scout_cache,
            fit_cache=args.fit_cache,
            lock_sha256=p["e390_lock"],
        ),
        e390_lock,
    )
    require(
        read(args.e390_review, p["e390_review"]) == full,
        "Original E390 geometry scope changed",
    )
    partial = read(args.partial, p["e390_partial"])
    failed = read(
        args.prefix_cache / "abstention.json", partial["failure_receipt_sha256"]
    )
    prefix_size = partial["accepted_body_count"]
    prefix = full["exact_new_ranges"][:prefix_size]
    missing = full["exact_new_ranges"][prefix_size:]
    require(
        partial["experiment"] == "E390"
        and partial["stage"] == "abstained_after_transport_disconnect"
        and partial["review_sha256"] == p["e390_review"]
        and partial["asset"] == lock["asset"] == full["asset"]
        and partial["geometry_sha256"] == full["pins"]["geometry"]
        and partial["bytes_accepted_from_failed_range"] == 0
        and failed["literal_error"]
        == "RemoteDisconnected: Remote end closed connection without response"
        and partial["failed_range"] == failed["failed_range"] == missing[0]
        and failed["accepted_ranges_before_failure"] == prefix
        and partial["reviewed_missing_ranges"] == missing
        and prefix_size == lock["sealed_e390_prefix_ranges"]
        and sum(r["bytes"] for r in prefix) == lock["sealed_e390_prefix_bytes"]
        and [r["tile_id"] for r in missing] == lock["missing_tile_ids"]
        and len(missing) == lock["exact_missing_ranges"]
        and sum(r["bytes"] for r in missing) == lock["exact_maximum_new_body_bytes"],
        "Exact E390 prefix, disconnect or prospective continuation scope changed",
    )
    verified = context.checked_ranges(
        full | {"exact_new_ranges": prefix},
        args.prefix_cache,
        partial["accepted_ranges"],
    )
    require(
        not set(cached) & {r["tile_id"] for r in verified + missing},
        "Original E386/E387 cache would be fetched again",
    )
    scope = {
        "experiment": "E394",
        "stage": "exact_bounded_missing_range_scope",
        "lock_sha256": args.lock_sha256,
        "pins": p,
        "asset": full["asset"],
        "binding_ancestor_geometry_sha256": full["pins"]["geometry"],
        "cached_pre_e390_range_count": len(cached),
        "cached_e390_range_count": len(verified),
        "cached_e390_body_bytes": sum(r["bytes"] for r in verified),
        "failed_without_headers_tile_id": missing[0]["tile_id"],
        "previously_unopened_range_count": len(missing) - 1,
        "maximum_new_body_bytes": lock["exact_maximum_new_body_bytes"],
        "exact_new_ranges": missing,
        "policy": lock["transport_policy"],
    }
    return full, verified, scope


def acquire(scope, args):
    args.destination.mkdir(mode=0o700)
    failure = context.transport.acquire(
        scope["asset"], args.destination, scope["exact_new_ranges"]
    )
    if failure:
        write(
            args.destination / "abstention.json",
            {"experiment": "E394", "review_sha256": args.review_sha256} | failure,
        )
        raise SystemExit(2)
    rows = context.checked_ranges(scope, args.destination)
    write(
        args.destination / "transport.json",
        {
            "experiment": "E394",
            "stage": "exact_missing_native_bodies_verified",
            "asset": scope["asset"],
            "review_sha256": args.review_sha256,
            "e390_partial_sha256": scope["pins"]["e390_partial"],
            "new_body_bytes": sum(r["bytes"] for r in rows),
            "reused_bodies_fetched": 0,
            "ranges": rows,
        },
    )


def assemble(full, prefix, scope, args):
    receipt = read(args.receipt, args.receipt_sha256)
    require(
        receipt["experiment"] == "E394"
        and receipt["stage"] == "exact_missing_native_bodies_verified"
        and receipt["asset"] == scope["asset"]
        and receipt["review_sha256"] == args.review_sha256
        and receipt["e390_partial_sha256"] == scope["pins"]["e390_partial"]
        and receipt["new_body_bytes"] == scope["maximum_new_body_bytes"]
        and receipt["reused_bodies_fetched"] == 0,
        "Exact E394 missing-range response receipt changed",
    )
    suffix = context.checked_ranges(scope, args.receipt.parent, receipt["ranges"])
    args.destination.mkdir(mode=0o700)
    combined = args.destination / "internal-assembly-input"
    combined.mkdir(mode=0o700)
    for rows, directory in ((prefix, args.prefix_cache), (suffix, args.receipt.parent)):
        for row in rows:
            for name in (row["file"], f"tile-{row['tile_id']}.headers"):
                context.reference.private_file(directory / name)
                os.link(directory / name, combined / name)
    cross_checked = context.checked_ranges(full, combined, prefix + suffix)
    # This local adapter envelope supplies the unchanged verifier's input schema.
    # It never replaces the failed E390 receipt and is not published as network evidence.
    combined_receipt = combined / "internal-composed-receipt.json"
    write(
        combined_receipt,
        {
            "experiment": "E390",
            "stage": "exact_native_context_additional_bodies",
            "geometry_sha256": scope["binding_ancestor_geometry_sha256"],
            "review_sha256": scope["pins"]["e390_review"],
            "asset": scope["asset"],
            "new_body_bytes": full["budget"]["additional"]["bytes"],
            "reused_bodies_fetched": 0,
            "ranges": cross_checked,
            "composed_by_E394": {
                "terminated_e390_prefix_sha256": scope["pins"]["e390_partial"],
                "successful_e394_suffix_sha256": args.receipt_sha256,
            },
        },
    )
    pins = scope["pins"]
    shared = [
        "--lock",
        str(args.e390_lock),
        "--lock-sha256",
        pins["e390_lock"],
        "--review",
        str(args.e390_review),
        "--review-sha256",
        pins["e390_review"],
        "--scout-cache",
        str(args.scout_cache),
        "--fit-cache",
        str(args.fit_cache),
    ]
    first, second = [args.destination / n for n in ("rgb-first", "rgb-second")]
    combined_sha = hash_file(combined_receipt)
    for directory in (first, second):
        subprocess.run(
            [
                sys.executable,
                "-m",
                MODULE,
                "verify",
                *shared,
                "--destination",
                str(directory),
                "--receipt",
                str(combined_receipt),
                "--receipt-sha256",
                combined_sha,
            ],
            check=True,
        )
    packet = args.destination / "reviewer-packet"
    subprocess.run(
        [
            sys.executable,
            "-m",
            MODULE,
            "blind",
            *shared,
            "--first",
            str(first),
            "--second",
            str(second),
            "--destination",
            str(packet),
        ],
        check=True,
    )
    packet_proof = packet / "packet-verification.json"
    packet_sha = context.reference.private_file(packet_proof)
    verified = read(packet_proof, packet_sha)
    require(
        verified["stage"] == "role_blind_packet_ready"
        and verified["local_replays_exact"] is True
        and verified["transport_receipt_sha256"] == combined_sha
        and verified["geometry_sha256"] == scope["binding_ancestor_geometry_sha256"],
        "Local assembly and anonymous review packet lineage changed",
    )
    write(
        args.destination / "e394-packet-verification.json",
        verified
        | {
            "experiment": "E394",
            "review_sha256": args.review_sha256,
            "transport_receipt_sha256": args.receipt_sha256,
            "terminated_e390_prefix_sha256": pins["e390_partial"],
            "combined_assembly_input_receipt_sha256": combined_sha,
            "independent_reviewer_packet_receipt_sha256": packet_sha,
            "native_rgb_replays": 2,
            "e394_fetched_only_unavailable_ranges": True,
        },
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "acquire", "assemble"))
    for key in (
        "lock",
        "e390-lock",
        "e390-review",
        "partial",
        "prefix-cache",
        "scout-cache",
        "fit-cache",
    ):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("out", "review", "receipt", "destination"):
        parser.add_argument(f"--{key}", type=Path)
    parser.add_argument("--lock-sha256", required=True)
    for key in ("review-sha256", "receipt-sha256"):
        parser.add_argument(f"--{key}")
    args = parser.parse_args()
    lock = read(args.lock, args.lock_sha256)
    require(
        lock["experiment"] == "E394"
        and hash_file(Path(__file__)) == lock["worker_sha256"],
        "Expected exact E394 scope and pinned worker",
    )
    full, prefix, scope = load_scope(args, lock)
    if args.stage == "preflight":
        require(args.out is not None, "Preflight requires a fresh exact output path")
        write(args.out, scope)
        return
    require(
        args.destination
        and args.review
        and args.review_sha256
        and read(args.review, args.review_sha256) == scope,
        "Expected a fresh destination and exact reviewed E394 continuation scope",
    )
    if args.stage == "acquire":
        acquire(scope, args)
    else:
        require(
            args.receipt and args.receipt_sha256,
            "Expected exact successful E394 receipt",
        )
        assemble(full, prefix, scope, args)


if __name__ == "__main__":
    main()
