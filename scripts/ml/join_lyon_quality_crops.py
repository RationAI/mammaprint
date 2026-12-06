"""Join closed opaque crop reviews to exact prior Lyon whole-context decisions."""

import argparse
import json
import os
from pathlib import Path

from scripts.ml.audit_e362_lyon_native_quality_pilot import verified_file, verified_json
from scripts.ml.audit_e365_lyon_quantitative_core_qc import REFERENCES, ROLES


def reconcile_view(packet, original, review, alias):
    filename = packet["file"]
    if Path(filename).name != filename or Path(filename).suffix != ".png":
        raise ValueError("Unexpected anonymous readout image path")
    if (
        packet["alias"] != review["alias"]
        or packet["png_sha256"] != original["png_sha256"]
        or review["png_sha256"] != original["png_sha256"]
        or review["rgb_dimensions_xy"] != packet["rgb_dimensions_xy"]
        or type(review["he_quality_pass"]) is not bool
        or not review["observations"].strip()
    ):
        raise ValueError(f"Closed reader decision does not bind {alias}")


def join_capture(plan_dir, routing, closed_path, closed_sha, previous):
    packet_path = plan_dir / routing["packet_basename"] / "fields.json"
    manifest = verified_json(packet_path, routing["view_manifest_sha256"])["fields"]
    closed = verified_json(closed_path, closed_sha)["fields"]
    packet_rows = {row["alias"]: row for row in manifest}
    reviews = {row["alias"]: row for row in closed}
    aliases = routing["aliases"]
    if not (
        len(manifest) == len(closed) == len(aliases) == 3
        and set(packet_rows) == set(reviews) == set(aliases)
        and {a["context_id"] for a in aliases.values()} == ROLES
        and set(previous["contexts"]) == ROLES
    ):
        raise ValueError(
            "Expected the exact three distinct roles and bound blind returns"
        )
    roles = {}
    for alias, original in aliases.items():
        route, review = packet_rows[alias], reviews[alias]
        reconcile_view(route, original, review, alias)
        verified_file(packet_path.parent / route["file"], route["png_sha256"])
        role = original["context_id"]
        prior = previous["contexts"][role]
        if prior["native_registration_pass"] is not True:
            raise ValueError("Original full-context registration failed")
        roles[role] = {
            "full_context_pass": prior["he_quality_pass"],
            "crop_pass": review["he_quality_pass"],
            "observations": review["observations"],
        }
    return {
        "crop_acceptances": sum(row["crop_pass"] for row in roles.values()),
        "full_context_acceptances": sum(
            row["full_context_pass"] for row in roles.values()
        ),
        "same_decisions": sum(
            row["crop_pass"] == row["full_context_pass"] for row in roles.values()
        ),
        "anonymous_views_sha256": routing["view_manifest_sha256"],
        "closed_crop_review_sha256": closed_sha,
        "contexts": roles,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("E362", "E366"), required=True)
    for option in (
        "operator-map",
        "output",
        "m2-seal",
        "m5-seal",
        "m2-review",
        "m5-review",
    ):
        parser.add_argument(f"--{option}", type=Path, required=True)
    for option in ("operator-map", "m2-review", "m5-review"):
        parser.add_argument(f"--{option}-sha256", required=True)
    args = parser.parse_args()
    routing = verified_json(args.operator_map, args.operator_map_sha256)["captures"]
    if set(routing) != {"m2", "m5"}:
        raise ValueError("Expected exactly the original two public captures")
    captures = {}
    for key in ("m2", "m5"):
        case = key.upper()
        previous = verified_json(getattr(args, f"{key}_seal"), REFERENCES[case])
        captures[case] = join_capture(
            args.operator_map.parent,
            routing[key],
            getattr(args, f"{key}_review"),
            getattr(args, f"{key}_review_sha256"),
            previous,
        )
    result = {
        "experiment": args.experiment,
        "original_full_context_seal_sha256": REFERENCES,
        "closed_independent_crop_readers": len(captures),
        "same_decisions_of_six": sum(r["same_decisions"] for r in captures.values()),
        "captures": captures,
    }
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
