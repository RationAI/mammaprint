"""Verify closed anonymous H&E notes, then join the fixed opening roles."""

import argparse
import os
from collections import Counter
from pathlib import Path

from scripts.ml.audit_e341_lyon_m2_native_structure import (
    hash_file,
    read,
    require,
    write,
)


ROOT = Path(__file__).resolve().parents[2]
LOCK = (
    ROOT
    / "outputs/mask-error-driven-loop-20261205/e414-ternopil-opening-blind-review-lock.json"
)
LOCK_SHA = "8f765ab20928a6265478ccaabca95fc1977bce660f7b23023df098fec6fb8584"
BINDING_SHA = "18d5dce0e23941aa2de6d8846f7cdf7c466e0ce86c6489397f7fafb6fe32358e"
PACKET_PROOF_SHA = "d6c485dde23ef4fe3fcfdb7bfe29187d6d4b63e2a2a40701415f4987029e3b86"
PATTERNS = {
    "cohesive_or_cordlike_epithelial_appearing",
    "dominantly_fibrous_or_stromal",
    "mixed_or_indeterminate",
    "artifact_or_open_space",
}


def private_read(path, pin):
    require(
        path.is_file() and not path.is_symlink() and (path.stat().st_mode & 0o077) == 0,
        "Expected an exact owner-only local artifact",
    )
    return read(path, pin)


def joined_case(packet_root, case, review_file):
    alias = case["packet_alias"]
    manifest_sha = case["packet_manifest_sha256"]
    directory = packet_root / alias
    require(
        directory.name == alias and not directory.is_symlink(),
        "Unexpected packet alias",
    )
    manifest = private_read(directory / "manifest.json", manifest_sha)
    review = private_read(Path(review_file["path"]), review_file["sha256"])
    require(
        manifest["packet_alias"] == alias
        and review["schema_version"] == 1
        and review["packet_manifest_sha256"] == manifest_sha
        and review["closed"] is True
        and review["masked_roles_and_model_scores"] is True
        and len(manifest["views"]) == 2,
        "Closed, exact blinded review required before role join",
    )
    views = {field["alias"]: field for field in manifest["views"]}
    roles = case["role_mapping"]
    require(
        set(roles) == {"target", "control"}
        and set(review["fields"]) == set(views)
        and {v["view_alias"] for v in roles.values()} == set(views),
        "A view or matched role changed",
    )
    result = {}
    for role, binding in roles.items():
        alias = binding["view_alias"]
        view = views[alias]
        observation = review["fields"][alias]
        require(
            view["filename"] == f"{alias}.png"
            and view["native_dimensions_xy"] == [631, 631]
            and observation["png_sha256"] == view["sha256"] == binding["rgb_sha256"]
            and hash_file(directory / view["filename"]) == binding["rgb_sha256"]
            and observation["central_pattern"] in PATTERNS
            and type(observation["detail_gradable"]) is bool
            and all(
                isinstance(observation[k], str) and observation[k]
                for k in ("observations", "limitations")
            ),
            "Image digest, annotation closure or centered reader response changed",
        )
        result[role] = {
            "native_component_area_um2": binding["exact_component_native_area_quanta2"]
            / 1e6,
            "central_pattern": observation["central_pattern"],
            "detail_gradable": observation["detail_gradable"],
            "observations": observation["observations"],
            "limitations": observation["limitations"],
        }
    return {"closed_review_sha256": review_file["sha256"], "matched_views": result}


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("operator-binding", "review-pins", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--review-pins-sha256", required=True)
    args = parser.parse_args()
    read(LOCK, LOCK_SHA)
    receipt = (
        ROOT
        / "outputs/mask-error-driven-loop-20261205/e411-ternopil-blind-pair-verification.json"
    )
    require(
        hash_file(receipt) == PACKET_PROOF_SHA,
        "E411 anonymization verification changed",
    )
    binding = private_read(args.operator_binding, BINDING_SHA)
    review_pins = private_read(args.review_pins, args.review_pins_sha256)
    cases = binding["owner_only_role_and_source_mapping"]
    require(
        set(cases) == {"ID0002", "ID0004", "ID0005", "ID0006"}
        and set(review_pins) == {case["packet_alias"] for case in cases.values()},
        "All four original independent case packets must close before role joins",
    )
    results = {
        case_id: joined_case(
            args.operator_binding.parent / "reader-packets",
            case,
            review_pins[case["packet_alias"]],
        )
        for case_id, case in cases.items()
    }
    totals = {
        role: dict(
            Counter(
                case["matched_views"][role]["central_pattern"]
                for case in results.values()
            )
        )
        for role in ("target", "control")
    }
    double_gradable = sum(
        all(view["detail_gradable"] for view in case["matched_views"].values())
        for case in results.values()
    )
    write(
        args.output,
        {
            "experiment": "E414",
            "protocol_sha256": LOCK_SHA,
            "worker_sha256": hash_file(Path(__file__)),
            "e411_verification_sha256": PACKET_PROOF_SHA,
            "e411_operator_binding_sha256": BINDING_SHA,
            "preview_counts_by_fixed_role": totals,
            "pairs_with_both_centers_gradable": double_gradable,
            "source_cases": results,
            "model_forwards": 0,
        },
    )


if __name__ == "__main__":
    main()
