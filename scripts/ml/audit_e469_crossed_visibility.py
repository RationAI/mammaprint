"""Verify two E469 reader closures before joining the protected nomination."""

import argparse
import os
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from scripts.ml import close_e456_crossed_he_review as crossed
from scripts.ml import prepare_e469_crossed_visibility as prepared


native, restored, parse = prepared.native, prepared.restored, crossed.parse
seal, require = crossed.seal, crossed.require
MEMBERS = prepared.MEMBERS
SIDES = ("negative", "positive")
OUTCOMES = ("miss", "correct")


def inventory(root, preparation_sha):
    native.owner(root, directory=True)
    native.pinned(prepared.PROTOCOL, prepared.PROTOCOL_SHA)
    stage = prepared.pinned_document(
        root / "blind" / "preparation-receipt.private.json", preparation_sha
    )
    blinded = prepared.pinned_document(
        root / "blind" / "packet-seal.private.json", stage["neutral_packet_seal_sha256"]
    )
    packets = blinded["packets"]
    require(
        stage["experiment"] == "E469"
        and stage["status"] == "verified_crossed_reader_packets"
        and stage["reader_packets"] == 2
        and stage["members_per_reader"] == MEMBERS
        and stage["verified_png_copies"] == 96
        and stage["verified_png_metadata_free"] is True
        and stage["outcome_nomination_maps_opened"] is False
        and stage["worker_sha256"] == native.sha(Path(prepared.__file__))
        and set(blinded)
        == {"packets", "feature_names", "allowed_gradability", "prevalence_codes"}
        and len(packets) == 2
        and all(crossed.alias(key, "R") for key in packets)
        and blinded["feature_names"] == list(crossed.FEATURES)
        and blinded["allowed_gradability"] == list(crossed.GRADES)
        and blinded["prevalence_codes"] == crossed.PREVALENCE,
        "Expected an exact E469 neutral packet seal and preparation scope",
    )
    native.owner(root / "readers", directory=True)
    require(
        {p.name for p in (root / "readers").iterdir()} == set(packets),
        "Reader directory inventory differs from the blinded seal",
    )
    return packets, stage


def verify_forms(root, packets, forms):
    matrix = [
        row
        for key in sorted(packets)
        for row in crossed.verify_packet(
            root / "readers" / key,
            key,
            packets[key],
            forms[key],
            expected_members=MEMBERS,
        )
    ]
    require(
        len(matrix) == len({row["member_alias"] for row in matrix}) == 32,
        "Expected 32 globally unique crossed reviewer member aliases",
    )
    return matrix


def close(args):
    packets, prepared_record = inventory(args.packets, args.preparation_sha)
    hashes = prepared.pinned_document(
        args.form_hashes, args.confirmation_sha, limit=8_000
    )
    for folder in (args.returns, args.out.parent):
        native.owner(folder, directory=True)
    require(
        set(hashes) == set(packets)
        and all(prepared.HEX.fullmatch(d) for d in hashes.values())
        and {p.name for p in args.returns.iterdir()} == {f"{p}.json" for p in hashes}
        and not args.out.exists()
        and not args.out.is_symlink(),
        "Expected exactly two separately pinned reader forms and a fresh destination",
    )
    with tempfile.TemporaryDirectory(
        prefix=".e469-closure-", dir=args.out.parent
    ) as tmp:
        staged = Path(tmp) / "complete"
        staged.mkdir(mode=0o700)
        copies, matrices = [], []
        for run in ("first", "repeat"):
            directory = staged / run
            directory.mkdir(mode=0o700)
            forms = {
                key: seal.pinned(args.returns / f"{key}.json", h)
                for key, h in sorted(hashes.items())
            }
            matrix = verify_forms(args.packets, packets, forms)
            hashes_saved = {
                f"{key}.json": seal.write(directory / f"{key}.json", raw)
                for key, raw in forms.items()
            }
            hashes_saved["matrix.private.json"] = seal.write(
                directory / "matrix.private.json", seal.encode(matrix)
            )
            copies.append(hashes_saved)
            matrices.append(matrix)
        require(
            copies[0] == copies[1] and matrices[0] == matrices[1],
            "Blinded closures differ",
        )
        trace = {
            "experiment": "E469",
            "protocol_sha256": prepared.PROTOCOL_SHA,
            "preparation_receipt_sha256": args.preparation_sha,
            "neutral_packet_seal_sha256": prepared_record["neutral_packet_seal_sha256"],
            "form_hash_confirmation_sha256": args.confirmation_sha,
            "reader_form_sha256": hashes,
            "two_neutral_closures_byte_identical": True,
            "artifacts": copies[0],
        }
        sha = seal.write(staged / "closure.private.json", seal.encode(trace))
        os.rename(staged, args.out)
    return {
        "experiment": "E469",
        "closure_sha256": sha,
        "reviewers": len(packets),
        "reviewer_member_observations": len(matrix),
        "gradability": dict(Counter(row["gradability"] for row in matrix)),
        "uncertain": dict(
            Counter(
                feature
                for row in matrix
                for feature, grade in row["ordinals"].items()
                if grade is None
            )
        ),
    }


def check_close(args, packets, stage):
    native.owner(args.closed, directory=True)
    proof = prepared.pinned_document(
        args.closed / "closure.private.json", args.closure_sha, limit=20_000
    )
    require(
        proof["experiment"] == "E469"
        and proof["protocol_sha256"] == prepared.PROTOCOL_SHA
        and proof["preparation_receipt_sha256"] == args.preparation_sha
        and proof["neutral_packet_seal_sha256"] == stage["neutral_packet_seal_sha256"]
        and proof["two_neutral_closures_byte_identical"] is True
        and prepared.HEX.fullmatch(proof["form_hash_confirmation_sha256"])
        and set(proof["reader_form_sha256"]) == set(packets)
        and set(proof["artifacts"])
        == {"matrix.private.json", *(f"{key}.json" for key in packets)}
        and all(
            proof["artifacts"][f"{key}.json"] == h
            for key, h in proof["reader_form_sha256"].items()
        ),
        "Exact neutral closure lineage does not bind the two original returns",
    )
    for run in ("first", "repeat"):
        folder = args.closed / run
        native.owner(folder, directory=True)
        require(
            {p.name for p in folder.iterdir()} == set(proof["artifacts"]),
            "Closure inventory changed",
        )
        raw = {
            name: seal.pinned(folder / name, h)
            for name, h in proof["artifacts"].items()
        }
        verified = verify_forms(
            args.packets, packets, {p: raw[f"{p}.json"] for p in packets}
        )
        require(
            verified == parse(raw["matrix.private.json"]),
            "Independent ordinal replay differs",
        )
    return {row["member_alias"]: row for row in verified}


def bind_sources(args, stage):
    role_map = prepared.pinned_document(
        args.packets / "custody" / "role-map.private.json",
        stage["owner_role_map_sha256"],
    )
    require(
        role_map["experiment"] == "E469"
        and all(
            role_map[k] == stage[k]
            for k in (
                "e468_scope_sha256",
                "e468_complete_receipt_sha256",
                "e468_protected_receipt_sha256",
                "neutral_packet_seal_sha256",
            )
        )
        and role_map["e465_route_sha256"] == restored.E465_ROUTE_SHA
        and role_map["e465_nomination_sha256"] == restored.E465_NOMINATION_SHA
        and role_map["e467_geometry_sha256"] == restored.E467_GEOMETRY_SHA,
        "Owner custody no longer binds the neutral and original E465/E467/E468 route",
    )
    original_rows, complete = prepared.accepted_native(
        SimpleNamespace(
            native=args.native,
            scope=args.scope,
            scope_sha=stage["e468_scope_sha256"],
            receipt_sha=stage["e468_complete_receipt_sha256"],
        )
    )
    require(
        complete["protected_receipt_sha256"] == stage["e468_protected_receipt_sha256"],
        "Original E468 protected receipt changed",
    )
    return role_map["routes_by_packet_alias"], {r["frame_id"]: r for r in original_rows}


def bind_nominations(args, original):
    nomination = prepared.pinned_document(args.nomination, restored.E465_NOMINATION_SHA)
    owner = prepared.pinned_document(
        args.e465_route,
        restored.E465_ROUTE_SHA,
        limit=1_000_000,
    )
    geom = prepared.pinned_document(args.e467_geometry, restored.E467_GEOMETRY_SHA)
    require(
        owner["experiment"] == nomination["experiment"] == "E465"
        and geom["experiment"] == "E467"
        and owner["nomination_sha256"]
        == geom["e465_nomination_sha256"]
        == restored.E465_NOMINATION_SHA
        and geom["e465_route_sha256"] == restored.E465_ROUTE_SHA
        and len(geom["sources"]) == 8,
        "Original matched nomination and coordinate scopes changed",
    )
    by_locator = {g["source_locator"]: g for g in geom["sources"]}
    grouped = {}
    seen = set()
    counts = Counter()
    for pair in nomination["pairs"]:
        side = pair["side"]
        require(side in SIDES, "Unexpected recorded assay side")
        counts[side] += 1
        label = f"{side}_{counts[side]}"
        grouped[label] = {"recorded_side": side}
        for role, key in (("miss", "miss_id"), ("correct", "correct_id")):
            case = owner["all_candidate_cases"][pair[key]]
            locator = case["owner_locator"]
            lookup = by_locator[locator]
            slot = lookup["slot"]
            require(
                locator not in seen
                and lookup["recorded_side"] == side
                and case["coordinate_sha256"] == lookup["coordinate_sha256"],
                "Source slot, exact coordinate lineage or recorded side changed",
            )
            seen.add(locator)
            supports = sorted(
                name for name, row in original.items() if row["source_slot"] == slot
            )
            require(
                len(supports) == 2
                and [original[name]["field_slot"] for name in supports] == [1, 2],
                "Each nominated source must have its same two E468 footprints",
            )
            grouped[label][role] = supports
    require(
        counts == {"negative": 2, "positive": 2} and seen == set(by_locator),
        "Frozen balanced pair scope changed",
    )
    return grouped


def join_crossed(routes, original, packets, graded):
    require(set(routes) == set(packets), "Owner and neutral packet roster mismatch")
    calls = {}
    views = {}
    for index, (packet, rows) in enumerate(sorted(routes.items()), start=1):
        require(
            [row["member_alias"] for row in rows]
            == packets[packet]["members_in_review_order"]
            and {r["source_member_private"] for r in rows} == set(original),
            "Original alias set and delivered neutral packet order do not agree",
        )
        calls[f"reader_{index}"] = {}
        views[packet] = {}
        for row in rows:
            key = row["source_member_private"]
            alias = row["member_alias"]
            require(
                all(
                    row[k] == original[key][k]
                    for k in ("source_slot", "field_slot", "native_rgb_sha256")
                )
                and graded[alias]["packet_alias"] == packet,
                "Member role or grade provenance changed",
            )
            calls[f"reader_{index}"][key] = graded[alias]
            views[packet][key] = {
                kind: packets[packet]["pngs"][v + ".png"]
                for kind, v in row["views"].items()
            }
    require(len(views) == 2, "Expected two original physical view inventories")
    first, second = views.values()
    require(
        first == second, "Two readers did not receive the exact same physical views"
    )
    return calls


def summarize(groups, calls):
    matched = []
    for name, group in groups.items():
        cases = {}
        for role in OUTCOMES:
            cases[role] = {}
            for reader, values in calls.items():
                fields = [values[key] for key in group[role]]
                cases[role][reader] = {
                    "flag": any(row["gradability"] != "gradable" for row in fields),
                    "gradability_in_frozen_field_order": [
                        row["gradability"] for row in fields
                    ],
                    "prevalence_in_frozen_field_order": {
                        f: [row["evidence"][f]["prevalence"] for row in fields]
                        for f in crossed.FEATURES
                    },
                }
        matched.append(
            {
                "matched_pair": name,
                "recorded_side": group["recorded_side"],
                "case_ratings": cases,
            }
        )

    def flags(eligible, reader):
        result = Counter()
        for pair in eligible:
            miss, correct = (pair["case_ratings"][r][reader]["flag"] for r in OUTCOMES)
            result.update(
                {
                    "pairs": 1,
                    "flagged_misses": int(miss),
                    "flagged_correct": int(correct),
                    "miss_only": int(miss and not correct),
                    "correct_only": int(correct and not miss),
                    "both_flagged": int(miss and correct),
                    "neither_flagged": int(not miss and not correct),
                }
            )
        return dict(result)

    first, second = calls.values()
    agreement = {}
    for feature in crossed.FEATURES:
        compare = [
            (first[key]["ordinals"][feature], second[key]["ordinals"][feature])
            for key in first
        ]
        jointly = [
            (left, right)
            for left, right in compare
            if left is not None and right is not None
        ]
        agreement[feature] = {
            "exact": sum(left == right for left, right in jointly),
            "jointly_assessable": len(jointly),
            "at_least_one_uncertain": len(compare) - len(jointly),
        }
    return {
        "matched_pairs": matched,
        "each_reader_visibility_flags_by_recorded_side_and_overall": {
            reader: {
                scope: flags(
                    [
                        r
                        for r in matched
                        if scope == "all" or r["recorded_side"] == scope
                    ],
                    reader,
                )
                for scope in (*SIDES, "all")
            }
            for reader in calls
        },
        "gradability_exact_agreement": sum(
            first[k]["gradability"] == second[k]["gradability"] for k in first
        ),
        "gradability_members": len(first),
        "prevalence_agreement": agreement,
    }


def readout(args):
    packets, stage = inventory(args.packets, args.preparation_sha)
    graded = check_close(args, packets, stage)
    routes, original = bind_sources(args, stage)
    groups = bind_nominations(args, original)
    calls = join_crossed(routes, original, packets, graded)
    native.owner(args.out.parent, directory=True)
    native.write(
        args.out,
        {
            "experiment": "E469",
            "protocol_sha256": prepared.PROTOCOL_SHA,
            "preparation_sha256": args.preparation_sha,
            "verified_neutral_closure_sha256": args.closure_sha,
            "bound_E465_nomination_sha256": restored.E465_NOMINATION_SHA,
            "bound_E467_geometry_sha256": restored.E467_GEOMETRY_SHA,
            **summarize(groups, calls),
        },
    )
    return {"experiment": "E469", "paired_readout_sha256": native.sha(args.out)}


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    neutral = phases.add_parser("close")
    paired = phases.add_parser("readout")
    for phase in (neutral, paired):
        for name in ("packets", "out"):
            phase.add_argument(f"--{name}", type=Path, required=True)
        phase.add_argument("--preparation-sha", required=True)
    for cmd, names, digest in (
        (neutral, ("returns", "form-hashes"), "confirmation-sha"),
        (
            paired,
            ("closed", "native", "scope", "e465-route", "nomination", "e467-geometry"),
            "closure-sha",
        ),
    ):
        for name in names:
            cmd.add_argument(f"--{name}", type=Path, required=True)
        cmd.add_argument(f"--{digest}", required=True)
    args = parser.parse_args()
    result = (close if args.phase == "close" else readout)(args)
    print(native.encoded(result).decode(), end="")


if __name__ == "__main__":
    main()
