"""Seal the two blinded E463 forms, then verify matched results separately."""

import argparse
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from scripts.ml import close_e456_crossed_he_review as crossed
from scripts.ml.prepare_e463_crossed_he_review import ROUTE_SHA


seal, require, parse = crossed.seal, crossed.require, crossed.parse
BLIND_SHA = "46f9ef4c27e7e4ede9c210987673e1e14240c1f10c82fe25f1c013e77151aae0"
ROLE_SHA = "db3f9f586b35b18784968a2a14e3226180599fb480efac8bead9656ed6cacacc"
PROTOCOL_SHA = "a34849ebc39de06b63c380382bc9347fd3840415a5171d1fdba02452dad90be3"
REPORT = Path("outputs/mask-error-driven-loop-20261205")
MEMBERS = 8
MATCH_NAMES = {"E280": "first", "E285": "reserve"}


def packets(blind):
    seal.pinned(
        REPORT / "e463-crossed-fresh-positive-visibility-protocol.md",
        PROTOCOL_SHA,
        private=False,
    )
    doc = parse(seal.pinned(blind, BLIND_SHA))
    require(
        set(doc)
        == {"packets", "feature_names", "allowed_gradability", "prevalence_codes"}
        and len(doc["packets"]) == 2
        and all(crossed.alias(key, "R") for key in doc["packets"])
        and doc["feature_names"] == list(crossed.FEATURES)
        and doc["allowed_gradability"] == list(crossed.GRADES)
        and doc["prevalence_codes"] == crossed.PREVALENCE,
        "Neutral reviewer scope differs",
    )
    return doc["packets"]


def verify(readers, inventory, blobs):
    result = [
        row
        for key in sorted(inventory)
        for row in crossed.verify_packet(
            readers / key, key, inventory[key], blobs[key], expected_members=MEMBERS
        )
    ]
    require(
        len(result) == len({row["member_alias"] for row in result}) == 2 * MEMBERS,
        "Unexpected review alias inventory",
    )
    return result


def close(args):
    inventory = packets(args.blind)
    hashes = parse(seal.pinned(args.form_hashes, args.confirmation_sha))
    for folder in (args.readers, args.returns, args.out.parent):
        seal.owner(folder, directory=True)
    require(
        set(hashes) == set(inventory)
        and {path.name for path in args.returns.iterdir()}
        == {f"{key}.json" for key in hashes}
        and not args.out.exists()
        and not args.out.is_symlink(),
        "Expected two exact forms and a fresh destination",
    )
    staged = Path(tempfile.mkdtemp(prefix=".e463-closure-", dir=args.out.parent))
    try:
        ledgers, matrices = [], []
        for run in ("first", "repeat"):
            directory = staged / run
            directory.mkdir(mode=0o700)
            blobs = {
                key: seal.pinned(args.returns / f"{key}.json", value)
                for key, value in sorted(hashes.items())
            }
            matrix = verify(args.readers, inventory, blobs)
            written = {
                f"{key}.json": seal.write(directory / f"{key}.json", blob)
                for key, blob in blobs.items()
            }
            written["matrix.private.json"] = seal.write(
                directory / "matrix.private.json", seal.encode(matrix)
            )
            matrices.append(matrix)
            ledgers.append(written)
        require(
            ledgers[0] == ledgers[1] and matrices[0] == matrices[1],
            "Blinded closures differ",
        )
        proof = {
            "experiment": "E463",
            "protocol_sha256": PROTOCOL_SHA,
            "blind_sha256": BLIND_SHA,
            "confirmation_sha256": args.confirmation_sha,
            "closures_match": True,
            "artifacts": ledgers[0],
        }
        sha = seal.write(staged / "closure.private.json", seal.encode(proof))
        os.rename(staged, args.out)
    except BaseException:
        shutil.rmtree(staged)
        raise
    print(
        seal.encode(
            {
                "experiment": "E463",
                "closure_sha256": sha,
                "reviewers": len(hashes),
                "members": len(matrix),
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
        ).decode(),
        end="",
    )


def verified_closed(args, inventory):
    proof = parse(seal.pinned(args.closed / "closure.private.json", args.closure_sha))
    require(
        proof["experiment"] == "E463"
        and proof["protocol_sha256"] == PROTOCOL_SHA
        and proof["blind_sha256"] == BLIND_SHA
        and proof["closures_match"] is True,
        "Exact neutral closure does not reconcile",
    )
    for run in ("first", "repeat"):
        folder = args.closed / run
        require(
            {p.name for p in folder.iterdir()} == set(proof["artifacts"]),
            "Neutral closure inventory changed",
        )
        raw = {
            key: seal.pinned(folder / key, sha)
            for key, sha in proof["artifacts"].items()
        }
        verified = verify(
            args.readers, inventory, {key: raw[f"{key}.json"] for key in inventory}
        )
        require(
            verified == parse(raw["matrix.private.json"]),
            "Neutral ordinal replay differs",
        )
    return {row["member_alias"]: row for row in verified}


def crosswalk(args, inventory, grades):
    held = parse(seal.pinned(args.roles, ROLE_SHA))
    source = parse(seal.pinned(args.source, ROUTE_SHA))
    routes = held["routes_by_packet_alias"]
    require(
        held["experiment"] == "E463"
        and held["neutral_packet_seal_sha256"] == BLIND_SHA
        and held["e459_route_sha256"] == ROUTE_SHA
        and set(routes) == set(inventory),
        "Role custody does not bind source and neutral packets",
    )
    original = {row["member_id"]: row for row in source["members"]}
    require(len(original) == MEMBERS, "Original member route incomplete")
    calls = {}
    for index, (packet, rows) in enumerate(sorted(routes.items()), start=1):
        require(
            [row["member_alias"] for row in rows]
            == inventory[packet]["members_in_review_order"]
            and {row["source_member_private"] for row in rows} == set(original),
            "Original alias set or neutral order does not reconcile",
        )
        aligned = {}
        for row in rows:
            ids = row["source_member_private"]
            orig = original[ids]
            require(
                row["custody"] == orig["custody"]
                and row["original_field"] == orig["original_field"]
                and grades[row["member_alias"]]["packet_alias"] == packet,
                "Member role or grade provenance differs",
            )
            member_views = {
                mode: inventory[packet]["pngs"][alias + ".png"]
                for mode, alias in row["views"].items()
            }
            aligned[ids] = (grades[row["member_alias"]], member_views)
        calls[f"reader_{index}"] = aligned
    first, second = calls.values()
    require(
        all(first[key][1] == second[key][1] for key in original),
        "Reader source pixels differ",
    )
    return original, {
        name: {key: row[0] for key, row in aligned.items()}
        for name, aligned in calls.items()
    }


def compare(original, calls):
    rows = []
    for key, name in MATCH_NAMES.items():
        for outcome in ("miss", "correct"):
            members = sorted(
                ids
                for ids, meta in original.items()
                if meta["custody"]["matched_pair"] == key
                and meta["custody"]["outcome"] == outcome
            )
            require(
                len(members) == 2
                and len({original[ids]["custody"]["family"] for ids in members}) == 1
                and all(
                    original[ids]["custody"]["side"] == "positive" for ids in members
                ),
                "Expected two registered positive-index fields per matched outcome",
            )
            result = {}
            for reader, by_id in calls.items():
                readings = [by_id[ids] for ids in members]
                result[reader] = {
                    "flag": any(row["gradability"] != "gradable" for row in readings),
                    "grades": [row["gradability"] for row in readings],
                    "prevalence": {
                        feature: [
                            row["evidence"][feature]["prevalence"] for row in readings
                        ]
                        for feature in crossed.FEATURES
                    },
                }
            rows.append({"pair": name, "outcome": outcome, "ratings": result})
    a, b = calls.values()
    both = [(a[key], b[key]) for key in original]
    feature_agreement = {}
    for feature in crossed.FEATURES:
        assessable = [
            (left["ordinals"][feature], right["ordinals"][feature])
            for left, right in both
            if left["ordinals"][feature] is not None
            and right["ordinals"][feature] is not None
        ]
        feature_agreement[feature] = {
            "exact": sum(x == y for x, y in assessable),
            "jointly_assessable": len(assessable),
            "unknown": MEMBERS - len(assessable),
        }
    return {
        "matched_slides": rows,
        "gradability_exact_agreement": sum(
            x["gradability"] == y["gradability"] for x, y in both
        ),
        "gradability_members": MEMBERS,
        "prevalence_agreement": feature_agreement,
        "e456_exact_visibility_separation_repeats": all(
            result["flag"] == (row["outcome"] == "miss")
            for row in rows
            for result in row["ratings"].values()
        ),
    }


def readout(args):
    inventory = packets(args.blind)
    grades = verified_closed(args, inventory)
    original, calls = crosswalk(args, inventory, grades)
    report = {
        "experiment": "E463",
        "closure_sha256": args.closure_sha,
        **compare(original, calls),
    }
    with args.out.open("xb") as stream:
        stream.write(seal.encode(report))


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    for stage, paths, digest in (
        ("close", ("returns", "form-hashes"), "confirmation-sha"),
        ("readout", ("closed", "roles", "source"), "closure-sha"),
    ):
        cmd = sub.add_parser(stage)
        for name in ("blind", "readers", "out", *paths):
            cmd.add_argument(f"--{name}", type=Path, required=True)
        cmd.add_argument(f"--{digest}", required=True)
    args = p.parse_args()
    (close if args.stage == "close" else readout)(args)


if __name__ == "__main__":
    main()
