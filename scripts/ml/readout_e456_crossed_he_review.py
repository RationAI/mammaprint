"""Join E456 after independent neutral closure and compare all sealed reader calls."""

import argparse
import os
import shutil
import tempfile
from collections import Counter
from itertools import combinations
from pathlib import Path

from scripts.ml import close_e430_blinded_cm5_tile_review as seal
from scripts.ml import close_e453_blinded_negative_review as old_closed
from scripts.ml import close_e456_crossed_he_review as closed
from scripts.ml import prepare_e453_blinded_negative_review as old_prep
from scripts.ml import readout_e453_paired_prevalence as old
from scripts.ml.prepare_e456_crossed_he_review import FEATURES


E453_CLOSURE_SHA = "aee309e7a2814a364266cb968f7b12c888779594e4e8905ce441874347bcf4e0"
E453_PAIRED_SHA = "c5f3f17be162d3088900afb469405586538a11ff53c1ac8259b96ab7f036bc30"
E453_ROUTE_SHA = "98a147f464ef2ac4cf6ce174f75093c35221b68fa78a55f9c618054552497a72"
CROSSWALK_SHA = "dc50faab901638b36870f157750deddc607531224ea849d909c2164253984724"
require = seal.require


def verified_dual_closure(root, dual_sha, blank_seal, readers):
    seal.owner(root, directory=True)
    dual = old.checked_json(root / "dual-seal.private.json", dual_sha)
    require(
        dual["experiment"] == "E456"
        and dual["protocol_sha256"] == closed.PROTOCOL_SHA
        and dual["blind_packet_seal_sha256"] == closed.BLIND_SHA
        and dual["two_closures_byte_identical"] is True
        and dual["crosswalk_or_original_roles_opened"] is False,
        "Expected two identical, role-blind E456 closures",
    )
    packets = closed.neutral_inputs(blank_seal)
    artifacts = dual["sealed_outputs_sha256"]
    expected_names = {"closure.private.json", "matrix.private.json"} | {
        "forms/" + key + ".json" for key in packets
    }
    require(set(artifacts) == expected_names, "Neutral closure inventory differs")
    copies = []
    for subfolder in ("first", "repeat"):
        current = root / subfolder
        seal.owner(current, directory=True)
        seal.owner(current / "forms", directory=True)
        require(
            {path.name for path in current.iterdir()}
            == {"forms", "closure.private.json", "matrix.private.json"}
            and {"forms/" + path.name for path in (current / "forms").iterdir()}
            == {name for name in expected_names if name.startswith("forms/")},
            "Unexpected file in sealed neutral closure",
        )
        copies.append(
            {
                name: seal.pinned(current / name, checksum)
                for name, checksum in artifacts.items()
            }
        )
    require(copies[0] == copies[1], "Neutral closures are no longer byte-identical")
    release = closed.parse(copies[0]["closure.private.json"])
    require(
        release["blind_packet_seal_sha256"] == closed.BLIND_SHA
        and release["protocol_sha256"] == closed.PROTOCOL_SHA
        and release["form_hash_confirmation_sha256"]
        == dual["verified_return_confirmation_sha256"]
        and release["matrix_sha256"] == artifacts["matrix.private.json"]
        and release["reader_form_sha256"]
        == {key: artifacts[f"forms/{key}.json"] for key in packets},
        "Dual closure provenance does not bind the exact individual returns",
    )
    rows = [
        row
        for key in sorted(packets)
        for row in closed.verify_packet(
            readers / key, key, packets[key], copies[0][f"forms/{key}.json"]
        )
    ]
    require(
        len(rows) == 20
        and {r["packet_alias"] for r in rows} == set(packets)
        and closed.parse(copies[0]["matrix.private.json"]) == rows,
        "Independent focused revalidation differs from sealed matrix",
    )
    return packets, {row["member_alias"]: row for row in rows}


def verified_original(args):
    blinded = old.checked_json(args.e453_blind_seal, old_closed.BLIND_SHA)
    release = old.checked_json(
        args.e453_closure / "closure.private.json", E453_CLOSURE_SHA
    )
    rows, raw_calls = old.verify_closed_rows(release, blinded, args.e453_closure)
    scope = old.checked_json(args.scope, old_prep.SCOPE_SHA)
    roles = old.checked_json(args.e453_roles, E453_ROUTE_SHA)
    expected, groups = old.bound_pair_rows(roles, scope, blinded["packets"], rows)
    reduction, private_reduction = old.reduce_pairs(expected, groups, raw_calls)
    public = old.checked_json(args.e453_paired, E453_PAIRED_SHA, private=False)
    sealed = old.checked_json(
        args.e453_owner_paired, public["owner_paired_reduction_sha256"]
    )
    require(
        public["pre_reveal_closure_sha256"]
        == sealed["pre_reveal_closure_sha256"]
        == E453_CLOSURE_SHA
        and all(public[key] == value for key, value in reduction.items())
        and sealed["pairs_owner_only"] == private_reduction,
        "E453 exact paired and owner reductions differ from the original recode",
    )
    return blinded["packets"], expected, groups


def verify_crosswalk(crosswalk, new_packets, new_rows, old_packets, groups):
    historical_routes = {
        visit["member_alias"]: (visit, score["packet_alias"])
        for pair in groups.values()
        for visit, score in pair.values()
    }
    require(
        len(historical_routes) == 10
        and crosswalk["source_neutral_seal_sha256"] == old_closed.BLIND_SHA
        and set(crosswalk["routes_by_packet_alias"]) == set(new_packets),
        "Crosswalk does not bind the two focused readers to the ten original members",
    )
    recoded = {}
    viewed = set()
    for idx, (packet, visits) in enumerate(
        sorted(crosswalk["routes_by_packet_alias"].items()), 1
    ):
        neutral = new_packets[packet]
        require(
            [v["member_alias"] for v in visits] == neutral["members_in_review_order"],
            "Crosswalk differs from sealed neutral order",
        )
        per_reader, seen_png = {}, set()
        for visit in visits:
            old_alias, new_alias = visit["source_member_private"], visit["member_alias"]
            old_route, old_packet = historical_routes[old_alias]
            require(
                new_alias not in viewed
                and old_alias not in per_reader
                and visit["source_packet_private"] == old_packet
                and new_rows[new_alias]["packet_alias"] == packet
                and visit["sources"].keys()
                == visit["views"].keys()
                == old_route["views"].keys(),
                "Crossed original member lineage, uniqueness or exact view schema differs",
            )
            for kind, old_id in old_route["views"].items():
                new_id = visit["views"][kind]
                old_name, new_name = old_id + ".png", new_id + ".png"
                old_png = old_packets[old_packet]["pngs"][old_name]
                require(
                    old.alias(new_id, "V")
                    and new_name not in seen_png
                    and visit["sources"][kind]
                    == {"source_png_private": old_name, **old_png}
                    and neutral["pngs"][new_name] == old_png,
                    "Crossed copy differs from the original neutral source by view",
                )
                seen_png.add(new_name)
            views = set(visit["views"].values())
            row = new_rows[new_alias]
            require(
                all(
                    e["view_alias"] in views
                    for e in (*row["evidence"].values(), row["gradation_evidence"])
                ),
                "Crossed evidence differs from its member-bound view aliases",
            )
            per_reader[old_alias] = row
            viewed.add(new_alias)
        require(
            set(per_reader) == set(historical_routes)
            and seen_png == set(neutral["pngs"]),
            "Each crossed reader must have a bijection over all exact old members",
        )
        recoded[f"reader_{idx}"] = per_reader
    require(viewed == set(new_rows), "The E456 member alias crosswalk is incomplete")
    return recoded


def viewer_pair(pair, lookup):
    members = {side: lookup[alias] for side, alias in pair.items()}
    target, comparator = (members[side] for side in old_prep.MEMBERS)
    raw = {
        item["member_alias"]: (
            item["gradability"],
            {feature: item["evidence"][feature]["prevalence"] for feature in FEATURES},
        )
        for item in members.values()
    }
    directions = {}
    for feature in FEATURES:
        sign, reason = old.direction(target, comparator, feature)
        require(
            sign
            == old.independent_compare(
                target["member_alias"], comparator["member_alias"], raw, feature
            ),
            "Independent ordinal direction differs",
        )
        directions[feature] = {"direction": sign, "unknown_reason": reason}
    grades = {side: row["gradability"] for side, row in members.items()}
    return {
        "member_gradability": grades,
        "visibility_limited_pair": any(
            grade != "gradable" for grade in grades.values()
        ),
        "member_prevalence_codes": {
            side: {
                feature: row["evidence"][feature]["prevalence"] for feature in FEATURES
            }
            for side, row in members.items()
        },
        "directions": directions,
    }


def agreements(ids, pairs, calls, block):
    result = {}
    for l_name, r_name in combinations(calls, 2):
        left, right = calls[l_name], calls[r_name]
        stable = sum(
            left[alias]["gradability"] == right[alias]["gradability"] for alias in ids
        )
        features, directions = {}, {}
        for feature in FEATURES:
            observed = [
                (left[alias]["ordinals"][feature], right[alias]["ordinals"][feature])
                for alias in ids
            ]
            available = sum(a is not None and b is not None for a, b in observed)
            exact = sum(a is not None and b is not None and a == b for a, b in observed)
            unknown = {
                "left_only_uncertain": sum(
                    a is None and b is not None for a, b in observed
                ),
                "right_only_uncertain": sum(
                    a is not None and b is None for a, b in observed
                ),
                "both_uncertain": sum(a is None and b is None for a, b in observed),
            }
            require(
                available + sum(unknown.values()) == len(ids),
                "Agreement denominator does not close",
            )
            features[feature] = {
                "exact": exact,
                "jointly_assessable": available,
                **unknown,
            }
            signs = [
                (
                    pair["ratings"][l_name]["directions"][feature]["direction"],
                    pair["ratings"][r_name]["directions"][feature]["direction"],
                )
                for pair in pairs
            ]
            directions[feature] = {
                "exact_assessable": sum(a == b and a != "unknown" for a, b in signs),
                "jointly_assessable": sum("unknown" not in (a, b) for a, b in signs),
                "includes_unknown": sum("unknown" in (a, b) for a, b in signs),
            }
        flags = sum(
            pair["ratings"][l_name]["visibility_limited_pair"]
            == pair["ratings"][r_name]["visibility_limited_pair"]
            for pair in pairs
        )
        result[l_name + "_vs_" + r_name] = {
            "exact_member_gradability": stable,
            "members": len(ids),
            "ordinal_member_agreement": features,
            "exact_pair_visibility_flag": flags,
            "pairs": len(pairs),
            "pair_direction_agreement": directions,
        }
    return {"scope": block, "agreements": result}


def compare(expected, groups, rereaders):
    original = {
        visit["member_alias"]: row
        for pair in groups.values()
        for visit, row in pair.values()
    }
    all_calls = {"E453": original, **rereaders}
    primary, auxiliary = [], []
    ids = {True: [], False: []}
    for pair_id, value in sorted(groups.items()):
        ref = expected[pair_id]
        selected = ref["primary"]
        pair = {side: visit["member_alias"] for side, (visit, _) in value.items()}
        ratings = {name: viewer_pair(pair, calls) for name, calls in all_calls.items()}
        row = {
            "matched_set": old.SET_NAMES[ref["case_pair"]],
            "historical_call": old.CALLS[ref["outcome_role"]],
            "ratings": ratings,
        }
        (primary if selected else auxiliary).append(row)
        ids[selected].extend(pair.values())
    require(
        len(primary) == 4
        and len(auxiliary) == 1
        and len(ids[True]) == 8
        and len(ids[False]) == 2,
        "Expected four balanced primary and one separate auxiliary pair",
    )
    primary.sort(key=lambda row: (row["matched_set"], row["historical_call"] != "miss"))
    visibility = {}
    for name in all_calls:
        count = Counter(
            row["historical_call"]
            for row in primary
            if row["ratings"][name]["visibility_limited_pair"]
        )
        visibility[name] = {
            "limited_miss_pairs": count["miss"],
            "limited_correct_pairs": count["correct"],
            "replicates_original_visibility_separation": count["miss"] == 2
            and count["correct"] == 0,
        }
    require(
        visibility["E453"]["replicates_original_visibility_separation"],
        "Original contrast changed",
    )
    return {
        "primary_pairs_by_slide_and_reader": primary,
        "auxiliary_pair_separate": auxiliary[0],
        "primary_visibility_by_reader": visibility,
        "both_fresh_readers_repeat_original_separation": all(
            visibility[name]["replicates_original_visibility_separation"]
            for name in rereaders
        ),
        "primary": agreements(
            ids[True], primary, all_calls, "four balanced original primary pairs"
        ),
        "auxiliary": agreements(
            ids[False], auxiliary, all_calls, "one separate auxiliary pair"
        ),
    }


def run(args):
    new_packets, new_rows = verified_dual_closure(
        args.closure, args.dual_seal_sha256, args.blind_seal, args.readers
    )
    # Neither the original reader responses nor either alias/role join is opened before this gate.
    old_packets, expected, groups = verified_original(args)
    crosswalk = old.checked_json(args.crosswalk, CROSSWALK_SHA)
    recoded = verify_crosswalk(crosswalk, new_packets, new_rows, old_packets, groups)
    out = compare(expected, groups, recoded)
    seal.owner(args.destination.parent, directory=True)
    require(
        not args.destination.exists() and not args.destination.is_symlink(),
        "Use a fresh private destination",
    )
    stage = Path(tempfile.mkdtemp(prefix=".e456-readout-", dir=args.destination.parent))
    source = {
        "experiment": "E456",
        "protocol_sha256": closed.PROTOCOL_SHA,
        "pre_reveal_dual_closure_sha256": args.dual_seal_sha256,
        "original_e453_paired_sha256": E453_PAIRED_SHA,
        "crosswalk_sha256": CROSSWALK_SHA,
        "both_closed_forms_independently_reverified": True,
        "e453_role_and_ordinal_reductions_reproduced": True,
        "original_rgb_or_model_scores_opened": False,
    }
    try:
        owner_sha = seal.write(
            stage / "matched.private.json",
            seal.encode(source | {"new_ratings_by_original_member_alias": recoded}),
        )
        seal.write(
            stage / "public.json",
            seal.encode(source | {"private_readout_sha256": owner_sha} | out),
        )
        os.rename(stage, args.destination)
    except BaseException:
        shutil.rmtree(stage)
        raise


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "closure",
        "blind-seal",
        "readers",
        "crosswalk",
        "e453-blind-seal",
        "e453-closure",
        "e453-roles",
        "e453-paired",
        "e453-owner-paired",
        "scope",
        "destination",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--dual-seal-sha256", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
