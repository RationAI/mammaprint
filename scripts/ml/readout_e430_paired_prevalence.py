"""Compute frozen E430 paired directions after a separately authorized reveal."""

import argparse
import json
import os
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import close_e430_blinded_cm5_tile_review as closed


PREPARATION_SHA = "106f83d6e38cd617cb4b737cd2e00b40580726d02fb49041204b84485aa3cb84"
E420_HANDOFF_SHA = "428802cb1325db9ea9512f7a98537c380179ff592ca9152a3ead8f9ef9e4992b"
E429_SHA = "f062483a2ed1e7157ec938346e999c3c1d645c99b698f939e82eb0670aa0102a"
E429_LOCK_SHA = "35991c715348c31481f978cb6237a517d41a66e829d7f22e63bc7b36cb3707e3"
E429_PRIMARY_SHA = "a893481b15610c604bfa4ff8b55463b56872098ae098f08da6a8145b791ece4b"
DIRECTIONS = ("higher", "lower", "tie", "unknown")
ROLE_GROUP = {
    "original-A": "miss_original",
    "original-B": "miss_original",
    "control-A": "miss_geometry",
    "control-B": "miss_geometry",
    "low_epithelial_target": "correct_low_epi",
    "high_epithelial_comparator": "correct_high_epi",
}
CASE_ALIAS = {
    "E280": "miss_1", "E285": "miss_2",
    "E305-control-for-E280": "correct_1", "E305-control-for-E285": "correct_2",
}


def direction(target, comparator, feature):
    unavailable = tuple(row["gradability"] == "ungradable" for row in (target, comparator))
    if any(unavailable):
        reason = "both_ungradable" if all(unavailable) else "target_ungradable" if unavailable[0] else "comparator_ungradable"
        return "unknown", reason
    a, b = target["ordinals"][feature], comparator["ordinals"][feature]
    if a is None or b is None:
        reason = "both_uncertain" if a is b is None else "target_uncertain" if a is None else "comparator_uncertain"
        return "unknown", reason
    return ("higher" if a > b else "lower" if a < b else "tie"), None


def per_pair(matrix, route, original):
    features = matrix["feature_order"]
    tiles = {row["tile_alias"]: row for row in matrix["tiles"]}
    closed.require(len(tiles) == 24 and len(features) == 6 and len(set(features)) == 6,
                   "Need the exact closed 24-tile ordinal matrix")
    expected_cases = set(CASE_ALIAS)
    observed_cases = set()
    seen = set()
    pairs = []
    primary = {(row["case_private"], row["field_private"]): row for row in original}
    closed.require(len(primary) == len(original) == 12, "Duplicate or missing original E429 pair")
    for packet, visits in sorted(route["routes_by_packet_alias"].items()):
        by_field = defaultdict(dict)
        (case,) = {row["case_private"] for row in visits}
        closed.require(case in expected_cases - observed_cases, "Unexpected or duplicated case after reveal")
        observed_cases.add(case)
        for item in visits:
            alias = item["tile_alias"]
            tile = tiles[alias]
            role = item["field_private"]
            member = item["member_private"]
            closed.require(
                alias not in seen and tile["packet_alias"] == packet and role in ROLE_GROUP
                and member in {"target", "comparator"} and member not in by_field[role]
                and item["native_tile_bounds_private"] == primary[case, role][f"{member}_native_xyxy_private"],
                "Closed alias/index does not join the exact original pair",
            )
            seen.add(alias)
            by_field[role][member] = tile
        role_expected = (
            {"original-A", "original-B", "control-A", "control-B"}
            if CASE_ALIAS[case].startswith("miss_") else {"low_epithelial_target", "high_epithelial_comparator"}
        )
        closed.require(set(by_field) == role_expected, "Confirmed original field roles differ")
        for field, members in sorted(by_field.items()):
            target, comparator = members["target"], members["comparator"]
            results = {}
            for name in features:
                result, reason = direction(target, comparator, name)
                results[name] = {
                    "direction": result, "unknown_reason": reason,
                    "target_ordinal": target["ordinals"][name], "comparator_ordinal": comparator["ordinals"][name],
                }
            pairs.append({
                "source_case_private": case, "source_field_private": field,
                "anonymous_case": CASE_ALIAS[case], "field_role": ROLE_GROUP[field],
                "target_tile": target["tile_alias"], "comparator_tile": comparator["tile_alias"],
                "target_gradability": target["gradability"], "comparator_gradability": comparator["gradability"],
                "features": results,
            })
    closed.require(seen == set(tiles) and observed_cases == expected_cases and len(pairs) == 12,
                   "Expected a bijection for all 24 tiles and 12 fixed primary pairs")
    return pairs


def attach_evidence(pairs, release):
    closed.require(
        release["experiment"] == "E429" and release["protocol_sha256"] == E429_LOCK_SHA
        and release["owner_primary_pair_plan_sha256"] == E429_PRIMARY_SHA
        and release["reader_packets_generated"] is False
        and all(row["selected_primary_pair"] for row in release["fields"]),
        "Original E429 primary selection evidence differs",
    )
    index = {(row["anonymous_case"], row["original_field_code"]): row for row in release["fields"]}
    closed.require(len(index) == len(release["fields"]) == len(pairs) == 12,
                   "Need the exact original signed selection evidence for twelve primary pairs")
    for pair in pairs:
        original = index[pair["anonymous_case"], pair["source_field_private"]]
        evidence = original["selected_historical_evidence"]
        target_shift, comparator_shift = (evidence[f"{member}_singleton_affine_shift"]
                                          for member in ("target", "comparator"))
        closed.require(
            evidence["target_centered_evidence"] < 0 and target_shift > 0
            and (comparator_shift > 0) == (evidence["comparator_centered_evidence"] < 0),
            "Original centered evidence or singleton direction changed",
        )
        pair["original_historical_evidence"] = {
            "target_centered_evidence": evidence["target_centered_evidence"],
            "comparator_centered_evidence": evidence["comparator_centered_evidence"],
            "target_singleton_affine_shift": target_shift, "comparator_singleton_affine_shift": comparator_shift,
            "d_target_minus_comparator_affine_shift": target_shift - comparator_shift,
        }


def historical_range(pairs):
    result = {}
    for name in ("target_singleton_affine_shift", "comparator_singleton_affine_shift",
                 "d_target_minus_comparator_affine_shift"):
        values = [row["original_historical_evidence"][name] for row in pairs]
        result[name] = {
            "min_max": [min(values), max(values)] if values else None,
            "positive": sum(v > 0 for v in values), "negative": sum(v < 0 for v in values),
            "zero": sum(v == 0 for v in values),
        }
    return result


def evidence_by_grade_and_call(pairs, features):
    grade_groups = {
        "both_gradable": [row for row in pairs if row["target_gradability"] == row["comparator_gradability"] == "gradable"],
        "at_least_one_limited_or_ungradable": [
            row for row in pairs if row["target_gradability"] != "gradable" or row["comparator_gradability"] != "gradable"
        ],
    }
    return {
        "by_pair_gradability": {
            group: {"pairs": len(rows), **historical_range(rows)} for group, rows in grade_groups.items()
        },
        "d_range_by_feature_direction": {
            feature: {
                name: historical_range(
                    [row for row in pairs if row["features"][feature]["direction"] == name]
                )["d_target_minus_comparator_affine_shift"]["min_max"]
                for name in DIRECTIONS
            }
            for feature in features
        },
    }


def aggregate(pairs, features):
    summary = {}
    for feature in features:
        direction_counts = Counter(row["features"][feature]["direction"] for row in pairs)
        unknown = Counter(row["features"][feature]["unknown_reason"] for row in pairs
                          if row["features"][feature]["direction"] == "unknown")
        closed.require(sum(direction_counts.values()) == len(pairs) and sum(unknown.values()) == direction_counts["unknown"],
                       "Paired direction counts do not close")
        summary[feature] = {
            **{name: direction_counts[name] for name in DIRECTIONS},
            "known_pairs": len(pairs) - direction_counts["unknown"],
            "unknown_reasons": dict(unknown),
        }
    return {
        "pairs": len(pairs), "distinct_cases": len({row["anonymous_case"] for row in pairs}),
        "target_gradability": dict(Counter(row["target_gradability"] for row in pairs)),
        "comparator_gradability": dict(Counter(row["comparator_gradability"] for row in pairs)),
        "gradability_in_target_comparator_order": dict(Counter(
            row["target_gradability"] + "/" + row["comparator_gradability"] for row in pairs
        )),
        "feature_directions": summary,
        "original_historical_effect_ranges": historical_range(pairs),
    }


def verify_independent(original_forms, pairs, features, overall, by_role, by_case):
    """Recode the original strings and reconstruct paired counts independently in SQLite."""
    with sqlite3.connect(":memory:") as db:
        db.execute("create table calls(alias text, feature text, grade text, ordinal integer)")
        db.execute("create table pairs(target text, control text, role text, case_id text)")
        for doc in original_forms:
            order = [row["code"] for row in doc["prevalence_codes"] if row["code"] != "uncertain"]
            db.executemany("insert into calls values (?, ?, ?, ?)", (
                (tile["tile_alias"], feature, tile["gradability"], order.index(state)
                 if state in order else None)
                for tile in doc["tiles"] for feature, state in tile["prevalence"].items()
            ))
        db.executemany("insert into pairs values (?, ?, ?, ?)", (
            (row["target_tile"], row["comparator_tile"], row["field_role"], row["anonymous_case"]) for row in pairs
        ))
        db.execute(
            """create view outcomes as select p.target, p.control, p.role, p.case_id, a.feature,
               case when a.grade='ungradable' or b.grade='ungradable' or
                         a.ordinal is null or b.ordinal is null then 'unknown'
                    when a.ordinal > b.ordinal then 'higher'
                    when a.ordinal < b.ordinal then 'lower'
                    else 'tie' end as direction
               from pairs p join calls a on p.target=a.alias
               join calls b on p.control=b.alias and a.feature=b.feature"""
        )
        reported = {(row["target_tile"], row["comparator_tile"], feature): value["direction"]
                    for row in pairs for feature, value in row["features"].items()}
        regenerated = {
            (a, b, feature): value for a, b, feature, value in db.execute(
                "select target, control, feature, direction from outcomes"
            )
        }
        closed.require(len(regenerated) == 72 and regenerated == reported,
                       "Independent ordinal recoding does not reproduce the 72 pair calls")
        for filter_sql, records in (("", {"all": overall}), ("where role=?", by_role), ("where case_id=?", by_case)):
            for name, result in records.items():
                queried = {
                    (feature, direction): n for feature, direction, n in db.execute(
                        f"select feature, direction, count(*) from outcomes {filter_sql} group by feature, direction",
                        (name,) if filter_sql else (),
                    )
                }
                closed.require(all(
                    queried.get((feature, direction), 0) == result["feature_directions"][feature][direction]
                    for feature in features for direction in DIRECTIONS
                ), "Independent role or case direction counts disagree")


def case_reversals(by_case, features):
    result = {}
    for feature in features:
        dominant = {}
        for case, reports in by_case.items():
            directions = reports["feature_directions"][feature]
            margin = directions["higher"] - directions["lower"]
            dominant[case] = "higher" if margin > 0 else "lower" if margin < 0 else "balanced"
        result[feature] = {
            "within_case_net_direction": dominant,
            "both_net_higher_and_net_lower_across_cases": {"higher", "lower"} <= set(dominant.values()),
        }
    return result


def self_test():
    def tile(rank, grade="gradable"):
        return {"gradability": grade, "ordinals": {"feature": rank}}

    test = [
        (tile(4), tile(1), ("higher", None)),
        (tile(0), tile(4), ("lower", None)),
        (tile(2, "limited"), tile(2), ("tie", None)),
        (tile(None), tile(0), ("unknown", "target_uncertain")),
        (tile(0), tile(None), ("unknown", "comparator_uncertain")),
        (tile(None), tile(None), ("unknown", "both_uncertain")),
        (tile(4, "ungradable"), tile(2), ("unknown", "target_ungradable")),
        (tile(4), tile(2, "ungradable"), ("unknown", "comparator_ungradable")),
        (tile(4, "ungradable"), tile(2, "ungradable"), ("unknown", "both_ungradable")),
    ]
    for a, b, expected in test:
        closed.require(direction(a, b, "feature") == expected, "Frozen ordinal direction fixture failed")


def run(args):
    closed.owner(args.closure, directory=True)
    receipt = json.loads(closed.pinned(
        args.closure / "blinded-closure-receipt.private.json", args.closure_sha256,
    ))
    closed.require(
        receipt["experiment"] == "E430" and receipt["stage"] == "alias_only_reader_closure"
        and receipt["protocol_sha256"] == closed.LOCK_SHA and receipt["blind_lock_sha256"] == closed.BLIND_SHA
        and receipt["reader_return_sha256_in_exact_supplied_order"] == list(closed.READER_SHA)
        and receipt["pair_routing_or_model_output_opened"] is False,
        "Readout requires the explicitly pinned role-blind closure",
    )
    index = json.loads(closed.pinned(args.closure / "forms-index.private.json",
                                    receipt["blinded_artifact_sha256"]["forms-index.private.json"]))
    original_forms = [
        json.loads(closed.pinned(args.closure / info["relative_original_form"], info["sha256"]))
        for info in index.values()
    ]
    matrix = json.loads(closed.pinned(args.closure / "ordinal-matrix.private.json",
                                     receipt["blinded_artifact_sha256"]["ordinal-matrix.private.json"]))
    prepared = json.loads(closed.pinned(args.preparation, PREPARATION_SHA, private=False))
    closed.require(prepared["owner_only_blind_lock_sha256"] == closed.BLIND_SHA
                   and prepared["protocol_sha256"] == closed.LOCK_SHA,
                   "Original preparation does not bind the closed blinded scope")
    route = json.loads(closed.pinned(args.route, prepared["owner_only_private_route_sha256"]))
    closed.require(
        route["experiment"] == "E430" and route["protocol_sha256"] == closed.LOCK_SHA
        and route["original_e429_primary_routes_sha256"] == E429_PRIMARY_SHA
        and route["verified_e420_native_handoff_sha256"] == E420_HANDOFF_SHA,
        "The verified E430 alias map does not bind the exact E429 primary phase-zero route",
    )
    e429_lock = json.loads(closed.pinned(args.e429_lock, E429_LOCK_SHA, private=False))
    closed.require(
        e429_lock["experiment"] == "E429"
        and e429_lock["phase_and_strata"]["primary_phase_um_added_to_both_axes"] == 0,
        "Expected the original primary phase-zero policy",
    )
    original = json.loads(closed.pinned(args.e429_primary_route, E429_PRIMARY_SHA))
    pairs = per_pair(matrix, route, original)
    original_evidence = json.loads(closed.pinned(args.e429, E429_SHA, private=False))
    attach_evidence(pairs, original_evidence)
    features = matrix["feature_order"]
    roles = sorted({row["field_role"] for row in pairs})
    cases = sorted({row["anonymous_case"] for row in pairs})
    overall = aggregate(pairs, features)
    by_role = {r: aggregate([row for row in pairs if row["field_role"] == r], features) for r in roles}
    by_case = {a: aggregate([row for row in pairs if row["anonymous_case"] == a], features) for a in cases}
    verify_independent(original_forms, pairs, features, overall, by_role, by_case)
    closed.owner(args.destination.parent, directory=True)
    args.destination.mkdir(mode=0o700)
    pair_sha = closed.write(args.destination / "paired-prevalence.private.json", closed.encode(pairs))
    closed.write(args.output, closed.encode({
        "experiment": "E430", "stage": "paired_ordinal_prevalence_readout",
        "pre_reveal_closure_sha256": args.closure_sha256, "owner_only_pair_readout_sha256": pair_sha,
        "worker_sha256": closed.digest(Path(__file__).read_bytes()),
        "overall": overall, "by_fixed_role": by_role, "by_anonymous_case": by_case,
        "across_case_direction_reversals": case_reversals(by_case, features),
        "original_d_and_gradability_overlap": evidence_by_grade_and_call(pairs, features),
        "historical_signed_evidence_used_for_provenance_only": True,
        "raw_images_live_learned_outputs_or_test_data_opened": False,
        "independent_original_ordinal_and_count_check_passed": True,
    }))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_subparsers(dest="action", required=True)
    group.add_parser("self-test", help="Run synthetic directions only")
    reveal = group.add_parser("authorized-readout", help="Join the real map after confirming the blinded closure")
    for arg in ("closure", "route", "preparation", "e429_primary_route", "e429", "e429_lock", "destination", "output"):
        reveal.add_argument("--" + arg.replace("_", "-"), type=Path, required=True)
    reveal.add_argument("--closure-sha256", required=True)
    args = parser.parse_args()
    self_test()
    if args.action == "self-test":
        print("E430 paired ordinal directions and unknown rules passed synthetic fixtures")
    else:
        run(args)


if __name__ == "__main__":
    main()
