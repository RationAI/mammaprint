"""Reduce sealed E453 H&E ordinals after a separate reveal of exact pair routing."""

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

from scripts.ml import close_e430_blinded_cm5_tile_review as seal
from scripts.ml import close_e453_blinded_negative_review as closed
from scripts.ml import prepare_e453_blinded_negative_review as named


ROOT = Path(__file__).resolve().parents[2] / "outputs/mask-error-driven-loop-20261205"
PREP_WORKER_SHA = "a8e2efd198a1e47d885a626a497374cdeef7243d6e148132f07433ba25c5cf28"
CLOSE_WORKER_SHA = "4e367291a111d25e33ddd1a31b58635d00dd9f3f7584d72f7f7db9f63e452d53"
PROTOCOL_SHA = "d2b0f0fb8f49eeb1b5743056495f559f10a905bf331678cd123bcbee2501f333"
SET_NAMES = {"E339": "first", "E344": "reserve"}
CALLS = {"miss": "miss", "control": "correct"}
DIRECTIONS = ("higher", "lower", "tie", "unknown")
PRIMARY = "low_epithelial_target"
AUXILIARY = "high_epithelial_comparator"
FEATURES = named.FEATURES
require = seal.require


def digest(text):
    return isinstance(text, str) and re.fullmatch(r"[a-f0-9]{64}", text) is not None


def checked_json(path, expected, *, private=True):
    require(digest(expected), "Expected a complete sealed SHA-256")
    return json.loads(seal.pinned(path, expected, private=private))


def text_present(value):
    return isinstance(value, str) and bool(value.strip())


def alias(value, kind):
    return (
        isinstance(value, str)
        and re.fullmatch(kind + r"[A-F0-9]{10}", value) is not None
    )


def direction(target, comparator, feature):
    grades = (target["gradability"], comparator["gradability"])
    ungradable = tuple(value == "ungradable" for value in grades)
    if any(ungradable):
        who = "both" if all(ungradable) else "target" if ungradable[0] else "comparator"
        return "unknown", f"{who}_ungradable"
    left, right = (row["ordinals"].get(feature) for row in (target, comparator))
    if left is None or right is None:
        who = (
            "both"
            if left is right is None
            else "target"
            if left is None
            else "comparator"
        )
        return "unknown", f"{who}_uncertain"
    return ("higher" if left > right else "lower" if left < right else "tie"), None


def verify_closed_rows(closure, blind_doc, private_root):
    """Recode all four sealed alias-only forms and verify exact closure before adding roles."""
    require(
        set(closure)
        == {"blind_packet_seal_sha256", "reader_form_sha256", "matrix_sha256"}
        and closure["blind_packet_seal_sha256"] == closed.BLIND_SHA
        and tuple(blind_doc["feature_names"]) == FEATURES
        and tuple(blind_doc["allowed_gradability"]) == named.GRADES
        and blind_doc["prevalence_codes"] == named.PREVALENCE,
        "Neutral review schema or role-blind closure changed",
    )
    packets = blind_doc["packets"]
    form_hashes = closure["reader_form_sha256"]
    forms_dir = private_root / "forms"
    seal.owner(forms_dir, directory=True)
    require(
        len(packets) == len(form_hashes) == 4
        and packets.keys() == form_hashes.keys()
        and all(alias(packet, "R") for packet in packets)
        and sorted(len(item["members_in_review_order"]) for item in packets.values())
        == [2, 2, 2, 4]
        and {p.name for p in forms_dir.iterdir()}
        == {packet + ".json" for packet in packets},
        "Expected exactly four sealed forms and their original packet inventory",
    )
    forms = {
        packet: checked_json(forms_dir / (packet + ".json"), form_hashes[packet])
        for packet in sorted(packets)
    }
    matrix = checked_json(
        private_root / "matrix.private.json", closure["matrix_sha256"]
    )
    recoded, ordinal_sources = [], {}
    prevalence_order = tuple(code for code in named.PREVALENCE if code != "uncertain")
    require(
        tuple(closed.RANK) == prevalence_order,
        "Closure and readout ordinal scales differ",
    )
    for packet, form in forms.items():
        neutral = packets[packet]
        names = neutral["members_in_review_order"]
        require(
            form["packet_alias"] == packet
            and tuple(form["allowed_gradability"]) == named.GRADES
            and form["prevalence_codes"] == named.PREVALENCE
            and [row["member_alias"] for row in form["members"]] == names
            and all(alias(member, "M") for member in names)
            and text_present(form["slide_synthesis"])
            and text_present(form["primary_uncertainty"])
            and sum(member in form["slide_synthesis"] for member in names) >= 2,
            "Sealed original form no longer matches the original anonymous packet",
        )
        available_view_aliases = {Path(png).stem for png in neutral["pngs"]}
        for row in form["members"]:
            member, grade, evidence = (
                row["member_alias"],
                row["gradability"],
                row["evidence"],
            )
            require(
                member not in ordinal_sources
                and grade in named.GRADES
                and set(evidence) == set(FEATURES)
                and text_present(row["uncertainty_note"]),
                "Sealed morphology member has incomplete or duplicate evidence",
            )
            ranks = {}
            for feature, evidence_row in evidence.items():
                call = evidence_row["prevalence"]
                require(
                    call in named.PREVALENCE
                    and (grade != "ungradable" or call == "uncertain")
                    and evidence_row["view_alias"] in available_view_aliases
                    and all(
                        text_present(evidence_row[key])
                        for key in ("approximate_location", "observation")
                    ),
                    "Sealed feature call lacks its original prevalence and localized evidence",
                )
                ranks[feature] = (
                    None if call == "uncertain" else prevalence_order.index(call)
                )
            recoded.append({"packet_alias": packet, **row, "ordinals": ranks})
            ordinal_sources[member] = (
                grade,
                {feature: evidence[feature]["prevalence"] for feature in FEATURES},
            )
    require(
        len(recoded) == len(ordinal_sources) == 10 and recoded == matrix,
        "Independent sealed-form recoding differs from the original full ordinal matrix",
    )
    return {row["member_alias"]: row for row in matrix}, ordinal_sources


def bound_pair_rows(route, scope, packets, matrix):
    require(
        route["scope_sha256"] == named.SCOPE_SHA
        and route["restoration_receipt_sha256"] == named.RESTORATION_SHA
        and scope["experiment"] == "E448"
        and len(scope["pairs_owner_only"]) == 5,
        "Sealed routing no longer identifies the exact registered E448 pair scope",
    )
    expected = {p["pair_id"]: p for p in scope["pairs_owner_only"]}
    assignments = route["routes_by_packet_alias"]
    require(
        len(expected) == 5 and assignments.keys() == packets.keys(),
        "Routing does not cover the original four packets",
    )
    seen, groups, used_sources = set(), defaultdict(dict), set()
    slot_keys = set()
    for packet, visits in sorted(assignments.items()):
        scope_packet = packets[packet]
        declared = [row["member_alias"] for row in visits]
        require(
            declared == scope_packet["members_in_review_order"],
            "Sealed case assignment changed blinded member order",
        )
        sources = {visit["source_locator_owner_only"] for visit in visits}
        slots = {(visit["case_pair"], visit["outcome_role"]) for visit in visits}
        require(
            len(sources) == len(slots) == 1
            and not (sources & used_sources)
            and not (slots & slot_keys),
            "Packets no longer represent four distinct originally matched slides",
        )
        used_sources.update(sources)
        slot_keys.update(slots)
        known_view_pngs = set(scope_packet["pngs"])
        routed_view_pngs = set()
        for visit in visits:
            member = visit["member_alias"]
            row = matrix[member]
            pair_id, role = visit["pair_id"], visit["pair_role"]
            pair = expected[pair_id]
            exact = pair["members"][role]
            source = pair["source"]["source_locator_owner_only"]
            view_names = set(visit["views"].values())
            view_pngs = {value + ".png" for value in view_names}
            require(
                row["packet_alias"] == packet
                and member not in seen
                and role not in groups[pair_id]
                and visit["source_locator_owner_only"] == source
                and all(
                    visit[key] == pair[key]
                    for key in ("case_pair", "outcome_role", "field_role", "primary")
                )
                and visit["native_xyxy"] == exact["native_xyxy"]
                and visit["footprint_native_xyxy"] == exact["central_native_xyxy"]
                and visit["rgb_filename"] == exact["id"] + ".rgb.npy"
                and digest(visit["rgb_sha256"])
                and set(visit["views"]) == {"context", "footprint", "inset"}
                and len(view_names) == 3
                and all(alias(view, "V") for view in view_names)
                and view_pngs <= known_view_pngs
                and not (view_pngs & routed_view_pngs)
                and all(
                    feature["view_alias"] in view_names
                    for feature in row["evidence"].values()
                ),
                "Sealed ordinal alias or original registered pair mapping changed",
            )
            seen.add(member)
            routed_view_pngs.update(view_pngs)
            groups[pair_id][role] = (visit, row)
        require(
            routed_view_pngs == known_view_pngs,
            "Original neutral views are not in exact bijection with custody",
        )
    require(
        set(groups) == set(expected)
        and seen == set(matrix)
        and len(seen) == 10
        and slot_keys == {(set_name, call) for set_name in SET_NAMES for call in CALLS}
        and all(set(members) == set(named.MEMBERS) for members in groups.values()),
        "Expected ten members, five distinct pairs and four original matched outcomes",
    )
    return expected, groups


def independent_compare(target_alias, comparator_alias, raw_calls, feature):
    target, comparator = raw_calls[target_alias], raw_calls[comparator_alias]
    left, right = target[1][feature], comparator[1][feature]
    if "ungradable" in (target[0], comparator[0]) or "uncertain" in (left, right):
        return "unknown"
    a, b = closed.RANK[left], closed.RANK[right]
    comparison = int(a > b) - int(a < b)
    return {-1: "lower", 0: "tie", 1: "higher"}[comparison]


def reduce_pairs(expected, groups, raw_calls):
    private, primary, auxiliary = [], [], []
    for pair_id, members in sorted(groups.items()):
        pair = expected[pair_id]
        (target_route, target), (comparator_route, comparator) = (
            members[role] for role in named.MEMBERS
        )
        features = {}
        for feature in FEATURES:
            sign, reason = direction(target, comparator, feature)
            independently = independent_compare(
                target["member_alias"], comparator["member_alias"], raw_calls, feature
            )
            require(
                sign == independently,
                "Sealed form and matrix direction reductions disagree",
            )
            features[feature] = {
                "direction": sign,
                "unknown_reason": reason,
                "target_ordinal": target["ordinals"].get(feature),
                "comparator_ordinal": comparator["ordinals"].get(feature),
            }
        public_row = {
            "matched_set": SET_NAMES[pair["case_pair"]],
            "historical_call": CALLS[pair["outcome_role"]],
            "member_gradability": {
                "target": target["gradability"],
                "comparator": comparator["gradability"],
            },
            "directions": {
                feature: item["direction"] for feature, item in features.items()
            },
            "unknown_features": sum(
                item["direction"] == "unknown" for item in features.values()
            ),
        }
        private.append(
            {
                "pair_id": pair_id,
                "primary": pair["primary"],
                "public_comparison": public_row,
                "member_routing_owner_only": {
                    "target": target_route,
                    "comparator": comparator_route,
                },
                "features": features,
            }
        )
        if pair["primary"]:
            require(pair["field_role"] == PRIMARY, "Unexpected primary field role")
            primary.append(public_row)
        else:
            require(
                pair["field_role"] == AUXILIARY
                and pair["case_pair"] == "E344"
                and pair["outcome_role"] == "miss",
                "Unexpected auxiliary pair role",
            )
            auxiliary.append(public_row)
    require(
        len(primary) == 4
        and len(auxiliary) == 1
        and {(r["matched_set"], r["historical_call"]) for r in primary}
        == {(key, call) for key in SET_NAMES.values() for call in CALLS.values()},
        "Primary matched-set balance changed",
    )
    primary.sort(key=lambda row: (row["matched_set"], row["historical_call"] != "miss"))
    counts = {}
    for feature in FEATURES:
        tally = Counter(row["directions"][feature] for row in primary)
        counts[feature] = {sign: tally[sign] for sign in DIRECTIONS}
    require(
        all(sum(row.values()) == 4 for row in counts.values()),
        "Wrong primary count denominator",
    )
    return {
        "primary_pairs": primary,
        "primary_counts_by_feature": counts,
        "auxiliary_pair_separate": auxiliary[0],
        "primary_pair_feature_comparisons": len(primary) * len(FEATURES),
        "auxiliary_pair_feature_comparisons": len(FEATURES),
    }, private


def run(args):
    for path, digest_value in (
        (Path(named.__file__), PREP_WORKER_SHA),
        (Path(closed.__file__), CLOSE_WORKER_SHA),
        (ROOT / "e453-blinded-negative-he-review-protocol.md", PROTOCOL_SHA),
    ):
        seal.pinned(path, digest_value, private=False)
    seal.owner(args.closure, directory=True)
    release = checked_json(args.closure / "closure.private.json", args.closure_sha256)
    blinded = checked_json(args.blind_seal, closed.BLIND_SHA)
    matrix, raw_calls = verify_closed_rows(release, blinded, args.closure)
    # The role custody and source plan are first opened after all four sealed forms verify.
    prep = checked_json(args.preparation, args.preparation_sha256, private=False)
    require(
        prep["experiment"] == "E453"
        and prep["status"] == "verified_four_blind_reader_packets"
        and prep["packets"] == 4
        and prep["members"] == 10
        and prep["rgb_views"] == 30
        and prep["scope_sha256"] == named.SCOPE_SHA
        and prep["restoration_receipt_sha256"] == named.RESTORATION_SHA
        and prep["worker_sha256"] == PREP_WORKER_SHA
        and prep["blind_packet_seal_sha256"] == closed.BLIND_SHA
        and prep["role_routing_sha256"] == args.route_sha256,
        "Public preparation receipt no longer binds the original sealed review custody",
    )
    route = checked_json(args.route, args.route_sha256)
    scope = checked_json(args.scope, named.SCOPE_SHA)
    expected, groups = bound_pair_rows(route, scope, blinded["packets"], matrix)
    result, owner = reduce_pairs(expected, groups, raw_calls)
    provenance = {
        "pre_reveal_closure_sha256": args.closure_sha256,
        "blind_packet_seal_sha256": closed.BLIND_SHA,
        "frozen_e453_protocol_sha256": PROTOCOL_SHA,
        "original_verified_e448_scope_sha256": named.SCOPE_SHA,
        "original_verified_e448_restoration_sha256": named.RESTORATION_SHA,
        "worker_sha256": seal.digest(Path(__file__).read_bytes()),
    }
    seal.owner(args.owner_output.parent, directory=True)
    owner_sha = seal.write(
        args.owner_output,
        seal.encode({"experiment": "E453", **provenance, "pairs_owner_only": owner}),
    )
    seal.write(
        args.public_output,
        seal.encode(
            {
                "experiment": "E453",
                "stage": "paired_ordinal_he_only_readout",
                **provenance,
                **result,
                "owner_paired_reduction_sha256": owner_sha,
                "sealed_original_forms_recode_matches_matrix": True,
                "independent_form_and_matrix_directions_match": True,
                "project_rgb_or_model_scores_opened": False,
            }
        ),
    )


def verify_fixture():
    def member(rank, grade="gradable", known=True):
        return {"gradability": grade, "ordinals": {"feature": rank} if known else {}}

    cases = (
        (member(4), member(1), ("higher", None)),
        (member(0), member(4), ("lower", None)),
        (member(2, "limited"), member(2), ("tie", None)),
        (member(None), member(2), ("unknown", "target_uncertain")),
        (member(2), member(4, known=False), ("unknown", "comparator_uncertain")),
        (member(None), member(None), ("unknown", "both_uncertain")),
        (member(2, "ungradable"), member(1), ("unknown", "target_ungradable")),
        (member(1), member(2, "ungradable"), ("unknown", "comparator_ungradable")),
        (
            member(2, "ungradable"),
            member(2, "ungradable"),
            ("unknown", "both_ungradable"),
        ),
    )
    for target, comparator, expected in cases:
        require(
            direction(target, comparator, "feature") == expected,
            "Synthetic E453 direction or uncertainty check failed",
        )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser(
        "self-test",
        help="Test synthetic ranks and uncertainty; opens no sealed artifacts",
    )
    readout = stages.add_parser(
        "authorized-readout",
        help="Use separately released private closure and exact role custody",
    )
    for name in (
        "closure",
        "blind-seal",
        "preparation",
        "route",
        "scope",
        "owner-output",
        "public-output",
    ):
        readout.add_argument(f"--{name}", type=Path, required=True)
    for name in ("closure-sha256", "preparation-sha256", "route-sha256"):
        readout.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    try:
        verify_fixture()
        if args.stage == "self-test":
            print("E453 synthetic ordinal direction and uncertainty checks passed")
        else:
            run(args)
            print("E453 paired ordinal readout verified")
    except (OSError, KeyError, TypeError, ValueError):
        raise SystemExit(
            "E453 stopped at a sealed input, routing, or reduction check."
        ) from None


if __name__ == "__main__":
    main()
