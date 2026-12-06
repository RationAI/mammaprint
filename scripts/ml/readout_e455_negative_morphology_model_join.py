"""Release fixed E452 role comparisons only after the externally verified E453 seal."""

import argparse
import hashlib
import json
import os
from collections import Counter
from fractions import Fraction
from pathlib import Path

from scripts.ml import acquire_e420_project_native_he as custody


REPORT = Path("outputs/mask-error-driven-loop-20261205")
AUTH = "exact-E455-after-four-sealed-E453-readers"
E453_PREP = "0e7136dcf13a5b18bd3f4d793647735ee7011408d30b8dd447059110b5687bb9"
E448_SCOPE = "75341a496e1a53f5deea00dc3496cefa08ece6241b86e98b76aaae956214cb80"
E448_RECEIPT = "c944c31205c5e6985d2306a776313a7dfbaefa82d48e3535ea4b0a4293d7bfc0"
E445_RESULT = "86d6323e687ce311aa0abca18d6d012ffa086d6ac458998d56114ba64c5657a7"
E455_PLAN = "36d151cb9a84526fb2daf5da5036071282bedfc546b4cdfead42d11c1b3ca47c"
MODELS = ("tilseg", "beetle")
ROLES = ("target", "comparator")
PRIMARY_FEATURE = "cohesive_epithelial_appearing_groups"
require = custody.require


def hashed(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path, digest, *, private=True):
    if private:
        raw = custody.read_private(path, digest, limit=500_000)
    else:
        require(
            not path.is_symlink() and hashed(path) == digest,
            "Pinned public scope changed",
        )
        raw = path.read_bytes()
    return json.loads(raw)


def write(path, data):
    raw = custody.encoded(data)
    custody.write_private(path, raw)
    return custody.digest(raw)


def direction(delta):
    if delta is None:
        return "unknown"
    if delta < 0:
        return "lower"
    if delta > 0:
        return "higher"
    return "tie"


def exact_pair(target, comparator):
    out = {}
    for metric, field in (
        ("soft", "exact_shared_grouped_epithelial_probability_or_null"),
        ("hard", "exact_shared_leading_epithelial_area_fraction_or_null"),
    ):
        for model in MODELS:
            for endpoint in (target, comparator):
                check = endpoint[field][model]
                require(
                    (check is None) == (endpoint["scored_shared_native_area_px2"] == 0),
                    "Exact current common-area availability disagrees with raw statistic",
                )
            a, b = (r[field][model] for r in (target, comparator))
            shift = (
                Fraction(a) - Fraction(b) if a is not None and b is not None else None
            )
            out[f"{model}_{metric}"] = {
                "target_minus_comparator_exact_fraction": str(shift)
                if shift is not None
                else None,
                "target_minus_comparator": float(shift) if shift is not None else None,
                "direction": direction(shift),
            }
    return out


def h_e_pair(target, comparator):
    require(
        set(target["ordinals"]) == set(comparator["ordinals"]),
        "Reader feature list differs within original pair",
    )
    result = {}
    for feature in target["ordinals"]:
        a, b = [r["ordinals"][feature] for r in (target, comparator)]
        require(
            all(v is None or v in range(5) for v in (a, b)),
            "Unknown appearance ordinal code",
        )
        grade = any(r["gradability"] == "ungradable" for r in (target, comparator))
        unknown = grade or a is None or b is None
        result[feature] = {
            "target_ordinal": a,
            "comparator_ordinal": b,
            "direction": direction(None if unknown else a - b),
            "unknown_reason": "ungradable_or_reader_uncertain" if unknown else None,
        }
    require(PRIMARY_FEATURE in result, "Primary frozen appearance missing")
    return result


def describe_coverage(value):
    keys = (
        "nominal_native_area_px2",
        "scored_shared_native_area_px2",
        "excluded_tilseg_blank_native_area_px2",
        "verified_beetle_missing_native_area_px2",
    )
    fields = {k: value[k] for k in keys}
    require(
        fields[keys[0]] == 896**2
        and sum(fields[k] for k in keys[1:]) == fields[keys[0]],
        "The original exact shared and excluded footprint areas do not close",
    )
    return fields


def agree(p, q):
    if "unknown" in (p, q):
        return "unknown"
    return "agree" if p == q else "different"


def panel_summary(rows):
    counts = Counter(
        r["h_e_prevalence_directions"][PRIMARY_FEATURE]["direction"] for r in rows
    )
    out = {
        "pairs": len(rows),
        "primary_reader_direction_counts": dict(sorted(counts.items())),
        "direction_counts": {},
        "agreement": {},
    }
    for model_key in ("tilseg_soft", "tilseg_hard", "beetle_soft", "beetle_hard"):
        votes = Counter(row["model_contrasts"][model_key]["direction"] for row in rows)
        matches = Counter(
            agree(
                r["h_e_prevalence_directions"][PRIMARY_FEATURE]["direction"],
                r["model_contrasts"][model_key]["direction"],
            )
            for r in rows
        )
        out["direction_counts"][model_key] = dict(sorted(votes.items()))
        out["agreement"][model_key + "_vs_h_e"] = dict(sorted(matches.items()))
    for endpoint in ("soft", "hard"):
        agrees = Counter(
            agree(
                r["model_contrasts"]["tilseg_" + endpoint]["direction"],
                r["model_contrasts"]["beetle_" + endpoint]["direction"],
            )
            for r in rows
        )
        out["agreement"]["beetle_vs_tilseg_" + endpoint] = dict(sorted(agrees.items()))
    return out


def sealed_first(args):
    verify = read(
        REPORT / "e453-blinded-negative-he-review-preparation.json",
        E453_PREP,
        private=False,
    )
    custody.private_directory(args.e453_closure)
    doc = read(args.e453_closure / "closure.private.json", args.e453_closure_sha256)
    require(
        doc["blind_packet_seal_sha256"] == verify["blind_packet_seal_sha256"]
        and len(doc["reader_form_sha256"]) == verify["packets"] == 4
        and verify["members"] == 10
        and verify["restoration_receipt_sha256"] == E448_RECEIPT
        and verify["scope_sha256"] == E448_SCOPE,
        "An exact externally verified four-reader closure is required before role resolution",
    )
    custody.private_directory(args.e453_closure / "forms")
    require(
        {f.name for f in (args.e453_closure / "forms").iterdir()}
        == {a + ".json" for a in doc["reader_form_sha256"]},
        "Exact sealed neutral H&E response file inventory differs",
    )
    for alias, h in doc["reader_form_sha256"].items():
        form = read(args.e453_closure / "forms" / (alias + ".json"), h)
        require(
            form["packet_alias"] == alias, "Sealed original blinded form alias differs"
        )
    matrix = read(args.e453_closure / "matrix.private.json", doc["matrix_sha256"])
    index = {r["member_alias"]: r for r in matrix}
    require(
        len(matrix) == len(index) == 10
        and {r["packet_alias"] for r in matrix} == set(doc["reader_form_sha256"]),
        "Exact neutral matrix does not cover the sealed member inventory",
    )
    return verify, doc, index


def model_second(args):
    parity = read(args.e452_verification, args.e452_verification_sha256)
    require(
        parity["experiment"] == "E452"
        and parity["status"]
        == "two_exact_neutral_raw_model_and_shared_area_replays_verified"
        and parity["source_E448_receipt_sha256"] == E448_RECEIPT
        and parity["anonymous_native_members"] == 10
        and parity["verified_raw_archives"] == 40
        and parity["independent_exact_common_area_and_scores_checked_in_each_pass"]
        and not parity["role_or_paired_aggregate_released"],
        "Both independent neutral raw score and exact-area runs are required",
    )
    expected = parity["matched_two_replay_receipt_sha256"]["join"]
    m1 = read(args.e452_first, expected)
    m2 = read(args.e452_repeat, expected)
    require(
        args.e452_first.resolve() != args.e452_repeat.resolve()
        and m1 == m2
        and m1["neutral_manifest_sha256"] == parity["owner_neutral_manifest_sha256"]
        and m1["tilseg_raw_receipt_sha256"]
        == parity["matched_two_replay_receipt_sha256"]["tilseg"]
        and m1["beetle_raw_receipt_sha256"]
        == parity["matched_two_replay_receipt_sha256"]["beetle"]
        and all(
            r["independent_native_lattice_and_raw_area_crosscheck"]
            for r in m1["neutral_scores_owner_only"].values()
        ),
        "Neutral original model receipts or shared area check differ",
    )
    return parity, m1["neutral_scores_owner_only"]


def normalized_read(row):
    # Preserve the evidence text privately while excluding identifying view aliases.
    return {
        "gradability": row["gradability"],
        "uncertainty_note": row["uncertainty_note"],
        "appearance": {
            k: {
                "prevalence": v["prevalence"],
                "approximate_location": v["approximate_location"],
                "observation": v["observation"],
            }
            for k, v in row["evidence"].items()
        },
    }


def join_after_seals(args, verified, closure, reader, parity, neutral_scores):
    # Neither private role map is opened before both neutral proofs have been verified.
    routed = read(args.e453_route, verified["role_routing_sha256"])
    score_routes = read(args.e452_route, parity["owner_held_role_route_sha256"])
    require(
        routed["scope_sha256"] == E448_SCOPE
        and routed["restoration_receipt_sha256"] == E448_RECEIPT
        and score_routes["original_E448_receipt_sha256"] == E448_RECEIPT
        and score_routes["neutral_manifest_sha256"]
        == parity["owner_neutral_manifest_sha256"]
        and score_routes["role_release_pending_independent_reader_seal"],
        "The two sealed neutral systems do not trace to the same restored E448 inputs",
    )
    views = {
        member["rgb_filename"].removesuffix(".rgb.npy"): member | {"packet": packet}
        for packet, members in routed["routes_by_packet_alias"].items()
        for member in members
    }
    s_routes = {r["original_member_id_private"]: r for r in score_routes["roles"]}
    require(
        set(views) == set(s_routes)
        and len(views) == 10
        and {m["member_alias"] for m in views.values()} == set(reader)
        and {m["neutral_alias"] for m in s_routes.values()} == set(neutral_scores)
        and all(
            reader[v["member_alias"]]["packet_alias"] == v["packet"]
            for v in views.values()
        ),
        "Neutral H&E and score maps do not cover the same original ten members",
    )
    selection = read(
        REPORT / "e445-negative-localized-cm5-pair-feasibility.json",
        E445_RESULT,
        private=False,
    )
    source = {
        (f["case_pair"], f["outcome_role"], f["field_role"]): f
        for f in selection["fields"]
        if f["selected_primary_pair"]
    }
    require(len(source) == 5, "Unexpected historic fixed pair selection roster")
    grouped = {}
    for old, v in views.items():
        score = s_routes[old]
        require(
            score["pair_id_private"] == v["pair_id"]
            and score["member_role_private"] == v["pair_role"]
            and score["panel_private"] == v["case_pair"]
            and score["case_outcome_private"] == v["outcome_role"]
            and score["original_field_role_private"] == v["field_role"]
            and score["primary_private"] == v["primary"],
            "Same restored member maps to different original pair or public stratum",
        )
        grouped.setdefault(v["pair_id"], {})[v["pair_role"]] = (v, score)
    rows = []
    for p, b in sorted(grouped.items()):
        require(set(b) == set(ROLES), "A frozen matched comparison lost a member")
        v0, v1 = [b[role][0] for role in ROLES]
        partition = ("case_pair", "outcome_role", "field_role", "primary")
        require(
            all(v0[k] == v1[k] for k in partition),
            "Pair members inherit different original strata",
        )
        base = source[v0["case_pair"], v0["outcome_role"], v0["field_role"]]
        a, c = [reader[b[role][0]["member_alias"]] for role in ROLES]
        sa, sb = [neutral_scores[b[role][1]["neutral_alias"]] for role in ROLES]
        historical = base["selected_historical_evidence"]
        require(
            math_equivalent(
                historical["target_singleton_toward_recorded_negative"]
                - historical["comparator_singleton_toward_recorded_negative"],
                historical["target_minus_comparator_toward_negative"],
            ),
            "Original negative-side signed selection scalar failed preservation",
        )
        rows.append(
            {
                "original_pair_ordinal": p,
                "original_panel": v0["case_pair"],
                "original_outcome_stratum": v0["outcome_role"],
                "original_field_role": v0["field_role"],
                "primary": v0["primary"],
                "observations": {
                    role: normalized_read(he)
                    for role, he in zip(ROLES, (a, c), strict=True)
                },
                "h_e_prevalence_directions": h_e_pair(a, c),
                "model_contrasts": exact_pair(sa, sb),
                "member_common_area": {
                    role: describe_coverage(m)
                    for role, m in zip(ROLES, (sa, sb), strict=True)
                },
                "original_target_minus_comparator_toward_recorded_negative": historical[
                    "target_minus_comparator_toward_negative"
                ],
            }
        )
    primary = [r for r in rows if r["primary"]]
    auxiliary = [r for r in rows if not r["primary"]]
    require(
        len(primary) == 4
        and len(auxiliary) == 1
        and {r["original_panel"] for r in primary} == {"E339", "E344"}
        and all(
            {r["original_outcome_stratum"] for r in primary if r["original_panel"] == p}
            == {"miss", "control"}
            for p in ("E339", "E344")
        )
        and auxiliary[0]["original_outcome_stratum"] == "miss"
        and auxiliary[0]["original_panel"] == "E344",
        "Primary or auxiliary fixed comparison roster changed",
    )
    return {
        "experiment": "E455",
        "protocol_sha256": E455_PLAN,
        "worker_sha256": hashed(Path(__file__)),
        "verified_pre_role_e453_closure_sha256": args.e453_closure_sha256,
        "verified_pre_role_E452_two_pass_receipt_sha256": args.e452_verification_sha256,
        "exact_four_primary_original_slide_pairs": primary,
        "one_auxiliary_reserve_miss_pair": auxiliary,
        "all_primary": panel_summary(primary),
        "primary_by_original_match_panel": {
            panel: panel_summary(
                [row for row in primary if row["original_panel"] == panel]
            )
            for panel in ("E339", "E344")
        },
        "new_scores_effects_or_outcomes_opened": False,
        "raw_rgb_or_model_arrays_opened": False,
    }


def math_equivalent(a, b):
    return abs(a - b) <= 1e-14


def synthetic():
    a = {
        "scored_shared_native_area_px2": 1,
        "exact_shared_grouped_epithelial_probability_or_null": {
            "tilseg": "1/8",
            "beetle": "1/2",
        },
        "exact_shared_leading_epithelial_area_fraction_or_null": {
            "tilseg": "1/2",
            "beetle": "1/4",
        },
    }
    b = {
        "scored_shared_native_area_px2": 1,
        "exact_shared_grouped_epithelial_probability_or_null": {
            "tilseg": "1/4",
            "beetle": "1/2",
        },
        "exact_shared_leading_epithelial_area_fraction_or_null": {
            "tilseg": "1/2",
            "beetle": "1/2",
        },
    }
    delta = exact_pair(a, b)
    require(
        delta["tilseg_soft"]["target_minus_comparator_exact_fraction"] == "-1/8"
        and delta["beetle_soft"]["direction"] == "tie"
        and delta["beetle_hard"]["direction"] == "lower",
        "Fixture paired exact soft, hard or tie semantics changed",
    )
    old = {"ordinals": {PRIMARY_FEATURE: None}, "gradability": "limited"}
    new = {"ordinals": {PRIMARY_FEATURE: 3}, "gradability": "gradable"}
    unknown = h_e_pair(old, new)[PRIMARY_FEATURE]
    require(
        unknown["direction"] == "unknown"
        and agree(unknown["direction"], delta["tilseg_soft"]["direction"]) == "unknown",
        "Uncertain H&E must remain unknown",
    )
    return {
        "synthetic_exact_paired_soft_and_hard_fractions": True,
        "unknown_not_forced_to_tie": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("prepare")
    run = modes.add_parser("authorized-readout")
    run.add_argument("--authorization", choices=[AUTH], required=True)
    for k in (
        "e453-closure",
        "e453-route",
        "e452-verification",
        "e452-first",
        "e452-repeat",
        "e452-route",
        "out",
    ):
        run.add_argument(f"--{k}", type=Path, required=True)
    for k in ("e453-closure-sha256", "e452-verification-sha256"):
        run.add_argument(f"--{k}", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    fixture = synthetic()
    if args.mode == "prepare":
        print(
            json.dumps(
                {
                    "experiment": "E455",
                    "worker_sha256": hashed(Path(__file__)),
                    "synthetic": fixture,
                    "reader_or_role_bodies_read": False,
                },
                sort_keys=True,
                indent=2,
            )
        )
    else:
        require(
            hashed(REPORT / "e455-negative-morphology-model-join.md") == E455_PLAN,
            "Frozen E455 analysis rules changed",
        )
        custody.private_directory(args.out.parent)
        verified, closure, reader = sealed_first(args)
        parity, scores = model_second(args)
        final = join_after_seals(args, verified, closure, reader, parity, scores)
        print(write(args.out, final))


if __name__ == "__main__":
    main()
