"""Join only sealed E469 H&E, repeated E470 scores and neutral E471 measurements."""

import argparse
import os
from collections import Counter
from fractions import Fraction
from pathlib import Path

from scripts.ml import audit_e469_crossed_visibility as he
from scripts.ml import score_e470_outcome_neutral_visibility as score


ROOT = Path("outputs/mask-error-driven-loop-20261205")
PROTOCOL_SHA = "e1c2bd5607f59629af18affc338aa66754e4bfb54e0c333b4534dcd0c112dee3"
FOCUS_SHA = "8694d0be460f74eedb7d27d3675a5498337c71ab5e34bfa686ae6e20df03c68a"
ROI = 896**2
MODELS = ("tilseg", "beetle")
FEATURES = he.crossed.FEATURES
EPITHELIUM, ARTIFACT = FEATURES
seal, parse, require = he.seal, he.parse, he.require


def direction(first, second):
    if first is None or second is None:
        return "unresolved"
    if first == second:
        return "tie"
    return "higher" if second > first else "lower"


def line_state(axes):
    states = set(axes.values())
    if "native_winner_reproduced_in_both_coarse_arms" in states:
        return "reproduced"
    if states == {"evaluable_without_native_winner"}:
        return "no_qualifying_line"
    return "unresolved_support_or_scale"


def role_blind(args):
    seal.pinned(
        ROOT / "e472-fresh-visibility-mask-join-protocol.md",
        PROTOCOL_SHA,
        private=False,
    )
    repeat_proof = score.verify_repeats(args.scores_first, args.scores_repeat)
    combined_sha = repeat_proof["byte_identical_neutral_stage_receipt_sha256"]["join"]
    require(
        combined_sha == args.model_join_sha
        and repeat_proof["verified_file_pairs"] == 35
        and repeat_proof["member_count"] == 16,
        "Two exact model archives or the independently confirmed digest changed",
    )
    combined = parse(
        seal.pinned(
            args.scores_first / "join" / "neutral-joined.private.json", combined_sha
        )
    )
    require(
        combined["experiment"] == "E470" and combined["custody_unopened"] is True,
        "Model input is no longer neutral",
    )
    all_focus = [
        seal.pinned(item, FOCUS_SHA) for item in (args.focus_first, args.focus_repeat)
    ]
    require(all_focus[0] == all_focus[1], "Two neutral focus measurements differ")
    focused = parse(all_focus[0])
    require(
        focused["experiment"] == "E471"
        and focused["source_scope_sha256"] == score.RESTORATION_SHA,
        "Original neutral focus source changed",
    )
    focus_by_field = {row["frame_id"]: row for row in focused["members"]}
    require(
        len(focus_by_field) == len(focused["members"]) == 16,
        "Original focus field coverage differs",
    )
    return combined, focus_by_field


def roles(args, combined, focus):
    packet, prep = he.inventory(args.packets, args.preparation_sha)
    closed = he.check_close(args, packet, prep)
    routing, original = he.bind_sources(args, prep)
    groups = he.bind_nominations(args, original)
    reader_calls = he.join_crossed(routing, original, packet, closed)
    route = parse(seal.pinned(args.model_custody, args.model_custody_sha))
    require(
        route["experiment"] == "E470"
        and route["neutral_manifest_sha256"] == combined["neutral_manifest_sha256"]
        and route["nominal_source_scope_sha256"] == score.SCOPE_SHA,
        "The model owner route no longer binds the original neutral scope",
    )
    members = combined["members"]
    aliases = route["neutral_source_to_original_slots"]
    require(
        set(aliases) == set(members) and set(focus) == set(original),
        "Readout footprints differ",
    )
    arranged = {}
    for alias, linkage in aliases.items():
        key = linkage["frame_id"]
        require(
            key not in arranged
            and all(
                linkage[name] == original[key][name]
                for name in ("source_slot", "field_slot", "native_rgb_sha256")
            ),
            "The original native footprint linkage changed",
        )
        arranged[key] = members[alias]
    return groups, reader_calls, arranged


def epi_fractions(member):
    def value(key, provider):
        x = member[key][provider]
        result = None if x is None else Fraction(x)
        require(result is None or 0 <= result <= 1, "Invalid stored epithelial output")
        return result

    return {
        model: {
            "soft": value("exact_epithelial_probability_or_null", model),
            "hard": value("exact_leading_epithelial_fraction_or_null", model),
        }
        for model in MODELS
    }


def focus_and_read(key, calls, focus, member, order):
    grades = {name: rows[key]["gradability"] for name, rows in calls.items()}
    each_flag = [grade != "gradable" for grade in grades.values()]
    consensus = (
        "both_limited"
        if all(each_flag)
        else "both_gradable"
        if not any(each_flag)
        else "reader_discordant"
    )
    ordinals = {
        name: {f: rows[key]["ordinals"][f] for f in FEATURES}
        for name, rows in calls.items()
    }
    for name in calls:
        if grades[name] == "ungradable":
            require(
                all(v is None for v in ordinals[name].values()),
                "Ungradable feature cannot have an ordinal",
            )
    reported = epi_fractions(member)
    area = member["scored_shared_native_area_px2"]
    require(
        member["nominal_native_area_px2"] == ROI
        and area + member["excluded_tilseg_blank_native_area_px2"] == ROI
        and all(
            (v is None) == (area == 0)
            for by_score in reported.values()
            for v in by_score.values()
        ),
        "Common measured and unavailable areas do not reconcile",
    )
    field = {
        "field": order,
        "gradability": grades,
        "consensus_gradability": consensus,
        "reader_prevalence_ordinals": ordinals,
        "focus_line": line_state(focus[key]["states"]),
        "axis_states": focus[key]["states"],
        "common_tissue_fraction_for_focus": focus[key]["common_tissue_fraction"],
        "model_nominal_area_px2": ROI,
        "model_scored_common_area_px2": area,
        "epithelial": reported,
    }
    return field


def case(fields):
    first, second = fields
    scores = {
        model: {
            k: (
                direction(
                    first["epithelial"][model][k], second["epithelial"][model][k]
                ),
                None
                if any(row["epithelial"][model][k] is None for row in fields)
                else (first["epithelial"][model][k] + second["epithelial"][model][k])
                / 2,
            )
            for k in ("soft", "hard")
        }
        for model in MODELS
    }
    return {
        "fields": fields,
        "reader_flag": {
            reader: any(row["gradability"][reader] != "gradable" for row in fields)
            for reader in first["gradability"]
        },
        "reader_cohesive_field_2_minus_1": {
            reader: direction(
                first["reader_prevalence_ordinals"][reader][EPITHELIUM],
                second["reader_prevalence_ordinals"][reader][EPITHELIUM],
            )
            for reader in first["gradability"]
        },
        "model_field_2_minus_1": {
            model: {key: pair[0] for key, pair in values.items()}
            for model, values in scores.items()
        },
        "model_two_field_means": {
            model: {key: pair[1] for key, pair in values.items()}
            for model, values in scores.items()
        },
    }


def measure(groups, calls, scores, focus):
    pairs = []
    for name, m in sorted(groups.items()):
        by_outcome = {
            role: case(
                [
                    focus_and_read(key, calls, focus, scores[key], i)
                    for i, key in enumerate(m[role], 1)
                ]
            )
            for role in ("miss", "correct")
        }
        a, b = [
            by_outcome[role]["model_two_field_means"] for role in ("miss", "correct")
        ]
        contrast = {
            model: {
                k: None
                if a[model][k] is None or b[model][k] is None
                else a[model][k] - b[model][k]
                for k in ("soft", "hard")
            }
            for model in MODELS
        }
        pairs.append(
            {
                "pair": name,
                "recorded_side": m["recorded_side"],
                "case_by_role": by_outcome,
                "two_field_epithelial_mean_miss_minus_correct": contrast,
            }
        )
    fields = [
        row
        for pair in pairs
        for slide in pair["case_by_role"].values()
        for row in slide["fields"]
    ]
    tally = {
        grade: dict(
            Counter(
                row["focus_line"]
                for row in fields
                if row["consensus_gradability"] == grade
            )
        )
        for grade in ("both_limited", "both_gradable", "reader_discordant")
    }
    require(
        len(fields) == 16 and sum(sum(row.values()) for row in tally.values()) == 16,
        "Original panel denominator does not close",
    )
    return {
        "pairs": pairs,
        "field_gradability_by_line_count": tally,
        "total_compared_fields": len(fields),
    }


def serial(value):
    if isinstance(value, Fraction):
        return {"exact": str(value), "value": float(value)}
    if isinstance(value, dict):
        return {key: serial(child) for key, child in value.items()}
    if isinstance(value, list):
        return [serial(child) for child in value]
    return value


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "packets",
        "closed",
        "native",
        "scope",
        "e465-route",
        "nomination",
        "e467-geometry",
        "scores-first",
        "scores-repeat",
        "model-custody",
        "focus-first",
        "focus-repeat",
        "out",
    ):
        p.add_argument(f"--{flag}", type=Path, required=True)
    for flag in (
        "preparation-sha",
        "closure-sha",
        "model-join-sha",
        "model-custody-sha",
    ):
        p.add_argument(f"--{flag}", required=True)
    args = p.parse_args()
    seal.owner(args.out.parent, directory=True)
    combined, focus = role_blind(args)
    groups, calls, scores = roles(args, combined, focus)
    result = {
        "experiment": "E472",
        "protocol_sha256": PROTOCOL_SHA,
        "model_join_sha256": args.model_join_sha,
        "reader_closure_sha256": args.closure_sha,
        "neutral_focus_sha256": FOCUS_SHA,
        **measure(groups, calls, scores, focus),
    }
    seal.write(args.out, seal.encode(serial(result)))


if __name__ == "__main__":
    main()
