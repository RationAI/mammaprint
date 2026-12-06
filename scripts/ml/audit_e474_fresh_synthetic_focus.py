"""Verify E470 baseline and two fresh-panel blur reductions before role release."""

import argparse
import os
from pathlib import Path

import numpy as np

from scripts.ml import audit_e442_project_beetle_tilseg_shared_area as area
from scripts.ml import audit_e457_negative_support_sensitivity as prior
from scripts.ml import audit_e461_synthetic_focus as support
from scripts.ml import audit_e466_e461_class_transition_decomposition as transitions
from scripts.ml import audit_e469_crossed_visibility as roles
from scripts.ml import score_e474_fresh_synthetic_focus as scoring


MODELS, DOSES, old = scoring.MODELS, tuple(scoring.DOSES), scoring.old
ALL_DOSES = ("baseline", *DOSES)
METRICS = ("soft", "hard")
require, sha_file = scoring.require, scoring.sha_file
E468, E470 = roles.restored, scoring.original
E470_RECEIPT_NAMES = {
    "tilseg": "score-receipt.private.json",
    "beetle": "score-receipt.private.json",
    "join": "neutral-joined.private.json",
}


def original_pins(args):
    verification = prior.beetle.read(
        scoring.REPORT / "e470-neutral-cm5-model-scoring-verification.json",
        scoring.E470_VERIFY_SHA,
    )
    saved = E470.verify_repeats(args.original / "first", args.original / "repeat")
    require(
        saved == verification, "Earlier exact E470 recorded parity did not reproduce"
    )
    pins = saved["byte_identical_neutral_stage_receipt_sha256"]
    roots = {m: args.root / "baseline" / m for m in MODELS}
    old_roots = {m: args.original / "first" / m for m in MODELS}
    receipts = {}
    for model in MODELS:
        file = E470_RECEIPT_NAMES[model]
        receipts[model] = old.private(roots[model] / file, pins[model])
        require(
            receipts[model] == old.private(old_roots[model] / file, pins[model])
            and receipts[model]["neutral_manifest_sha256"] == scoring.SOURCE_SHA,
            "Fresh untouched baseline score receipt differs from E470",
        )
        for item in receipts[model]["slots"].values():
            path = item["file"] if model == "tilseg" else item["raw_file"]
            sha = item["sha256"] if model == "tilseg" else item["raw_file_sha256"]
            scoring.e420.read_private(
                roots[model] / path, sha, digest_only=True, limit=5_000_000
            )
    join = old.private(
        args.original / "first" / "join" / E470_RECEIPT_NAMES["join"], pins["join"]
    )
    require(
        join["neutral_manifest_sha256"] == scoring.SOURCE_SHA
        and join["custody_unopened"] is True
        and all(join[m + "_raw_receipt_sha256"] == pins[m] for m in MODELS),
        "Sealed original E470 common-area calculation changed",
    )
    return roots, receipts, join["members"]


def dose_pins(args, live):
    receipts = {}
    for dose in DOSES:
        stage_roots = {
            tag: args.root / tag / dose / "stage" for tag in ("first", "repeat")
        }
        pin = sha_file(stage_roots["first"] / "stage-receipt.private.json")
        for path in stage_roots.values():
            values, _ = scoring.staged_manifest(live, path, pin, dose)
            for member in values["members"]:
                old.original_rgb(path, member)
        runs = {}
        for model in MODELS:
            a, b = [
                args.root / p / dose / model / "score-receipt.private.json"
                for p in ("first", "repeat")
            ]
            sha = sha_file(a)
            facts = old.private(a, sha)
            require(
                old.private(b, sha) == facts
                and facts["experiment"] == "E474"
                and facts["protocol_sha256"] == scoring.LOCK_SHA
                and facts["worker_sha256"] == sha_file(Path(scoring.__file__))
                and facts["E470_worker_sha256"] == scoring.E470_WORKER_SHA
                and facts["original_E470_neutral_sha256"] == scoring.SOURCE_SHA
                and facts["dose"] == dose
                and facts["model"] == model
                and facts["staging_receipt_sha256"] == pin
                and facts["custody_unopened"] is True,
                "Two independent raw model passes or their exact staging provenance differ",
            )
            runs[model] = sha
        receipts[dose] = {"native_staging_sha256": pin, "score_receipt_sha256": runs}
    return receipts


def endpoint(member, raw):
    geo, _ = E470.exact_cutlines(member, area)
    got, fractions = area.shared(geo, *raw)
    require(
        got["nominal_native_area_px2"] == area.WIDTH**2,
        "Unchanged footprint geometry moved",
    )
    return got, fractions


def baseline_closes(got, values, pinned):
    require(
        all(pinned[key] == result for key, result in got.items())
        and all(
            (None if values[model][i] is None else str(values[model][i]))
            == pinned[field][model]
            for model in MODELS
            for i, field in enumerate(
                (
                    "exact_epithelial_probability_or_null",
                    "exact_leading_epithelial_fraction_or_null",
                )
            )
        ),
        "Fresh untouched common-area baseline differs from the original E470 endpoint",
    )


def member_digest(member, raws, pinned):
    tag = member["alias"]
    geo, literal = E470.exact_cutlines(member, area)
    base, base_scores = endpoint(member, raws["baseline"])
    baseline_closes(base, base_scores, pinned[tag])
    fixed, size, availability = support.measured(raws, geo)
    fixed_status = np.where(fixed, area.AVAIL_SCORE, area.BLANK).astype(np.uint8)
    outcomes = {}
    for label, (_status, tilseg, beetle) in raws.items():
        got, values = area.shared(geo, fixed_status, tilseg, beetle)
        E470.reconcile_literal(literal, fixed_status, tilseg, beetle, got, area)
        old_scored = availability["baseline"]["per_dose_scored_native_area"]
        counts = availability[label]
        require(
            got["scored_shared_native_area_px2"] == size
            and size <= counts["per_dose_scored_native_area"]
            and counts["per_dose_scored_native_area"]
            == old_scored
            - counts["baseline_scored_but_blank_here_native_area"]
            + counts["baseline_blank_but_scored_here_native_area"],
            "Named dose blank membership did not reconcile",
        )
        outcomes[label] = values
    expected = {
        dose: {
            model: dict(zip(METRICS, values, strict=True))
            for model, values in vals.items()
        }
        for dose, vals in outcomes.items()
    }
    if size:
        exact, independent = transitions.checked_weights(
            member, geo, literal, fixed, size
        )
        channels = {
            model: {
                dose: transitions.decomposition(
                    raws["baseline"][index],
                    raws[dose][index],
                    exact[model],
                    independent[model],
                    class_names,
                    epi,
                    expected,
                    model,
                    dose,
                )
                for dose in DOSES
            }
            for model, (class_names, epi, index) in transitions.SHAPES.items()
        }
    else:
        channels = None
    return {
        "nominal_native_area": area.WIDTH**2,
        "invariant_native_area": size,
        "perturbed_invariant_transitions": channels,
        "doses": {
            dose: {
                "tilseg_availability": availability[dose],
                "epithelial": {
                    model: dict(zip(METRICS, map(prior.serial, vals), strict=True))
                    for model, vals in (
                        *outcomes[dose].items(),
                        ("beetle_nominal", support.nominal_beetle(geo, raws[dose][2])),
                    )
                },
            }
            for dose in ALL_DOSES
        },
    }


def neutral_pass(args, original, manifest, stage_proof, tag):
    roots, receipts, earlier = original
    sets = {"baseline": (roots, receipts)}
    for dose, proof in stage_proof.items():
        roots = {model: args.root / tag / dose / model for model in MODELS}
        receipts = {
            model: old.private(roots[model] / "score-receipt.private.json", digest)
            for model, digest in proof["score_receipt_sha256"].items()
        }
        require(
            all(set(earlier) == set(r["slots"]) for r in receipts.values()),
            "Model score scope no longer matches earlier E470 frozen set",
        )
        sets[dose] = roots, receipts
    return {
        member["alias"]: member_digest(
            member,
            {
                dose: prior.load_raw(member["alias"], *batch)
                for dose, batch in sets.items()
            },
            earlier,
        )
        for member in manifest["members"]
    }


def neutral(args):
    scoring.verify_worker_scope()
    require(
        sha_file(Path(transitions.__file__)) == scoring.E466_WORKER_SHA,
        "Original exact E466-style class accounting or synthetic tests changed",
    )
    transitions.fixture()
    manifest, ready = scoring.sources(args.neutral)
    original = original_pins(args)
    stages = dose_pins(args, manifest)
    old.new_output(args.out)
    sha_by_run = [
        old.private_write(
            args.out / f"{tag}.private.json",
            neutral_pass(args, original, manifest, stages, tag),
        )
        for tag in ("first", "repeat")
    ]
    require(
        sha_by_run[0] == sha_by_run[1] and len(ready) == E470.MEMBERS,
        "Two neutral exact physical reductions or original member scope differ",
    )
    proof = {
        "experiment": "E474",
        "protocol_sha256": scoring.LOCK_SHA,
        "worker_sha256": sha_file(Path(__file__)),
        "score_worker_sha256": sha_file(Path(scoring.__file__)),
        "original_E470_two_pass_verification_sha256": scoring.E470_VERIFY_SHA,
        "original_E470_roles_unopened": True,
        "fresh_untouched_baseline_raws_exactly_replayed": 32,
        "verified_perturbed_native_rgb_archives": 64,
        "verified_perturbed_model_arrays": 128,
        "independent_literal_cutlines_per_dose_and_class_transitions_checked": True,
        "stage_and_score_receipts": stages,
        "two_matched_neutral_reduction_sha256": sha_by_run[0],
    }
    print(old.private_write(args.out / "seal.private.json", proof))


def serial_delta(current, base):
    if current is None or base is None:
        return None
    return prior.serial(support.value(current) - support.value(base))


def deltas(row):
    return {
        dose: {
            model: {
                metric: serial_delta(
                    values[metric],
                    row["doses"]["baseline"]["epithelial"][model][metric],
                )
                for metric in METRICS
            }
            for model, values in row["doses"][dose]["epithelial"].items()
        }
        for dose in DOSES
    }


def group_report(members):
    def average(values):
        hits = [support.value(v) for v in values if v is not None]
        return {
            "observations": len(hits),
            "equal_field_mean": None
            if not hits
            else prior.serial(sum(hits) / len(hits)),
            "fields_increased": sum(v > 0 for v in hits),
            "fields_decreased": sum(v < 0 for v in hits),
        }

    def channel_group(model, dose, member):
        terms = member["perturbed_invariant_transitions"]
        return terms[model][dose] if terms is not None else None

    return {
        "field_count": len(members),
        "nominal_native_area_px2": sum(row["nominal_native_area"] for row in members),
        "invariant_native_area_px2": sum(
            row["invariant_native_area"] for row in members
        ),
        "perturbed_availability_pooled_native_px2": {
            dose: {
                key: sum(
                    row["doses"][dose]["tilseg_availability"][key] for row in members
                )
                for key in members[0]["doses"][dose]["tilseg_availability"]
                if key.endswith("_native_area")
            }
            for dose in ALL_DOSES
        },
        "epithelial_changes_from_baseline": {
            dose: {
                model: {
                    metric: average(
                        [
                            row["epithelial_changes_from_baseline"][dose][model][metric]
                            for row in members
                        ]
                    )
                    for metric in METRICS
                }
                for model in (*MODELS, "beetle_nominal")
            }
            for dose in DOSES
        },
        "invariant_area_exact_class_changes": {
            model: {
                dose: {
                    key: {
                        channel: average([t[key][channel] for t in values])
                        for channel in values[0][key]
                    }
                    for key in transitions.GROUP_KEYS
                }
                if (
                    values := [
                        g
                        for row in members
                        if (g := channel_group(model, dose, row)) is not None
                    ]
                )
                else None
                for dose in DOSES
            }
            for model in MODELS
        },
    }


def by_pair(groups, mapped):
    rows = []
    summary = {}
    for name, group in groups.items():
        row = {
            "matched_pair": name,
            "recorded_side": group["recorded_side"],
            "case_outputs": {},
        }
        for role in roles.OUTCOMES:
            fields = [
                {
                    "field_in_frozen_order": i,
                    **mapped[key],
                    "epithelial_changes_from_baseline": deltas(mapped[key]),
                }
                for i, key in enumerate(group[role], start=1)
            ]
            row["case_outputs"][role] = {
                "fields": fields,
                "case_summary": group_report(fields),
            }
        case_summaries = {
            role: v["case_summary"]["epithelial_changes_from_baseline"]
            for role, v in row["case_outputs"].items()
        }
        row["paired_miss_minus_correct_mean_dose_change"] = {
            dose: {
                model: {
                    metric: serial_delta(
                        case_summaries["miss"][dose][model][metric]["equal_field_mean"],
                        case_summaries["correct"][dose][model][metric][
                            "equal_field_mean"
                        ],
                    )
                    for metric in METRICS
                }
                for model in (*MODELS, "beetle_nominal")
            }
            for dose in DOSES
        }
        rows.append(row)
    for side in (*roles.SIDES, "all"):
        summary[side] = {}
        for role in (*roles.OUTCOMES, "all"):
            chosen = [
                field
                for row in rows
                if side == "all" or row["recorded_side"] == side
                for name, case in row["case_outputs"].items()
                if role == "all" or role == name
                for field in case["fields"]
            ]
            summary[side][role] = group_report(chosen)
    return rows, summary


def release(args):
    scoring.verify_worker_scope()
    proof = old.private(args.sealed / "seal.private.json", args.seal_sha)
    neutral_sha = proof["two_matched_neutral_reduction_sha256"]
    require(
        proof["experiment"] == "E474"
        and proof["protocol_sha256"] == scoring.LOCK_SHA
        and proof["worker_sha256"] == sha_file(Path(__file__))
        and proof["fresh_untouched_baseline_raws_exactly_replayed"] == 32
        and proof["verified_perturbed_model_arrays"] == 128
        and proof["original_E470_roles_unopened"]
        and all(
            scoring.e420.read_private(
                args.sealed / f"{tag}.private.json",
                neutral_sha,
                digest_only=True,
                limit=2_000_000,
            )
            == neutral_sha
            for tag in ("first", "repeat")
        ),
        "Role release requires two exact verified neutral outputs",
    )
    results = old.private(
        args.sealed / "first.private.json", neutral_sha, limit=2_000_000
    )
    prep = prior.beetle.read(
        scoring.REPORT / "e470-neutral-cm5-model-scoring-preparation.json",
        scoring.E470_PREP_SHA,
    )
    route = old.private(args.role_map, prep["custody_routing_sha256"])
    restored = old.private(args.e468_receipt, E470.RESTORATION_SHA)
    original = {row["frame_id"]: row for row in restored["frames"]}
    links = route["neutral_source_to_original_slots"]
    require(
        prep["neutral_manifest_sha256"]
        == route["neutral_manifest_sha256"]
        == scoring.SOURCE_SHA
        and route["experiment"] == "E470"
        and route["nominal_source_scope_sha256"]
        == E470.SCOPE_SHA
        == restored["scope_sha256"]
        and len(results) == len(links) == len(original) == E470.MEMBERS
        and set(results) == set(links)
        and {r["frame_id"] for r in links.values()} == set(original)
        and all(
            all(
                original[r["frame_id"]][k] == r[k]
                for k in ("native_rgb_sha256", "source_slot", "field_slot")
            )
            for r in links.values()
        ),
        "Original neutral source link, restored coordinate and frozen group scope do not reconcile",
    )
    groups = roles.bind_nominations(args, original)
    mapped = {links[k]["frame_id"]: result for k, result in results.items()}
    pairs, summaries = by_pair(groups, mapped)
    output = {
        "experiment": "E474",
        "protocol_sha256": scoring.LOCK_SHA,
        "verified_exact_neutral_proof_sha256": args.seal_sha,
        "common_area_tick_squared_per_um_squared": str(area.UM**2),
        "original_E470_roles_released_after_exact_verification": True,
        "H_and_E_reviews_opened": False,
        "paired_cases_by_recorded_side": pairs,
        "by_recorded_side_and_original_outcome": summaries,
    }
    print(old.private_write(args.out, output))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="phase", required=True)
    audit = subs.add_parser("neutral")
    role_release = subs.add_parser("release")
    for command, paths in (
        (audit, ("root", "original", "neutral", "out")),
        (
            role_release,
            (
                "sealed",
                "e468-receipt",
                "role-map",
                "nomination",
                "e465-route",
                "e467-geometry",
                "out",
            ),
        ),
    ):
        for name in paths:
            command.add_argument(f"--{name}", type=Path, required=True)
    role_release.add_argument("--seal-sha", required=True)
    args = parser.parse_args()
    (neutral if args.phase == "neutral" else release)(args)


if __name__ == "__main__":
    main()
