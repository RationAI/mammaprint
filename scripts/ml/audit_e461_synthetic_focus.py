"""Verify both neutral focus runs and compare invariant-support mask responses."""

import argparse
import json
import os
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.ml import acquire_e420_project_native_he as custody
from scripts.ml import audit_e442_project_beetle_tilseg_shared_area as area
from scripts.ml import audit_e457_negative_support_sensitivity as prior
from scripts.ml import score_e461_synthetic_focus as scorer


PROTOCOL_SHA = "86a1279d3fa49f41ee2bf99d6b033566135863b92c168068c0554eebe8a6be5f"
MODELS = scorer.MODELS
DOSES = ("baseline", *scorer.DOSES)
METRICS = ("soft", "hard")
ROLES = ("target", "comparator")
PRIMARY_KEYS = (
    "original_pair_ordinal",
    "original_panel",
    "original_outcome_stratum",
    "original_field_role",
    "primary",
)
require = scorer.require


def stat(basis, mask):
    return sum(weight for cell, weight in basis if mask.ravel()[cell])


def measured(kinds, geo):
    available = {k: raw[0] == area.AVAIL_SCORE for k, raw in kinds.items()}
    fixed = np.logical_and.reduce(list(available.values()))
    basis = geo["e421_csr"]
    fixed_area = stat(basis, fixed)
    require(
        sum(weight for _, weight in basis) == area.WIDTH**2,
        "Nominal measured footprint area mismatch",
    )
    blank = {
        k: {
            "per_dose_scored_native_area": stat(basis, present),
            "baseline_scored_but_blank_here_native_area": stat(
                basis, available["baseline"] & ~present
            ),
            "baseline_blank_but_scored_here_native_area": stat(
                basis, ~available["baseline"] & present
            ),
            "cells_touching_original_footprint_scored": int(present.sum()),
            "baseline_scored_but_blank_here_cells": int(
                (available["baseline"] & ~present).sum()
            ),
            "baseline_blank_but_scored_here_cells": int(
                (~available["baseline"] & present).sum()
            ),
        }
        for k, present in available.items()
    }
    return fixed, fixed_area, blank


def nominal_beetle(geometry, raw):
    x, y = [area.projected(cuts, 1) for cuts in geometry["cutlines"]]
    weights = np.zeros(448**2, dtype=object)
    for i, wi in x.items():
        for j, wj in y.items():
            weights[j * 448 + i] = wi * wj
    expected = (area.WIDTH * area.NATIVE) ** 2
    require(weights.sum() == expected, "BEETLE full-footprint measure does not close")
    _, points = area.weighted(
        raw.reshape(-1, 5), weights, expected, area.BEETLE_CHANNELS, (2, 3)
    )
    return points


def fixture():
    kind = {
        "baseline": (np.array([[0, 0, 1, 1]], dtype=np.uint8),),
        "sigma_0_5_um": (np.array([[0, 1, 0, 1]], dtype=np.uint8),),
        "sigma_1_0_um": (np.array([[0, 0, 1, 0]], dtype=np.uint8),),
    }
    weights = (200, 300, 400, area.WIDTH**2 - 900)
    fixed, fixed_area, blank = measured(kind, {"e421_csr": list(enumerate(weights))})
    require(
        fixed.tolist() == [[True, False, False, False]]
        and fixed_area == 200
        and blank["baseline"]["per_dose_scored_native_area"] == 500
        and blank["sigma_0_5_um"]["baseline_scored_but_blank_here_native_area"] == 300
        and blank["sigma_0_5_um"]["baseline_blank_but_scored_here_native_area"] == 400
        and blank["sigma_1_0_um"]["baseline_blank_but_scored_here_native_area"]
        == weights[3],
        "Fixed-area synthetic blank loss/gain must remain explicit",
    )


def verify_score_stages(args, neutral, stamp):
    stage_roots = {}
    dose_sources = {}
    verified_scores = {}
    for dose in scorer.DOSES:
        stage_roots[dose] = {
            tag: args.root / f"{tag}-{dose}-stage" for tag in ("first", "repeat")
        }
        first, repeat = [
            root / "stage-receipt.private.json" for root in stage_roots[dose].values()
        ]
        sha = scorer.exact.sha_file(first)
        require(
            scorer.exact.sha_file(repeat) == sha
            and custody.read_private(first, sha) == custody.read_private(repeat, sha),
            "Independent native Gaussian preparations differ",
        )
        for root in stage_roots[dose].values():
            perturbed = scorer.staged_manifest(neutral, root, sha, dose, PROTOCOL_SHA)
            for member in perturbed["members"]:
                scorer.source.original_rgb(root, member)
        dose_sources[dose] = sha
        verified_scores[dose] = {}
        for model in MODELS:
            rows = [
                args.root / f"{tag}-{dose}-{model}" / "score-receipt.private.json"
                for tag in ("first", "repeat")
            ]
            match_sha = scorer.exact.sha_file(rows[0])
            stage_receipts = [scorer.source.private(p, match_sha) for p in rows]
            require(
                stage_receipts[0] == stage_receipts[1]
                and stage_receipts[0]["experiment"] == "E461"
                and stage_receipts[0]["mode"] == model
                and stage_receipts[0]["dose"] == dose
                and stage_receipts[0]["staged_sha256"] == sha
                and stage_receipts[0]["protocol_sha256"] == PROTOCOL_SHA
                and stage_receipts[0]["scoring_worker_sha256"]
                == scorer.exact.sha_file(Path(scorer.__file__))
                and stage_receipts[0]["untouched_E452_worker_sha256"]
                == prior.E452_WORKER
                and stage_receipts[0]["neutral_source_sha256"]
                == stamp["owner_neutral_manifest_sha256"],
                "Two independent focus scoring passes differ or changed the source",
            )
            verified_scores[dose][model] = match_sha
    return dose_sources, verified_scores


def baseline_check(args, stamp, original, neutral):
    pins = stamp["matched_two_replay_receipt_sha256"]
    saved_roots = {model: args.root / f"first-{model}" for model in MODELS}
    saved = {
        m: scorer.source.private(saved_roots[m] / "score-receipt.private.json", pins[m])
        for m in MODELS
    }
    original_roots, original_receipts, original_join = original
    require(
        saved == original_receipts
        and set(original_join) == {m["alias"] for m in neutral["members"]},
        "Fresh untouched CPU scoring did not exactly reproduce original E452",
    )
    base = {}
    for member in neutral["members"]:
        alias = member["alias"]
        current = prior.load_raw(alias, saved_roots, saved)
        old = prior.load_raw(alias, original_roots, original_receipts)
        require(
            all(
                scorer.source.tensor_sha(a) == scorer.source.tensor_sha(b)
                for a, b in zip(current, old, strict=True)
            ),
            "Fresh untouched arrays differ from original verified CPU arrays",
        )
        base[alias] = current
    return base


def inspect_member(member, baseline_receipt, raws):
    geometry, _ = prior.geometry(member)
    fixed, fixed_area, blank = measured(raws, geometry)
    status_fixed = np.where(fixed, area.AVAIL_SCORE, 1).astype(np.uint8)
    have, original = area.shared(geometry, *raws["baseline"])
    require(
        all(have[k] == baseline_receipt[k] for k in have)
        and all(
            (None if original[model][i] is None else str(original[model][i]))
            == baseline_receipt[field][model]
            for model in MODELS
            for i, field in enumerate(
                (
                    "exact_shared_grouped_epithelial_probability_or_null",
                    "exact_shared_leading_epithelial_area_fraction_or_null",
                )
            )
        ),
        "Untouched original E452 shared area and exact score must reproduce",
    )
    scopes = {
        "nominal_native_area": area.WIDTH**2,
        "invariant_native_area": fixed_area,
        "doses": {},
        "exact_E452_baseline": {
            model: dict(zip(METRICS, map(prior.serial, scores), strict=True))
            for model, scores in original.items()
        },
    }
    for label, (_status, tilseg, beetle) in raws.items():
        shared, exact = area.shared(geometry, status_fixed, tilseg, beetle)
        require(
            shared["scored_shared_native_area_px2"] == fixed_area
            and blank[label]["per_dose_scored_native_area"] >= fixed_area
            and blank[label]["per_dose_scored_native_area"]
            == blank["baseline"]["per_dose_scored_native_area"]
            - blank[label]["baseline_scored_but_blank_here_native_area"]
            + blank[label]["baseline_blank_but_scored_here_native_area"],
            "Dose-specific support cannot reconcile against the invariant endpoint",
        )
        scores = {
            **exact,
            "beetle_nominal": nominal_beetle(geometry, beetle),
        }
        scopes["doses"][label] = {
            "tilseg_availability": blank[label],
            "epithelial": {
                name: dict(zip(METRICS, map(prior.serial, points), strict=True))
                for name, points in scores.items()
            },
        }
    return scopes


def neutral_pass(args, original, manifest, score_sha, base, tag):
    by_dose = {}
    for dose in scorer.DOSES:
        roots = {m: args.root / f"{tag}-{dose}-{m}" for m in MODELS}
        receipts = {
            m: scorer.source.private(
                roots[m] / "score-receipt.private.json", score_sha[dose][m]
            )
            for m in MODELS
        }
        require(
            all(set(manifest["aliases"]) == set(r["slots"]) for r in receipts.values()),
            "Perturbed score inventory changed",
        )
        by_dose[dose] = (roots, receipts)
    result = {}
    for member in manifest["members"]:
        alias = member["alias"]
        raws = {"baseline": base[alias]}
        raws.update(
            {dose: prior.load_raw(alias, *batch) for dose, batch in by_dose.items()}
        )
        result[alias] = inspect_member(member, original[alias], raws)
    return result


def seal(args):
    scorer.gates(PROTOCOL_SHA)
    fixture()
    manifest = scorer.source_manifest(args.neutral)
    manifest["aliases"] = [m["alias"] for m in manifest["members"]]
    stamp = prior.beetle.read(
        scorer.REPORT / "e452-negative-native-model-scoring-verification.json",
        prior.PARITY_SHA,
    )
    original_runs = [
        prior.read_run(SimpleNamespace(stage=args.original), tag, stamp)
        for tag in ("first", "repeat")
    ]
    require(
        original_runs[0][1:] == original_runs[1][1:],
        "Original two E452 receipts and reductions diverged",
    )
    baseline = baseline_check(args, stamp, original_runs[0], manifest)
    baseline_repeat = baseline_check(args, stamp, original_runs[1], manifest)
    stages, scores = verify_score_stages(args, manifest, stamp)
    scorer.source.new_output(args.out)
    first, repeat = [
        scorer.source.private_write(
            args.out / (tag + "-neutral.private.json"),
            neutral_pass(args, original_runs[index][2], manifest, scores, base, tag),
        )
        for index, (tag, base) in enumerate(
            zip(("first", "repeat"), (baseline, baseline_repeat), strict=True)
        )
    ]
    require(first == repeat, "Two invariant-support reductions are not byte-identical")
    receipt = {
        "experiment": "E461",
        "protocol_sha256": PROTOCOL_SHA,
        "neutral_source_sha256": stamp["owner_neutral_manifest_sha256"],
        "original_E452_two_pass_sha256": prior.PARITY_SHA,
        "untouched_cpu_replay_identical_to_both_originals": True,
        "twice_verified_stage_receipts": stages,
        "twice_verified_model_receipts": scores,
        "identical_neutral_reduction_sha256": first,
        "verified_perturbed_native_rgb_archives": 40,
        "verified_perturbed_model_arrays": 80,
        "role_and_reader_seals_unopened": True,
    }
    print(scorer.source.private_write(args.out / "seal.private.json", receipt))


def value(encoded):
    return None if encoded is None else Fraction(encoded["exact_fraction"])


def subtract(a, b):
    return None if a is None or b is None else a - b


def paired(p, members):
    target, comparator = [members[name] for name in ROLES]
    for model in MODELS:
        for metric in METRICS:
            a, b = [
                value(m["exact_E452_baseline"][model][metric])
                for m in (target, comparator)
            ]
            original = subtract(a, b)
            require(
                (None if original is None else str(original))
                == p["model_contrasts"][f"{model}_{metric}"][
                    "target_minus_comparator_exact_fraction"
                ],
                "Sealed unchanged-input projection does not close against E455",
            )
    comparison = {}
    for name in (*MODELS, "beetle_nominal"):
        comparison[name] = {}
        for metric in METRICS:
            changes = {}
            for dose in DOSES:
                a, b = [
                    value(m["doses"][dose]["epithelial"][name][metric])
                    for m in (target, comparator)
                ]
                current = subtract(a, b)
                if dose == "baseline":
                    baseline = current
                changes[dose] = {
                    "target_minus_comparator": prior.serial(current),
                    "direction": area.sign(current),
                    "change_from_baseline": prior.serial(subtract(current, baseline)),
                }
            comparison[name][metric] = changes
    return {
        **{k: p[k] for k in PRIMARY_KEYS},
        "members": members,
        "paired": comparison,
    }


def release(args):
    scorer.gates(PROTOCOL_SHA)
    protocol = scorer.source.private(
        args.sealed / "seal.private.json", args.seal_sha256
    )
    neutral_sha = protocol["identical_neutral_reduction_sha256"]
    require(
        protocol["experiment"] == "E461"
        and protocol["protocol_sha256"] == PROTOCOL_SHA
        and protocol["untouched_cpu_replay_identical_to_both_originals"]
        and protocol["role_and_reader_seals_unopened"]
        and protocol["original_E452_two_pass_sha256"] == prior.PARITY_SHA
        and protocol["verified_perturbed_model_arrays"] == 80
        and custody.read_private(
            args.sealed / "first-neutral.private.json", neutral_sha
        )
        == custody.read_private(
            args.sealed / "repeat-neutral.private.json", neutral_sha
        ),
        "Role release requires verified exact independent neutral intervention outputs",
    )
    neutral = scorer.source.private(
        args.sealed / "first-neutral.private.json", neutral_sha
    )
    _, pairs, routes, inventory = prior.data(args)
    require(
        set(neutral) == set(inventory) == set(routes.values()) and len(neutral) == 10,
        "Role and verified neutral inventory do not join one-to-one",
    )
    results = [
        paired(
            p,
            {
                role: neutral[routes[p["original_pair_ordinal"] + "-" + role]]
                for role in ROLES
            },
        )
        for p in pairs
    ]
    proof = {
        "experiment": "E461",
        "protocol_sha256": PROTOCOL_SHA,
        "neutral_score_lock": protocol,
        "original_roles_and_baseline_contrasts_verified": True,
        "four_primary": [p for p in results if p["primary"]],
        "one_auxiliary": [p for p in results if not p["primary"]],
    }
    print(scorer.source.private_write(args.out, proof))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    sub.add_parser("prepare")
    neutral = sub.add_parser("seal")
    paired_phase = sub.add_parser("release")
    for command, path_args in (
        (neutral, ("root", "original", "neutral", "out")),
        (paired_phase, ("sealed", "e455-owner", "role-route", "manifest", "out")),
    ):
        for name in path_args:
            command.add_argument(f"--{name}", type=Path, required=True)
    paired_phase.add_argument("--seal-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.phase == "prepare":
        fixture()
        print(json.dumps({"synthetic_measure_checks": True}))
    elif args.phase == "seal":
        seal(args)
    else:
        release(args)


if __name__ == "__main__":
    main()
