"""Reproduce E461 and decompose its exact images' frozen model outputs."""

import argparse
import os
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.ml import acquire_e420_project_native_he as custody
from scripts.ml import audit_e442_project_beetle_tilseg_shared_area as area
from scripts.ml import audit_e457_negative_support_sensitivity as prior
from scripts.ml import audit_e461_synthetic_focus as e461


REPORT = e461.scorer.REPORT
LOCK = REPORT / "e466-e461-class-transition-decomposition.md"
LOCK_SHA = "6456c90056219addd5846b6566eddbcc1cb45dc3fb512b0274a9aea8cf1f2cd0"
SOURCE_VERIFICATION = "24ec17ebf69fa27b06b22cb1f528ec3fb58499273c57480f2452801ccf69e557"
SOURCE_RESULT = "be16a4b082396dd446f67bbdb6791e83753a3b851cbf445aea24794d5a890005"
SHAPES = {
    "tilseg": (area.TILSEG_CHANNELS, (0,), 1),
    "beetle": (area.BEETLE_CHANNELS, (2, 3), 2),
}
DOSES = e461.DOSES[1:]
require = prior.require
digest = e461.scorer.exact.sha_file
serial = prior.serial
value = e461.value


def scorer_weights(x, y, fixed):
    remaining = {"tilseg": defaultdict(int), "beetle": defaultdict(int)}
    for tx, bx, wx in x:
        for ty, by, wy in y:
            if fixed[tx, ty]:
                weight = wx * wy
                remaining["tilseg"][tx, ty] += weight
                remaining["beetle"][by, bx] += weight
    return remaining


def checked_weights(member, geometry, literal, fixed, fixed_area):
    def axes(cuts):
        return [(t, b, weight) for (t, b), weight in cuts.items()]

    integer = scorer_weights(*geometry["cutlines"], fixed)
    native = scorer_weights(*map(axes, literal), fixed)
    independent_tilseg = {}
    grid = member["til_grid"]
    footprint = member["footprint"]
    for tx, ty in zip(*np.where(fixed), strict=True):
        overlap = []
        for step, axis in ((tx, 0), (ty, 1)):
            edge = grid[axis] + step * area.TILTILE
            pixels = min(footprint[axis + 2], edge + area.TILTILE) - max(
                footprint[axis], edge
            )
            overlap.append(int(pixels))
        require(min(overlap) > 0, "One retained TILseg cell leaves the original ROI")
        independent_tilseg[tx, ty] = overlap[0] * overlap[1] * area.NATIVE**2
    require(
        integer == native
        and integer["tilseg"] == independent_tilseg
        and all(
            sum(w.values()) == fixed_area * area.NATIVE**2 for w in integer.values()
        ),
        "Independent native-pixel area and exact cutline weights did not match",
    )
    return integer, native


def score_endpoint(geometry, status, raw):
    _, points = area.shared(geometry, status, raw[1], raw[2])
    return {
        model: dict(zip(e461.METRICS, values, strict=True))
        for model, values in points.items()
    }


def verify_endpoints(manifest, global_seal, base, sources, old):
    neutral = {}
    for member in manifest["members"]:
        alias = member["alias"]
        row = old[alias]
        geometry, literal = prior.geometry(member)
        raw = {
            "baseline": base[alias],
            **{dose: prior.load_raw(alias, *batch) for dose, batch in sources.items()},
        }
        fixed, fixed_area, blank = e461.measured(raw, geometry)
        status = np.where(fixed, area.AVAIL_SCORE, area.BLANK).astype(np.uint8)
        require(
            fixed_area == row["invariant_native_area"]
            and row["nominal_native_area"] == area.WIDTH**2
            and fixed_area > 0,
            "Original E461 invariant scored support did not reproduce",
        )
        earlier = score_endpoint(geometry, raw["baseline"][0], raw["baseline"])
        require(
            all(
                earlier[m][metric] == value(row["exact_E452_baseline"][m][metric])
                for m in SHAPES
                for metric in e461.METRICS
            ),
            "Original E452 epithelial baseline did not reproduce",
        )
        endpoints = {}
        for dose, arrays in raw.items():
            endpoints[dose] = score_endpoint(geometry, status, arrays)
            require(
                blank[dose] == row["doses"][dose]["tilseg_availability"]
                and all(
                    endpoints[dose][m][metric]
                    == value(row["doses"][dose]["epithelial"][m][metric])
                    for m in SHAPES
                    for metric in e461.METRICS
                ),
                "Original E461 invariant epithelial endpoint did not reproduce",
            )
        neutral[alias] = member, geometry, literal, fixed, fixed_area, raw, endpoints
    require(
        len(neutral) == 10 and global_seal["verified_perturbed_model_arrays"] == 80,
        "Expected all ten original E461 footprints",
    )
    return neutral


def tally(old, new, n, weights):
    hard = [[0] * n for _ in range(n)]
    for (i, j), ticks in weights.items():
        hard[old[i, j]][new[i, j]] += ticks
    return hard


def fractions(values, names, denominator):
    return {
        name: serial(Fraction(value, denominator))
        for name, value in zip(names, values, strict=True)
    }


def decomposition(before, after, cut, native, channels, epi, endpoint, model, dose):
    n = len(channels)
    arg_before, arg_after = before.argmax(axis=-1), after.argmax(axis=-1)
    hard = tally(arg_before, arg_after, n, cut)
    oracle = tally(arg_before, arg_after, n, native)
    old_margins, new_margins = (
        [sum(row) for row in hard],
        [sum(column) for column in zip(*hard, strict=True)],
    )
    denominator = sum(cut.values())
    old_soft = [0] * n
    new_soft = [0] * n
    source_soft = [0] * n
    for pos, p in cut.items():
        old_mass = [area.binary32_units(v) for v in before[pos]]
        new_mass = [area.binary32_units(v) for v in after[pos]]
        for c in range(n):
            old_soft[c] += p * old_mass[c]
            new_soft[c] += p * new_mass[c]
        source_soft[arg_before[pos]] += p * sum(new_mass[c] - old_mass[c] for c in epi)
    soft_denominator = denominator * area.FLOAT32_UNIT
    soft_differences = [b - a for a, b in zip(old_soft, new_soft, strict=True)]
    non_epithelial = [c for c in range(n) if c not in epi]
    entering = {c: sum(hard[c][d] for d in epi) for c in non_epithelial}
    departing = {c: sum(hard[d][c] for d in epi) for c in non_epithelial}
    net = {c: entering[c] - departing[c] for c in non_epithelial}
    require(
        hard == oracle
        and sum(old_margins) == sum(new_margins) == denominator
        and Fraction(sum(old_margins[c] for c in epi), denominator)
        == endpoint["baseline"][model]["hard"]
        and Fraction(sum(new_margins[c] for c in epi), denominator)
        == endpoint[dose][model]["hard"]
        and Fraction(sum(old_soft[c] for c in epi), soft_denominator)
        == endpoint["baseline"][model]["soft"]
        and Fraction(sum(new_soft[c] for c in epi), soft_denominator)
        == endpoint[dose][model]["soft"]
        and sum(new_margins[c] - old_margins[c] for c in epi) == sum(net.values())
        and sum(source_soft) == sum(soft_differences[c] for c in epi)
        and all(
            abs(Fraction(sum(v), soft_denominator) - 1) <= Fraction(2, 1_000_000)
            for v in (old_soft, new_soft)
        ),
        "Transition, class soft mass, native-area or epithelial conservation failed",
    )
    return {
        "fixed_area_tick_squared": str(denominator),
        "hard_baseline_row_to_dose_column_tick_squared": {
            c: dict(zip(channels, map(str, row), strict=True))
            for c, row in zip(channels, hard, strict=True)
        },
        "hard_baseline_area_fraction": fractions(old_margins, channels, denominator),
        "hard_dose_area_fraction": fractions(new_margins, channels, denominator),
        "hard_entering_epithelial_area_fraction_by_non_epithelial_class": fractions(
            entering.values(), (channels[c] for c in entering), denominator
        ),
        "hard_departing_epithelial_area_fraction_by_non_epithelial_class": fractions(
            departing.values(), (channels[c] for c in departing), denominator
        ),
        "hard_net_epithelial_area_fraction_by_non_epithelial_class": fractions(
            net.values(), (channels[c] for c in net), denominator
        ),
        "soft_dose_minus_baseline_by_class": fractions(
            soft_differences, channels, soft_denominator
        ),
        "soft_epithelial_change_contribution_by_baseline_winner": fractions(
            source_soft, channels, soft_denominator
        ),
        "net_epithelial_hard_area_fraction": serial(
            Fraction(sum(net.values()), denominator)
        ),
        "net_epithelial_soft_mean": serial(
            Fraction(sum(source_soft), soft_denominator)
        ),
    }


def compare_members(neutral):
    results = {}
    for alias, (
        item,
        geo,
        literal,
        fixed,
        fixed_area,
        raws,
        endpoints,
    ) in neutral.items():
        cut, native = checked_weights(item, geo, literal, fixed, fixed_area)
        results[alias] = {
            "invariant_native_area": fixed_area,
            "models": {
                model: {
                    dose: decomposition(
                        raws["baseline"][index],
                        raws[dose][index],
                        cut[model],
                        native[model],
                        channels,
                        epi,
                        endpoints,
                        model,
                        dose,
                    )
                    for dose in DOSES
                }
                for model, (channels, epi, index) in SHAPES.items()
            },
        }
    return results


def fixture():
    # Fractional weights in exact-tick units and one low-index winner tie.
    before = np.asarray([[[0.0, 0.75, 0.25], [0.0, 0.25, 0.75]]], dtype=np.float32)
    after = np.asarray([[[0.5, 0.5, 0], [0.125, 0.125, 0.75]]], dtype=np.float32)
    cut = {(0, 0): 2, (0, 1): 3}
    endpoint = {
        "baseline": {"tilseg": {"soft": 0, "hard": 0}},
        DOSES[0]: {"tilseg": {"soft": Fraction(11, 40), "hard": Fraction(2, 5)}},
    }
    result = decomposition(
        before,
        after,
        cut,
        dict(reversed(list(cut.items()))),
        area.TILSEG_CHANNELS,
        (0,),
        endpoint,
        "tilseg",
        DOSES[0],
    )
    require(
        result["hard_baseline_row_to_dose_column_tick_squared"]["other"][
            "broad_epithelium"
        ]
        == "2"
        and value(
            result["soft_epithelial_change_contribution_by_baseline_winner"]["other"]
        )
        == Fraction(1, 5)
        and value(
            result["soft_epithelial_change_contribution_by_baseline_winner"][
                "pooled_stroma"
            ]
        )
        == Fraction(3, 40),
        "Synthetic top-tie, independent tally or soft mass check failed",
    )


def read_e461(args):
    verify = prior.beetle.read(
        REPORT / "e461-negative-focus-intervention-verification.json",
        SOURCE_VERIFICATION,
    )
    result = prior.beetle.read(
        REPORT / "e461-negative-focus-intervention-result.json", SOURCE_RESULT
    )
    require(
        verify["result_sha256"] == SOURCE_RESULT
        and verify["role_release_runs_byte_identical"],
        "Published E461 result and verification did not close",
    )
    sealed = args.e461 / "sealed"
    seal = prior.private(
        sealed / "seal.private.json", verify["exact_neutral_seal_sha256"]
    )
    sha = seal["identical_neutral_reduction_sha256"]
    require(
        result["neutral_score_lock"] == seal
        and seal["protocol_sha256"] == e461.PROTOCOL_SHA
        and seal["untouched_cpu_replay_identical_to_both_originals"]
        and seal["role_and_reader_seals_unopened"]
        and custody.read_private(sealed / "first-neutral.private.json", sha)
        == custody.read_private(sealed / "repeat-neutral.private.json", sha),
        "Original two-role-blind E461 reductions changed",
    )
    return verify, result, seal


def neutral_pass(args):
    _, _, seal = read_e461(args)
    manifest = e461.scorer.source_manifest(args.neutral)
    stamp = prior.beetle.read(
        REPORT / "e452-negative-native-model-scoring-verification.json",
        prior.PARITY_SHA,
    )
    require(
        seal["original_E452_two_pass_sha256"] == prior.PARITY_SHA
        and seal["neutral_source_sha256"] == stamp["owner_neutral_manifest_sha256"],
        "Original raw score support changed",
    )
    original = prior.read_run(SimpleNamespace(stage=args.original), args.tag, stamp)
    base = e461.baseline_check(
        SimpleNamespace(root=args.e461), stamp, original, manifest
    )
    sources = {}
    for dose in DOSES:
        roots = {m: args.e461 / f"{args.tag}-{dose}-{m}" for m in SHAPES}
        receipts = {
            m: prior.private(
                roots[m] / "score-receipt.private.json",
                seal["twice_verified_model_receipts"][dose][m],
            )
            for m in SHAPES
        }
        require(
            all(
                r["dose"] == dose
                and r["mode"] == m
                and r["staged_sha256"] == seal["twice_verified_stage_receipts"][dose]
                and set(r["slots"]) == set(base)
                for m, r in receipts.items()
            ),
            "Frozen perturbed model receipt or item inventory changed",
        )
        sources[dose] = roots, receipts
    old = prior.private(
        args.e461 / "sealed" / f"{args.tag}-neutral.private.json",
        seal["identical_neutral_reduction_sha256"],
    )
    verified = verify_endpoints(manifest, seal, base, sources, old)
    artifact = {
        "experiment": "E466",
        "frozen_protocol_sha256": LOCK_SHA,
        "worker_sha256": digest(Path(__file__)),
        "E461_result_sha256": SOURCE_RESULT,
        "verified_original_invariant_endpoints_before_any_class_decomposition": 120,
        "no_pixel_bodies_or_new_inference": True,
        "separate_literal_native_weights_and_transitions_checked": True,
        "neutral_class_decomposition": compare_members(verified),
    }
    print(e461.scorer.source.private_write(args.out, artifact))


def paired_soft(members):
    return {
        model: {
            dose: {
                c: serial(
                    value(
                        members["target"]["models"][model][dose][
                            "soft_dose_minus_baseline_by_class"
                        ][c]
                    )
                    - value(
                        members["comparator"]["models"][model][dose][
                            "soft_dose_minus_baseline_by_class"
                        ][c]
                    )
                )
                for c in shape[0]
            }
            for dose in DOSES
        }
        for model, shape in SHAPES.items()
    }


GROUP_KEYS = (
    "hard_entering_epithelial_area_fraction_by_non_epithelial_class",
    "hard_departing_epithelial_area_fraction_by_non_epithelial_class",
    "hard_net_epithelial_area_fraction_by_non_epithelial_class",
    "soft_dose_minus_baseline_by_class",
    "soft_epithelial_change_contribution_by_baseline_winner",
)


def group_summary(members):
    return {
        "members": len(members),
        "equal_member_mean": {
            m: {
                d: {
                    key: {
                        c: serial(
                            sum(value(a["models"][m][d][key][c]) for a in members)
                            / len(members)
                        )
                        for c in members[0]["models"][m][d][key]
                    }
                    for key in GROUP_KEYS
                }
                for d in DOSES
            }
            for m in SHAPES
        },
    }


def release(args):
    verified, source_result, _ = read_e461(args)
    raw = custody.read_private(args.first, args.neutral_sha256)
    require(
        raw == custody.read_private(args.repeat, args.neutral_sha256),
        "Two neutral E466 outputs must match byte for byte before role release",
    )
    run = prior.private(args.first, args.neutral_sha256)
    _, pairs, routes, inventory = prior.data(args)
    neutral = run["neutral_class_decomposition"]
    require(
        run["experiment"] == "E466"
        and run["E461_result_sha256"] == SOURCE_RESULT
        and run["worker_sha256"] == digest(Path(__file__))
        and run["frozen_protocol_sha256"] == LOCK_SHA
        and set(neutral) == set(routes.values()) == set(inventory)
        and len(neutral) == 10,
        "Two-pass result, exact source inventory or role-route drift",
    )
    rows = []
    for p, original in zip(
        pairs,
        source_result["four_primary"] + source_result["one_auxiliary"],
        strict=True,
    ):
        require(
            all(p[k] == original[k] for k in e461.PRIMARY_KEYS),
            "Published original pair role mismatch",
        )
        members = {
            r: neutral[routes[p["original_pair_ordinal"] + "-" + r]] for r in e461.ROLES
        }
        require(
            all(
                m["invariant_native_area"]
                == original["members"][r]["invariant_native_area"]
                for r, m in members.items()
            ),
            "Published original invariant area and role route mismatch",
        )
        rows.append(
            {
                **{k: p[k] for k in e461.PRIMARY_KEYS},
                "members": members,
                "soft_target_minus_comparator_change_by_class": paired_soft(members),
            }
        )
    primary = [r for r in rows if r["primary"]]
    auxiliary = [r for r in rows if not r["primary"]]
    require(
        len(primary) == 4 and len(auxiliary) == 1,
        "Original four plus one comparison changed",
    )
    result = {
        **{k: v for k, v in run.items() if k != "neutral_class_decomposition"},
        "original_E461_neutral_seal_sha256": verified["exact_neutral_seal_sha256"],
        "two_exact_neutral_passes_sha256": args.neutral_sha256,
        "physical_ticks_squared_per_square_micrometer": str(area.UM**2),
        "four_primary": primary,
        "one_auxiliary": auxiliary,
        "primary_summary": {
            "all": group_summary([m for r in primary for m in r["members"].values()]),
            **{
                key: group_summary(
                    [
                        m
                        for r in primary
                        if r["original_outcome_stratum"] == key
                        for m in r["members"].values()
                    ]
                )
                for key in ("miss", "control")
            },
        },
    }
    print(e461.scorer.source.private_write(args.out, result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="phase", required=True)
    subs.add_parser("prepare")
    neutral = subs.add_parser("neutral")
    neutral.add_argument("--tag", choices=("first", "repeat"), required=True)
    for name in ("e461", "original", "neutral", "out"):
        neutral.add_argument(f"--{name}", type=Path, required=True)
    paired = subs.add_parser("release")
    for name in (
        "e461",
        "first",
        "repeat",
        "e455-owner",
        "role-route",
        "manifest",
        "out",
    ):
        paired.add_argument(f"--{name}", type=Path, required=True)
    paired.add_argument("--neutral-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    require(
        digest(LOCK) == LOCK_SHA, "E466 protocol differs from its prespecified lock"
    )
    fixture()
    if args.phase == "neutral":
        neutral_pass(args)
    elif args.phase == "release":
        release(args)


if __name__ == "__main__":
    main()
