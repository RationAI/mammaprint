"""Seal an outcome-blind mask locator, then replay unchanged grouped or archive heads."""

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import audit_e258_contiguous_adverse_layout as prior
from scripts.ml.audit_e262_disjoint_fields import RectanglePairs


REPORT = prior.REPORT
WIDTH = 2000
DRAWS = 256
GEOMETRY_TOL = prior.GEOMETRY_TOL
TOL = 1e-10
MIN_ORDERED = 32
MIN_UNORDERED_DRAWS = 16


def eligible_alternatives(positions, capacities, template, observed, window_counts, n):
    first = np.flatnonzero((capacities >= template[0]).all(axis=1))
    second = np.flatnonzero((capacities >= template[1]).all(axis=1))

    def options(a):
        separated = (abs(positions[second] - positions[a]) >= WIDTH - GEOMETRY_TOL).any(
            axis=1
        )
        fits_bag = window_counts[a] + window_counts[second] < n
        if a in observed:
            other = observed[1] if a == observed[0] else observed[0]
            fits_bag &= second != other
        return second[separated & fits_bag]

    counts = np.asarray([len(options(a)) for a in first], dtype="int64")
    return first, np.cumsum(counts), options


def draw_rows(lattice, anchor, bands, template, rng):
    source = lattice.direct_membership(anchor, WIDTH)
    output = np.zeros(len(source), dtype=bool)
    for band, count in enumerate(template):
        eligible = np.flatnonzero(source & (bands == band))
        assert len(eligible) >= count
        output[rng.choice(eligible, size=count, replace=False)] = True
    assert np.array_equal(np.bincount(bands[output], minlength=4), template)
    return output


def packed(rows):
    return np.packbits(rows, axis=-1, bitorder="little")


def make_plan(xy, mpp, tissue, masks, bands_end, seed):
    lattice = prior.Lattice(xy, mpp)
    plan = lattice.candidates(WIDTH)
    n = len(xy)
    empty = np.zeros((0, (n + 7) // 8), dtype="uint8")
    stats = {
        "original_tiles": n,
        "eligible_2mm_windows": 0,
        "pair_selected": False,
        "observed_window_tiles": [],
        "reject_count_each_window": [],
        "exact_ordered_alternative_pairs": 0,
        "alternative_template_first_anchor_count": 0,
        "unique_unordered_relocated_pairs_sampled": 0,
        "relocation_supports_comparison": False,
        "relocation_removed_row_overlap_median": None,
    }
    if plan is None:
        return stats, packed(np.zeros(n, dtype=bool)), empty, empty
    anchors, lo, hi, counts = plan
    centers = lattice.centers_um[anchors]
    candidates = RectanglePairs(centers - WIDTH / 2, centers + WIDTH / 2, counts, n)
    epi, cancer = masks.T
    assert np.isfinite(masks).all() and np.all((masks >= 0) & (masks <= 1))
    rejected = ~((epi > 0.50) & (cancer > 0.90))
    # Prefix sums of integer indicators give exact rejection counts. Only these scores choose a pair.
    rejection_counts = lattice.sum_in(lattice.prefix(rejected), lo, hi).astype("int64")
    locator, choose = candidates.best(rejection_counts, witness=True)
    stats["eligible_2mm_windows"] = len(anchors)
    if choose is None:
        return stats, packed(np.zeros(n, dtype=bool)), empty, empty
    assert max(abs(centers[choose[0]] - centers[choose[1]])) >= WIDTH - GEOMETRY_TOL
    a, b = (lattice.direct_membership(anchors[i], WIDTH) for i in choose)
    assert not np.any(a & b) and (a | b).sum() < n
    observed = (a | b) & rejected
    assert int(observed.sum()) == locator
    templates = np.stack(
        [
            np.bincount(
                np.searchsorted(bands_end, tissue[mask & rejected], side="left"),
                minlength=4,
            )
            for mask in (a, b)
        ]
    )
    bands = np.searchsorted(bands_end, tissue, side="left")
    assert np.all((bands >= 0) & (bands < 4))
    stats.update(
        pair_selected=True,
        observed_window_tiles=[int(a.sum()), int(b.sum())],
        reject_count_each_window=[int((a & rejected).sum()), int((b & rejected).sum())],
        removed_tissue_band_counts_each_window=templates.tolist(),
    )
    if not np.any(observed):
        return stats, packed(observed), empty, empty

    fixed_seed, location_seed = seed.spawn(2)
    rng = np.random.default_rng(fixed_seed)
    fixed = np.zeros((DRAWS, (n + 7) // 8), dtype="uint8")
    for i in range(DRAWS):
        left = draw_rows(lattice, anchors[choose[0]], bands, templates[0], rng)
        right = draw_rows(lattice, anchors[choose[1]], bands, templates[1], rng)
        assert not np.any(left & right)
        fixed[i] = packed(left | right)
    caps = np.column_stack(
        [lattice.sum_in(lattice.prefix(bands == k), lo, hi) for k in range(4)]
    ).astype("int64")
    first, cdf, other = eligible_alternatives(
        centers, caps, templates, choose, counts, n
    )
    possibility = int(cdf[-1]) if len(cdf) else 0
    stats["exact_ordered_alternative_pairs"] = possibility
    stats["alternative_template_first_anchor_count"] = int(
        (np.diff(cdf, prepend=0) > 0).sum()
    )
    if not possibility:
        return stats, packed(observed), empty, fixed
    rng = np.random.default_rng(location_seed)
    relocated = np.zeros_like(fixed)
    unique = set()
    overlap = []
    for i in range(DRAWS):
        slot = int(rng.integers(possibility))
        left_ix = int(np.searchsorted(cdf, slot, side="right"))
        left_anchor = int(first[left_ix])
        right_anchor = int(
            other(left_anchor)[slot - (cdf[left_ix - 1] if left_ix else 0)]
        )
        unique.add(tuple(sorted((left_anchor, right_anchor))))
        left = draw_rows(lattice, anchors[left_anchor], bands, templates[0], rng)
        right = draw_rows(lattice, anchors[right_anchor], bands, templates[1], rng)
        assert not np.any(left & right)
        sample = left | right
        overlap.append(float((sample & observed).sum() / observed.sum()))
        relocated[i] = packed(sample)
    stats.update(
        unique_unordered_relocated_pairs_sampled=len(unique),
        relocation_supports_comparison=possibility >= MIN_ORDERED
        and len(unique) >= MIN_UNORDERED_DRAWS,
        relocation_removed_row_overlap_median=float(np.median(overlap)),
    )
    return stats, packed(observed), relocated, fixed


def prepare(lock, lock_sha, geometry_dir, destination):
    pins = lock["source_sha256"]
    receipt = prior.read(
        geometry_dir / "coverage-receipt.private.json",
        pins["coordinate_only_coverage_receipt"],
    )
    geom = prior.pinned(
        geometry_dir / "exact_mask_geometry_no_outcomes.private.npz",
        pins["coordinate_only_geometry_and_mask_payload"],
    )
    assert len(receipt["coverage"]) == 12 and all(
        row["uncovered"] == 0 for row in receipt["coverage"]
    )
    old = prior.read(
        REPORT / "e258-contiguous-adverse-layout-lock.json",
        pins["e258_candidate_geometry_and_input_lock"],
    )
    assert (
        WIDTH in old["candidate_scales_um"]
        and lock["control_draws_per_supported_bag"] == DRAWS
    )
    prior.pinned(
        REPORT / "e135-stable-rescue-mask-replay.json",
        pins["e135_original_strict_rule_receipt"],
    )
    members = {}
    support = []
    with np.load(geom, allow_pickle=False) as archive:
        for i in range(12):
            tag = f"p{i}"
            source = [archive[tag + "_" + k] for k in ("xy", "mpp", "tissue", "mask")]
            info, original, relocation, fixed = make_plan(
                *source,
                old["tissue_score_band_upper_endpoints"],
                np.random.SeedSequence([lock["control_seed"], i]),
            )
            assert info["original_tiles"] == receipt["coverage"][i]["original_tiles"]
            support.append(info)
            members.update(
                {
                    f"{tag}_original": original,
                    f"{tag}_relocation": relocation,
                    f"{tag}_fixed": fixed,
                }
            )
    meta = {
        "lock_sha256": lock_sha,
        "coordinate_stage_sha256": prior.sha(geom),
        "support": support,
        "selection_used_assignment_labels_or_model_scores": False,
        "worker_sha256": prior.sha(Path(__file__)),
    }
    with destination.open("xb") as stream:
        np.savez_compressed(
            stream,
            **members,
            meta=np.asarray(json.dumps(meta, sort_keys=True, allow_nan=False)),
        )
    print(
        json.dumps(
            {
                "plan_sha256": prior.sha(destination),
                "bags": len(support),
                "bags_with_pair": sum(x["pair_selected"] for x in support),
                "bags_with_supported_relocated_control": sum(
                    x["relocation_supports_comparison"] for x in support
                ),
                "lowest_ordered_alternative_count": min(
                    x["exact_ordered_alternative_pairs"] for x in support
                ),
            }
        )
    )


def apply_direct(removed, x, w, b):
    mean = x[~removed].mean(axis=0, dtype="float64")
    return float(mean.astype("float32").astype("float64") @ w + b), float(mean @ w + b)


def apply_controls(payload, n, k, centered, uncast, base, rounded_bound, row, obs):
    if not len(payload):
        return None
    bitset = np.unpackbits(payload, count=n, axis=1, bitorder="little")
    assert np.all(bitset.sum(axis=1) == k) and len(bitset) == DRAWS
    simulated = uncast - bitset.astype("float64") @ centered / (n - k)
    direction = row["sign"]
    signs = (simulated >= 0) == (direction > 0)
    near = np.flatnonzero(abs(simulated) <= rounded_bound + TOL)
    checks = np.unique(np.r_[near, np.linspace(0, len(bitset) - 1, 7, dtype="int64")])
    max_direct = 0.0
    for j in checks:
        direct, affine = apply_direct(
            bitset[j].astype(bool), row["x"], row["w"], row["b"]
        )
        assert (
            abs(affine - simulated[j]) <= TOL and abs(direct - affine) <= rounded_bound
        )
        max_direct = max(max_direct, abs(affine - simulated[j]))
        signs[j] = (direct >= 0) == (direction > 0)
    margin = direction * (simulated - base)
    obs_move = direction * (obs - base)
    return {
        "draws": DRAWS,
        "correct_signs": int(signs.sum()),
        "signed_shift_percentiles_025_median_975": np.quantile(
            margin, [0.025, 0.50, 0.975]
        ).tolist(),
        "observed_signed_move_minus_matched_mean": float(obs_move - margin.mean()),
        "matched_draws_at_least_observed_signed_move": int((margin >= obs_move).sum()),
        "near_zero_direct_rechecks": len(near),
        "max_sampled_affine_vs_original_vector_error": max_direct,
    }


def check_row(row, geometry, plan, tag, e221, support):
    x, w, b, y, sign = (row[k] for k in ("x", "w", "b", "reference", "sign"))
    n = len(x)
    for cached, real in (
        ("xy", row["xy"]),
        ("mpp", row["mpp"]),
        ("tissue", row["score"]),
    ):
        assert np.array_equal(geometry[f"{tag}_{cached}"], np.asarray(real))
    removed = np.unpackbits(plan[f"{tag}_original"], count=n, bitorder="little").astype(
        bool
    )
    k = int(removed.sum())
    assert k == sum(support["reject_count_each_window"]) and 0 <= k < n
    base, unrounded = apply_direct(np.zeros(n, dtype=bool), x, w, b)
    assert abs(base - row["baseline"]) <= TOL
    observed, actual_affine = apply_direct(removed, x, w, b)
    projected = x @ w
    centered = projected - projected.mean()
    assert np.max(abs(centered - (row["z"] - row["z"].mean()))) <= TOL
    error = abs(actual_affine - unrounded + math.fsum(centered[removed]) / (n - k))
    assert error <= TOL
    bound = e221.numeric_bound_fp32(x, w, b)
    assert abs(observed - actual_affine) <= bound
    results = {
        name: apply_controls(
            plan[f"{tag}_{name}"], n, k, centered, unrounded, base, bound, row, observed
        )
        for name in ("relocation", "fixed")
    }
    assert results["fixed"] is not None or not k
    started = (base >= 0) == (sign > 0)
    ended = (observed >= 0) == (sign > 0)
    return {
        "original_correct": started,
        "observed_correct": ended,
        "observed_removed_rows": k,
        "retained_fraction": 1 - k / n,
        "signed_intact_margin": sign * base,
        "signed_observed_margin": sign * observed,
        "signed_index_change": sign * (observed - base),
        "absolute_index_error_change": abs(observed - y) - abs(base - y),
        "observed_direct_affine_parity_error": error,
        "mask_selection_support": support,
        "controls": results,
    }


def summarize(rows):
    def stats(x):
        return (
            {"n": len(x), "min": min(x), "median": float(np.median(x)), "max": max(x)}
            if x
            else {"n": 0}
        )

    effects = {}
    for name in ("relocation", "fixed"):
        eligible = [
            r
            for r in rows
            if r["controls"][name] is not None
            and (
                name != "relocation"
                or r["mask_selection_support"]["relocation_supports_comparison"]
            )
        ]
        wrong = [r for r in eligible if not r["original_correct"]]
        correct = [r for r in eligible if r["original_correct"]]
        effects[name] = {
            "bags_with_any_control": sum(r["controls"][name] is not None for r in rows),
            "bags_with_informative_control": len(eligible),
            "initially_wrong_in_matched_subset": len(wrong),
            "initially_correct_in_matched_subset": len(correct),
            "observed_corrections_in_matched_subset": sum(
                r["observed_correct"] for r in wrong
            ),
            "observed_introduced_errors_in_matched_subset": sum(
                not r["observed_correct"] for r in correct
            ),
            "control_draw_corrections": sum(
                r["controls"][name]["correct_signs"] for r in wrong
            ),
            "control_draw_correction_denominator": len(wrong) * DRAWS,
            "control_draw_introduced_errors": sum(
                DRAWS - r["controls"][name]["correct_signs"] for r in correct
            ),
            "control_draw_introduced_error_denominator": len(correct) * DRAWS,
            "observed_minus_control_mean_signed_index_change": stats(
                [
                    r["controls"][name]["observed_signed_move_minus_matched_mean"]
                    for r in eligible
                ]
            ),
            "bags_above_matched_97p5_percentile": sum(
                r["signed_index_change"]
                > r["controls"][name]["signed_shift_percentiles_025_median_975"][2]
                for r in eligible
            ),
        }
    return {
        "bags": len(rows),
        "bags_with_selected_pairs": sum(
            r["mask_selection_support"]["pair_selected"] for r in rows
        ),
        "observed_corrected": sum(
            not r["original_correct"] and r["observed_correct"] for r in rows
        ),
        "observed_introduced_errors": sum(
            r["original_correct"] and not r["observed_correct"] for r in rows
        ),
        "median_retained_fraction_and_range": stats(
            [r["retained_fraction"] for r in rows]
        ),
        "removed_row_count": stats([r["observed_removed_rows"] for r in rows]),
        "original_signed_index_margin": stats(
            [r["signed_intact_margin"] for r in rows]
        ),
        "observed_signed_index_margin": stats(
            [r["signed_observed_margin"] for r in rows]
        ),
        "signed_index_change": stats([r["signed_index_change"] for r in rows]),
        "absolute_index_error_change": stats(
            [r["absolute_index_error_change"] for r in rows]
        ),
        "eligible_2mm_windows": stats(
            [r["mask_selection_support"]["eligible_2mm_windows"] for r in rows]
        ),
        "exact_ordered_alternative_pairs": stats(
            [
                r["mask_selection_support"]["exact_ordered_alternative_pairs"]
                for r in rows
            ]
        ),
        "median_shared_removed_fraction_for_relocated_controls": stats(
            [
                r["mask_selection_support"]["relocation_removed_row_overlap_median"]
                for r in rows
                if r["mask_selection_support"]["relocation_removed_row_overlap_median"]
                is not None
            ]
        ),
        "matched_region_comparisons": effects,
    }


def score(lock, lock_sha, geometry_dir, plan, plan_sha, output):
    pins = lock["source_sha256"]
    old = prior.read(
        REPORT / "e258-contiguous-adverse-layout-lock.json",
        pins["e258_candidate_geometry_and_input_lock"],
    )
    values = old["source_sha256"]
    e221 = prior.load_worker(
        prior.E221, values["e221_float32_bound_worker"], "e265_original_rounding_bound"
    )
    e193 = prior.load_worker(
        prior.E193, values["e193_complete_bag_reader"], "e265_original_complete_bags"
    )
    inputs = prior.read(
        REPORT / "e193-fixed-tissue-removal-bands-lock.json", values["e193_input_lock"]
    )["inputs_sha256"]
    cohort = defaultdict(list)
    geom_path = prior.pinned(
        geometry_dir / "exact_mask_geometry_no_outcomes.private.npz",
        pins["coordinate_only_geometry_and_mask_payload"],
    )
    with (
        np.load(prior.pinned(plan, plan_sha), allow_pickle=False) as frozen,
        np.load(geom_path, allow_pickle=False) as geometry,
        threadpool_limits(limits=2, user_api="blas"),
    ):
        meta = json.loads(str(frozen["meta"].item()))
        assert meta["lock_sha256"] == lock_sha and meta[
            "coordinate_stage_sha256"
        ] == prior.sha(geom_path)
        assert (
            meta["worker_sha256"] == prior.sha(Path(__file__))
            and not meta["selection_used_assignment_labels_or_model_scores"]
        )
        for phase, reader in enumerate((e193.training_inputs, e193.archived_inputs)):
            for i, bag in enumerate(reader(inputs)):
                ordinal = phase * 6 + i
                row = check_row(
                    bag, geometry, frozen, f"p{ordinal}", e221, meta["support"][ordinal]
                )
                panel = (
                    "grouped_training_oof_misses"
                    if phase == 0
                    else "reused_archive_controls"
                    if row["original_correct"]
                    else "reused_archive_misses"
                )
                cohort[panel].append(row)
    assert {k: len(v) for k, v in cohort.items()} == {
        "grouped_training_oof_misses": 6,
        "reused_archive_controls": 3,
        "reused_archive_misses": 3,
    }
    result = {
        "experiment": "E265",
        "lock_sha256": lock_sha,
        "worker_sha256": prior.sha(Path(__file__)),
        "blind_mask_and_control_plan_sha256": plan_sha,
        "panels": {k: summarize(v) for k, v in cohort.items()},
        "all_twelve_full_bags_have_both_masks": True,
        "held_out_test_rows": 0,
        "new_models_fitted": 0,
        "new_data_transfers": 0,
    }
    output.mkdir(mode=0o700, exist_ok=False)
    for name, data in (("aggregate.json", result), ("joined.private.json", cohort)):
        with (output / name).open("x") as out:
            out.write(
                json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
    print(
        json.dumps(
            {
                "groups": len(cohort),
                "bags": sum(map(len, cohort.values())),
                "plan_sha256": plan_sha,
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "score"))
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--geometry-dir", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    lock = prior.read(
        REPORT / "e265-mask-only-localization-lock.json", args.lock_sha256
    )
    pins = lock["source_sha256"]
    prior.pinned(Path(prior.__file__), pins["e258_physical_geometry_worker"])
    prior.pinned(
        Path("scripts/ml/audit_e262_disjoint_fields.py"),
        pins["existing_disjoint_geometry_worker"],
    )
    os.umask(0o077)
    if args.mode == "prepare":
        assert args.plan_sha256 is None and args.output is None
        prepare(lock, args.lock_sha256, args.geometry_dir, args.plan)
    else:
        if not args.plan_sha256 or args.output is None:
            parser.error(
                "score requires the previously sealed plan hash and a new output directory"
            )
        score(
            lock,
            args.lock_sha256,
            args.geometry_dir,
            args.plan,
            args.plan_sha256,
            args.output,
        )


if __name__ == "__main__":
    main()
