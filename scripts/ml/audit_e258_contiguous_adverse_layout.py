"""Bound the sign change from removing one contiguous archived CM5 field."""

import argparse
import hashlib
import importlib.util
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits


REPORT = Path("outputs/mask-error-driven-loop-20261205")
E193 = Path("/private/tmp/e193-tissue-band-replay.3ZLNZ6rs/replay.py")
E221 = Path("/private/tmp/e221-block-constrained-ceiling.LwEJw81n/replay.py")
FOOTPRINT = 224
STRIDE = 112
TOL = 1e-10
GEOMETRY_TOL = 1e-8


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def pinned(path, expected):
    if path.is_symlink() or sha(path) != expected:
        raise ValueError(f"Locked source differs: {path.name}")
    return path


def read(path, expected):
    return json.loads(pinned(path, expected).read_bytes())


def load_worker(path, expected, alias):
    spec = importlib.util.spec_from_file_location(alias, pinned(path, expected))
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    return worker


class Lattice:
    def __init__(self, xy, mpp):
        assert xy.ndim == 2 and xy.shape[1] == 2 and len(xy) > 1
        assert np.issubdtype(xy.dtype, np.integer) and np.all(xy >= 0)
        assert np.array_equal(np.lexsort((xy[:, 1], xy[:, 0])), np.arange(len(xy)))
        local = xy - xy.min(axis=0)
        assert not np.any(local % STRIDE) and len(np.unique(xy, axis=0)) == len(xy)
        self.xy = xy
        self.mpp = np.asarray(mpp, dtype="float64")
        assert self.mpp.shape == (2,) and np.all(self.mpp > 0)
        self.grid = local // STRIDE
        self.extent = self.grid.max(axis=0) + 1
        self.centers_um = (local + FOOTPRINT / 2) * self.mpp
        self.canvas_um = (local.max(axis=0) + FOOTPRINT) * self.mpp
        self.footprint_lo = local * self.mpp
        self.footprint_hi = (local + FOOTPRINT) * self.mpp
        self.ones = self.prefix(np.ones(len(xy), dtype="float64"))

    def prefix(self, values):
        image = np.zeros(tuple(self.extent[::-1] + 1), dtype="float64")
        image[self.grid[:, 1] + 1, self.grid[:, 0] + 1] = values
        np.cumsum(image, axis=0, out=image)
        np.cumsum(image, axis=1, out=image)
        return image

    @staticmethod
    def sum_in(image, lo, hi):
        left, top = lo.T
        right, bottom = hi.T
        return (
            image[bottom, right]
            - image[top, right]
            - image[bottom, left]
            + image[top, left]
        )

    def candidates(self, width):
        half = width / 2
        # A lattice displacement is allowed only if both edges of the tile fit.
        max_displacement = np.floor(
            (half + GEOMETRY_TOL) / (self.mpp * STRIDE) - FOOTPRINT / (2 * STRIDE)
        ).astype("int64")
        if np.any(max_displacement < 0):
            return None
        locations = np.flatnonzero(
            (
                (self.centers_um >= half - GEOMETRY_TOL)
                & (self.centers_um <= self.canvas_um - half + GEOMETRY_TOL)
            ).all(axis=1)
        )
        lo = self.grid[locations] - max_displacement
        hi = self.grid[locations] + max_displacement + 1
        assert np.all(lo >= 0) and np.all(hi <= self.extent)
        counts = self.sum_in(self.ones, lo, hi).astype("int64")
        keep = (counts > 0) & (counts < len(self.xy))
        if not keep.any():
            return None
        return locations[keep], lo[keep], hi[keep], counts[keep]

    def direct_membership(self, location, width):
        anchor = self.centers_um[location]
        return (
            (self.footprint_lo >= anchor - width / 2 - GEOMETRY_TOL)
            & (self.footprint_hi <= anchor + width / 2 + GEOMETRY_TOL)
        ).all(axis=1)

    def shifts(self, image, plan):
        _, lo, hi, counts = plan
        return -self.sum_in(image, lo, hi) / (len(self.xy) - counts)


def correct_side(orientation, sign):
    return orientation >= 0 if sign > 0 else orientation > 0


def null_reselected(lattice, scores, bands, plans, n, seed):
    out = np.full((n, len(plans)), np.nan, dtype="float64")
    rng = np.random.default_rng(seed)
    for i in range(n):
        shuffled = scores.copy()
        for band in bands:
            shuffled[band] = rng.permutation(scores[band])
        prefix = lattice.prefix(shuffled)
        for j, plan in enumerate(plans):
            if plan is not None:
                out[i, j] = np.max(lattice.shifts(prefix, plan))
    return out


def direct_witness(
    lattice, plan, shifts, width, row, centered, cutoff_bound, e221, *, favorable
):
    locations, _, _, counts = plan
    objective = shifts if favorable else -shifts
    # Resolve numerical prefix ties with the independently enumerated oriented score sum.
    close = np.flatnonzero(objective >= objective.max() - TOL)
    tied = []
    for i in close:
        removed = lattice.direct_membership(locations[i], width)
        assert int(removed.sum()) == counts[i]
        exact = -math.fsum(centered[removed]) / int((~removed).sum())
        assert abs(float(shifts[i]) - exact) <= TOL
        tied.append((exact if favorable else -exact, -int(i), removed))
    _, ordinal, removed = max(tied, key=lambda x: (x[0], x[1]))
    i = -ordinal
    embedding, w, b, sign = (row[k] for k in ("x", "w", "b", "sign"))
    retained = embedding[~removed].mean(axis=0, dtype="float64")
    uncased_prediction = float(retained @ w + b)
    prediction = float(retained.astype("float32").astype("float64") @ w + b)
    base = float(embedding.mean(axis=0, dtype="float64") @ w + b)
    exact = -math.fsum(centered[removed]) / int((~removed).sum())
    assert abs(sign * (uncased_prediction - base) - exact) <= TOL
    assert abs(prediction - uncased_prediction) <= cutoff_bound
    # Ensure sign claims remain exact even if float32 changes the rounded winner.
    oriented_after = sign * base + shifts
    outcome_correct = e221.same_sign(prediction, sign)
    exact_certification = outcome_correct if favorable else not outcome_correct
    if not exact_certification:
        contender = np.flatnonzero(
            (oriented_after >= -cutoff_bound)
            if favorable
            else (oriented_after <= cutoff_bound)
        )
        for j in contender:
            mask = lattice.direct_membership(locations[j], width)
            assert int(mask.sum()) == counts[j]
            mean = embedding[~mask].mean(axis=0, dtype="float64").astype("float32")
            raw = float(mean.astype("float64") @ w + b)
            if e221.same_sign(raw, sign) == favorable:
                exact_certification = True
                break
    dose = int(removed.sum())
    gap = -sign * row["baseline"]
    gain = sign * (prediction - row["baseline"])
    continuous_gap = -sign * base
    required = None
    if favorable and continuous_gap > 0 and exact >= continuous_gap and exact > 0:
        dropped_sum = exact * (len(centered) - dose)
        required = (
            continuous_gap * len(centered) / (dropped_sum + continuous_gap * dose)
        )
        assert 0 < required <= 1 + TOL
        weight = np.ones(len(centered), dtype="float64")
        weight[removed] -= min(required, 1.0)
        at_zero = float(np.average(embedding, axis=0, weights=weight) @ w + b)
        assert abs(at_zero) <= TOL
    return {
        "observed_window_matches_recorded_sign": bool(outcome_correct),
        "any_window_certified": bool(exact_certification),
        "observed_removed_tiles": dose,
        "observed_removed_share": dose / len(centered),
        "signed_shift_original_pool": gain,
        "shift_fraction_of_required_gap": (gain / gap) if gap > 0 else None,
        "remaining_oriented_gap_to_zero": max(0.0, gap - gain) if gap > 0 else None,
        "required_fractional_window_weight_reduction_if_reachable": required,
        "float32_vs_affine_rounding_difference": abs(prediction - uncased_prediction),
        "exact_score_arithmetic_error": abs(sign * (uncased_prediction - base) - exact),
        "scan_vs_direct_affine_gain_difference": abs(shifts[i] - exact),
    }


def replay(row, lock, e221, seed):
    mpp = np.asarray(row["mpp"], dtype="float64")
    lattice = Lattice(row["xy"], mpp)
    x, w, b, sign = (row[k] for k in ("x", "w", "b", "sign"))
    raw_tissue = row["score"]
    assert len(raw_tissue) == len(x) == len(lattice.xy) and np.all(
        (raw_tissue > 0.25) & (raw_tissue <= 1)
    )
    band_id = np.searchsorted(
        lock["tissue_score_band_upper_endpoints"], raw_tissue, side="left"
    )
    bands = [np.flatnonzero(band_id == tag) for tag in range(4)]
    original = x.mean(axis=0, dtype="float64")
    raw_base = float(original @ w + b)
    pooled_base = float(original.astype("float32").astype("float64") @ w + b)
    assert abs(pooled_base - row["baseline"]) <= TOL
    raw = x @ w
    centered = sign * (raw - raw.mean())
    assert np.max(np.abs(centered - sign * (row["z"] - row["z"].mean()))) <= TOL
    checked_rounding = e221.numeric_bound_fp32(x, w, b)
    observed_image = lattice.prefix(centered)
    scales = lock["candidate_scales_um"]
    plans = [lattice.candidates(scale) for scale in scales]
    shuffled = null_reselected(
        lattice, centered, bands, plans, lock["null_draws"], seed
    )
    initial_wrong = not e221.same_sign(pooled_base, sign)
    gap = -sign * pooled_base if initial_wrong else None
    all_null_cross = np.zeros(lock["null_draws"], dtype=bool)
    out = {}
    for j, (width, plan) in enumerate(zip(scales, plans, strict=True)):
        values = shuffled[:, j]
        if plan is None:
            out[str(width)] = {
                "eligible_windows": 0,
                "null_crossings": 0 if initial_wrong else None,
            }
            continue
        shifts = lattice.shifts(observed_image, plan)
        assert np.isfinite(values).all() and np.isfinite(shifts).all()
        for i in np.linspace(0, len(shifts) - 1, min(len(shifts), 16), dtype="int64"):
            removed = lattice.direct_membership(plan[0][i], width)
            assert int(removed.sum()) == plan[3][i]
            direct = -math.fsum(centered[removed]) / int((~removed).sum())
            assert abs(shifts[i] - direct) <= TOL
        favorable = direct_witness(
            lattice,
            plan,
            shifts,
            width,
            row,
            centered,
            checked_rounding,
            e221,
            favorable=True,
        )
        if initial_wrong:
            null_cross = correct_side(sign * raw_base + values, sign)
            all_null_cross |= null_cross
            count = int(null_cross.sum())
        else:
            count = None
        out[str(width)] = {
            "eligible_windows": len(shifts),
            "original_max_affine_signed_gain": float(shifts.max()),
            "original_window": favorable,
            "null_crossings": count,
            "null_near_rounding_boundary": int(
                (abs(sign * raw_base + values) <= checked_rounding).sum()
            )
            if initial_wrong
            else None,
            "null_reselected_max_median_p95": np.quantile(values, [0.5, 0.95]).tolist(),
            "original_max_above_null_95th_percentile": bool(
                shifts.max() > np.quantile(values, 0.95)
            ),
        }
        if not initial_wrong:
            out[str(width)]["original_worst_window"] = direct_witness(
                lattice,
                plan,
                shifts,
                width,
                row,
                centered,
                checked_rounding,
                e221,
                favorable=False,
            )
    sensible = [a["original_window"] for a in out.values() if a["eligible_windows"]]
    max_gain = max((a["signed_shift_original_pool"] for a in sensible), default=None)
    attenuation = [
        a["required_fractional_window_weight_reduction_if_reachable"]
        for a in sensible
        if a["required_fractional_window_weight_reduction_if_reachable"] is not None
    ]
    harms = [
        a["original_worst_window"]["signed_shift_original_pool"]
        for a in out.values()
        if "original_worst_window" in a
    ]
    return {
        "stratum": row["stratum"],
        "tiles": len(x),
        "original_sign_wrong": initial_wrong,
        "original_required_move_to_zero": gap,
        "maximum_observed_signed_index_gain": max_gain,
        "maximum_observed_fraction_of_required_move": max_gain / gap
        if initial_wrong and gap and max_gain is not None
        else None,
        "remaining_gap_after_best_registered_window": max(0.0, gap - max_gain)
        if gap is not None and max_gain is not None
        else gap,
        "minimum_fractional_window_attenuation_for_zero": min(attenuation)
        if attenuation
        else None,
        "maximum_adverse_signed_shift_for_original_correct_control": min(harms)
        if harms
        else None,
        "observed_any_corrective_crossing": initial_wrong
        and any(a["any_window_certified"] for a in sensible),
        "observed_any_introduced_wrong_sign": not initial_wrong
        and any(
            a["original_worst_window"]["any_window_certified"]
            for a in out.values()
            if a["eligible_windows"]
        ),
        "null_any_scale_crossings": int(all_null_cross.sum())
        if initial_wrong
        else None,
        "max_observed_float32_rounding_allowance": checked_rounding,
        "original_intact_float32_score_error": abs(pooled_base - row["baseline"]),
        "scales": out,
    }


def summarize(rows, scales, draws):
    def sequence(accessor, entries=rows):
        return [v for row in entries if (v := accessor(row)) is not None]

    def summary(values):
        return (
            {
                "n": len(values),
                "median": float(np.median(values)),
                "min": min(values),
                "max": max(values),
            }
            if values
            else {"n": 0}
        )

    sizes = {}
    for width in scales:
        key = str(width)
        full = [row["scales"][key] for row in rows]
        active = [a for a in full if a["eligible_windows"]]
        wrong = [row["scales"][key] for row in rows if row["original_sign_wrong"]]
        sizes[key] = {
            "all_slides": len(full),
            "slides_with_any_eligible_window": len(active),
            "slides_with_strictly_helpful_best_window": sum(
                a["original_window"]["signed_shift_original_pool"] > TOL for a in active
            ),
            "all_eligible_windows_across_slides": sum(
                a["eligible_windows"] for a in active
            ),
            "slide_best_signed_gain": summary(
                [a["original_window"]["signed_shift_original_pool"] for a in active]
            ),
            "slide_best_window_removed_tile_share": summary(
                [a["original_window"]["observed_removed_share"] for a in active]
            ),
            "slides_above_reselected_null_95th_percentile": sum(
                a["original_max_above_null_95th_percentile"] for a in active
            ),
            "observed_exact_corrective_crossing_count": sum(
                a["eligible_windows"] > 0
                and a["original_window"]["any_window_certified"]
                for a in wrong
            ),
            "wrong_sign_null_crossing_draws": sum(a["null_crossings"] for a in wrong),
            "wrong_sign_null_draw_denominator": draws * len(wrong),
            "wrong_sign_null_near_rounding_boundary": sum(
                a.get("null_near_rounding_boundary", 0) for a in wrong
            ),
        }
    return {
        "slides": len(rows),
        "originally_wrong": sum(row["original_sign_wrong"] for row in rows),
        "with_exact_observed_corrective_crossing_any_locked_scale": sum(
            row["observed_any_corrective_crossing"] for row in rows
        ),
        "with_exact_observed_introduced_wrong_sign_any_locked_scale": sum(
            row["observed_any_introduced_wrong_sign"] for row in rows
        ),
        "observed_required_move_to_zero_index_units": summary(
            sequence(lambda row: row["original_required_move_to_zero"])
        ),
        "observed_best_signed_index_gain_any_scale": summary(
            sequence(lambda row: row["maximum_observed_signed_index_gain"])
        ),
        "observed_fraction_of_required_index_change_covered": summary(
            sequence(lambda row: row["maximum_observed_fraction_of_required_move"])
        ),
        "remaining_gap_after_best_registered_window": summary(
            sequence(lambda row: row["remaining_gap_after_best_registered_window"])
        ),
        "minimum_fractional_window_attenuation_for_zero_if_reachable": summary(
            sequence(lambda row: row["minimum_fractional_window_attenuation_for_zero"])
        ),
        "maximum_adverse_signed_shift_for_original_correct_control": summary(
            sequence(
                lambda row: row[
                    "maximum_adverse_signed_shift_for_original_correct_control"
                ]
            )
        ),
        "null_crossing_draws_any_locked_scale": sum(
            sequence(lambda row: row["null_any_scale_crossings"])
        ),
        "null_any_scale_denominator": draws
        * sum(row["original_sign_wrong"] for row in rows),
        "slides_with_any_simulated_corrective_crossing": sum(
            n > 0 for n in sequence(lambda row: row["null_any_scale_crossings"])
        ),
        "by_field_size_um": sizes,
    }


def smoke():
    xy = np.array(
        [(x * STRIDE, y * STRIDE) for x in range(9) for y in range(9) if (x + y) % 3]
    )
    lattice = Lattice(xy, [0.91, 1.03])
    values = np.linspace(-2, 2, len(xy))
    plan = lattice.candidates(500)
    shifts = lattice.shifts(lattice.prefix(values), plan)
    brute = []
    for i, count in zip(plan[0], plan[3], strict=True):
        remove = lattice.direct_membership(i, 500)
        assert remove.sum() == count
        brute.append(-math.fsum(values[remove]) / int((~remove).sum()))
    np.testing.assert_allclose(shifts, brute, atol=TOL, rtol=0)
    assert lattice.candidates(200) is None and lattice.candidates(10000) is None
    simulated = null_reselected(
        lattice, values, [np.array([i]) for i in range(len(values))], [plan], 5, 1
    )
    np.testing.assert_allclose(simulated[:, 0], np.max(brute), atol=TOL, rtol=0)
    assert correct_side(0, 1) and not correct_side(0, -1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lock = read(REPORT / "e258-contiguous-adverse-layout-lock.json", args.lock_sha256)
    pins = lock["source_sha256"]
    input_lock = read(
        REPORT / "e193-fixed-tissue-removal-bands-lock.json", pins["e193_input_lock"]
    )
    prior = read(
        REPORT / "e221-block-constrained-ceiling-lock.json", pins["e221_prior_lock"]
    )
    assert (
        pins["e193_complete_bag_reader"]
        == prior["inputs_sha256"]["E193_exact_existing_complete_bag_input_reader"]
    )
    e221 = load_worker(
        E221, pins["e221_float32_bound_worker"], "e258_e221_rounding_check"
    )
    e193 = load_worker(
        E193, pins["e193_complete_bag_reader"], "e258_e193_complete_bags"
    )
    smoke()
    rows = defaultdict(list)
    observed = []
    with threadpool_limits(limits=2, user_api="blas"):
        for panel, source in enumerate((e193.training_inputs, e193.archived_inputs)):
            for i, bag in enumerate(source(input_lock["inputs_sha256"])):
                row = replay(
                    bag,
                    lock,
                    e221,
                    np.random.SeedSequence([lock["null_seed"], panel, i]),
                )
                record = (
                    "selected_grouped_training_oof_misses"
                    if panel == 0
                    else "reused_archive_positive_misses"
                    if row["original_sign_wrong"]
                    else "reused_archive_positive_controls"
                )
                rows[record].append(row)
                observed.append(row)
    assert len(observed) == 12 and {k: len(v) for k, v in rows.items()} == {
        "selected_grouped_training_oof_misses": 6,
        "reused_archive_positive_misses": 3,
        "reused_archive_positive_controls": 3,
    }
    assert all(
        r["original_sign_wrong"] for r in rows["selected_grouped_training_oof_misses"]
    )
    assert (
        sum(a["tiles"] for a in rows["selected_grouped_training_oof_misses"]) == 51617
    )
    assert (
        sum(
            a["tiles"]
            for k, v in rows.items()
            if k.startswith("reused_archive")
            for a in v
        )
        == 51372
    )
    result = {
        "experiment": "E258",
        "lock_sha256": args.lock_sha256,
        "worker_sha256": sha(Path(__file__)),
        "panels": {
            k: summarize(a, lock["candidate_scales_um"], lock["null_draws"])
            for k, a in rows.items()
        },
        "fixed_head_check": {
            "maximum_intact_score_error": max(
                row["original_intact_float32_score_error"] for row in observed
            ),
            "maximum_winner_direct_raw_affine_parity_error": max(
                a["original_window"]["exact_score_arithmetic_error"]
                for row in observed
                for a in row["scales"].values()
                if a["eligible_windows"]
            ),
            "maximum_uniform_rounding_bound": max(
                row["max_observed_float32_rounding_allowance"] for row in observed
            ),
        },
        "new_model_fits": 0,
        "new_tile_transfers": 0,
        "held_test_rows": 0,
        "synthetic_footprint_and_same_candidate_null_check_passed": True,
    }
    os.umask(0o077)
    args.output.mkdir(mode=0o700, exist_ok=False)
    for name, value in (("aggregate.json", result), ("panels.private.json", rows)):
        with (args.output / name).open("x") as handle:
            handle.write(
                json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
    print(
        json.dumps(
            {
                "archived_bags": 6,
                "training_oof_bags": 6,
                "candidate_scales": len(lock["candidate_scales_um"]),
            }
        )
    )


if __name__ == "__main__":
    main()
