"""Check exact fixed-head sign feasibility after two disjoint native L2 fields."""

import argparse
import json
import math
import os
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import audit_e258_contiguous_adverse_layout as e258


E258_PRIVATE = Path(
    "/private/tmp/e258-contiguous-adverse-layout.5iGtyNOm/verified/panels.private.json"
)
REPORT = e258.REPORT
WIDTH = 2000
TOL = e258.TOL
GEOMETRY_TOL = e258.GEOMETRY_TOL


class RectanglePairs:
    def __init__(self, lo, hi, counts, n):
        assert lo.shape == hi.shape == (len(counts), 2)
        assert np.all(hi > lo) and np.all(counts > 0) and np.all(counts < n)
        self.axes = []
        # If any two counts can exhaust the bag, there are at most twice the
        # maximum occupied 2-mm window's tile count candidate anchors.
        self.short_bag_pairs = None
        if 2 * counts.max(initial=0) >= n:
            pairs = []
            for i, j in combinations(range(len(counts)), 2):
                if counts[i] + counts[j] < n and (
                    np.any(hi[i] <= lo[j] + GEOMETRY_TOL)
                    or np.any(hi[j] <= lo[i] + GEOMETRY_TOL)
                ):
                    pairs.append((i, j))
            self.short_bag_pairs = np.array(pairs, dtype="int64").reshape(-1, 2)
        else:
            for dim in range(2):
                order = np.lexsort((np.arange(len(counts)), hi[:, dim]))
                stop = np.searchsorted(
                    hi[order, dim], lo[:, dim] + GEOMETRY_TOL, side="right"
                )
                right = np.flatnonzero(stop > 0)
                self.axes.append((order, right, stop[right] - 1))

    def best(self, masses, *, witness=False):
        if self.short_bag_pairs is not None:
            if not len(self.short_bag_pairs):
                return None, None
            sums = masses[self.short_bag_pairs].sum(axis=1)
            i = int(np.argmax(sums))
            return (
                (float(sums[i]), tuple(map(int, self.short_bag_pairs[i])))
                if witness
                else (float(sums[i]), None)
            )
        best, pair = None, None
        for order, right, prefix_end in self.axes:
            if not len(right):
                continue
            if not witness:
                value = float(
                    np.max(
                        np.maximum.accumulate(masses[order])[prefix_end] + masses[right]
                    )
                )
                best = value if best is None else max(best, value)
                continue
            prefix_argmax = np.empty(len(order), dtype="int64")
            champion = int(order[0])
            for i, j in enumerate(order):
                if masses[j] > masses[champion] or (
                    masses[j] == masses[champion] and j < champion
                ):
                    champion = int(j)
                prefix_argmax[i] = champion
            left = prefix_argmax[prefix_end]
            values = masses[left] + masses[right]
            value = float(values.max())
            if best is None or value >= best:
                tied = np.flatnonzero(values == value)
                choice = min(tuple(sorted((int(left[t]), int(right[t])))) for t in tied)
                if best is None or value > best or choice < pair:
                    best, pair = value, choice
        return best, pair

    def feasible_at_or_above(self, masses, threshold):
        if self.short_bag_pairs is not None:
            for i, j in self.short_bag_pairs[
                masses[self.short_bag_pairs].sum(axis=1) >= threshold
            ]:
                yield int(i), int(j)
            return
        for order, right, prefix_end in self.axes:
            if not len(right):
                continue
            upper = np.maximum.accumulate(masses[order])[prefix_end] + masses[right]
            for k in np.flatnonzero(upper >= threshold):
                j = right[k]
                before = order[: prefix_end[k] + 1]
                for i in before[masses[before] + masses[j] >= threshold]:
                    yield tuple(sorted((int(i), int(j))))


def pair_prediction(lattice, anchors, pair, embedding, weight, intercept):
    one, two = (lattice.direct_membership(anchors[i], WIDTH) for i in pair)
    assert not np.any(one & two)
    removed = one | two
    assert 0 < int(removed.sum()) < len(removed)
    mean = embedding[~removed].mean(axis=0, dtype="float64")
    raw = float(mean @ weight + intercept)
    pooled = float(mean.astype("float32").astype("float64") @ weight + intercept)
    return pooled, raw, removed, [int(one.sum()), int(two.sum())]


def one_window_sign(
    lattice, anchors, counts, masses, row, cutoff_bound, e221, direction
):
    x, w, b = (row[k] for k in ("x", "w", "b"))
    gap_mass = -direction * len(x) * float(x.mean(axis=0, dtype="float64") @ w + b)
    champion = int(np.argmax(masses))
    plausible = np.flatnonzero(masses >= gap_mass - len(x) * (cutoff_bound + TOL))
    candidates = [champion, *[int(j) for j in plausible if j != champion]]
    for j in candidates:
        removed = lattice.direct_membership(anchors[j], WIDTH)
        assert int(removed.sum()) == counts[j]
        mean = x[~removed].mean(axis=0, dtype="float64")
        affine = float(mean @ w + b)
        assert (
            abs(direction * affine - (masses[j] - gap_mass) / int((~removed).sum()))
            <= TOL
        )
        pooled = float(mean.astype("float32").astype("float64") @ w + b)
        assert abs(pooled - affine) <= cutoff_bound
        if e221.same_sign(pooled, direction):
            return True
    return False


def exact_witness(
    lattice,
    anchors,
    counts,
    geometry,
    masses,
    row,
    oriented_tiles,
    cutoff_bound,
    e221,
    direction,
):
    best, pair = geometry.best(masses, witness=True)
    if pair is None:
        return None
    x, w, b = (row[k] for k in ("x", "w", "b"))
    base = float(x.mean(axis=0, dtype="float64") @ w + b)
    n = len(x)
    predicted, raw, removed, per_square = pair_prediction(
        lattice, anchors, pair, x, w, b
    )
    assert per_square == [int(counts[i]) for i in pair]
    native_anchors = lattice.centers_um[anchors[list(pair)]]
    assert np.any(abs(native_anchors[0] - native_anchors[1]) >= WIDTH - GEOMETRY_TOL)
    exact_mass = -math.fsum(oriented_tiles[removed])
    assert abs(exact_mass - best) <= TOL * n
    numerator = direction * n * base + exact_mass
    assert abs(raw * direction - numerator / int((~removed).sum())) <= TOL
    assert abs(predicted - raw) <= cutoff_bound

    crossing = e221.same_sign(predicted, direction)
    confirmed_pair = pair if crossing else None
    candidates_rechecked = 0
    boundary = n * (cutoff_bound + TOL)
    decision_threshold = -direction * n * base
    if not crossing and best >= decision_threshold - boundary:
        inspected = {pair}
        for candidate in geometry.feasible_at_or_above(
            masses, decision_threshold - boundary
        ):
            if candidate in inspected:
                continue
            inspected.add(candidate)
            alternative, _, _, _ = pair_prediction(lattice, anchors, candidate, x, w, b)
            candidates_rechecked += 1
            if e221.same_sign(alternative, direction):
                crossing, confirmed_pair = True, candidate
                break

    attenuation = None
    if direction * base < 0 and exact_mass >= decision_threshold and exact_mass > 0:
        attenuation = decision_threshold / exact_mass
        weights = np.ones(n, dtype="float64")
        weights[removed] -= min(attenuation, 1.0)
        assert 0 < attenuation <= 1 + TOL
        assert abs(float(np.average(x, axis=0, weights=weights) @ w + b)) <= TOL
    return {
        "pair_candidate_ordinals": list(pair),
        "pair_removed_tiles": per_square,
        "total_removed_tiles": int(removed.sum()),
        "total_removed_share": int(removed.sum()) / n,
        "search_oriented_removed_affine_mass": best,
        "direct_original_pool_index": predicted,
        "direct_move_in_search_direction": direction * (predicted - row["baseline"]),
        "affine_zero_threshold_mass": decision_threshold,
        "minimum_fractional_weight_attenuation_of_chosen_union_for_zero": attenuation,
        "float32_sign_reachable": bool(crossing),
        "direct_verified_sign_witness_candidate_ordinals": None
        if confirmed_pair is None
        else list(confirmed_pair),
        "float32_boundary_candidates_directly_rechecked": candidates_rechecked,
        "retained_score_affine_error": abs(
            raw * direction - numerator / int((~removed).sum())
        ),
    }


def replay(row, lock, expected_one, e221, seed):
    lattice = e258.Lattice(row["xy"], row["mpp"])
    plan = lattice.candidates(WIDTH)
    x, w, b, sign = (row[k] for k in ("x", "w", "b", "sign"))
    n = len(x)
    assert n == expected_one["tiles"] and row["stratum"] == expected_one["stratum"]
    mean = x.mean(axis=0, dtype="float64")
    base = float(mean @ w + b)
    pooled_base = float(mean.astype("float32").astype("float64") @ w + b)
    assert abs(pooled_base - row["baseline"]) <= TOL
    original_wrong = not e221.same_sign(pooled_base, sign)
    existing = expected_one["scales"][str(WIDTH)]
    assert original_wrong == expected_one["original_sign_wrong"]
    gap = -sign * pooled_base if original_wrong else None
    if plan is None:
        assert existing["eligible_windows"] == 0
        return {
            "original_wrong": original_wrong,
            "one_windows": 0,
            "pair_supported": False,
            "gap": gap,
            "two_window_favorable": None,
            "two_window_adverse": None,
            "nulls": None,
            "original_one_window": existing,
            "one_window_additive_correction_or_control_damage": False,
        }
    anchors, lo, hi, counts = plan
    assert len(anchors) == existing["eligible_windows"]
    phy = lattice.centers_um[anchors]
    geometry = RectanglePairs(phy - WIDTH / 2, phy + WIDTH / 2, counts, n)
    raw = x @ w + b
    assert abs(raw.mean() - base) <= TOL
    assert np.max(abs(raw - raw.mean() - (row["z"] - row["z"].mean()))) <= TOL
    oriented = sign * raw
    masses = -lattice.sum_in(lattice.prefix(oriented), lo, hi)
    observed_single_gain = (masses + sign * base * counts) / (n - counts)
    np.testing.assert_allclose(
        observed_single_gain.max(),
        existing["original_max_affine_signed_gain"],
        rtol=0,
        atol=TOL,
    )
    bound = e221.numeric_bound_fp32(x, w, b)
    verified_one_sign = one_window_sign(
        lattice,
        anchors,
        counts,
        masses if original_wrong else -masses,
        row,
        bound,
        e221,
        sign if original_wrong else -sign,
    )
    watched = existing["original_window" if original_wrong else "original_worst_window"]
    assert verified_one_sign == watched["any_window_certified"]
    witness = exact_witness(
        lattice, anchors, counts, geometry, masses, row, oriented, bound, e221, sign
    )
    adverse = (
        None
        if original_wrong
        else exact_witness(
            lattice,
            anchors,
            counts,
            geometry,
            -masses,
            row,
            -oriented,
            bound,
            e221,
            -sign,
        )
    )

    tissue = row["score"]
    assert len(tissue) == n and np.all((tissue > 0.25) & (tissue <= 1))
    band = np.searchsorted(
        lock["tissue_score_band_upper_endpoints"], tissue, side="left"
    )
    strata = [np.flatnonzero(band == tag) for tag in range(4)]
    rng = np.random.default_rng(seed)
    one, pairs, pair_adverse = [], [], []
    for _ in range(lock["null_draws"]):
        mapped = oriented.copy()
        for i in strata:
            mapped[i] = rng.permutation(oriented[i])
        weight = -lattice.sum_in(lattice.prefix(mapped), lo, hi)
        one.append(float(np.max((weight + sign * base * counts) / (n - counts))))
        if witness is not None:
            pairs.append(geometry.best(weight)[0])
        if adverse is not None:
            pair_adverse.append(geometry.best(-weight)[0])
    np.testing.assert_allclose(
        np.quantile(one, [0.5, 0.95]),
        existing["null_reselected_max_median_p95"],
        rtol=0,
        atol=TOL,
    )
    if original_wrong:
        assert (
            int(e258.correct_side(sign * base + np.array(one), sign).sum())
            == existing["null_crossings"]
        )

    def null_result(maxima, chosen, direction):
        if chosen is None:
            assert not maxima
            return None
        value = np.asarray(maxima)
        assert len(value) == lock["null_draws"] and np.isfinite(value).all()
        margins = direction * n * base + value
        baseline_wrong_in_direction = not e221.same_sign(pooled_base, direction)
        return {
            "additive_mass_median_p95": np.quantile(value, [0.5, 0.95]).tolist(),
            "original_pair_exceeds_reselected_p95": bool(
                chosen["search_oriented_removed_affine_mass"] > np.quantile(value, 0.95)
            ),
            "crossings_from_wrong_in_search_direction": int(
                e258.correct_side(margins, direction).sum()
            )
            if baseline_wrong_in_direction
            else None,
            "near_uniform_float32_boundary": int(
                (abs(margins) <= n * (bound + TOL)).sum()
            )
            if baseline_wrong_in_direction
            else None,
        }

    return {
        "original_wrong": original_wrong,
        "gap": gap,
        "one_windows": len(anchors),
        "pair_supported": witness is not None,
        "original_one_window": existing,
        "one_window_additive_correction_or_control_damage": verified_one_sign,
        "two_window_favorable": witness,
        "two_window_adverse": adverse,
        "nulls": {
            "favorable": null_result(pairs, witness, sign),
            "adverse": null_result(pair_adverse, adverse, -sign),
        },
    }


def summarize(rows, draws):
    def distribution(values):
        return (
            {
                "n": len(values),
                "min": min(values),
                "median": float(np.median(values)),
                "max": max(values),
            }
            if values
            else {"n": 0}
        )

    original_wrong = [r for r in rows if r["original_wrong"]]
    originally_correct = [r for r in rows if not r["original_wrong"]]
    favorable = [r["two_window_favorable"] for r in rows if r["two_window_favorable"]]
    adverse = [
        r["two_window_adverse"] for r in originally_correct if r["two_window_adverse"]
    ]
    exact_gain = [a["direct_move_in_search_direction"] for a in favorable]
    fractions = [
        r["two_window_favorable"]["direct_move_in_search_direction"] / r["gap"]
        for r in original_wrong
        if r["two_window_favorable"] and r["gap"] > 0
    ]
    single_gains = [
        r["original_one_window"]["original_window"]["signed_shift_original_pool"]
        for r in rows
        if r["one_windows"]
    ]
    improved_gain = [
        r["two_window_favorable"]["direct_move_in_search_direction"]
        - r["original_one_window"]["original_window"]["signed_shift_original_pool"]
        for r in rows
        if r["one_windows"] and r["two_window_favorable"]
    ]
    favored_null = [
        r["nulls"]["favorable"] for r in rows if r["nulls"] and r["nulls"]["favorable"]
    ]
    adverse_null = [
        r["nulls"]["adverse"]
        for r in originally_correct
        if r["nulls"] and r["nulls"]["adverse"]
    ]
    wrong_favorable_null = [
        r["nulls"]["favorable"]
        for r in original_wrong
        if r["nulls"] and r["nulls"]["favorable"]
    ]
    return {
        "bags": len(rows),
        "bags_wrong_under_original_head": len(original_wrong),
        "bags_with_an_eligible_disjoint_pair": len(favorable),
        "one_window_observed_corrections": sum(
            r["one_windows"] > 0
            and r["original_one_window"]["original_window"]["any_window_certified"]
            for r in original_wrong
        ),
        "one_window_observed_wrong_signs_introduced": sum(
            r["one_windows"] > 0
            and r["original_one_window"]["original_worst_window"][
                "any_window_certified"
            ]
            for r in originally_correct
        ),
        "one_window_additive_verified_corrections": sum(
            r["one_window_additive_correction_or_control_damage"]
            for r in original_wrong
        ),
        "one_window_additive_verified_wrong_signs_introduced": sum(
            r["one_window_additive_correction_or_control_damage"]
            for r in originally_correct
        ),
        "two_windows_observed_corrections": sum(
            r["two_window_favorable"] is not None
            and r["two_window_favorable"]["float32_sign_reachable"]
            for r in original_wrong
        ),
        "two_windows_observed_wrong_signs_introduced": sum(
            a["float32_sign_reachable"] for a in adverse
        ),
        "favorable_index_gain_one_2mm_window": distribution(single_gains),
        "favorable_index_gain_at_best_two_window_sign_mass": distribution(exact_gain),
        "paired_favorable_move_change_two_minus_one": distribution(improved_gain),
        "favorable_union_removed_tiles": distribution(
            [a["total_removed_tiles"] for a in favorable]
        ),
        "favorable_union_removed_share": distribution(
            [a["total_removed_share"] for a in favorable]
        ),
        "pair_fraction_of_original_gap_covered": distribution(fractions),
        "minimum_union_attenuation_fraction_when_affine_zero_reachable": distribution(
            [
                a["minimum_fractional_weight_attenuation_of_chosen_union_for_zero"]
                for a in favorable
                if a["minimum_fractional_weight_attenuation_of_chosen_union_for_zero"]
                is not None
            ]
        ),
        "adverse_observed_gain_toward_wrong_sign_on_controls": distribution(
            [a["direct_move_in_search_direction"] for a in adverse]
        ),
        "one_window_matched_null_corrections": sum(
            r["original_one_window"]["null_crossings"] for r in original_wrong
        ),
        "two_window_matched_null_corrections": sum(
            a["crossings_from_wrong_in_search_direction"] for a in wrong_favorable_null
        ),
        "two_window_matched_null_correction_denominator": len(original_wrong) * draws,
        "two_window_matched_null_near_float32_threshold": sum(
            a["near_uniform_float32_boundary"] for a in wrong_favorable_null
        ),
        "two_window_matched_adverse_null_crossings_from_originally_correct_controls": sum(
            a["crossings_from_wrong_in_search_direction"] for a in adverse_null
        ),
        "two_window_matched_adverse_null_denominator": len(originally_correct) * draws,
        "bags_above_favorable_two_window_reselected_null_p95": sum(
            a["original_pair_exceeds_reselected_p95"] for a in favored_null
        ),
        "controls_above_adverse_two_window_reselected_null_p95": sum(
            a["original_pair_exceeds_reselected_p95"] for a in adverse_null
        ),
    }


def smoke():
    lower = np.array(
        [[0, 0], [1, 0], [0, 1], [1, 1], [0.25, 0.25], [0, 2], [2, 2]], dtype="float64"
    )
    upper = lower + 1
    counts = np.array([3, 5, 4, 4, 2, 1, 1])
    for n in (30, 8):
        scan = RectanglePairs(lower, upper, counts, n)
        for mass in (
            np.array([3, 3, 3, 3, 100, 2, 1]),
            np.array([1, 4, 4, 2, 0, 9, 3]),
            np.full(len(lower), 3),
        ):
            possibilities = [
                (float(mass[i] + mass[j]), (i, j))
                for i, j in combinations(range(len(lower)), 2)
                if counts[i] + counts[j] < n
                and (np.any(upper[i] <= lower[j]) or np.any(upper[j] <= lower[i]))
            ]
            brute = min(possibilities, key=lambda entry: (-entry[0], entry[1]))
            assert (
                scan.best(mass, witness=True) == brute
                and scan.best(mass)[0] == brute[0]
            )
            assert set(scan.feasible_at_or_above(mass, 5)) == {
                ij for value, ij in possibilities if value >= 5
            }
    empty = RectanglePairs(lower[:1], upper[:1], counts[:1], 30)
    assert empty.best(np.array([1]), witness=True) == (None, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lock = e258.read(REPORT / "e262-disjoint-fields-lock.json", args.lock_sha256)
    pins = lock["source_sha256"]
    assert e258.sha(Path(e258.__file__)) == pins["e258_worker"]
    old = e258.read(
        REPORT / "e258-contiguous-adverse-layout-lock.json", pins["e258_lock"]
    )
    old_result = e258.read(
        REPORT / "e258-contiguous-adverse-layout-results.json",
        pins["e258_deidentified_result"],
    )
    assert (
        old_result["private_panel_report_sha256"] == pins["e258_protected_panel_result"]
    )
    panels = e258.read(E258_PRIVATE, pins["e258_protected_panel_result"])
    source = old["source_sha256"]
    raw_inputs = e258.read(
        REPORT / "e193-fixed-tissue-removal-bands-lock.json", source["e193_input_lock"]
    )
    e221 = e258.load_worker(
        e258.E221, source["e221_float32_bound_worker"], "e262_e221_rounding_check"
    )
    e193 = e258.load_worker(
        e258.E193, source["e193_complete_bag_reader"], "e262_e193_complete_bags"
    )
    assert WIDTH in old["candidate_scales_um"] and old["null_draws"] == 256
    smoke()
    records = defaultdict(list)
    with threadpool_limits(limits=2, user_api="blas"):
        for panel, reader in enumerate((e193.training_inputs, e193.archived_inputs)):
            for i, row in enumerate(reader(raw_inputs["inputs_sha256"])):
                wrong = not e221.same_sign(row["baseline"], row["sign"])
                key = (
                    "selected_grouped_training_oof_misses"
                    if panel == 0
                    else "reused_archive_positive_misses"
                    if wrong
                    else "reused_archive_positive_controls"
                )
                former = panels[key][len(records[key])]
                seed = np.random.SeedSequence([old["null_seed"], panel, i])
                records[key].append(replay(row, old, former, e221, seed))
    assert {k: len(v) for k, v in records.items()} == {
        k: len(v) for k, v in panels.items()
    }
    result = {
        "experiment": "E262",
        "lock_sha256": args.lock_sha256,
        "worker_sha256": e258.sha(Path(__file__)),
        "panels": {k: summarize(v, old["null_draws"]) for k, v in records.items()},
        "one_window_original_and_reselected_null_parity_verified_bags": sum(
            len(v) for v in records.values()
        ),
        "synthetic_brute_touch_overlap_tie_empty_and_count_checks_passed": True,
        "new_model_fits": 0,
        "new_source_transfers": 0,
        "held_test_rows": 0,
    }
    os.umask(0o077)
    args.output.mkdir(mode=0o700, exist_ok=False)
    for name, value in (("aggregate.json", result), ("panels.private.json", records)):
        with (args.output / name).open("x") as out:
            out.write(
                json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
    print(
        json.dumps(
            {
                "bags": sum(len(v) for v in records.values()),
                "scales_um": [WIDTH],
                "null_draws_per_bag": old["null_draws"],
            }
        )
    )


if __name__ == "__main__":
    main()
