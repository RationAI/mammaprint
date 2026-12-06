"""Replay a diagnostic ceiling for mask removal in two disjoint native L2 fields."""

import argparse
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import audit_e258_contiguous_adverse_layout as prior
from scripts.ml import audit_e262_disjoint_fields as whole
from scripts.ml import audit_e265_mask_only_localization as fixed


LOCK = prior.REPORT / "e277-gated-pair-ceiling-lock.json"
GATES = ("and", "or")
ARMS = ("whole_oracle", "and_fixed", "or_fixed", "and_oracle", "or_oracle")
WIDTH = whole.WIDTH
TOL = whole.TOL


def gate_failures(marks):
    return {"and": marks != 3, "or": marks == 0}


@dataclass
class Search:
    row: dict
    lattice: prior.Lattice
    direction: int
    bound: float

    def __post_init__(self):
        x, w, b = (self.row[k] for k in ("x", "w", "b"))
        self.n = len(x)
        self.oriented = self.direction * (x @ w + b)
        self.baseline, affine = self.pool(np.zeros(self.n, dtype=bool))
        assert abs(self.baseline - self.row["baseline"]) <= TOL
        assert abs(self.oriented.mean() - self.direction * affine) <= TOL
        self.gap = -self.direction * self.n * affine
        self.tolerance = self.n * (self.bound + TOL)
        candidates = self.lattice.candidates(WIDTH)
        self.pairs = None
        self.anchors = []
        if candidates is not None:
            self.anchors, self.lower, self.upper, self.counts = candidates
            centers = self.lattice.centers_um[self.anchors]
            self.pairs = whole.RectanglePairs(
                centers - WIDTH / 2, centers + WIDTH / 2, self.counts, self.n
            )

    def pool(self, removed):
        return fixed.apply_direct(removed, self.row["x"], self.row["w"], self.row["b"])

    def local_sums(self, array):
        return self.lattice.sum_in(self.lattice.prefix(array), self.lower, self.upper)

    def fields(self, pair):
        a, b = (self.lattice.direct_membership(self.anchors[i], WIDTH) for i in pair)
        assert not np.any(a & b)
        assert [int(a.sum()), int(b.sum())] == [int(self.counts[i]) for i in pair]
        assert 0 < (a | b).sum() < self.n
        return a | b

    def reaches(self, value):
        return bool(prior.correct_side(self.direction * value, self.direction))

    def direct(self, removed, expected_mass):
        pooled, affine = self.pool(removed)
        count = int(removed.sum())
        mass = -math.fsum(self.oriented[removed])
        assert abs(mass - expected_mass) <= self.n * TOL
        ledger = (mass - self.gap) / (self.n - count)
        assert abs(self.direction * affine - ledger) <= TOL
        assert abs(pooled - affine) <= self.bound
        return {
            "rows": count,
            "share": count / self.n,
            "movement": self.direction * (pooled - self.baseline),
            "reaches": self.reaches(pooled),
        }

    def boundary_witness(self, masses, failure, already_checked=None):
        checked = {already_checked}
        for pair in self.pairs.feasible_at_or_above(masses, self.gap - self.tolerance):
            if pair in checked:
                continue
            checked.add(pair)
            direct = self.direct(
                self.fields(pair) & failure, masses[pair[0]] + masses[pair[1]]
            )
            if direct["reaches"]:
                return True
        return False

    def gate_oracle(self, failure):
        masses = self.local_sums(-self.oriented * failure)
        best, pair = self.pairs.best(masses, witness=True)
        assert pair is not None
        observed = self.direct(self.fields(pair) & failure, best)
        observed["ceiling_mass"] = best
        if not observed["reaches"] and best >= self.gap - self.tolerance:
            observed["reaches"] = self.boundary_witness(masses, failure, pair)
        return observed

    def shuffle_oracle(self, marks, strata, observed, seed, draws):
        rng = np.random.default_rng(seed)
        state_counts = [np.bincount(marks[take], minlength=4) for take in strata]
        result = {
            gate: {"crossings": 0, "direct_draws": 0, "masses": []} for gate in GATES
        }
        for _ in range(draws):
            shuffled = marks.copy()
            for take, expected in zip(strata, state_counts, strict=True):
                shuffled[take] = rng.permutation(marks[take])
                assert np.array_equal(
                    np.bincount(shuffled[take], minlength=4), expected
                )
            for gate, failure in gate_failures(shuffled).items():
                masses = self.local_sums(-self.oriented * failure)
                best, _ = self.pairs.best(masses)
                stats = result[gate]
                stats["masses"].append(best)
                if abs(best - self.gap) <= self.tolerance:
                    stats["crossings"] += self.boundary_witness(masses, failure)
                    stats["direct_draws"] += 1
                else:
                    stats["crossings"] += best > self.gap
        for gate, stats in result.items():
            p95 = float(np.quantile(stats.pop("masses"), 0.95))
            stats["observed_above_reselected_p95"] = (
                observed[gate]["ceiling_mass"] > p95
            )
        return result


def inspect(row, geometry, frozen, tag, old_whole, old_fixed, e221, bands, seed, draws):
    for cache, live in (("xy", "xy"), ("mpp", "mpp"), ("tissue", "score")):
        assert np.array_equal(geometry[f"{tag}_{cache}"], row[live])
    masks = geometry[f"{tag}_mask"]
    assert masks.shape == (len(row["x"]), 2) and np.all((masks >= 0) & (masks <= 1))
    epi, cancer = masks.T
    marks = (epi > 0.50).astype("int8") + 2 * (cancer > 0.90)
    failures = gate_failures(marks)
    correct = e221.same_sign(row["baseline"], row["sign"])
    direction = row["sign"] if not correct else -row["sign"]
    bound = e221.numeric_bound_fp32(row["x"], row["w"], row["b"])
    search = Search(row, prior.Lattice(row["xy"], row["mpp"]), direction, bound)
    sealed = np.unpackbits(
        frozen[f"{tag}_original"], count=search.n, bitorder="little"
    ).astype(bool)
    assert len(search.anchors) == old_whole["one_windows"]
    assert correct == old_fixed["original_correct"] == (not old_whole["original_wrong"])
    arms = dict.fromkeys(ARMS)
    result = {"arms": arms, "shuffle": None, "correct": correct, "sign": row["sign"]}
    if search.pairs is None:
        assert not old_whole["pair_supported"] and not sealed.any()
        return result
    _, locator = search.pairs.best(search.local_sums(failures["and"]), witness=True)
    if locator is None:
        assert not old_whole["pair_supported"] and not sealed.any()
        assert not old_fixed["mask_selection_support"]["pair_selected"]
        return result

    full = whole.exact_witness(
        search.lattice,
        search.anchors,
        search.counts,
        search.pairs,
        search.local_sums(-search.oriented),
        row,
        search.oriented,
        bound,
        e221,
        direction,
    )
    previous = old_whole["two_window_adverse" if correct else "two_window_favorable"]
    for field in (
        "pair_candidate_ordinals",
        "pair_removed_tiles",
        "float32_sign_reachable",
        "direct_verified_sign_witness_candidate_ordinals",
    ):
        assert full[field] == previous[field]
    assert (
        abs(full["direct_original_pool_index"] - previous["direct_original_pool_index"])
        <= TOL
    )
    arms["whole_oracle"] = {
        "rows": full["total_removed_tiles"],
        "share": full["total_removed_share"],
        "movement": full["direct_move_in_search_direction"],
        "reaches": full["float32_sign_reachable"],
    }

    fields = search.fields(locator)
    assert [int(search.counts[i]) for i in locator] == old_fixed[
        "mask_selection_support"
    ]["observed_window_tiles"]
    assert np.array_equal(sealed, fields & failures["and"])
    assert len(bands) == 3 and np.all((row["score"] > 0.25) & (row["score"] <= 1))
    stratum = np.searchsorted(bands, row["score"], side="left")
    strata = [np.flatnonzero(stratum == i) for i in range(len(bands) + 1)]
    for gate, failure in failures.items():
        removed = fields & failure
        loc_mass = -math.fsum(search.oriented[removed])
        arms[f"{gate}_fixed"] = search.direct(removed, loc_mass)
        arms[f"{gate}_oracle"] = search.gate_oracle(failure)
        assert arms[f"{gate}_oracle"]["ceiling_mass"] >= loc_mass - search.n * TOL
        assert not arms[f"{gate}_fixed"]["reaches"] or arms[f"{gate}_oracle"]["reaches"]
    observed = arms["and_fixed"]
    correct_after = observed["reaches"] if not correct else not observed["reaches"]
    assert correct_after == old_fixed["observed_correct"]
    assert observed["rows"] == old_fixed["observed_removed_rows"]
    old_movement = old_fixed["signed_index_change"] * (1 if not correct else -1)
    assert abs(observed["movement"] - old_movement) <= TOL
    result["shuffle"] = search.shuffle_oracle(
        marks, strata, {gate: arms[f"{gate}_oracle"] for gate in GATES}, seed, draws
    )
    return result


def summarize(rows, draws):
    supported = [row for row in rows if row["shuffle"] is not None]
    arms = {}
    for name in ARMS:
        values = [row["arms"][name] for row in supported]
        arms[name] = {
            "crossings": sum(value["reaches"] for value in values),
            "zero_row_champions": sum(value["rows"] == 0 for value in values),
            "median_rows_removed": float(np.median([value["rows"] for value in values]))
            if values
            else None,
            "median_share_removed": float(
                np.median([value["share"] for value in values])
            )
            if values
            else None,
            "median_index_movement_in_search_direction": float(
                np.median([value["movement"] for value in values])
            )
            if values
            else None,
        }
    comparisons = {}
    for gate in GATES:
        oracle = [row["arms"][f"{gate}_oracle"]["reaches"] for row in supported]
        located = [row["arms"][f"{gate}_fixed"]["reaches"] for row in supported]
        whole_sign = [row["arms"]["whole_oracle"]["reaches"] for row in supported]
        control = [row["shuffle"][gate] for row in supported]
        comparisons[gate] = {
            "gate_oracle_crossings_missed_by_fixed": sum(
                o and not f for o, f in zip(oracle, located, strict=True)
            ),
            "whole_crossings_missed_by_gate_oracle": sum(
                w and not o for w, o in zip(whole_sign, oracle, strict=True)
            ),
            "gate_oracle_crossings_missed_by_whole": sum(
                o and not w for w, o in zip(whole_sign, oracle, strict=True)
            ),
            "shuffled_mark_reselected_oracle_crossings": sum(
                x["crossings"] for x in control
            ),
            "shuffled_mark_reselected_oracle_draws": draws * len(control),
            "shuffled_mark_bags_with_any_crossing": sum(
                x["crossings"] > 0 for x in control
            ),
            "actual_oracle_crossings_on_bags_with_all_shuffle_draws_crossing": sum(
                crossing and x["crossings"] == draws
                for crossing, x in zip(oracle, control, strict=True)
            ),
            "shuffled_mark_exact_boundary_draws": sum(
                x["direct_draws"] for x in control
            ),
            "actual_oracle_mass_above_shuffled_reselected_p95_bags": sum(
                x["observed_above_reselected_p95"] for x in control
            ),
        }
    return {
        "bags": len(rows),
        "bags_with_legal_pairs": len(supported),
        "originally_wrong": sum(not row["correct"] for row in rows),
        "arms": arms,
        "comparisons": comparisons,
    }


def run(args):
    lock = prior.read(LOCK, args.lock_sha256)
    pins = lock["source_sha256"]
    prior.pinned(Path(whole.__file__), pins["e262_worker"])
    prior.pinned(Path(fixed.__file__), pins["e265_worker"])
    e262_lock = prior.read(
        prior.REPORT / "e262-disjoint-fields-lock.json", pins["e262_lock"]
    )
    e265_lock = prior.read(
        prior.REPORT / "e265-mask-only-localization-lock.json", pins["e265_lock"]
    )
    e262_summary = prior.read(
        prior.REPORT / "e262-disjoint-fields-results.json", pins["e262_public_result"]
    )
    e265_summary = prior.read(
        prior.REPORT / "e265-mask-only-localization-results.json",
        pins["e265_public_result"],
    )
    assert e262_summary["private_panel_report_sha256"] == pins["e262_private_result"]
    assert e265_summary["protected_panel_report_sha256"] == pins["e265_private_result"]
    assert (
        e265_summary["blind_mask_and_control_plan_sha256"] == pins["e265_sealed_plan"]
    )
    old_whole = prior.read(
        args.e262_dir / "verified/panels.private.json", pins["e262_private_result"]
    )
    old_fixed = prior.read(
        args.e265_dir / "verified/joined.private.json", pins["e265_private_result"]
    )
    geo_pins = e265_lock["source_sha256"]
    assert (
        e262_lock["source_sha256"]["e258_lock"]
        == geo_pins["e258_candidate_geometry_and_input_lock"]
    )
    prior.pinned(Path(prior.__file__), geo_pins["e258_physical_geometry_worker"])
    geometry = prior.pinned(
        args.e265_dir / "exact_mask_geometry_no_outcomes.private.npz",
        geo_pins["coordinate_only_geometry_and_mask_payload"],
    )
    plan = prior.pinned(
        args.e265_dir / "blinded-memberships.private.npz", pins["e265_sealed_plan"]
    )
    old = prior.read(
        prior.REPORT / "e258-contiguous-adverse-layout-lock.json",
        geo_pins["e258_candidate_geometry_and_input_lock"],
    )
    sources = old["source_sha256"]
    e193 = prior.load_worker(
        prior.E193, sources["e193_complete_bag_reader"], "e277_read_bags"
    )
    e221 = prior.load_worker(
        prior.E221, sources["e221_float32_bound_worker"], "e277_bound"
    )
    inputs = prior.read(
        prior.REPORT / "e193-fixed-tissue-removal-bands-lock.json",
        sources["e193_input_lock"],
    )["inputs_sha256"]
    draws = lock["control_draws"]
    bands = old["tissue_score_band_upper_endpoints"]
    groups = {
        "grouped_training_oof_misses": "selected_grouped_training_oof_misses",
        "reused_archive_controls": "reused_archive_positive_controls",
        "reused_archive_misses": "reused_archive_positive_misses",
    }
    whole.smoke()
    panels = defaultdict(list)
    with (
        np.load(geometry, allow_pickle=False) as cached,
        np.load(plan, allow_pickle=False) as frozen,
        threadpool_limits(limits=2, user_api="blas"),
    ):
        for phase, reader in enumerate((e193.training_inputs, e193.archived_inputs)):
            for i, row in enumerate(reader(inputs)):
                ordinal = 6 * phase + i
                if phase == 0:
                    key = "grouped_training_oof_misses"
                elif e221.same_sign(row["baseline"], row["sign"]):
                    key = "reused_archive_controls"
                else:
                    key = "reused_archive_misses"
                within = len(panels[key])
                data = inspect(
                    row,
                    cached,
                    frozen,
                    f"p{ordinal}",
                    old_whole[groups[key]][within],
                    old_fixed[key][within],
                    e221,
                    bands,
                    np.random.SeedSequence([lock["control_seed"], ordinal]),
                    draws,
                )
                panels[key].append(data)
    for key in groups:
        assert len(panels[key]) == len(old_whole[groups[key]]) == len(old_fixed[key])
    oof = panels["grouped_training_oof_misses"]
    for sign, label in ((1, "positive"), (-1, "negative")):
        panels[f"grouped_training_oof_{label}_target"] = [
            row for row in oof if row["sign"] == sign
        ]
    return {
        "experiment": "E277",
        "lock_sha256": args.lock_sha256,
        "worker_sha256": prior.sha(Path(__file__)),
        "original_bags": sum(len(old_fixed[key]) for key in groups),
        "mask_permutations_per_supported_bag": draws,
        "panels": {key: summarize(rows, draws) for key, rows in panels.items()},
        "e262_and_e265_parity_verified": True,
        "held_test_rows": 0,
        "new_model_fits": 0,
        "new_source_transfers": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--e262-dir", required=True, type=Path)
    parser.add_argument("--e265-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    result = run(args)
    with args.output.open("x") as stream:
        stream.write(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    print(json.dumps({"bags": result["original_bags"], "original_arm_parity": True}))


if __name__ == "__main__":
    main()
