"""Bound the all-dose risk of introducing a wrong sign on the exact E305 controls."""

import argparse
import itertools
import math
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import audit_e305_registered_control_field_effects as original
from scripts.ml import audit_e447_negative_variable_dose as ordering


source = original.source
require = source.require
LOCK = source.REPORT / "e454-positive-control-variable-dose-lock.json"
LOCK_SHA = "3de1996d9dd0c884b569ad89f3298d27637369aedc221e14fc63d387709fddf8"
REFERENCE = source.REPORT / "e305-registered-control-field-effects-results.json"
ARMS = {"cancer_gt_0p90": "high_cancer", "all_original_cm5": "all"}


def audit_scope(eligible, intact, raw, weights, intercept, affine, centered, rounding):
    ranked, minima, extreme_dose = ordering.envelope(
        -centered, eligible, affine, direction=-1
    )
    padding = rounding + source.TOL
    lower = minima - padding
    possible = np.flatnonzero(lower < 0)
    earliest = int(possible[0]) if len(possible) else None
    direct_by_dose = {}
    for dose in sorted(
        {extreme_dose} | ({earliest} if earliest is not None else set())
    ):
        removed = np.zeros(len(centered), dtype=bool)
        removed[ranked[:dose]] = True
        direct, direct_affine = original.apply_direct(removed, raw, weights, intercept)
        exact = affine - math.fsum(centered[removed]) / (len(centered) - dose)
        require(
            abs(exact - direct_affine) <= source.TOL
            and abs(exact - minima[dose]) <= source.TOL
            and abs(exact - direct) <= padding
            and direct >= lower[dose],
            "Exact original-head pooled witness disagrees with the all-dose affine minimum",
        )
        direct_by_dose[dose] = direct
    first_direct = direct_by_dose[earliest] if earliest is not None else None
    lowest_dose = min(direct_by_dose, key=direct_by_dose.get)
    return {
        "eligible_tiles": len(ranked),
        "dose_zero_to_eligible_min_affine_index": minima.tolist(),
        "dose_zero_to_eligible_conservative_lower_bound": lower.tolist(),
        "float32_projection_and_arithmetic_padding": padding,
        "minimum_affine_dose": extreme_dose,
        "minimum_affine_index": float(minima[extreme_dose]),
        "minimum_conservative_lower_bound": float(lower[extreme_dose]),
        "direct_index_at_minimum_affine_dose": direct_by_dose[extreme_dose],
        "lowest_direct_witness_dose": lowest_dose,
        "lowest_attained_direct_witness_index": direct_by_dose[lowest_dose],
        "lowest_attained_direct_witness_shift": direct_by_dose[lowest_dose] - intact,
        "first_nonexcluded_crossing_dose": earliest,
        "first_nonexcluded_dose_direct_index": first_direct,
        "first_nonexcluded_dose_directly_crosses": bool(first_direct < 0)
        if first_direct is not None
        else None,
        "certified_earliest_negative_dose": earliest
        if first_direct is not None and first_direct < 0
        else None,
        "all_doses_certified_positive_or_zero": earliest is None,
    }


def verify_fixture():
    ordering.fixture()
    raw = np.array(
        [[0, -2], [4, 0], [1, 0], [5, -1], [1, 1], [0, -1]], dtype=np.float32
    )
    weights = np.array([0.75, -0.5], dtype=np.float64)
    eligible = np.array([True, True, False, True, False, True], dtype=bool)
    n = len(raw)
    for intercept, expected_crossing, earliest_certified in (
        (0.0, None, None),
        (-1.0, 2, 2),
        (-1.5, 1, 1),
        (-0.625, 3, None),
    ):
        intact, affine = original.apply_direct(
            np.zeros(n, bool), raw, weights, intercept
        )
        centered = raw @ weights + intercept - affine
        result = audit_scope(
            eligible,
            intact,
            raw,
            weights,
            intercept,
            affine,
            centered,
            source.float32_projection_bound(raw, weights, intercept),
        )
        for dose, (minimum, bound) in enumerate(
            zip(
                result["dose_zero_to_eligible_min_affine_index"],
                result["dose_zero_to_eligible_conservative_lower_bound"],
                strict=True,
            )
        ):
            all_scores = []
            for choice in itertools.combinations(np.flatnonzero(eligible), dose):
                removals = np.zeros(n, dtype=bool)
                removals[list(choice)] = True
                all_scores.append(
                    original.apply_direct(removals, raw, weights, intercept)
                )
            require(
                abs(min(score[1] for score in all_scores) - minimum) <= source.TOL
                and min(score[0] for score in all_scores) >= bound,
                "Exhaustive all-dose affine witness or conservative lower bound disagrees",
            )
        observed = next(
            (
                dose
                for dose, value in enumerate(
                    result["dose_zero_to_eligible_min_affine_index"]
                )
                if value < 0
            ),
            None,
        )
        require(
            observed == expected_crossing,
            "Exhaustive zero-cutoff fixture has unexpected strict-negative dose",
        )
        require(
            result["certified_earliest_negative_dose"] == earliest_certified,
            "Exhaustive fixture mishandles certainty at the strict-negative cutoff",
        )
    zero = np.array([[2.0], [0.0]], dtype=np.float32)
    direct, _ = original.apply_direct(
        np.array([True, False]), zero, np.array([1.0]), 0.0
    )
    require(
        direct == 0.0 and not direct < 0, "Raw zero must preserve the positive side"
    )


def replay_original(e305_arguments, reference):
    collected = []
    replay = original.replay_control
    reconstruct = original.reconstruct_fields
    direct = original.apply_direct

    def capture(*args):
        audit_inputs = {}

        def retain_geometry(*data):
            regions, strata = reconstruct(*data)
            audit_inputs["regions"] = regions
            return regions, strata

        def retain_bag(removed, raw, weights, intercept):
            scores = direct(removed, raw, weights, intercept)
            if not removed.any():
                audit_inputs["bag"] = (raw, weights, intercept, *scores)
            return scores

        with (
            patch.object(original, "reconstruct_fields", retain_geometry),
            patch.object(original, "apply_direct", retain_bag),
        ):
            prior = replay(*args)
        collected.append((prior["review_pair"], audit_inputs))
        return prior

    with tempfile.TemporaryDirectory(prefix="e454-exact-e305-") as temp:
        temporary = Path(temp) / "e305.json"
        slot = e305_arguments.index("--output") + 1
        destination = Path(e305_arguments[slot])
        e305_arguments[slot] = str(temporary)
        with (
            patch.object(original, "replay_control", capture),
            patch.object(sys, "argv", [sys.argv[0], *e305_arguments]),
        ):
            original.main()
        require(
            temporary.read_bytes() == reference.read_bytes(),
            "Complete original E305 replay differs from pinned publication",
        )
    require(
        [pair for pair, _ in collected] == ["E280", "E285"],
        "Expected the exact two E305 correct controls",
    )
    return destination, collected


def analyze_case(pair, replay):
    raw, weights, intercept, intact, affine = replay["bag"]
    fields = replay["regions"]
    centered = raw @ weights + intercept - affine
    rounding = source.float32_projection_bound(raw, weights, intercept)
    a, b = (fields[role] for role in original.ROLES)
    require(
        intact >= 0
        and not np.any(a["all"] & b["all"])
        and abs(math.fsum(centered) / len(raw)) <= source.TOL,
        "Original correctly classified margin or disjoint field geometry changed",
    )
    regions = fields | {
        "two_field_union": {key: a[key] | b[key] for key in ARMS.values()}
    }
    reports = {}
    for region, supports in regions.items():
        arms = {}
        for name, support in ARMS.items():
            if supports["high_cancer"].sum() == supports["all"].sum() and arms:
                arms[name] = arms["cancer_gt_0p90"]
            else:
                arms[name] = audit_scope(
                    supports[support],
                    intact,
                    raw,
                    weights,
                    intercept,
                    affine,
                    centered,
                    rounding,
                )
        reports[region] = arms
    return {
        "control_matched_to": pair,
        "intact_raw_index": intact,
        "intact_affine_index": affine,
        "original_bag_tiles": len(raw),
        "scopes": reports,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e305-reference-run", type=Path, required=True)
    args, original_args = parser.parse_known_args()
    lock = source.json_read(source.verify_pin(LOCK, LOCK_SHA, "E454 frozen scope"))
    pins = lock["pinned_sources"]
    reference = source.verify_pin(
        REFERENCE, pins["original_e305_result_sha256"], "E305 complete result"
    )
    checks = (
        (args.e305_reference_run, "original_e305_run_script_sha256", True),
        (original.LOCK, "original_e305_lock_sha256", False),
        (Path(original.__file__), "original_e305_worker_sha256", False),
        (Path(ordering.__file__), "original_e447_envelope_worker_sha256", False),
        (
            source.REPORT / "e451-positive-variable-dose.json",
            "original_e451_result_sha256",
            False,
        ),
    )
    for path, key, protected in checks:
        source.verify_pin(path, pins[key], key, protected)
    lock_cli = original_args.index("--lock-sha256") + 1
    require(
        original_args[lock_cli] == pins["original_e305_lock_sha256"],
        "The replay must use the exact E305 protocol",
    )
    verify_fixture()
    destination, inputs = replay_original(original_args, reference)
    with threadpool_limits(limits=2, user_api="blas"):
        results = [analyze_case(pair, capture) for pair, capture in inputs]
    source.json_write(
        destination,
        {
            "experiment": "E454",
            "lock_sha256": LOCK_SHA,
            "worker_sha256": source.sha(Path(__file__)),
            "reproduced_original_e305_result_sha256": source.sha(reference),
            "results": results,
            "exhaustive_fixture_passed": True,
        },
    )


if __name__ == "__main__":
    main()
