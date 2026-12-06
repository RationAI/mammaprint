"""Exact negative-margin envelopes over deletion doses in the frozen E392 fields."""

import itertools
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.ml import audit_e392_negative_spatial_disagreement as original


REFERENCE = original.e324.ROOT / "e392-negative-spatial-disagreement.json"


def envelope(centered, eligible, initial_margin, direction):
    indices = np.flatnonzero(eligible)
    if len(indices) >= len(centered):
        raise ValueError("The mask may not remove the entire bag")
    order = np.lexsort((indices, -direction * centered[indices]))
    ranked = indices[order]
    dose = np.arange(len(indices) + 1, dtype=np.int64)
    cumulative = np.r_[0.0, np.cumsum(centered[ranked])]
    margins = initial_margin + cumulative / (len(centered) - dose)
    best = int(np.argmax(direction * margins))
    return ranked, margins, best


def verified_extreme(score, eligible, direction):
    raw, weights, intercept, intact, affine, centered, bound = score
    order, margins, dose = envelope(centered, eligible, -affine, direction)
    removed = np.zeros(len(raw), dtype=bool)
    removed[order[:dose]] = True
    direct, direct_affine = original.e340.apply_direct(removed, raw, weights, intercept)
    exact_mass = math.fsum(centered[removed])
    direct_margin = -direct
    affine_margin = -affine + exact_mass / (len(raw) - dose)
    tol = original.e324.TOL
    original.VERIFY(
        abs(affine_margin + direct_affine) <= tol
        and abs(affine_margin - margins[dose]) <= tol
        and abs(direct_margin - affine_margin) <= bound + tol,
        "Direct original-head extremum disagrees with sorted exact-dose envelope",
    )
    # Include summation tolerance from the original audit as well as mean-cast error.
    padding = bound + tol
    possible = (margins + padding > 0) if direction == 1 else (margins - padding <= 0)
    minimum_dose = int(np.flatnonzero(possible)[0]) if possible.any() else None
    minimum_witness = None
    if minimum_dose is not None:
        removed[:] = False
        removed[order[:minimum_dose]] = True
        first, _ = original.e340.apply_direct(removed, raw, weights, intercept)
        minimum_witness = bool(first < 0) if direction == 1 else bool(first >= 0)
    return {
        "extreme_dose": dose,
        "direct_negative_margin": direct_margin,
        "direct_negative_margin_shift": direct_margin + intact,
        "conservative_negative_margin_bound": float(
            margins[dose] + direction * padding
        ),
        "smallest_nonexcluded_sign_crossing_dose": minimum_dose,
        "smallest_nonexcluded_dose_witness_crosses": minimum_witness,
    }


def scope(score, eligible):
    return {
        "eligible_tiles": int(eligible.sum()),
        "best_toward_negative": verified_extreme(score, eligible, 1),
        "worst_toward_positive": verified_extreme(score, eligible, -1),
    }


def fixture():
    centered = np.array([3.0, -0.5, 0.0, 3.0, -2.0, 0.7, -4.2])
    eligible = np.array([True, True, False, True, True, False, True])
    indices = np.flatnonzero(eligible)
    for direction, extreme in ((1, max), (-1, min)):
        _, got, _ = envelope(centered, eligible, -0.63, direction)
        for dose, value in enumerate(got):
            direct = [
                -0.63 + math.fsum(centered[list(subset)]) / (len(centered) - dose)
                for subset in itertools.combinations(indices, dose)
            ]
            original.VERIFY(abs(value - extreme(direct)) < 1e-14, "Fixture mismatch")


def run():
    fixture()
    reference = json.loads(REFERENCE.read_text())
    get_field = original.field_phases
    evaluate = original.evaluate
    rows = []

    def evaluate_case(args, indexed, prior, slot, *data):
        fields = {}
        collected = []

        def capture(row, role, case_slot, field_order, geometry, masks, score):
            preserved = get_field(
                row, role, case_slot, field_order, geometry, masks, score
            )
            region = geometry[0]
            high = masks[1]
            field_name = original.fields.ROLES[field_order]
            fields[field_name] = {
                "original_high_cancer_candidates": scope(score, region & high),
                "any_original_cm5_tile": scope(score, region),
            }
            collected.append((region, high, score))
            return preserved

        with patch.object(original, "field_phases", capture):
            unchanged = evaluate(args, indexed, prior, slot, *data)
        original.VERIFY(unchanged == reference["rows"][slot], "E392 result changed")
        (a, high, score), (b, other_high, other_score) = collected
        original.VERIFY(
            high is other_high and score[0] is other_score[0], "Bag changed"
        )
        rows.append(
            {
                "fixed_case": (
                    "crossing_miss",
                    "first_miss",
                    "first_control",
                    "reserve_miss",
                    "reserve_control",
                )[slot],
                "role": unchanged["role"],
                "baseline_negative_margin": -score[3],
                "fields": fields,
                "union": {
                    "original_high_cancer_candidates": scope(score, (a | b) & high),
                    "any_original_cm5_tile": scope(score, a | b),
                },
            }
        )
        return unchanged

    def capture_result(output, preserved):
        expected = reference
        original.VERIFY(
            preserved == expected and len(rows) == len(expected["rows"]) == 5,
            "Original E392 output parity or complete case capture failed",
        )
        output = Path(output)
        # Publish no tile identities, slide keys or fitted coefficients.
        original.e324.write(
            output,
            {
                "experiment": "E447",
                "e392_result_sha256": original.e324.sha(REFERENCE),
                "e392_worker_sha256": original.e324.sha(Path(original.__file__)),
                "worker_sha256": original.e324.sha(Path(__file__)),
                "verified_independent_exhaustive_fixture": True,
                "nodes": rows,
            },
        )

    saved_write = original.e324.write

    def write(output, result):
        # Restore the original publisher before emitting the new aggregate.
        with patch.object(original.e324, "write", saved_write):
            capture_result(output, result)

    with (
        patch.object(original, "evaluate", evaluate_case),
        patch.object(original.e324, "write", write),
    ):
        original.main()


if __name__ == "__main__":
    run()
