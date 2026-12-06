"""Bound positive-index recoverability across deletion doses in the E378 fields."""

import json
import math
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.ml import audit_e378_positive_spatial_disagreement as original
from scripts.ml.audit_e447_negative_variable_dose import envelope, fixture


REFERENCE = original.prior.REPORT / "e378-positive-spatial-disagreement.json"


def audit_scope(row, eligible, intact, affine, centered, error_bound):
    ranked, scores, dose = envelope(-centered, eligible, affine, direction=1)
    padding = error_bound + original.prior.TOL
    removals = np.zeros(len(centered), dtype=bool)

    def replay(count):
        removals[:] = False
        removals[ranked[:count]] = True
        direct, direct_affine = original.e364.apply_direct(
            removals, row["x"], row["w"], row["b"]
        )
        exact = affine - math.fsum(centered[removals]) / (len(centered) - count)
        original.require(
            abs(exact - direct_affine) <= original.prior.TOL
            and abs(exact - scores[count]) <= original.prior.TOL
            and abs(exact - direct) <= padding,
            "Direct original-head evaluation disagrees with sorted dose envelope",
        )
        return direct

    best = replay(dose)
    possible = np.flatnonzero(scores + padding >= 0)
    earliest = int(possible[0]) if len(possible) else None
    first_witness = replay(earliest) if earliest is not None else None
    return {
        "eligible_tiles": int(eligible.sum()),
        "best_dose": dose,
        "best_direct_index": best,
        "best_direct_shift": best - intact,
        "upper_bound_on_index": float(scores[dose] + padding),
        "smallest_nonexcluded_dose": earliest,
        "smallest_nonexcluded_dose_crosses": (
            bool(first_witness >= 0) if first_witness is not None else None
        ),
    }


def run():
    os.umask(0o077)
    fixture()
    evaluate = original.evaluate
    results = []

    def capture(row, arrays, case, reference, seeds):
        prior = evaluate(row, arrays, case, reference, seeds)
        ordinal = case["geometry"]["selected_case_ordinal"]
        xy, pitch, masks = (
            arrays[f"p{ordinal}_{name}"] for name in ("xy", "mpp", "mask")
        )
        regions = original.e364.footprints(
            case["geometry"]["protected_windows"],
            xy,
            pitch,
            case["scores"]["fields"],
            case["lock"]["control_selection"]["field_width_um"],
        )
        regions.update(
            original=regions["original-A"] | regions["original-B"],
            control=regions["control-A"] | regions["control-B"],
        )
        regions["all_four"] = regions["original"] | regions["control"]
        intact, affine = original.e364.apply_direct(
            np.zeros(len(xy), bool), row["x"], row["w"], row["b"]
        )
        centered = row["x"] @ row["w"] + row["b"] - affine
        bound = original.e364.float32_projection_bound(row["x"], row["w"], row["b"])
        high = masks[:, 1] > 0.90
        results.append(
            {
                "source_case": case["scores"]["experiment"],
                "intact_index": intact,
                "original_cm5_tiles": len(xy),
                "fields": {
                    name: {
                        "cancer_gt_0p90": audit_scope(
                            row, field & high, intact, affine, centered, bound
                        ),
                        "all_cm5": audit_scope(
                            row, field, intact, affine, centered, bound
                        ),
                    }
                    for name, field in regions.items()
                },
            }
        )
        return prior

    output_arg = sys.argv.index("--output") + 1
    destination = Path(sys.argv[output_arg])
    with tempfile.TemporaryDirectory(prefix="e451-parent-") as directory:
        parent = Path(directory) / "e378.json"
        arguments = sys.argv.copy()
        arguments[output_arg] = str(parent)
        with (
            patch.object(original, "evaluate", capture),
            patch.object(sys, "argv", arguments),
        ):
            original.main()
        original.require(
            parent.read_bytes() == REFERENCE.read_bytes(),
            "Complete E378 replay differs from the original audit",
        )
    original.require(
        {result["source_case"] for result in results} == {"E280", "E285"}
        and len(results) == 2,
        "Expected two original positive-index misses",
    )
    output = {
        "experiment": "E451",
        "original_e378_sha256": original.prior.sha(REFERENCE),
        "worker_sha256": original.prior.sha(Path(__file__)),
        "results": sorted(results, key=lambda row: row["source_case"]),
    }
    with destination.open("x") as stream:
        json.dump(output, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    run()
