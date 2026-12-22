"""E641 stacking with a working family bootstrap (E641-1).

E641 calls ``stratified_record_draws(families, target < 0.0, ...)``, but the
signature is ``(labels, records, ...)``. Every draw then holds each slide exactly
once, so the paired intervals would have zero width and the draw digest cannot
match the pinned E563 digest. This worker runs E641 unchanged except for that
call, the BLAS thread limit, which follows E636, and the check of the two PANTHER
arms. Those are refitted here, and the fit is not exactly repeatable: k-means adds
the partial sums of its threads in the order in which they finish. Their difference
from E636-1 is reported. Every contrast compares arms of this run. The persisted
arms (E563, E631 and E635) must still replay within 1e-10.
"""

import argparse
import json
import os
from pathlib import Path

from threadpoolctl import threadpool_limits

from scripts.ml import run_e641_h1_mil_panther_fcos_stack as e641
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws


EXPERIMENT = "E641-1"
REFITTED = ("panther_c24_epi", "panther_c24_epi_plus_fcos_inter")
archived_summary = e641.summarize_cohort


def family_draws(families, high_risk, iterations, seed):
    """Take E641's arguments and resample families within the E563 sign strata."""
    return stratified_record_draws(~high_risk, families, iterations, seed)


def summarize_cohort(cohort, target, families, scores, witnesses, *args, **options):
    """Check the persisted arms and report the refitted ones."""
    persisted = {arm: row for arm, row in witnesses.items() if arm not in REFITTED}
    try:
        summary = archived_summary(
            cohort, target, families, scores, persisted, *args, **options
        )
    except ValueError as error:
        # These messages hold aggregates only, and the Job hides stderr.
        print(json.dumps({"stopped_by": str(error)}), flush=True)
        raise
    summary["refit_abs_diff_from_e636_1"] = {
        arm: {
            metric: abs(summary["arm_metrics"][arm][metric] - expected)
            for metric, expected in witnesses[arm].items()
        }
        for arm in REFITTED
        if arm in witnesses
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    e641.EXPERIMENT = EXPERIMENT
    e641.stratified_record_draws = family_draws
    e641.summarize_cohort = summarize_cohort
    # E641 forced one thread. This run uses the setting of E636.
    with threadpool_limits(limits=int(os.environ.get("OMP_NUM_THREADS", "4"))):
        result = e641.run(config, args.scratch)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
