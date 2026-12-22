"""E641 stacking with a working family bootstrap (E641-1).

E641 calls ``stratified_record_draws(families, target < 0.0, ...)``, but the
signature is ``(labels, records, ...)``. Every draw then holds each slide exactly
once, so the paired intervals would have zero width and the draw digest cannot
match the pinned E563 digest. This worker runs E641 unchanged except for that
call and for the BLAS thread limit, which follows the E636 run it replays.
"""

import argparse
import json
import os
from pathlib import Path

from threadpoolctl import threadpool_limits

from scripts.ml import run_e641_h1_mil_panther_fcos_stack as e641
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws


EXPERIMENT = "E641-1"


def family_draws(families, high_risk, iterations, seed):
    """Take E641's arguments and resample families within the E563 sign strata."""
    return stratified_record_draws(~high_risk, families, iterations, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    e641.EXPERIMENT = EXPERIMENT
    e641.stratified_record_draws = family_draws
    # E641 forced one thread. The prototype fits only replay under E636's setting.
    with threadpool_limits(limits=int(os.environ.get("OMP_NUM_THREADS", "4"))):
        result = e641.run(config, args.scratch)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
