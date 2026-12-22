"""Score the test split with the corrected E636-1 C24 arm (E642-1).

``run_corrected_epithelium`` starts this worker on the corrected epithelium scores.
It runs E642 and widens only its replay checks. E642 allows a difference of 1e-10,
but the prototype fits are not exactly repeatable, even on one node: E649 and E657
moved FCOS coefficients by up to 5.4e-6 and grouped OOF AUROC by 3.9e-6. The config
lists the accepted differences. Every metric without an entry keeps the E642 bound.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.ml import run_e642_e636_test_inference as e642


EXPERIMENT = "E642-1"


def bounded_checks(tolerances):
    """Return the E642 metric and coefficient checks with the given tolerances."""

    def check_replay(actual, expected):
        deltas = {name: abs(value - expected[name]) for name, value in actual.items()}
        if any(
            not np.isfinite(delta) or delta > tolerances.get(name, e642.TOL)
            for name, delta in deltas.items()
        ):
            raise e642.ReplayMismatchError("metrics", list(deltas.values()))
        return deltas

    def check_beta(beta, expected):
        deltas = np.abs(np.asarray(beta["interaction"]) - expected)
        if not np.isfinite(deltas).all() or deltas.max() > tolerances["beta"]:
            raise e642.ReplayMismatchError("FCOS interaction coefficients", deltas)

    return check_replay, check_beta


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--config", type=Path, required=True)
    config = json.loads(parser.parse_known_args()[0].config.read_bytes())
    e642.EXPERIMENT = EXPERIMENT
    e642.check_replay, e642.check_beta = bounded_checks(config["replay_tolerances"])
    e642.main()


if __name__ == "__main__":
    main()
