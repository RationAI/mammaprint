"""Refit, freeze and review the E636-1 C16 model on corrected epithelium scores.

The E649 worker does the fit, the replay check and the review pages. This rerun
replaces the epithelium column before the first archive read and records the
scores in the receipt, so that E650-1 can refuse any other bundle.

The fit is not exactly repeatable: scikit-learn's k-means adds the partial sums of
its threads in the order in which they finish, and that can move the prototypes. The
frozen model is therefore a refit of the selected E636-1 model. Its sign metrics must
be the same, and AUROC, index MAE and the FCOS coefficients must be close.
"""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import write_json
from scripts.ml import run_e648_e636_prototype_naming as review
from scripts.ml import run_e649_e636_c16_prototype_naming as e649
from scripts.ml.run_corrected_epithelium import install, load_scores
from scripts.ml.run_e642_e636_test_inference import ReplayMismatchError


EXPERIMENT = "E649-1"
archived_page = review.naming_html
archived_check = e649.check_c16_replay


def naming_page(*args, **kwargs):
    # The shared page names the source model in its title and heading.
    return archived_page(*args, **kwargs).replace("E636 C16", "E636-1 C16")


def check_refit(metrics, beta, witness, tolerances):
    """Run the E649 check with a separate bound for AUROC."""
    reference = witness["validation_metrics"]["auroc"]
    delta = abs(metrics["auroc"] - reference)
    if not delta <= tolerances["auroc"]:
        raise ReplayMismatchError("AUROC", [delta])
    replay = archived_check(metrics | {"auroc": reference}, beta, witness, tolerances)
    replay["validation"]["auroc"] = delta
    return replay


def run(config, output, scratch):
    if output.exists() or output.is_symlink():
        raise FileExistsError("Use a new protected output directory")
    install(load_scores(config["epithelium_scores"]))
    e649.EXPERIMENT = EXPERIMENT
    e649.check_c16_replay = check_refit
    review.naming_html = naming_page
    with TemporaryDirectory(prefix=".e649-1-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        summary = e649.run(config, stage, scratch)
        summary["epithelium_scores"] = config["epithelium_scores"]
        write_json(stage / "aggregate.json", summary)
        stage.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "output", "scratch"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.scratch.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4):
        result = run(json.loads(args.config.read_bytes()), args.output, args.scratch)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
