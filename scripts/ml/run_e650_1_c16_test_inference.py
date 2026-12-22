"""Score the frozen E649-1 C16 model on the historical test set.

The E650 worker does the scoring. This rerun gives it corrected epithelium scores,
then compares AUROC with the saved E650 predictions on the same slides.
"""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import digest, load_membership, write_json
from scripts.ml import run_e650_e636_c16_test_inference as e650
from scripts.ml.e595_ridge_core import (
    TOL,
    arm_metrics,
    cohort_draws,
    draw_digest,
    miss_transitions,
    paired_contrast,
)
from scripts.ml.record_families import canonical_family
from scripts.ml.run_corrected_epithelium import install, load_scores
from scripts.ml.run_l1_mask_pool_ridge import check_file


EXPERIMENT = "E650-1"


def check_bundle(config, review):
    """Refuse a model that was fitted on other epithelium scores than the test uses."""
    if (
        review["experiment"] != "E649-1"
        or review["epithelium_scores"]["column"]
        != config["epithelium_scores"]["column"]
        or review["artifacts"][Path(config["frozen_model"]).name]
        != config["frozen_model_sha256"]
    ):
        raise ValueError("Expected the pinned E649-1 fit on the same epithelium score")


def load_predictions(path):
    with np.load(path, allow_pickle=False) as data:
        return data["ids"], data["scores"]


def compare(config, candidate, baseline):
    """Compare both models on the same slides and the same family resamples."""
    (ids, scores), (baseline_ids, baseline_scores) = candidate, baseline
    if not np.array_equal(ids, baseline_ids):
        raise ValueError("E650 scored another test roster")
    labels = load_membership(check_file(config["data_mapping"]), labels="test")
    target = np.array([labels[slide].target for slide in ids], dtype=np.float64)
    families = np.array([canonical_family(labels[slide].record_num) for slide in ids])
    replay = abs(
        arm_metrics(target, baseline_scores)["auroc"] - config["baseline"]["auroc"]
    )
    if not replay <= TOL:
        raise ValueError("The saved predictions do not give the recorded E650 AUROC")
    draws = cohort_draws(target, families)
    return {
        "baseline": "E650",
        "primary_metric": "delta_auroc",
        "baseline_auroc_replay_abs_delta": replay,
        "bootstrap_draws": len(draws),
        "bootstrap_draw_sha256": draw_digest(draws),
        **paired_contrast(target, scores, baseline_scores, draws),
        **miss_transitions(target, scores, baseline_scores),
    }


def run(config, output, scratch):
    if output.exists() or output.is_symlink():
        raise FileExistsError("Use a new protected output directory")
    review = json.loads(Path(config["review_receipt"]).read_bytes())
    check_bundle(config, review)
    baseline = load_predictions(check_file(config["baseline"]["predictions"]))
    install(load_scores(config["epithelium_scores"]))
    # E650 accepts only a receipt named E649. The bundle passed the check above.
    receipt = scratch / "review-receipt.json"
    write_json(receipt, review | {"experiment": "E649"})
    with TemporaryDirectory(prefix=".e650-1-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        result = e650.run(config | {"review_receipt": str(receipt)}, stage, scratch)
        e650.mark(scratch, "paired-comparison")
        result |= {
            "experiment": EXPERIMENT,
            "config_sha256": digest(config),
            "source_experiment": review["experiment"],
            "epithelium_scores": config["epithelium_scores"],
            "paired_comparison": compare(
                config, load_predictions(stage / e650.TEST), baseline
            ),
        }
        write_json(stage / "aggregate.json", result)
        e650.mark(scratch, "publish")
        stage.rename(output)
    return result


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
