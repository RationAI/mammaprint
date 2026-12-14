"""Estimate validation AUROC changes from the mean-pooled baseline."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest
from scripts.ml.e595_ridge_core import (
    ARM,
    DRAWS,
    PREDICTIONS,
    SEED,
    arm_metrics,
    paired_contrast,
)
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.panther_core import load_dev_cohort
from scripts.ml.run_e642_e636_test_inference import mark
from scripts.ml.run_e653_c16_validation_refinement_ci import (
    ARMS,
    paired_intervals,
    replay_validation,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file


def baseline_scores(config, cohort):
    pinned = config["baseline"]
    manifest = json.loads(check_file(pinned["manifest"]).read_bytes())
    if (
        manifest["experiment"] != "E563"
        or manifest["roster_sha256"] != config["reference_roster"]["sha256"]
        or manifest["mapping_sha256"] != config["data_mapping"]["sha256"]
    ):
        raise ValueError("The pinned E563 baseline uses a different roster")
    predictions = Path(pinned["predictions"])
    if file_digest(predictions) != manifest["artifacts"][PREDICTIONS]:
        raise ValueError("The E563 prediction bundle failed checksum verification")
    val = cohort.val_idx
    with np.load(predictions, allow_pickle=False) as data:
        if not np.array_equal(data["val_ids"], cohort.ids[val]):
            raise ValueError("The E563 validation slide order differs from E636")
        scores = data[f"{ARM}__validation_304"]
    if scores.shape != (len(val),) or not np.isfinite(scores).all():
        raise ValueError("The baseline validation scores are incomplete or invalid")
    observed = arm_metrics(cohort.target[val], scores)
    for name, value in observed.items():
        if not np.isclose(value, pinned["metrics"][name], atol=1e-10, rtol=0):
            raise ValueError(f"The E563 baseline does not replay E636 for {name}")
    return scores, observed


def run(config, scratch):
    mark(scratch, "baseline-inputs")
    cohort = load_dev_cohort(config)
    baseline, metrics = baseline_scores(config, cohort)
    scores, betas = replay_validation(config, cohort, scratch)
    val = cohort.val_idx
    target, families = cohort.target[val], cohort.families[val]
    mark(scratch, "paired-validation-bootstrap")
    summary = paired_intervals(
        target, families, scores, betas, config["witness"], config["replay_tolerances"]
    )
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    summary["arm_metrics"]["uniform"] = metrics
    summary["contrasts"].update(
        {
            f"{arm}_minus_uniform": paired_contrast(
                target, scores[arm], baseline, draws
            )
            for arm in ARMS[-2:]
        }
    )
    return {
        "experiment": "E654",
        "source_experiment": "E636",
        "baseline_experiment": "E563",
        "fit_slides": 1427,
        "bootstrap_draws": DRAWS,
        "bootstrap_seed": SEED,
        "cohorts": {"validation_304": summary},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4):
        result = run(json.loads(args.config.read_bytes()), args.scratch)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
