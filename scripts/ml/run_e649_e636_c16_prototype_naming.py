"""Replay the archived E636 C16 model and render validation prototype examples."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml.e595_ridge_core import arm_metrics, purged_indices
from scripts.ml.run_e628_h1_panther_epithelial_fcos import fetch_fcos_densities
from scripts.ml.run_e636_h1_panther_multiscale_epi_fcos import (
    SCALES,
    _encode_fold_multiscale,
    fit_multiscale_prototypes,
    gram_ridge_with_fcos_modes,
)
from scripts.ml.run_e642_e636_test_inference import (
    ReplayMismatchError,
    check_beta,
    check_replay,
    dev_samples,
    mark,
)
from scripts.ml.run_e648_e636_prototype_naming import open_review_inputs, publish_review


EXPERIMENT = "E649"
C = 16
ARM = "panther_c16_epi_plus_fcos_inter"


def run(config, output, scratch):
    cohort, archives = open_review_inputs(config, output, scratch)
    train, val = cohort.train_idx, cohort.val_idx
    fit = purged_indices(cohort.families, train, val)
    if len(fit) != config["expected_fit_slides"]:
        raise ValueError("The C16 fit roster differs from archived E636")
    mark(scratch, "validation-fit-prototypes")
    means, samples = dev_samples(cohort, archives, scratch)
    models = fit_multiscale_prototypes(
        np.concatenate([samples[i] for i in fit]), SCALES
    )
    del samples
    idx = np.r_[fit, val]
    mark(scratch, "validation-encode")
    blocks, _ = _encode_fold_multiscale(
        idx, cohort.ids, cohort.splits, archives, models, scratch
    )
    c16 = blocks.pop("c16_epi").astype(np.float64)
    del blocks
    # Match the archived E636 full-roster mean Gram and separate prototype Gram.
    mean_gram = (means @ means.T)[np.ix_(idx, idx)]
    prototype_gram = c16 @ c16.T
    del c16, means
    train_density, val_density = fetch_fcos_densities(
        cohort.ids[train], cohort.ids[val], config["fcos"]
    )
    densities = np.empty(len(cohort.ids), dtype=np.float64)
    densities[train], densities[val] = train_density, val_density
    mark(scratch, "validation-fit-interaction")
    _, _, scores, beta = gram_ridge_with_fcos_modes(
        mean_gram,
        prototype_gram,
        cohort.target[idx],
        np.log1p(densities[idx]),
        cohort.families[idx],
        cohort.folds[idx],
        np.arange(len(fit)),
        np.arange(len(fit), len(idx)),
    )
    mark(scratch, "validation-replay-check")
    metrics = arm_metrics(cohort.target[val], scores)
    try:
        check_beta(beta, config["witness"]["validation_beta"])
        deltas = check_replay(metrics, config["witness"]["validation_metrics"])
    except ReplayMismatchError as exc:
        print(
            json.dumps(
                {
                    "experiment": EXPERIMENT,
                    "stage": "validation-replay-check",
                    "failed_check": exc.component,
                    "max_abs_delta": exc.max_abs_delta,
                    "validation_auroc_delta": metrics["auroc"]
                    - config["witness"]["validation_metrics"]["auroc"],
                    "validation_mae_delta": metrics["index_mae"]
                    - config["witness"]["validation_metrics"]["index_mae"],
                }
            ),
            flush=True,
        )
        raise
    return publish_review(
        models[C],
        cohort,
        archives,
        output,
        scratch,
        experiment=EXPERIMENT,
        arm=ARM,
        fit_slides=len(fit),
        replay={"validation": deltas},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.scratch.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4):
        result = run(json.loads(args.config.read_bytes()), args.output, args.scratch)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
