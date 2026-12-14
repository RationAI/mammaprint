"""Replay the archived E636 C16 model and render validation prototype examples."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml.e595_ridge_core import POOL_WORKERS, arm_metrics, purged_indices
from scripts.ml.run_e628_h1_panther_epithelial_fcos import fetch_fcos_densities
from scripts.ml.run_e636_h1_panther_multiscale_epi_fcos import (
    fit_multiscale_prototypes,
    gram_ridge_with_fcos_modes,
)
from scripts.ml.run_e642_e636_test_inference import (
    check_beta,
    check_replay,
    design_gram,
    dev_samples,
    encode,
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
    model = fit_multiscale_prototypes(np.concatenate([samples[i] for i in fit]), (C,))[
        C
    ]
    del samples
    idx = np.r_[fit, val]

    def prototype_block(index):
        slide, split = cohort.ids[index], cohort.splits[index]
        return encode(archives[split], slide, scratch, model)[1]

    mark(scratch, "validation-encode")
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        blocks = np.asarray(list(pool.map(prototype_block, idx)), dtype=np.float64)
    train_density, val_density = fetch_fcos_densities(
        cohort.ids[train], cohort.ids[val], config["fcos"]
    )
    densities = np.empty(len(cohort.ids), dtype=np.float64)
    densities[train], densities[val] = train_density, val_density
    mark(scratch, "validation-fit-interaction")
    _, _, scores, beta = gram_ridge_with_fcos_modes(
        design_gram(means[idx], blocks),
        None,
        cohort.target[idx],
        np.log1p(densities[idx]),
        cohort.families[idx],
        cohort.folds[idx],
        np.arange(len(fit)),
        np.arange(len(fit), len(idx)),
    )
    del blocks, means
    mark(scratch, "validation-replay-check")
    check_beta(beta, config["witness"]["validation_beta"])
    deltas = check_replay(
        arm_metrics(cohort.target[val], scores), config["witness"]["validation_metrics"]
    )
    return publish_review(
        model,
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
