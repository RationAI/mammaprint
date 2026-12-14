"""Replay the three C16 configurations needed for paired validation AUROC CIs."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml.e595_ridge_core import (
    DRAWS,
    SEED,
    arm_metrics,
    draw_digest,
    open_archives,
    paired_contrast,
    purged_indices,
)
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.panther_core import load_dev_cohort
from scripts.ml.run_e628_h1_panther_epithelial_fcos import fetch_fcos_densities
from scripts.ml.run_e636_h1_panther_multiscale_epi_fcos import (
    SCALES,
    _encode_fold_multiscale,
    fit_multiscale_prototypes,
    gram_ridge_with_fcos_modes,
)
from scripts.ml.run_e642_e636_test_inference import dev_samples, mark


EXPERIMENT = "E653"
ARMS = (
    "panther_c16_epi",
    "panther_c16_epi_plus_fcos_lin",
    "panther_c16_epi_plus_fcos_inter",
)


def replay_validation(config, cohort, scratch):
    train, val = cohort.train_idx, cohort.val_idx
    fit = purged_indices(cohort.families, train, val)
    if len(fit) != 1427:
        raise ValueError("The validation fit roster differs from E636")
    archives, inventory = open_archives(config["archive"], cohort.roster)
    if inventory != config["archive"]["inventory"]:
        raise ValueError("The archive inventory differs from E636")

    # Use the same PCA, prototype encoding and Gram matrix order as E649.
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
    mean_gram = (means @ means.T)[np.ix_(idx, idx)]
    prototype_gram = c16 @ c16.T
    del c16, means

    train_density, val_density = fetch_fcos_densities(
        cohort.ids[train], cohort.ids[val], config["fcos"]
    )
    density = np.empty(len(cohort.ids), dtype=np.float64)
    density[train], density[val] = train_density, val_density
    mark(scratch, "fit-validation-configurations")
    h1, linear, interaction, betas = gram_ridge_with_fcos_modes(
        mean_gram,
        prototype_gram,
        cohort.target[idx],
        np.log1p(density[idx]),
        cohort.families[idx],
        cohort.folds[idx],
        np.arange(len(fit)),
        np.arange(len(fit), len(idx)),
    )
    return dict(zip(ARMS, (h1, linear, interaction), strict=True)), betas


def paired_intervals(target, families, scores, betas, witness, tolerances):
    metrics = {arm: arm_metrics(target, scores[arm]) for arm in ARMS}
    for arm, observed in metrics.items():
        for key, value in observed.items():
            tolerance = tolerances[
                "index_mae" if key == "index_mae" else "other_metrics"
            ]
            if not np.isclose(
                value, witness["arm_metrics"][arm][key], atol=tolerance, rtol=0
            ):
                raise ValueError(f"{arm} does not reproduce E636 for {key}")
    for mode in ("linear", "interaction"):
        if not np.allclose(
            betas[mode], witness["betas"][mode], atol=tolerances["beta"], rtol=0
        ):
            raise ValueError(f"The {mode} fusion coefficients differ from E636")

    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    actual_digest = draw_digest(draws)
    if actual_digest != witness["bootstrap_draw_sha256"]:
        raise ValueError("Paired bootstrap draws differ from E636 on validation")
    return {
        "slides": len(target),
        "families": len(set(families)),
        "bootstrap_draw_sha256": actual_digest,
        "arm_metrics": metrics,
        "contrasts": {
            f"{candidate}_minus_{baseline}": paired_contrast(
                target, scores[candidate], scores[baseline], draws
            )
            for baseline, candidate in pairwise(ARMS)
        },
    }


def run(config, scratch):
    mark(scratch, "validation-inputs")
    cohort = load_dev_cohort(config)
    scores, betas = replay_validation(config, cohort, scratch)
    val = cohort.val_idx
    mark(scratch, "paired-validation-bootstrap")
    summary = paired_intervals(
        cohort.target[val],
        cohort.families[val],
        scores,
        betas,
        config["witness"],
        config["replay_tolerances"],
    )
    return {
        "experiment": EXPERIMENT,
        "source_experiment": "E636",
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
