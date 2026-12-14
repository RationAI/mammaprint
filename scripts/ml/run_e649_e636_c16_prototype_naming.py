"""Replay the archived E636 C16 model and render validation prototype examples."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml.e595_ridge_core import (
    TOL,
    arm_metrics,
    dual_predictions,
    purged_indices,
)
from scripts.ml.run_e628_h1_panther_epithelial_fcos import (
    ALPHA_ONE,
    fetch_fcos_densities,
)
from scripts.ml.run_e636_h1_panther_multiscale_epi_fcos import (
    SCALES,
    _encode_fold_multiscale,
    apply_ols_fcos_interaction,
    fit_multiscale_prototypes,
    gram_ridge_with_fcos_modes,
)
from scripts.ml.run_e642_e636_test_inference import (
    ReplayMismatchError,
    dev_samples,
    mark,
)
from scripts.ml.run_e648_e636_prototype_naming import open_review_inputs, publish_review


EXPERIMENT = "E649"
C = 16
ARM = "panther_c16_epi_plus_fcos_inter"


def check_c16_replay(metrics, beta, witness, tolerances):
    deltas = {
        key: abs(metrics[key] - value)
        for key, value in witness["validation_metrics"].items()
    }
    beta_deltas = np.abs(np.asarray(beta) - witness["validation_beta"])
    if not np.isfinite(beta_deltas).all() or beta_deltas.max() > tolerances["beta"]:
        raise ReplayMismatchError("FCOS interaction coefficients", beta_deltas)
    if any(
        not np.isfinite(delta)
        or delta > tolerances["index_mae" if key == "index_mae" else "other_metrics"]
        for key, delta in deltas.items()
    ):
        raise ReplayMismatchError("metrics", list(deltas.values()))
    return {
        "validation": deltas,
        "validation_beta_max_abs_delta": float(beta_deltas.max()),
        "absolute_tolerances": tolerances,
    }


def freeze_model(
    model, means, blocks, target, gram, fit, val, log_density, beta, scores
):
    """Convert the frozen linear-kernel ridge head to feature-space weights."""
    _, dual, intercept, variance = dual_predictions(gram, target, fit, val, ALPHA_ONE)
    weights = dual[:, 0] / variance
    gram_mean = gram[np.ix_(fit, fit)].mean(axis=0)
    mean_weights = means[fit].T @ weights
    prototype_weights = blocks[fit].T @ weights
    offset = intercept - gram_mean @ weights
    h1 = means[val] @ mean_weights + blocks[val] @ prototype_weights + offset
    replay = apply_ols_fcos_interaction(beta, h1, log_density[val])
    if not np.allclose(replay, scores, atol=TOL, rtol=0):
        raise ValueError("Frozen C16 head differs from its validation scores")
    components = model.pca.components_
    # Randomized PCA keeps the first rows of a padded Fortran-order matrix.
    # Preserve its leading dimension so projection uses the same BLAS layout.
    if components.strides[0] == components.itemsize:
        rows = components.strides[1] // components.itemsize
        storage = np.zeros(
            (rows, components.shape[1]), dtype=components.dtype, order="F"
        )
        storage[: components.shape[0]] = components
        components = storage
    return {
        "pca_mean": model.pca.mean_,
        "pca_components": components,
        "pca_explained_variance": model.pca.explained_variance_,
        "gmm_weights": model.gmm.weights_,
        "gmm_means": model.gmm.means_,
        "gmm_covariances": model.gmm.covariances_,
        "gmm_precisions_cholesky": model.gmm.precisions_cholesky_,
        "mean_weights": mean_weights,
        "prototype_weights": prototype_weights,
        "ridge_offset": offset,
        "fcos_beta": beta,
    }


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
    train_density, val_density = fetch_fcos_densities(
        cohort.ids[train], cohort.ids[val], config["fcos"]
    )
    densities = np.empty(len(cohort.ids), dtype=np.float64)
    densities[train], densities[val] = train_density, val_density
    mark(scratch, "validation-fit-interaction")
    fit_local, val_local = np.arange(len(fit)), np.arange(len(fit), len(idx))
    log_density = np.log1p(densities[idx])
    _, _, scores, beta = gram_ridge_with_fcos_modes(
        mean_gram,
        prototype_gram,
        cohort.target[idx],
        log_density,
        cohort.families[idx],
        cohort.folds[idx],
        fit_local,
        val_local,
    )
    mark(scratch, "validation-replay-check")
    metrics = arm_metrics(cohort.target[val], scores)
    interaction = np.asarray(beta["interaction"])
    tolerances = config.get(
        "replay_tolerances", dict.fromkeys(("beta", "index_mae", "other_metrics"), TOL)
    )
    try:
        replay = check_c16_replay(metrics, interaction, config["witness"], tolerances)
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
    frozen_model = freeze_model(
        models[C],
        means[idx],
        c16,
        cohort.target[idx],
        mean_gram + prototype_gram,
        fit_local,
        val_local,
        log_density,
        interaction,
        scores,
    )
    del c16, means, mean_gram, prototype_gram
    return publish_review(
        models[C],
        cohort,
        archives,
        output,
        scratch,
        experiment=EXPERIMENT,
        arm=ARM,
        fit_slides=len(fit),
        replay=replay,
        frozen_model=frozen_model,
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
