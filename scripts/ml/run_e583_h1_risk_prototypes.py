"""Add fold-fitted risk-prototype similarity features to the H1 ridge (E583).

Inside each outer fit (the five original folds and the family-purged validation
fit), tiles are centered on the fit partition's tile mean (the count-weighted mean
of the stored E563 slide means) and L2-normalized. The high-risk prototype is the
slide-weighted mean of the normalized tiles of fit slides with index <= -0.30, the
low-risk prototype the same for index >= +0.30; both are unit-normalized. A slide's
four scalars are the mean cosine similarity of its top-5 and top-50 tiles to each
prototype (all tiles when it has fewer).

Fit slides get cross-fitted scalars: prototypes from the other inner family-grouped
folds of the same outer fit, with the outer fit's center. Assessed slides get
scalars from prototypes of the whole outer fit. The scalars are standardized on the
fit slides and appended to the E563 slide mean scaled by its fit-only centered
feature energy; the ridge then uses alpha 1 with an unpenalized intercept. With no
scalars this is exactly the E563 head, which the worker checks to 1e-10.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.ml import h1_tile_bag_common as common
from scripts.ml.run_e563_h1_residual90_ridge import ALPHA, STRONG, TOL
from scripts.ml.run_l1_mask_pool_ridge import solve_dual


EXPERIMENT = "E583"
TOPS = (5, 50)
SCALARS = ("high_top5", "high_top50", "low_top5", "low_top50")
ARMS = {
    "mean_plus_prototypes": (True, (0, 1, 2, 3)),
    "mean_plus_top5": (True, (0, 2)),
    "mean_plus_top50": (True, (1, 3)),
    "prototypes_only": (False, (0, 1, 2, 3)),
}
PAIRS = tuple((arm, "e563") for arm in ARMS)
GO = PAIRS[:1]


def unit_rows(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if (norm <= 0).any():
        raise ValueError("A zero vector cannot be normalized")
    return x / norm


def centers_of(parts, features, counts):
    """Tile-weighted mean of each outer fit partition."""
    out = {}
    for part in parts:
        w = counts[part.fit].astype(np.float64)
        out[part.name] = w @ features[part.fit].astype(np.float64) / w.sum()
    return out


def prototypes(directions, target):
    """Unit high-risk and low-risk prototypes from per-slide mean directions."""
    high, low = target <= -STRONG, target >= STRONG
    if not high.any() or not low.any():
        raise ValueError("A prototype has no eligible slides")
    return unit_rows(np.stack((directions[high].mean(0), directions[low].mean(0))))


def similarity_scalars(units, protos, tops=TOPS):
    """Top-k mean cosine similarities, ordered as ``SCALARS``."""
    sims = -np.sort(-(units @ protos.T), axis=0)
    return np.array([sims[: min(k, len(sims)), c].mean() for c in (0, 1) for k in tops])


def augmented_scores(gram, target, fit, assess, z_fit, z_held, with_mean=True):
    """E563 dual ridge on [mean / sqrt(energy), standardized scalars], alpha 1."""
    kernel = z_fit @ z_fit.T
    cross = z_held @ z_fit.T
    if with_mean:
        k = gram[np.ix_(fit, fit)]
        variance = float(k.diagonal().mean() - k.mean())
        kernel = kernel + k / variance
        cross = cross + gram[np.ix_(assess, fit)] / variance
    coefficients, intercept = solve_dual(kernel, target[fit], ALPHA)
    scores = (cross - kernel.mean(axis=0)) @ coefficients[:, 0] + intercept
    return scores, z_fit.T @ coefficients[:, 0]


def standardize(z_fit, z_held):
    mean, sd = z_fit.mean(0), z_fit.std(0)
    if (sd <= 0).any():
        raise ValueError("A prototype scalar is constant on the fit slides")
    return (z_fit - mean) / sd, (z_held - mean) / sd


def leakage(z_fit, y_fit, z_held, y_held):
    """Cross-fitted fit-slide scalars against held-out scalars, per scalar."""
    out = {}
    for j, name in enumerate(SCALARS):
        out[name] = {
            "fit_mean_sd": [float(z_fit[:, j].mean()), float(z_fit[:, j].std())],
            "held_mean_sd": [float(z_held[:, j].mean()), float(z_held[:, j].std())],
            "fit_auroc": float(roc_auc_score(y_fit >= 0, z_fit[:, j])),
            "held_auroc": float(roc_auc_score(y_held >= 0, z_held[:, j])),
        }
    return out


def run(config, output, scratch, threads):
    common.check_paths(output, scratch)
    started = perf_counter()
    dev = common.development(config)
    loaded, receipt = common.load_e563(config["e563"])
    with threadpool_limits(limits=threads, user_api="blas"):
        features, counts, baseline, draws, replayed = common.replay(
            dev, loaded, config["expected"]
        )
    print("The E563 replay matched every stored score.", flush=True)
    target = dev.target
    parts = common.partitions(dev)
    centers = centers_of(parts, features, counts)
    bags = common.Bags(config["archive"], dev, scratch, features, counts)

    # Pass 1: per-slide mean normalized tile under every outer center that fits it.
    fitted = {}
    inner_of = {}
    for part in parts:
        for row in part.fit:
            fitted.setdefault(int(row), []).append(part.name)
        for k, _, held in part.inner:
            inner_of |= {(part.name, int(r)): k for r in held}
    directions = {p.name: np.full((len(dev.ids), common.WIDTH), np.nan) for p in parts}

    def first(position, _, vectors):
        x = vectors.astype(np.float64)
        return [unit_rows(x - centers[n]).mean(0) for n in fitted[position]]

    with threadpool_limits(limits=1):
        for position, values in bags.map(first, sorted(fitted), "Directions"):
            for name, value in zip(fitted[position], values, strict=True):
                directions[name][position] = value
    protos = {}
    for part in parts:
        protos[part.name] = prototypes(
            directions[part.name][part.fit], target[part.fit]
        )
        for k, fit, _ in part.inner:
            protos[part.name, k] = prototypes(directions[part.name][fit], target[fit])
    del directions

    # Pass 2: cross-fitted scalars for fit slides, full-fit scalars for held slides.
    contexts = {}
    for part in parts:
        for row in part.assess:
            contexts.setdefault(int(row), []).append((part.name, part.name))
        for row in part.fit:
            key = (part.name, inner_of[part.name, int(row)])
            contexts.setdefault(int(row), []).append((part.name, key))

    def second(position, _, vectors):
        x = vectors.astype(np.float64)
        return [
            similarity_scalars(unit_rows(x - centers[c]), protos[key])
            for c, key in contexts[position]
        ]

    scalars = {p.name: np.full((len(dev.ids), len(SCALARS)), np.nan) for p in parts}
    with threadpool_limits(limits=1):
        for position, values in bags.map(second, range(len(dev.ids)), "Similarity"):
            for (name, _), value in zip(contexts[position], values, strict=True):
                scalars[name][position] = value

    gram = features.astype(np.float64) @ features.astype(np.float64).T
    values = {arm: {} for arm in ("mean_only", *ARMS)}
    ledger = []
    with threadpool_limits(limits=threads, user_api="blas"):
        for part in parts:
            raw_fit, raw_held = (
                scalars[part.name][part.fit],
                scalars[part.name][part.assess],
            )
            z_fit, z_held = standardize(raw_fit, raw_held)
            values["mean_only"][part.name], _ = augmented_scores(
                gram, target, part.fit, part.assess, z_fit[:, :0], z_held[:, :0]
            )
            weights = {}
            for arm, (with_mean, cols) in ARMS.items():
                values[arm][part.name], w = augmented_scores(
                    gram,
                    target,
                    part.fit,
                    part.assess,
                    z_fit[:, cols],
                    z_held[:, cols],
                    with_mean,
                )
                names = [SCALARS[c] for c in cols]
                weights[arm] = dict(zip(names, w.tolist(), strict=True))
            ledger.append(
                {
                    "partition": part.name,
                    "fit_slides": len(part.fit),
                    "assessed_slides": len(part.assess),
                    "prototype_slides_high_low": [
                        int((target[part.fit] <= -STRONG).sum()),
                        int((target[part.fit] >= STRONG).sum()),
                    ],
                    "scalar_weights": weights,
                    "leakage_check": leakage(
                        raw_fit, target[part.fit], raw_held, target[part.assess]
                    ),
                }
            )
    scores = {"e563": baseline}
    scores |= {arm: common.cohort_scores(dev, parts, v) for arm, v in values.items()}
    mean_only = {
        c: float(np.max(np.abs(scores["mean_only"][c] - baseline[c])))
        for c in common.COHORTS
    }
    if max(mean_only.values()) > TOL:
        raise ValueError("The mean block alone does not reproduce E563")
    del scores["mean_only"]
    gaps = [
        item["fit_auroc"] - item["held_auroc"]
        for entry in ledger[:-1]
        for item in entry["leakage_check"].values()
    ]
    aggregate = common.header(EXPERIMENT, receipt, bags, replayed)
    aggregate.update(
        recipe="E563 mean plus cross-fitted top-k risk-prototype similarities, alpha 1",
        mean_block_replay_max_abs_difference=mean_only,
        mean_fit_minus_held_scalar_auroc_outer_folds=float(np.mean(gaps)),
        partitions=ledger,
        cohorts=common.report(dev, scores, PAIRS, draws, GO),
        elapsed_seconds=perf_counter() - started,
    )
    arrays = {
        "predictions.private.npz": {
            "train_ids": dev.ids[dev.train],
            "val_ids": dev.ids[dev.val],
            **{f"{a}__{c}": s for a, per in scores.items() for c, s in per.items()},
        },
        "scalars.private.npz": {"slide_ids": dev.ids, **scalars},
    }
    return common.write_output(output, EXPERIMENT, aggregate, arrays, config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    os.umask(0o077)
    aggregate = run(
        json.loads(args.config.read_bytes()), args.output, args.scratch, args.threads
    )
    print(json.dumps(aggregate, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
