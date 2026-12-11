"""Fit a tile-level ridge and pool its tile scores at the upper risk quartile (E576).

Every tile carries its slide's index. Up to 512 tiles per training slide are drawn
at random (seed from the slide ID, independent of outcome) and weighted 1/n per
slide, so each slide has total weight 1. The weighted ridge with an unpenalized
intercept minimizes

    sum_s (1/n_s) sum_i (y_s - b - w.x_i)^2 + alpha * v * |w|^2,

where v is the centered feature energy of the fit slides' E563 means (the E563
fit-only normalization). The per-slide first and second tile moments are summed
over blocks of slides that share partition membership, so each fit is exact.

Alpha comes from the ``fit_optimus_l1_benchmark`` grid (0.01 to 100) and is chosen
inside each outer fit on the inner family-grouped folds by the inner-OOF AUROC of
the mean-pooled tile score (ties go to the larger alpha, the ``select_alpha``
rule). Every tile of every bag is scored. Pooled slide scores (in index units):
``mean``, ``q75_high_risk`` (the 75th percentile of the high-risk score -index,
that is the 25th percentile of predicted index; primary), ``median``,
``q75_index`` and ``top10_high_risk`` (mean of the 10% lowest predicted indices).
Each pooled score is affine-calibrated to the index on the inner-OOF slide scores
of its outer fit. The slide-mean ridge with the same nested alpha is the
training-only reference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import eigh
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.ml import h1_tile_bag_common as common
from scripts.ml.fit_optimus_l1_benchmark import ALPHAS, dual_predictions, select_alpha


EXPERIMENT = "E576"
SEED = 20261211
FIT_TILES = 512
POOLS = ("mean", "q75_high_risk", "median", "q75_index", "top10_high_risk")
PRIMARY = "tile_q75_high_risk"
PAIRS = (
    (PRIMARY, "e563"),
    ("tile_mean_raw", "slide_mean_nested"),
    ("slide_mean_nested", "e563"),
    ("tile_mean_raw", "e563"),
    *((f"tile_{p}", "tile_mean") for p in POOLS[1:]),
    ("tile_mean", "tile_mean_raw"),
)
GO = PAIRS[:1]


def fit_rows(slide, n, cap=FIT_TILES):
    if n <= cap:
        return np.arange(n)
    key = hashlib.sha256(f"{SEED}:fit:{slide}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(key[:8], "little"))
    return np.sort(rng.choice(n, size=cap, replace=False))


def moments(vectors):
    """Per-slide mean and second moment (1/n) X'X in float64."""
    x = np.asarray(vectors, dtype=np.float64)
    return x.mean(axis=0), x.T @ x / len(x)


def pool_tiles(scores):
    """Pooled statistics of tile scores ``(n, m)`` -> ``(m, len(POOLS))``."""
    n = len(scores)
    top = max(1, int(np.ceil(0.1 * n)))
    q25, q50, q75 = np.quantile(scores, (0.25, 0.5, 0.75), axis=0)
    low = np.partition(scores, top - 1, axis=0)[:top].mean(axis=0)
    return np.stack((scores.mean(axis=0), q25, q50, q75, low), axis=1)


def energy(features, fit):
    x = np.asarray(features[fit], dtype=np.float64)
    return float(np.square(x - x.mean(axis=0)).sum(axis=1).mean())


class Moments:
    """Tile moments summed over slides with the same fit-set membership."""

    def __init__(self, fit_sets):
        self.fit_sets = fit_sets
        self.members = {}
        for index, rows in enumerate(fit_sets):
            for row in rows:
                self.members.setdefault(int(row), []).append(index)
        self.blocks = {}

    def add(self, position, target, mean, second):
        key = tuple(self.members.get(position, ()))
        if not key:
            return
        block = self.blocks.setdefault(
            key, [0, np.zeros_like(mean), np.zeros_like(mean), 0.0, 0.0]
        )
        block[0] += 1
        block[1] += mean
        block[2] += target * mean
        block[3] += target
        block[4] = block[4] + second

    def head(self, index, scale, alphas=ALPHAS):
        """Weights ``(width, alphas)`` and intercepts of the weighted tile ridge."""
        parts = [b for key, b in self.blocks.items() if index in key]
        size = sum(b[0] for b in parts)
        if size != len(self.fit_sets[index]):
            raise ValueError("A fit set is missing tile moments")
        mu = sum(b[1] for b in parts) / size
        y_mean = sum(b[3] for b in parts) / size
        gram = sum(b[4] for b in parts) - size * np.outer(mu, mu)
        rhs = sum(b[2] for b in parts) - size * mu * y_mean
        values, basis = eigh(gram, driver="evd", check_finite=False)
        weights = basis @ (
            (basis.T @ rhs)[:, None]
            / (np.maximum(values, 0)[:, None] + scale * np.asarray(alphas)[None, :])
        )
        return weights, y_mean - mu @ weights


def heads_of(parts):
    """Every fitted head: (name, fit rows, assessed rows)."""
    out = []
    for part in parts:
        out.append((part.name, part.fit, part.assess))
        out.extend((f"{part.name}/{k}", fit, held) for k, fit, held in part.inner)
    return out


def calibrate(inner, target, held):
    """Least-squares affine map of inner-OOF pooled scores onto the index."""
    slope, intercept = np.polyfit(inner, target, 1)
    return intercept + slope * held, [float(intercept), float(slope)]


def choose(inner_mean, labels):
    """Inner-OOF AUROC of the mean pool per alpha; ties go to the larger alpha."""
    aucs = np.array(
        [roc_auc_score(labels, inner_mean[:, a]) for a in range(len(ALPHAS))]
    )
    return int(np.flatnonzero(aucs >= aucs.max() - 1e-12)[-1]), aucs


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
    parts = common.partitions(dev)
    heads = heads_of(parts)
    stats = Moments([fit for _, fit, _ in heads])
    bags = common.Bags(config["archive"], dev, scratch, features, counts)
    target = dev.target
    fit_tiles = 0

    # Pass 1: tile moments of the sampled tiles of every training slide.
    def first(position, slide, vectors):
        return moments(vectors[fit_rows(slide, len(vectors))])

    with threadpool_limits(limits=1):
        for position, (mean, second) in bags.map(first, dev.train, "Moments"):
            stats.add(position, target[position], mean, second)
            fit_tiles += min(FIT_TILES, int(counts[position]))
    weights, biases = {}, {}
    with threadpool_limits(limits=threads, user_api="blas"):
        for index, (name, fit, _) in enumerate(heads):
            weights[name], biases[name] = stats.head(index, energy(features, fit))
    del stats

    # Pass 2: score every tile of every bag with each head that assesses it.
    owners = {}
    for name, _, held in heads:
        for row in held:
            owners.setdefault(int(row), []).append(name)

    def second(position, _, vectors):
        names = owners[position]
        w = np.concatenate([weights[n] for n in names], axis=1)
        b = np.concatenate([biases[n] for n in names])
        pooled = pool_tiles(vectors.astype(np.float64) @ w + b)
        return pooled.reshape(len(names), len(ALPHAS), len(POOLS))

    pooled = {name: {} for name, _, _ in heads}
    with threadpool_limits(limits=1):
        for position, values in bags.map(second, range(len(dev.ids)), "Scored"):
            for name, value in zip(owners[position], values, strict=True):
                pooled[name][position] = value

    def stack(name, rows):
        return np.stack([pooled[name][int(r)] for r in rows])

    gram = features.astype(np.float64) @ features.astype(np.float64).T
    values = {f"tile_{p}": {} for p in POOLS} | {"tile_mean_raw": {}}
    values["slide_mean_nested"] = {}
    ledger = []
    with threadpool_limits(limits=threads, user_api="blas"):
        for part in parts:
            inner = np.empty((len(part.fit), len(ALPHAS), len(POOLS)))
            where = {int(r): i for i, r in enumerate(part.fit)}
            for k, _, held in part.inner:
                inner[[where[int(r)] for r in held]] = stack(f"{part.name}/{k}", held)
            chosen, aucs = choose(inner[:, :, 0], target[part.fit] >= 0)
            held = stack(part.name, part.assess)[:, chosen]
            values["tile_mean_raw"][part.name] = held[:, 0]
            maps = {}
            for p, pool in enumerate(POOLS):
                values[f"tile_{pool}"][part.name], maps[pool] = calibrate(
                    inner[:, chosen, p], target[part.fit], held[:, p]
                )
            slide_alpha, slide_aucs = select_alpha(gram, target, part.fit, part.inner)
            values["slide_mean_nested"][part.name] = dual_predictions(
                gram, target, part.fit, part.assess, ALPHAS
            )[0][:, slide_alpha]
            ledger.append(
                {
                    "partition": part.name,
                    "fit_slides": len(part.fit),
                    "assessed_slides": len(part.assess),
                    "tile_alpha": float(ALPHAS[chosen]),
                    "tile_inner_auroc_by_alpha": aucs.tolist(),
                    "slide_mean_alpha": float(ALPHAS[slide_alpha]),
                    "slide_mean_inner_auroc_by_alpha": slide_aucs.tolist(),
                    "calibration_intercept_slope": maps,
                }
            )
    scores = {"e563": baseline}
    scores |= {arm: common.cohort_scores(dev, parts, v) for arm, v in values.items()}
    aggregate = common.header(EXPERIMENT, receipt, bags, replayed)
    aggregate.update(
        recipe="1/n-weighted tile ridge, nested alpha, quantile pooling, inner-OOF calibration",
        alphas=ALPHAS.tolist(),
        fit_tiles_per_slide_cap=FIT_TILES,
        fit_tiles_sampled=fit_tiles,
        primary_arm=PRIMARY,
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
        "heads.npz": {
            "names": np.array([name for name, _, _ in heads]),
            "alphas": ALPHAS,
            "weights": np.stack([weights[n] for n, _, _ in heads]),
            "intercepts": np.stack([biases[n] for n, _, _ in heads]),
        },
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
