"""Pool equal-weight per-slide k-means centroids on H1 L1 CM5 residual90 (E575).

Per slide, label-free and fold-independent, a seed-locked Euclidean k-means with
K = max(1, min(100, floor(n_tiles / 5))) runs on the raw H-optimus-1 tile vectors
(scikit-learn KMeans, k-means++ init, one init, Lloyd, max_iter 300, tol 1e-4,
seed from the slide ID). Three slide vectors replace the E563 tile mean:

* ``centroid_mean`` (arm 1): the unweighted mean of the K centroids.
* ``representative_200`` (arm 2): the mean of up to 200 real tiles taken
  round-robin by rank of distance to their own centroid (2 per centroid at
  K = 100). Slides with at most 200 tiles keep every tile.
* ``random_200`` (descriptive control): a seed-locked random 200-tile subset.

Each vector set is scored with the unchanged E563 ridge recipe (fit-only
centered-feature-energy normalization, alpha 1, original five folds and the
family-purged validation refit) and compared with the stored E563 scores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import h1_tile_bag_common as common


EXPERIMENT = "E575"
SEED = 20261211
MAX_CLUSTERS = 100
TILES_PER_CLUSTER = 5
BUDGET = 200
KMEANS = {"n_init": 1, "max_iter": 300, "tol": 1e-4, "algorithm": "lloyd"}
ARMS = ("centroid_mean", "representative_200", "random_200")
PAIRS = (
    ("centroid_mean", "e563"),
    ("representative_200", "e563"),
    ("representative_200", "random_200"),
    ("random_200", "e563"),
)
GO = PAIRS[:2]


def slide_seed(slide, purpose):
    key = hashlib.sha256(f"{SEED}:{purpose}:{slide}".encode()).digest()
    return int.from_bytes(key[:4], "little")


def cluster_count(n):
    return max(1, min(MAX_CLUSTERS, n // TILES_PER_CLUSTER))


def representatives(labels, distance, budget=None):
    """Round-robin over clusters by within-cluster distance rank.

    Round r takes every cluster's r-th closest tile; inside a round, closer tiles go
    first (ties by cluster label, then row). Rows are returned sorted.
    """
    n, budget = len(labels), BUDGET if budget is None else budget
    if n <= budget:
        return np.arange(n)
    rows = np.arange(n)
    order = np.lexsort((rows, distance, labels))
    ordered = labels[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ordered)) + 1]
    first = np.repeat(starts, np.diff(np.r_[starts, n]))
    rank = np.empty(n, dtype=np.int64)
    rank[order] = rows - first
    return np.sort(np.lexsort((rows, labels, distance, rank))[:budget])


def random_rows(slide, n):
    if n <= BUDGET:
        return np.arange(n)
    rng = np.random.default_rng(slide_seed(slide, "random"))
    return np.sort(rng.choice(n, size=BUDGET, replace=False))


def summarize_bag(slide, vectors):
    """The three slide vectors of one bag, its K and the k-means iterations."""
    from sklearn.cluster import KMeans

    n = len(vectors)
    k = cluster_count(n)
    if k == 1:
        centroids = vectors.mean(axis=0, dtype=np.float64)[None, :]
        labels, iterations = np.zeros(n, dtype=np.int64), 0
    else:
        model = KMeans(n_clusters=k, random_state=slide_seed(slide, "kmeans"), **KMEANS)
        model.fit(vectors)
        centroids = model.cluster_centers_.astype(np.float64)
        labels, iterations = model.labels_.astype(np.int64), int(model.n_iter_)
    distance = np.linalg.norm(vectors - centroids[labels], axis=1)
    chosen = representatives(labels, distance)
    vectors_of = {
        "centroid_mean": centroids.mean(axis=0),
        "representative_200": vectors[chosen].mean(axis=0, dtype=np.float64),
        "random_200": vectors[random_rows(slide, n)].mean(axis=0, dtype=np.float64),
    }
    return vectors_of, k, iterations


def k_summary(k, n, iterations):
    return {
        "slides": len(k),
        "k_quantiles_0_10_50_90_100": [
            float(q) for q in np.quantile(k, (0, 0.1, 0.5, 0.9, 1))
        ],
        "k_equals_1_fallback_slides": int((k == 1).sum()),
        "k_at_cap_slides": int((k == MAX_CLUSTERS).sum()),
        "slides_with_at_most_200_tiles": int((n <= BUDGET).sum()),
        "share_with_at_most_200_tiles": float((n <= BUDGET).mean()),
        "kmeans_iterations_median": float(np.median(iterations)),
        "kmeans_iterations_at_max": int((iterations >= KMEANS["max_iter"]).sum()),
    }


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

    bags = common.Bags(config["archive"], dev, scratch, features, counts)
    n = len(dev.ids)
    pooled = {arm: np.empty((n, common.WIDTH)) for arm in ARMS}
    k = np.zeros(n, dtype=np.int64)
    iterations = np.zeros(n, dtype=np.int64)
    # One BLAS/OpenMP thread per k-means; ``threads`` bags run concurrently.
    with threadpool_limits(limits=1):
        for position, (vectors_of, kk, it) in bags.map(
            lambda _, slide, vectors: summarize_bag(slide, vectors),
            range(n),
            "Clustered",
            workers=threads,
        ):
            for arm in ARMS:
                pooled[arm][position] = vectors_of[arm]
            k[position], iterations[position] = kk, it
    if not all(np.isfinite(v).all() for v in pooled.values()):
        raise ValueError("Nonfinite pooled vectors")

    scores = {"e563": baseline}
    d = dev
    with threadpool_limits(limits=threads, user_api="blas"):
        for arm in ARMS:
            scores[arm] = common.score_cohorts(
                pooled[arm], d.target, d.families, d.folds, d.train, d.val
            )
    aggregate = common.header(EXPERIMENT, receipt, bags, replayed)
    aggregate.update(
        recipe="per-slide k-means pooling into the E563 ridge (alpha 1)",
        kmeans={
            "seed": SEED,
            "k_rule": "max(1, min(100, floor(n_tiles / 5)))",
            **KMEANS,
        },
        representative_budget=BUDGET,
        cohorts=common.report(dev, scores, PAIRS, draws, GO),
    )
    for cohort, rows in zip(common.COHORTS, (d.train, d.val), strict=True):
        aggregate["cohorts"][cohort]["clustering"] = k_summary(
            k[rows], counts[rows], iterations[rows]
        )
    aggregate["elapsed_seconds"] = perf_counter() - started
    arrays = {
        "pooled.private.npz": {
            "slide_ids": dev.ids,
            "k": k,
            "kmeans_iterations": iterations,
            **{arm: v.astype(np.float32) for arm, v in pooled.items()},
        },
        "predictions.private.npz": {
            "train_ids": dev.ids[dev.train],
            "val_ids": dev.ids[dev.val],
            **{f"{a}__{c}": s for a, per in scores.items() for c, s in per.items()},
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
