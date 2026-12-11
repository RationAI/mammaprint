"""Compute exact E563 tile contributions and a label-blind H1 cluster dictionary.

Steps 1 and 2 of E613; the packet Job freezes the review selection. The E563 head is linear in the slide mean, so with the fit-partition center ``m``,
weights ``w`` (fit-only centered-feature-energy normalization folded in) and dual
intercept ``b``, a slide with tiles ``h_1..h_n`` scores

    score = b + sum_k c_k,   c_k = (h_k - m) . w / n.

Each training slide is explained by the E563 fold head that excluded its family and
each validation slide by the E563 family-purged validation head. The fold heads are
refitted from E563's stored float32 slide means and must replay every stored E563
score within 1e-10 before any tile is read. The refitted all-training head must
reproduce E563's frozen ``reference-head.npz``.

Order of work:

1. Verify the E563 output root (manifest, head and private score files) and replay.
2. Draw a fixed, label-blind tile sample from a seeded subset of training slides and
   fit a MiniBatchKMeans dictionary on the H-optimus-1 vectors.
3. Stream every train and validation residual90 bag once: recompute E563's float32
   slide mean, compute the per-tile contributions, assign clusters and keep each
   slide's top 100 tiles by absolute contribution.
4. Report per-cluster contribution, enrichment and cluster-drop statistics.

The test split is never listed or read. Aggregates carry no slide identifiers; the
files ending in ``.private.*`` hold them and stay on the protected volume.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import (
    _matrix,
    _staged_file,
    file_digest,
    load_membership,
    write_json,
)
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.fit_optimus_l1_benchmark import cross_validation, dual_predictions
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import coordinates
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e563_h1_residual90_ridge import (
    ALPHA,
    BLOCK_ROWS,
    COHORTS,
    DRAWS,
    POOL_WORKERS,
    ROSTER_SHA256,
    SPLIT_COUNTS,
    STRIDE,
    TOL,
    WIDTHS,
    affine_head,
    arm_metrics,
    check_embedding_schema,
    draw_digest,
    open_archives,
    paired_contrast,
    refuse_unpublished,
)
from scripts.ml.run_e563_h1_residual90_ridge import SEED as E563_SEED
from scripts.ml.run_l1_mask_pool_ridge import check_file
from scripts.ml.run_l2_cm5_soft_sign import purged_indices


EXPERIMENT = "E613"
ARM = "h1_residual90"
WIDTH = WIDTHS["h_optimus_1"]
MAPPING_SHA256 = "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"
SEED = 20261211
CLUSTERS = 16
DICTIONARY_SLIDES = 400
DICTIONARY_TILES = 500
KMEANS = {
    "batch_size": 4096,
    "n_init": 5,
    "max_iter": 100,
    "max_no_improvement": 10,
    "reassignment_ratio": 0.01,
}
TOP_TILES = 100
# The float32 slide mean that E563 scored differs from the float64 tile sum by
# float32 rounding only. Contributions reproduce E563 scores up to this bound.
FLOAT32_POOLING_TOL = 1e-5
E563_FILES = {
    "head": "reference-head.npz",
    "pooled": f"pooled-{ARM}.private.npz",
    "predictions": "predictions.private.npz",
}
SCORE_KEYS = {
    "grouped_oof_1428": f"{ARM}__grouped_oof_1428",
    "validation_304": f"{ARM}__validation_304",
}
METRICS = (
    "auroc",
    "index_mae",
    "wrong_signs",
    "strong_high_risk_misses",
    "strong_low_risk_flags",
)


# ------------------------------------------------------------------ hashing


def hash_hex(*parts) -> str:
    return hashlib.sha256(":".join(str(part) for part in parts).encode()).hexdigest()


def tile_keys(prefix: str, slide: str, xy: np.ndarray) -> np.ndarray:
    """Seeded per-tile sort keys that depend on the coordinates, not the row order."""
    return np.array(
        [hash_hex(SEED, prefix, slide, int(x), int(y)) for x, y in xy], dtype="<U64"
    )


def xy_order(xy: np.ndarray) -> np.ndarray:
    """Row order by x, then y (the E565 coordinate-set convention)."""
    return np.lexsort((xy[:, 1], xy[:, 0]))


# ------------------------------------------------------------------ heads


@dataclass(frozen=True)
class Head:
    """One E563 partition head: score = (mean - center) . weights + intercept."""

    name: str
    weights: np.ndarray
    center: np.ndarray
    intercept: float

    def score(self, mean) -> float:
        return float(
            (np.asarray(mean, dtype=np.float64) - self.center) @ self.weights
            + self.intercept
        )

    def effects(self, vectors: np.ndarray) -> np.ndarray:
        """Per-tile index push (h_k - m) . w; contributions are effects / n."""
        x = np.asarray(vectors, dtype=np.float64)
        return x @ self.weights - float(self.center @ self.weights)


def partition_head(x, gram, target, fit, assess, name):
    """The exact E563 dual head of one partition written as an affine map."""
    scores, coefficients, intercept, energy = dual_predictions(
        gram, target, fit, assess, ALPHA
    )
    scores = scores[:, 0]
    center = x[fit].mean(axis=0)
    weights = x[fit].T @ coefficients[:, 0] / energy
    head = Head(name, weights, center, float(intercept))
    affine = (x[assess] - center) @ weights + intercept
    delta = float(np.max(np.abs(affine - scores)))
    if delta > TOL:
        raise ValueError(f"The {name} affine head does not reproduce its dual scores")
    return head, scores, delta


def partition_heads(features, target, families, folds, train, val):
    """E563's five fold heads (grouped OOF) and its family-purged validation head."""
    x = np.asarray(features).astype(np.float64)
    gram = x @ x.T
    xt, gt = x[train], gram[np.ix_(train, train)]
    rows = np.arange(len(train))
    oof = np.full(len(train), np.nan)
    owner = np.full(len(target), -1, dtype=np.int64)
    heads, deltas = [], {}
    for fold, fit, held in cross_validation(
        rows, folds[train], families[train], target[train]
    ):
        if set(families[train][fit]) & set(families[train][held]):
            raise ValueError("A fit partition shares a family with its assessed fold")
        head, scores, deltas[f"fold_{fold}"] = partition_head(
            xt, gt, target[train], fit, held, f"fold_{fold}"
        )
        oof[held] = scores
        owner[train[held]] = len(heads)
        heads.append(head)
    if not np.isfinite(oof).all():
        raise ValueError("The fold heads did not assess every training slide")
    fit = purged_indices(families, train, val)
    head, validation, deltas["validation"] = partition_head(
        x, gram, target, fit, val, "validation"
    )
    owner[val] = len(heads)
    heads.append(head)
    return heads, owner, {"grouped_oof_1428": oof, "validation_304": validation}, deltas


# ------------------------------------------------------------------ E563 inputs


def load_e563(spec):
    """Verify the E563 output root against its manifest and the recorded digests."""
    root = Path(spec["root"])
    manifest_path = root / "manifest.json"
    if file_digest(manifest_path) != spec["manifest_sha256"]:
        raise ValueError("The E563 manifest differs from the recorded aggregate")
    manifest = json.loads(manifest_path.read_bytes())
    if (
        manifest.get("experiment") != "E563"
        or manifest.get("head_sha256") != spec["head_sha256"]
        or manifest.get("roster_sha256") != ROSTER_SHA256
    ):
        raise ValueError("The E563 manifest does not describe the frozen baseline")
    loaded = {}
    for key, name in E563_FILES.items():
        path = root / name
        if manifest["artifacts"].get(name) != file_digest(path):
            raise ValueError(f"E563 artifact {name} differs from its manifest")
        with np.load(path, allow_pickle=False) as archive:
            loaded[key] = {item: archive[item] for item in archive.files}
    if file_digest(root / E563_FILES["head"]) != spec["head_sha256"]:
        raise ValueError("The E563 reference head differs from head_sha256")
    return loaded, {
        "manifest_sha256": spec["manifest_sha256"],
        "head_sha256": spec["head_sha256"],
        "artifacts": {
            name: manifest["artifacts"][name] for name in E563_FILES.values()
        },
    }


def replay(heads_scores, stored, ids, train, val, expected, target, families):
    """Stored E563 scores per slide, metrics and bootstrap draws must all replay."""
    if not (
        np.array_equal(stored["train_ids"], ids[train])
        and np.array_equal(stored["val_ids"], ids[val])
    ):
        raise ValueError("The E563 prediction rows differ from the roster order")
    report, recorded = {}, {}
    for cohort, rows in zip(COHORTS, (train, val), strict=True):
        e563 = np.asarray(stored[SCORE_KEYS[cohort]], dtype=np.float64)
        delta = float(np.max(np.abs(heads_scores[cohort] - e563)))
        if delta > TOL:
            raise ValueError(f"The refitted heads do not replay E563 {cohort}: {delta}")
        metrics = arm_metrics(target[rows], e563)
        if any(abs(metrics[key] - expected[cohort][key]) > TOL for key in METRICS):
            raise ValueError(
                f"The stored E563 {cohort} scores differ from its aggregate"
            )
        draws = stratified_record_draws(
            target[rows] >= 0, families[rows], DRAWS, E563_SEED
        )
        if draw_digest(draws) != expected[cohort]["bootstrap_draw_sha256"]:
            raise ValueError(f"The {cohort} bootstrap draws differ from E563")
        recorded[cohort] = (e563, draws)
        report[cohort] = {
            "slides": len(rows),
            "max_abs_score_difference": delta,
            "metrics": {key: metrics[key] for key in METRICS},
        }
    return report, recorded


def check_reference_head(features, target, train, head):
    """E563's frozen all-training head must equal the deterministic refit."""
    weights, bias, _, dual_delta = affine_head(features, target, train)
    stored_weights = np.asarray(head["weights"], dtype=np.float64)
    stored_bias = float(head["intercept"])
    x = np.asarray(features[train], dtype=np.float64)
    delta = float(
        np.max(np.abs((x @ weights + bias) - (x @ stored_weights + stored_bias)))
    )
    if stored_weights.shape != (WIDTH,) or delta > TOL:
        raise ValueError("The E563 reference head does not match the refit")
    return {
        "training_score_max_abs_difference": delta,
        "weight_max_abs_difference": float(np.max(np.abs(weights - stored_weights))),
        "affine_dual_max_abs_delta": dual_delta,
    }


# ------------------------------------------------------------------ bags


def read_bag(path):
    """Coordinates, vectors and E563's exact float64 block-sum mean of one bag."""
    total = np.zeros(WIDTH, dtype=np.float64)
    blocks, chunks = [], []
    with pq.ParquetFile(path) as source:
        check_embedding_schema(source.schema_arrow, WIDTH)
        for batch in source.iter_batches(
            batch_size=BLOCK_ROWS, columns=["x", "y", "embedding"], use_threads=False
        ):
            block = _matrix(batch["embedding"], WIDTH)
            total += block.sum(axis=0, dtype=np.float64)
            blocks.append(block)
            chunks.append(batch.select(["x", "y"]))
    if not chunks:
        raise ValueError("Empty embedding bag")
    xy = coordinates(pa.Table.from_batches(chunks), STRIDE, "residual90 bag")
    return xy, np.concatenate(blocks), total / len(xy)


def chunked_map(pool, function, items, chunk=4 * POOL_WORKERS):
    """Ordered map that holds at most one chunk of staged bags in memory."""
    for start in range(0, len(items), chunk):
        yield from pool.map(function, items[start : start + chunk])


def staged_reader(archives, roster, scratch):
    def read(slide):
        archive = archives[roster[slide]["split"]]
        info = archive.files[slide]
        with _staged_file(
            archive.uri, archive.directory, info["name"], info["bytes"], scratch
        ) as staged:
            return read_bag(staged)

    return read


# ------------------------------------------------------------------ dictionary


def dictionary_slides(train_ids, count=None):
    """A seeded, label-blind subset of training slides, in sorted order."""
    count = DICTIONARY_SLIDES if count is None else count
    ranked = sorted(train_ids, key=lambda slide: hash_hex(SEED, "dictionary", slide))
    return sorted(ranked[:count])


def sample_rows(slide, xy, limit=None):
    """Seeded tile sample of one bag, returned in x-then-y order."""
    limit = DICTIONARY_TILES if limit is None else limit
    keys = tile_keys("sample", slide, xy)
    chosen = np.argsort(keys, kind="stable")[:limit]
    return chosen[xy_order(xy[chosen])]


def assign(vectors, centroids):
    """Nearest centroid by squared Euclidean distance; ties go to the lower index."""
    x = np.asarray(vectors, dtype=np.float64)
    distance = np.einsum("ij,ij->i", centroids, centroids)[None, :] - 2.0 * (
        x @ centroids.T
    )
    return np.argmin(distance, axis=1).astype(np.int16)


def fit_dictionary(sample, clusters=None, seed=SEED, threads=4):
    """MiniBatchKMeans on the sampled vectors, relabelled by descending size."""
    from sklearn.cluster import MiniBatchKMeans

    clusters = CLUSTERS if clusters is None else clusters
    with threadpool_limits(limits=threads):
        model = MiniBatchKMeans(n_clusters=clusters, random_state=seed, **KMEANS)
        model.fit(np.asarray(sample, dtype=np.float32))
    centroids = np.asarray(model.cluster_centers_, dtype=np.float64)
    sizes = np.bincount(assign(sample, centroids), minlength=clusters)
    order = np.lexsort((np.arange(clusters), -sizes))
    centroids = np.ascontiguousarray(centroids[order])
    sizes = sizes[order]
    return centroids, {
        "clusters": clusters,
        "seed": seed,
        "kmeans": KMEANS,
        "sample_tiles": len(sample),
        "sample_sha256": hashlib.sha256(
            np.ascontiguousarray(sample, dtype="<f4").tobytes()
        ).hexdigest(),
        "sample_tiles_per_cluster": sizes.tolist(),
        "centroids_sha256": hashlib.sha256(
            centroids.astype("<f8").tobytes()
        ).hexdigest(),
        "minibatch_iterations": int(model.n_steps_),
    }


# ------------------------------------------------------------------ slides


@dataclass
class SlideTiles:
    xy: np.ndarray
    clusters: np.ndarray
    effects: np.ndarray
    contributions: np.ndarray
    top_rank: np.ndarray


def top_ranks(xy, effects, top=TOP_TILES):
    """Rank tiles by absolute contribution; ties by x, then y. -1 outside the top."""
    order = np.lexsort((xy[:, 1], xy[:, 0], -np.abs(effects)))[:top]
    rank = np.full(len(xy), -1, dtype=np.int16)
    rank[order] = np.arange(len(order), dtype=np.int16)
    return rank


def explain_slide(xy, vectors, mean64, head, centroids):
    """Exact contributions of one bag (tiles in x-then-y order) and its summaries."""
    clusters = len(centroids)
    order = xy_order(xy)
    xy, vectors = xy[order], vectors[order]
    n = len(xy)
    effects = head.effects(vectors)
    contributions = effects / n
    labels = assign(vectors, centroids)
    rank = top_ranks(xy, effects)
    top = rank >= 0
    summary = {
        "tiles": n,
        "full_score_float64": head.score(mean64),
        "contribution_sum": float(contributions.sum()),
        "counts": np.bincount(labels, minlength=clusters),
        "effect_sums": np.bincount(labels, weights=effects, minlength=clusters),
        "abs_contribution_sums": np.bincount(
            labels, weights=np.abs(contributions), minlength=clusters
        ),
        "top_counts": np.bincount(labels[top], minlength=clusters),
        "top_contributions": np.bincount(
            labels[top], weights=contributions[top], minlength=clusters
        ),
        "top_lowering_counts": np.bincount(
            labels[top & (effects < 0)], minlength=clusters
        ),
        "top_raising_counts": np.bincount(
            labels[top & (effects > 0)], minlength=clusters
        ),
    }
    summary["decomposition_delta"] = abs(
        summary["contribution_sum"] + head.intercept - summary["full_score_float64"]
    )
    return SlideTiles(xy, labels, effects, contributions, rank), summary


# ------------------------------------------------------------------ cluster statistics


def drop_scores(base, intercepts, effect_totals, tiles, effect_sums, counts):
    """Rescore every bag without each cluster, as shifts from the E563 scores.

    An emptied bag takes the head's intercept, the score of the fit-partition mean.
    """
    full = intercepts + effect_totals / tiles
    remaining = tiles[:, None] - counts
    empty = remaining == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        dropped = intercepts[:, None] + (
            effect_totals[:, None] - effect_sums
        ) / np.where(empty, 1, remaining)
    dropped = np.where(empty, intercepts[:, None], dropped)
    return base[:, None] + (dropped - full[:, None]), empty


def cluster_statistics(stats, target, scores, draws):
    """Per-cluster contribution, enrichment and cluster-drop summaries of one cohort."""
    counts = stats["counts"]
    clusters = counts.shape[1]
    tiles = stats["tiles"].astype(np.float64)
    per_slide = stats["effect_sums"] / tiles[:, None]
    total_abs = stats["abs_contribution_sums"].sum()
    tile_fraction = counts.sum(axis=0) / counts.sum()
    top = stats["top_counts"].sum(axis=0) / stats["top_counts"].sum()
    lowering = stats["top_lowering_counts"].sum(axis=0) / max(
        stats["top_lowering_counts"].sum(), 1
    )
    raising = stats["top_raising_counts"].sum(axis=0) / max(
        stats["top_raising_counts"].sum(), 1
    )
    dropped, empty = drop_scores(
        scores,
        stats["intercepts"],
        stats["effect_sums"].sum(axis=1),
        tiles,
        stats["effect_sums"],
        counts,
    )
    groups = {
        "assay_high_risk_index_below_0": target < 0,
        "assay_low_risk_index_0_or_above": target >= 0,
    }
    predicted = {"predicted_high_risk": scores < 0, "predicted_low_risk": scores >= 0}
    result = []
    for k in range(clusters):
        shift = dropped[:, k] - scores
        cluster_tiles = int(counts[:, k].sum())
        result.append(
            {
                "cluster": k,
                "tiles": cluster_tiles,
                "tile_fraction": float(tile_fraction[k]),
                "slides_with_tiles": int((counts[:, k] > 0).sum()),
                "mean_tile_effect": float(
                    stats["effect_sums"][:, k].sum() / cluster_tiles
                )
                if cluster_tiles
                else None,
                "share_of_absolute_contribution": float(
                    stats["abs_contribution_sums"][:, k].sum() / total_abs
                ),
                "mean_signed_contribution_per_slide": float(per_slide[:, k].mean()),
                "mean_signed_contribution_per_slide_by_group": {
                    name: float(per_slide[rows, k].mean()) if rows.any() else None
                    for name, rows in {**groups, **predicted}.items()
                },
                "top100_fraction": float(top[k]),
                "top100_enrichment": float(top[k] / tile_fraction[k])
                if tile_fraction[k]
                else None,
                "top100_index_lowering_enrichment": float(
                    lowering[k] / tile_fraction[k]
                )
                if tile_fraction[k]
                else None,
                "top100_index_raising_enrichment": float(raising[k] / tile_fraction[k])
                if tile_fraction[k]
                else None,
                "cluster_drop": {
                    "bags_emptied": int(empty[:, k].sum()),
                    "mean_index_shift": {
                        name: float(shift[rows].mean()) if rows.any() else None
                        for name, rows in groups.items()
                    },
                    **paired_contrast(target, dropped[:, k], scores, draws),
                },
            }
        )
    return result


# ------------------------------------------------------------------ run


def development_roster(config):
    roster = load_reference_roster(config)
    if roster is None or config["reference_roster"]["sha256"] != ROSTER_SHA256:
        raise ValueError("Supply the pinned development roster")
    if config["data_mapping"]["sha256"] != MAPPING_SHA256:
        raise ValueError("Supply the pinned development mapping")
    mapping = load_membership(check_file(config["data_mapping"]), labels="dev")
    ids = np.array(sorted(roster))
    splits = np.array([roster[s]["split"] for s in ids])
    records = np.array([roster[s]["record_num"] for s in ids])
    folds = np.array([roster[s]["fold"] for s in ids])
    families = np.array([canonical_family(r) for r in records])
    if any(
        s not in mapping
        or mapping[s].split != sp
        or mapping[s].record_num != r
        or mapping[s].target is None
        for s, sp, r in zip(ids, splits, records, strict=True)
    ):
        raise ValueError("Development mapping differs from the frozen roster")
    target = np.array([mapping[s].target for s in ids], dtype=np.float64)
    train, val = (np.flatnonzero(splits == name) for name in SPLIT_COUNTS)
    if (len(train), len(val)) != tuple(SPLIT_COUNTS.values()) or not np.isfinite(
        target
    ).all():
        raise ValueError("Unexpected development coverage")
    return roster, ids, splits, folds, families, target, train, val


def run(config, output, scratch, threads):
    if output.exists() or not output.parent.is_dir() or not scratch.is_dir():
        raise ValueError(
            "Use a new output and an existing parent and scratch directory"
        )
    refuse_unpublished({ARM: config["archive"]})
    started = perf_counter()
    roster, ids, splits, folds, families, target, train, val = development_roster(
        config
    )

    # 1. E563 custody, head refit and exact score replay before any tile is read.
    e563, e563_receipt = load_e563(config["e563"])
    pooled = e563["pooled"]
    if not np.array_equal(pooled["slide_ids"], ids):
        raise ValueError("The E563 pooled rows differ from the roster order")
    features = np.asarray(pooled["features"], dtype=np.float32)
    stored_counts = np.asarray(pooled["counts"], dtype=np.int64)
    with threadpool_limits(limits=threads, user_api="blas"):
        heads, owner, head_scores, affine_deltas = partition_heads(
            features, target, families, folds, train, val
        )
        reference = check_reference_head(features, target, train, e563["head"])
    replayed, recorded = replay(
        head_scores,
        e563["predictions"],
        ids,
        train,
        val,
        config["expected"],
        target,
        families,
    )
    e563_score = np.full(len(ids), np.nan)
    e563_score[train] = recorded["grouped_oof_1428"][0]
    e563_score[val] = recorded["validation_304"][0]
    print("The refitted E563 heads replayed every stored score.", flush=True)

    archives, receipts = open_archives(config["archive"], roster)
    if receipts != config["archive"]["inventory"]:
        raise ValueError("The H1 residual90 archive inventory changed")
    read = staged_reader(archives, roster, scratch)

    # 2. Label-blind dictionary from a seeded tile sample of seeded training slides.
    sample_ids = dictionary_slides([str(s) for s in ids[train]])
    blocks = []
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for slide, (xy, vectors, _) in zip(
            sample_ids, chunked_map(pool, read, sample_ids), strict=True
        ):
            blocks.append(vectors[sample_rows(slide, xy)])
    sample = np.concatenate(blocks)
    del blocks
    centroids, dictionary = fit_dictionary(sample, threads=threads)
    dictionary["sample_slides"] = len(sample_ids)
    del sample
    print("Fitted the label-blind tile dictionary.", flush=True)

    # 3. One pass over every development bag.
    slide_list = [str(s) for s in ids]
    tiles_by_slide = {}
    names = (
        "counts",
        "effect_sums",
        "abs_contribution_sums",
        "top_counts",
        "top_contributions",
        "top_lowering_counts",
        "top_raising_counts",
    )
    per_slide = {name: np.zeros((len(ids), len(centroids))) for name in names}
    tiles = np.zeros(len(ids), dtype=np.int64)
    full64 = np.zeros(len(ids))
    contribution_sum = np.zeros(len(ids))
    intercepts = np.array([heads[owner[i]].intercept for i in range(len(ids))])
    checks = {"decomposition": 0.0, "stored_mean": 0.0, "head_on_stored_mean": 0.0}
    digests = {name: hashlib.sha256() for name in SPLIT_COUNTS}

    def one(position):
        slide = slide_list[position]
        xy, vectors, mean64 = read(slide)
        head = heads[owner[position]]
        mean32 = mean64.astype(np.float32)
        if len(xy) != stored_counts[position]:
            raise ValueError("A residual90 bag differs from the E563 tile count")
        stored = features[position].astype(np.float64)
        mean_delta = float(
            np.max(np.abs(mean32 - stored) / np.maximum(1.0, np.abs(stored)))
        )
        stored_delta = abs(head.score(features[position]) - e563_score[position])
        return (
            *explain_slide(xy, vectors, mean64, head, centroids),
            mean_delta,
            stored_delta,
        )

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for position, (slide_tiles, summary, mean_delta, stored_delta) in enumerate(
            chunked_map(pool, one, list(range(len(ids))))
        ):
            slide = slide_list[position]
            tiles_by_slide[slide] = slide_tiles
            for name in names:
                per_slide[name][position] = summary[name]
            tiles[position] = summary["tiles"]
            full64[position] = summary["full_score_float64"]
            contribution_sum[position] = summary["contribution_sum"]
            checks["decomposition"] = max(
                checks["decomposition"], summary["decomposition_delta"]
            )
            checks["stored_mean"] = max(checks["stored_mean"], mean_delta)
            checks["head_on_stored_mean"] = max(
                checks["head_on_stored_mean"], stored_delta
            )
            digest = digests[splits[position]]
            digest.update(np.asarray((summary["tiles"],), dtype="<i8").tobytes())
            digest.update(slide_tiles.xy.astype("<i8", copy=False).tobytes())
            if (position + 1) % 100 == 0 or position + 1 == len(ids):
                print(f"Explained {position + 1}/{len(ids)} slides.", flush=True)
    reproduction = np.abs(contribution_sum + intercepts - e563_score)
    checks["contributions_vs_e563_score"] = float(reproduction.max())
    if checks["decomposition"] > TOL or checks["head_on_stored_mean"] > TOL:
        raise ValueError("Tile contributions do not decompose the E563 head exactly")
    if checks["stored_mean"] > 1e-6 or checks["contributions_vs_e563_score"] > (
        FLOAT32_POOLING_TOL
    ):
        raise ValueError("Recomputed slide means do not reproduce the E563 inputs")
    coverage = {
        name: {
            "tiles": int(tiles[rows].sum()),
            "expected_tiles": config["residual_tiles"][name],
            "coordinate_sets_sha256": digests[name].hexdigest(),
            "matches_e565_coordinate_witness": digests[name].hexdigest()
            == config["residual_coordinates"][name],
        }
        for name, rows in zip(SPLIT_COUNTS, (train, val), strict=True)
    }
    if any(c["tiles"] != c["expected_tiles"] for c in coverage.values()):
        raise ValueError("The residual90 tile totals differ from the pinned witness")

    # 4. Cluster statistics. The packet Job freezes the review selection.
    cohorts = {}
    for cohort, rows in zip(COHORTS, (train, val), strict=True):
        stats = {name: per_slide[name][rows] for name in names}
        stats.update(tiles=tiles[rows], intercepts=intercepts[rows])
        cohorts[cohort] = {
            "slides": len(rows),
            "tiles": int(tiles[rows].sum()),
            "clusters": cluster_statistics(
                stats, target[rows], e563_score[rows], recorded[cohort][1]
            ),
        }
    aggregate = {
        "experiment": EXPERIMENT,
        "primary_cohort": COHORTS[0],
        "baseline": "E563",
        "decomposition": "c_k = (h_k - m) . w / n; score = b + sum_k c_k",
        "archive_inputs": receipts,
        "test_inputs": [],
        "e563_inputs": e563_receipt,
        "reference_head": reference,
        "affine_head_max_abs_delta": affine_deltas,
        "replay": replayed,
        "contribution_checks": checks,
        "float32_pooling_tolerance": FLOAT32_POOLING_TOL,
        "coverage": coverage,
        "dictionary": dictionary,
        "cohorts": cohorts,
        "paired_family_bootstrap_draws": DRAWS,
        "paired_family_bootstrap_seed": E563_SEED,
    }
    with TemporaryDirectory(prefix=".e613-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        write_outputs(
            stage,
            ids,
            splits,
            owner,
            heads,
            centroids,
            tiles_by_slide,
            {
                "family": families.tolist(),
                "assay_index": target,
                "tiles": tiles,
                "e563_score": e563_score,
                "full_score_float64": full64,
                "contribution_sum": contribution_sum,
                "intercept": intercepts,
            },
            per_slide,
        )
        aggregate["elapsed_seconds"] = perf_counter() - started
        write_json(stage / "aggregate.json", aggregate)
        write_json(
            stage / "manifest.json",
            {
                "experiment": EXPERIMENT,
                "e563_manifest_sha256": e563_receipt["manifest_sha256"],
                "e563_head_sha256": e563_receipt["head_sha256"],
                "roster_sha256": ROSTER_SHA256,
                "mapping_sha256": config["data_mapping"]["sha256"],
                "artifacts": {p.name: file_digest(p) for p in sorted(stage.iterdir())},
            },
        )
        aggregate["manifest_sha256"] = file_digest(stage / "manifest.json")
        stage.rename(output)
    return aggregate


def write_outputs(
    stage, ids, splits, owner, heads, centroids, tiles_by_slide, slide_values, per_slide
):
    np.savez(
        stage / "heads.npz",
        names=np.array([head.name for head in heads]),
        weights=np.stack([head.weights for head in heads]),
        centers=np.stack([head.center for head in heads]),
        intercepts=np.array([head.intercept for head in heads]),
    )
    np.savez(stage / "dictionary.npz", centroids=centroids)
    slide_list = [str(s) for s in ids]
    lengths = np.array([len(tiles_by_slide[s].xy) for s in slide_list])
    index = np.repeat(np.arange(len(ids), dtype=np.int32), lengths)
    stacked = {
        field: np.concatenate([getattr(tiles_by_slide[s], field) for s in slide_list])
        for field in ("xy", "clusters", "effects", "contributions", "top_rank")
    }
    head_names = np.array([head.name for head in heads])

    def per_tile(values):
        labels, codes = np.unique(np.asarray(values), return_inverse=True)
        return pa.DictionaryArray.from_arrays(
            pa.array(codes.astype(np.int32)[index]), pa.array(labels.tolist())
        )

    table = pa.table(
        {
            "slide_id": per_tile(slide_list),
            "split": per_tile(splits),
            "head": per_tile(head_names[owner]),
            "x": pa.array(stacked["xy"][:, 0], pa.int64()),
            "y": pa.array(stacked["xy"][:, 1], pa.int64()),
            "cluster": pa.array(stacked["clusters"], pa.int16()),
            "effect": pa.array(stacked["effects"], pa.float64()),
            "contribution": pa.array(stacked["contributions"], pa.float64()),
            "top_rank": pa.array(stacked["top_rank"], pa.int16()),
        }
    )
    pq.write_table(table, stage / "tile-contributions.private.parquet")
    pq.write_table(
        pa.table(
            {
                "slide_id": slide_list,
                "split": splits.tolist(),
                "head": head_names[owner].tolist(),
                **slide_values,
            }
        ),
        stage / "slide-scores.private.parquet",
    )
    np.savez_compressed(stage / "cluster-sums.private.npz", slide_ids=ids, **per_slide)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args()
    os.umask(0o077)
    aggregate = run(
        json.loads(args.config.read_bytes()), args.output, args.scratch, args.threads
    )
    print(json.dumps(aggregate, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
