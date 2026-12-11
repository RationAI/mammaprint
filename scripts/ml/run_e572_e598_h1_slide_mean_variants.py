"""Slide-mean variants of the frozen E563 H-optimus-1 residual90 ridge (E572-E598).

One CPU worker for six preregistered cards. Each keeps the E563 residual90 bags,
roster, original five family-grouped folds, continuous index target and bootstrap
draws, and changes one thing:

E572  train on 16 random half-bag (or 64-tile) means per slide
E578  Virchow2 CLS token only instead of CLS plus mean patch token
E581  nested elastic net on per-feature standardized means
E582  average 50 ridges over family bootstraps and random alpha
E594  fit only on slides with |index| >= 0.30
E598  drop slides with fewer than 100 residual90 tiles from the fit rows

Order of work:

1. Custody. The E563 manifest must match its pinned SHA-256 and every E563 artifact
   read here must match the digest in that manifest. The saved E563 aggregate must
   agree with the committed witnesses.
2. Replay gate. E563 grouped OOF and validation scores are refitted from the saved
   pooled means (H-optimus-1, and Virchow2 when E578 runs). AUROC, index MAE and
   every saved per-slide score must match to 1e-10. Nothing new is scored before.
3. E572 only: one pass over the E563 H1 residual90 train and
   validation bags. Archive inventories must equal the E563 receipts, tile counts
   must equal the saved counts and full means must reproduce the saved means.
4. The selected cards. Each arm is compared with E563 on the same slides with the
   E563 family bootstrap draws (2,000, seed 20261205, digests checked).

The test split is never opened, and the aggregate printed to stdout holds no slide
identifiers. Helpers marked "as in E563" repeat code from the E563 worker and its
imports so that the Job payload stays under the environment-variable limit; tests
check them against the originals.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import (
    _matrix,
    _staged_file,
    digest,
    file_digest,
    load_membership,
)
from scripts.ml.fit_magnification_mask_screen import (
    auc_draws,
    stratified_record_draws,
    validation_metrics,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import Archive
from scripts.ml.record_families import canonical_family
from scripts.ml.run_l1_mask_pool_ridge import check_file, solve_dual


CARDS = ("E572", "E578", "E581", "E582", "E594", "E598")
STREAMED = ("E572",)
H1, V2 = "h1_residual90", "virchow2_residual90"
BASE = "e563"
MANIFEST, PREDICTIONS, AGGREGATE = (
    "manifest.json",
    "predictions.private.npz",
    "aggregate.json",
)
POOLED = {arm: f"pooled-{arm}.private.npz" for arm in (H1, V2)}
# E563 constants (run_e563_h1_residual90_ridge); tests check they agree.
ALPHA = np.array([1.0])
DRAWS = 2000
SEED = 20261205
BLOCK_ROWS = 512
POOL_WORKERS = 4
SPLIT_COUNTS = {"train": 1428, "val": 304}
WIDTHS = {H1: 1536, V2: 2560}
STRONG = 0.30
TOL = 1e-10
ROSTER_SHA256 = "04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54"
MAPPING_SHA256 = "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"
COHORTS = ("grouped_oof_1428", "validation_304")
ARCHIVE_URI = re.compile(
    r"mlflow-artifacts:/3/[a-f0-9]{32}/artifacts/(?:[a-zA-Z0-9_-]+/)*([a-zA-Z0-9_-]+)"
)
MIN_DELTA_AUROC = 0.005
MEAN_TOL = 1e-6
# Card parameters.
SUBSET_ROWS, SUBSET_SEEDS, TILE_DOSE = 16, (20261211, 20261212, 20261213), 64
SUBSET_KINDS = ("half", "tiles64")
CLS_WIDTH = 1280
INNER_FOLDS, INNER_SEED = 5, 20261211
L1_RATIOS, ENET_ALPHAS, ENET_EPS, ENET_MAX_ITER = (0.1, 0.5, 0.9), 50, 1e-3, 5000
L2_GRID = np.logspace(-3, 3, 50)
BAG_SIZE, BAG_SEEDS, BAG_ALPHAS = (
    50,
    (20261211, 20261212, 20261213, 20261214, 20261215),
    (0.3, 30.0),
)
BAG_CURVE = (1, 5, 10, 25, 50)
RANDOM_SEEDS = (20261211, 20261212, 20261213, 20261214, 20261215)
THRESHOLDS, PRIMARY_THRESHOLD, MIN_LOW = (50, 100, 200, 500), 100, 10


# ------------------------------------------------------------------ as in E563


def purged_indices(family, fit, assess):
    return fit[~np.isin(family[fit], family[assess])]


def cross_validation(eligible, folds, family, target):
    """Use exactly the original fold identifiers still present in eligible."""
    result = []
    for k in sorted(set(folds[eligible])):
        assess = eligible[folds[eligible] == k]
        fit = purged_indices(family, eligible[folds[eligible] != k], assess)
        if len(set(target[fit] >= 0)) != 2 or set(family[fit]) & set(family[assess]):
            raise ValueError(
                "An original fold is infeasible after accession-family purge"
            )
        result.append((int(k), fit, assess))
    return result


def dual_predictions(gram, target, fit, assess, alphas):
    """Measure encoder feature energy within the fit partition, then solve every alpha."""
    k = gram[np.ix_(fit, fit)]
    mean = k.mean(axis=0)
    variance = float(k.diagonal().mean() - mean.mean())
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("A fit partition has no usable centered feature energy")
    coefficients, intercept = solve_dual(k / variance, target[fit], alphas)
    cross = (gram[np.ix_(assess, fit)] - mean) / variance
    return cross @ coefficients + intercept, coefficients, float(intercept), variance


def arm_metrics(target, score):
    """AUROC, index MAE, wrong signs and the strong-case counts at the zero cutoff."""
    correct = (target >= 0) == (score >= 0)
    strong = np.abs(target) >= STRONG
    high, low = target <= -STRONG, target >= STRONG
    return {
        **{
            k.removeprefix("val_"): v
            for k, v in validation_metrics(target, score).items()
        },
        "wrong_signs": int((~correct).sum()),
        "strong_wrong_signs": int((~correct & strong).sum()),
        "strong_false_lows": int((~correct & strong & (target > 0)).sum()),
        "strong_false_highs": int((~correct & strong & (target < 0)).sum()),
        "strong_high_risk_eligible": int(high.sum()),
        "strong_high_risk_misses": int((high & (score >= 0)).sum()),
        "strong_low_risk_eligible": int(low.sum()),
        "strong_low_risk_flags": int((low & (score < 0)).sum()),
    }


def paired_contrast(target, candidate, baseline, draws):
    """Paired family-bootstrap differences (candidate minus baseline)."""
    labels = target >= 0
    c_err, b_err = np.abs(candidate - target), np.abs(baseline - target)
    d_auc = auc_draws(labels, candidate, draws) - auc_draws(labels, baseline, draws)
    d_mae = np.array([c_err[d].mean() - b_err[d].mean() for d in draws])
    c, b = arm_metrics(target, candidate), arm_metrics(target, baseline)
    return {
        "slides": len(target),
        "delta_auroc": c["auroc"] - b["auroc"],
        "delta_auroc_ci": [float(q) for q in np.quantile(d_auc, (0.025, 0.975))],
        "delta_index_mae": c["index_mae"] - b["index_mae"],
        "delta_index_mae_ci": [float(q) for q in np.quantile(d_mae, (0.025, 0.975))],
        "delta_wrong_signs": c["wrong_signs"] - b["wrong_signs"],
        "delta_strong_high_risk_misses": c["strong_high_risk_misses"]
        - b["strong_high_risk_misses"],
        "delta_strong_low_risk_flags": c["strong_low_risk_flags"]
        - b["strong_low_risk_flags"],
    }


def draw_digest(draws):
    h = hashlib.sha256()
    for draw in draws:
        h.update(np.asarray((len(draw),), dtype="<i8").tobytes())
        h.update(draw.astype("<i8").tobytes())
    return h.hexdigest()


def score_cohorts(features, target, families, folds, train, val):
    """E563 grouped OOF over the training rows and the family-purged validation refit."""
    x = features.astype(np.float64)
    gram = x @ x.T
    sub = gram[np.ix_(train, train)]
    rows = np.arange(len(train))
    oof = np.full(len(train), np.nan)
    for _, fit, held in cross_validation(
        rows, folds[train], families[train], target[train]
    ):
        oof[held] = dual_predictions(sub, target[train], fit, held, ALPHA)[0][:, 0]
    if not np.isfinite(oof).all():
        raise ValueError("OOF scoring omitted training rows")
    fit = purged_indices(families, train, val)
    return {
        COHORTS[0]: oof,
        COHORTS[1]: dual_predictions(gram, target, fit, val, ALPHA)[0][:, 0],
    }


def refuse_unpublished(spec):
    for scope in SPLIT_COUNTS:
        uri = spec["uris"].get(scope)
        match = ARCHIVE_URI.fullmatch(uri) if isinstance(uri, str) else None
        if (
            match is None
            or "<" in uri
            or any(part.lower() == "test" for part in uri.split("/"))
            or not (match[1] == scope or match[1].endswith((f"_{scope}", f"-{scope}")))
        ):
            raise ValueError(f"The {scope} archive is unpublished or unexpected")


def open_archives(spec, roster):
    """List the train and validation archives; the test archive is never named."""
    archives, receipts = {}, {}
    for scope in SPLIT_COUNTS:
        listing = Archive.open(spec["uris"][scope])
        expected = {s for s, row in roster.items() if row["split"] == scope}
        wrong = (listing.files.keys() & roster.keys()) - expected
        if expected - listing.files.keys() or wrong:
            raise ValueError(f"{scope} archive does not match the development roster")
        allowed = {name: listing.files[name] for name in sorted(expected)}
        inventory = {
            n: {"name": e["name"], "bytes": e["bytes"]} for n, e in allowed.items()
        }
        if any(
            type(e["bytes"]) is not int or e["bytes"] <= 0 for e in inventory.values()
        ):
            raise ValueError("Invalid archive member size")
        archives[scope] = Archive(listing.uri, listing.directory, allowed)
        receipts[scope] = {
            "uri": spec["uris"][scope],
            "members": len(inventory),
            "listed_bytes": sum(e["bytes"] for e in inventory.values()),
            "inventory_sha256": digest(inventory),
        }
    return archives, receipts


def check_embedding_schema(schema, width):
    if any(schema.names.count(name) != 1 for name in ("x", "y", "embedding")):
        raise ValueError("Missing or ambiguous x, y or embedding field")
    kind = schema.field("embedding").type
    if (
        not (
            pa.types.is_list(kind)
            or pa.types.is_large_list(kind)
            or pa.types.is_fixed_size_list(kind)
        )
        or kind.value_type != pa.float32()
        or (pa.types.is_fixed_size_list(kind) and kind.list_size != width)
    ):
        raise ValueError(f"Expected float32 embeddings with width {width}")


# ------------------------------------------------------------------ inputs


@dataclass
class Data:
    ids: np.ndarray
    target: np.ndarray
    folds: np.ndarray
    families: np.ndarray
    train: np.ndarray
    val: np.ndarray
    roster: dict
    mapping_path: Path
    rows: dict = field(default_factory=dict)
    draws: dict = field(default_factory=dict)
    base: dict = field(default_factory=dict)
    v2_base: dict = field(default_factory=dict)
    features: dict = field(default_factory=dict)
    counts: np.ndarray | None = None
    gram: np.ndarray | None = None
    subsets: np.ndarray | None = None


def development(config):
    """Roster order, targets, folds and families exactly as E563 built them."""
    if (
        config["reference_roster"]["sha256"] != ROSTER_SHA256
        or config["data_mapping"]["sha256"] != MAPPING_SHA256
    ):
        raise ValueError("Expected the pinned development roster and mapping")
    roster = load_reference_roster(config)
    mapping_path = check_file(config["data_mapping"])
    mapping = load_membership(mapping_path, labels="dev")
    ids = np.array(sorted(roster))
    splits = np.array([roster[s]["split"] for s in ids])
    records = np.array([roster[s]["record_num"] for s in ids])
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
    d = Data(
        ids,
        target,
        np.array([roster[s]["fold"] for s in ids]),
        np.array([canonical_family(r) for r in records]),
        train,
        val,
        roster,
        mapping_path,
    )
    d.rows = {COHORTS[0]: train, COHORTS[1]: val}
    return d


def load_e563(spec, arms):
    """Verify the E563 manifest and each artifact digest before anything is parsed."""
    root = Path(spec["directory"])
    if file_digest(root / MANIFEST) != spec["manifest_sha256"]:
        raise ValueError("The E563 manifest differs from the pinned digest")
    manifest = json.loads((root / MANIFEST).read_bytes())
    if (
        manifest.get("experiment") != "E563"
        or manifest.get("roster_sha256") != ROSTER_SHA256
        or manifest.get("mapping_sha256") != MAPPING_SHA256
        or manifest.get("head_sha256") != spec["head_sha256"]
    ):
        raise ValueError("The E563 manifest does not describe the pinned baseline")
    receipts = {MANIFEST: spec["manifest_sha256"]}
    for name in (*(POOLED[arm] for arm in arms), PREDICTIONS, AGGREGATE):
        expected = manifest.get("artifacts", {}).get(name)
        if not isinstance(expected, str) or file_digest(root / name) != expected:
            raise ValueError(f"E563 artifact digest mismatch: {name}")
        receipts[name] = expected
    pooled = {}
    for arm in arms:
        with np.load(root / POOLED[arm], allow_pickle=False) as data:
            pooled[arm] = {
                key: data[key] for key in ("slide_ids", "counts", "features")
            }
    keys = ("train_ids", "val_ids", *(f"{arm}__{c}" for arm in arms for c in COHORTS))
    with np.load(root / PREDICTIONS, allow_pickle=False) as data:
        predictions = {key: data[key] for key in keys}
    return pooled, predictions, json.loads((root / AGGREGATE).read_bytes()), receipts


def check_witnesses(aggregate, witnesses, head_sha256, arms):
    """The saved E563 aggregate must agree with the committed evidence witnesses."""
    if (
        aggregate.get("experiment") != "E563"
        or aggregate.get("head_sha256") != head_sha256
    ):
        raise ValueError("The saved E563 aggregate is not the pinned baseline")
    for cohort in COHORTS:
        saved, expected = aggregate["cohorts"][cohort], witnesses[cohort]
        if saved["bootstrap_draw_sha256"] != expected["bootstrap_draw_sha256"] or any(
            saved["arm_metrics"][arm][key] != expected[arm][key]
            for arm in arms
            for key in ("auroc", "index_mae")
        ):
            raise ValueError(
                f"The saved E563 aggregate differs from the {cohort} witness"
            )


def replay(d, arm, pooled, predictions, witnesses):
    """Refit E563 from the pooled means and require its witnesses to 1e-10."""
    if (
        not np.array_equal(pooled["slide_ids"], d.ids)
        or not np.array_equal(predictions["train_ids"], d.ids[d.train])
        or not np.array_equal(predictions["val_ids"], d.ids[d.val])
    ):
        raise ValueError("E563 artifacts are not in the development roster order")
    features = pooled["features"]
    if (
        features.shape != (len(d.ids), WIDTHS[arm])
        or not np.isfinite(features).all()
        or (pooled["counts"] <= 0).any()
    ):
        raise ValueError(f"Unexpected pooled {arm} features")
    scores = score_cohorts(features, d.target, d.families, d.folds, d.train, d.val)
    result = {}
    for cohort, rows in d.rows.items():
        metrics = arm_metrics(d.target[rows], scores[cohort])
        expected = witnesses[cohort][arm]
        metric_delta = max(
            abs(metrics[k] - expected[k]) for k in ("auroc", "index_mae")
        )
        score_delta = float(
            np.max(np.abs(scores[cohort] - predictions[f"{arm}__{cohort}"]))
        )
        if metric_delta > TOL or score_delta > TOL:
            raise ValueError(
                f"The E563 {arm} {cohort} replay failed: {metric_delta}, {score_delta}"
            )
        result[cohort] = {
            "metric_max_abs_difference": metric_delta,
            "score_max_abs_difference": score_delta,
        }
    return scores, result


def file_formats(path, ids):
    """Slide file format (mrxs or tiff) from the mapping path suffix."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        found = {
            Path(p).stem: Path(p).suffix.casefold().lstrip(".")
            for row in csv.DictReader(stream)
            if (p := (row.get("path") or "").strip())
        }
    return np.array([found[s] for s in ids])


# ------------------------------------------------------------------ bag pass


def subset_rows(n, slide, seed, kind):
    """16 seed-locked random tile subsets: half the bag, or 64 tiles (all if fewer)."""
    key = hashlib.sha256(f"E572:{seed}:{kind}:{slide}".encode()).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(key, "little")))
    size = max(1, n // 2) if kind == "half" else min(TILE_DOSE, n)
    return [np.sort(rng.choice(n, size, replace=False)) for _ in range(SUBSET_ROWS)]


def subset_means(tiles, slide):
    """E572 subset means, shape (seeds, kinds, 16, width), float64 accumulation."""
    x = tiles.astype(np.float64)
    n = len(x)
    subsets = np.empty((len(SUBSET_SEEDS), len(SUBSET_KINDS), SUBSET_ROWS, x.shape[1]))
    for i, seed in enumerate(SUBSET_SEEDS):
        for j, kind in enumerate(SUBSET_KINDS):
            select = np.zeros((SUBSET_ROWS, n))
            for r, rows in enumerate(subset_rows(n, slide, seed, kind)):
                select[r, rows] = 1.0 / len(rows)
            subsets[i, j] = select @ x
    return subsets.astype(np.float32)


def bag_summary(path, width, slide):
    """Full mean accumulated exactly as E563 pooled it, plus the subset means."""
    total = np.zeros(width, dtype=np.float64)
    chunks = []
    with pq.ParquetFile(path) as source:
        check_embedding_schema(source.schema_arrow, width)
        for batch in source.iter_batches(
            batch_size=BLOCK_ROWS, columns=["embedding"], use_threads=False
        ):
            matrix = _matrix(batch["embedding"], width)
            total += matrix.sum(axis=0, dtype=np.float64)
            chunks.append(matrix)
    if not chunks:
        raise ValueError("Empty embedding bag")
    tiles = np.concatenate(chunks)
    return (
        (total / len(tiles)).astype(np.float32),
        len(tiles),
        subset_means(tiles, slide),
    )


def stream_summaries(d, spec, scratch):
    """One pass over the E563 H1 bags; the full means must reproduce E563."""
    refuse_unpublished(spec)
    archives, receipts = open_archives(spec, d.roster)
    if receipts != spec["inventory"]:
        raise ValueError("An E563 H1 archive inventory changed")
    width = WIDTHS[H1]

    def one(slide):
        archive = archives[d.roster[slide]["split"]]
        info = archive.files[slide]
        with _staged_file(
            archive.uri, archive.directory, info["name"], info["bytes"], scratch
        ) as staged:
            return bag_summary(staged, width, slide)

    n = len(d.ids)
    means = np.empty((n, width), dtype=np.float32)
    counts = np.empty(n, dtype=np.int64)
    subsets = np.empty(
        (n, len(SUBSET_SEEDS), len(SUBSET_KINDS), SUBSET_ROWS, width), np.float32
    )
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for i, (mean, count, subset) in enumerate(
            pool.map(one, [str(s) for s in d.ids])
        ):
            means[i], counts[i], subsets[i] = mean, count, subset
            if (i + 1) % 100 == 0 or i + 1 == n:
                print(f"Summarized {i + 1}/{n} bags.", flush=True)
    error = np.abs(means.astype(np.float64) - d.features[H1])
    if not np.array_equal(counts, d.counts) or error.max() > MEAN_TOL:
        raise ValueError("The streamed H1 bags do not reproduce the E563 pooled means")
    d.subsets = subsets
    return receipts, {
        "tiles": int(counts.sum()),
        "mean_max_abs_difference": float(error.max()),
        "slides_with_mean_rounding_difference": int((error > 0).any(axis=1).sum()),
        "slides_with_one_tile": int((counts == 1).sum()),
    }


# ------------------------------------------------------------------ shared fitting


def outer_plan(d):
    """The five E563 grouped OOF fit partitions and the purged validation refit."""
    plan = [
        (f"fold{k}", fit, held)
        for k, fit, held in cross_validation(d.train, d.folds, d.families, d.target)
    ]
    if len(plan) != 5:
        raise ValueError("Expected the five original outer folds")
    plan.append(("validation", purged_indices(d.families, d.train, d.val), d.val))
    return plan


def collect(d, fit_one):
    """Score every outer partition with ``fit_one(index, name, fit, held)``."""
    full, details = {}, []
    for index, (name, fit, held) in enumerate(outer_plan(d)):
        if set(d.families[fit]) & set(d.families[held]):
            raise ValueError("A fit partition shares a family with its assessed slides")
        scores, info = fit_one(index, name, fit, held)
        for arm, values in scores.items():
            full.setdefault(arm, np.full(len(d.target), np.nan))[held] = values
        details.append({"partition": name, "fit_slides": len(fit), **info})
    out = {}
    for arm, values in full.items():
        if not all(np.isfinite(values[rows]).all() for rows in d.rows.values()):
            raise ValueError(f"Arm {arm} omitted an assessed slide")
        out[arm] = {cohort: values[rows] for cohort, rows in d.rows.items()}
    return out, details


def energy(gram, fit):
    k = gram[np.ix_(fit, fit)]
    return float(k.diagonal().mean() - k.mean())


def feature_energy(x, fit):
    return float(((x[fit] - x[fit].mean(axis=0)) ** 2).sum(axis=1).mean())


def ridge_rows(gram, d, rows, held, alpha=1.0):
    """E563 normalized ridge fitted on ``rows`` (energy recomputed on them)."""
    if len(set(d.target[rows] >= 0)) != 2:
        raise ValueError("A fit subset lost a sign class")
    return dual_predictions(gram, d.target, rows, held, np.array([alpha]))[0][:, 0]


def weighted_dual(gram, target, fit, weights, held, alpha, scale):
    """Weighted kernel ridge, unpenalized intercept, kernel divided by ``scale``."""
    keep = weights > 0
    fit, weights = fit[keep], weights[keep]
    share = weights / weights.sum()
    k = gram[np.ix_(fit, fit)]
    kw = k @ share
    center = float(share @ kw)
    root = np.sqrt(weights)
    m = (k - kw[:, None] - kw[None, :] + center) * root[:, None] * root[None, :] / scale
    m.flat[:: len(fit) + 1] += alpha
    y_center = float(share @ target[fit])
    factor = cho_factor(m, lower=True, overwrite_a=True, check_finite=False)
    dual = root * cho_solve(factor, root * (target[fit] - y_center), check_finite=False)
    cross = gram[np.ix_(held, fit)]
    cross = cross - (cross @ share)[:, None] - kw[None, :] + center
    return cross @ dual / scale + y_center


def weighted_rows_ridge(rows, y, weights, scale, alpha=1.0):
    """Primal weighted ridge on rows; penalty alpha * scale matches the E563 normalization."""
    share = weights / weights.sum()
    center, y_center = share @ rows, float(share @ y)
    root = np.sqrt(weights)
    scaled = (rows - center) * root[:, None]
    lhs = scaled.T @ scaled
    lhs.flat[:: lhs.shape[0] + 1] += alpha * scale
    factor = cho_factor(lhs, lower=True, overwrite_a=True, check_finite=False)
    coef = cho_solve(factor, scaled.T @ ((y - y_center) * root), check_finite=False)
    return coef, y_center - center @ coef


def family_folds(families, rows, k=INNER_FOLDS, seed=INNER_SEED):
    """Seeded family-grouped k-fold split of ``rows`` (positions into ``rows``)."""
    unique = np.unique(families[rows])
    order = np.random.default_rng(seed).permutation(len(unique))
    assignment = dict(zip(unique[order], np.arange(len(unique)) % k, strict=True))
    labels = np.array([assignment[f] for f in families[rows]])
    return [
        (np.flatnonzero(labels != j), np.flatnonzero(labels == j)) for j in range(k)
    ]


def standardize(x, fit):
    mean, sd = x[fit].mean(axis=0), x[fit].std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return (x - mean) / sd, sd


def choose(errors, alphas):
    """Lowest error; ties go to the larger penalty (E508)."""
    return min(zip(errors, alphas, strict=True), key=lambda pair: (pair[0], -pair[1]))[
        1
    ]


# ------------------------------------------------------------------ evaluation


def transitions(target, candidate, baseline):
    high = target <= -STRONG
    c_miss, b_miss = high & (candidate >= 0), high & (baseline >= 0)
    return {
        "strong_high_risk_misses_corrected": int((b_miss & ~c_miss).sum()),
        "strong_high_risk_misses_introduced": int((c_miss & ~b_miss).sum()),
        "sign_disagreements": int(((candidate >= 0) != (baseline >= 0)).sum()),
    }


def evaluate(d, scores, contrasts):
    """Arm metrics and paired contrasts on both cohorts with the E563 draws."""
    scores = {BASE: d.base} | scores
    result = {}
    for cohort, rows in d.rows.items():
        y = d.target[rows]
        s = {arm: values[cohort] for arm, values in scores.items()}
        result[cohort] = {
            "arm_metrics": {arm: arm_metrics(y, v) for arm, v in s.items()},
            "contrasts": {
                f"{c}_minus_{b}": paired_contrast(y, s[c], s[b], d.draws[cohort])
                | transitions(y, s[c], s[b])
                for c, b in contrasts
            },
        }
    return result


def go_rule(contrast):
    """DAUROC >= 0.005, its CI above 0, and the d index MAE CI upper bound <= 0."""
    gain = (
        contrast["delta_auroc"] >= MIN_DELTA_AUROC and contrast["delta_auroc_ci"][0] > 0
    )
    mae = contrast["delta_index_mae_ci"][1] <= 0
    flag = contrast["delta_strong_high_risk_misses"] > 0
    return {
        "auroc_gain_with_ci_above_zero": bool(gain),
        "index_mae_upper_bound_not_above_zero": bool(mae),
        "strong_high_risk_net_increase_flag": bool(flag),
        "passes": bool(gain and mae),
    }


def decide(result, keys):
    """All listed primary-cohort contrasts must pass the go rule."""
    checks = {key: go_rule(result[COHORTS[0]]["contrasts"][key]) for key in keys}
    return {
        "min_delta_auroc": MIN_DELTA_AUROC,
        "contrasts": checks,
        "go": all(check["passes"] for check in checks.values()),
    }


def correlation(a, b):
    ranks = [np.argsort(np.argsort(v, kind="stable"), kind="stable") for v in (a, b)]
    return {
        "pearson": float(np.corrcoef(a, b)[0, 1]),
        "spearman": float(np.corrcoef(*ranks)[0, 1]),
        "mean_abs_difference": float(np.mean(np.abs(a - b))),
    }


def gram_of(x):
    x = np.asarray(x, dtype=np.float64)
    return x @ x.T


def band_metrics(d, scores, band=STRONG):
    """AUROC and index MAE inside |index| < band, per cohort and arm."""
    out = {}
    for cohort, rows in d.rows.items():
        y = d.target[rows]
        inside = np.abs(y) < band
        out[cohort] = {"slides": int(inside.sum())} | {
            arm: {
                key: arm_metrics(y[inside], values[cohort][inside])[key]
                for key in ("auroc", "index_mae")
            }
            for arm, values in ({BASE: d.base} | scores).items()
        }
    return out


# ------------------------------------------------------------------ E572


def e572_scores(d):
    """Per-seed augmented fits scored on full means and on held-out subset means."""
    means = d.features[H1].astype(np.float64)
    subsets = d.subsets
    width = means.shape[1]

    def fit_one(index, name, fit, held):
        scale = feature_energy(means, fit)
        scores = {}
        for i, seed in enumerate(SUBSET_SEEDS):
            for j, kind in enumerate(SUBSET_KINDS):
                rows = subsets[fit, i, j].reshape(-1, width).astype(np.float64)
                y = np.repeat(d.target[fit], SUBSET_ROWS)
                weights = np.full(len(rows), 1.0 / SUBSET_ROWS)
                coef, bias = weighted_rows_ridge(rows, y, weights, scale)
                scores[f"{kind}_seed{seed}"] = means[held] @ coef + bias
                if kind == "half":
                    held_rows = subsets[held, i, j].astype(np.float64)
                    scores[f"half_seed{seed}_subset_scored"] = (held_rows @ coef).mean(
                        axis=1
                    ) + bias
        return scores, {"centered_feature_energy": scale}

    return collect(d, fit_one)


def run_e572(d):
    scores, folds = e572_scores(d)
    for kind in SUBSET_KINDS:
        scores[f"{kind}_seed_mean"] = {
            c: np.mean([scores[f"{kind}_seed{s}"][c] for s in SUBSET_SEEDS], axis=0)
            for c in COHORTS
        }
    pairs = [(f"{kind}_seed{s}", BASE) for kind in SUBSET_KINDS for s in SUBSET_SEEDS]
    pairs += [(f"{kind}_seed_mean", BASE) for kind in SUBSET_KINDS]
    pairs += [(f"half_seed{s}_subset_scored", f"half_seed{s}") for s in SUBSET_SEEDS]
    result = evaluate(d, scores, pairs)
    consistency = {
        c: {
            f"seed{s}": correlation(
                scores[f"half_seed{s}_subset_scored"][c], scores[f"half_seed{s}"][c]
            )
            for s in SUBSET_SEEDS
        }
        for c in COHORTS
    }
    return {
        "subset_rows_per_slide": SUBSET_ROWS,
        "subset_seeds": list(SUBSET_SEEDS),
        "per_partition": folds,
        "cohorts": result,
        "subset_scoring_agreement": consistency,
        "decision_primary_half": decide(
            result, [f"half_seed{s}_minus_{BASE}" for s in SUBSET_SEEDS]
        ),
        "exploratory_tiles64": decide(
            result, [f"tiles64_seed{s}_minus_{BASE}" for s in SUBSET_SEEDS]
        ),
    }


# ------------------------------------------------------------------ E578


def run_e578(d):
    v2 = d.features[V2]
    cls = score_cohorts(
        v2[:, :CLS_WIDTH], d.target, d.families, d.folds, d.train, d.val
    )
    scores = {"virchow2_cls_only": cls, "virchow2_cls_plus_mean_patch": d.v2_base}
    pairs = [
        ("virchow2_cls_only", "virchow2_cls_plus_mean_patch"),
        ("virchow2_cls_only", BASE),
        ("virchow2_cls_plus_mean_patch", BASE),
    ]
    result = evaluate(d, scores, pairs)
    return {
        "columns": {"cls": [1, CLS_WIDTH], "mean_patch": [CLS_WIDTH + 1, WIDTHS[V2]]},
        "cohorts": result,
        "decision": decide(
            result, ["virchow2_cls_only_minus_virchow2_cls_plus_mean_patch"]
        ),
    }


# ------------------------------------------------------------------ E581


def jaccard(supports):
    values = [
        len(a & b) / len(a | b) if a | b else 1.0
        for i, a in enumerate(supports)
        for b in supports[i + 1 :]
    ]
    return {
        "pairs": len(values),
        "mean": float(np.mean(values)),
        "min": float(np.min(values)),
    }


def run_e581(d):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import ElasticNetCV

    x = d.features[H1].astype(np.float64)
    supports = []

    def fit_one(index, name, fit, held):
        z, _ = standardize(x, fit)
        inner = family_folds(d.families, fit)
        if any(len(set(d.target[fit[a]] >= 0)) != 2 for a, _ in inner):
            raise ValueError("An inner fit lost a sign class")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model = ElasticNetCV(
                l1_ratio=list(L1_RATIOS),
                alphas=ENET_ALPHAS,
                eps=ENET_EPS,
                cv=inner,
                max_iter=ENET_MAX_ITER,
                selection="cyclic",
                n_jobs=POOL_WORKERS,
            ).fit(z[fit], d.target[fit])
        support = set(np.flatnonzero(model.coef_).tolist())
        if name != "validation":
            supports.append(support)
        gram = gram_of(z)
        mse = np.zeros(len(L2_GRID))
        for a, b in inner:
            pred = dual_predictions(gram, d.target, fit[a], fit[b], L2_GRID)[0]
            mse += ((pred - d.target[fit[b], None]) ** 2).mean(axis=0) / len(inner)
        lam = choose(mse, L2_GRID)
        scores = {
            "elastic_net": model.predict(z[held]),
            "l2_nested_standardized": dual_predictions(
                gram, d.target, fit, held, np.array([lam])
            )[0][:, 0],
        }
        l1_index = L1_RATIOS.index(model.l1_ratio_)
        return scores, {
            "elastic_net": {
                "alpha": float(model.alpha_),
                "l1_ratio": float(model.l1_ratio_),
                "alpha_over_alpha_max": float(
                    model.alpha_ / model.alphas_[l1_index].max()
                ),
                "inner_mse": float(model.mse_path_.mean(axis=-1).min()),
                "nonzero_coefficients": len(support),
                "convergence_warnings": sum(
                    issubclass(w.category, ConvergenceWarning) for w in caught
                ),
            },
            "l2_nested_standardized": {
                "normalized_alpha": float(lam),
                "inner_mse": float(mse.min()),
            },
        }

    scores, folds = collect(d, fit_one)
    pairs = [
        ("elastic_net", BASE),
        ("elastic_net", "l2_nested_standardized"),
        ("l2_nested_standardized", BASE),
    ]
    result = evaluate(d, scores, pairs)
    return {
        "l1_ratios": list(L1_RATIOS),
        "alphas_per_path": ENET_ALPHAS,
        "alpha_min_ratio": ENET_EPS,
        "l2_normalized_alpha_grid": [
            float(L2_GRID[0]),
            float(L2_GRID[-1]),
            len(L2_GRID),
        ],
        "inner_folds": INNER_FOLDS,
        "inner_seed": INNER_SEED,
        "per_partition": folds,
        "oof_support_jaccard": jaccard(supports),
        "cohorts": result,
        "decision": decide(result, [f"elastic_net_minus_{BASE}"]),
    }


# ------------------------------------------------------------------ E582


def bag_members(families, fit, seed, index):
    """Family-bootstrap weights and log-uniform alphas for one fit partition."""
    rng = np.random.default_rng([seed, index])
    unique, inverse = np.unique(families[fit], return_inverse=True)
    low, high = np.log(BAG_ALPHAS[0]), np.log(BAG_ALPHAS[1])
    for _ in range(BAG_SIZE):
        drawn = np.bincount(
            rng.integers(len(unique), size=len(unique)), minlength=len(unique)
        )
        yield drawn[inverse].astype(np.float64), float(np.exp(rng.uniform(low, high)))


def run_e582(d):
    gram = d.gram
    primary = BAG_SEEDS[0]
    alphas = []

    def fit_one(index, name, fit, held):
        scale = energy(gram, fit)
        ones = np.ones(len(fit))
        scores = {}
        for seed in BAG_SEEDS:
            members, boot, draw = [], [], []
            for weights, alpha in bag_members(d.families, fit, seed, index):
                members.append(
                    weighted_dual(gram, d.target, fit, weights, held, alpha, scale)
                )
                if seed == primary:
                    alphas.append(alpha)
                    boot.append(
                        weighted_dual(gram, d.target, fit, weights, held, 1.0, scale)
                    )
                    draw.append(
                        weighted_dual(gram, d.target, fit, ones, held, alpha, scale)
                    )
            members = np.array(members)
            scores[f"bag_seed{seed}"] = members.mean(axis=0)
            if seed == primary:
                scores["bootstrap_alpha1"] = np.mean(boot, axis=0)
                scores["alpha_draws_no_bootstrap"] = np.mean(draw, axis=0)
                for size in BAG_CURVE:
                    scores[f"bag_size{size}"] = members[:size].mean(axis=0)
        return scores, {"centered_feature_energy": scale}

    scores, folds = collect(d, fit_one)
    bag = f"bag_seed{primary}"

    def brief(cohort, values):
        metrics = arm_metrics(d.target[d.rows[cohort]], values)
        return {k: metrics[k] for k in ("auroc", "index_mae")}

    curves = {
        str(size): {c: brief(c, v) for c, v in scores.pop(f"bag_size{size}").items()}
        for size in BAG_CURVE
    }
    seeds = {
        c: {f"seed{s}": brief(c, scores[f"bag_seed{s}"][c]) for s in BAG_SEEDS}
        for c in COHORTS
    }
    spread = {
        c: {
            f"{k}_sd": float(np.std([v[k] for v in per.values()], ddof=1))
            for k in ("auroc", "index_mae")
        }
        | {
            f"{k}_range": float(np.ptp([v[k] for v in per.values()]))
            for k in ("auroc", "index_mae")
        }
        for c, per in seeds.items()
    }
    descriptive = {f"bag_seed{s}" for s in BAG_SEEDS[1:]}
    kept = {arm: v for arm, v in scores.items() if arm not in descriptive}
    pairs = [
        (bag, BASE),
        ("bootstrap_alpha1", BASE),
        ("alpha_draws_no_bootstrap", BASE),
    ]
    result = evaluate(d, kept, pairs)
    drawn = np.array(alphas)
    return {
        "bag_size": BAG_SIZE,
        "bag_seeds": list(BAG_SEEDS),
        "primary_bag": bag,
        "alpha_range": list(BAG_ALPHAS),
        "per_partition": folds,
        "drawn_alphas_primary_seed": {
            "count": len(drawn),
            "median": float(np.median(drawn)),
            "quartiles": [float(q) for q in np.quantile(drawn, (0.25, 0.75))],
            "range": [float(drawn.min()), float(drawn.max())],
        },
        "ensemble_size_curve": curves,
        "bag_seed_metrics": seeds,
        "bag_seed_spread": spread,
        "cohorts": result,
        "decision": decide(result, [f"{bag}_minus_{BASE}"]),
    }


# ------------------------------------------------------------------ E594


def run_e594(d):
    gram = d.gram

    def fit_one(index, name, fit, held):
        extremes = fit[np.abs(d.target[fit]) >= STRONG]
        scores = {"extremes_only": ridge_rows(gram, d, extremes, held)}
        for seed in RANDOM_SEEDS:
            pick = np.sort(
                np.random.default_rng([seed, index]).choice(
                    fit, len(extremes), replace=False
                )
            )
            scores[f"random_size_matched_seed{seed}"] = ridge_rows(gram, d, pick, held)
        return scores, {
            "extreme_fit_slides": len(extremes),
            "strong_high_risk_fit_slides": int((d.target[extremes] <= -STRONG).sum()),
        }

    scores, folds = collect(d, fit_one)
    randoms = [f"random_size_matched_seed{s}" for s in RANDOM_SEEDS]
    pairs = (
        [("extremes_only", BASE)]
        + [(r, BASE) for r in randoms]
        + [("extremes_only", r) for r in randoms]
    )
    result = evaluate(d, scores, pairs)
    return {
        "extreme_threshold": STRONG,
        "random_seeds": list(RANDOM_SEEDS),
        "per_partition": folds,
        "middle_band": band_metrics(d, scores),
        "cohorts": result,
        "decision": decide(result, [f"extremes_only_minus_{BASE}"]),
    }


# ------------------------------------------------------------------ E598


def census(d, formats, counts, threshold):
    low = counts < threshold
    out = {}
    for cohort, rows in d.rows.items():
        y, keep = d.target[rows], low[rows]
        entry = {
            "slides_below": int(keep.sum()),
            "high_risk_below": int((keep & (y < 0)).sum()),
            "low_risk_below": int((keep & (y >= 0)).sum()),
            "by_format": {
                f: int((keep & (formats[rows] == f)).sum())
                for f in sorted(set(formats))
            },
        }
        if cohort == COHORTS[0]:
            entry["by_fold"] = {
                str(k): int((keep & (d.folds[rows] == k)).sum())
                for k in sorted(set(d.folds[rows]))
            }
        out[cohort] = entry
    return out


def stratum(d, scores, cohort, mask, arm):
    """Paired metrics on a stratum of one cohort, with draws for that stratum."""
    rows = d.rows[cohort][mask]
    y, fam = d.target[rows], d.families[rows]
    c, b = scores[arm][cohort][mask], d.base[cohort][mask]
    draws = stratified_record_draws(y >= 0, fam, DRAWS, SEED)
    return {"arm_metrics": {BASE: arm_metrics(y, b), arm: arm_metrics(y, c)}} | {
        "contrast": paired_contrast(y, c, b, draws) | transitions(y, c, b)
    }


def low_errors(d, scores, cohort, mask, arm):
    y = d.target[d.rows[cohort][mask]]
    out = {"slides": int(mask.sum())}
    for name, values in (
        (BASE, d.base[cohort][mask]),
        (arm, scores[arm][cohort][mask]),
    ):
        out[name] = {
            "index_mae": float(np.abs(values - y).mean()) if len(y) else None,
            "wrong_signs": int(((values >= 0) != (y >= 0)).sum()),
            "strong_high_risk_misses": int(((y <= -STRONG) & (values >= 0)).sum()),
        }
    return out


def run_e598(d):
    counts = d.counts
    formats = file_formats(d.mapping_path, d.ids)
    tiles = {
        c: [float(q) for q in np.quantile(counts[rows], (0.0, 0.05, 0.5, 0.95, 1.0))]
        for c, rows in d.rows.items()
    }
    out = {
        "thresholds": list(THRESHOLDS),
        "tile_count_quantiles_0_5_50_95_100": tiles,
        "census": {str(t): census(d, formats, counts, t) for t in THRESHOLDS},
    }
    below = int((counts[d.train] < PRIMARY_THRESHOLD).sum())
    if below < MIN_LOW:
        return out | {
            "stopped": True,
            "stop_rule": f"{below} training slides below {PRIMARY_THRESHOLD} tiles",
        }
    gram = d.gram

    def fit_one(index, name, fit, held):
        scores = {
            f"min_tiles_{t}": ridge_rows(gram, d, fit[counts[fit] >= t], held)
            for t in THRESHOLDS
        }
        return scores, {
            f"excluded_fit_slides_{t}": int((counts[fit] < t).sum()) for t in THRESHOLDS
        }

    scores, folds = collect(d, fit_one)
    arm = f"min_tiles_{PRIMARY_THRESHOLD}"
    result = evaluate(d, scores, [(f"min_tiles_{t}", BASE) for t in THRESHOLDS])
    strata = {}
    for cohort, rows in d.rows.items():
        kept = counts[rows] >= PRIMARY_THRESHOLD
        strata[cohort] = {
            "at_least_threshold": stratum(d, scores, cohort, kept, arm),
            "below_threshold": low_errors(d, scores, cohort, ~kept, arm),
        }
    return out | {
        "stopped": False,
        "per_partition": folds,
        "cohorts": result,
        "strata": strata,
        "decision": decide(result, [f"{arm}_minus_{BASE}"]),
    }


RUNNERS = {
    "E572": run_e572,
    "E578": run_e578,
    "E581": run_e581,
    "E582": run_e582,
    "E594": run_e594,
    "E598": run_e598,
}


# ------------------------------------------------------------------ run


def run(config, scratch=None, threads=4):
    started = perf_counter()
    cards = tuple(config["cards"])
    if not cards or len(set(cards)) != len(cards) or set(cards) - set(CARDS):
        raise ValueError("Select a nonempty subset of the E572-E598 cards")
    streamed = [card for card in cards if card in STREAMED]
    if streamed and (scratch is None or not Path(scratch).is_dir()):
        raise ValueError("Streaming cards need an existing scratch directory")
    arms = (H1, V2) if "E578" in cards else (H1,)
    d = development(config)
    pooled, predictions, saved, receipts = load_e563(config["e563"], arms)
    witnesses = config["witnesses"]
    check_witnesses(saved, witnesses, config["e563"]["head_sha256"], arms)
    aggregate = {
        "experiments": list(cards),
        "baseline": "E563 h1_residual90 normalized ridge alpha 1",
        "paired_family_bootstrap_draws": DRAWS,
        "paired_family_bootstrap_seed": SEED,
        "e563_inputs": receipts,
        "test_inputs": [],
        "primary_cohort": COHORTS[0],
    }
    with threadpool_limits(limits=threads, user_api="blas"):
        replayed = {}
        for arm in arms:
            scores, replayed[arm] = replay(d, arm, pooled[arm], predictions, witnesses)
            d.features[arm] = pooled[arm]["features"]
            if arm == H1:
                d.base, d.counts = scores, pooled[arm]["counts"]
            else:
                d.v2_base = scores
        aggregate["e563_replay"] = replayed
        print("The E563 replay matched the recorded witnesses.", flush=True)
        for cohort, rows in d.rows.items():
            d.draws[cohort] = stratified_record_draws(
                d.target[rows] >= 0, d.families[rows], DRAWS, SEED
            )
            if (
                draw_digest(d.draws[cohort])
                != witnesses[cohort]["bootstrap_draw_sha256"]
            ):
                raise ValueError(f"The {cohort} bootstrap draws differ from E563")
        d.gram = gram_of(d.features[H1])
    if streamed:
        with threadpool_limits(limits=1, user_api="blas"):
            aggregate["archive_inputs"], aggregate["bag_custody"] = stream_summaries(
                d, config["archive"], Path(scratch)
            )
    aggregate["cards"] = {}
    for card in cards:
        begun = perf_counter()
        with threadpool_limits(limits=threads, user_api="blas"):
            section = RUNNERS[card](d)
        aggregate["cards"][card] = section | {"elapsed_seconds": perf_counter() - begun}
        print(f"{card} finished.", flush=True)
    aggregate["elapsed_seconds"] = perf_counter() - started
    return aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args()
    os.umask(0o077)
    aggregate = run(json.loads(args.config.read_bytes()), args.scratch, args.threads)
    print(json.dumps(aggregate, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
