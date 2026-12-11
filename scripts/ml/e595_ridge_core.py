"""Light copies of the E563/E586 ridge, replay and metric helpers for the E595 worker.

The E563 worker imports a module chain whose source alone fills the 120 KiB Job
payload, so the E595/E596/E612 worker packages these copies instead. Each
function is a line-for-line copy of the cited original; tests assert that they
give identical results, and the E563 replay gate (1e-10) checks them on the real
data before anything new is scored.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pyarrow as pa

from preprocessing.slide_statistics import digest, file_digest, load_membership
from scripts.ml.fit_magnification_mask_screen import (
    auc_draws,
    stratified_record_draws,
    validation_metrics,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import Archive
from scripts.ml.record_families import canonical_family
from scripts.ml.run_l1_mask_pool_ridge import check_file, solve_dual


# run_e563_h1_residual90_ridge
ALPHA = np.array([1.0], dtype=np.float64)
DRAWS = 2000
SEED = 20261205
STRIDE = 224
BLOCK_ROWS = 512
POOL_WORKERS = 4
SPLIT_COUNTS = {"train": 1428, "val": 304}
WIDTH = 1536
STRONG = 0.30
TOL = 1e-10
ROSTER_SHA256 = "04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54"
COHORTS = ("grouped_oof_1428", "validation_304")
ARCHIVE_URI = re.compile(
    r"mlflow-artifacts:/3/[a-f0-9]{32}/artifacts/(?:[a-zA-Z0-9_-]+/)*([a-zA-Z0-9_-]+)"
)
# run_e586_h1_fold_ensemble
ARM = "h1_residual90"
MAPPING_SHA256 = "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"
MANIFEST = "manifest.json"
POOLED = f"pooled-{ARM}.private.npz"
PREDICTIONS = "predictions.private.npz"
AGGREGATE = "aggregate.json"
ARTIFACTS = (POOLED, PREDICTIONS, AGGREGATE)
THREADS = 4


# ------------------------------------------------------------------ ridge


def purged_indices(family, fit, assess):
    """Copy of run_l2_cm5_soft_sign.purged_indices."""
    return fit[~np.isin(family[fit], family[assess])]


def cross_validation(eligible, folds, family, target):
    """Copy of fit_optimus_l1_benchmark.cross_validation."""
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
    """Copy of fit_optimus_l1_benchmark.dual_predictions."""
    k = gram[np.ix_(fit, fit)]
    mean = k.mean(axis=0)
    variance = float(k.diagonal().mean() - mean.mean())
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("A fit partition has no usable centered feature energy")
    coefficients, intercept = solve_dual(k / variance, target[fit], alphas)
    cross = (gram[np.ix_(assess, fit)] - mean) / variance
    return cross @ coefficients + intercept, coefficients, float(intercept), variance


def ridge_scores(gram, target, fit, held):
    scores, *_ = dual_predictions(gram, target, fit, held, ALPHA)
    return scores[:, 0]


def grouped_oof(gram, target, families, folds):
    rows = np.arange(len(target))
    scores = np.full(len(target), np.nan)
    seen = []
    for _, fit, held in cross_validation(rows, folds, families, target):
        if set(families[fit]) & set(families[held]):
            raise ValueError("A fit partition shares a family with its assessed fold")
        scores[held] = ridge_scores(gram, target, fit, held)
        seen.append(held)
    if not np.array_equal(np.sort(np.concatenate(seen)), rows):
        raise ValueError("Assessment folds must partition the training slides")
    if not np.isfinite(scores).all():
        raise ValueError("OOF scoring omitted training rows")
    return scores


def score_cohorts(features, target, families, folds, train, val):
    """Copy of run_e563_h1_residual90_ridge.score_cohorts."""
    x = features.astype(np.float64)
    gram = x @ x.T
    oof = grouped_oof(
        gram[np.ix_(train, train)], target[train], families[train], folds[train]
    )
    fit = purged_indices(families, train, val)
    return {
        "grouped_oof_1428": oof,
        "validation_304": ridge_scores(gram, target, fit, val),
    }


# ------------------------------------------------------------------ metrics


def point_estimates(target, score):
    """Copy of fit_tiling_values_mask_pools.point_estimates."""
    correct = (target >= 0) == (score >= 0)
    strong = np.abs(target) >= 0.30
    return {
        **{
            key.removeprefix("val_"): value
            for key, value in validation_metrics(target, score).items()
        },
        "wrong_signs": int((~correct).sum()),
        "strong_wrong_signs": int((~correct & strong).sum()),
        "strong_false_lows": int((~correct & strong & (target > 0)).sum()),
        "strong_false_highs": int((~correct & strong & (target < 0)).sum()),
    }


def arm_metrics(target, score):
    """Copy of run_e563_h1_residual90_ridge.arm_metrics."""
    high, low = target <= -STRONG, target >= STRONG
    return {
        **point_estimates(target, score),
        "strong_high_risk_eligible": int(high.sum()),
        "strong_high_risk_misses": int((high & (score >= 0)).sum()),
        "strong_low_risk_eligible": int(low.sum()),
        "strong_low_risk_flags": int((low & (score < 0)).sum()),
    }


def paired_contrast(target, candidate, baseline, draws):
    """Copy of run_e563_h1_residual90_ridge.paired_contrast."""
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
    """Copy of run_e563_h1_residual90_ridge.draw_digest."""
    h = hashlib.sha256()
    for draw in draws:
        h.update(np.asarray((len(draw),), dtype="<i8").tobytes())
        h.update(draw.astype("<i8").tobytes())
    return h.hexdigest()


def miss_transitions(target, candidate, baseline):
    """Copy of run_e586_h1_fold_ensemble.miss_transitions."""
    high = target <= -STRONG
    c_miss, b_miss = high & (candidate >= 0), high & (baseline >= 0)
    return {
        "strong_high_risk_misses_corrected": int((b_miss & ~c_miss).sum()),
        "strong_high_risk_misses_introduced": int((c_miss & ~b_miss).sum()),
        "sign_disagreements": int(((candidate >= 0) != (baseline >= 0)).sum()),
    }


def cohort_draws(target, families):
    return stratified_record_draws(target >= 0, families, DRAWS, SEED)


# ------------------------------------------------------------------ archives


def refuse_unpublished(arms: dict) -> None:
    """Copy of run_e563_h1_residual90_ridge.refuse_unpublished."""
    for arm, spec in arms.items():
        for scope in SPLIT_COUNTS:
            uri = spec["uris"].get(scope)
            match = ARCHIVE_URI.fullmatch(uri) if isinstance(uri, str) else None
            if (
                match is None
                or "<" in uri
                or any(part.lower() == "test" for part in uri.split("/"))
                or not (
                    match[1] == scope or match[1].endswith((f"_{scope}", f"-{scope}"))
                )
            ):
                raise ValueError(f"{arm} {scope} archive is unpublished or unexpected")


def open_archives(spec, roster):
    """Copy of run_e563_h1_residual90_ridge.open_archives."""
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
    """Copy of run_e563_h1_residual90_ridge.check_embedding_schema."""
    if any(schema.names.count(name) != 1 for name in ("x", "y", "embedding")):
        raise ValueError("Missing or ambiguous x, y or embedding field")
    embedding = schema.field("embedding").type
    if (
        not (
            pa.types.is_list(embedding)
            or pa.types.is_large_list(embedding)
            or pa.types.is_fixed_size_list(embedding)
        )
        or embedding.value_type != pa.float32()
        or (pa.types.is_fixed_size_list(embedding) and embedding.list_size != width)
    ):
        raise ValueError(f"Expected float32 embeddings with width {width}")


class CoordinateDigest:
    """Copy of run_e563_h1_residual90_ridge.CoordinateDigest."""

    def __init__(self):
        self._hash = hashlib.sha256()

    def update(self, slide, xy):
        ordered = xy[np.lexsort((xy[:, 1], xy[:, 0]))]
        self._hash.update(json.dumps([slide, len(xy)], separators=(",", ":")).encode())
        self._hash.update(ordered.astype("<i8", copy=False).tobytes())

    def hexdigest(self):
        return self._hash.hexdigest()


# ------------------------------------------------------------------ E563 custody


def load_e563(spec, mapping_sha256):
    """Copy of run_e586_h1_fold_ensemble.load_e563."""
    root = Path(spec["directory"])
    if file_digest(root / MANIFEST) != spec["manifest_sha256"]:
        raise ValueError("The E563 manifest differs from the pinned digest")
    manifest = json.loads((root / MANIFEST).read_bytes())
    if (
        manifest.get("experiment") != "E563"
        or manifest.get("roster_sha256") != ROSTER_SHA256
        or manifest.get("mapping_sha256") != mapping_sha256
        or manifest.get("head_sha256") != spec["head_sha256"]
    ):
        raise ValueError("The E563 manifest does not describe the pinned baseline")
    receipts = {MANIFEST: spec["manifest_sha256"]}
    for name in ARTIFACTS:
        expected = manifest.get("artifacts", {}).get(name)
        if not isinstance(expected, str) or file_digest(root / name) != expected:
            raise ValueError(f"E563 artifact digest mismatch: {name}")
        receipts[name] = expected
    with np.load(root / POOLED, allow_pickle=False) as data:
        pooled = {key: data[key] for key in ("slide_ids", "counts", "features")}
    keys = ("train_ids", "val_ids", *(f"{ARM}__{cohort}" for cohort in COHORTS))
    with np.load(root / PREDICTIONS, allow_pickle=False) as data:
        predictions = {key: data[key] for key in keys}
    aggregate = json.loads((root / AGGREGATE).read_bytes())
    return pooled, predictions, aggregate, receipts


def check_witnesses(aggregate, witnesses, head_sha256):
    """Copy of run_e586_h1_fold_ensemble.check_witnesses."""
    if (
        aggregate.get("experiment") != "E563"
        or aggregate.get("head_sha256") != head_sha256
    ):
        raise ValueError("The saved E563 aggregate is not the pinned baseline")
    for cohort in COHORTS:
        saved = aggregate["cohorts"][cohort]
        metrics = saved["arm_metrics"][ARM]
        expected = witnesses[cohort]
        if (
            metrics["auroc"] != expected["auroc"]
            or metrics["index_mae"] != expected["index_mae"]
            or saved["bootstrap_draw_sha256"] != expected["bootstrap_draw_sha256"]
        ):
            raise ValueError(
                f"The saved E563 aggregate differs from the {cohort} witness"
            )


def development(config):
    """Copy of run_e586_h1_fold_ensemble.development."""
    if (
        config["reference_roster"]["sha256"] != ROSTER_SHA256
        or config["data_mapping"]["sha256"] != MAPPING_SHA256
    ):
        raise ValueError("Expected the pinned development roster and mapping")
    roster = load_reference_roster(config)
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
    return ids, target, folds, families, train, val


def check_alignment(ids, train, val, pooled, predictions):
    """Copy of run_e586_h1_fold_ensemble.check_alignment."""
    features = pooled["features"]
    if (
        not np.array_equal(pooled["slide_ids"], ids)
        or not np.array_equal(predictions["train_ids"], ids[train])
        or not np.array_equal(predictions["val_ids"], ids[val])
    ):
        raise ValueError("E563 artifacts are not in the development roster order")
    if (
        features.shape != (len(ids), WIDTH)
        or not np.isfinite(features).all()
        or (pooled["counts"] <= 0).any()
    ):
        raise ValueError("Unexpected pooled H1 residual90 features")


def replay(features, target, families, folds, train, val, predictions, witnesses):
    """Copy of run_e586_h1_fold_ensemble.replay."""
    scores = score_cohorts(features, target, families, folds, train, val)
    result = {}
    for cohort, rows in zip(COHORTS, (train, val), strict=True):
        metrics = arm_metrics(target[rows], scores[cohort])
        expected = witnesses[cohort]
        metric_delta = max(
            abs(metrics["auroc"] - expected["auroc"]),
            abs(metrics["index_mae"] - expected["index_mae"]),
        )
        score_delta = float(
            np.max(np.abs(scores[cohort] - predictions[f"{ARM}__{cohort}"]))
        )
        if metric_delta > TOL or score_delta > TOL:
            raise ValueError(
                f"The E563 {cohort} replay failed: {metric_delta}, {score_delta}"
            )
        result[cohort] = {
            "expected_auroc_index_mae": [expected["auroc"], expected["index_mae"]],
            "metric_max_abs_difference": metric_delta,
            "score_max_abs_difference": score_delta,
        }
    return scores, result
