"""Fit the frozen E503 ridge recipe on the H-optimus-1 L1 CM5 residual90 dataset (E563).

Recipe, identical to E503: arithmetic mean of the raw tile vectors per slide,
fit-only centered-feature-energy normalization, ridge alpha 1, unpenalized
intercept, the original five family-excluded folds for the grouped training
out-of-fold scores, and the archived validation slides scored by a head fitted on
training minus the overlapping families.

Order of work:

1. Parity gate. The E503 recipe is replayed on the parent H-optimus-1 E90 pool and
   must reproduce the recorded grouped OOF and validation metrics to 1e-10.
2. The H-optimus-1 and Virchow2 residual90 train and validation bags are mean-pooled.
   Their per-slide tile counts and ordered coordinate digests must agree with each
   other, and no slide may have more residual90 tiles than its parent bag.
3. Four arms are scored on both cohorts, paired contrasts are bootstrapped, and the
   H-optimus-1 residual90 all-training head is frozen.

The test split is never opened: only train and validation archives are listed, and
URIs that name a test split or contain a ``<run_id>`` placeholder are refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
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
    digest,
    file_digest,
    load_membership,
    write_json,
)
from scripts.ml.fit_magnification_mask_screen import (
    auc_draws,
    stratified_record_draws,
)
from scripts.ml.fit_optimus_l1_benchmark import (
    cross_validation,
    dual_predictions,
    load_pool,
)
from scripts.ml.fit_tiling_values_mask_pools import point_estimates
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import Archive, coordinates
from scripts.ml.record_families import canonical_family
from scripts.ml.run_l1_mask_pool_ridge import check_file
from scripts.ml.run_l2_cm5_soft_sign import purged_indices


EXPERIMENT = "E563"
ALPHA = np.array([1.0], dtype=np.float64)
DRAWS = 2000
SEED = 20261205  # The E90 and E503 benchmark seed.
STRIDE = 224
BLOCK_ROWS = 512
POOL_WORKERS = 4
SPLIT_COUNTS = {"train": 1428, "val": 304}
WIDTHS = {"h_optimus_1": 1536, "virchow2": 2560}
STRONG = 0.30
TOL = 1e-10
ROSTER_SHA256 = "04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54"
COHORTS = ("grouped_oof_1428", "validation_304")
ARMS = ("h1_residual90", "virchow2_residual90")
PARENTS = {"h1_parent": "h_optimus_1", "virchow2_parent": "virchow2"}
# Recorded E503 witnesses (AUROC, index MAE) that the parent H1 replay must match.
REPLAY = {
    "grouped_oof_1428": (0.8579548472775564, 0.16015360937131612),
    "validation_304": (0.8514094601051123, 0.18558715074420337),
}
CONTRASTS = (
    # (candidate, baseline, role)
    ("h1_residual90", "h1_parent", "arm2_data_vs_E503_descriptive"),
    ("h1_residual90", "virchow2_residual90", "arm3_encoder_on_residual90"),
    ("virchow2_residual90", "virchow2_parent", "context_virchow2_data"),
    ("h1_parent", "virchow2_parent", "context_encoder_on_parent"),
)
ARCHIVE_URI = re.compile(
    r"mlflow-artifacts:/3/[a-f0-9]{32}/artifacts/(?:[a-zA-Z0-9_-]+/)*([a-zA-Z0-9_-]+)"
)


# ------------------------------------------------------------------ inputs


def refuse_unpublished(arms: dict) -> None:
    """Reject placeholder or test URIs before anything is listed."""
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
        if any(type(e["bytes"]) is not int or e["bytes"] <= 0 for e in inventory.values()):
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


def bag_mean(path, width):
    """Mean embedding (float64 accumulation) and tile coordinates of one bag."""
    total = np.zeros(width, dtype=np.float64)
    chunks = []
    with pq.ParquetFile(path) as source:
        check_embedding_schema(source.schema_arrow, width)
        for batch in source.iter_batches(
            batch_size=BLOCK_ROWS, columns=["x", "y", "embedding"], use_threads=False
        ):
            total += _matrix(batch["embedding"], width).sum(axis=0, dtype=np.float64)
            chunks.append(batch.select(["x", "y"]))
    if not chunks:
        raise ValueError("Empty embedding bag")
    xy = coordinates(pa.Table.from_batches(chunks), STRIDE, "residual90 bag")
    return xy, (total / len(xy)).astype(np.float32)


class CoordinateDigest:
    """Ordered coordinate-set digest in roster order (the E90 manifest convention)."""

    def __init__(self):
        self._hash = hashlib.sha256()

    def update(self, slide, xy):
        ordered = xy[np.lexsort((xy[:, 1], xy[:, 0]))]
        self._hash.update(json.dumps([slide, len(xy)], separators=(",", ":")).encode())
        self._hash.update(ordered.astype("<i8", copy=False).tobytes())

    def hexdigest(self):
        return self._hash.hexdigest()


def pool_arm(spec, order, roster, scratch):
    """Mean-pool one residual90 archive in roster order."""
    width = spec["width"]
    archives, receipts = open_archives(spec, roster)

    def one(slide):
        archive = archives[roster[slide]["split"]]
        info = archive.files[slide]
        with _staged_file(
            archive.uri, archive.directory, info["name"], info["bytes"], scratch
        ) as staged:
            return bag_mean(staged, width)

    means = np.empty((len(order), width), dtype=np.float32)
    counts = np.empty(len(order), dtype=np.int64)
    coordinates_hash = CoordinateDigest()
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for position, (slide, (xy, mean)) in enumerate(
            zip(order, pool.map(one, order), strict=True)
        ):
            means[position], counts[position] = mean, len(xy)
            coordinates_hash.update(slide, xy)
            if (position + 1) % 100 == 0 or position + 1 == len(order):
                print(f"Pooled {position + 1}/{len(order)} slides.", flush=True)
    if not np.isfinite(means).all():
        raise ValueError("Nonfinite pooled means")
    return means, counts, coordinates_hash.hexdigest(), receipts


def check_matched(counts, digests, parent_counts):
    """Both encoders must hold the same residual90 tiles, a subset of the parent."""
    h1, v2 = counts["h1_residual90"], counts["virchow2_residual90"]
    if not np.array_equal(h1, v2):
        raise ValueError("H1 and Virchow2 residual90 tile counts differ per slide")
    if digests["h1_residual90"] != digests["virchow2_residual90"]:
        raise ValueError("H1 and Virchow2 residual90 tile coordinates differ")
    if (h1 > parent_counts).any() or (h1 <= 0).any():
        raise ValueError("Residual90 counts must be positive and within the parent bag")
    return {
        "residual90_tiles": int(h1.sum()),
        "parent_tiles": int(parent_counts.sum()),
        "removed_fraction": float(1 - h1.sum() / parent_counts.sum()),
        "slides_with_removed_tiles": int((h1 < parent_counts).sum()),
    }


# ------------------------------------------------------------------ scoring


def ridge_scores(gram, target, fit, held):
    scores, *_ = dual_predictions(gram, target, fit, held, ALPHA)
    return scores[:, 0]


def grouped_oof(gram, target, families, folds):
    """Original five folds, each fitted without the families it assesses."""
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
    """Grouped OOF over the training rows and the family-purged validation refit."""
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


def affine_head(features, target, train):
    """All-training head as weights and intercept, checked against the dual scores."""
    x = features.astype(np.float64)
    gram = x @ x.T
    scores, coefficients, intercept, energy = dual_predictions(
        gram, target, train, train, ALPHA
    )
    center = x[train].mean(axis=0)
    weights = (x[train] - center).T @ coefficients[:, 0] / energy
    bias = float(intercept - center @ weights)
    delta = float(np.max(np.abs(x[train] @ weights + bias - scores[:, 0])))
    if delta > TOL:
        raise ValueError("Affine head does not reproduce the exact dual scores")
    return weights, bias, energy, delta


def verify_replay(cohort, target, score):
    auroc, mae = REPLAY[cohort]
    points = point_estimates(target, score)
    delta = max(abs(points["auroc"] - auroc), abs(points["index_mae"] - mae))
    if delta > TOL:
        raise ValueError(f"The H1 parent replay failed the E503 {cohort} witness: {delta}")
    return {"expected": [auroc, mae], "max_abs_difference": delta}


# ------------------------------------------------------------------ metrics


def arm_metrics(target, score):
    """AUROC, index MAE, wrong signs and the strong-case counts at the zero cutoff."""
    high, low = target <= -STRONG, target >= STRONG
    return {
        **point_estimates(target, score),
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


def report(cohort, target, families, scores):
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    return {
        "cohort": cohort,
        "slides": len(target),
        "families": len(set(families)),
        "bootstrap_draw_sha256": draw_digest(draws),
        "arm_metrics": {arm: arm_metrics(target, s) for arm, s in scores.items()},
        "contrasts": {
            f"{c}_minus_{b}": {
                "role": role,
                **paired_contrast(target, scores[c], scores[b], draws),
            }
            for c, b, role in CONTRASTS
        },
    }


# ------------------------------------------------------------------ run


def run(config, output, scratch, threads):
    if output.exists() or not output.parent.is_dir() or not scratch.is_dir():
        raise ValueError("Use a new output and an existing parent and scratch directory")
    if set(config["arms"]) != set(ARMS):
        raise ValueError("Expected exactly the H1 and Virchow2 residual90 arms")
    refuse_unpublished(config["arms"])
    started = perf_counter()
    roster = load_reference_roster(config)
    if roster is None or config["reference_roster"]["sha256"] != ROSTER_SHA256:
        raise ValueError("Supply the pinned development roster")
    mapping = load_membership(check_file(config["data_mapping"]), labels="dev")
    ids = np.array(sorted(roster))
    splits = np.array([roster[s]["split"] for s in ids])
    records = np.array([roster[s]["record_num"] for s in ids])
    folds = np.array([roster[s]["fold"] for s in ids])
    families = np.array([canonical_family(r) for r in records])
    if any(
        mapping[s].split != sp or mapping[s].record_num != r or mapping[s].target is None
        for s, sp, r in zip(ids, splits, records, strict=True)
    ):
        raise ValueError("Development mapping differs from the frozen roster")
    target = np.array([mapping[s].target for s in ids], dtype=np.float64)
    train, val = (np.flatnonzero(splits == name) for name in SPLIT_COUNTS)
    if (len(train), len(val)) != tuple(SPLIT_COUNTS.values()) or not np.isfinite(
        target
    ).all():
        raise ValueError("Unexpected development coverage")

    matrices, parent_counts = load_pool(
        config["e90_pool"], "cm5", roster, config["reference_roster"]["sha256"]
    )
    cohorts = {}
    with threadpool_limits(limits=threads, user_api="blas"):
        # Gate 1: replay E503 on the parent H1 pool before anything else is read.
        for name, encoder in PARENTS.items():
            cohorts[name] = score_cohorts(
                matrices[encoder], target, families, folds, train, val
            )
        context = {
            "grouped_oof_1428": (target[train], families[train]),
            "validation_304": (target[val], families[val]),
        }
        replay = {
            cohort: verify_replay(cohort, context[cohort][0], cohorts["h1_parent"][cohort])
            for cohort in COHORTS
        }
        print("The H1 parent replay matched the recorded E503 witnesses.", flush=True)

        pooled, counts, digests, receipts = {}, {}, {}, {}
        for arm in ARMS:
            pooled[arm], counts[arm], digests[arm], receipts[arm] = pool_arm(
                config["arms"][arm], [str(s) for s in ids], roster, scratch
            )
        matched = check_matched(counts, digests, parent_counts)
        for arm in ARMS:
            cohorts[arm] = score_cohorts(pooled[arm], target, families, folds, train, val)
        weights, bias, energy, head_delta = affine_head(
            pooled["h1_residual90"], target, train
        )

    results = {}
    for cohort in COHORTS:
        y, fam = context[cohort]
        results[cohort] = report(
            cohort, y, fam, {arm: cohorts[arm][cohort] for arm in (*PARENTS, *ARMS)}
        )
    aggregate = {
        "experiment": EXPERIMENT,
        "recipe": "mean pooling, fit-only centered-feature-energy normalization, ridge alpha 1",
        "baseline_arm": "h1_residual90",
        "paired_family_bootstrap_draws": DRAWS,
        "paired_family_bootstrap_seed": SEED,
        "archive_inputs": receipts,
        "test_inputs": [],
        "parent_replay": replay,
        "matched_tile_sets": matched,
        "head": {
            "embedding_width": int(weights.size),
            "deployment_fit_slides": len(train),
            "centered_feature_energy": energy,
            "affine_dual_max_abs_delta": head_delta,
        },
        "primary_cohort": "grouped_oof_1428",
        "cohorts": results,
        "elapsed_seconds": perf_counter() - started,
    }
    with TemporaryDirectory(prefix=".e563-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        np.savez(
            stage / "reference-head.npz",
            weights=weights,
            intercept=np.float64(bias),
        )
        for arm in ARMS:
            np.savez_compressed(
                stage / f"pooled-{arm}.private.npz",
                slide_ids=ids,
                counts=counts[arm],
                features=pooled[arm],
            )
        np.savez_compressed(
            stage / "predictions.private.npz",
            train_ids=ids[train],
            val_ids=ids[val],
            **{
                f"{arm}__{name}": scores
                for arm, per in cohorts.items()
                for name, scores in per.items()
            },
        )
        head_sha = file_digest(stage / "reference-head.npz")
        aggregate["head_sha256"] = head_sha
        write_json(stage / "aggregate.json", aggregate)
        write_json(
            stage / "manifest.json",
            {
                "experiment": EXPERIMENT,
                "head_sha256": head_sha,
                "roster_sha256": ROSTER_SHA256,
                "mapping_sha256": config["data_mapping"]["sha256"],
                "e90_pool_sha256": config["e90_pool"]["pool"]["sha256"],
                "artifacts": {p.name: file_digest(p) for p in sorted(stage.iterdir())},
            },
        )
        aggregate["manifest_sha256"] = file_digest(stage / "manifest.json")
        stage.rename(output)
    return aggregate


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
