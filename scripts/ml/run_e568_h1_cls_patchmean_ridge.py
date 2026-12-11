"""Compare the H-optimus-1 CLS+patch-mean readout with the E563 CLS baseline (E568).

The E563 recipe is unchanged: slide mean pooling, fit-only centered-feature-energy
normalization, ridge alpha 1, an unpenalized intercept, the original five
family-excluded folds and the archived validation slides scored by a head fitted
on training minus the overlapping families. Only the tile readout changes.

Order of work:

1. Custody and replay. The E563 manifest and artifacts must match their pinned
   digests, and E563 grouped OOF and validation scores are refitted from the saved
   pooled CLS means. AUROC, index MAE and every saved prediction must match to 1e-10.
2. New embeddings. The four E568 shard runs must each publish a shard manifest with
   the pinned workflow, encoder revision, readout, selection and roster, and must
   together cover every development slide exactly once. Each file must match its
   manifest digest and hold 3,072 float32 values per tile. Per-slide tile counts must
   equal the E563 pooled counts and the per-split coordinate digests must equal the
   E562 residual90 witness.
3. Parity. The CLS half (values 0-1,535) of each new slide mean must be within a
   relative L2 error of 1e-3 of the saved E563 slide mean, and the CLS-only ridge
   refitted from the new run must reproduce every saved E563 prediction within 5e-3.
   Nothing new is scored before both gates pass.
4. Arms. Primary: CLS+patch mean (3,072) at alpha 1 against E563 on grouped OOF.
   Secondary: both readouts choose alpha from {1, 10, 100} by inner family-grouped
   AUROC inside each outer fit partition. Diagnostic: patch mean alone (1,536) at
   alpha 1. Descriptive: the reused validation cohort.

Paired contrasts use the E563 sign-stratified family bootstrap draws (2,000, seed
20261205), checked against the recorded draw digests. The test split is never
opened. The aggregate holds no slide identifiers.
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
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import (
    _local_dir,
    _matrix,
    _staged_file,
    file_digest,
    write_json,
)
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.fit_optimus_l1_benchmark import cross_validation, dual_predictions
from scripts.ml.pool_magnification_masks import Archive, coordinates
from scripts.ml.run_e563_h1_residual90_ridge import (
    COHORTS,
    DRAWS,
    POOL_WORKERS,
    ROSTER_SHA256,
    SEED,
    SPLIT_COUNTS,
    STRIDE,
    arm_metrics,
    check_embedding_schema,
    draw_digest,
    paired_contrast,
    score_cohorts,
)
from scripts.ml.run_e586_h1_fold_ensemble import (
    ARM as E563_ARM,
)
from scripts.ml.run_e586_h1_fold_ensemble import (
    agreement,
    check_alignment,
    check_witnesses,
    development,
    load_e563,
    miss_transitions,
    replay,
)


EXPERIMENT = "E568"
# Embedding identity, repeated here to keep the Job payload under its size cap.
# tests/test_e568_h1_cls_patchmean.py checks they equal the embedding worker's values.
WORKFLOW = "e568-l1-cm5-residual90-h1-cls-patchmean"
REVISION = "73eae5560d9850d978f7289a1585a91a90dd7cf1"
READOUT = "concat(norm(tokens)[:, 0], norm(tokens)[:, 5:261].mean(1))"
SELECTION_DIGEST = "aa2737f2baa1a0377d6fd77a8c368a94ade287b5bbe14ddf3e40663500c5224d"
PARITY_REL_TOL = 1e-3
HALF = 1536
WIDTH = 2 * HALF
SCORE_TOL = 5e-3
ALPHA = np.array([1.0])
NESTED_ALPHAS = np.array([1.0, 10.0, 100.0])
MIN_DELTA_AUROC = 0.005
THREADS = 4
SHARD_URI = re.compile(r"mlflow-artifacts:/3/[a-f0-9]{32}/artifacts")
BASELINE = "e563"
CLS_NEW = "cls_new_run"
CLS_PATCHMEAN = "cls_patchmean"
PATCHMEAN = "patchmean"
NESTED_BASELINE = "e563_nested_alpha"
NESTED_CANDIDATE = "cls_patchmean_nested_alpha"
VIEWS = {
    CLS_NEW: slice(0, HALF),
    CLS_PATCHMEAN: slice(0, WIDTH),
    PATCHMEAN: slice(HALF, WIDTH),
}
CONTRASTS = {
    COHORTS[0]: (
        (CLS_PATCHMEAN, BASELINE, "primary"),
        (NESTED_CANDIDATE, NESTED_BASELINE, "secondary_nested_alpha"),
        (PATCHMEAN, BASELINE, "diagnostic_patch_mean_only"),
        (CLS_NEW, BASELINE, "control_cls_parity"),
    ),
    COHORTS[1]: (
        (CLS_PATCHMEAN, BASELINE, "descriptive_validation"),
        (PATCHMEAN, BASELINE, "descriptive_patch_mean_only"),
        (CLS_NEW, BASELINE, "control_cls_parity"),
    ),
}


# ------------------------------------------------------------------ embeddings


def refuse_unpublished(shards: dict) -> None:
    if not shards or any(
        not isinstance(uri, str) or SHARD_URI.fullmatch(uri) is None
        for uri in shards.values()
    ):
        raise ValueError("E568 embedding shard runs are unpublished or unexpected")


def check_manifest(manifest: dict, shard: str, shards: int) -> None:
    tags = manifest["tags"]
    if (
        tags["workflow"] != WORKFLOW
        or tags["encoder_revision"] != REVISION
        or tags["readout"] != READOUT
        or tags["feature_dim"] != str(WIDTH)
        or tags["selection_digest"] != SELECTION_DIGEST
        or tags["roster_sha256"] != ROSTER_SHA256
        or (tags["shard"], tags["shards"]) != (shard, str(shards))
    ):
        raise ValueError("An E568 shard manifest has an unexpected identity")
    gate = [row["cls_parity"] for row in manifest["slides"] if "cls_parity" in row]
    if not gate or any(p["max_relative_l2"] > PARITY_REL_TOL for p in gate):
        raise ValueError("An E568 shard lacks a passed tile-level CLS parity gate")


def bag_mean(path: Path, rows: int):
    table = pq.read_table(path, columns=["x", "y", "embedding"])
    check_embedding_schema(table.schema, WIDTH)
    xy = coordinates(table, STRIDE, "E568 bag")
    if len(xy) != rows or not rows:
        raise ValueError("An E568 bag tile count differs from its shard manifest")
    vectors = _matrix(table["embedding"].combine_chunks(), WIDTH)
    if not np.isfinite(vectors).all():
        raise ValueError("Nonfinite E568 tile features")
    mean = vectors.sum(axis=0, dtype=np.float64) / rows
    return xy[np.lexsort((xy[:, 1], xy[:, 0]))], mean.astype(np.float32)


def load_embeddings(shards: dict, ids, roster: dict, scratch: Path):
    """Slide means in roster order from the finished, verified shard runs."""
    owners, receipts = {}, {}
    for shard, base in sorted(shards.items(), key=lambda item: int(item[0])):
        meta = f"{base}/metadata"
        with _staged_file(
            meta, _local_dir(meta), "shard_manifest.json", None, scratch
        ) as path:
            manifest = json.loads(path.read_bytes())
            manifest_sha = file_digest(path)
        check_manifest(manifest, shard, len(shards))
        archive = Archive.open(f"{base}/embeddings")
        rows = {row["slide_id"]: row for row in manifest["slides"]}
        if set(archive.files) != set(rows) or any(
            archive.files[s]["bytes"] != rows[s]["bytes"] for s in rows
        ):
            raise ValueError("An E568 shard listing differs from its manifest")
        for slide, row in rows.items():
            if (
                slide in owners
                or slide not in roster
                or row["split"] != roster[slide]["split"]
            ):
                raise ValueError(
                    "E568 shard slides overlap or leave the development roster"
                )
            owners[slide] = (archive, row)
        parity = [row["cls_parity"] for row in rows.values() if "cls_parity" in row]
        receipts[shard] = {
            "slides": len(rows),
            "tiles": sum(row["tiles"] for row in rows.values()),
            "bytes": sum(row["bytes"] for row in rows.values()),
            "shard_manifest_sha256": manifest_sha,
            "tile_cls_parity_max_relative_l2": max(
                p["max_relative_l2"] for p in parity
            ),
            "tile_cls_parity_tiles": sum(p["tiles"] for p in parity),
        }
    if set(owners) != set(roster):
        raise ValueError("The E568 shards do not cover the development roster")

    def one(slide):
        archive, row = owners[slide]
        info = archive.files[slide]
        with _staged_file(
            archive.uri, archive.directory, info["name"], info["bytes"], scratch
        ) as path:
            if file_digest(path) != row["sha256"]:
                raise ValueError("An E568 bag differs from its shard manifest")
            return bag_mean(path, row["tiles"])

    means = np.empty((len(ids), WIDTH), dtype=np.float32)
    counts = np.empty(len(ids), dtype=np.int64)
    xy = {}
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for position, (slide, (coords, mean)) in enumerate(
            zip(ids, pool.map(one, ids), strict=True)
        ):
            means[position], counts[position], xy[slide] = mean, len(coords), coords
            if (position + 1) % 100 == 0 or position + 1 == len(ids):
                print(f"Pooled {position + 1}/{len(ids)} slides.", flush=True)
    return means, counts, xy, receipts


def coordinate_digests(ids, splits, xy_by_slide) -> dict:
    """The E565/E566 per-split residual90 coordinate witness (xy sorted by x, y)."""
    result = {}
    for split in SPLIT_COUNTS:
        h, tiles = hashlib.sha256(), 0
        for slide, s in zip(ids, splits, strict=True):
            if s != split:
                continue
            xy = xy_by_slide[slide]
            h.update(np.asarray((len(xy),), dtype="<i8").tobytes())
            h.update(xy.astype("<i8", copy=False).tobytes())
            tiles += len(xy)
        result[split] = {"tiles": tiles, "sha256": h.hexdigest()}
    return result


def feature_parity(new_cls: np.ndarray, stored: np.ndarray) -> dict:
    a, b = new_cls.astype(np.float64), stored.astype(np.float64)
    relative = np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)
    result = {
        "slides": len(a),
        "max_relative_l2": float(relative.max()),
        "mean_relative_l2": float(relative.mean()),
        "max_abs_difference": float(np.abs(a - b).max()),
        "tolerance": PARITY_REL_TOL,
    }
    if not np.isfinite(relative).all() or result["max_relative_l2"] > PARITY_REL_TOL:
        raise ValueError(f"The new CLS slide means differ from E563: {result}")
    return result


def score_parity(scores: dict, saved: dict, target, rows) -> dict:
    result = {}
    for cohort, index in zip(COHORTS, rows, strict=True):
        delta = float(np.max(np.abs(scores[cohort] - saved[f"{E563_ARM}__{cohort}"])))
        new = arm_metrics(target[index], scores[cohort])
        old = arm_metrics(target[index], saved[f"{E563_ARM}__{cohort}"])
        result[cohort] = {
            "score_max_abs_difference": delta,
            "auroc_difference": new["auroc"] - old["auroc"],
            "index_mae_difference": new["index_mae"] - old["index_mae"],
            "tolerance": SCORE_TOL,
        }
        if not delta <= SCORE_TOL:
            raise ValueError(
                f"The new CLS-only ridge differs from E563: {result[cohort]}"
            )
    return result


# ------------------------------------------------------------------ scoring


def nested_alpha_oof(features, target, families, folds, train):
    """Outer original folds; alpha from {1, 10, 100} by inner family-grouped AUROC."""
    x = features.astype(np.float64)
    gram = x @ x.T
    scores = np.full(len(target), np.nan)
    ledger = []
    for fold, fit, held in cross_validation(train, folds, families, target):
        inner = np.full((len(target), len(NESTED_ALPHAS)), np.nan)
        for _, inner_fit, inner_held in cross_validation(fit, folds, families, target):
            inner[inner_held], *_ = dual_predictions(
                gram, target, inner_fit, inner_held, NESTED_ALPHAS
            )
        if not np.isfinite(inner[fit]).all():
            raise ValueError("Inner OOF scoring omitted outer-fit rows")
        aucs = np.array(
            [
                arm_metrics(target[fit], inner[fit, i])["auroc"]
                for i in range(len(NESTED_ALPHAS))
            ]
        )
        chosen = int(
            np.flatnonzero(aucs >= aucs.max() - 1e-12)[-1]
        )  # ties: larger alpha
        outer, *_ = dual_predictions(gram, target, fit, held, NESTED_ALPHAS)
        scores[held] = outer[:, chosen]
        ledger.append(
            {
                "fold": fold,
                "fit_slides": len(fit),
                "chosen_alpha": float(NESTED_ALPHAS[chosen]),
                "inner_auroc": {
                    f"{a:g}": float(v) for a, v in zip(NESTED_ALPHAS, aucs, strict=True)
                },
            }
        )
    if not np.isfinite(scores[train]).all():
        raise ValueError("Nested-alpha OOF scoring omitted training rows")
    return scores[train], ledger


def decision(contrast: dict) -> dict:
    gain = (
        contrast["delta_auroc"] >= MIN_DELTA_AUROC and contrast["delta_auroc_ci"][0] > 0
    )
    mae_not_worse = contrast["delta_index_mae_ci"][1] <= 0
    flag = contrast["delta_strong_high_risk_misses"] > 0
    return {
        "min_delta_auroc": MIN_DELTA_AUROC,
        "auroc_gain_with_ci_above_zero": bool(gain),
        "index_mae_upper_bound_not_above_zero": bool(mae_not_worse),
        "strong_high_risk_net_increase_flag": bool(flag),
        "go": bool(gain and mae_not_worse),
    }


def report(cohort, target, families, scores, expected_draws):
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    if draw_digest(draws) != expected_draws:
        raise ValueError(f"The {cohort} bootstrap draws differ from E563")
    contrasts = {}
    for candidate, baseline, role in CONTRASTS[cohort]:
        contrasts[f"{candidate}_minus_{baseline}"] = (
            {"role": role}
            | paired_contrast(target, scores[candidate], scores[baseline], draws)
            | miss_transitions(target, scores[candidate], scores[baseline])
            | {"score_agreement": agreement(scores[candidate], scores[baseline])}
        )
    return {
        "cohort": cohort,
        "slides": len(target),
        "families": len(set(families)),
        "bootstrap_draw_sha256": expected_draws,
        "arm_metrics": {arm: arm_metrics(target, s) for arm, s in scores.items()},
        "contrasts": contrasts,
    }


# ------------------------------------------------------------------ run


def run(config, output: Path, scratch: Path):
    if output.exists() or not output.parent.is_dir() or not scratch.is_dir():
        raise ValueError(
            "Use a new output and an existing parent and scratch directory"
        )
    refuse_unpublished(config["embeddings"]["shards"])
    started = perf_counter()
    ids, target, folds, families, train, val = development(config)
    pooled, predictions, saved, receipts = load_e563(
        config["e563"], config["data_mapping"]["sha256"]
    )
    witnesses = config["witnesses"]
    check_witnesses(saved, witnesses, config["e563"]["head_sha256"])
    check_alignment(ids, train, val, pooled, predictions)
    with threadpool_limits(limits=THREADS, user_api="blas"):
        baseline, replayed = replay(
            pooled["features"],
            target,
            families,
            folds,
            train,
            val,
            predictions,
            witnesses,
        )
        print("The E563 replay matched the recorded witnesses.", flush=True)

        slides = [str(s) for s in ids]
        splits = np.full(len(ids), "train", dtype=object)
        splits[val] = "val"
        roster = {s: {"split": sp} for s, sp in zip(slides, splits, strict=True)}
        means, counts, xy, shard_receipts = load_embeddings(
            config["embeddings"]["shards"], slides, roster, scratch
        )
        if not np.array_equal(counts, pooled["counts"]):
            raise ValueError("E568 per-slide tile counts differ from E563")
        witness = coordinate_digests(slides, splits, xy)
        if witness != config["coordinates"]:
            raise ValueError("E568 coordinates differ from the residual90 witness")
        parity = {"slide_means": feature_parity(means[:, :HALF], pooled["features"])}

        cohorts = {cohort: {BASELINE: baseline[cohort]} for cohort in COHORTS}
        for arm, view in VIEWS.items():
            for cohort, scores in score_cohorts(
                means[:, view], target, families, folds, train, val
            ).items():
                cohorts[cohort][arm] = scores
        parity["ridge_scores"] = score_parity(
            {c: cohorts[c][CLS_NEW] for c in COHORTS}, predictions, target, (train, val)
        )
        print("The E568 CLS half reproduced E563 within tolerance.", flush=True)
        ledgers = {}
        for arm, matrix in (
            (NESTED_BASELINE, pooled["features"]),
            (NESTED_CANDIDATE, means),
        ):
            cohorts[COHORTS[0]][arm], ledgers[arm] = nested_alpha_oof(
                matrix, target, families, folds, train
            )

    results = {}
    for cohort, rows in zip(COHORTS, (train, val), strict=True):
        results[cohort] = report(
            cohort,
            target[rows],
            families[rows],
            cohorts[cohort],
            witnesses[cohort]["bootstrap_draw_sha256"],
        )
    primary = results[COHORTS[0]]
    primary["decision"] = decision(
        primary["contrasts"][f"{CLS_PATCHMEAN}_minus_{BASELINE}"]
    )
    primary["nested_alpha_per_outer_fold"] = ledgers
    aggregate = {
        "experiment": EXPERIMENT,
        "recipe": "mean pooling, fit-only centered-feature-energy normalization, ridge alpha 1",
        "baseline": "E563 h1_residual90 (CLS, 1,536 values)",
        "candidate": "H-optimus-1 CLS + mean of 256 patch tokens (3,072 values)",
        "readout": READOUT,
        "encoder_revision": REVISION,
        "paired_family_bootstrap_draws": DRAWS,
        "paired_family_bootstrap_seed": SEED,
        "e563_inputs": receipts,
        "embedding_shards": shard_receipts,
        "test_inputs": [],
        "e563_replay": replayed,
        "residual90_coordinates": witness,
        "cls_parity": parity,
        "primary_cohort": COHORTS[0],
        "cohorts": results,
        "elapsed_seconds": perf_counter() - started,
    }
    with TemporaryDirectory(prefix=".e568-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        np.savez_compressed(
            stage / f"pooled-{CLS_PATCHMEAN}.private.npz",
            slide_ids=ids,
            counts=counts,
            features=means,
        )
        np.savez_compressed(
            stage / "predictions.private.npz",
            train_ids=ids[train],
            val_ids=ids[val],
            **{
                f"{arm}__{cohort}": scores
                for cohort, per in cohorts.items()
                for arm, scores in per.items()
            },
        )
        write_json(stage / "aggregate.json", aggregate)
        write_json(
            stage / "manifest.json",
            {
                "experiment": EXPERIMENT,
                "roster_sha256": ROSTER_SHA256,
                "mapping_sha256": config["data_mapping"]["sha256"],
                "embedding_card_sha256": config["embeddings"]["card_sha256"],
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
    args = parser.parse_args()
    os.umask(0o077)
    aggregate = run(json.loads(args.config.read_bytes()), args.output, args.scratch)
    print(json.dumps(aggregate, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
