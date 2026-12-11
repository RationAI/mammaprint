"""Evaluate the Prov-GigaPath tile-mean ridge against the E563 H-optimus-1 baseline (E573 / I06).

Reuses the exact E563 recipe (slide mean pooling, fit-only centered-feature-energy
normalization, ridge alpha 1 with unpenalized intercept, original five
family-excluded folds, archived validation scored without overlapping families)
on the native Prov-GigaPath ViT-g/14 embeddings published by the four E573
embedding shards.

Order of work:
1. Custody & E563 replay: verify E563 manifest/artifacts and replay E563
   grouped OOF and validation scores to 1e-10.
2. Shard verification & pooling: check all 4 E573 shard manifests, file SHA-256s,
   1,536-dim float32 schemas, per-slide residual90 tile counts against E563, and
   per-split coordinate digests against the E562 residual90 witness.
3. Arms & paired contrasts (2,000 sign-stratified family bootstrap draws, seed
   20261205): primary Prov-GigaPath slide mean (1,536) at alpha 1 vs E563 on
   grouped OOF (1,428 slides) and descriptive validation (304 slides), plus
   secondary nested-alpha {1, 10, 100} and H1+GigaPath concatenation diagnostics.
4. Persist private pooled means (`pooled-prov_gigapath.private.npz`),
   predictions, aggregate JSON, and SHA-256 manifest so E579/E608/E626 can
   anchor within-GigaPath contrasts cleanly.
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
    agreement,
    check_alignment,
    check_witnesses,
    development,
    load_e563,
    miss_transitions,
    replay,
)


EXPERIMENT = "E573"
WORKFLOW = "e573-l1-cm5-residual90-prov-gigapath-tiles"
REVISION = "64f9e26c15019f2d4f6d9113c6822f88bb16b01b"
READOUT = "timm_pooled_1536_direct_224_imagenet_fp32"
SELECTION_DIGEST = "aa2737f2baa1a0377d6fd77a8c368a94ade287b5bbe14ddf3e40663500c5224d"
WIDTH = 1536
NESTED_ALPHAS = np.array([1.0, 10.0, 100.0])
MIN_DELTA_AUROC = 0.005
THREADS = 4
SHARD_URI = re.compile(r"mlflow-artifacts:/3/[a-f0-9]{32}/artifacts")

BASELINE = "e563"
CANDIDATE = "prov_gigapath_mean"
CONCAT = "h1_plus_prov_gigapath_mean"
NESTED_BASELINE = "e563_nested_alpha"
NESTED_CANDIDATE = "prov_gigapath_nested_alpha"

CONTRASTS = {
    COHORTS[0]: (
        (CANDIDATE, BASELINE, "primary"),
        (NESTED_CANDIDATE, NESTED_BASELINE, "secondary_nested_alpha"),
        (CONCAT, BASELINE, "diagnostic_concat_with_h1"),
    ),
    COHORTS[1]: (
        (CANDIDATE, BASELINE, "descriptive_validation"),
        (CONCAT, BASELINE, "descriptive_concat_with_h1"),
    ),
}


def refuse_unpublished(shards: dict) -> None:
    if not shards or any(
        not isinstance(uri, str) or SHARD_URI.fullmatch(uri) is None
        for uri in shards.values()
    ):
        raise ValueError("E573 Prov-GigaPath shard runs are unpublished or unexpected")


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
        raise ValueError("An E573 shard manifest has an unexpected identity")
    gate = [row["coord_parity"] for row in manifest["slides"] if "coord_parity" in row]
    if not gate or not all(p.get("coordinates_match") for p in gate):
        raise ValueError("An E573 shard lacks a passed coordinate parity gate")


def bag_mean(path: Path, rows: int):
    table = pq.read_table(path, columns=["x", "y", "embedding"])
    check_embedding_schema(table.schema, WIDTH)
    xy = coordinates(table, STRIDE, "E573 bag")
    if len(xy) != rows or not rows:
        raise ValueError("An E573 bag tile count differs from its shard manifest")
    vectors = _matrix(table["embedding"].combine_chunks(), WIDTH)
    if not np.isfinite(vectors).all():
        raise ValueError("Nonfinite E573 tile features")
    mean = vectors.sum(axis=0, dtype=np.float64) / rows
    return xy[np.lexsort((xy[:, 1], xy[:, 0]))], mean.astype(np.float32)


def load_embeddings(shards: dict, ids, roster: dict, scratch: Path):
    """Pool 1,536-dim Prov-GigaPath slide means in roster order from verified shards."""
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
            raise ValueError("An E573 shard listing differs from its manifest")
        for slide, row in rows.items():
            if (
                slide in owners
                or slide not in roster
                or row["split"] != roster[slide]["split"]
            ):
                raise ValueError(
                    "E573 shard slides overlap or leave the development roster"
                )
            owners[slide] = (archive, row)
        receipts[shard] = {
            "slides": len(rows),
            "tiles": sum(row["tiles"] for row in rows.values()),
            "bytes": sum(row["bytes"] for row in rows.values()),
            "shard_manifest_sha256": manifest_sha,
        }
    if set(owners) != set(roster):
        raise ValueError("The E573 shards do not cover the development roster")

    def one(slide):
        archive, row = owners[slide]
        info = archive.files[slide]
        with _staged_file(
            archive.uri, archive.directory, info["name"], info["bytes"], scratch
        ) as path:
            if file_digest(path) != row["sha256"]:
                raise ValueError("An E573 bag differs from its shard manifest")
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


def nested_alpha_oof(features, target, families, folds, train):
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
        chosen = int(np.flatnonzero(aucs >= aucs.max() - 1e-12)[-1])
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
    parity = contrast["delta_auroc_ci"][0] <= 0 <= contrast["delta_auroc_ci"][1] and mae_not_worse
    flag = contrast["delta_strong_high_risk_misses"] > 0
    return {
        "min_delta_auroc": MIN_DELTA_AUROC,
        "auroc_gain_with_ci_above_zero": bool(gain),
        "index_mae_upper_bound_not_above_zero": bool(mae_not_worse),
        "strong_high_risk_net_increase_flag": bool(flag),
        "parity_for_slide_encoder_reuse": bool(parity or gain),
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
            raise ValueError("E573 per-slide tile counts differ from E563")
        witness = coordinate_digests(slides, splits, xy)
        if witness != config["coordinates"]:
            raise ValueError("E573 coordinates differ from the residual90 witness")

        cohorts = {cohort: {BASELINE: baseline[cohort]} for cohort in COHORTS}
        concat = np.concatenate([pooled["features"], means], axis=1)
        for arm, matrix in ((CANDIDATE, means), (CONCAT, concat)):
            for cohort, scores in score_cohorts(
                matrix, target, families, folds, train, val
            ).items():
                cohorts[cohort][arm] = scores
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
        primary["contrasts"][f"{CANDIDATE}_minus_{BASELINE}"]
    )
    primary["nested_alpha_per_outer_fold"] = ledgers
    aggregate = {
        "experiment": EXPERIMENT,
        "recipe": "mean pooling, fit-only centered-feature-energy normalization, ridge alpha 1",
        "baseline": "E563 h1_residual90 (H-optimus-1 CLS, 1,536 values)",
        "candidate": "Prov-GigaPath ViT-g/14 tile mean (1,536 values, direct 224 px crops)",
        "readout": READOUT,
        "encoder_revision": REVISION,
        "paired_family_bootstrap_draws": DRAWS,
        "paired_family_bootstrap_seed": SEED,
        "e563_inputs": receipts,
        "embedding_shards": shard_receipts,
        "test_inputs": [],
        "e563_replay": replayed,
        "residual90_coordinates": witness,
        "primary_cohort": COHORTS[0],
        "cohorts": results,
        "elapsed_seconds": perf_counter() - started,
    }
    with TemporaryDirectory(prefix=".e573-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        np.savez_compressed(
            stage / f"pooled-{CANDIDATE}.private.npz",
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
