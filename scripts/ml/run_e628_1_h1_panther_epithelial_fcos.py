"""Rerun E628 on corrected epithelium scores and add E619's uniform arm (E628-1).

E628 sorts each bag by (x, y) before it draws the prototype sample. E619 drew the
same seeded sample in archive row order, so E628's uniform C=16 arm is not E619's.
The E628 arms keep their order here, which leaves the epithelium score as their
only change. One extra uniform C=16 arm refits E619 on E619's own archive, must
replay its published metrics, and is compared with the E628-1 arms on the same
bootstrap draws.

Start it through scripts.ml.run_corrected_epithelium, which replaces the archived
epithelium column.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import _matrix
from scripts.ml import run_e628_h1_panther_epithelial_fcos as e628
from scripts.ml.e595_ridge_core import (
    POOL_WORKERS,
    WIDTH,
    arm_metrics,
    check_embedding_schema,
    cohort_draws,
    cross_validation,
    miss_transitions,
    open_archives,
    paired_contrast,
    purged_indices,
    refuse_unpublished,
    ridge_scores,
)
from scripts.ml.panther_core import (
    fit_prototype_models,
    load_dev_cohort,
    panther_blocks,
)


EXPERIMENT = "E628-1"
ARM = "panther_c16_uniform_archive_order"
COMPARED = (
    "panther_c16_uniform",
    "panther_c16_uniform_plus_fcos",
    "panther_c16_epithelial",
    "panther_c16_epithelial_plus_fcos",
    "panther_c16_epithelial_tuned",
    "panther_c16_epithelial_tuned_plus_fcos",
)
# E621 refitted this arm with E619's own functions and archive, and AUROC and MAE
# still moved by up to 8e-6, so a 1e-10 gate would fail. The two sampling orders
# differ by about 4e-4 or more on every metric.
E619_TOL = 1e-4


def e619_bags(spec, roster, scratch):
    """Read E619's Residual90 vectors in their archive row order."""
    refuse_unpublished({"e619": spec})
    archives, receipts = open_archives(spec, roster)
    if receipts != spec["inventory"]:
        raise ValueError("The E619 archive inventory changed")

    def bag(slide):
        archive = archives[roster[slide]["split"]]
        table = archive.table(slide, scratch, ["x", "y", "embedding"])
        check_embedding_schema(table.schema, WIDTH)
        return _matrix(table["embedding"].combine_chunks(), WIDTH)

    return bag


def e619_scores(bag, cohort, threads):
    """Fit and score E619's uniform C=16 arm, sampling rows in the order of ``bag``."""
    slides = [str(slide) for slide in cohort.ids]
    train, val = cohort.train_idx, cohort.val_idx
    partitions = [
        (fit, held)
        for _, fit, held in cross_validation(
            train, cohort.folds, cohort.families, cohort.target
        )
    ] + [(purged_indices(cohort.families, train, val), val)]

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        samples = list(pool.map(lambda s: e628.subsample_tiles(bag(s), s), slides))
    with threadpool_limits(limits=threads, user_api="blas"):
        models = [
            fit_prototype_models(
                np.concatenate([samples[i] for i in fit]), (e628.PROTO_C,)
            )[e628.PROTO_C]
            for fit, _ in partitions
        ]

    def encode(slide):
        matrix = bag(slide)
        mean = matrix.mean(axis=0, dtype=np.float64).astype(np.float32)
        blocks = [panther_blocks(matrix, model) for model in models]
        return [np.concatenate([mean, block["pi"], block["shift"]]) for block in blocks]

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        encoded = list(pool.map(encode, slides))
    scores = np.full(len(slides), np.nan)
    with threadpool_limits(limits=threads, user_api="blas"):
        for part, (fit, held) in enumerate(partitions):
            x = np.stack([row[part] for row in encoded]).astype(np.float64)
            scores[held] = ridge_scores(x @ x.T, cohort.target, fit, held)
    return {"grouped_oof_1428": scores[train], "validation_304": scores[val]}


def check_e619_replay(scores, cohort, witness):
    """Require E619's published metrics within the refit tolerance."""
    targets = {
        "grouped_oof_1428": cohort.target[cohort.train_idx],
        "validation_304": cohort.target[cohort.val_idx],
    }
    differences = {}
    for name, target in targets.items():
        metrics = arm_metrics(target, scores[name])
        differences[name] = {
            metric: abs(metrics[metric] - expected)
            for metric, expected in witness[name].items()
        }
    # Printed before the check, because the Job hides error messages.
    print(json.dumps({"e619_replay_abs_diff": differences}), flush=True)
    for name, difference in differences.items():
        if not all(delta <= E619_TOL for delta in difference.values()):
            raise ValueError(f"{name} failed E619 replay: {difference}")
    return differences


def with_e619_arm(summarize, e619):
    """Add the E619 arm and its paired contrasts to E628's cohort summary."""

    def summary(cohort, target, families, scores, *args):
        scores = scores | {ARM: e619[cohort]}
        result = summarize(cohort, target, families, scores, *args)
        draws = cohort_draws(target, families)
        for arm in COMPARED:
            result["contrasts"][f"{arm}_minus_{ARM}"] = paired_contrast(
                target, scores[arm], scores[ARM], draws
            ) | miss_transitions(target, scores[arm], scores[ARM])
        return result

    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    os.umask(0o077)
    config = json.loads(args.config.read_bytes())

    # The E619 arm runs first, so a failed replay stops the Job before the E628 arms.
    cohort = load_dev_cohort(config)
    bag = e619_bags(config["e619"]["archive"], cohort.roster, args.scratch)
    e619 = e619_scores(bag, cohort, args.threads)
    replay = check_e619_replay(e619, cohort, config["e619"]["witness"])

    e628.EXPERIMENT = EXPERIMENT
    e628.summarize_cohort = with_e619_arm(e628.summarize_cohort, e619)
    result = e628.run(config, args.scratch, args.threads)
    result |= {
        "rerun_of": "E628",
        "epithelium_score": config["epithelium_scores"]["column"],
        "epithelial_parent": "E565-1",
        "e619_archive_inputs": config["e619"]["archive"]["inventory"],
        "e619_replay_abs_diff": replay,
    }
    print(json.dumps(result, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
