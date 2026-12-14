"""Compare matched single-encoder PCA controls with the E638 PCA stack."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import load_membership, write_json
from scripts.ml.e595_ridge_core import cross_validation, point_estimates, purged_indices
from scripts.ml.encoder_stacking_core import (
    draws_digest,
    fit_kernel_ridge,
    fit_pca_concat_ridge,
    gram_matrix,
    paired_contrast,
    transport_cohort_partitions,
)
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e638_published_encoder_stacking import (
    ALPHA,
    DRAWS,
    ROSTER_SHA256,
    SEED,
    SPLIT_COUNTS,
    load_e563_pooled,
    verify_replay,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file


EXPERIMENT = "E656"
TIFF = "mrxs_fit_tiff_230"
OOF = "grouped_oof_1428"
VALIDATION = "validation_304"
H1 = "h1_residual90"
V2 = "virchow2_residual90"
FULL_STACK = "h1_v2_full_rank_equal_concat"
EQUAL = (0.5, 0.5)
RANKS = (256, 512)
STACK_256 = "h1_v2_pca256_equal_concat"
PRIMARY = ((STACK_256, "h1_pca256_only"), (STACK_256, "v2_pca256_only"))


def fit_arms(matrices, grams, target, fit, held):
    h1, v2 = matrices
    gram_h1, gram_v2 = grams
    predictions = {
        H1: fit_kernel_ridge((gram_h1,), (1.0,), target, fit, held, ALPHA),
        V2: fit_kernel_ridge((gram_v2,), (1.0,), target, fit, held, ALPHA),
        FULL_STACK: fit_kernel_ridge(grams, EQUAL, target, fit, held, ALPHA),
    }
    for rank in RANKS:
        predictions[f"h1_pca{rank}_only"] = fit_pca_concat_ridge(
            (h1,), rank, (1.0,), target, fit, held, ALPHA
        )
        predictions[f"v2_pca{rank}_only"] = fit_pca_concat_ridge(
            (v2,), rank, (1.0,), target, fit, held, ALPHA
        )
        predictions[f"h1_v2_pca{rank}_equal_concat"] = fit_pca_concat_ridge(
            matrices, rank, EQUAL, target, fit, held, ALPHA
        )
    return predictions


def score_cohorts(matrices, target, folds, families, train, val, tiff_fit, tiff_held):
    grams = tuple(gram_matrix(matrix) for matrix in matrices)
    oof = {}
    for _, fit, held in cross_validation(train, folds, families, target):
        for arm, scores in fit_arms(matrices, grams, target, fit, held).items():
            oof.setdefault(arm, np.full(len(target), np.nan))[held] = scores
    return {
        OOF: {arm: scores[train] for arm, scores in oof.items()},
        VALIDATION: fit_arms(
            matrices, grams, target, purged_indices(families, train, val), val
        ),
        TIFF: fit_arms(matrices, grams, target, tiff_fit, tiff_held),
    }


def evaluate(cohort, target, families, predictions, witness):
    metrics = {
        arm: point_estimates(target, scores) for arm, scores in predictions.items()
    }
    if len(target) != witness["slides"] or len(set(families)) != witness["families"]:
        raise ValueError(f"{cohort} assessment population differs from E638")
    replays = {
        arm: verify_replay(arm, cohort, target, predictions[arm], expected)
        for arm, expected in witness["arm_metrics"].items()
    }
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    draw_sha = draws_digest(draws)
    if draw_sha != witness["bootstrap_draw_sha256"]:
        raise ValueError(f"{cohort} bootstrap draws differ from E638")

    pairs = [
        *PRIMARY,
        (STACK_256, "h1_pca512_only"),
        (STACK_256, "v2_pca512_only"),
        ("h1_v2_pca512_equal_concat", "h1_pca512_only"),
        ("h1_v2_pca512_equal_concat", "v2_pca512_only"),
        (FULL_STACK, H1),
        (FULL_STACK, V2),
    ]
    for rank in RANKS:
        pairs.extend(
            [
                (f"h1_pca{rank}_only", H1),
                (f"v2_pca{rank}_only", V2),
                (f"h1_v2_pca{rank}_equal_concat", FULL_STACK),
            ]
        )
    contrasts = {
        f"{arm}_minus_{baseline}": paired_contrast(
            target,
            predictions[arm],
            predictions[baseline],
            draws,
            "primary" if cohort == TIFF and (arm, baseline) in PRIMARY else "secondary",
        )
        for arm, baseline in pairs
    }
    return {
        "slides": len(target),
        "families": len(set(families)),
        "e638_replays": replays,
        "bootstrap_draw_sha256": draw_sha,
        "arm_metrics": metrics,
        "contrasts": contrasts,
    }


def run(config: dict, output: Path, threads: int) -> dict:
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError(
            "Supply a new output directory under the mounted project parent"
        )
    if config["reference_roster"]["sha256"] != ROSTER_SHA256:
        raise ValueError("Reference roster differs from E638")
    roster = load_reference_roster(config)
    if roster is None:
        raise ValueError("The fixed E638 roster is required")
    mapping_path = check_file(config["data_mapping"])
    membership = load_membership(mapping_path, labels="dev")
    ids = np.array(sorted(roster), dtype=object)
    splits = np.array([roster[s]["split"] for s in ids], dtype=object)
    train = np.flatnonzero(splits == "train")
    val = np.flatnonzero(splits == "val")
    if (
        len(train) != SPLIT_COUNTS["train"]
        or len(val) != SPLIT_COUNTS["val"]
        or len(ids) != len(train) + len(val)
    ):
        raise ValueError(
            "Expected only the fixed development train and validation rows"
        )
    folds = np.array([roster[s]["fold"] for s in ids], dtype=np.int64)
    families = np.array(
        [canonical_family(roster[s]["record_num"]) for s in ids], dtype=object
    )
    target = np.array([membership[s].target for s in ids], dtype=np.float64)
    mapping_sha = config["data_mapping"]["sha256"]
    h1, h1_counts = load_e563_pooled(
        config["e563"], H1, ids, mapping_sha, ROSTER_SHA256
    )
    v2, v2_counts = load_e563_pooled(
        config["e563"], V2, ids, mapping_sha, ROSTER_SHA256
    )
    if not np.array_equal(h1_counts, v2_counts):
        raise ValueError("E563 H1 and Virchow2 Residual90 tile counts differ")

    transport = transport_cohort_partitions(mapping_path, ids[train], families[train])
    fit_mrxs, held_tiff = (train[rows] for rows in transport[TIFF])
    with threadpool_limits(limits=threads, user_api="blas"):
        predictions = score_cohorts(
            (h1, v2), target, folds, families, train, val, fit_mrxs, held_tiff
        )
    rows_by_cohort = {OOF: train, VALIDATION: val, TIFF: held_tiff}
    aggregate = {
        "experiment": EXPERIMENT,
        "primary_cohort": TIFF,
        "primary_contrasts": [f"{arm}_minus_{baseline}" for arm, baseline in PRIMARY],
        "paired_family_bootstrap_draws": DRAWS,
        "paired_family_bootstrap_seed": SEED,
        "test_inputs": [],
        "e563_manifest_sha256": config["e563"]["manifest_sha256"],
        "e638_witness_sha256": config["e638_witness_sha256"],
        "roster_sha256": ROSTER_SHA256,
        "mapping_sha256": mapping_sha,
        "cohorts": {
            cohort: evaluate(
                cohort,
                target[rows],
                families[rows],
                predictions[cohort],
                config["witnesses"][cohort],
            )
            for cohort, rows in rows_by_cohort.items()
        },
    }
    with TemporaryDirectory(prefix=".e656-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        write_json(stage / "aggregate.json", aggregate)
        stage.rename(output)
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args()
    os.umask(0o077)
    aggregate = run(json.loads(args.config.read_bytes()), args.output, args.threads)
    print(json.dumps(aggregate, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
