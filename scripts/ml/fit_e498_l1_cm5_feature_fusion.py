"""Compare a nested two-encoder kernel mixture with standalone L1 CM5 H1."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.assemble_e492_train_inputs import (
    LOCK_SHA,
    array_digest,
    digest_bytes,
    l1_features,
)
from scripts.ml.e147_cluster_feature_contract import canonical_sha, sealed
from scripts.ml.fit_l1_cm5_encoder_fusion import training_targets
from scripts.ml.fit_magnification_mask_screen import (
    directional_signs,
    reference_training_folds,
    stratified_record_draws,
    write_rows,
)
from scripts.ml.fit_optimus_l1_benchmark import (
    DRAWS,
    FOLDS,
    SEED,
    cross_validation,
    dual_predictions,
)
from scripts.ml.fit_tiling_values_mask_pools import (
    bootstrap_metrics,
    paired_metrics,
    point_estimates,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.record_families import canonical_family


ROOT = Path(__file__).resolve().parents[2] / "outputs/mask-error-driven-loop-20261205"
SOURCE_LOCK = ROOT / "e492-training-source-lock.json"
E90_METRICS = ROOT / "fit-review-20261206-side/results/e90-l1-optimus/metrics.csv"
E90_METRICS_SHA = "1ef3b87b3aa442c706ee11d5eb3d1ec81ea347171fef71e9ba33b6fc3b7a8787"
VIRCHOW_WEIGHTS = (0.0, 0.10, 0.25, 0.50, 0.75, 1.0)
TIE_TOL = 1e-12
PARITY_TOL = 1e-10
ALPHA = 1.0
H1 = "h_optimus_1"
MIXTURE = "nested_feature_mixture"
EQUAL = "fixed_equal_feature_mixture"
VIRCHOW = "virchow2"
ARMS = (H1, MIXTURE, EQUAL, VIRCHOW)


def load_training(config):
    lock = json.loads(sealed(SOURCE_LOCK, LOCK_SHA).read_bytes())
    if set(config) != {"reference_roster", "data_mapping", "cm5_pool"} or set(
        config["cm5_pool"]
    ) != {"pool", "pool_manifest"}:
        raise ValueError("Pin the exact E90 CM5 pool, receipt, roster and mapping")
    for spec, field in (
        (config["reference_roster"], "original_roster_sha256"),
        (config["data_mapping"], "original_mapping_sha256"),
        (config["cm5_pool"]["pool"], "e90_cm5_pool_sha256"),
        (config["cm5_pool"]["pool_manifest"], "e90_cm5_manifest_sha256"),
    ):
        if set(spec) != {"path", "sha256"} or spec["sha256"] != lock[field]:
            raise ValueError("An E90/E492 source pin differs from the verified lock")

    roster = load_reference_roster(config)
    ids = np.asarray(
        sorted(slide for slide, row in roster.items() if row["split"] == "train")
    )
    records = np.asarray([roster[s]["record_num"] for s in ids])
    folds = np.asarray([roster[s]["fold"] for s in ids], dtype="<i8")
    families = np.asarray([canonical_family(record) for record in records])
    if (
        len(ids) != lock["training_rows"]
        or len(set(families)) != lock["normalized_family_count"]
        or canonical_sha(ids.tolist()) != lock["canonical_training_order_sha256"]
        or canonical_sha(records.tolist()) != lock["canonical_raw_records_sha256"]
        or canonical_sha(families.tolist()) != lock["canonical_family_order_sha256"]
        or array_digest(folds) != lock["canonical_folds_sha256"]
    ):
        raise ValueError("The E90 training row order, records or folds changed")
    targets = np.asarray(
        training_targets(
            sealed(
                Path(config["data_mapping"]["path"]), lock["original_mapping_sha256"]
            ),
            roster,
            ids,
        ),
        dtype="<f8",
    )
    target_bytes = io.BytesIO()
    np.lib.format.write_array(target_bytes, targets, version=(1, 0), allow_pickle=False)
    if (
        digest_bytes(target_bytes.getvalue())
        != lock["e130_training_targets_npy_sha256"]
    ):
        raise ValueError("The canonical training outcomes differ from E130")

    features = l1_features(
        Path(config["cm5_pool"]["pool"]["path"]),
        Path(config["cm5_pool"]["pool_manifest"]["path"]),
        Path(config["reference_roster"]["path"]),
        {"ids": ids, "records": records, "folds": folds},
        lock,
    )
    return (
        ids,
        families,
        folds,
        targets,
        (features["l1_optimus_1"], features["l1_virchow2"]),
    )


def unit_kernel(gram, fit, held):
    train = gram[np.ix_(fit, fit)]
    center = train.mean(axis=0)
    average = float(center.mean())
    energy = float(train.diagonal().mean() - average)
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError("An encoder lacks centered fit-side energy")
    train -= center[:, None] + center[None, :] - average
    held_cross = gram[np.ix_(held, fit)]
    held_cross -= held_cross.mean(axis=1, keepdims=True) + center - average
    return train / energy, held_cross / energy, energy


def partition_predictions(grams, target, fit, held, weights):
    (h_train, h_cross, h_energy), (v_train, v_cross, v_energy) = (
        unit_kernel(gram, fit, held) for gram in grams
    )
    y = target[fit]
    intercept = y.mean()
    centered = y - intercept
    out = {}
    for w in dict.fromkeys(weights):
        kernel = (1 - w) * h_train + w * v_train
        kernel.flat[:: len(fit) + 1] += ALPHA
        beta = cho_solve(
            cho_factor(kernel, lower=True, overwrite_a=True, check_finite=False),
            centered,
            check_finite=False,
        )
        out[w] = ((1 - w) * h_cross + w * v_cross) @ beta + intercept
    return out, (h_energy, v_energy)


def select_weight(inner_scores, target):
    aucs = np.asarray([roc_auc_score(target >= 0, score) for score in inner_scores.T])
    chosen = np.flatnonzero(aucs >= aucs.max() - TIE_TOL)[0]
    return VIRCHOW_WEIGHTS[chosen], aucs


def nested_oof(features, target, folds, families):
    reference_training_folds(target, folds, FOLDS)
    blocks = []
    for matrix in features:
        fitted_dtype = matrix.astype(float)
        blocks.append(fitted_dtype @ fitted_dtype.T)
    ids = np.arange(len(target))
    predictions = {arm: np.full(len(ids), np.nan) for arm in ARMS}
    ledger, parity = [], {H1: 0.0, VIRCHOW: 0.0}
    for outer, fit, held in cross_validation(ids, folds, families, target):
        inner = cross_validation(fit, folds, families, target)
        if len(inner) != FOLDS - 1 or not np.array_equal(
            np.sort(np.concatenate([h for _, _, h in inner])), fit
        ):
            raise ValueError("Inner folds do not cover the exact outer training rows")
        if np.isin(families[fit], families[held]).any():
            raise ValueError(
                "An outer-held family overlaps the inner cross-fit universe"
            )
        scores = np.full((len(ids), len(VIRCHOW_WEIGHTS)), np.nan)
        for _, inner_fit, inner_held in inner:
            fitted, _ = partition_predictions(
                blocks, target, inner_fit, inner_held, VIRCHOW_WEIGHTS
            )
            scores[inner_held] = np.column_stack([fitted[w] for w in VIRCHOW_WEIGHTS])
        if not np.isfinite(scores[fit]).all():
            raise ValueError(
                "A candidate lacks scores on the exact inner assessment rows"
            )
        choice, aucs = select_weight(scores[fit], target[fit])
        arms = (0.0, choice, 0.50, 1.0)
        outer_scores, energies = partition_predictions(blocks, target, fit, held, arms)
        for arm, weight in zip(ARMS, arms, strict=True):
            predictions[arm][held] = outer_scores[weight]
        for arm, gram in zip((H1, VIRCHOW), blocks, strict=True):
            expected = dual_predictions(gram, target, fit, held, np.array([ALPHA]))[0][
                :, 0
            ]
            delta = float(np.max(np.abs(predictions[arm][held] - expected)))
            parity[arm] = max(delta, parity[arm])
        ledger.append(
            {
                "outer_fold": outer,
                "outer_fit_rows": len(fit),
                "outer_assess_rows": len(held),
                "outer_family_purged_rows": len(ids) - len(fit) - len(held),
                "inner_family_purged_rows": sum(
                    len(fit) - len(a) - len(b) for _, a, b in inner
                ),
                "inner_assessment_rows": len(fit),
                "selected_virchow_weight": choice,
                "h1_fit_side_energy": energies[0],
                "virchow2_fit_side_energy": energies[1],
                **{
                    f"inner_auroc_w_{w:.2f}": auc
                    for w, auc in zip(VIRCHOW_WEIGHTS, aucs, strict=True)
                },
            }
        )
    if any(not np.isfinite(p).all() for p in predictions.values()) or not all(
        delta <= PARITY_TOL for delta in parity.values()
    ):
        raise ValueError(
            "An arm lacks finite predictions or fails E90 endpoint numerical parity"
        )
    return predictions, ledger, parity


def validate_e90_aggregates(target, scores):
    with sealed(E90_METRICS, E90_METRICS_SHA).open(
        newline="", encoding="utf-8"
    ) as source:
        rows = [
            row
            for row in csv.DictReader(source)
            if (row["scope"], row["method"], row["group"])
            == ("train_oof", "fixed", "cm5")
            and row["encoder"] in (H1, VIRCHOW)
        ]
    if len(rows) != 2 or {row["encoder"] for row in rows} != {H1, VIRCHOW}:
        raise ValueError("Expected the two published E90 standalone fixed endpoints")
    results = {}
    for row in rows:
        arm = row["encoder"]
        stats = point_estimates(target, scores[arm])
        if any(
            stats[field] != int(row[field])
            for field in stats
            if isinstance(stats[field], int)
        ):
            raise ValueError("Standalone directional sign counts differ from E90")
        delta = max(abs(value - float(row[field])) for field, value in stats.items())
        if not delta <= PARITY_TOL:
            raise ValueError("Standalone AUROC, MAE or recalls differ from E90")
        results[arm] = delta
    return results


def summarize(target, families, scores, draws_count=DRAWS):
    draws = stratified_record_draws(target >= 0, families, draws_count, SEED)
    stats = {arm: point_estimates(target, values) for arm, values in scores.items()}
    boot = {
        arm: bootstrap_metrics(target, values, draws) for arm, values in scores.items()
    }
    rows = []
    for arm in ARMS[1:]:
        signs = directional_signs(target, scores[H1], scores[arm])
        rows.append(
            {
                "scope": "train_oof",
                "priority": "primary" if arm == MIXTURE else "secondary",
                "arm": arm,
                "reference": H1,
                **paired_metrics(
                    target,
                    stats[arm],
                    [boot[H1]],
                    [stats[H1]],
                    boot[arm],
                    (scores[arm], scores[H1]),
                ),
                "strong_positive_index_corrected": signs["high"]["corrected"],
                "strong_positive_index_introduced": signs["high"]["introduced"],
                "strong_negative_index_corrected": signs["low"]["corrected"],
                "strong_negative_index_introduced": signs["low"]["introduced"],
                "delta_strong_false_highs": stats[arm]["strong_false_highs"]
                - stats[H1]["strong_false_highs"],
            }
        )
    metrics = [
        {"scope": "train_oof", "arm": arm, "slides": len(target), **stats[arm]}
        for arm in ARMS
    ]
    return metrics, rows


def run(config_path, output, threads=4):
    if (
        threads < 1
        or output.exists()
        or output.is_symlink()
        or not output.parent.is_dir()
    ):
        raise ValueError(
            "Supply positive threads and a new output under an existing parent"
        )
    os.umask(0o077)
    config = json.loads(config_path.read_bytes())
    ids, families, folds, target, features = load_training(config)
    with threadpool_limits(limits=threads, user_api="blas"):
        scores, ledger, endpoint_deltas = nested_oof(features, target, folds, families)
        metric_deltas = validate_e90_aggregates(target, scores)
        metrics, contrasts = summarize(target, families, scores)

    with TemporaryDirectory(prefix=".e498-feature-fusion-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        write_rows(stage / "metrics.csv", metrics)
        write_rows(stage / "contrasts.csv", contrasts)
        write_rows(stage / "folds.csv", ledger)
        np.savez_compressed(
            stage / "predictions.private.npz", ids=ids, folds=folds, **scores
        )
        write_json(
            stage / "manifest.json",
            {
                "experiment": "E498",
                "scope": "train_oof",
                "train_rows": len(ids),
                "normalized_families": len(set(families)),
                "outer_folds": FOLDS,
                "alpha": ALPHA,
                "virchow_weight_grid": VIRCHOW_WEIGHTS,
                "tie_auroc_tolerance": TIE_TOL,
                "tie_prefers_smaller_virchow_weight": True,
                "primary_contrast": [MIXTURE, H1],
                "bootstrap_draws": DRAWS,
                "bootstrap_seed": SEED,
                "config_sha256": file_digest(config_path),
                "source_lock_sha256": LOCK_SHA,
                "e90_pool_sha256": config["cm5_pool"]["pool"]["sha256"],
                "e90_metrics_sha256": E90_METRICS_SHA,
                "e90_parity_max_abs_prediction_delta_vs_reference_solver": endpoint_deltas,
                "e90_parity_max_abs_metric_delta_vs_published": metric_deltas,
                "worker_sha256": file_digest(Path(__file__)),
                "archived_validation_used": False,
                "test_inputs": [],
                "artifacts": {p.name: file_digest(p) for p in sorted(stage.iterdir())},
            },
        )
        if stage.stat().st_mode & 0o077 or any(
            p.stat().st_mode & 0o077 for p in stage.iterdir()
        ):
            raise ValueError("The project result requires owner-only access")
        stage.rename(output)
    print(
        json.dumps(
            {
                "status": "e498_feature_fusion_complete",
                "manifest_sha256": file_digest(output / "manifest.json"),
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run(args.config, args.output, args.threads)


if __name__ == "__main__":
    main()
