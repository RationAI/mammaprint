"""Evaluate score fusion on the original L1 CM5 family-held folds."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.fit_magnification_mask_screen import (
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
    load_pool,
)
from scripts.ml.fit_tiling_values_mask_pools import (
    bootstrap_metrics,
    paired_metrics,
    point_estimates,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.run_l1_mask_pool_ridge import check_file
from scripts.ml.run_l2_cm5_mutils_surrogate import canonical_family


ENCODERS = ("h_optimus_1", "virchow2")
ARMS = ("h_optimus_1", "equal_mean", "linear_stack", "disagreement_gate")
ALPHA = np.array([1.0])
E90_BASELINES = (
    (0.8579548472775564, 0.16015360937128872, 333),
    (0.8417687275589002, 0.16824353798128938, 348),
)


def training_targets(mapping_path, roster, train_ids):
    targets = {}
    eligible = set(train_ids)
    with mapping_path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            slide = Path(row["path"]).stem
            if slide not in eligible:
                continue
            if (
                slide in targets
                or row["split"] != "train"
                or row["record_num"].strip() != roster[slide]["record_num"]
            ):
                raise ValueError("Training mapping does not match the frozen roster")
            targets[slide] = float(row["mammaprint_index"])
    if set(targets) != eligible:
        raise ValueError("Missing a frozen training target")
    result = np.array([targets[slide] for slide in train_ids])
    if not np.isfinite(result).all():
        raise ValueError("Every training target must be finite")
    return result


def base_scores(grams, target, fit, held):
    return np.column_stack(
        [dual_predictions(gram, target, fit, held, ALPHA)[0][:, 0] for gram in grams]
    )


def disagreements(scores):
    return (scores[:, 0] >= 0) != (scores[:, 1] >= 0)


def meta_predict(inner, target, outer):
    slope = np.linalg.lstsq(
        np.column_stack((np.ones(len(inner)), inner)), target, rcond=None
    )[0]
    stack = slope[0] + outer @ slope[1:]
    inner_diff = disagreements(inner)
    outer_diff = disagreements(outer)
    inner_choice = (inner[inner_diff, 1] >= 0) == (target[inner_diff] >= 0)
    switched = np.zeros(len(outer), dtype=bool)
    fitted_gate = len(np.unique(inner_choice)) == 2
    if fitted_gate and outer_diff.any():
        # Signed margins encode both the direction and confidence of disagreement.
        scale = StandardScaler().fit(inner[inner_diff])
        gate = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
        gate.fit(scale.transform(inner[inner_diff]), inner_choice)
        switched[outer_diff] = (
            gate.predict_proba(scale.transform(outer[outer_diff]))[:, 1] > 0.5
        )
    predictions = np.column_stack(
        (
            outer[:, 0],
            outer.mean(axis=1),
            stack,
            np.where(switched, outer[:, 1], outer[:, 0]),
        )
    )
    return predictions, switched, inner_diff, fitted_gate


def nested_oof(features, target, folds, families):
    """Use a new inner cross-fit for each outer partition's meta-model input."""
    reference_training_folds(target, folds, FOLDS)
    grams = []
    for data in features:
        data64 = data.astype(np.float64)
        grams.append(data64 @ data64.T)
    base = np.full((len(target), len(ENCODERS)), np.nan)
    fusion = np.full((len(target), len(ARMS)), np.nan)
    switches = np.zeros(len(target), dtype=bool)
    ledger = []
    for fold, fit, held in cross_validation(
        np.arange(len(target)), folds, families, target
    ):
        inner = np.full_like(base, np.nan)
        inner_plan = cross_validation(fit, folds, families, target)
        if len(inner_plan) != FOLDS - 1:
            raise ValueError("Expected the four original inner folds")
        for _, inner_fit, inner_held in inner_plan:
            if set(families[held]) & set(families[inner_fit]) or set(
                families[held]
            ) & set(families[inner_held]):
                raise ValueError("An outer-held family entered the inner cross-fit")
            inner[inner_held] = base_scores(grams, target, inner_fit, inner_held)
        if not np.isfinite(inner[fit]).all():
            raise ValueError("The inner cross-fit did not cover the outer fit rows")
        base[held] = base_scores(grams, target, fit, held)
        fusion[held], switches[held], inner_diff, fitted_gate = meta_predict(
            inner[fit], target[fit], base[held]
        )
        ledger.append(
            {
                "fold": fold,
                "fit_slides": len(fit),
                "held_slides": len(held),
                "outer_purged_slides": len(target) - len(fit) - len(held),
                "inner_disagreements": int(inner_diff.sum()),
                "gate_fitted": fitted_gate,
                "held_disagreements": int(disagreements(base[held]).sum()),
                "held_switches": int(switches[held].sum()),
            }
        )
    if not np.isfinite(fusion).all() or not np.isfinite(base).all():
        raise ValueError("Missing or nonfinite outer-held predictions")
    return fusion, base, switches, ledger


def summarize(target, families, predictions, base, switches):
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    stats = [point_estimates(target, score) for score in predictions.T]
    boots = [bootstrap_metrics(target, score, draws) for score in predictions.T]
    contrasts = [
        {
            "arm": ARMS[i],
            "reference": ARMS[0],
            **paired_metrics(
                target,
                stats[i],
                [boots[0]],
                [stats[0]],
                boots[i],
                (predictions[:, i], predictions[:, 0]),
            ),
            "delta_strong_false_highs": stats[i]["strong_false_highs"]
            - stats[0]["strong_false_highs"],
        }
        for i in range(1, len(ARMS))
    ]
    h_correct, v_correct = ((base >= 0) == (target[:, None] >= 0)).T
    report = {
        "both_correct": int((h_correct & v_correct).sum()),
        "only_h_optimus_1_correct": int((h_correct & ~v_correct).sum()),
        "only_virchow2_correct": int((~h_correct & v_correct).sum()),
        "both_wrong": int((~h_correct & ~v_correct).sum()),
        "gate_switches": int(switches.sum()),
        "gate_corrected": int((switches & v_correct).sum()),
        "gate_introduced": int((switches & h_correct).sum()),
    }
    return (
        [{"arm": name, **row} for name, row in zip(ARMS, stats, strict=True)],
        contrasts,
        report,
    )


def run(config_path, output):
    os.umask(0o077)
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("Supply a new output directory under the project parent")
    config = json.loads(config_path.read_bytes())
    roster = load_reference_roster(config)
    train_ids = [slide for slide in sorted(roster) if roster[slide]["split"] == "train"]
    families = np.array(
        [canonical_family(roster[slide]["record_num"]) for slide in train_ids]
    )
    folds = np.array([roster[slide]["fold"] for slide in train_ids])
    if len(train_ids) != 1428 or len(set(families)) != 1413:
        raise ValueError("Original training coverage changed")
    target = training_targets(check_file(config["data_mapping"]), roster, train_ids)
    features, counts = load_pool(
        config["cm5_pool"], "cm5", roster, config["reference_roster"]["sha256"]
    )
    train = np.array([roster[slide]["split"] == "train" for slide in sorted(roster)])
    if counts[train].sum() != 4156719:
        raise ValueError("E90 CM5 training tile coverage changed")
    with threadpool_limits(limits=4, user_api="blas"):
        predictions, base, switches, ledger = nested_oof(
            [features[encoder][train] for encoder in ENCODERS], target, folds, families
        )
    for score, expected in zip(base.T, E90_BASELINES, strict=True):
        metrics = point_estimates(target, score)
        observed = [metrics[key] for key in ("auroc", "index_mae", "wrong_signs")]
        if not np.allclose(observed, expected, rtol=0, atol=1e-9):
            raise ValueError("An unchanged encoder baseline differs from E90")
    metrics, contrasts, disagreement = summarize(
        target, families, predictions, base, switches
    )
    with TemporaryDirectory(prefix=".l1-cm5-fusion-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        write_rows(stage / "metrics.csv", metrics)
        write_rows(stage / "contrasts.csv", contrasts)
        write_rows(stage / "folds.csv", ledger)
        write_json(stage / "disagreement.json", disagreement)
        write_json(
            stage / "manifest.json",
            {
                "scope": "original_training_oof_only",
                "train": len(train_ids),
                "families": len(set(families)),
                "config_sha256": file_digest(config_path),
                "worker_sha256": file_digest(Path(__file__)),
                "alpha": float(ALPHA[0]),
                "e90_baseline_parity": True,
                "bootstrap_draws": DRAWS,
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
                "status": "l1_cm5_fusion_complete",
                "manifest_sha256": file_digest(output / "manifest.json"),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.config, args.output)
