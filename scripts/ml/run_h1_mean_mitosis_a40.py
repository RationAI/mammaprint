"""Replay the metadata-free H1/FCOS comparison on the original E492 folds."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from scripts.ml import run_e492_nested_optimus_mitosis as e492
from scripts.ml.assemble_e492_train_inputs import LOCK_SHA
from scripts.ml.evaluate_e511_three_arm_endpoints import fixed_coverage_mask
from scripts.ml.fit_tiling_values_mask_pools import bootstrap_metrics, point_estimates
from scripts.ml.run_e492_protected_fit import FitStageError, build_fit_inputs


EXPERIMENT = "MP-H1-MEAN-MITOSIS-A40"
FEATURE = "l1_optimus_1"
BASELINE = "h1_mean"
CANDIDATE = "h1_mean_mitosis"
ARMS = (BASELINE, CANDIDATE)
FOLDS = (1, 2, 3, 4, 5)
E542_REFERENCE = {
    BASELINE: {"auroc": 0.8579292705720328, "index_mae": 0.15979033041280477},
    CANDIDATE: {"auroc": 0.8640421031921697, "index_mae": 0.15808370160291912},
}


def ridge_scores(gram, target, fit, held):
    fit = torch.as_tensor(fit, device=gram.device)
    held = torch.as_tensor(held, device=gram.device)
    kernel = gram[fit[:, None], fit]
    means = kernel.mean(dim=0)
    energy = kernel.diagonal().mean() - means.mean()
    if not torch.isfinite(energy) or energy <= 0:
        raise ValueError("Nonpositive ridge feature energy")
    centered = (kernel - means[:, None] - means[None, :] + means.mean()) / energy
    centered.diagonal().add_(e492.NORMALIZED_ALPHA)
    fit_target = target[fit]
    intercept = fit_target.mean()
    weights = torch.linalg.solve(centered, fit_target - intercept)
    cross = (gram[held[:, None], fit] - means) / energy
    return cross @ weights + intercept


def fit_fold(data, gram, target, partition):
    fold, fit, held = partition
    inner = e492.cross_validation(fit, data.folds, data.families, data.target)
    if {key for key, _, _ in inner} != set(FOLDS) - {fold} or not np.array_equal(
        np.sort(np.concatenate([rows for _, _, rows in inner])), fit
    ):
        raise ValueError("Inner folds must cover exactly the outer fit rows")
    stream = (
        torch.cuda.stream(torch.cuda.Stream(device=gram.device))
        if gram.is_cuda
        else nullcontext()
    )
    with torch.no_grad(), stream:
        scores = np.full(len(data.ids), np.nan)
        for _, inner_fit, inner_held in inner:
            scores[inner_held] = (
                ridge_scores(gram, target, inner_fit, inner_held).cpu().numpy()
            )
        held_score = ridge_scores(gram, target, fit, held).cpu().numpy()
    train = np.column_stack((np.ones(len(fit)), scores[fit]))
    assess = np.column_stack((np.ones(len(held)), held_score))
    density = np.log1p(data.density)
    predictions = {}
    for arm in ARMS:
        if arm == CANDIDATE:
            train = np.column_stack((train, density[fit]))
            assess = np.column_stack((assess, density[held]))
        coef, _, rank, _ = np.linalg.lstsq(train, data.target[fit], rcond=None)
        if rank != train.shape[1]:
            raise ValueError("Degenerate H1 stacker")
        predictions[arm] = assess @ coef
    return (
        held,
        predictions,
        {
            "fold": fold,
            "fit_rows": len(fit),
            "held_rows": len(held),
            "inner_folds": [key for key, _, _ in inner],
        },
    )


def fit(data, device):
    device = torch.device(device)
    matrix = torch.as_tensor(data.features[FEATURE], dtype=torch.float64, device=device)
    target = torch.as_tensor(data.target, dtype=torch.float64, device=device)
    gram = matrix @ matrix.T
    if gram.is_cuda:
        torch.cuda.synchronize(device)
    n = len(data.ids)
    partitions = e492.cross_validation(
        np.arange(n), data.folds, data.families, data.target
    )
    if tuple(key for key, _, _ in partitions) != FOLDS or not np.array_equal(
        np.sort(np.concatenate([held for _, _, held in partitions])), np.arange(n)
    ):
        raise ValueError("Outer folds must partition the original training roster")
    scores = {arm: np.full(n, np.nan) for arm in ARMS}
    receipts = []
    with ThreadPoolExecutor(max_workers=len(FOLDS)) as pool:
        futures = [
            pool.submit(fit_fold, data, gram, target, part) for part in partitions
        ]
        for future in futures:
            held, predictions, receipt = future.result()
            for arm, values in predictions.items():
                scores[arm][held] = values
            receipts.append(receipt)
    if not all(np.isfinite(values).all() for values in scores.values()):
        raise ValueError("Both arms must score every outer held row")
    return scores, receipts


def summarize(data, scores):
    target = data.target
    draws = e492.stratified_record_draws(
        target >= 0, data.families, e492.DRAWS, e492.SEED
    )
    points = {arm: point_estimates(target, score) for arm, score in scores.items()}
    boot = {
        arm: bootstrap_metrics(target, score, draws) for arm, score in scores.items()
    }
    flags = {}
    for arm, score in scores.items():
        high_miss = (target <= -0.30) & (score >= 0)
        low_miss = (target >= 0.30) & (score < 0)
        keep = fixed_coverage_mask(score, data.ids)
        flags[arm] = {
            "zero_strong_high_risk_miss": high_miss,
            "zero_strong_low_risk_miss": low_miss,
            "matched_strong_high_risk_miss": keep & high_miss,
            "matched_strong_low_risk_miss": keep & low_miss,
        }
        points[arm]["matched_answers"] = int(keep.sum())
        points[arm]["matched_correct"] = int(
            (keep & ((target < 0) == (score < 0))).sum()
        )
        points[arm].update({name: int(mask.sum()) for name, mask in flags[arm].items()})
    return {
        "metrics": points,
        "paired": e492.contrast_row(
            "primary",
            "density_increment",
            CANDIDATE,
            BASELINE,
            {CANDIDATE: 1, BASELINE: -1},
            points,
            boot,
            e492.directional_signs(target, scores[BASELINE], scores[CANDIDATE]),
        ),
        "introduced": {
            name: int((mask & ~flags[BASELINE][name]).sum())
            for name, mask in flags[CANDIDATE].items()
        },
        "resolved": {
            name: int((mask & ~flags[CANDIDATE][name]).sum())
            for name, mask in flags[BASELINE].items()
        },
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1 or "A40" not in torch.cuda.get_device_name(0):
        parser.exit(1, "Expected exactly one visible NVIDIA A40\n")
    try:
        with TemporaryDirectory(prefix="h1-mitosis-", dir=args.scratch) as work:
            inputs = build_fit_inputs(json.loads(args.config.read_bytes()), Path(work))
            data, lock = e492.load_inputs(inputs)
            if lock != LOCK_SHA:
                raise ValueError("Unexpected E492 source lock")
            scores, receipts = fit(data, "cuda:0")
            report = summarize(data, scores)
    except (FitStageError, OSError, ValueError, RuntimeError, np.linalg.LinAlgError):
        parser.exit(1, "H1 mitosis input, CUDA fit or evaluation failed\n")
    print(
        json.dumps(
            report
            | {
                "experiment": EXPERIMENT,
                "source_lock_sha256": lock,
                "training_rows": len(data.ids),
                "normalized_families": len(set(data.families)),
                "folds": receipts,
                "gpu": torch.cuda.get_device_name(0),
                "bootstrap_draws": e492.DRAWS,
                "bootstrap_seed": e492.SEED,
                "e542_metric_deltas": {
                    arm: {
                        metric: report["metrics"][arm][metric] - value
                        for metric, value in reference.items()
                    }
                    for arm, reference in E542_REFERENCE.items()
                },
            },
            allow_nan=False,
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
