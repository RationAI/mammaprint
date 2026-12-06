"""Compare numeric, hard-sign, and uncertain-sign ridge training on L2 CM5."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest
from scripts.ml.fit_magnification_mask_screen import (
    reference_training_folds,
    write_rows,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.run_l1_mask_pool_ridge import load_l2
from scripts.ml.run_l1_or_validation import load_cohorts
from scripts.ml.run_l2_cm5_assay_weighting import ALPHA
from scripts.ml.run_l2_cm5_kernel_probe import evaluate
from scripts.ml.run_l2_cm5_mutils_surrogate import canonical_family
from scripts.ml.run_l2_cm5_score_shape import verify_baseline
from scripts.ml.run_l2_cm5_tile_dispersion import ridge


SIGMA = 0.05
ARMS = ("calibrated_numeric", "calibrated_hard_sign", "calibrated_soft_sign")


def encoded_targets(y):
    return np.column_stack((y, 2 * (y >= 0) - 1, 2 * ndtr(y / SIGMA) - 1))


def base_heads(x, gram, labels, fit):
    k = gram[np.ix_(fit, fit)]
    mu_k = k.mean(axis=0)
    k -= mu_k[:, None] + mu_k[None, :] - mu_k.mean()
    k.flat[:: len(fit) + 1] += ALPHA
    y = labels[fit]
    y_center = y.mean(axis=0)
    x_center = x[fit].mean(axis=0)
    dual = cho_solve(
        cho_factor(k, check_finite=False), y - y_center, check_finite=False
    )
    weights = (x[fit] - x_center).T @ dual
    return weights, y_center - x_center @ weights


def purged_indices(family, fit, assess):
    return fit[~np.isin(family[fit], family[assess])]


def fit_part(x, gram, labels, family, fold_id, fit, assess):
    original_rows = len(fit)
    fit = purged_indices(family, fit, assess)
    inner_pred = np.empty((len(fit), labels.shape[1]))
    for fold in sorted(set(fold_id[fit])):
        split = fold_id[fit] == fold
        inner_fit = purged_indices(family, fit[~split], fit[split])
        weight, intercept = base_heads(x, gram, labels, inner_fit)
        inner_pred[split] = x[fit[split]] @ weight + intercept
    ref = labels[fit, 0]
    center = inner_pred.mean(axis=0)
    centered = inner_pred - center
    slope = centered.T @ (ref - ref.mean()) / np.square(centered).sum(axis=0)
    if not np.isfinite(slope).all() or (slope <= 0).any():
        raise ValueError("Training-only index calibration is nonmonotone or degenerate")
    offset = ref.mean() - center * slope
    weight, intercept = base_heads(x, gram, labels, fit)
    raw = x[assess] @ weight + intercept
    score = raw * slope + offset
    outputs = {
        "l2_cm5": raw[:, 0],
        **{name: score[:, i] for i, name in enumerate(ARMS)},
    }
    model = {
        "weight": weight,
        "intercept": intercept,
        "calibration_slope": slope,
        "calibration_offset": offset,
        "arms": ARMS,
    }
    details = {
        "fit_rows": len(fit),
        "purged_fit_rows": original_rows - len(fit),
        **{arm + "_slope": slope[i] for i, arm in enumerate(ARMS)},
    }
    return outputs, model, details


def run(config_path, workers):
    start = perf_counter()
    cfg = json.loads(config_path.read_bytes())
    out = Path(cfg["output_root"])
    if out.exists():
        raise FileExistsError(out)
    if workers < 1:
        raise ValueError("Expected at least one worker")
    roster = load_reference_roster(cfg)
    if roster is None:
        raise ValueError("Expected the locked development roster")
    co = load_cohorts(cfg, roster)
    fit, val = co["train"], co["val"]
    counts = [len(fit.slides), len(val.slides)]
    if counts != cfg["counts"]:
        raise ValueError("Unexpected split coverage")
    slides = np.asarray(fit.slides + val.slides)
    target, records = (
        np.concatenate((fit.target, val.target)),
        np.concatenate((fit.records, val.records)),
    )
    family = np.array([canonical_family(s) for s in records])
    split = np.repeat(("train", "val"), counts)
    train, assess = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    fold_id = np.array([roster[s]["fold"] for s in slides])
    folds = reference_training_folds(target[train], fold_id[train], 5)
    x, _ = load_l2(
        cfg["l2_cm5_cache"], slides, records, target, split, cfg["embedding_width"]
    )
    labels = encoded_targets(target)
    oof = {arm: np.empty(len(train)) for arm in ("l2_cm5", *ARMS)}
    scopes, diagnostics = [], []
    with threadpool_limits(limits=workers, user_api="blas"):
        gram = x @ x.T
        _, error = verify_baseline(cfg, {(): ridge(x, target, train)}, x, assess, val)
        for number, (keep, hold) in enumerate(folds, start=1):
            name = f"train_fold_{number}"
            pred, _, details = fit_part(
                x, gram, labels, family, fold_id, train[keep], train[hold]
            )
            for arm, values in pred.items():
                oof[arm][hold] = values
            scopes.append((name, target[train[hold]], family[train[hold]], pred))
            diagnostics.append({"scope": name, **details})
        pred, model, details = fit_part(x, gram, labels, family, fold_id, train, assess)
        diagnostics.append({"scope": "archived_val", **details})
    scopes.extend(
        (
            ("train_oof", target[train], family[train], oof),
            ("archived_val", target[assess], family[assess], pred),
        )
    )
    metrics, comparisons = evaluate(scopes, ARMS)
    strong = []
    for scope, y, _, scores in scopes[-2:]:
        for limit in (0.05, 0.10, 0.30):
            for sign in (-1, 1):
                subset = y * sign >= limit
                for arm, values in scores.items():
                    wrong = ((values[subset] >= 0) != (sign == 1)).sum()
                    strong.append(
                        {
                            "scope": scope,
                            "minimum_absolute_index": limit,
                            "reference_sign": sign,
                            "arm": arm,
                            "slides": int(subset.sum()),
                            "wrong_sign": int(wrong),
                        }
                    )
    private = [
        {
            "split": split[j],
            "slide_id": slides[j],
            "record_num": records[j],
            "target": target[j],
            "fold": fold_id[j],
            **{arm: values[i] for arm, values in scores.items()},
        }
        for rows, scores in ((train, oof), (assess, pred))
        for i, j in enumerate(rows)
    ]
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".l2-cm5-sign-", dir=out.parent) as stage:
        temp = Path(stage) / "result"
        temp.mkdir(mode=0o700)
        write_rows(temp / "metrics.csv", metrics)
        write_rows(temp / "comparisons.csv", comparisons)
        write_rows(temp / "strong_index.csv", strong)
        write_rows(temp / "folds.csv", diagnostics)
        write_rows(temp / "predictions.private.csv", private)
        np.savez(temp / "heads.npz", **model)
        manifest = {
            "scope": "accession_grouped_training_and_retrospective_validation",
            "config_sha256": file_digest(config_path),
            "train_slides": counts[0],
            "validation_slides": counts[1],
            "index_perturbation_sd": SIGMA,
            "alpha": ALPHA,
            "baseline_parity_error": error,
            "cpu_threads": workers,
            "elapsed_seconds": perf_counter() - start,
            "artifacts": {p.name: file_digest(p) for p in sorted(temp.iterdir())},
        }
        (temp / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        temp.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--workers", default=2, type=int)
    args = parser.parse_args()
    run(args.config, args.workers)


if __name__ == "__main__":
    main()
