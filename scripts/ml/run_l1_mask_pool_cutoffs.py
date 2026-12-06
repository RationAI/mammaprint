"""Lock L2 CM5 and pooled L1 OR decision cutoffs on grouped training predictions."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest, load_membership, write_json
from scripts.ml.fit_magnification_mask_screen import (
    reference_training_folds,
    stratified_record_draws,
    validation_metrics,
    write_rows,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.run_l1_mask_pool_ridge import (
    L2,
    POOLED,
    SEPARATE,
    check_file,
    load_l2,
    pool_split,
    solve_dual,
)


def choose_cutoff(target, scores):
    """Maximize training balanced accuracy over the distinct possible calls."""
    labels = target >= 0
    if len(set(labels)) != 2 or not np.isfinite(scores).all():
        raise ValueError("Cutoff selection requires finite scores and both classes")
    unique = np.unique(scores)
    lower, upper = unique[:-1], unique[1:]
    midpoints = np.maximum(lower + (upper - lower) / 2, np.nextafter(lower, upper))
    candidates = np.unique(
        np.r_[0.0, unique[0], midpoints, np.nextafter(unique[-1], np.inf)]
    )
    positive = np.sort(scores[labels])
    negative = np.sort(scores[~labels])
    tp = len(positive) - np.searchsorted(positive, candidates, side="left")
    tn = np.searchsorted(negative, candidates, side="left")

    # Integer merits avoid floating-point tie ambiguity. Prefer the least
    # displacement from zero among equal-merit candidates.
    merits = tp * len(negative) + tn * len(positive)
    tied = candidates[merits == merits.max()]
    return float(min(tied, key=lambda threshold: (abs(threshold), threshold)))


def grouped_scores(x, target, folds, alpha, reference_weights, reference_intercept):
    gram = x @ x.T
    penalty = np.array([alpha])
    scores = np.full(len(target), np.nan)
    scored = np.zeros(len(target), dtype=int)
    for fit, assess in folds:
        fit_gram = gram[np.ix_(fit, fit)]
        dual, bias = solve_dual(fit_gram, target[fit], penalty)
        cross = gram[np.ix_(assess, fit)] - fit_gram.mean(axis=0)
        scores[assess] = ((cross - cross.mean(axis=1, keepdims=True)) @ dual)[
            :, 0
        ] + bias
        scored[assess] += 1
    if not (scored == 1).all() or not np.isfinite(scores).all():
        raise ValueError("Expected one finite out-of-fold score per training slide")

    # Prove the training features and penalty reproduce the frozen model.
    dual, bias = solve_dual(gram, target, penalty)
    mean = x.mean(axis=0)
    weights = (x - mean).T @ dual[:, 0]
    intercept = float(bias - mean @ weights)
    if (
        weights.shape != reference_weights.shape
        or not np.allclose(weights, reference_weights, atol=1e-8, rtol=0)
        or not np.isclose(intercept, reference_intercept, atol=1e-8, rtol=0)
    ):
        raise ValueError("Training refit does not reproduce the archived ridge head")
    return scores


def archived_scores(spec, slides, records, target):
    with check_file(spec).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    data = {r["slide_id"]: r for r in rows}
    if len(data) != len(rows) or set(data) != set(slides):
        raise ValueError("Archived predictions have different validation membership")
    if any(
        (data[s]["record_num"], float(data[s]["target"])) != (record, label)
        for s, record, label in zip(slides, records, target, strict=True)
    ):
        raise ValueError("Archived validation labels do not match the canonical roster")
    scores = {
        model: np.array([float(data[s][model]) for s in slides])
        for model in (L2, POOLED, SEPARATE)
    }
    if not all(np.isfinite(values).all() for values in scores.values()):
        raise ValueError("Archived validation scores must be finite")
    return scores


def evaluate(scores, cutoffs, target, records, settings):
    rules = {
        "l2_cm5_zero": (L2, 0.0),
        "l2_cm5_train_cutoff": (L2, cutoffs[L2]),
        "pooled_l1_or_zero": (POOLED, 0.0),
        "pooled_l1_or_train_cutoff": (POOLED, cutoffs[POOLED]),
        "separate_l1_pools_zero": (SEPARATE, 0.0),
    }
    labels = target >= 0
    draws = stratified_record_draws(
        labels, records, settings["replicates"], settings["seed"]
    )
    multiplicity = np.array(
        [np.bincount(draw, minlength=len(labels)) for draw in draws]
    )
    metrics, calls, balanced_accuracy_draws = {}, {}, {}
    for rule, (model, cutoff) in rules.items():
        prediction = scores[model]
        calls[rule] = call = prediction >= cutoff
        correct = call == labels
        recall_a = float(call[labels].mean())
        recall_b = float((~call[~labels]).mean())
        raw = validation_metrics(target, prediction)
        metrics[rule] = {
            "cutoff": cutoff,
            "auroc": raw["val_auroc"],
            "index_mae": raw["val_index_mae"],
            "balanced_accuracy": (recall_a + recall_b) / 2,
            "recall_a": recall_a,
            "recall_b": recall_b,
            "correct_calls": int(correct.sum()),
        }
        balanced_accuracy_draws[rule] = (
            (multiplicity @ (correct & labels)) / (multiplicity @ labels)
            + (multiplicity @ (correct & ~labels)) / (multiplicity @ ~labels)
        ) / 2

    comparisons = (
        ("l2_cm5_train_cutoff", "l2_cm5_zero"),
        ("pooled_l1_or_train_cutoff", "pooled_l1_or_zero"),
        ("l2_cm5_train_cutoff", "separate_l1_pools_zero"),
        ("pooled_l1_or_train_cutoff", "separate_l1_pools_zero"),
    )
    paired = []
    for candidate, reference in comparisons:
        new, old = calls[candidate] == labels, calls[reference] == labels
        low, high = np.quantile(
            balanced_accuracy_draws[candidate] - balanced_accuracy_draws[reference],
            [0.025, 0.975],
        )
        paired.append(
            {
                "candidate": candidate,
                "reference": reference,
                "delta_balanced_accuracy": metrics[candidate]["balanced_accuracy"]
                - metrics[reference]["balanced_accuracy"],
                "delta_balanced_accuracy_95pct_low": float(low),
                "delta_balanced_accuracy_95pct_high": float(high),
                "corrected": int((new & ~old).sum()),
                "introduced": int((~new & old).sum()),
            }
        )
    return metrics, paired, calls


def run(config_path: Path, scratch: Path, workers: int):
    started = perf_counter()
    config = json.loads(config_path.read_text())
    output = Path(config["output_root"])
    if output.exists():
        raise FileExistsError(output)
    roster = load_reference_roster(config)
    mapping = check_file(
        {"path": config["mapping_path"], "sha256": config["mapping_sha256"]}
    )
    membership = load_membership(mapping, labels="dev")
    slides = np.array(sorted(roster))
    records = np.array([roster[s]["record_num"] for s in slides])
    splits = np.array([roster[s]["split"] for s in slides])
    target = np.array([membership[s].target for s in slides], dtype=float)
    if (
        any(
            (membership[s].record_num, membership[s].split) != (r, p)
            for s, r, p in zip(slides, records, splits, strict=True)
        )
        or not np.isfinite(target).all()
    ):
        raise ValueError("Canonical development roster mismatch")
    train, val = (np.flatnonzero(splits == name) for name in ("train", "val"))
    if [len(train), len(val)] != config["counts"] or len(set(target[val] >= 0)) != 2:
        raise ValueError("Invalid locked development cohort")
    fold_ids = np.array([roster[s]["fold"] for s in slides[train]])
    training_target = target[train]
    folds = reference_training_folds(training_target, fold_ids, config["cv_folds"])
    width = config["embedding_width"]
    l2, _ = load_l2(config["l2_cm5_cache"], slides, records, target, splits, width)
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    args = (
        config["l1_training_tissue"],
        slides[train],
        config["policy"],
        (),
        width,
        scratch,
        workers,
    )
    l1 = np.stack([row[0] for row in pool_split(*args)])
    oof = {}
    with (
        np.load(check_file(config["archived_heads"]), allow_pickle=False) as heads,
        threadpool_limits(limits=workers, user_api="blas"),
    ):
        for model, x in ((L2, l2[train]), (POOLED, np.column_stack((l2[train], l1)))):
            oof[model] = grouped_scores(
                x,
                training_target,
                folds,
                config["alphas"][model],
                heads[model + "_weights"],
                heads[model + "_intercept"],
            )
    cutoffs = {
        model: choose_cutoff(training_target, scores) for model, scores in oof.items()
    }

    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mask-pool-cutoffs-", dir=output.parent) as temp:
        directory = Path(temp) / "result"
        directory.mkdir(mode=0o700)
        write_rows(
            directory / "training_oof_scores.csv",
            [
                {
                    "slide_id": slides[i],
                    "record_num": records[i],
                    "fold": int(fold_ids[j]),
                    "target": target[i],
                    **{model: score[j] for model, score in oof.items()},
                }
                for j, i in enumerate(train)
            ],
        )
        write_json(
            directory / "cutoffs.json",
            {
                "cutoffs": cutoffs,
                "separate_pool_reference_cutoff": 0.0,
                "selection_objective": "balanced_accuracy",
                "fit_partition": "grouped_training_out_of_fold",
                "ridge_alphas": config["alphas"],
                "training_oof_sha256": file_digest(
                    directory / "training_oof_scores.csv"
                ),
            },
        )
        calibration_seconds = perf_counter() - started
        # The frozen validation predictions are opened only after the cutoff
        # table has been written. Validation never informs cutoff selection.
        scores = archived_scores(
            config["archived_validation"], slides[val], records[val], target[val]
        )
        metrics, paired, calls = evaluate(
            scores, cutoffs, target[val], records[val], config["bootstrap"]
        )
        write_rows(directory / "paired_validation.csv", paired)
        write_rows(
            directory / "validation_calls.csv",
            [
                {
                    "slide_id": slides[i],
                    "record_num": records[i],
                    "target": target[i],
                    **{model: score[j] for model, score in scores.items()},
                    **{rule: int(called[j]) for rule, called in calls.items()},
                }
                for j, i in enumerate(val)
            ],
        )
        write_json(
            directory / "metrics.json",
            {
                "validation": metrics,
                "training_slides": len(train),
                "validation_slides": len(val),
                "validation_records": len(set(records[val])),
                "calibration_seconds": calibration_seconds,
                "elapsed_seconds": perf_counter() - started,
            },
        )
        write_json(
            directory / "manifest.json",
            {
                "config_sha256": file_digest(config_path),
                "artifacts": {
                    p.name: file_digest(p) for p in sorted(directory.iterdir())
                },
            },
        )
        directory.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.config, args.scratch, args.workers)


if __name__ == "__main__":
    main()
