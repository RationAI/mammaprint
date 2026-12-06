"""Evaluate whether a nonlinear slide-mean head improves L2 CM5 predictions."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest
from scripts.ml.fit_magnification_mask_screen import (
    reference_training_folds,
    stratified_record_draws,
    validation_metrics,
    write_rows,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.run_l1_mask_pool_ridge import load_l2
from scripts.ml.run_l1_or_validation import load_cohorts, validation_bootstrap
from scripts.ml.run_l2_cm5_score_shape import verify_baseline


ALPHAS = (100.0, 10.0, 1000.0)
MIXES = (0.25, 1.0)
ARMS = ("l2_cm5", "tuned_linear", "linear_plus_rbf")
OPTIONS = tuple(product((0.0, *MIXES), ALPHAS))
SEED = 20261205
REPLICATES = 2000


@dataclass(frozen=True)
class KernelBlock:
    within: np.ndarray
    cross: np.ndarray
    distance_within: np.ndarray
    distance_cross: np.ndarray
    bandwidth: float

    @classmethod
    def from_gram(cls, gram, fit, assess):
        train = gram[np.ix_(fit, fit)]
        cross = gram[np.ix_(assess, fit)]
        norm = gram.diagonal()
        within = np.maximum(0, norm[fit, None] + norm[None, fit] - 2 * train)
        distance = np.maximum(0, norm[assess, None] + norm[None, fit] - 2 * cross)
        bandwidth = float(np.median(within[np.triu_indices(len(fit), 1)]))
        return cls(train, cross, within, distance, bandwidth)

    def centered(self, mix):
        train, cross = self.within, self.cross
        if mix and self.bandwidth > 0:
            factor = mix * self.bandwidth / 2
            train = train + factor * np.exp(-self.distance_within / self.bandwidth)
            cross = cross + factor * np.exp(-self.distance_cross / self.bandwidth)
        mean = train.mean(axis=0)
        centered_train = train - mean - mean[:, None] + mean.mean()
        centered_cross = cross - mean - cross.mean(axis=1, keepdims=True) + mean.mean()
        return centered_train, centered_cross


def solve(path, target, alpha):
    train, cross = path
    matrix = train.copy()
    matrix.flat[:: len(train) + 1] += alpha
    center = target.mean()
    dual = cho_solve(cho_factor(matrix, check_finite=False), target - center)
    return cross @ dual + center, dual


def fit_part(gram, target, fold_ids, fit, assess, outer):
    inner_scores = {key: np.empty(len(fit)) for key in OPTIONS}
    for fold in sorted(set(fold_ids[fit])):
        keep = fold_ids[fit] != fold
        part = KernelBlock.from_gram(gram, fit[keep], fit[~keep])
        for mix in (0.0, *MIXES):
            path = part.centered(mix)
            for alpha in ALPHAS:
                inner_scores[mix, alpha][~keep] = solve(path, target[fit[keep]], alpha)[
                    0
                ]
    labels = target[fit] >= 0
    aucs = {key: roc_auc_score(labels, values) for key, values in inner_scores.items()}
    picked = dict(
        zip(
            ARMS,
            (
                (0.0, 100.0),
                max((key for key in OPTIONS if key[0] == 0), key=aucs.__getitem__),
                max((key for key in OPTIONS if key[0] > 0), key=aucs.__getitem__),
            ),
            strict=True,
        )
    )
    block = KernelBlock.from_gram(gram, fit, assess)
    pred, dual = {}, {}
    for arm, (mix, alpha) in picked.items():
        pred[arm], dual[arm] = solve(block.centered(mix), target[fit], alpha)
    trials = [
        {
            "outer_fold": outer,
            "mix": mix,
            "alpha": alpha,
            "inner_oof_auroc": aucs[mix, alpha],
            "selected_by": ",".join(
                arm for arm, key in picked.items() if key == (mix, alpha)
            ),
        }
        for mix, alpha in OPTIONS
    ]
    return pred, dual, picked, block.bandwidth, trials


def evaluate(scopes, arms=ARMS):
    metrics, comparisons = [], []
    for scope, target, records, scores in scopes:
        by_arm = {
            arm: validation_metrics(target, values) for arm, values in scores.items()
        }
        metrics.extend(
            {"scope": scope, "arm": arm, **row} for arm, row in by_arm.items()
        )
        labels = target >= 0
        full = scope in {"train_oof", "archived_val"}
        if full:
            draws = stratified_record_draws(labels, records, REPLICATES, SEED)
            count = np.array(
                [np.bincount(draw, minlength=len(labels)) for draw in draws]
            )
            bootstrap = {
                arm: validation_bootstrap(target, values, count, draws)
                for arm, values in scores.items()
            }
        for candidate, reference in (
            (arms[1], arms[0]),
            (arms[2], arms[0]),
            (arms[2], arms[1]),
        ):
            new, old = (
                (scores[candidate] >= 0) == labels,
                (scores[reference] >= 0) == labels,
            )
            row = {
                "scope": scope,
                "candidate": candidate,
                "reference": reference,
                "corrected": int((new & ~old).sum()),
                "introduced": int((~new & old).sum()),
            }
            for metric in ("auroc", "index_mae", "balanced_accuracy"):
                key = f"val_{metric}"
                row[f"delta_{metric}"] = by_arm[candidate][key] - by_arm[reference][key]
                interval = (
                    np.quantile(
                        bootstrap[candidate][metric] - bootstrap[reference][metric],
                        (0.025, 0.975),
                    )
                    if full
                    else (None, None)
                )
                row[f"delta_{metric}_ci_low"], row[f"delta_{metric}_ci_high"] = interval
            comparisons.append(row)
    return metrics, comparisons


def run(config_path, workers):
    start = perf_counter()
    cfg = json.loads(config_path.read_bytes())
    output = Path(cfg["output_root"])
    if output.exists():
        raise FileExistsError(output)
    if workers < 1:
        raise ValueError("Expected at least one worker")
    roster = load_reference_roster(cfg)
    if roster is None:
        raise ValueError("Expected the locked development roster")
    cohorts = load_cohorts(cfg, roster)
    fit, val = cohorts["train"], cohorts["val"]
    counts = [len(fit.slides), len(val.slides)]
    if counts != cfg["counts"]:
        raise ValueError("Unexpected split coverage")
    slides = np.asarray(fit.slides + val.slides)
    target, records = (
        np.concatenate((fit.target, val.target)),
        np.concatenate((fit.records, val.records)),
    )
    splits = np.repeat(("train", "val"), counts)
    train, val_rows = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "val")
    fold_ids = np.array([roster[s]["fold"] for s in slides])
    folds = reference_training_folds(target[train], fold_ids[train], 5)
    features, _ = load_l2(
        cfg["l2_cm5_cache"], slides, records, target, splits, cfg["embedding_width"]
    )
    scopes, trials = [], []
    oof = {arm: np.empty(len(train)) for arm in ARMS}
    with threadpool_limits(limits=workers, user_api="blas"):
        gram = features @ features.T
        for fold, (keep, out) in enumerate(folds, start=1):
            scores, _, _, _, ledger = fit_part(
                gram, target, fold_ids, train[keep], train[out], fold
            )
            for arm, values in scores.items():
                oof[arm][out] = values
            trials.extend(ledger)
            scopes.append(
                (f"train_fold_{fold}", target[train[out]], records[train[out]], scores)
            )
        scores, dual, picked, bandwidth, ledger = fit_part(
            gram, target, fold_ids, train, val_rows, 0
        )
        mean = features[train].mean(axis=0)
        linear = (features[train] - mean).T @ dual[ARMS[0]]
        bias = float(target[train].mean() - mean @ linear)
        archived, archive_error = verify_baseline(
            cfg, {(): (linear, bias)}, features, val_rows, val
        )
    np.testing.assert_allclose(scores[ARMS[0]], archived, atol=1e-10, rtol=0)
    scores[ARMS[0]] = archived
    trials.extend(ledger)
    scopes.extend(
        (
            ("train_oof", target[train], records[train], oof),
            ("archived_val", target[val_rows], records[val_rows], scores),
        )
    )
    metrics, comparisons = evaluate(scopes)
    predictions = [
        {
            "split": splits[j],
            "slide_id": slides[j],
            "record_num": records[j],
            "target": target[j],
            "fold": fold_ids[j],
            **{arm: values[i] for arm, values in pred.items()},
        }
        for rows, pred in ((train, oof), (val_rows, scores))
        for i, j in enumerate(rows)
    ]

    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".l2-cm5-kernel-", dir=output.parent) as stage:
        temp = Path(stage) / "result"
        temp.mkdir(mode=0o700)
        write_rows(temp / "metrics.csv", metrics)
        write_rows(temp / "comparisons.csv", comparisons)
        write_rows(temp / "inner_selection.csv", trials)
        write_rows(temp / "predictions.private.csv", predictions)
        np.savez(
            temp / "heads.private.npz",
            arms=ARMS,
            training_vectors=features[train],
            target_mean=target[train].mean(),
            bandwidth=bandwidth,
            mix_alpha=[picked[arm] for arm in ARMS],
            dual=[dual[arm] for arm in ARMS],
        )
        manifest = {
            "scope": "nested_training_and_retrospective_validation",
            "config_sha256": file_digest(config_path),
            "train_slides": counts[0],
            "validation_slides": counts[1],
            "folds": len(folds),
            "cpu_threads": workers,
            "archived_validation_max_abs_error": archive_error,
            "elapsed_seconds": perf_counter() - start,
            "artifacts": {p.name: file_digest(p) for p in sorted(temp.iterdir())},
        }
        (temp / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        temp.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--workers", default=2, type=int)
    args = parser.parse_args()
    run(args.config, args.workers)


if __name__ == "__main__":
    main()
