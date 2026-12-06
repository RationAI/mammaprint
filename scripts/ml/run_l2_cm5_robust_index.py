"""Compare Huber residual influence and penalty-matched ridge on L2 CM5."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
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
from scripts.ml.run_l1_or_validation import (
    archived_baselines,
    load_cohorts,
    validation_bootstrap,
)
from scripts.ml.run_l2_cm5_assay_weighting import ALPHA, fit_weighted
from scripts.ml.run_l2_cm5_epithelial_support import load_frozen_head


FOLDS = 5
DELTAS = (0.20, 0.35)
BASELINE = "l2_cm5"
HUBER_ARMS = tuple(f"huber_{delta:.2f}" for delta in DELTAS)
MATCH_ARMS = tuple(f"penalty_matched_{delta:.2f}" for delta in DELTAS)
MAX_ITERATIONS = 160
OBJECTIVE_TOL = 1e-10
SCORE_TOL = 1e-7
NORMALIZED_GRADIENT_TOL = 1e-7
MONOTONIC_TOL = 1e-12
ARCHIVE_SCORE_TOL = 1e-10
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261205


@dataclass(frozen=True)
class RidgeHead:
    weights: np.ndarray
    intercept: float

    def score(self, features):
        return features @ self.weights + self.intercept


def objective(residual, coef, delta):
    magnitude = np.abs(residual)
    quadratic = np.minimum(magnitude, delta)
    return float(
        (0.5 * quadratic**2 + delta * (magnitude - quadratic)).sum()
        + 0.5 * ALPHA * (coef @ coef)
    )


def gradients(features, residual, coef, delta):
    influence = np.clip(residual, -delta, delta)
    data_gradient = features.T @ influence
    regularizer = ALPHA * coef
    beta_inf = float(np.max(np.abs(regularizer - data_gradient)))
    bias_abs = float(abs(influence.sum()))
    beta_scale = max(1.0, np.max(np.abs(data_gradient)), np.max(np.abs(regularizer)))
    bias_scale = max(1.0, np.abs(influence).sum())
    normalized = max(beta_inf / beta_scale, bias_abs / bias_scale)
    return beta_inf, bias_abs, float(normalized)


def irls_weights(residual, delta):
    return delta / np.maximum(delta, np.abs(residual))


def fit_huber(features, gram, target, initial, delta):
    current = initial
    scores = current.score(features)
    residual = target - scores
    loss = objective(residual, current.weights, delta)
    history = [loss]
    for iteration in range(1, MAX_ITERATIONS + 1):
        weights = irls_weights(residual, delta)
        step = RidgeHead(*fit_weighted(features, gram, target, weights))
        updated = step.score(features)
        next_residual = target - updated
        next_loss = objective(next_residual, step.weights, delta)
        objective_step = (loss - next_loss) / max(1.0, abs(loss))
        score_step = float(np.max(np.abs(updated - scores)))
        if not np.isfinite(next_loss) or objective_step < -MONOTONIC_TOL:
            raise ValueError(
                f"Huber delta {delta:.2f} failed objective descent at iteration {iteration}"
            )
        history.append(next_loss)
        current, scores, residual, loss = step, updated, next_residual, next_loss
        if abs(objective_step) <= OBJECTIVE_TOL and score_step <= SCORE_TOL:
            beta_grad, bias_grad, grad = gradients(
                features, residual, current.weights, delta
            )
            if grad <= NORMALIZED_GRADIENT_TOL:
                final = irls_weights(residual, delta)
                diagnostic = {
                    "delta": delta,
                    "iterations": iteration,
                    "first_objective": history[0],
                    "final_objective": loss,
                    "final_relative_objective_change": objective_step,
                    "final_max_abs_fit_score_change": score_step,
                    "coef_gradient_linf": beta_grad,
                    "abs_intercept_gradient": bias_grad,
                    "normalized_gradient": grad,
                    "max_absolute_objective_increase": max(
                        0.0, float(np.diff(history).max())
                    ),
                    "clipped_fit_slides": int(np.count_nonzero(final < 1)),
                    "sum_irls_weights": float(final.sum()),
                    "mean_irls_weight": float(final.mean()),
                    "effective_weighted_fit_count": float(
                        final.sum() ** 2 / (final @ final)
                    ),
                    "matched_ordinary_ridge_alpha": float(ALPHA / final.mean()),
                }
                return current, final, diagnostic, history
    raise ValueError(
        f"Huber delta {delta:.2f} failed convergence after {MAX_ITERATIONS} iterations"
    )


def fit_partition(features, gram, target, fit, assess):
    x_fit, y_fit = features[fit], target[fit]
    g_fit = gram[np.ix_(fit, fit)]
    reference = RidgeHead(*fit_weighted(x_fit, g_fit, y_fit, np.ones(len(fit))))
    heads = {BASELINE: reference}
    diagnostics, histories = [], []
    for name, match, delta in zip(HUBER_ARMS, MATCH_ARMS, DELTAS, strict=True):
        head, weights, details, history = fit_huber(
            x_fit, g_fit, y_fit, reference, delta
        )
        # A constant loss weight scales alpha by its reciprocal without changing the intercept.
        control = RidgeHead(
            *fit_weighted(x_fit, g_fit, y_fit, np.full(len(fit), weights.mean()))
        )
        heads.update({name: head, match: control})
        diagnostics.append({"arm": name, "fit_slides": len(fit), **details})
        histories.extend(
            {"arm": name, "iteration": i, "objective": value}
            for i, value in enumerate(history)
        )
    predictions = {name: head.score(features[assess]) for name, head in heads.items()}
    return predictions, heads, diagnostics, histories


def evaluate(scopes):
    metrics_rows, comparisons, subgroups = [], [], []
    contrasts = [(name, BASELINE) for name in (*HUBER_ARMS, *MATCH_ARMS)]
    contrasts.extend(zip(HUBER_ARMS, MATCH_ARMS, strict=True))
    for scope, target, records, scores in scopes:
        labels = target >= 0
        metrics = {
            name: validation_metrics(target, values) for name, values in scores.items()
        }
        metrics_rows.extend(
            {"scope": scope, "arm": name, **values} for name, values in metrics.items()
        )
        boot = {}
        if scope in {"train_oof", "archived_val"}:
            draws = stratified_record_draws(
                labels, records, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED
            )
            weights = np.array(
                [np.bincount(draw, minlength=len(labels)) for draw in draws]
            )
            boot = {
                name: validation_bootstrap(target, values, weights, draws)
                for name, values in scores.items()
            }
        for candidate, reference in contrasts:
            new, old = scores[candidate], scores[reference]
            new_correct, old_correct = (new >= 0) == labels, (old >= 0) == labels
            corrections, added = new_correct & ~old_correct, ~new_correct & old_correct
            row = {
                "scope": scope,
                "candidate": candidate,
                "reference": reference,
                "corrected": int(corrections.sum()),
                "introduced": int(added.sum()),
            }
            for metric in ("auroc", "index_mae", "balanced_accuracy"):
                low, high = (None, None)
                if boot:
                    low, high = np.quantile(
                        boot[candidate][metric] - boot[reference][metric],
                        (0.025, 0.975),
                    )
                key = f"val_{metric}"
                row[f"delta_{metric}"] = (
                    metrics[candidate][key] - metrics[reference][key]
                )
                row[f"delta_{metric}_ci_low"] = low
                row[f"delta_{metric}_ci_high"] = high
            comparisons.append(row)
            if boot and candidate in HUBER_ARMS:
                for group, mask in (
                    ("high_index", target >= 0.30),
                    ("low_index", target <= -0.30),
                ):
                    for subset, select in (
                        ("all", mask),
                        ("reference_wrong", mask & ~old_correct),
                    ):
                        change = (new - old)[select]
                        margin = np.where(labels[select], change, -change)
                        subgroups.append(
                            {
                                "scope": scope,
                                "candidate": candidate,
                                "reference": reference,
                                "group": group,
                                "subset": subset,
                                "slides": len(change),
                                "corrected": int(corrections[select].sum()),
                                "introduced": int(added[select].sum()),
                                "mean_score_delta": float(change.mean())
                                if len(change)
                                else None,
                                "mean_true_margin_delta": float(margin.mean())
                                if len(change)
                                else None,
                                "moves_toward": int(np.count_nonzero(margin > 0)),
                                "moves_away": int(np.count_nonzero(margin < 0)),
                            }
                        )
    return metrics_rows, comparisons, subgroups


def run(config_path: Path, workers: int):
    started = perf_counter()
    config = json.loads(config_path.read_bytes())
    output = Path(config["output_root"])
    if output.exists():
        raise FileExistsError(output)
    if workers < 1:
        raise ValueError("At least one CPU worker is required")
    roster = load_reference_roster(config)
    if roster is None:
        raise ValueError("An exact development roster is required")
    cohorts = load_cohorts(config, roster)
    train_cohort, val_cohort = (cohorts[split] for split in ("train", "val"))
    counts = [len(train_cohort.slides), len(val_cohort.slides)]
    if counts != config["counts"]:
        raise ValueError("Unexpected development cohort sizes")
    slides = np.asarray(train_cohort.slides + val_cohort.slides)
    records = np.concatenate((train_cohort.records, val_cohort.records))
    target = np.concatenate((train_cohort.target, val_cohort.target))
    splits = np.repeat(("train", "val"), counts)
    train, val = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "val")
    fold_ids = np.asarray([roster[s]["fold"] for s in slides])
    folds = reference_training_folds(target[train], fold_ids[train], FOLDS)
    width = config["embedding_width"]
    features, _ = load_l2(
        config["l2_cm5_cache"], slides, records, target, splits, width
    )
    archived = archived_baselines(config["cm5"], val_cohort)[BASELINE]
    frozen = RidgeHead(*load_frozen_head(config["frozen_head"], width))

    oof = {arm: np.empty(len(train)) for arm in (BASELINE, *HUBER_ARMS, *MATCH_ARMS)}
    scopes, convergence, iteration_log = [], [], []
    with threadpool_limits(limits=workers, user_api="blas"):
        gram = features @ features.T
        frozen_parity = float(np.max(np.abs(frozen.score(features[val]) - archived)))
        for i, (fit, assess) in enumerate(folds, start=1):
            scope = f"train_fold_{i}"
            pred, _, stats, history = fit_partition(
                features, gram, target, train[fit], train[assess]
            )
            for name, scores in pred.items():
                oof[name][assess] = scores
            scopes.append((scope, target[train[assess]], records[train[assess]], pred))
            convergence.extend({"scope": scope, **row} for row in stats)
            iteration_log.extend({"scope": scope, **row} for row in history)
            print(f"Fitted training fold {i}/{FOLDS}", flush=True)
        validation, heads, stats, history = fit_partition(
            features, gram, target, train, val
        )
        refit_parity = float(np.max(np.abs(validation[BASELINE] - archived)))
        if max(frozen_parity, refit_parity) > ARCHIVE_SCORE_TOL:
            raise ValueError(
                "Unweighted or frozen baseline differs from archived scores"
            )
        validation[BASELINE] = archived
        convergence.extend({"scope": "archived_val", **row} for row in stats)
        iteration_log.extend({"scope": "archived_val", **row} for row in history)
    scopes.extend(
        (
            ("train_oof", target[train], records[train], oof),
            ("archived_val", target[val], records[val], validation),
        )
    )
    metrics, comparisons, subgroups = evaluate(scopes)
    predictions = []
    for scope, indices, values in (
        ("train_oof", train, oof),
        ("archived_val", val, validation),
    ):
        predictions.extend(
            {
                "scope": scope,
                "slide_id": slides[row],
                "record_num": records[row],
                "fold": fold_ids[row],
                "target": target[row],
                **{name: float(score[i]) for name, score in values.items()},
            }
            for i, row in enumerate(indices)
        )
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".l2-cm5-robust-index-", dir=output.parent) as stage:
        result = Path(stage) / "result"
        result.mkdir(mode=0o700)
        for name, rows in (
            ("metrics.csv", metrics),
            ("comparisons.csv", comparisons),
            ("subgroups.csv", subgroups),
            ("convergence.csv", convergence),
            ("iteration_objectives.csv", iteration_log),
            ("predictions.csv", predictions),
        ):
            write_rows(result / name, rows)
        params = {}
        for name, head in heads.items():
            params.update(
                {f"{name}_weights": head.weights, f"{name}_intercept": head.intercept}
            )
        np.savez(result / "heads.npz", **params)
        manifest = {
            "scope": "record_grouped_oof_and_retrospective_validation",
            "config_sha256": file_digest(config_path),
            "train_slides": counts[0],
            "validation_slides": counts[1],
            "fit_folds": FOLDS,
            "alpha": ALPHA,
            "huber_deltas": DELTAS,
            "primary_delta": DELTAS[0],
            "penalty_match_formula": "alpha * fit_n / sum(final_irls_weights)",
            "objective": "sum(Huber_delta(residual)) + alpha/2 * coefficient_l2_squared",
            "irls_weight_normalization": "none",
            "optimizer_max_iterations": MAX_ITERATIONS,
            "relative_objective_tolerance": OBJECTIVE_TOL,
            "absolute_fit_score_tolerance": SCORE_TOL,
            "normalized_gradient_tolerance": NORMALIZED_GRADIENT_TOL,
            "bootstraps": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "frozen_archive_parity_error": frozen_parity,
            "unweighted_refit_archive_parity_error": refit_parity,
            "elapsed_seconds": perf_counter() - started,
            "artifacts": {p.name: file_digest(p) for p in sorted(result.iterdir())},
        }
        (result / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        result.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    run(args.config, args.workers)


if __name__ == "__main__":
    main()
