"""Select a CM5 linear head and decision cutoff on grouped training predictions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import numpy as np
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score

from preprocessing.slide_statistics import write_json
from scripts.ml.screen_l3_context import fit_model, write_csv


if TYPE_CHECKING:
    from pathlib import Path


PENALTIES = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03)
DEFAULT_CUTOFF = 0.5
MAX_RECALL_DROP = 0.02
BOOTSTRAP_ROUNDS = 2000
BOOTSTRAP_SEED = 1


class DevelopmentData(Protocol):
    x: np.ndarray
    labels: np.ndarray
    index: np.ndarray
    ids: np.ndarray
    records: np.ndarray
    train: np.ndarray
    val: np.ndarray
    folds: tuple[tuple[np.ndarray, np.ndarray], ...]
    frozen_p: np.ndarray


def _select_cutoff(labels: np.ndarray, probabilities: np.ndarray) -> float:
    """Maximize balanced accuracy, then prefer proximity to 0.5 and specificity."""
    # Each attainable decision pattern starts at a score or just above it. Including
    # both boundaries and 0.5 lets the tie-break choose the nearest valid cutoff.
    candidates = np.unique(
        np.concatenate(
            (
                [0.0, DEFAULT_CUTOFF, 1.0],
                probabilities,
                np.nextafter(probabilities, np.inf),
            )
        )
    )
    candidates = candidates[candidates <= 1.0]
    order = np.argsort(probabilities)
    below = probabilities[order].searchsorted(candidates, side="left")
    positives_below = np.concatenate(([0], np.cumsum(labels[order] == 1)))
    n_positive = positives_below[-1]
    n_negative = len(labels) - n_positive
    tp = n_positive - positives_below[below]
    tn = below - positives_below[below]
    # The integer numerator avoids treating equal balanced accuracies as unequal
    # because of floating-point addition. The denominator is fixed across cutoffs.
    objective = tp * n_negative + tn * n_positive
    rank = np.lexsort(
        (-candidates, -tn, np.abs(candidates - DEFAULT_CUTOFF), -objective)
    )
    return float(candidates[rank[0]])


def _cross_validate(data: DevelopmentData):
    oof = np.full((len(PENALTIES), len(data.labels)), np.nan)
    fold_id = np.full(len(data.labels), -1, dtype=int)
    cv_rows = []
    for number, (fit, holdout) in enumerate(data.folds):
        if np.any(fold_id[holdout] != -1):
            raise ValueError("Training fold holdouts overlap")
        fold_id[holdout] = number
        fit_x, fit_y = data.x[fit], data.labels[fit]
        holdout_x, holdout_y = data.x[holdout], data.labels[holdout]
        for candidate, penalty in enumerate(PENALTIES):
            scaler, model = fit_model(fit_x, fit_y, penalty)
            probabilities = model.predict_proba(scaler.transform(holdout_x))[:, 1]
            oof[candidate, holdout] = probabilities
            fold_score = balanced_accuracy_score(
                holdout_y, probabilities >= DEFAULT_CUTOFF
            )
            cv_rows.append((penalty, number, float(fold_score)))
    if np.any(fold_id[data.train] == -1) or np.any(fold_id[data.val] != -1):
        raise ValueError("Out-of-fold predictions must cover training only")
    y = data.labels[data.train]
    training_oof = oof[:, data.train]
    scores = [
        float(balanced_accuracy_score(y, p >= DEFAULT_CUTOFF)) for p in training_oof
    ]
    selected = int(
        np.argmax(scores)
    )  # PENALTIES is ascending, so ties favor smaller C.
    return PENALTIES[selected], training_oof, scores, selected, cv_rows, fold_id


def _metrics(y: np.ndarray, p: np.ndarray, decision: np.ndarray) -> dict:
    a, b = y == 1, y == 0
    miss_a, miss_b = a & ~decision, b & decision
    a_recall = float(decision[a].mean()) if a.any() else None
    b_recall = float((~decision[b]).mean()) if b.any() else None
    both_classes = a_recall is not None and b_recall is not None
    return {
        "slides": len(y),
        "A_recall": a_recall,
        "B_recall": b_recall,
        "balanced_accuracy": (a_recall + b_recall) / 2 if both_classes else None,
        "AUROC": float(roc_auc_score(y, p)) if both_classes else None,
        "Brier": float(brier_score_loss(y, p)) if len(y) else None,
        "A_to_B": int(miss_a.sum()),
        "B_to_A": int(miss_b.sum()),
    }


def _paired(
    y: np.ndarray, decisions: dict[str, np.ndarray], records: np.ndarray
) -> dict:
    # Resample whole records using the same draws for both refit operating points.
    groups = [np.flatnonzero(records == record) for record in np.unique(records)]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = [
        np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        for _ in range(BOOTSTRAP_ROUNDS)
    ]
    draws = [rows for rows in draws if np.unique(y[rows]).size == 2]
    frozen_correct = decisions["frozen_m3_s1"] == y
    output = {}
    for name in ("refit_at_0.5", "refit_at_locked_cutoff"):
        delta = (decisions[name] == y).astype(int) - frozen_correct

        def balanced_gain(rows: np.ndarray, changes: np.ndarray = delta) -> float:
            labels = y[rows]
            return float(
                (changes[rows][labels == 0].mean() + changes[rows][labels == 1].mean())
                / 2
            )

        interval = np.quantile([balanced_gain(rows) for rows in draws], (0.025, 0.975))
        a_recall_delta = float(delta[y == 1].mean())
        b_recall_delta = float(delta[y == 0].mean())
        output[name] = {
            "balanced_accuracy_delta": balanced_gain(np.arange(len(y))),
            "record_bootstrap_95": interval.tolist(),
            "valid_bootstrap_draws": len(draws),
            "A_recall_delta": a_recall_delta,
            "B_recall_delta": b_recall_delta,
            "recall_guardrail_passed": min(a_recall_delta, b_recall_delta)
            >= -MAX_RECALL_DROP,
            "fixed": int((delta > 0).sum()),
            "introduced": int((delta < 0).sum()),
        }
    return output


def _validation(
    data: DevelopmentData, p: np.ndarray, cutoff: float
) -> tuple[dict, dict, dict]:
    y = data.labels[data.val]
    margin = np.abs(data.index[data.val])
    probabilities = {
        "frozen_m3_s1": data.frozen_p,
        "refit_at_0.5": p,
        "refit_at_locked_cutoff": p,
    }
    decisions = {
        "frozen_m3_s1": data.frozen_p >= DEFAULT_CUTOFF,
        "refit_at_0.5": p >= DEFAULT_CUTOFF,
        "refit_at_locked_cutoff": p >= cutoff,
    }
    strata = {
        "all": np.ones(len(y), dtype=bool),
        "below_0.15": margin < 0.15,
        "0.15_to_0.30": (margin >= 0.15) & (margin < 0.30),
        "at_least_0.30": margin >= 0.30,
    }
    scores = {}
    for stratum, use in strata.items():
        ref = decisions["frozen_m3_s1"][use] == y[use]
        rows = {}
        for name, vector in probabilities.items():
            decision = decisions[name][use]
            row = _metrics(y[use], vector[use], decision)
            correct = decision == y[use]
            row["fixed"] = int((~ref & correct).sum())
            row["introduced"] = int((ref & ~correct).sum())
            rows[name] = row
        scores[stratum] = rows
    return scores, _paired(y, decisions, data.records[data.val]), decisions


def _write_report(path: Path, result: dict) -> None:
    lines = [
        "# CM5 regularization and decision cutoff",
        "",
        f"Selected `C={result['chosen_C']:g}` and cutoff `{result['locked_cutoff']:.17g}` using grouped out-of-fold training predictions.",
        "",
        "| Model | Balanced accuracy | A recall | B recall | AUROC | Brier |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in result["validation"]["all"].items():
        lines.append(
            f"| {name.replace('_', ' ')} | {row['balanced_accuracy']:.2%} | {row['A_recall']:.2%} | "
            f"{row['B_recall']:.2%} | {row['AUROC']:.4f} | {row['Brier']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Paired balanced-accuracy change against frozen M3-S1 with 95% record-bootstrap intervals.",
            "",
        ]
    )
    for name, row in result["paired_validation"].items():
        lo, hi = row["record_bootstrap_95"]
        guardrail = "passed" if row["recall_guardrail_passed"] else "failed"
        lines.append(
            f"- {name.replace('_', ' ')} {100 * row['balanced_accuracy_delta']:+.2f} pp "
            f"({100 * lo:+.2f} to {100 * hi:+.2f} pp), {row['fixed']} fixed and "
            f"{row['introduced']} introduced. Recall guardrail {guardrail}."
        )
    lines.extend(
        [
            "",
            "The recorded-index strata and per-slide predictions are in `results.json` and `validation_predictions.csv`.",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def run_regularization(data: DevelopmentData, output: Path) -> dict:
    """Fit candidate heads, lock the C and cutoff, and evaluate the frozen validation roster."""
    penalty, oof, cv_scores, chosen, cv_rows, fold_id = _cross_validate(data)
    cutoff = _select_cutoff(data.labels[data.train], oof[chosen])
    scaler, model = fit_model(data.x[data.train], data.labels[data.train], penalty)
    p = model.predict_proba(scaler.transform(data.x[data.val]))[:, 1]
    scores, paired, decisions = _validation(data, p, cutoff)

    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_csv(
        output / "training_cv.csv", ["C", "fold", "balanced_accuracy_at_0.5"], cv_rows
    )
    write_csv(
        output / "oof_predictions.csv",
        [
            "slide_id",
            "record_num",
            "fold",
            "label",
            "recorded_index",
            "p_selected",
            *[f"p_C_{c:g}" for c in PENALTIES],
        ],
        (
            (
                data.ids[i],
                data.records[i],
                fold_id[i],
                data.labels[i],
                data.index[i],
                oof[chosen, j],
                *oof[:, j],
            )
            for j, i in enumerate(data.train)
        ),
    )
    write_csv(
        output / "validation_predictions.csv",
        [
            "slide_id",
            "record_num",
            "label",
            "recorded_index",
            "frozen_p",
            "refit_p",
            *decisions,
        ],
        (
            (
                data.ids[i],
                data.records[i],
                data.labels[i],
                data.index[i],
                data.frozen_p[j],
                p[j],
                *(int(vector[j]) for vector in decisions.values()),
            )
            for j, i in enumerate(data.val)
        ),
    )
    np.savez_compressed(
        output / "model.npz",
        center=scaler.mean_,
        scale=scaler.scale_,
        weight=model.coef_[0],
        bias=model.intercept_[0],
        C=penalty,
        cutoff=cutoff,
    )
    result = {
        "chosen_C": penalty,
        "locked_cutoff": cutoff,
        "cutoff_tie_break": "nearest to 0.5, then higher specificity, then higher cutoff",
        "C_selection_metric": "pooled grouped OOF balanced accuracy at 0.5",
        "C_tie_break": "smaller C",
        "oof_balanced_accuracy_at_0.5_by_C": dict(
            zip(map(str, PENALTIES), cv_scores, strict=True)
        ),
        "oof_selected_balanced_accuracy_at_locked_cutoff": float(
            balanced_accuracy_score(data.labels[data.train], oof[chosen] >= cutoff)
        ),
        "recall_guardrail_max_drop": MAX_RECALL_DROP,
        "fit_count": len(cv_rows) + 1,
        "train_slides": len(data.train),
        "validation_slides": len(data.val),
        "validation": scores,
        "paired_validation": paired,
    }
    write_json(output / "results.json", result)
    _write_report(output / "report.md", result)
    return result
