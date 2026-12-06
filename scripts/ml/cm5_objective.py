"""Compare training objectives on the frozen L3 CM5 slide means."""

from __future__ import annotations

import csv
import json
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import expit
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


if TYPE_CHECKING:
    from pathlib import Path


RIDGE_ALPHAS = (1, 10, 100, 1_000, 10_000)
JOINT_WEIGHTS = (0.0, 0.25, 1.0)
JOINT_SEEDS = (1, 2, 3)
JOINT_HIDDEN = 32
JOINT_DROPOUT = 0.2
JOINT_EPOCHS = 50
JOINT_BATCH = 128
JOINT_LR = 0.001
JOINT_WEIGHT_DECAY = 0.01


def _mean(values: np.ndarray) -> float | None:
    return float(np.mean(values)) if values.size else None


def _classification(y, scores, threshold, probabilities=None):
    pred = scores >= threshold
    class_a, class_b = y == 1, y == 0
    a, b = _mean(pred[class_a]), _mean(~pred[class_b])
    return {
        "slides": len(y),
        "A_recall": a,
        "B_recall": b,
        "balanced_accuracy": (a + b) / 2 if a is not None and b is not None else None,
        "AUROC": float(roc_auc_score(y, scores))
        if a is not None and b is not None
        else None,
        "Brier": _mean((probabilities - y) ** 2) if probabilities is not None else None,
        "A_to_B": int((class_a & ~pred).sum()),
        "B_to_A": int((class_b & pred).sum()),
    }


def _index_metrics(actual, predicted):
    errors = predicted - actual
    return {
        "MAE": _mean(np.abs(errors)),
        "RMSE": float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
    }


def _paired(y, records, current, baseline):
    difference = (current == y).astype(int) - (baseline == y)
    result = {
        "fixed": int((difference > 0).sum()),
        "introduced": int((difference < 0).sum()),
        "balanced_accuracy_delta": None,
        "record_bootstrap_95": None,
    }
    class_a, class_b = y == 1, y == 0
    if not class_a.any() or not class_b.any():
        return result
    result["balanced_accuracy_delta"] = float(
        (difference[class_a].mean() + difference[class_b].mean()) / 2
    )
    unique, group = np.unique(records, return_inverse=True)
    labels = (class_a, class_b)
    counts = np.stack(
        [np.bincount(group[mask], minlength=len(unique)) for mask in labels]
    )
    gains = np.stack(
        [
            np.bincount(group[mask], weights=difference[mask], minlength=len(unique))
            for mask in labels
        ]
    )
    draws = np.random.default_rng(42).integers(len(unique), size=(2_000, len(unique)))
    sizes = counts[:, draws].sum(axis=2)
    valid = (sizes > 0).all(axis=0)
    if valid.any():
        estimates = (gains[:, draws].sum(axis=2)[:, valid] / sizes[:, valid]).mean(
            axis=0
        )
        result["record_bootstrap_95"] = np.quantile(estimates, [0.025, 0.975]).tolist()
    return result


def _validation(data, scores, index_predictions, comparisons):
    """Score the fixed validation roster, including paired index-margin checks."""
    val = data.val
    y, actual, records = data.labels[val], data.index[val], data.records[val]
    margin = np.abs(actual)
    strata = {
        "all": np.ones(len(y), dtype=bool),
        "below_0.15": margin < 0.15,
        "0.15_to_0.30": (margin >= 0.15) & (margin < 0.30),
        "at_least_0.30": margin >= 0.30,
    }
    metrics, paired = {}, {}
    for bucket, keep in strata.items():
        metrics[bucket] = {}
        for name, (values, threshold, is_probability) in scores.items():
            selected = values[keep]
            metrics[bucket][name] = _classification(
                y[keep], selected, threshold, selected if is_probability else None
            )
            if name in index_predictions:
                metrics[bucket][name].update(
                    _index_metrics(actual[keep], index_predictions[name][keep])
                )
        paired[bucket] = {}
        for current, baseline in comparisons:
            a_score, a_cutoff, _ = scores[current]
            b_score, b_cutoff, _ = scores[baseline]
            paired[bucket][f"{current}_minus_{baseline}"] = _paired(
                y[keep],
                records[keep],
                a_score[keep] >= a_cutoff,
                b_score[keep] >= b_cutoff,
            )
    return metrics, paired


def _csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(rows)


def _report(output, title, result):
    def display(value, fmt):
        return "—" if value is None else format(value, fmt)

    lines = [
        f"# {title}",
        "",
        f"{result['fits']} fits on the frozen CM5 features.",
        "",
        "| Validation model | Balanced accuracy | A recall | B recall | AUROC | Index MAE | Index RMSE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, metrics in result["validation"]["all"].items():
        cells = [
            display(metrics["balanced_accuracy"], ".2%"),
            display(metrics["A_recall"], ".2%"),
            display(metrics["B_recall"], ".2%"),
            display(metrics["AUROC"], ".4f"),
            display(metrics.get("MAE"), ".4f"),
            display(metrics.get("RMSE"), ".4f"),
        ]
        lines.append("| " + " | ".join([arm, *cells]) + " |")
    lines.extend(["", "Paired balanced-accuracy change by recorded-index margin.", ""])
    for bucket, pairs in result["paired_validation"].items():
        for comparison, row in pairs.items():
            effect = display(row["balanced_accuracy_delta"], "+.2%")
            lo_hi = row["record_bootstrap_95"]
            interval = (
                f" ({lo_hi[0]:+.2%} to {lo_hi[1]:+.2%}, 95% record bootstrap)"
                if lo_hi
                else ""
            )
            lines.append(
                f"- {bucket}, {comparison.replace('_', ' ')} {effect}{interval}, "
                f"{row['fixed']} fixed and {row['introduced']} introduced."
            )
    lines.extend(
        [
            "",
            "See `results.json` for training selection, strata, and per-seed metrics if applicable.",
        ]
    )
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def run_ridge(data, output: Path):
    """Select a ridge penalty by pooled OOF index MAE and refit on all training slides."""
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    train, val = data.train, data.val
    oof = np.full((len(RIDGE_ALPHAS), len(data.ids)), np.nan)
    fold_ids = np.full(len(data.ids), -1)
    for fold, (fit, holdout) in enumerate(data.folds):
        scaler = StandardScaler().fit(data.x[fit])
        x = scaler.transform(data.x[fit]).astype(np.float64, copy=False)
        z = scaler.transform(data.x[holdout]).astype(np.float64, copy=False)
        fold_ids[holdout] = fold
        for i, alpha in enumerate(RIDGE_ALPHAS):
            model = Ridge(alpha=alpha, solver="cholesky").fit(x, data.index[fit])
            oof[i, holdout] = model.predict(z)
    if not np.isfinite(oof[:, train]).all() or np.isfinite(oof[:, val]).any():
        raise ValueError(
            "Ridge OOF predictions do not match the frozen training partition"
        )
    mae = np.abs(oof[:, train] - data.index[train]).mean(axis=1)
    best = int(mae.argmin())
    alpha = RIDGE_ALPHAS[best]
    scaler = StandardScaler().fit(data.x[train])
    x = scaler.transform(data.x[train]).astype(np.float64, copy=False)
    z = scaler.transform(data.x[val]).astype(np.float64, copy=False)
    model = Ridge(alpha=alpha, solver="cholesky").fit(x, data.index[train])
    pred = model.predict(z)
    scores = {"frozen": (data.frozen_p, 0.5, True), "ridge": (pred, 0.0, False)}
    metrics, paired = _validation(data, scores, {"ridge": pred}, [("ridge", "frozen")])
    np.savez_compressed(
        output / "ridge_model.npz",
        alpha=alpha,
        center=scaler.mean_,
        scale=scaler.scale_,
        weight=model.coef_,
        bias=model.intercept_,
    )
    _csv(
        output / "oof_predictions.csv",
        ["slide_id", "label", "recorded_index", "fold", "alpha", "prediction_index"],
        (
            (
                data.ids[row],
                data.labels[row],
                data.index[row],
                fold_ids[row],
                a,
                oof[i, row],
            )
            for i, a in enumerate(RIDGE_ALPHAS)
            for row in train
        ),
    )
    _csv(
        output / "validation_predictions.csv",
        [
            "slide_id",
            "label",
            "recorded_index",
            "frozen_p",
            "prediction_index",
            "prediction_type",
        ],
        (
            (
                data.ids[row],
                data.labels[row],
                data.index[row],
                data.frozen_p[i],
                pred[i],
                int(pred[i] >= 0),
            )
            for i, row in enumerate(val)
        ),
    )
    result = {
        "fits": len(RIDGE_ALPHAS) * len(data.folds) + 1,
        "selected_alpha": alpha,
        "selection_metric": "pooled OOF index MAE",
        "oof_mae": {str(a): float(m) for a, m in zip(RIDGE_ALPHAS, mae, strict=True)},
        "validation": metrics,
        "paired_validation": paired,
    }
    _report(output, "CM5 continuous-index ridge comparison", result)
    return result


def _joint_data(torch, data, fit, evaluate):
    scaler = StandardScaler().fit(data.x[fit])
    x = torch.from_numpy(scaler.transform(data.x[fit]).astype(np.float32, copy=False))
    z = torch.from_numpy(
        scaler.transform(data.x[evaluate]).astype(np.float32, copy=False)
    )
    index = data.index[fit]
    center, scale = float(index.mean()), float(index.std()) or 1.0
    labels = torch.from_numpy(
        np.column_stack([data.labels[fit], (index - center) / scale]).astype(np.float32)
    )
    return x, z, labels, scaler, center, scale


def _fit_joint(torch, x, labels, z, weight, seed):
    # Match model initialization, batch order and dropout across each paired weight/seed.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = torch.nn.Sequential(
            torch.nn.Linear(x.shape[1], JOINT_HIDDEN),
            torch.nn.GELU(),
            torch.nn.Dropout(JOINT_DROPOUT),
            torch.nn.Linear(JOINT_HIDDEN, 2),
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=JOINT_LR, weight_decay=JOINT_WEIGHT_DECAY
        )
        order = torch.Generator().manual_seed(seed)
        for _ in range(JOINT_EPOCHS):
            for rows in torch.randperm(len(x), generator=order).split(JOINT_BATCH):
                prediction = model(x[rows])
                truth = labels[rows]
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    prediction[:, 0], truth[:, 0]
                )
                loss = loss + weight * torch.nn.functional.mse_loss(
                    prediction[:, 1], truth[:, 1]
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        model.eval()
        with torch.no_grad():
            raw = model(z).numpy()
        if not np.isfinite(raw).all():
            raise ValueError(
                f"Non-finite joint-model prediction for weight {weight} and seed {seed}"
            )
        return model, raw


def run_joint(data, output: Path):
    """Compare equal-capacity BCE-only and joint heads on the same CM5 features."""
    import torch

    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    train, val = data.train, data.val
    shape = (len(JOINT_WEIGHTS), len(JOINT_SEEDS), len(data.ids))
    oof_p, oof_index = np.full(shape, np.nan), np.full(shape, np.nan)
    fold_ids = np.full(len(data.ids), -1)
    for fold, (fit, holdout) in enumerate(data.folds):
        x, z, labels, _, center, scale = _joint_data(torch, data, fit, holdout)
        fold_ids[holdout] = fold
        for i, weight in enumerate(JOINT_WEIGHTS):
            for j, seed in enumerate(JOINT_SEEDS):
                _, pred = _fit_joint(torch, x, labels, z, weight, seed)
                oof_p[i, j, holdout] = expit(pred[:, 0])
                if weight:
                    oof_index[i, j, holdout] = pred[:, 1] * scale + center
    if not np.isfinite(oof_p[:, :, train]).all() or np.isfinite(oof_p[:, :, val]).any():
        raise ValueError(
            "Joint OOF predictions do not match the frozen training partition"
        )
    training_probabilities = oof_p[:, :, train].mean(axis=1)
    training_ba = [
        _classification(data.labels[train], pred, 0.5)["balanced_accuracy"]
        for pred in training_probabilities
    ]
    best = 1 + int(np.argmax(training_ba[1:]))
    selected_weight = JOINT_WEIGHTS[best]
    x, z, labels, scaler, center, scale = _joint_data(torch, data, train, val)
    chosen = {"BCE": 0.0, "joint": selected_weight}
    scores = {"frozen": (data.frozen_p, 0.5, True)}
    index_predictions, final_rows, seed_metrics = {}, [], {}
    bundle = {
        "center": scaler.mean_,
        "scale": scaler.scale_,
        "index_center": center,
        "index_scale": scale,
    }
    for arm, weight in chosen.items():
        arm_p, arm_index = [], []
        seed_metrics[arm] = {}
        for seed in JOINT_SEEDS:
            model, raw = _fit_joint(torch, x, labels, z, weight, seed)
            probabilities = expit(raw[:, 0])
            predicted_index = raw[:, 1] * scale + center if weight else None
            arm_p.append(probabilities)
            if predicted_index is not None:
                arm_index.append(predicted_index)
            seed_metrics[arm][str(seed)] = _classification(
                data.labels[val], probabilities, 0.5, probabilities
            )
            if predicted_index is not None:
                seed_metrics[arm][str(seed)].update(
                    _index_metrics(data.index[val], predicted_index)
                )
            bundle.update(
                {
                    f"{arm}_{seed}_{k}": v.detach().numpy()
                    for k, v in model.state_dict().items()
                }
            )
            final_rows.extend(
                (
                    arm,
                    seed,
                    row,
                    probabilities[j],
                    predicted_index[j] if predicted_index is not None else None,
                )
                for j, row in enumerate(val)
            )
        ensemble_p = np.mean(arm_p, axis=0)
        scores[arm] = (ensemble_p, 0.5, True)
        if arm_index:
            index_predictions[arm] = np.mean(arm_index, axis=0)
        final_rows.extend(
            (
                arm,
                "ensemble",
                row,
                ensemble_p[j],
                index_predictions[arm][j] if arm in index_predictions else None,
            )
            for j, row in enumerate(val)
        )
    metrics, paired = _validation(
        data,
        scores,
        index_predictions,
        [("joint", "BCE"), ("joint", "frozen"), ("BCE", "frozen")],
    )
    np.savez_compressed(output / "joint_models.npz", **bundle)
    _csv(
        output / "oof_predictions.csv",
        [
            "slide_id",
            "label",
            "recorded_index",
            "fold",
            "weight",
            "seed",
            "p_A",
            "prediction_index",
        ],
        (
            (
                data.ids[row],
                data.labels[row],
                data.index[row],
                fold_ids[row],
                weight,
                seed,
                oof_p[i, j, row],
                oof_index[i, j, row] if weight else None,
            )
            for i, weight in enumerate(JOINT_WEIGHTS)
            for j, seed in enumerate(JOINT_SEEDS)
            for row in train
        ),
    )
    frozen = dict(zip(val, data.frozen_p, strict=True))
    _csv(
        output / "validation_predictions.csv",
        [
            "arm",
            "seed",
            "slide_id",
            "label",
            "recorded_index",
            "frozen_p",
            "p_A",
            "prediction_index",
        ],
        (
            (
                arm,
                seed,
                data.ids[row],
                data.labels[row],
                data.index[row],
                frozen[row],
                prob,
                index,
            )
            for arm, seed, row, prob, index in final_rows
        ),
    )
    result = {
        "fits": len(JOINT_WEIGHTS) * len(JOINT_SEEDS) * len(data.folds)
        + len(chosen) * len(JOINT_SEEDS),
        "selected_joint_weight": selected_weight,
        "selection_metric": "pooled OOF balanced accuracy of the seed ensemble at p_A=0.5",
        "oof_balanced_accuracy": {
            str(w): value for w, value in zip(JOINT_WEIGHTS, training_ba, strict=True)
        },
        "settings": {
            "seeds": JOINT_SEEDS,
            "epochs": JOINT_EPOCHS,
            "batch_size": JOINT_BATCH,
            "hidden_width": JOINT_HIDDEN,
            "dropout": JOINT_DROPOUT,
            "optimizer": "AdamW",
            "learning_rate": JOINT_LR,
            "weight_decay": JOINT_WEIGHT_DECAY,
        },
        "validation": metrics,
        "paired_validation": paired,
        "validation_by_seed": seed_metrics,
    }
    _report(output, "CM5 matched BCE and joint-objective comparison", result)
    return result
