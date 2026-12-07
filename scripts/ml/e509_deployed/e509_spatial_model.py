"""Nested P1 spatial residual models on the original CM5 family folds."""

from itertools import combinations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from scripts.ml.fit_magnification_mask_screen import (
    auc_draws, directional_signs, stratified_record_draws,
)


FOLDS = (1, 2, 3, 4, 5)
BLOCKS = ("context", "heterogeneity", "hotspots")
ARMS = (*BLOCKS, *(f"{name}_shuffle" for name in BLOCKS), "within_scale")
ALPHAS = np.array([0.03, 0.1, 0.3, 1.0, 3.0, 10.0])
SEED = 50907
SCREEN_MIN = 0.20
STOP_MAX = 0.15
E36_AUROC = 0.8455894938763465
E36_MAE = 0.16366781988491663


def splits(folds, families):
    if set(folds) != set(FOLDS):
        raise ValueError("Expected the five original folds")
    partitions = {}
    groups = [(f,) for f in FOLDS] + list(combinations(FOLDS, 2))
    for group in groups:
        held = np.flatnonzero(np.isin(folds, group))
        fit = np.flatnonzero(~np.isin(families, families[held]))
        if not len(fit) or not len(held):
            raise ValueError("An original family-purged partition is empty")
        partitions[group] = fit, held
    return partitions


def fit_head(x, gram, y, fit):
    block = gram[np.ix_(fit, fit)]
    column_mean = block.mean(axis=0)
    centered = block - column_mean - column_mean[:, None] + column_mean.mean()
    centered.flat[:: len(fit) + 1] += 100.0
    intercept = float(y[fit].mean())
    dual = cho_solve(cho_factor(centered, lower=True), y[fit] - intercept)
    weights = (x[fit] - x[fit].mean(axis=0)).T @ dual
    return weights, intercept - x[fit].mean(axis=0) @ weights


class Heads:
    def __init__(self, x, y, folds, families):
        self.x, self.y, self.folds, self.families = x, y, folds, families
        self.gram = x @ x.T
        self.cache = {}

    def get(self, rows):
        key = rows.tobytes()
        if key not in self.cache:
            self.cache[key] = fit_head(self.x, self.gram, self.y, rows)
        return self.cache[key]

    def assign(self, fit, held):
        result = {int(row): self.get(fit) for row in held}
        for fold in sorted(set(self.folds[fit])):
            cross_held = fit[self.folds[fit] == fold]
            cross_fit = fit[~np.isin(self.families[fit], self.families[cross_held])]
            if not len(cross_fit) or np.intersect1d(cross_fit, cross_held).size:
                raise ValueError("Window-score cross-fitting lacks fit-side families")
            head = self.get(cross_fit)
            result.update((int(row), head) for row in cross_held)
        if set(result) != set(fit) | set(held):
            raise ValueError("Window-score heads do not cover the partition")
        return result

    def scores(self, assignment, rows):
        return np.array([self.x[row] @ assignment[int(row)][0] + assignment[int(row)][1] for row in rows])


def block_path(x_fit, x_held, score_fit, score_held, y_fit):
    """Fit the part of a regional block unexplained by its cross-fitted base score."""
    if np.isinf(x_fit).any() or np.isinf(x_held).any():
        raise ValueError("An input block contains an infinite feature")
    missing_fit = np.isnan(x_fit)
    missing_held = np.isnan(x_held)
    if missing_fit.any() or missing_held.any():
        # Only undefined Moran coordinates can reach this point.
        means = np.divide(
            np.nansum(x_fit, axis=0), (~missing_fit).sum(axis=0),
            out=np.zeros(x_fit.shape[1]), where=(~missing_fit).any(axis=0),
        )
        x_fit = np.where(missing_fit, means, x_fit)
        x_held = np.where(missing_held, means, x_held)
    design_fit = np.column_stack((np.ones(len(score_fit)), score_fit))
    design_held = np.column_stack((np.ones(len(score_held)), score_held))
    projection = np.linalg.lstsq(design_fit, x_fit, rcond=None)[0]
    z_fit, z_held = x_fit - design_fit @ projection, x_held - design_held @ projection
    spread = z_fit.std(axis=0)
    active = spread > 1e-12
    if not active.any():
        return np.zeros((len(score_held), len(ALPHAS)))
    z_fit, z_held = z_fit[:, active] / spread[active], z_held[:, active] / spread[active]
    gram = z_fit @ z_fit.T
    energy = float(np.trace(gram) / len(score_fit))
    eigenvalues, vectors = eigh(gram / energy, driver="evd", check_finite=False)
    residual = y_fit - score_fit
    projected = vectors.T @ (residual - residual.mean())
    dual = vectors @ (projected[:, None] / (np.maximum(eigenvalues, 0)[:, None] + ALPHAS))
    return (z_held @ z_fit.T / energy) @ dual


def evaluate_partition(heads, blocks, fit, held):
    assignment = heads.assign(fit, held)
    base_fit = heads.scores(assignment, fit)
    base_held = heads.scores(assignment, held)
    design_fit, design_held = blocks(fit, held, assignment)
    return base_held, {
        name: block_path(design_fit[name], design_held[name], base_fit, base_held, heads.y[fit])
        for name in ARMS
    }


def correlation(correction, residual):
    if np.ptp(correction) == 0 or np.ptp(residual) == 0:
        return None
    return float(spearmanr(correction, residual).statistic)


def fit_outer_choices(parts, y, folds, source):
    size = len(y)
    inner_base = {fold: np.full(size, np.nan) for fold in FOLDS}
    inner_block = {
        fold: {arm: np.full((size, len(ALPHAS)), np.nan) for arm in ARMS}
        for fold in FOLDS
    }
    for pair in combinations(FOLDS, 2):
        fit, held = parts[pair]
        base, corrections = source(pair, fit, held)
        for outer, inner in (pair, pair[::-1]):
            eligible = (folds[held] == inner) & np.isin(held, parts[(outer,)][0])
            rows = held[eligible]
            inner_base[outer][rows] = base[eligible]
            for arm in ARMS:
                inner_block[outer][arm][rows] = corrections[arm][eligible]
    choices = {}
    for fold in FOLDS:
        fit, _ = parts[(fold,)]
        residual = y[fit] - inner_base[fold][fit]
        if not np.isfinite(residual).all():
            raise ValueError("Inner baseline predictions do not cover the outer fitting rows")
        results = {}
        for arm in ARMS:
            correction = inner_block[fold][arm][fit]
            if not np.isfinite(correction).all():
                raise ValueError("Inner candidate predictions do not cover the outer fitting rows")
            errors = np.abs(residual[:, None] - correction).mean(axis=0)
            selected = len(ALPHAS) - 1 - int(np.argmin(errors[::-1]))
            results[arm] = {
                "alpha_index": selected,
                "alpha": float(ALPHAS[selected]),
                "rho": correlation(correction[:, selected], residual),
            }
        real_rho = {name: results[name]["rho"] for name in BLOCKS}
        def beats_null(name):
            real, shuffled = real_rho[name], results[f"{name}_shuffle"]["rho"]
            return real is not None and shuffled is not None and real > shuffled
        eligible = [
            name for name in BLOCKS
            if real_rho[name] is not None and real_rho[name] >= SCREEN_MIN and beats_null(name)
        ]
        candidate = max(eligible, key=real_rho.get) if eligible else None
        stopped = all(
            (value is None or value < STOP_MAX) and not beats_null(name)
            for name, value in real_rho.items()
        )
        choices[fold] = {
            "selected": candidate,
            "screen": "pass" if candidate else "stop" if stopped else "inconclusive",
            "models": results,
        }
    return choices


def make_report(y, families, scores):
    sign = y >= 0
    draws = stratified_record_draws(sign, families, 2000, SEED)
    baseline_name = "raw_l2_cm5_alpha100"
    point = {
        name: {"auroc": float(roc_auc_score(sign, score)), "index_mae": float(np.abs(y - score).mean())}
        for name, score in scores.items()
    }
    boot = {name: auc_draws(sign, score, draws) for name, score in scores.items()}

    def contrast(candidate, baseline):
        new, old = scores[candidate], scores[baseline]
        error = np.abs(y - new) - np.abs(y - old)
        return {
            "delta_auroc": point[candidate]["auroc"] - point[baseline]["auroc"],
            "delta_auroc_ci": np.quantile(boot[candidate] - boot[baseline], [0.025, 0.975]).tolist(),
            "delta_mae": float(error.mean()),
            "delta_mae_ci": np.quantile([error[d].mean() for d in draws], [0.025, 0.975]).tolist(),
            "directional_signs": directional_signs(y, old, new),
        }

    values = {
        name: value if name == baseline_name else value | contrast(name, baseline_name)
        for name, value in point.items()
    }
    controlled = {
        f"{name}_vs_{control}": contrast(name, control)
        for name in BLOCKS
        for control in (f"{name}_shuffle", "within_scale")
    }
    for control in ("screen_selected_shuffle", "screen_selected_within_scale"):
        controlled[f"screen_selected_vs_{control}"] = contrast("screen_selected", control)
    picked = values["screen_selected"]
    go = (
        picked["delta_auroc"] >= 0.005 and picked["delta_auroc_ci"][0] > 0
        and picked["delta_mae"] < 0 and picked["auroc"] >= E36_AUROC
        and picked["index_mae"] <= E36_MAE
    )
    return {
        "arm_metrics": values,
        "controlled_contrasts": controlled,
        "e36_registered_point_reference": {"auroc": E36_AUROC, "index_mae": E36_MAE},
        "passes_development_gate": bool(go),
    }
