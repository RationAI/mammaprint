"""Measure how much the predicted index varies across one slide (E663, CPU).

The assay reads RNA from one piece of the tumour; the model averages the whole
section. If different parts of a section would receive clearly different
predictions, part of the remaining error may come from which part was assayed,
and slides that disagree with themselves should be less reliable.

The E563 ridge is linear, so a region's prediction is the average of its tile
scores. Every development bag is streamed once and scored with a ridge that never
saw the slide. Each slide is cut along its principal axis into halves, and each
half again into quarters. The squared deviation of a part from the slide score is
compared with its exact expectation for a random part of the same size, so tile
sampling noise is not mistaken for spatial heterogeneity.

Two questions, both answered on out-of-fold training scores and then on archived
validation:

1. What share of the mean squared error could region choice explain?
2. Does ``|score| / sqrt(a + b * disagreement)`` choose which slides to answer
   better than ``|score|``? ``a`` and ``b`` are fitted without the assessed slide.

The test split is never listed or read.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from preprocessing.slide_statistics import _matrix, write_json
from scripts.ml import e595_ridge_core as core
from scripts.ml.e563_residual_core import Development, load_development, ridge_head
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import coordinates


EXPERIMENT = "E663"
MIN_TILES = 16
MEAN_TOL = 1e-6
SCORE_TOL = 1e-3
WORKERS = 4
COVERAGES = (0.30, 0.45, 0.60, 0.75)
PRIMARY_COVERAGE = 0.45
MIN_SHARE = 0.05


# ------------------------------------------------------------------ one slide


def spatial_parts(xy: np.ndarray) -> list[np.ndarray]:
    """Four contiguous quarters: two halves on the principal axis, each cut across it.

    Halves are parts 0+1 and 2+3. Ties are broken by coordinate, so the split does
    not depend on tile order.
    """
    centred = xy - xy.mean(axis=0)
    _, axes = np.linalg.eigh(centred.T @ centred)
    first, second = centred @ axes[:, 1], centred @ axes[:, 0]
    order = np.lexsort((xy[:, 1], xy[:, 0], np.round(first, 6)))
    return [
        quarter
        for half in np.array_split(order, 2)
        for quarter in np.array_split(
            half[np.lexsort((xy[half, 1], xy[half, 0], np.round(second[half], 6)))], 2
        )
    ]


def disagreement(scores: np.ndarray, xy: np.ndarray) -> dict[str, float]:
    """Mean squared deviation of parts from the slide, observed and by chance."""
    n, mean = len(scores), scores.mean()
    if n < MIN_TILES:
        return dict.fromkeys(("half", "quarter", "half_chance", "quarter_chance"), np.nan)  # fmt: skip
    quarters = spatial_parts(xy)
    halves = [np.concatenate(quarters[:2]), np.concatenate(quarters[2:])]
    result = {}
    for name, parts in (("half", halves), ("quarter", quarters)):
        sizes = np.array([len(p) for p in parts])
        deviations = np.array([scores[p].mean() - mean for p in parts])
        result[name] = float(np.mean(deviations**2))
        # Variance of the mean of m of n tiles drawn without replacement.
        result[f"{name}_chance"] = float(
            np.mean(scores.var(ddof=1) / sizes * (1 - sizes / n))
        )
    return result


def heads(dev: Development) -> tuple[np.ndarray, np.ndarray]:
    """Held-out ridge weight and intercept of every development slide."""
    weights = np.empty((len(dev.ids), dev.features.shape[1]))
    intercepts = np.empty(len(dev.ids))
    folds = core.cross_validation(dev.train, dev.folds, dev.families, dev.target)
    fit_all = core.purged_indices(dev.families, dev.train, dev.val)
    for fit, assess in [*((f, a) for _, f, a in folds), (fit_all, dev.val)]:
        weights[assess], intercepts[assess] = ridge_head(dev.features, dev.target, fit)
    return weights, intercepts


def stream(config: dict, dev: Development, scratch: Path) -> tuple[dict, dict]:
    """One pass over the published bags; full means must equal the E563 means."""
    core.refuse_unpublished({"h1_residual90": config["archive"]})
    roster = load_reference_roster(config)
    archives, receipts = core.open_archives(config["archive"], roster)
    weights, intercepts = heads(dev)

    def one(i: int) -> tuple[float, float, dict]:
        slide = str(dev.ids[i])
        table = archives[roster[slide]["split"]].table(
            slide, scratch, ["x", "y", "embedding"]
        )
        core.check_embedding_schema(table.schema, dev.features.shape[1])
        xy = coordinates(table, core.STRIDE, "E563 bag")
        x = _matrix(table["embedding"].combine_chunks(), dev.features.shape[1])
        error = np.abs(x.mean(axis=0, dtype=np.float64) - dev.features[i]).max()
        if len(x) != dev.counts[i] or error > MEAN_TOL:
            raise ValueError("A streamed bag does not reproduce its E563 mean")
        scores = x @ weights[i] + intercepts[i]
        return float(scores.mean()), float(error), disagreement(scores, xy)

    with ThreadPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(one, range(len(dev.ids))))
    columns = {key: np.array([row[2][key] for row in rows]) for key in rows[0][2]}
    columns["score"] = np.array([row[0] for row in rows])
    receipts["mean_max_abs_difference"] = max(row[1] for row in rows)
    return columns, receipts


# ------------------------------------------------------------------ analysis


def error_model(squared_error: np.ndarray, spread: np.ndarray) -> tuple[float, float]:
    """Nonnegative ``a + b * spread`` for the expected squared error."""
    from scipy.optimize import nnls

    design = np.column_stack((np.ones(len(spread)), spread))
    (a, b), _ = nnls(design, squared_error)
    return float(a), float(b)


def errors_at(wrong: np.ndarray, confidence: np.ndarray, coverage: float) -> float:
    """Wrong-sign rate among the most confident ``coverage`` of slides."""
    keep = np.argsort(-confidence, kind="stable")[: round(coverage * len(wrong))]
    return float(wrong[keep].mean())


def deferral(
    target: np.ndarray, score: np.ndarray, adjusted: np.ndarray, families: np.ndarray
) -> dict:
    """Paired wrong-sign rate, disagreement-adjusted confidence minus ``|score|``."""
    wrong = (target >= 0) != (score >= 0)
    plain = np.abs(score)
    draws = core.cohort_draws(target, families)
    result = {}
    for coverage in COVERAGES:
        change = [
            errors_at(wrong[d], adjusted[d], coverage)
            - errors_at(wrong[d], plain[d], coverage)
            for d in draws
        ]
        result[str(coverage)] = {
            "margin_only": errors_at(wrong, plain, coverage),
            "with_disagreement": errors_at(wrong, adjusted, coverage),
            "delta": errors_at(wrong, adjusted, coverage)
            - errors_at(wrong, plain, coverage),
            "delta_ci": [float(q) for q in np.quantile(change, (0.025, 0.975))],
        }
    return result


def association(
    error: np.ndarray, spread: np.ndarray, margin: np.ndarray, families: np.ndarray
) -> dict:
    """Rank correlation of disagreement with |error| given the margin, family CI."""
    from scipy.stats import rankdata

    ranks = [rankdata(v) for v in (error, spread, margin)]
    names, member = np.unique(families, return_inverse=True)

    def partial(weight: np.ndarray) -> float:
        r = np.cov(ranks, aweights=weight)
        r = r / np.sqrt(np.outer(np.diag(r), np.diag(r)))
        ab, ac, bc = r[0, 1], r[0, 2], r[1, 2]
        return float((ab - ac * bc) / np.sqrt((1 - ac**2) * (1 - bc**2)))

    rng = np.random.default_rng(core.SEED)
    draws = [
        partial(np.bincount(rng.integers(len(names), size=len(names)), minlength=len(names))[member])
        for _ in range(core.DRAWS)
    ]  # fmt: skip
    return {
        "partial_spearman": partial(np.ones(len(member))),
        "ci": [float(q) for q in np.quantile(draws, (0.025, 0.975))],
    }


def heterogeneity(columns: dict, rows: np.ndarray, squared_error: np.ndarray) -> dict:
    result = {}
    for part in ("half", "quarter"):
        observed, chance = columns[part][rows], columns[f"{part}_chance"][rows]
        excess = float(np.mean(observed - chance))
        result[part] = {
            "rms_deviation": float(np.sqrt(observed.mean())),
            "rms_deviation_by_chance": float(np.sqrt(chance.mean())),
            "share_of_mean_squared_error": excess / float(squared_error.mean()),
        }
    return result


def analyse(dev: Development, columns: dict) -> dict:
    """Quarters are the prespecified disagreement; halves are descriptive."""
    usable = np.isfinite(columns["quarter"])
    spread = columns["quarter"]
    train, val = dev.train[usable[dev.train]], dev.val[usable[dev.val]]
    score = np.full(len(dev.ids), np.nan)
    score[dev.train], score[dev.val] = (dev.scores[c] for c in core.COHORTS)
    if np.abs(score - columns["score"]).max() > SCORE_TOL:
        raise ValueError("Averaged tile scores differ from the E563 slide scores")
    squared = np.square(dev.target - score)
    adjusted, models = np.full(len(dev.ids), np.nan), []
    folds = core.cross_validation(train, dev.folds, dev.families, dev.target)
    fit_all = core.purged_indices(dev.families, train, val)
    for fit, assess in [*((f, a) for _, f, a in folds), (fit_all, val)]:
        a, b = error_model(squared[fit], spread[fit])
        adjusted[assess] = np.abs(score[assess]) / np.sqrt(a + b * spread[assess])
        models.append({"a": a, "b": b})
    result = {"error_models_folds_then_validation": models, "cohorts": {}}
    for cohort, rows in zip(core.COHORTS, (train, val), strict=True):
        result["cohorts"][cohort] = {
            "slides": len(rows),
            "heterogeneity": heterogeneity(columns, rows, squared[rows]),
            "association": association(
                np.sqrt(squared[rows]), spread[rows], np.abs(score[rows]), dev.families[rows]
            ),
            "wrong_sign_rate_by_coverage": deferral(
                dev.target[rows], score[rows], adjusted[rows], dev.families[rows]
            ),
        }  # fmt: skip
    primary = result["cohorts"][core.COHORTS[0]]
    contrast = primary["wrong_sign_rate_by_coverage"][str(PRIMARY_COVERAGE)]
    result["decision"] = {
        "region_choice_can_matter": bool(
            primary["heterogeneity"]["quarter"]["share_of_mean_squared_error"]
            >= MIN_SHARE
        ),
        "disagreement_improves_deferral": bool(contrast["delta_ci"][1] < 0),
    }
    return result


def run(config: dict, output: Path, scratch: Path) -> dict:
    started = perf_counter()
    if (output / "aggregate.json").exists():
        raise ValueError("This study already finished")
    dev = load_development(config)
    scratch.mkdir(parents=True, exist_ok=True)
    columns, receipts = stream(config, dev, scratch)
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    np.savez(output / "slides.private.npz", ids=dev.ids, **columns)
    result = {
        "experiment": EXPERIMENT,
        "archive": receipts,
        "slides_below_min_tiles": int((~np.isfinite(columns["quarter"])).sum()),
        "baseline_replay": dev.replay,
        **analyse(dev, columns),
        "test_inputs": [],
        "seconds": perf_counter() - started,
    }
    write_json(output / "aggregate.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=Path("/scratch/artifacts"))
    args = parser.parse_args()
    result = run(json.loads(args.config.read_bytes()), args.output, args.scratch)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
