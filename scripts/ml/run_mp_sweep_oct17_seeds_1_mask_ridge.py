"""Fit one ridge per October sweep mask on mean embeddings (MP-SWEEP-OCT17-SEEDS-1).

A cheap look at the mask axis before any GPU fit. The masks are applied in memory to
the tissue-only bags of one level, so the filtered datasets are not needed. The arms are
tissue-only, CM5 and the three epithelium masks, each with the old nonzero score and the
corrected p > 0.5 score at the same cutoff.

Cohort, pooling, penalty and family exclusion are those of ``run_l2_mask_threshold_grid``.
A slide without tiles under a mask gets the tissue-only prediction, so all arms are
compared on the same slides. The test split is never opened.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from preprocessing.slide_statistics import write_json
from scripts.ml.fit_magnification_mask_screen import auc_draws, stratified_record_draws
from scripts.ml.pool_magnification_masks import load_scores
from scripts.ml.run_l2_mask_threshold_grid import (
    fit_arm,
    fit_plan,
    load_development_data,
    metrics,
    read_scored_tiles,
)


SCORE_COLUMNS = ("epithelium_overlap", "epithelium_area_nonzero", "cancer_overlap")
CANCER_CUTOFF = 0.5
MASKS = ("e025", "ean5", "eor5")
ARMS = ("tissue", "cm5", *(f"{m}_{rule}" for rule in ("nonzero", "p50") for m in MASKS))
CONTRASTS = tuple(
    (f"{mask}_p50", baseline)
    for mask in MASKS
    for baseline in (f"{mask}_nonzero", "cm5", "tissue")
)
STRONG = 0.30
DRAWS = 2000
SEED = 20261205  # The bootstrap seed of the E563 family.


def tile_masks(scores, cutoff):
    p50, nonzero, cancer = scores.T
    cm5 = cancer > CANCER_CUTOFF
    masks = {"tissue": np.ones(len(scores), dtype=bool), "cm5": cm5}
    for rule, area in (("nonzero", nonzero), ("p50", p50)):
        epithelium = area > cutoff
        masks[f"e025_{rule}"] = epithelium
        masks[f"ean5_{rule}"] = epithelium & cm5
        masks[f"eor5_{rule}"] = epithelium | cm5
    return np.stack([masks[arm] for arm in ARMS])


def pool_slide(item, *, cutoff, **source):
    vectors, scores, _ = read_scored_tiles(item, with_residual=False, **source)
    masks = tile_masks(scores, cutoff)
    means = np.zeros((len(ARMS), vectors.shape[1]), dtype=np.float32)
    for i, keep in enumerate(masks):
        if keep.any():
            means[i] = vectors[keep].mean(axis=0, dtype=np.float64)
    return means, masks.sum(axis=1)


def predict(features, counts, target, splits, folds, families, alpha):
    """Out-of-fold training and validation predictions of every arm."""
    _, val, fit, groups = fit_plan(splits, folds, families)
    predictions = np.empty((len(ARMS), len(target)))
    for i, (x, n) in enumerate(zip(features, counts, strict=True)):
        for eligible, held in ((fit, val), *groups):
            fallback = None if i == 0 else predictions[0, held]
            predictions[i, held], _ = fit_arm(
                x, n, target, eligible, held, alpha, fallback
            )
    return predictions


def summarize(predictions, counts, target, families):
    """Aggregate metrics and paired family-bootstrap differences for one cohort."""
    signs = target >= 0
    draws = stratified_record_draws(signs, families, DRAWS, SEED)
    scores = dict(zip(ARMS, predictions, strict=True))
    arms = {
        arm: metrics(target, scores[arm], "index")
        | {
            "wrong_signs": int(((scores[arm] >= 0) != signs).sum()),
            "strong_high_risk_misses": int(
                ((target <= -STRONG) & (scores[arm] >= 0)).sum()
            ),
            "slides_without_tiles": int((n == 0).sum()),
            "tiles": int(n.sum()),
        }
        for arm, n in zip(ARMS, counts, strict=True)
    }
    contrasts = []
    for arm, baseline in CONTRASTS:
        new, old = scores[arm], scores[baseline]
        error = np.abs(new - target) - np.abs(old - target)
        auroc = auc_draws(signs, new, draws) - auc_draws(signs, old, draws)
        mae = [error[draw].mean() for draw in draws]
        contrasts.append(
            {
                "arm": arm,
                "baseline": baseline,
                "delta_index_mae": float(error.mean()),
                "delta_index_mae_ci": np.quantile(mae, (0.025, 0.975)).tolist(),
                "delta_auroc": arms[arm]["index_auroc"] - arms[baseline]["index_auroc"],
                "delta_auroc_ci": np.quantile(auroc, (0.025, 0.975)).tolist(),
            }
        )
    return {"slides": len(target), "arms": arms, "contrasts": contrasts}


def run(config, output, scratch, workers):
    if output.exists():
        raise FileExistsError(output)
    slides, splits, target, folds, families, archives, inventories = (
        load_development_data(config, scratch)
    )
    scan = load_scores(
        config["scores"],
        {slide.slide_id for slide in slides},
        config["level"],
        config["stride"],
        scratch,
        score_columns=SCORE_COLUMNS,
    )
    pool_one = partial(
        pool_slide,
        cutoff=config["epithelium_cutoff"],
        archives=archives,
        scan=scan,
        stride=config["stride"],
        width=config["width"],
        scratch=scratch,
    )
    items = [(i, slide.slide_id, slide.split) for i, slide in enumerate(slides)]
    with ThreadPoolExecutor(workers) as pool:
        pooled = list(pool.map(pool_one, items))
    features = np.stack([means for means, _ in pooled], axis=1)
    counts = np.stack([sizes for _, sizes in pooled], axis=1)
    predictions = predict(
        features, counts, target, splits, folds, families, config["alpha"]
    )
    report = {
        "experiment": config["experiment"],
        "level": config["level"],
        "epithelium_cutoff": config["epithelium_cutoff"],
        "alpha": config["alpha"],
        "scan": {"uri": config["scores"]["uri"], "sha256": scan.checksums},
        "embedding_inventories": inventories,
        "bootstrap": {"draws": DRAWS, "seed": SEED, "unit": "family"},
        "cohorts": {
            name: summarize(
                predictions[:, rows], counts[:, rows], target[rows], families[rows]
            )
            for name, rows in (
                ("grouped_oof", splits == "train"),
                ("validation", splits == "val"),
            )
        },
    }
    output.mkdir(mode=0o700, parents=True)
    write_json(output / "metrics.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "output", "scratch"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_bytes())
    report = run(config, args.output, args.scratch, args.workers)
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
