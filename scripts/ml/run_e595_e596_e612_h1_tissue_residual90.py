"""Add H1 L1 tissue residual90 context to the E563 CM5 residual90 ridge (E595, E596, E612).

Every arm keeps the E563 CM5 residual90 slide means. Only the added or swapped
tissue branch and, where the card says so, nested ridge selection change.

Order of work:

1. Custody and replay gate, exactly as E586. The E563 manifest and artifacts must
   match their pinned digests, and E563 grouped OOF and validation scores are
   refitted from the pooled CM5 means; AUROC, index MAE and every saved per-slide
   prediction must match to 1e-10. Nothing else is read before this passes.
2. The H1 L1 tissue residual90 train and validation bags are mean-pooled in
   roster order. E612 also joins the peri-epithelial band table on the exact
   per-slide coordinate set and pools the band and a count-matched control.
3. E595: CM5 mean concatenated with the tissue mean, ridge alpha chosen by
   family-grouped inner CV within each outer fold; CM5-only and tissue-only
   nested controls.
4. E596: label-free routing of small-tissue slides to the tissue mean (primary
   < 5 mm2 of residual90 tissue; secondary < 100 CM5 residual90 tiles), with an
   oracle-ceiling pre-check, a random-route control over ten seeds and a
   separately fitted tissue-head sensitivity arm.
5. E612: CM5 mean concatenated with the band mean (d and alpha chosen by inner CV),
   against E563, the CM5-only nested control and a count-matched control branch.

A block with empty bags is filled with the mean of the present fit-partition
rows and gets an absence indicator, so imputation never sees assessed rows.
Paired contrasts use the E563 bootstrap draws (2,000, seed 20261205), checked
against the recorded digests. The test split is never opened. The aggregate holds
no slide identifiers; per-slide outputs stay in ``*.private.*`` files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import (
    _matrix,
    _staged_file,
    file_digest,
    write_json,
)
from scripts.ml import e595_ridge_core as core
from scripts.ml.e595_ridge_core import (
    BLOCK_ROWS,
    COHORTS,
    POOL_WORKERS,
    STRIDE,
    STRONG,
    CoordinateDigest,
    arm_metrics,
    check_embedding_schema,
    cohort_draws,
    cross_validation,
    draw_digest,
    dual_predictions,
    miss_transitions,
    open_archives,
    paired_contrast,
    purged_indices,
    refuse_unpublished,
    score_cohorts,
)
from scripts.ml.pool_magnification_masks import coordinates


EXPERIMENT = "E595-E596-E612"
STUDIES = ("E595", "E596", "E612")
ALPHAS = np.array([0.1, 1.0, 10.0, 100.0])
ALPHA_ONE = np.array([1.0])
MIN_DELTA_AUROC = 0.005
TIE = 1e-12
# E596 routing, fixed before any label is read.
NOMINAL_MPP = 0.485  # configs/data/levels/l1.yaml
TILE_AREA_MM2 = (224 * NOMINAL_MPP / 1000) ** 2
ROUTE_AREA_MM2 = 5.0
FINEST_MPP = 0.468  # smallest realized L1 scale (docs/optimus-embeddings.md)
CM5_ROUTE_TILES = 100
ROUTE_CONTROL_SEEDS = tuple(range(20261211, 20261221))
# E612 band, fixed before any label is read.
DISTANCES_UM = (50, 100, 200)
TILE_CONTROL_SEED = 20261212
BAND_COLUMNS = ("slide_id", "x", "y", "cm5", "stroma_centre", "epithelium_distance_um")
E563 = "e563_cm5_alpha1"
CM5_NESTED = "cm5_nested_alpha"


# ------------------------------------------------------------------ inputs


def development_roster(ids, train, val):
    roster = {str(s): {"split": "train"} for s in ids[train]}
    roster.update({str(s): {"split": "val"} for s in ids[val]})
    return roster


def load_bands(spec, roster):
    """Per-slide band rows from the pinned per-split tables (E612 card)."""
    if any("<" in str(item["sha256"]) for item in spec["files"].values()):
        raise ValueError("The E612 band table is unpublished")
    bands = {}
    for split in ("train", "val"):
        item = spec["files"][split]
        path = Path(item["path"])
        if file_digest(path) != item["sha256"]:
            raise ValueError(f"The {split} band table differs from its pinned digest")
        frame = pq.read_table(path, columns=list(BAND_COLUMNS)).to_pandas()
        if frame[list(BAND_COLUMNS)].isna().any().any():
            raise ValueError("Band table holds missing values")
        distance = frame["epithelium_distance_um"].to_numpy(dtype=np.float64)
        if (
            frame["cm5"].dtype != bool
            or frame["stroma_centre"].dtype != bool
            or (distance < 0).any()
        ):
            raise ValueError("Band flags must be boolean and distances non-negative")
        expected = {s for s, row in roster.items() if row["split"] == split}
        groups = frame.groupby("slide_id", sort=False).indices
        if set(groups) - expected:
            raise ValueError(f"The {split} band table names slides outside the roster")
        for slide, rows in groups.items():
            bands[str(slide)] = {
                "x": frame["x"].to_numpy(dtype=np.int64)[rows],
                "y": frame["y"].to_numpy(dtype=np.int64)[rows],
                "cm5": frame["cm5"].to_numpy()[rows],
                "stroma_centre": frame["stroma_centre"].to_numpy()[rows],
                "epithelium_distance_um": distance[rows],
            }
    return bands


def align_bands(band, xy):
    """Band flags in bag row order; the coordinate sets must be equal."""
    keys = (xy[:, 0].astype(np.int64) << 32) | xy[:, 1].astype(np.int64)
    if band is None:
        if len(keys):
            raise ValueError("A nonempty tissue bag has no band rows")
        return {
            "cm5": np.zeros(0, bool),
            "stroma_centre": np.zeros(0, bool),
            "epithelium_distance_um": np.zeros(0),
        }
    band_keys = (band["x"] << 32) | band["y"]
    order = np.argsort(band_keys, kind="stable")
    ordered = band_keys[order]
    if (
        len(ordered) != len(keys)
        or len(np.unique(ordered)) != len(ordered)
        or not np.array_equal(ordered, np.sort(keys))
    ):
        raise ValueError("Band and tissue bag coordinate sets differ")
    index = order[np.searchsorted(ordered, keys)]
    return {
        name: band[name][index]
        for name in ("cm5", "stroma_centre", "epithelium_distance_um")
    }


def mean_of(vectors, width):
    if not len(vectors):
        return np.full(width, np.nan, dtype=np.float32)
    return (vectors.sum(axis=0, dtype=np.float64) / len(vectors)).astype(np.float32)


def control_rows(slide, distance, candidates, size):
    """Seeded uniform draw without replacement from the non-CM5 tiles."""
    key = hashlib.sha256(f"{TILE_CONTROL_SEED}:{slide}:{distance}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(key[:8], "little"))
    return np.sort(rng.choice(candidates, size=size, replace=False))


def slide_pools(slide, xy, vectors, band, with_bands):
    width = vectors.shape[1]
    pools = {"tissue": (len(xy), mean_of(vectors, width))}
    if not with_bands:
        return pools
    flags = align_bands(band, xy)
    noncm5 = ~flags["cm5"]
    candidates = np.flatnonzero(noncm5)
    pools["noncm5"] = (len(candidates), None)
    for d in DISTANCES_UM:
        keep = noncm5 & flags["stroma_centre"] & (flags["epithelium_distance_um"] <= d)
        size = int(keep.sum())
        pools[f"band_{d}"] = (size, mean_of(vectors[keep], width))
        chosen = control_rows(slide, d, candidates, size)
        pools[f"control_{d}"] = (size, mean_of(vectors[chosen], width))
    return pools


def read_bag(path, width):
    with pq.ParquetFile(path) as source:
        check_embedding_schema(source.schema_arrow, width)
        batches = list(
            source.iter_batches(
                batch_size=BLOCK_ROWS,
                columns=["x", "y", "embedding"],
                use_threads=False,
            )
        )
    if not batches or not sum(len(b) for b in batches):
        return np.zeros((0, 2), np.int64), np.zeros((0, width), np.float32)
    table = pa.Table.from_batches(batches)
    xy = coordinates(table, STRIDE, "tissue residual90 bag")
    return xy, _matrix(table["embedding"].combine_chunks(), width)


def pool_tissue(spec, ids, roster, scratch, width, bands):
    """Pool the tissue residual90 bags (and E612 bands) in roster order."""
    archives, receipts = open_archives(spec, roster)
    with_bands = bands is not None

    def one(slide):
        archive = archives[roster[slide]["split"]]
        info = archive.files[slide]
        with _staged_file(
            archive.uri, archive.directory, info["name"], info["bytes"], scratch
        ) as staged:
            xy, vectors = read_bag(staged, width)
        band = bands.get(slide) if with_bands else None
        return xy, slide_pools(slide, xy, vectors, band, with_bands)

    names = ["tissue"]
    if with_bands:
        names += ["noncm5"] + [
            f"{k}_{d}" for k in ("band", "control") for d in DISTANCES_UM
        ]
    counts = {name: np.zeros(len(ids), dtype=np.int64) for name in names}
    means = {
        name: np.zeros((len(ids), width), dtype=np.float32)
        for name in names
        if name != "noncm5"
    }
    digests = {"train": CoordinateDigest(), "val": CoordinateDigest()}
    order = [str(s) for s in ids]
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for position, (slide, (xy, pools)) in enumerate(
            zip(order, pool.map(one, order), strict=True)
        ):
            digests[roster[slide]["split"]].update(slide, xy)
            for name, (count, mean) in pools.items():
                counts[name][position] = count
                if mean is not None:
                    means[name][position] = mean
            if (position + 1) % 100 == 0 or position + 1 == len(order):
                print(f"Pooled {position + 1}/{len(order)} tissue bags.", flush=True)
    for name, matrix in means.items():
        present = counts[name] > 0
        if not np.isfinite(matrix[present]).all():
            raise ValueError(f"Nonfinite {name} means")
    coordinate_sha = {split: d.hexdigest() for split, d in digests.items()}
    return means, counts, receipts, coordinate_sha


# ------------------------------------------------------------------ designs


class Design:
    """Feature blocks for the dual ridge.

    A block whose rows are all present enters the Gram matrix once. A block with
    absent rows is filled, per fit partition, with the mean of its present fit
    rows and gets an absence indicator column.
    """

    def __init__(self, *blocks):
        n = len(blocks[0][0])
        self.fixed = np.zeros((n, n))
        self.blocks = []
        for matrix, present in blocks:
            if present is None or present.all():
                x = matrix.astype(np.float64)
                self.fixed += x @ x.T
            else:
                self.blocks.append((matrix, ~present))
        self.parts = blocks

    @staticmethod
    def filled(matrix, absent, fit):
        donors = fit[~absent[fit]]
        if not len(donors):
            raise ValueError("A fit partition has no present rows for an imputed block")
        x = matrix.astype(np.float64)
        x[absent] = x[donors].mean(axis=0)
        return np.column_stack([x, absent.astype(np.float64)])

    def gram(self, fit):
        if not self.blocks:
            return self.fixed
        gram = self.fixed.copy()
        for matrix, absent in self.blocks:
            x = self.filled(matrix, absent, fit)
            gram += x @ x.T
        return gram

    def features(self, fit):
        columns = []
        for matrix, present in self.parts:
            if present is None or present.all():
                columns.append(matrix.astype(np.float64))
            else:
                columns.append(self.filled(matrix, ~present, fit))
        return np.hstack(columns)


def plan(target, families, folds, train, val):
    """The original outer folds, then the family-purged validation refit."""
    outer = [
        (str(fold), fit, held)
        for fold, fit, held in cross_validation(train, folds, families, target)
    ]
    return [*outer, ("validation", purged_indices(families, train, val), val)]


def choose(table, keys):
    """Highest pooled inner AUROC; ties go to the larger alpha, then the earlier key."""
    best = max(table.values())
    tied = [(k, a) for (k, a), v in table.items() if v >= best - TIE]
    return min(tied, key=lambda item: (-item[1], keys.index(item[0])))


def half_norms(design, fit, coefficients, variance, width):
    x = design.features(fit)
    weights = (x[fit] - x[fit].mean(axis=0)).T @ coefficients[:, 0] / variance
    return [float(np.linalg.norm(weights[i * width : (i + 1) * width])) for i in (0, 1)]


def nested(designs, target, families, folds, train, val, *, norms_width=None):
    """Select (design, alpha) by pooled inner grouped OOF AUROC inside each fit partition."""
    keys = list(designs)
    scores = np.full(len(target), np.nan)
    ledger = []
    for scope, fit, held in plan(target, families, folds, train, val):
        if set(families[fit]) & set(families[held]):
            raise ValueError("A fit partition shares a family with its assessed rows")
        inner = cross_validation(fit, folds, families, target)
        table = {}
        for key in keys:
            inner_scores = np.full((len(target), len(ALPHAS)), np.nan)
            for _, inner_fit, inner_held in inner:
                inner_scores[inner_held], *_ = dual_predictions(
                    designs[key].gram(inner_fit), target, inner_fit, inner_held, ALPHAS
                )
            if not np.isfinite(inner_scores[fit]).all():
                raise ValueError("Inner folds must cover the fit partition")
            for a in range(len(ALPHAS)):
                table[(key, a)] = float(
                    roc_auc_score(target[fit] >= 0, inner_scores[fit, a])
                )
        key, a = choose(table, keys)
        result, coefficients, _, variance = dual_predictions(
            designs[key].gram(fit), target, fit, held, ALPHAS[[a]]
        )
        scores[held] = result[:, 0]
        entry = {
            "scope": scope,
            "fit_slides": len(fit),
            "chosen": key,
            "alpha": float(ALPHAS[a]),
            "inner_auroc": table[(key, a)],
        }
        if norms_width is not None:
            entry["coefficient_norms_cm5_tissue"] = half_norms(
                designs[key], fit, coefficients, variance, norms_width
            )
        ledger.append(entry)
    if not np.isfinite(scores[train]).all() or not np.isfinite(scores[val]).all():
        raise ValueError("Nested scoring omitted rows")
    return {COHORTS[0]: scores[train], COHORTS[1]: scores[val]}, ledger


def fixed_alpha(design, target, families, folds, train, val):
    """The E563 alpha 1 recipe on a design that may impute a block."""
    scores = np.full(len(target), np.nan)
    for _, fit, held in plan(target, families, folds, train, val):
        result, *_ = dual_predictions(design.gram(fit), target, fit, held, ALPHA_ONE)
        scores[held] = result[:, 0]
    return {COHORTS[0]: scores[train], COHORTS[1]: scores[val]}


# ------------------------------------------------------------------ reporting


def decision(contrast):
    """Go rule on a grouped OOF contrast against E563."""
    gain = (
        contrast["delta_auroc"] >= MIN_DELTA_AUROC and contrast["delta_auroc_ci"][0] > 0
    )
    mae_not_worse = contrast["delta_index_mae_ci"][1] <= 0
    flag = contrast["delta_strong_high_risk_misses"] > 0
    return {
        "min_delta_auroc": MIN_DELTA_AUROC,
        "auroc_gain_with_ci_above_zero": bool(gain),
        "index_mae_upper_bound_not_above_zero": bool(mae_not_worse),
        "strong_high_risk_net_increase_flag": bool(flag),
        "go": bool(gain and mae_not_worse and not flag),
    }


class Cohorts:
    """Targets, families and the verified E563 bootstrap draws per cohort."""

    def __init__(self, target, families, train, val, witnesses):
        self.rows = {COHORTS[0]: train, COHORTS[1]: val}
        self.target = {c: target[r] for c, r in self.rows.items()}
        self.families = {c: families[r] for c, r in self.rows.items()}
        self.draws = {}
        for cohort in COHORTS:
            draws = cohort_draws(self.target[cohort], self.families[cohort])
            if draw_digest(draws) != witnesses[cohort]["bootstrap_draw_sha256"]:
                raise ValueError(f"The {cohort} bootstrap draws differ from E563")
            self.draws[cohort] = draws

    def report(self, arms, contrasts, subset=None):
        result = {}
        for cohort in COHORTS:
            y, draws = self.target[cohort], self.draws[cohort]
            scores = {name: arm[cohort] for name, arm in arms.items()}
            block = {
                "slides": len(y),
                "arm_metrics": {n: arm_metrics(y, s) for n, s in scores.items()},
                "contrasts": {
                    f"{c}_minus_{b}": paired_contrast(y, scores[c], scores[b], draws)
                    | miss_transitions(y, scores[c], scores[b])
                    for c, b in contrasts
                },
            }
            if subset is not None:
                block["routed_subset"] = self.subset(
                    cohort, subset[cohort], scores, contrasts
                )
            result[cohort] = block
        return result

    def subset(self, cohort, mask, scores, contrasts):
        y, fam = self.target[cohort][mask], self.families[cohort][mask]
        out = {"slides": int(mask.sum())}
        labels = y >= 0
        if labels.sum() < 2 or (~labels).sum() < 2:
            out["note"] = "fewer than two slides in a sign class; no metrics"
            return out
        draws = cohort_draws(y, fam)
        out["arm_metrics"] = {n: arm_metrics(y, s[mask]) for n, s in scores.items()}
        out["contrasts"] = {
            f"{c}_minus_{b}": paired_contrast(
                y, scores[c][mask], scores[b][mask], draws
            )
            for c, b in contrasts
        }
        return out


def distribution(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {}
    q = np.quantile(values, (0, 0.25, 0.5, 0.75, 1))
    return dict(zip(("min", "p25", "median", "p75", "max"), map(float, q), strict=True))


# ------------------------------------------------------------------ E595


def study_e595(
    cm5, tissue, present, target, families, folds, train, val, cohorts, base
):
    width = cm5.shape[1]
    concat, ledger = nested(
        {"cm5_tissue": Design((cm5, None), (tissue, present))},
        target,
        families,
        folds,
        train,
        val,
        norms_width=width,
    )
    tissue_only, tissue_ledger = nested(
        {"tissue": Design((tissue, present))}, target, families, folds, train, val
    )
    arms = {
        E563: base[E563],
        CM5_NESTED: base[CM5_NESTED],
        "cm5_tissue_nested_alpha": concat,
        "tissue_nested_alpha": tissue_only,
    }
    contrasts = (
        ("cm5_tissue_nested_alpha", E563),
        (CM5_NESTED, E563),
        ("cm5_tissue_nested_alpha", CM5_NESTED),
        ("tissue_nested_alpha", E563),
    )
    report = cohorts.report(arms, contrasts)
    primary = report[COHORTS[0]]["contrasts"][f"cm5_tissue_nested_alpha_minus_{E563}"]
    return {
        "primary_contrast": f"cm5_tissue_nested_alpha_minus_{E563}",
        "decision": decision(primary),
        "alpha_grid": ALPHAS.tolist(),
        "ledger": {
            "cm5_tissue_nested_alpha": ledger,
            CM5_NESTED: base["ledger"],
            "tissue_nested_alpha": tissue_ledger,
        },
        "cohorts": report,
    }, arms


# ------------------------------------------------------------------ E596


def precheck(y, score, routed):
    """Routed-slide description and the oracle AUROC ceiling from routed scores only."""
    labels = y >= 0
    base = float(roc_auc_score(labels, score))
    top = float(np.max(np.abs(score))) + 1.0
    oracle = score.copy()
    oracle[routed & labels] = top
    oracle[routed & ~labels] = -top
    ceiling = float(roc_auc_score(labels, oracle)) - base
    out = {
        "routed_slides": int(routed.sum()),
        "routed_low_risk": int((routed & labels).sum()),
        "routed_high_risk": int((routed & ~labels).sum()),
        "routed_index": distribution(y[routed]),
        "oracle_ceiling_delta_auroc": ceiling,
    }
    if routed.any():
        out["routed_e563"] = {
            "index_mae": float(np.abs(score[routed] - y[routed]).mean()),
            "wrong_signs": int(((score[routed] >= 0) != labels[routed]).sum()),
            "strong_high_risk_misses": int(
                ((y[routed] <= -STRONG) & (score[routed] >= 0)).sum()
            ),
        }
    return out


def route_control(
    cm5, tissue, routed, eligible, target, families, folds, train, val, base
):
    """Route as many random eligible unrouted slides per cohort, for ten fixed seeds."""
    rows = []
    for seed in ROUTE_CONTROL_SEEDS:
        rng = np.random.default_rng(seed)
        swap = np.zeros(len(target), bool)
        for cohort_rows in (train, val):
            pool = cohort_rows[eligible[cohort_rows] & ~routed[cohort_rows]]
            size = int(routed[cohort_rows].sum())
            if size > len(pool):
                raise ValueError("Too few unrouted slides for the random-route control")
            swap[rng.choice(pool, size=size, replace=False)] = True
        features = np.where(swap[:, None], tissue, cm5)
        scores = score_cohorts(features, target, families, folds, train, val)
        entry = {"seed": seed}
        for cohort, cohort_rows in zip(COHORTS, (train, val), strict=True):
            y = target[cohort_rows]
            control = arm_metrics(y, scores[cohort])
            reference = arm_metrics(y, base[cohort])
            entry[cohort] = {
                "delta_auroc": control["auroc"] - reference["auroc"],
                "delta_index_mae": control["index_mae"] - reference["index_mae"],
            }
        rows.append(entry)
    return rows


def study_trigger(name, routed, eligible, cm5, tissue, present, ctx, base, cohorts):
    target, families, folds, train, val = ctx
    checks = {
        cohort: precheck(target[r], base[E563][cohort], routed[r])
        for cohort, r in zip(COHORTS, (train, val), strict=True)
    }
    result = {"trigger": name, "precheck": checks}
    if checks[COHORTS[0]]["oracle_ceiling_delta_auroc"] < MIN_DELTA_AUROC:
        result["status"] = (
            "stopped_at_precheck: oracle ceiling below +0.005, descriptive"
        )
        return result
    routed_features = np.where(routed[:, None], tissue, cm5)
    routed_scores = score_cohorts(routed_features, target, families, folds, train, val)
    head = fixed_alpha(Design((tissue, present)), target, families, folds, train, val)
    separate = {}
    shift = {}
    for cohort, r in zip(COHORTS, (train, val), strict=True):
        mask = routed[r]
        separate[cohort] = np.where(mask, head[cohort], base[E563][cohort])
        shift[cohort] = (
            float((head[cohort][mask] - base[E563][cohort][mask]).mean())
            if mask.any()
            else None
        )
    arms = {E563: base[E563], "routed": routed_scores, "routed_separate_head": separate}
    contrasts = (("routed", E563), ("routed_separate_head", E563))
    subset = {
        cohort: routed[r] for cohort, r in zip(COHORTS, (train, val), strict=True)
    }
    report = cohorts.report(arms, contrasts, subset)
    controls = route_control(
        cm5, tissue, routed, eligible, target, families, folds, train, val, base[E563]
    )
    primary_delta = report[COHORTS[0]]["contrasts"][f"routed_minus_{E563}"][
        "delta_auroc"
    ]
    deltas = np.array([row[COHORTS[0]]["delta_auroc"] for row in controls])
    result.update(
        {
            "status": "fitted",
            "decision": decision(
                report[COHORTS[0]]["contrasts"][f"routed_minus_{E563}"]
            ),
            "separate_head_mean_signed_shift": shift,
            "random_route_control": {
                "seeds": list(ROUTE_CONTROL_SEEDS),
                "per_seed": controls,
                "grouped_oof_delta_auroc_mean": float(deltas.mean()),
                "grouped_oof_controls_at_or_above_routed": int(
                    (deltas >= primary_delta).sum()
                ),
            },
            "cohorts": report,
        }
    )
    return result, arms


def study_e596(cm5, cm5_counts, tissue, tissue_counts, ctx, base, cohorts):
    *_, train, val = ctx
    present = tissue_counts > 0
    area = tissue_counts * TILE_AREA_MM2
    routes = {
        "residual90_tissue_area_below_5mm2": present & (area < ROUTE_AREA_MM2),
        "cm5_residual90_below_100_tiles": present & (cm5_counts < CM5_ROUTE_TILES),
    }
    finest = tissue_counts * (224 * FINEST_MPP / 1000) ** 2
    by_area, by_count = routes.values()
    split_rows = tuple(zip(COHORTS, (train, val), strict=True))
    summary = {
        "tile_area_mm2": TILE_AREA_MM2,
        "nominal_mpp": NOMINAL_MPP,
        "empty_tissue_bags_not_routable": {
            c: int((~present[r]).sum()) for c, r in split_rows
        },
        "resolution_sensitive_slides": {
            c: int(((area >= ROUTE_AREA_MM2) & (finest < ROUTE_AREA_MM2))[r].sum())
            for c, r in split_rows
        },
        "trigger_overlap": {
            c: {
                "both": int((by_area & by_count)[r].sum()),
                "area_only": int((by_area & ~by_count)[r].sum()),
                "cm5_count_only": int((~by_area & by_count)[r].sum()),
            }
            for c, r in split_rows
        },
    }
    triggers, arms = {}, {}
    for name, routed in routes.items():
        outcome = study_trigger(
            name, routed, present, cm5, tissue, present, ctx, base, cohorts
        )
        if isinstance(outcome, tuple):
            outcome, trigger_arms = outcome
            arms.update(
                {f"{name}__{k}": v for k, v in trigger_arms.items() if k != E563}
            )
        triggers[name] = outcome
    primary, secondary = (triggers[name] for name in routes)
    if "decision" in secondary:
        secondary["decision"]["go"] = bool(
            secondary["decision"]["go"] and primary.get("decision", {}).get("go", False)
        )
        secondary["decision"]["note"] = "cannot pass unless the primary trigger passes"
    return {"routing": summary, "triggers": triggers}, arms


# ------------------------------------------------------------------ E612


def band_summary(counts, train, val):
    out = {}
    for cohort, rows in zip(COHORTS, (train, val), strict=True):
        block = {"noncm5_tiles": int(counts["noncm5"][rows].sum())}
        for d in DISTANCES_UM:
            values = counts[f"band_{d}"][rows]
            block[f"d{d}"] = {
                "tiles": int(values.sum()),
                "empty_slides": int((values == 0).sum()),
                "empty_share": float((values == 0).mean()),
                "per_slide": distribution(values),
            }
        out[cohort] = block
    return out


def study_e612(cm5, means, counts, ctx, base, cohorts):
    target, families, folds, train, val = ctx
    designs = {
        kind: {
            f"d{d}": Design(
                (cm5, None), (means[f"{kind}_{d}"], counts[f"{kind}_{d}"] > 0)
            )
            for d in DISTANCES_UM
        }
        for kind in ("band", "control")
    }
    band, band_ledger = nested(designs["band"], target, families, folds, train, val)
    control, control_ledger = nested(
        designs["control"], target, families, folds, train, val
    )
    arms = {
        E563: base[E563],
        CM5_NESTED: base[CM5_NESTED],
        "cm5_band_nested": band,
        "cm5_count_matched_control_nested": control,
    }
    contrasts = (
        ("cm5_band_nested", E563),
        ("cm5_band_nested", CM5_NESTED),
        ("cm5_band_nested", "cm5_count_matched_control_nested"),
        ("cm5_count_matched_control_nested", E563),
    )
    report = cohorts.report(arms, contrasts)
    oof = report[COHORTS[0]]["contrasts"]
    versus_control = oof["cm5_band_nested_minus_cm5_count_matched_control_nested"]
    return {
        "primary_contrast": f"cm5_band_nested_minus_{E563}",
        "decision": decision(oof[f"cm5_band_nested_minus_{E563}"]),
        "decision_against_cm5_nested": decision(
            oof[f"cm5_band_nested_minus_{CM5_NESTED}"]
        ),
        "band_beats_count_matched_control": bool(
            versus_control["delta_auroc"] > 0
            and versus_control["delta_auroc_ci"][0] > 0
        ),
        "grid": {"distance_um": list(DISTANCES_UM), "alpha": ALPHAS.tolist()},
        "band_tiles": band_summary(counts, train, val),
        "ledger": {
            "cm5_band_nested": band_ledger,
            "cm5_count_matched_control_nested": control_ledger,
        },
        "cohorts": report,
    }, arms


# ------------------------------------------------------------------ run


def run(config, output, scratch):
    if output.exists() or not output.parent.is_dir() or not scratch.is_dir():
        raise ValueError(
            "Use a new output and an existing parent and scratch directory"
        )
    studies = tuple(config["studies"])
    if not studies or set(studies) - set(STUDIES):
        raise ValueError("Unknown study")
    if ("E612" in studies) != (config.get("bands") is not None):
        raise ValueError("E612 needs the band table, and only E612 reads it")
    refuse_unpublished({"tissue_residual90": config["tissue"]})
    started = perf_counter()
    ids, target, folds, families, train, val = core.development(config)
    pooled, predictions, saved, receipts = core.load_e563(
        config["e563"], config["data_mapping"]["sha256"]
    )
    witnesses = config["witnesses"]
    core.check_witnesses(saved, witnesses, config["e563"]["head_sha256"])
    core.check_alignment(ids, train, val, pooled, predictions)
    cm5, cm5_counts = pooled["features"], pooled["counts"]
    with threadpool_limits(limits=core.THREADS, user_api="blas"):
        baseline, replayed = core.replay(
            cm5, target, families, folds, train, val, predictions, witnesses
        )
        print("The E563 replay matched the recorded witnesses.", flush=True)
        roster = development_roster(ids, train, val)
        bands = load_bands(config["bands"], roster) if "E612" in studies else None
        means, counts, tissue_receipts, coordinate_sha = pool_tissue(
            config["tissue"], ids, roster, scratch, cm5.shape[1], bands
        )
        tissue, tissue_counts = means["tissue"], counts["tissue"]
        present = tissue_counts > 0
        cohorts = Cohorts(target, families, train, val, witnesses)
        ctx = (target, families, folds, train, val)
        base = {E563: baseline}
        base[CM5_NESTED], base["ledger"] = nested(
            {"cm5": Design((cm5, None))}, target, families, folds, train, val
        )
        results, arms = {}, {E563: baseline, CM5_NESTED: base[CM5_NESTED]}
        if "E595" in studies:
            results["E595"], found = study_e595(
                cm5, tissue, present, target, families, folds, train, val, cohorts, base
            )
            arms.update(found)
        if "E596" in studies:
            results["E596"], found = study_e596(
                cm5, cm5_counts, tissue, tissue_counts, ctx, base, cohorts
            )
            arms.update(found)
        if "E612" in studies:
            results["E612"], found = study_e612(cm5, means, counts, ctx, base, cohorts)
            arms.update(found)
    aggregate = {
        "experiment": EXPERIMENT,
        "studies": list(studies),
        "baseline": "E563 h1_residual90 normalized alpha 1 ridge (replayed)",
        "paired_family_bootstrap_draws": core.DRAWS,
        "paired_family_bootstrap_seed": core.SEED,
        "e563_inputs": receipts,
        "e563_replay": replayed,
        "tissue_inputs": tissue_receipts,
        "tissue_coordinate_sha256": coordinate_sha,
        "tissue_residual90_tiles": {
            c: {
                "tiles": int(tissue_counts[r].sum()),
                "empty_bags": int((~present[r]).sum()),
                "per_slide": distribution(tissue_counts[r]),
            }
            for c, r in zip(COHORTS, (train, val), strict=True)
        },
        "test_inputs": [],
        "primary_cohort": COHORTS[0],
        "results": results,
    }
    with TemporaryDirectory(prefix=".e595-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        np.savez_compressed(
            stage / "pooled-tissue-residual90.private.npz",
            slide_ids=ids,
            **{f"counts__{k}": v for k, v in counts.items()},
            **{f"features__{k}": v for k, v in means.items()},
        )
        np.savez_compressed(
            stage / "predictions.private.npz",
            train_ids=ids[train],
            val_ids=ids[val],
            **{
                f"{arm}__{cohort}": scores[cohort]
                for arm, scores in arms.items()
                for cohort in COHORTS
            },
        )
        aggregate["elapsed_seconds"] = perf_counter() - started
        write_json(stage / "aggregate.json", aggregate)
        write_json(
            stage / "manifest.json",
            {
                "experiment": EXPERIMENT,
                "e563_manifest_sha256": config["e563"]["manifest_sha256"],
                "tissue_card_sha256": config["tissue"].get("card_sha256"),
                "artifacts": {p.name: file_digest(p) for p in sorted(stage.iterdir())},
            },
        )
        stage.rename(output)
    return aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    aggregate = run(json.loads(args.config.read_bytes()), args.output, args.scratch)
    print(json.dumps(aggregate, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
