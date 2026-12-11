"""Choose the CM5 border-trimming depth inside the training folds (E630).

Candidate rules run on the full uncapped L1 CM5 lattice exactly as in E597:
none, 3x3 opening, at least k of 8 CM5 neighbours (k = 3, 5, 7, 8), 5x5 opening
and two 3x3 erosion steps. Phases, as preregistered: custody without labels
(E563, the selection, both tilers pinned to the E597 receipts); one label-blind
bag pass that pools every rule and its count-matched random removals, checks the
E597 removal counts and applies the rule gate; then labels, the E563 replay to
1e-10, the E597 3x3-opening reproduction, the fixed rules and the nested
selection. The test split is never opened; the aggregate has no slide IDs.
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
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import (
    _staged_file,
    digest,
    file_digest,
    load_membership,
    write_json,
)
from scripts.ml.fit_magnification_mask_screen import auc_draws, stratified_record_draws
from scripts.ml.fit_optimus_l1_benchmark import cross_validation
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e563_h1_residual90_ridge import (
    COHORTS,
    DRAWS,
    POOL_WORKERS,
    ROSTER_SHA256,
    SEED,
    SPLIT_COUNTS,
    STRIDE,
    STRONG,
    TOL,
    WIDTHS,
    arm_metrics,
    draw_digest,
    grouped_oof,
    open_archives,
    refuse_unpublished,
    ridge_scores,
)
from scripts.ml.run_e597_h1_isolated_tiles import (
    EDGE_UM,
    MEAN_TOLERANCE,
    QUANTILES,
    interval,
    load_e563,
    load_selection,
    load_tiler,
    lookup,
    occupancy,
    outer_edge_um,
    read_bag,
    replay,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file
from scripts.ml.run_l2_cm5_soft_sign import purged_indices


EXPERIMENT = "E630"
WIDTH = WIDTHS["h_optimus_1"]
MAPPING_SHA256 = "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"
NONE, NESTED = "none", "nested"
OPEN3, OPEN5, ERODE2 = "opening_3x3", "opening_5x5", "erosion_3x3_twice"
NEIGHBOURS = {k: f"neighbours_{k}_of_8" for k in (3, 5, 7, 8)}
RULES = (OPEN3, *NEIGHBOURS.values(), OPEN5, ERODE2)
CONTROLS = 10
SAMPLE_SEED = 20261211
RANDOM = {r: tuple(f"random_{r}_{k}" for k in range(1, CONTROLS + 1)) for r in RULES}
ARMS = (NONE, *RULES, *(arm for rule in RULES for arm in RANDOM[rule]))
INNER_FOLDS = 5
TIE = 0.001
MAX_REMOVED_FRACTION = 0.5
MAX_FALLBACK_FRACTION = 0.05
GO_DELTA_AUROC = 0.005


# ------------------------------------------------------------------ geometry


def window(grid, radius):
    """The (2r+1)^2 shifted views of a boolean grid (outside counts as background)."""
    p, (h, w), span = np.pad(grid, radius), grid.shape, range(-radius, radius + 1)
    return [
        p[radius + a : radius + a + h, radius + b : radius + b + w]
        for a in span
        for b in span
    ]


def erode(grid, radius=1):
    return np.logical_and.reduce(window(grid, radius))


def dilate(grid, radius=1):
    return np.logical_or.reduce(window(grid, radius))


def rule_grids(grid):
    """Keep grids of every candidate rule and the 8-neighbour CM5 counts."""
    counts = np.sum(window(grid, 1), axis=0, dtype=np.int64) - grid
    keep = {
        OPEN3: dilate(erode(grid)),
        OPEN5: dilate(erode(grid, 2), 2),
        ERODE2: erode(erode(grid)),
    }
    keep |= {name: grid & (counts >= k) for k, name in NEIGHBOURS.items()}
    return keep, counts


def slide_rules(cm5, bag):
    """Keep flags of the bag cells under every rule, from the full CM5 lattice."""
    grid, low = occupancy(cm5)
    if not lookup(grid, low, bag).all():
        raise ValueError("A residual90 bag tile is not a CM5 lattice member")
    keeps, counts = rule_grids(grid)
    keep = {rule: lookup(keeps[rule], low, bag) for rule in RULES}
    lattice = {rule: int((grid & ~keeps[rule]).sum()) for rule in RULES}
    return keep, lattice, np.bincount(lookup(counts, low, bag), minlength=9)


def random_controls(slide, rule, n, removed):
    """Count-matched uniform removals with per-slide fixed seeds."""
    masks = []
    for k in range(1, CONTROLS + 1):
        keep = np.ones(n, dtype=bool)
        if removed:
            key = hashlib.sha256(
                f"{EXPERIMENT}:{SAMPLE_SEED}:{rule}:{slide}:{k}".encode()
            )
            rng = np.random.Generator(
                np.random.PCG64(int.from_bytes(key.digest(), "little"))
            )
            keep[rng.choice(n, size=removed, replace=False)] = False
        masks.append(keep)
    return masks


# ------------------------------------------------------------------ bags


def pool_slide(slide, xy, vectors, full, entry, cm5, tissue):
    """Every arm's mean, which arms are unchanged, and the slide's removal counts."""
    step, rest = np.divmod(
        xy - [entry["grid_origin_x"], entry["grid_origin_y"]], STRIDE
    )
    if rest.any():
        raise ValueError("A residual90 bag tile is off the CM5 lattice")
    keeps, lattice, neighbours = slide_rules(cm5, step)
    n, edge = len(xy), None
    stats = {"tiles": n, "lattice": len(cm5), "neighbours": neighbours, "outside": 0}
    if tissue is not None:
        edge = outer_edge_um(tissue, cm5, step, entry["mpp_x"]) <= EDGE_UM
        key = (tissue[:, 0] << 32) | tissue[:, 1]
        stats["outside"] = int((~np.isin((cm5[:, 0] << 32) | cm5[:, 1], key)).sum())
    stats["edge"] = -1 if edge is None else int(edge.sum())
    masks, controls = [], []
    for rule in RULES:
        keep = keeps[rule]
        would = int((~keep).sum())
        if would == n:  # the preregistered fallback: an emptied slide keeps its bag
            keep = np.ones(n, dtype=bool)
        removed = int((~keep).sum())
        stats[rule] = {
            "would_remove": would,
            "removed": removed,
            "fallback": int(would == n),
            "lattice_removed": lattice[rule],
            "edge_removed": -1 if edge is None else int((edge & ~keep).sum()),
        }
        masks.append(keep)
        controls.extend(random_controls(slide, rule, n, removed))
    masks.extend(controls)
    means = np.empty((len(ARMS), WIDTH), dtype=np.float32)
    unchanged = np.ones(len(ARMS), dtype=bool)
    means[0] = full
    for a, keep in enumerate(masks, 1):
        unchanged[a] = keep.all()
        means[a] = (
            full if unchanged[a] else vectors[keep].mean(axis=0, dtype=np.float64)
        )
    return means, unchanged, stats, masks


def pool_bags(spec, slides, roster, entries, cm5, tissue, scratch):
    archives, receipts = open_archives(spec, roster)
    if receipts != spec["inventory"]:
        raise ValueError("An E563 archive inventory changed")
    position = {s: i for i, s in enumerate(slides)}

    def one(slide):
        archive, i = archives[roster[slide]["split"]], position[slide]
        info = archive.files[slide]
        with _staged_file(
            archive.uri, archive.directory, info["name"], info["bytes"], scratch
        ) as f:
            xy, vectors, full = read_bag(f)
        result = pool_slide(slide, xy, vectors, full, entries[slide], cm5[i], tissue[i])
        return xy[np.lexsort((xy[:, 1], xy[:, 0]))], full, *result

    features = np.empty((len(ARMS), len(slides), WIDTH), dtype=np.float32)
    unchanged = np.empty((len(ARMS), len(slides)), dtype=bool)
    full = np.empty((len(slides), WIDTH), dtype=np.float32)
    stats, hashes, tiles, masks = [], {}, {}, hashlib.sha256()
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for start in range(0, len(slides), 4 * POOL_WORKERS):
            batch = slides[start : start + 4 * POOL_WORKERS]
            for i, result in enumerate(pool.map(one, batch), start):
                xy, full[i], features[:, i], unchanged[:, i], row, kept = result
                split = roster[slides[i]]["split"]
                h = hashes.setdefault(split, hashlib.sha256())
                h.update(np.asarray((len(xy),), dtype="<i8").tobytes())
                h.update(xy.astype("<i8", copy=False).tobytes())
                tiles[split] = tiles.get(split, 0) + len(xy)
                for keep in kept:
                    masks.update(np.packbits(keep).tobytes())
                stats.append(row)
            print(f"Pooled {start + len(batch)}/{len(slides)} slides.", flush=True)
    witness = {
        s: {"tiles": tiles[s], "sha256": hashes[s].hexdigest()} for s in SPLIT_COUNTS
    }
    return features, unchanged, full, stats, witness, masks.hexdigest(), receipts


# ------------------------------------------------------------------ label-blind gate


def removal_summary(stats):
    tiles = np.array([s["tiles"] for s in stats])
    lattice = np.array([s["lattice"] for s in stats])
    known = np.array([s["edge"] >= 0 for s in stats])
    edge = np.array([max(s["edge"], 0) for s in stats])
    result = {
        "slides": len(stats),
        "residual90_tiles": int(tiles.sum()),
        "lattice_cm5_cells": int(lattice.sum()),
        "bag_tiles_by_cm5_neighbour_count": np.sum(
            [s["neighbours"] for s in stats], axis=0
        ).tolist(),
        "edge_available_slides": int(known.sum()),
        "edge200_tiles": int(edge.sum()),
        "cm5_cells_outside_tissue_lattice": sum(s["outside"] for s in stats),
    }
    for rule in RULES:
        removed = np.array([s[rule]["removed"] for s in stats])
        at_edge = sum(max(s[rule]["edge_removed"], 0) for s in stats)
        on_known = int(removed[known].sum())
        fallback = sum(s[rule]["fallback"] for s in stats)
        result[rule] = {
            "would_remove_tiles": sum(s[rule]["would_remove"] for s in stats),
            "removed_tiles": int(removed.sum()),
            "removed_fraction": float(removed.sum() / tiles.sum()),
            "slides_with_removal": int((removed > 0).sum()),
            "slides_losing_over_half": int((removed > tiles / 2).sum()),
            "fallback_slides": fallback,
            "fallback_fraction": fallback / len(stats),
            "removed_per_slide_quantiles": {
                str(q): float(np.quantile(removed, q)) for q in QUANTILES
            },
            "removed_fraction_per_slide_quantiles": {
                str(q): float(np.quantile(removed / tiles, q)) for q in QUANTILES
            },
            "lattice_removed_fraction": sum(s[rule]["lattice_removed"] for s in stats)
            / int(lattice.sum()),
            "removed_edge200_tiles": int(at_edge),
            "edge_slides_removed_tiles": on_known,
            "removed_edge200_share": at_edge / on_known if on_known else None,
        }
    return result


def rule_gate(train):
    """Drop rules by training removal; order the rest from mildest to strongest."""
    dropped = {}
    for rule in RULES:
        reasons = [
            name
            for name, limit in (
                ("removed_fraction", MAX_REMOVED_FRACTION),
                ("fallback_fraction", MAX_FALLBACK_FRACTION),
            )
            if train[rule][name] > limit
        ]
        if reasons:
            dropped[rule] = reasons
    kept = [NONE, *(r for r in RULES if r not in dropped)]
    rank = (NONE, *RULES)
    order = sorted(
        kept,
        key=lambda r: (
            0.0 if r == NONE else train[r]["removed_fraction"],
            rank.index(r),
        ),
    )
    return order, dropped


def calibrate(stats, splits, masks_sha):
    coverage = {
        split: removal_summary(
            [s for s, sp in zip(stats, splits, strict=True) if sp == split]
        )
        for split in SPLIT_COUNTS
    }
    order, dropped = rule_gate(coverage["train"])
    return {
        "edge_um": EDGE_UM,
        "random_controls": CONTROLS,
        "random_seed": SAMPLE_SEED,
        "selection_masks_sha256": masks_sha,
        "max_removed_fraction": MAX_REMOVED_FRACTION,
        "max_fallback_fraction": MAX_FALLBACK_FRACTION,
        "candidate_order_mildest_first": order,
        "dropped_rules": dropped,
        "calibration_stop": len(order) == 1,
        "coverage": coverage,
        "labels_read": False,
    }


def check_e597(coverage, witness):
    """The 3x3 opening and the neighbour counts must match the E597 run exactly."""
    for split, want in witness.items():
        got = coverage[split]
        hist = want["bag_tiles_by_cm5_neighbour_count"]
        same = all(
            got[key] == want[key]
            for key in (
                "residual90_tiles",
                "edge200_tiles",
                "bag_tiles_by_cm5_neighbour_count",
            )
        )
        same &= all(got[OPEN3][key] == value for key, value in want["opened"].items())
        same &= all(
            got[name]["would_remove_tiles"] == sum(hist[:k])
            for k, name in NEIGHBOURS.items()
        )
        if not same:
            raise ValueError(f"The {split} removal counts differ from E597")


# ------------------------------------------------------------------ nested selection


def gram_of(matrix):
    x = matrix.astype(np.float64)
    return x @ x.T


def cohort_scores(gram, target, families, folds, train, val):
    """E563 ``score_cohorts`` from a precomputed Gram matrix (same operations)."""
    oof = grouped_oof(
        gram[np.ix_(train, train)], target[train], families[train], folds[train]
    )
    fit = purged_indices(families, train, val)
    return {COHORTS[0]: oof, COHORTS[1]: ridge_scores(gram, target, fit, val)}


def inner_folds(rows, families, target, scope):
    """Family-grouped, label-stratified 5-fold split of ``rows`` in a fixed hash order."""
    family = families[rows]
    unique, first = np.unique(family, return_inverse=True)
    sums = np.bincount(first, weights=target[rows]) / np.bincount(first)
    order = sorted(
        range(len(unique)),
        key=lambda i: (
            bool(sums[i] >= 0),
            hashlib.sha256(
                f"{EXPERIMENT}:{SEED}:{scope}:{unique[i]}".encode()
            ).hexdigest(),
        ),
    )
    fold_of = np.empty(len(unique), dtype=np.int64)
    fold_of[order] = np.arange(len(unique)) % INNER_FOLDS
    assign = fold_of[first]
    splits = []
    for k in range(INNER_FOLDS):
        fit, held = rows[assign != k], rows[assign == k]
        if len(set(target[fit] >= 0)) != 2 or set(families[fit]) & set(families[held]):
            raise ValueError("An inner fold is infeasible")
        splits.append((fit, held))
    return splits


def select_rule(aucs, order):
    """Highest inner AUROC; ties within 0.001 go to the mildest rule in ``order``."""
    best = max(aucs.values())
    return next(rule for rule in order if aucs[rule] >= best - TIE)


def nested_selection(grams, target, families, folds, train, val, order):
    """Inner CV inside every outer fold and inside the validation fit set."""
    local = cross_validation(
        np.arange(len(train)), folds[train], families[train], target[train]
    )
    scopes = [(f"fold_{k}", train[fit], held) for k, fit, held in local]
    scopes.append(("validation", purged_indices(families, train, val), None))
    ledger = []
    for scope, fit, held in scopes:
        if held is not None and set(families[fit]) & set(families[train[held]]):
            raise ValueError("An outer fit set shares a family with its fold")
        splits = inner_folds(fit, families, target, scope)
        aucs = {}
        for rule in order:
            inner = np.full(len(target), np.nan)
            for inner_fit, inner_held in splits:
                inner[inner_held] = ridge_scores(
                    grams[rule], target, inner_fit, inner_held
                )
            if not np.isfinite(inner[fit]).all():
                raise ValueError("Inner scoring omitted outer training rows")
            aucs[rule] = arm_metrics(target[fit], inner[fit])["auroc"]
        ledger.append(
            {
                "scope": scope,
                "fit_slides": len(fit),
                "inner_folds": INNER_FOLDS,
                "inner_auroc": aucs,
                "chosen": select_rule(aucs, order),
                "held": held,
            }
        )
    return ledger


def assemble(per_rule, ledger, n_train):
    """Nested scores: each outer fold and the validation take their chosen rule."""
    oof = np.full(n_train, np.nan)
    validation = None
    for row in ledger:
        source = per_rule[row["chosen"]]
        if row["held"] is None:
            validation = source[COHORTS[1]]
        else:
            oof[row["held"]] = source[COHORTS[0]][row["held"]]
    if not np.isfinite(oof).all():
        raise ValueError("The outer folds do not cover the training slides")
    return {COHORTS[0]: oof, COHORTS[1]: validation}


# ------------------------------------------------------------------ summaries


def bootstrap_p(delta):
    """Two-sided add-one bootstrap p-value of a paired difference."""
    tail = 1 + min(int((delta <= 0).sum()), int((delta >= 0).sum()))
    return min(1.0, 2 * tail / (len(delta) + 1))


def holm(pvalues):
    names = sorted(pvalues, key=lambda name: (pvalues[name], name))
    adjusted, running = {}, 0.0
    for i, name in enumerate(names):
        running = max(running, min(1.0, (len(names) - i) * pvalues[name]))
        adjusted[name] = running
    return adjusted


def contrast(target, candidate, baseline, boot_c, boot_b):
    """Paired family-bootstrap differences (candidate minus baseline)."""
    d_auc, d_mae = boot_c[0] - boot_b[0], boot_c[1] - boot_b[1]
    c, b = arm_metrics(target, candidate), arm_metrics(target, baseline)
    high = target <= -STRONG
    c_miss, b_miss = high & (candidate >= 0), high & (baseline >= 0)
    return {
        "slides": len(target),
        "delta_auroc": c["auroc"] - b["auroc"],
        "delta_auroc_ci": interval(d_auc),
        "delta_auroc_p": bootstrap_p(d_auc),
        "delta_index_mae": c["index_mae"] - b["index_mae"],
        "delta_index_mae_ci": interval(d_mae),
        "delta_index_mae_p": bootstrap_p(d_mae),
        "delta_wrong_signs": c["wrong_signs"] - b["wrong_signs"],
        "delta_strong_high_risk_misses": c["strong_high_risk_misses"]
        - b["strong_high_risk_misses"],
        "delta_strong_low_risk_flags": c["strong_low_risk_flags"]
        - b["strong_low_risk_flags"],
        "strong_high_risk_misses_corrected": int((b_miss & ~c_miss).sum()),
        "strong_high_risk_misses_introduced": int((c_miss & ~b_miss).sum()),
        "sign_disagreements": int(((candidate >= 0) != (baseline >= 0)).sum()),
        "score_pearson": float(np.corrcoef(candidate, baseline)[0, 1]),
    }


def summarize(target, families, fixed, nested, randoms, expected_draws):
    controls = tuple(f"{NESTED}_random_{k}" for k in range(1, len(randoms) + 1))
    arms = {**fixed, NESTED: nested, **dict(zip(controls, randoms, strict=True))}
    if not all(np.isfinite(s).all() for s in arms.values()):
        raise ValueError("An arm omitted an assessment slide")
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    if draw_digest(draws) != expected_draws:
        raise ValueError("The bootstrap draws differ from E563")
    boot = {
        arm: (
            auc_draws(target >= 0, s, draws),
            np.array([np.abs(s - target)[d].mean() for d in draws]),
        )
        for arm, s in arms.items()
    }
    point = {arm: arm_metrics(target, s) for arm, s in arms.items()}
    result = {
        "slides": len(target),
        "families": len(set(families)),
        "bootstrap_draw_sha256": expected_draws,
        "arm_metrics": {arm: point[arm] for arm in (*fixed, NESTED)},
        "nested_random_controls": {
            key: float(np.mean([point[a][key] for a in controls]))
            for key in ("auroc", "index_mae")
        }
        | {
            "strong_high_risk_misses": [
                point[a]["strong_high_risk_misses"] for a in controls
            ]
        },
        "nested_minus_e563": contrast(
            target, nested, fixed[NONE], boot[NESTED], boot[NONE]
        ),
    }
    random_auc = np.mean([boot[a][0] for a in controls], axis=0)
    random_mae = np.mean([boot[a][1] for a in controls], axis=0)
    result["nested_minus_random_mean"] = {
        "delta_auroc": point[NESTED]["auroc"]
        - result["nested_random_controls"]["auroc"],
        "delta_auroc_ci": interval(boot[NESTED][0] - random_auc),
        "delta_index_mae": point[NESTED]["index_mae"]
        - result["nested_random_controls"]["index_mae"],
        "delta_index_mae_ci": interval(boot[NESTED][1] - random_mae),
        "mean_abs_score_shift_from_e563": float(np.abs(nested - fixed[NONE]).mean()),
        "random_mean_abs_score_shift_from_e563": float(
            np.mean([np.abs(arms[a] - fixed[NONE]).mean() for a in controls])
        ),
    }
    # Descriptive: every fixed rule against E563 and against the 3x3 opening.
    for base, label in ((NONE, "e563"), (OPEN3, OPEN3)):
        if base not in fixed:
            continue
        rows = {
            rule: contrast(target, fixed[rule], fixed[base], boot[rule], boot[base])
            for rule in fixed
            if rule != base
        }
        for metric in ("delta_auroc", "delta_index_mae"):
            adjusted = holm({rule: row[f"{metric}_p"] for rule, row in rows.items()})
            for rule, row in rows.items():
                row[f"{metric}_p_holm"] = adjusted[rule]
        result[f"fixed_minus_{label}"] = rows
    return result


def go_decision(primary):
    """Preregistered go rule on the grouped OOF nested-selection contrasts."""
    versus = primary["nested_minus_e563"]
    checks = {
        "delta_auroc_at_least_0.005": versus["delta_auroc"] >= GO_DELTA_AUROC,
        "delta_auroc_ci_above_0": versus["delta_auroc_ci"][0] > 0,
        "index_mae_ci_upper_not_above_0": versus["delta_index_mae_ci"][1] <= 0,
        "beats_random_ci_above_0": primary["nested_minus_random_mean"][
            "delta_auroc_ci"
        ][0]
        > 0,
    }
    return {
        "checks": checks,
        "go": all(checks.values()),
        "strong_high_risk_net_increase_flag": versus["delta_strong_high_risk_misses"]
        > 0,
    }


# ------------------------------------------------------------------ run


def run(config, output, scratch):
    if output.exists() or not output.parent.is_dir() or not scratch.is_dir():
        raise ValueError(
            "Use a new output and an existing parent and scratch directory"
        )
    refuse_unpublished({"h1_residual90": config["archive"]})
    if (config["reference_roster"]["sha256"], config["data_mapping"]["sha256"]) != (
        ROSTER_SHA256,
        MAPPING_SHA256,
    ):
        raise ValueError("Expected the pinned development roster and mapping")
    started = perf_counter()
    roster = load_reference_roster(config)
    slides = sorted(roster)
    ids, splits = np.array(slides), np.array([roster[s]["split"] for s in slides])
    records = [roster[s]["record_num"] for s in slides]
    families = np.array([canonical_family(r) for r in records])
    folds = np.array([roster[s]["fold"] for s in slides])
    train, val = (np.flatnonzero(splits == name) for name in SPLIT_COUNTS)
    if (len(train), len(val)) != tuple(SPLIT_COUNTS.values()):
        raise ValueError("Unexpected development coverage")
    e597 = config["e597"]

    # Phase 1: custody of E563, the selection and both tiler lattices. No labels.
    pooled, predictions, receipts = load_e563(
        config["e563"], MAPPING_SHA256, config["witnesses"], ids, train, val
    )
    spec = config["selection"]
    entries, selection = load_selection(spec, roster, scratch)
    cm5, cm5_receipt = load_tiler(spec["tiler"], scratch, slides, entries)
    tissue, tissue_receipt = load_tiler(
        spec["tissue_tiler"], scratch, slides, entries, True
    )
    for name, receipt in (("tiler", cm5_receipt), ("tissue_tiler", tissue_receipt)):
        if {k: receipt[k] for k in ("uri", "slides", "tiles")} != e597["tilers"][name]:
            raise ValueError(f"The {name} files differ from the E597 receipt")

    # Phase 2: label-blind pooling of every rule from one read of the E563 bags.
    features, unchanged, full, stats, witness, masks_sha, archive = pool_bags(
        config["archive"], slides, roster, entries, cm5, tissue, scratch
    )
    del cm5, tissue
    if witness != config["coordinates"]:
        raise ValueError(
            "The residual90 bag coordinates differ from the pinned witness"
        )
    deviation = float(np.max(np.abs(full - pooled["features"])))
    if [s["tiles"] for s in stats] != pooled[
        "counts"
    ].tolist() or deviation > MEAN_TOLERANCE:
        raise ValueError("The re-pooled full bags differ from the saved E563 means")
    # The none arm and every unchanged slide use the saved E563 means exactly.
    for a in range(len(ARMS)):
        features[a, unchanged[a]] = pooled["features"][unchanged[a]]
    calibration = calibrate(stats, splits, masks_sha)
    check_e597(calibration["coverage"], e597["coverage"])
    print(json.dumps({"calibration": calibration}, sort_keys=True), flush=True)
    order = calibration["candidate_order_mildest_first"]
    aggregate = {
        "experiment": EXPERIMENT,
        "baseline": "E563 h1_residual90",
        "primary_arm": NESTED,
        "primary_cohort": COHORTS[0],
        "candidate_rules": [NONE, *RULES],
        "e563_inputs": receipts,
        "selection": selection,
        "cm5_tiler": cm5_receipt,
        "tissue_tiler": tissue_receipt,
        "archive_inputs": archive,
        "residual90_coordinates": witness,
        "full_bag_repool_max_abs_difference": deviation,
        "calibration": calibration,
        "test_inputs": [],
    }
    if calibration["calibration_stop"]:
        aggregate["status"] = "calibration_stop"
        return finish(output, aggregate, None, ids, splits, stats, started)

    # Phase 3: labels, the E563 replay gate, the E597 reproduction, then selection.
    mapping = load_membership(check_file(config["data_mapping"]), labels="dev")
    if any(
        s not in mapping or (mapping[s].split, mapping[s].record_num) != (sp, r)
        for s, sp, r in zip(slides, splits, records, strict=True)
    ):
        raise ValueError("Development mapping differs from the frozen roster")
    target = np.array([mapping[s].target for s in slides], dtype=np.float64)
    if not np.isfinite(target).all():
        raise ValueError("Unexpected development labels")
    args = (target, families, folds, train, val)
    with threadpool_limits(limits=POOL_WORKERS, user_api="blas"):
        baseline, replayed = replay(
            pooled["features"], *args[:3], train, val, predictions, config["witnesses"]
        )
        print("The E563 replay matched the recorded witnesses.", flush=True)
        grams = {rule: gram_of(features[ARMS.index(rule)]) for rule in order}
        fixed = {
            rule: baseline if rule == NONE else cohort_scores(grams[rule], *args)
            for rule in order
        }
        reproduction = {}
        if OPEN3 in fixed:
            for cohort, rows in zip(COHORTS, (train, val), strict=True):
                got = arm_metrics(target[rows], fixed[OPEN3][cohort])
                want = e597["opened_metrics"][cohort]
                reproduction[cohort] = max(abs(got[k] - want[k]) for k in want)
            if max(reproduction.values()) > TOL:
                raise ValueError(f"The E597 3x3-opening replay failed: {reproduction}")
            print("The E597 3x3 opening reproduced exactly.", flush=True)
        ledger = nested_selection(grams, target, families, folds, train, val, order)
        del grams
        chosen = sorted({row["chosen"] for row in ledger} - {NONE})
        randoms = {
            rule: [
                cohort_scores(gram_of(features[ARMS.index(arm)]), *args)
                for arm in RANDOM[rule]
            ]
            for rule in chosen
        }
    nested = assemble(fixed, ledger, len(train))
    controls = [
        assemble(
            {NONE: baseline} | {rule: randoms[rule][k] for rule in chosen},
            ledger,
            len(train),
        )
        for k in range(CONTROLS)
    ]
    aggregate["e563_replay"] = replayed
    aggregate["e597_opening_metric_max_abs_diff"] = reproduction
    aggregate["validation_fit_slides"] = len(purged_indices(families, train, val))
    aggregate["inner_selection"] = [
        {k: v for k, v in row.items() if k != "held"}
        | {"assessed_slides": len(val if row["held"] is None else row["held"])}
        for row in ledger
    ]
    outer = [row["chosen"] for row in ledger if row["held"] is not None]
    aggregate["rule_choice_counts"] = {
        "outer_folds": {rule: outer.count(rule) for rule in order},
        "validation": next(r["chosen"] for r in ledger if r["held"] is None),
    }
    aggregate["cohorts"] = {
        name: summarize(
            target[rows],
            families[rows],
            {rule: per[name] for rule, per in fixed.items()},
            nested[name],
            [c[name] for c in controls],
            config["witnesses"][name]["bootstrap_draw_sha256"],
        )
        for name, rows in zip(COHORTS, (train, val), strict=True)
    }
    aggregate["go_rule"] = go_decision(aggregate["cohorts"][COHORTS[0]])
    aggregate["status"] = "scored"
    scores = (
        fixed
        | {NESTED: nested}
        | {f"{NESTED}_random_{k}": c for k, c in enumerate(controls, 1)}
    )
    return finish(output, aggregate, scores, ids, splits, stats, started)


def finish(output, aggregate, scores, ids, splits, stats, started):
    aggregate["elapsed_seconds"] = perf_counter() - started
    with TemporaryDirectory(prefix=".e630-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        counts = {
            k: [s[k] for s in stats] for k in ("tiles", "lattice", "edge", "outside")
        }
        for rule in RULES:
            for key in ("would_remove", "removed", "fallback", "edge_removed"):
                counts[f"{rule}__{key}"] = [s[rule][key] for s in stats]
        np.savez_compressed(
            stage / "selection.private.npz", slide_ids=ids, splits=splits, **counts
        )
        if scores is not None:
            np.savez_compressed(
                stage / "predictions.private.npz",
                slide_ids=ids,
                **{
                    f"{arm}__{name}": v
                    for arm, per in scores.items()
                    for name, v in per.items()
                },
            )
        write_json(stage / "aggregate.json", aggregate)
        artifacts = {p.name: file_digest(p) for p in sorted(stage.iterdir())}
        write_json(
            stage / "manifest.json",
            {
                "experiment": EXPERIMENT,
                "aggregate_sha256": digest(aggregate),
                "artifacts": artifacts,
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
