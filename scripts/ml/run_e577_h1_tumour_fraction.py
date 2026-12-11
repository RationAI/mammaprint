"""Append slide tumour-fraction covariates to the frozen E563 H-optimus-1 ridge (E577).

The E563 recipe is unchanged: slide mean of the H-optimus-1 L1 CM5 residual90 tile
vectors, fit-only centered-feature-energy normalization, ridge alpha 1 and an
unpenalized intercept. The candidates append fit-standardised scalars to the
normalized embedding block of that ridge.

Order of work:

1. Custody and replay. The E563 manifest must match its pinned SHA-256 and every
   artifact read must match the manifest. E563 grouped OOF and validation scores are
   refitted from the pooled H1 means and must match the AUROC, index MAE and saved
   per-slide witnesses to 1e-10 before anything else is read.
2. Mask tumour fraction. Per development slide, the residual90 L2 CM5 tile count
   divided by the residual90 L2 tissue tile count. Both counts come from the
   published L2 Virchow2 residual90 bags (only ``x`` and ``y`` are read, never the
   vectors) on one 112-pixel L2 grid. Every CM5 coordinate must lie in the tissue
   bag, every ratio must be in (0, 1], and a pile-up at the 3,000-tile ceiling stops
   the Job because a capped count would bias the ratio. Saved counts from an earlier
   run can be supplied instead, bound by their SHA-256.
3. Lab-recorded tumour-cell fraction. Off unless the config names a table with a
   pinned SHA-256 (see ``load_lab``). No pinned copy of the assay workbook join exists,
   so without it that arm is reported as blocked and only the mask arm is scored.
4. Arms, scored on the five original grouped folds and on the reused validation
   cohort with a head fitted on training minus the overlapping families. Imputation
   medians, the missing indicator and every standardisation are fitted on the fit
   rows of each head only. Paired contrasts against E563 use the E563 bootstrap draws
   (2,000, seed 20261205), checked against the recorded draw digests.

The test split is never opened: only train and validation bags are listed and the
lab table may hold development rows only. Per-slide counts stay on the protected
volume; the aggregate printed to stdout holds no slide identifiers.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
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
from scripts.ml.pool_magnification_masks import Archive, coordinates
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e563_h1_residual90_ridge import (
    ALPHA,
    COHORTS,
    DRAWS,
    ROSTER_SHA256,
    SEED,
    SPLIT_COUNTS,
    STRONG,
    TOL,
    WIDTHS,
    CoordinateDigest,
    arm_metrics,
    draw_digest,
    paired_contrast,
    refuse_unpublished,
    score_cohorts,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file, solve_dual
from scripts.ml.run_l2_cm5_soft_sign import purged_indices


EXPERIMENT = "E577"
BASELINE = "e563"
H1 = "h1_residual90"
MAPPING_SHA256 = "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"
E563_FILES = (f"pooled-{H1}.private.npz", "predictions.private.npz", "aggregate.json")
MASK, LAB, BOTH = "mask_fraction", "lab_fraction", "mask_and_lab_fraction"
BAGS = ("cm5_residual90", "tissue_residual90")
L2_STRIDE = 112
CAP = 3000
CAP_PILEUP = 0.01  # Share of slides exactly at the ceiling that marks a capped bag.
COUNTS = "tile-counts.private.npz"
COUNT_KEYS = {"slide_ids", "splits", *BAGS}
LAB_COLUMNS = ("slide_id", "tumour_cell_fraction", "source_workbook")
MIN_DELTA_AUROC = 0.005
POOL_WORKERS = 8
THREADS = 4
QUANTILES = (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)
LAB_BLOCKED = (
    "No pinned source. E141 and E149 joined the assay workbook through sealed local "
    "files that are absent from this checkout and the PVC, and no workbook digest is "
    "recorded (E590 found the same). Supply a development-only CSV with columns "
    "slide_id, tumour_cell_fraction (percent 0-100, blank when not recorded) and "
    "source_workbook, built with the E141 exact assay-identity join, and pin its "
    "SHA-256."
)


# ------------------------------------------------------------------ E563 (as E586)


def development(config):
    """Roster order, targets, folds and families exactly as E563 built them."""
    if (
        config["reference_roster"]["sha256"] != ROSTER_SHA256
        or config["data_mapping"]["sha256"] != MAPPING_SHA256
    ):
        raise ValueError("Expected the pinned development roster and mapping")
    roster = load_reference_roster(config)
    mapping = load_membership(check_file(config["data_mapping"]), labels="dev")
    ids = np.array(sorted(roster))
    splits = np.array([roster[s]["split"] for s in ids])
    records = np.array([roster[s]["record_num"] for s in ids])
    if any(
        s not in mapping
        or mapping[s].split != sp
        or mapping[s].record_num != r
        or mapping[s].target is None
        for s, sp, r in zip(ids, splits, records, strict=True)
    ):
        raise ValueError("Development mapping differs from the frozen roster")
    target = np.array([mapping[s].target for s in ids], dtype=np.float64)
    train, val = (np.flatnonzero(splits == name) for name in SPLIT_COUNTS)
    if (len(train), len(val)) != tuple(SPLIT_COUNTS.values()) or not np.isfinite(
        target
    ).all():
        raise ValueError("Unexpected development coverage")
    folds = np.array([roster[s]["fold"] for s in ids])
    families = np.array([canonical_family(r) for r in records])
    return ids, splits, target, folds, families, train, val


def load_e563(spec, witnesses, ids, train, val):
    """Verify the E563 manifest, artifacts and saved aggregate before parsing."""
    root = Path(spec["directory"])
    if file_digest(root / "manifest.json") != spec["manifest_sha256"]:
        raise ValueError("The E563 manifest differs from the pinned digest")
    manifest = json.loads((root / "manifest.json").read_bytes())
    if (
        manifest.get("experiment") != "E563"
        or manifest.get("roster_sha256") != ROSTER_SHA256
        or manifest.get("mapping_sha256") != MAPPING_SHA256
        or manifest.get("head_sha256") != spec["head_sha256"]
    ):
        raise ValueError("The E563 manifest does not describe the pinned baseline")
    receipts = {"manifest.json": spec["manifest_sha256"]}
    for name in E563_FILES:
        expected = manifest.get("artifacts", {}).get(name)
        if not isinstance(expected, str) or file_digest(root / name) != expected:
            raise ValueError(f"E563 artifact digest mismatch: {name}")
        receipts[name] = expected
    saved = json.loads((root / "aggregate.json").read_bytes())
    if (
        saved.get("experiment") != "E563"
        or saved.get("head_sha256") != spec["head_sha256"]
    ):
        raise ValueError("The saved E563 aggregate is not the pinned baseline")
    for cohort in COHORTS:
        metrics = saved["cohorts"][cohort]["arm_metrics"][H1]
        expected = witnesses[cohort]
        if (
            metrics["auroc"] != expected["auroc"]
            or metrics["index_mae"] != expected["index_mae"]
            or saved["cohorts"][cohort]["bootstrap_draw_sha256"]
            != expected["bootstrap_draw_sha256"]
        ):
            raise ValueError(
                f"The saved E563 aggregate differs from the {cohort} witness"
            )
    with np.load(root / E563_FILES[0], allow_pickle=False) as data:
        slides, features = data["slide_ids"], data["features"]
    with np.load(root / E563_FILES[1], allow_pickle=False) as data:
        saved_ids = data["train_ids"], data["val_ids"]
        predictions = {c: data[f"{H1}__{c}"] for c in COHORTS}
    if (
        not np.array_equal(slides, ids)
        or not np.array_equal(saved_ids[0], ids[train])
        or not np.array_equal(saved_ids[1], ids[val])
        or features.shape != (len(ids), WIDTHS["h_optimus_1"])
        or not np.isfinite(features).all()
    ):
        raise ValueError("E563 artifacts are not the pooled development roster")
    return features, predictions, receipts


def replay(features, target, families, folds, train, val, predictions, witnesses):
    """Refit E563 from the pooled means and require its witnesses to 1e-10."""
    scores = score_cohorts(features, target, families, folds, train, val)
    result = {}
    for cohort, rows in zip(COHORTS, (train, val), strict=True):
        metrics = arm_metrics(target[rows], scores[cohort])
        expected = witnesses[cohort]
        metric = max(
            abs(metrics["auroc"] - expected["auroc"]),
            abs(metrics["index_mae"] - expected["index_mae"]),
        )
        score = float(np.max(np.abs(scores[cohort] - predictions[cohort])))
        if metric > TOL or score > TOL:
            raise ValueError(f"The E563 {cohort} replay failed: {metric}, {score}")
        result[cohort] = {
            "metric_max_abs_difference": metric,
            "score_max_abs_difference": score,
        }
    return scores, result


def miss_transitions(target, candidate, baseline):
    high = target <= -STRONG
    c_miss, b_miss = high & (candidate >= 0), high & (baseline >= 0)
    return {
        "strong_high_risk_misses_corrected": int((b_miss & ~c_miss).sum()),
        "strong_high_risk_misses_introduced": int((c_miss & ~b_miss).sum()),
        "sign_disagreements": int(((candidate >= 0) != (baseline >= 0)).sum()),
    }


# ------------------------------------------------------------------ L2 counts


def open_bags(uris, roster):
    """List one bag's train and validation archives; the test archive is never named."""
    archives, receipts = {}, {}
    for scope in SPLIT_COUNTS:
        listing = Archive.open(uris[scope])
        expected = {s for s, row in roster.items() if row["split"] == scope}
        wrong = (listing.files.keys() & roster.keys()) - expected
        if expected - listing.files.keys() or wrong:
            raise ValueError(
                f"The {scope} archive does not match the development roster"
            )
        allowed = {name: listing.files[name] for name in sorted(expected)}
        inventory = {
            n: {"name": e["name"], "bytes": e["bytes"]} for n, e in allowed.items()
        }
        if any(
            type(e["bytes"]) is not int or e["bytes"] <= 0 for e in inventory.values()
        ):
            raise ValueError("Invalid archive member size")
        archives[scope] = Archive(listing.uri, listing.directory, allowed)
        receipts[scope] = {
            "uri": uris[scope],
            "members": len(inventory),
            "listed_bytes": sum(e["bytes"] for e in inventory.values()),
            "inventory_sha256": digest(inventory),
        }
    return archives, receipts


def bag_coordinates(path):
    """Tile coordinates of one bag; the embedding column is never read."""
    with pq.ParquetFile(path) as source:
        rows = source.metadata.num_rows
        table = source.read(columns=["x", "y"], use_threads=False)
    xy = coordinates(table, L2_STRIDE, "L2 residual90 bag")
    if rows <= 0 or len(xy) != rows:
        raise ValueError("Empty L2 residual90 bag or row count mismatch")
    return xy


def keys(xy):
    return xy[:, 0] * (1 << 32) + xy[:, 1]


def count_bags(bags, ids, roster, scratch):
    """Per-slide residual90 tile counts of both L2 bags and CM5-in-tissue misses."""
    refuse_unpublished(bags)
    opened = {bag: open_bags(bags[bag]["uris"], roster) for bag in BAGS}

    def one(slide):
        result = []
        for bag in BAGS:
            archive = opened[bag][0][roster[slide]["split"]]
            info = archive.files[slide]
            with _staged_file(
                archive.uri, archive.directory, info["name"], info["bytes"], scratch
            ) as staged:
                result.append(bag_coordinates(staged))
        return result

    counts = {bag: np.empty(len(ids), dtype=np.int64) for bag in BAGS}
    hashes = {bag: CoordinateDigest() for bag in BAGS}
    outside_slides = outside_tiles = 0
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for position, (slide, (cm5, tissue)) in enumerate(
            zip(ids, pool.map(one, ids), strict=True)
        ):
            for bag, xy in zip(BAGS, (cm5, tissue), strict=True):
                counts[bag][position] = len(xy)
                hashes[bag].update(slide, xy)
            missing = int((~np.isin(keys(cm5), keys(tissue))).sum())
            outside_slides += missing > 0
            outside_tiles += missing
            if (position + 1) % 100 == 0 or position + 1 == len(ids):
                print(f"Counted {position + 1}/{len(ids)} slides.", flush=True)
    if outside_tiles:
        raise ValueError(
            f"{outside_tiles} CM5 tiles on {outside_slides} slides are not in the "
            "tissue bag, so the ratio would mix two tiling geometries"
        )
    receipts = {
        bag: {
            "archives": opened[bag][1],
            "coordinate_sha256": hashes[bag].hexdigest(),
        }
        for bag in BAGS
    }
    return counts, receipts


def load_counts(spec, ids, splits):
    """Counts saved by an earlier E577 run, bound by their SHA-256."""
    with np.load(check_file(spec), allow_pickle=False) as data:
        if set(data.files) != COUNT_KEYS:
            raise ValueError("Unexpected saved count arrays")
        saved = {key: data[key] for key in COUNT_KEYS}
    if not np.array_equal(saved["slide_ids"], ids) or not np.array_equal(
        saved["splits"], splits
    ):
        raise ValueError("Saved counts are not in the development roster order")
    return {bag: saved[bag].astype(np.int64) for bag in BAGS}


def summary(values):
    return {f"q{round(q * 100):03d}": float(np.quantile(values, q)) for q in QUANTILES}


def check_counts(counts, splits):
    """Positivity, CM5 within tissue, and no pile-up at the 3,000-tile ceiling."""
    cm5, tissue = (counts[bag] for bag in BAGS)
    if (cm5 <= 0).any() or (tissue <= 0).any():
        raise ValueError("Every development slide needs both residual90 bags")
    if (cm5 > tissue).any():
        raise ValueError("A CM5 count exceeds its tissue count")
    report = {}
    for bag in BAGS:
        at_cap = int((counts[bag] == CAP).sum())
        above = int((counts[bag] > CAP).sum())
        if at_cap > CAP_PILEUP * len(splits):
            raise ValueError(f"The {bag} counts pile up at {CAP} tiles: capped bags")
        report[bag] = {
            "slides_at_3000": at_cap,
            "slides_above_3000": above,
            **{
                scope: {
                    "tiles": int(counts[bag][splits == scope].sum()),
                    "per_slide": summary(counts[bag][splits == scope]),
                }
                for scope in SPLIT_COUNTS
            },
        }
    return report


# ------------------------------------------------------------------ lab fraction


def load_lab(spec, ids):
    """Recorded tumour-cell fraction per development slide (percent, NaN if absent).

    Refused unless the file matches its pinned SHA-256, holds exactly the
    development roster (so no test slide can enter) and every value is in [0, 100].
    """
    if not isinstance(spec.get("sha256"), str) or len(spec["sha256"]) != 64:
        raise ValueError("The lab fraction table needs a pinned SHA-256")
    raw = check_file(spec).read_bytes()
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))
    if not rows or tuple(rows[0]) != LAB_COLUMNS:
        raise ValueError(f"The lab table must have columns {', '.join(LAB_COLUMNS)}")
    table = {}
    for row in rows:
        slide = row["slide_id"].strip()
        if slide in table:
            raise ValueError("Duplicate slide in the lab table")
        text = row["tumour_cell_fraction"].strip()
        value = float(text) if text else np.nan
        if text and not 0 <= value <= 100:
            raise ValueError("A tumour-cell fraction is outside 0-100")
        source = row["source_workbook"].strip()
        if text and not source:
            raise ValueError("A recorded fraction has no source workbook")
        table[slide] = (value, source or "none")
    if set(table) != set(ids):
        raise ValueError("The lab table must hold exactly the development roster")
    fraction = np.array([table[s][0] for s in ids], dtype=np.float64)
    workbook = np.array([table[s][1] for s in ids])
    return fraction, workbook


def scalar_auroc(target, values):
    labels = target >= 0
    if labels.all() or not labels.any():
        return None
    return float(auc_draws(labels, values, [np.arange(len(values))])[0])


def rates(target, groups, missing):
    return {
        str(group): {
            "slides": int((groups == group).sum()),
            "missing": int(missing[groups == group].sum()),
            "recorded_low_risk_share": float((target[groups == group] >= 0).mean()),
        }
        for group in np.unique(groups)
    }


def lab_checks(target, families, workbook, fraction, rows):
    """Leakage and deployability checks on one cohort's rows."""
    y, value, missing = target[rows], fraction[rows], np.isnan(fraction[rows])
    sign = np.where(y >= 0, "recorded_low_risk", "recorded_high_risk")
    years = np.array([int(f.partition("/")[0]) for f in families[rows]])
    recorded = ~missing
    return {
        "slides": len(rows),
        "recorded": int(recorded.sum()),
        "missing_by_recorded_sign": rates(y, sign, missing),
        "missing_by_accession_year": rates(y, years, missing),
        "missing_by_source_workbook": rates(y, workbook[rows], missing),
        "fraction_alone_auroc_recorded_rows": scalar_auroc(
            y[recorded], value[recorded]
        ),
        "missing_indicator_alone_auroc": scalar_auroc(y, missing.astype(np.float64)),
        "recorded_fraction_percent": summary(value[recorded])
        if recorded.any()
        else None,
    }


# ------------------------------------------------------------------ scoring


def covariates(arm, mask, lab, fit):
    """Raw covariate columns for one head; lab imputation uses fit rows only."""
    columns, names = [], []
    if arm in (MASK, BOTH):
        columns.append(mask)
        names.append("mask_fraction")
    if arm in (LAB, BOTH):
        missing = np.isnan(lab)
        observed = lab[fit][~missing[fit]]
        if not len(observed):
            raise ValueError("A fit partition has no recorded tumour-cell fraction")
        columns += [np.where(missing, np.median(observed), lab), missing.astype(float)]
        names += ["lab_fraction_imputed", "lab_fraction_missing"]
    return np.column_stack(columns) if columns else np.empty((len(mask), 0)), names


def augmented_scores(gram, raw, target, fit, assess):
    """E563 dual ridge with fit-standardised scalars appended to the embedding block.

    The embedding block is centered and divided by the fit partition's centered
    feature energy exactly as ``dual_predictions`` does. Each scalar is centered and
    scaled by its fit mean and SD (ddof 0); a scalar that is constant on the fit rows
    gets weight zero. With no scalars the scores equal ``dual_predictions``.
    """
    k = gram[np.ix_(fit, fit)]
    mean = k.mean(axis=0)
    variance = float(k.diagonal().mean() - mean.mean())
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("A fit partition has no usable centered feature energy")
    center = raw[fit].mean(axis=0)
    scale = raw[fit].std(axis=0)
    usable = scale > 0
    z = np.zeros_like(raw, dtype=np.float64)
    z[:, usable] = (raw[:, usable] - center[usable]) / scale[usable]
    coefficients, intercept = solve_dual(
        k / variance + z[fit] @ z[fit].T, target[fit], ALPHA
    )
    cross = (gram[np.ix_(assess, fit)] - mean) / variance + z[assess] @ z[fit].T
    weights = z[fit].T @ coefficients[:, 0]
    return (cross @ coefficients + intercept)[:, 0], weights, center, scale


def head_report(names, weights, center, scale, fit):
    return {
        "fit_slides": len(fit),
        **{
            name: {
                "coefficient_per_fit_sd": float(w),
                "fit_mean": float(c),
                "fit_sd": float(s),
                "coefficient_per_unit": float(w / s) if s > 0 else 0.0,
            }
            for name, w, c, s in zip(names, weights, center, scale, strict=True)
        },
    }


def score_arm(arm, gram, target, families, folds, train, val, mask, lab):
    """Grouped OOF over training and the family-purged validation head."""
    oof = np.full(len(target), np.nan)
    heads = []
    for fold, fit, held in cross_validation(train, folds, families, target):
        raw, names = covariates(arm, mask, lab, fit)
        oof[held], *head = augmented_scores(gram, raw, target, fit, held)
        heads.append({"fold": fold, **head_report(names, *head, fit)})
    if not np.isfinite(oof[train]).all():
        raise ValueError("Grouped OOF omitted training rows")
    fit = purged_indices(families, train, val)
    raw, names = covariates(arm, mask, lab, fit)
    validation, *head = augmented_scores(gram, raw, target, fit, val)
    heads.append({"fold": "validation", **head_report(names, *head, fit)})
    return {COHORTS[0]: oof[train], COHORTS[1]: validation}, heads


def decision(contrast):
    """Go rule: dAUROC >= +0.005 with CI above zero and index MAE not worse.

    "Not worse" is the register convention: the paired upper bound of d index
    MAE is at most zero (as in E586).
    """
    gain = (
        contrast["delta_auroc"] >= MIN_DELTA_AUROC and contrast["delta_auroc_ci"][0] > 0
    )
    mae_not_worse = contrast["delta_index_mae_ci"][1] <= 0
    return {
        "min_delta_auroc": MIN_DELTA_AUROC,
        "auroc_gain_with_ci_above_zero": bool(gain),
        "index_mae_point_not_above_zero": bool(contrast["delta_index_mae"] <= 0),
        "index_mae_ci_upper_not_above_zero": bool(mae_not_worse),
        "go": bool(gain and mae_not_worse),
    }


def compare(cohort, target, families, scores, expected_draws):
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    if draw_digest(draws) != expected_draws:
        raise ValueError(f"The {cohort} bootstrap draws differ from E563")
    base = scores[BASELINE]
    return {
        "cohort": cohort,
        "slides": len(target),
        "families": len(set(families)),
        "bootstrap_draw_sha256": expected_draws,
        "arm_metrics": {arm: arm_metrics(target, s) for arm, s in scores.items()},
        "contrasts": {
            f"{arm}_minus_{BASELINE}": paired_contrast(target, s, base, draws)
            | miss_transitions(target, s, base)
            for arm, s in scores.items()
            if arm != BASELINE
        },
    }


def mask_checks(target, families, mask, rows, scores):
    """Distribution, scalar-alone AUROC and correlations of the mask fraction."""
    y, m = target[rows], mask[rows]
    return {
        "slides": len(rows),
        "families": len(set(families[rows])),
        "mask_fraction": summary(m),
        "mask_fraction_alone_auroc": scalar_auroc(y, m),
        "pearson_with_index": float(np.corrcoef(m, y)[0, 1]),
        "pearson_with_e563_residual": float(np.corrcoef(m, y - scores)[0, 1]),
    }


# ------------------------------------------------------------------ run


def run(config, output=None, scratch=None):
    if output is not None and (output.exists() or not output.parent.is_dir()):
        raise ValueError("Use a new output inside an existing parent directory")
    started = perf_counter()
    ids, splits, target, folds, families, train, val = development(config)
    witnesses = config["witnesses"]
    features, predictions, receipts = load_e563(
        config["e563"], witnesses, ids, train, val
    )
    lab_spec = config.get("lab_fraction")
    with threadpool_limits(limits=THREADS, user_api="blas"):
        baseline, replayed = replay(
            features, target, families, folds, train, val, predictions, witnesses
        )
    print("The E563 replay matched the recorded witnesses.", flush=True)

    if config.get("counts") is not None:
        counts = load_counts(config["counts"], ids, splits)
        count_inputs = {"saved_counts_sha256": config["counts"]["sha256"]}
    else:
        roster = {
            s: {"split": sp}
            for s, sp in zip(ids.tolist(), splits.tolist(), strict=True)
        }
        counts, count_inputs = count_bags(config["bags"], ids.tolist(), roster, scratch)
    count_report = check_counts(counts, splits)
    mask = counts["cm5_residual90"] / counts["tissue_residual90"]
    if lab_spec is not None:
        lab, workbook = load_lab(lab_spec, ids)
        arms = (MASK, LAB, BOTH)
    else:
        lab, workbook = np.full(len(ids), np.nan), None
        arms = (MASK,)

    x = features.astype(np.float64)
    scores, heads = {c: {BASELINE: baseline[c]} for c in COHORTS}, {}
    with threadpool_limits(limits=THREADS, user_api="blas"):
        gram = x @ x.T
        empty, _ = score_arm(None, gram, target, families, folds, train, val, mask, lab)
        for cohort in COHORTS:
            if np.max(np.abs(empty[cohort] - baseline[cohort])) > TOL:
                raise ValueError(f"The augmented solver misses E563 on {cohort}")
        for arm in arms:
            arm_scores, heads[arm] = score_arm(
                arm, gram, target, families, folds, train, val, mask, lab
            )
            for cohort in COHORTS:
                scores[cohort][arm] = arm_scores[cohort]

    cohorts = {}
    for cohort, rows in zip(COHORTS, (train, val), strict=True):
        cohorts[cohort] = compare(
            cohort,
            target[rows],
            families[rows],
            scores[cohort],
            witnesses[cohort]["bootstrap_draw_sha256"],
        )
        cohorts[cohort]["mask_fraction_checks"] = mask_checks(
            target, families, mask, rows, baseline[cohort]
        )
        if lab_spec is not None:
            cohorts[cohort]["lab_fraction_checks"] = lab_checks(
                target, families, workbook, lab, rows
            )
    primary = cohorts[COHORTS[0]]
    primary["decision"] = {
        arm: decision(primary["contrasts"][f"{arm}_minus_{BASELINE}"]) for arm in arms
    }
    aggregate = {
        "experiment": EXPERIMENT,
        "recipe": "E563 ridge plus fit-standardised scalars appended to the "
        "energy-normalized embedding block, alpha 1",
        "baseline": "E563 h1_residual90",
        "card_primary_arm": BOTH,
        "decision_arm": BOTH if lab_spec is not None else MASK,
        "arms": list(arms),
        "lab_fraction": (
            {"status": "pinned", "sha256": lab_spec["sha256"]}
            if lab_spec is not None
            else {"status": "blocked", "reason": LAB_BLOCKED}
        ),
        "paired_family_bootstrap_draws": DRAWS,
        "paired_family_bootstrap_seed": SEED,
        "e563_inputs": receipts,
        "e563_replay": replayed,
        "l2_count_inputs": count_inputs,
        "l2_counts": count_report,
        "test_inputs": [],
        "covariate_heads": heads,
        "primary_cohort": COHORTS[0],
        "cohorts": cohorts,
    }
    if output is not None:
        with TemporaryDirectory(prefix=".e577-", dir=output.parent) as temp:
            stage = Path(temp) / "result"
            stage.mkdir(mode=0o700)
            np.savez_compressed(stage / COUNTS, slide_ids=ids, splits=splits, **counts)
            aggregate["counts_sha256"] = file_digest(stage / COUNTS)
            aggregate["elapsed_seconds"] = perf_counter() - started
            write_json(stage / "aggregate.json", aggregate)
            write_json(
                stage / "manifest.json",
                {
                    "experiment": EXPERIMENT,
                    "e563_manifest_sha256": config["e563"]["manifest_sha256"],
                    "artifacts": {
                        p.name: file_digest(p) for p in sorted(stage.iterdir())
                    },
                },
            )
            aggregate["manifest_sha256"] = file_digest(stage / "manifest.json")
            stage.rename(output)
    else:
        aggregate["elapsed_seconds"] = perf_counter() - started
    return aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if not args.scratch.is_dir():
        raise ValueError("Use an existing scratch directory")
    aggregate = run(json.loads(args.config.read_bytes()), args.output, args.scratch)
    print(json.dumps(aggregate, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
