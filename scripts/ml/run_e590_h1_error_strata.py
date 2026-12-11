"""Stratify the frozen E563 H-optimus-1 residual90 errors (E590).

Evaluation only. Nothing is refitted and no embeddings are read. The worker reads
the saved E563 outputs (``manifest.json``, ``predictions.private.npz`` and the
``counts`` of ``pooled-h1_residual90.private.npz``), verifies them against the E563
manifest digest, and replays every recorded E563 cohort witness to 1e-10 before
any stratum is scored.

Strata are fixed from label-free fields before outcomes are scored:

* residual90 CM5 tile-count tertile, cut points from the 1,428 training slides;
* file format from the pinned development mapping, checked against the E492 lock.

Tumour-cell fraction, recorded grade and blur burden are prespecified factors but
have no pinned source in this Job (see ``BLOCKED``). They still count towards the
Holm family of five factors, so adding them later cannot loosen the correction.

The test split is never opened: only training and validation rows are read, and
only aggregate JSON is printed. No slide identifier is emitted.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import PurePosixPath
from time import perf_counter

import numpy as np

from preprocessing.slide_statistics import load_membership
from scripts.ml.fit_magnification_mask_screen import (
    auc_draws,
    stratified_record_draws,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e563_h1_residual90_ridge import ARMS as E563_ARMS
from scripts.ml.run_e563_h1_residual90_ridge import (
    COHORTS,
    DRAWS,
    PARENTS,
    ROSTER_SHA256,
    SEED,
    SPLIT_COUNTS,
    STRONG,
    TOL,
    arm_metrics,
    draw_digest,
    report,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file


EXPERIMENT = "E590"
BASELINE = "h1_residual90"
SCORED_ARMS = (*PARENTS, *E563_ARMS)
MAPPING_SHA256 = "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"
POOL_NAME = "pooled-h1_residual90.private.npz"
PREDICTIONS_NAME = "predictions.private.npz"
MAX_TILES = 3000
# Recorded E492 training-source lock (evidence/e492-training-source-lock-20261206.json,
# SHA-256 d38b1a55...), the same locks E506 and E551 verify.
FORMAT_ROOTS = {
    ".mrxs": PurePosixPath("/mnt/data/MOU/breast/mammaprint"),
    ".tiff": PurePosixPath("/mnt/projects/quality_control/resampled_mammaprint"),
}
FORMAT_SHA = "baa15ae845c9d20b6891d317655100330a974c605a447522e71fee57ac52aea3"
YEAR_SHA = "0cfdc29f01ff8da97725503b850e146d2b71bd8488d8e48b1b01ff5f08b67949"
FORMAT_COUNTS = {"mrxs": 1198, "tiff": 230}
YEAR_COUNTS = {2023: 266, 2024: 485, 2025: 581, 2026: 96}

TILE = "tile_count_tertile"
FORMAT = "file_format"
FACTORS = (
    TILE,
    "tumour_cell_fraction",
    "recorded_grade",
    FORMAT,
    "blur_burden_within_format",
)
TERTILES = ("t1_low", "t2_middle", "t3_high")
FORMATS = ("mrxs", "tiff")
BLOCKED = {
    "tumour_cell_fraction": (
        "No pinned source. E141 and E149 joined the local assay workbook through "
        "sealed private files that are absent from this checkout and the PVC, and "
        "no workbook digest is recorded."
    ),
    "recorded_grade": (
        "No pinned source. The E489 recorded-grade join is a sealed local file "
        "with no recorded digest (E544 lists it as still to be located)."
    ),
    "blur_burden_within_format": (
        "The I17 slide blur metric is not registered. The E473 retained PIQE "
        "table (E480 CSV SHA-256 6eb192b2...) exists only as an in-Job "
        "reconstruction (E543) and is not persisted at a pinned path."
    ),
}
MIN_STRATUM = 20
LEVEL = 0.05
PERMUTATIONS = DRAWS
METRICS = ("auroc", "index_mae")
DRAW_METRICS = (
    "auroc",
    "index_mae",
    "wrong_sign_rate",
    "strong_high_risk_miss_rate",
    "strong_low_risk_flag_rate",
)


# ------------------------------------------------------------------ inputs


def array_digest(array) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def slide_formats(mapping_path, roster, ids, *, strict=True):
    """File format from the pinned mapping path, as E506 derived it.

    Test rows are skipped before their path is read. With ``strict=False`` a
    slide outside the E492 format roots returns ``None`` instead of raising.
    """
    wanted = set(ids)
    observed = {}
    with open(mapping_path, newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["split"] not in SPLIT_COUNTS:
                continue
            path = PurePosixPath(row["path"])
            if path.stem not in wanted:
                continue
            ext = path.suffix.casefold()
            if roster[path.stem]["split"] != row["split"] or path.stem in observed:
                raise ValueError("A development format record is ambiguous")
            if path.parent != FORMAT_ROOTS.get(ext):
                if strict:
                    raise ValueError("A development format is outside the E492 roots")
                return None
            observed[path.stem] = ext[1:]
    if set(observed) != wanted:
        raise ValueError("Missing development format record")
    return np.asarray([observed[slide] for slide in ids], dtype="<U4")


def accession_years(families):
    return np.asarray([int(f.partition("/")[0]) for f in families], dtype="<i8")


def verify_training_metadata(formats, years):
    counts = {f: int((formats == f).sum()) for f in FORMATS}
    years_seen = dict(zip(*np.unique(years, return_counts=True), strict=True))
    if (
        array_digest(formats) != FORMAT_SHA
        or counts != FORMAT_COUNTS
        or array_digest(years) != YEAR_SHA
        or {int(k): int(v) for k, v in years_seen.items()} != YEAR_COUNTS
    ):
        raise ValueError("Format or accession year differs from the E492 lock")


def load_e563(spec, witness, ids, train, val):
    """Read the E563 counts and scores bound by the recorded manifest digest."""
    if spec["manifest"]["sha256"] != witness["manifest_sha256"]:
        raise ValueError("The E563 manifest pin differs from the recorded aggregate")
    manifest = json.loads(check_file(spec["manifest"]).read_bytes())
    artifacts = manifest["artifacts"]
    if (
        manifest["experiment"] != "E563"
        or manifest["roster_sha256"] != ROSTER_SHA256
        or manifest["mapping_sha256"] != MAPPING_SHA256
        or manifest["head_sha256"] != witness["head_sha256"]
        or artifacts.get("reference-head.npz") != witness["head_sha256"]
    ):
        raise ValueError("The E563 manifest does not bind this roster and head")
    pool = check_file({"path": spec["pool"]["path"], "sha256": artifacts[POOL_NAME]})
    saved = check_file(
        {"path": spec["predictions"]["path"], "sha256": artifacts[PREDICTIONS_NAME]}
    )
    with np.load(pool, allow_pickle=False) as arrays:
        if set(arrays.files) != {"slide_ids", "counts", "features"}:
            raise ValueError("Unexpected E563 pool arrays")
        observed, counts = arrays["slide_ids"], arrays["counts"]
    if (
        not np.array_equal(observed, ids)
        or counts.shape != ids.shape
        or counts.dtype.kind not in "iu"
        or ((counts <= 0) | (counts > MAX_TILES)).any()
    ):
        raise ValueError("The E563 tile counts do not cover the exact roster")
    keys = {f"{arm}__{cohort}" for arm in SCORED_ARMS for cohort in COHORTS}
    with np.load(saved, allow_pickle=False) as arrays:
        if set(arrays.files) != keys | {"train_ids", "val_ids"}:
            raise ValueError("Unexpected E563 prediction arrays")
        if not (
            np.array_equal(arrays["train_ids"], ids[train])
            and np.array_equal(arrays["val_ids"], ids[val])
        ):
            raise ValueError("E563 predictions are not in roster order")
        scores = {
            arm: {
                cohort: arrays[f"{arm}__{cohort}"].astype(np.float64)
                for cohort in COHORTS
            }
            for arm in SCORED_ARMS
        }
    for arm in SCORED_ARMS:
        for cohort, rows in zip(COHORTS, (train, val), strict=True):
            if (
                scores[arm][cohort].shape != (len(rows),)
                or not np.isfinite(scores[arm][cohort]).all()
            ):
                raise ValueError("E563 predictions are incomplete")
    receipts = {
        "e563_manifest_sha256": spec["manifest"]["sha256"],
        "e563_head_sha256": manifest["head_sha256"],
        "e563_pool_sha256": artifacts[POOL_NAME],
        "e563_predictions_sha256": artifacts[PREDICTIONS_NAME],
    }
    return counts.astype(np.int64), scores, receipts


def max_difference(observed, expected):
    """Largest absolute difference between two JSON-like trees (inf on mismatch)."""
    if isinstance(expected, dict):
        if not isinstance(observed, dict) or set(observed) != set(expected):
            return float("inf")
        return max(
            (max_difference(observed[k], expected[k]) for k in expected), default=0.0
        )
    if isinstance(expected, list):
        if not isinstance(observed, (list, tuple)) or len(observed) != len(expected):
            return float("inf")
        return max(
            (max_difference(a, b) for a, b in zip(observed, expected, strict=True)),
            default=0.0,
        )
    if isinstance(expected, (str, bool)) or expected is None:
        return 0.0 if observed == expected else float("inf")
    if isinstance(expected, int):
        return 0.0 if observed == expected else float("inf")
    return abs(float(observed) - float(expected))


# ------------------------------------------------------------------ strata


def tertile_cuts(training_counts):
    """Label-blind tertile cut points of the training residual90 tile counts."""
    cuts = np.quantile(np.asarray(training_counts, dtype=np.float64), (1 / 3, 2 / 3))
    if not cuts[0] < cuts[1]:
        raise ValueError("Degenerate tile-count tertiles")
    return [float(c) for c in cuts]


def tertile_labels(counts, cuts):
    return np.where(
        counts <= cuts[0], TERTILES[0], np.where(counts <= cuts[1], *TERTILES[1:])
    )


# ------------------------------------------------------------------ metrics


def auroc(labels, score, mask):
    """AUROC of the rows in ``mask``; NaN when a class is absent."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(auc_draws(labels, score, [np.flatnonzero(mask)])[0])


def draw_metrics(target, score, draws):
    """Per-draw stratum metrics; ``draws`` hold cohort row indices with repeats."""
    labels = target >= 0
    error = np.abs(score - target)
    wrong = labels != (score >= 0)
    high, low = target <= -STRONG, target >= STRONG
    miss, flag = high & (score >= 0), low & (score < 0)

    def rate(hit, eligible):
        out = np.full(len(draws), np.nan)
        for i, draw in enumerate(draws):
            total = eligible[draw].sum()
            if total:
                out[i] = hit[draw].sum() / total
        return out

    with np.errstate(divide="ignore", invalid="ignore"):
        auc = auc_draws(labels, score, draws)
    return {
        "auroc": auc,
        "index_mae": np.array([error[d].mean() if d.size else np.nan for d in draws]),
        "wrong_sign_rate": rate(wrong, np.ones_like(wrong)),
        "strong_high_risk_miss_rate": rate(miss, high),
        "strong_low_risk_flag_rate": rate(flag, low),
    }


def interval(values):
    finite = values[np.isfinite(values)]
    return {
        "ci95": [float(q) for q in np.quantile(finite, (0.025, 0.975))]
        if finite.size
        else None,
        "undefined_draws": int(values.size - finite.size),
    }


def point_rates(metrics, slides):
    return {
        "wrong_sign_rate": metrics["wrong_signs"] / slides,
        "strong_high_risk_miss_rate": metrics["strong_high_risk_misses"]
        / metrics["strong_high_risk_eligible"]
        if metrics["strong_high_risk_eligible"]
        else None,
        "strong_low_risk_flag_rate": metrics["strong_low_risk_flags"]
        / metrics["strong_low_risk_eligible"]
        if metrics["strong_low_risk_eligible"]
        else None,
    }


def summarize_stratum(target, score, families, mask, draws):
    slides, rest = int(mask.sum()), int((~mask).sum())
    entry = {"slides": slides, "families": len(set(families[mask]))}
    labels = target >= 0
    if min(slides, rest) < MIN_STRATUM:
        return entry | {"suppressed": f"fewer than {MIN_STRATUM} slides"}
    if any(labels[m].all() or not labels[m].any() for m in (mask, ~mask)):
        return entry | {"suppressed": "single recorded sign"}
    inside_point = arm_metrics(target[mask], score[mask])
    rest_point = arm_metrics(target[~mask], score[~mask])
    inside = draw_metrics(target, score, [d[mask[d]] for d in draws])
    outside = draw_metrics(target, score, [d[~mask[d]] for d in draws])
    return entry | {
        "metrics": inside_point | point_rates(inside_point, slides),
        "intervals": {name: interval(inside[name]) for name in DRAW_METRICS},
        "stratum_minus_rest": {
            "delta_auroc": inside_point["auroc"] - rest_point["auroc"],
            "delta_auroc_ci": interval(inside["auroc"] - outside["auroc"]),
            "delta_index_mae": inside_point["index_mae"] - rest_point["index_mae"],
            "delta_index_mae_ci": interval(inside["index_mae"] - outside["index_mae"]),
        },
    }


def summarize_factor(target, score, families, labels, levels, draws):
    return {
        level: summarize_stratum(target, score, families, labels == level, draws)
        for level in levels
    }


# ------------------------------------------------------------------ heterogeneity


def exchangeable_cells(families, blocks):
    """Families move together; they swap only with families of the same block pattern.

    Rows inside a family are ordered by block so that a swap maps each slide onto
    a slide of the same block.
    """
    members = {}
    for row, family in enumerate(families):
        members.setdefault(family, []).append(row)
    cells = {}
    for rows in members.values():
        rows = sorted(rows, key=lambda r: (str(blocks[r]), r))
        key = (len(rows), tuple(str(blocks[r]) for r in rows))
        cells.setdefault(key, []).append(rows)
    return [np.asarray(cell, dtype=np.int64) for _, cell in sorted(cells.items())]


def permuted(labels, cells, rng):
    out = labels.copy()
    for cell in cells:
        if len(cell) > 1:
            out[cell] = labels[cell[rng.permutation(len(cell))]]
    return out


def dispersion(target, score, labels, levels):
    """Slide-weighted squared deviation of stratum AUROC and MAE from the pool."""
    positive = target >= 0
    error = np.abs(score - target)
    every = np.ones(len(target), dtype=bool)
    pooled = (auroc(positive, score, every), float(error.mean()))
    total = np.zeros(2)
    for level in levels:
        mask = labels == level
        if not mask.any():
            continue
        weight = mask.mean()
        local = (auroc(positive, score, mask), float(error[mask].mean()))
        total += weight * (np.asarray(local) - pooled) ** 2
    return total


def permutation_test(target, score, families, labels, levels, blocks, seed):
    observed = dispersion(target, score, labels, levels)
    cells = exchangeable_cells(families, blocks)
    rng = np.random.default_rng(seed)
    null = np.array(
        [
            dispersion(target, score, permuted(labels, cells, rng), levels)
            for _ in range(PERMUTATIONS)
        ]
    )
    exceed = np.isnan(null) | (null >= observed - 1e-15)
    p = (1 + exceed.sum(axis=0)) / (PERMUTATIONS + 1)
    return {
        "exchangeable_family_cells": len(cells),
        **{
            name: {"observed": float(observed[i]), "p": float(p[i])}
            for i, name in enumerate(METRICS)
        },
    }


def holm(pvalues, family_size):
    """Holm step-down over the prespecified family; untested factors count in m."""
    if len(pvalues) > family_size:
        raise ValueError("More tests than the prespecified family")
    adjusted, running = {}, 0.0
    for rank, (name, p) in enumerate(sorted(pvalues.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, (family_size - rank) * p))
        adjusted[name] = running
    return adjusted


def excludes_zero(ci):
    return ci is not None and (ci[0] > 0 or ci[1] < 0)


def flags(factors, adjusted):
    found = []
    for factor, strata in factors.items():
        for level, entry in strata.items():
            if "stratum_minus_rest" not in entry:
                continue
            delta = entry["stratum_minus_rest"]
            for metric in METRICS:
                if adjusted[metric].get(factor, 1.0) < LEVEL and excludes_zero(
                    delta[f"delta_{metric}_ci"]["ci95"]
                ):
                    found.append({"factor": factor, "stratum": level, "metric": metric})
    return found


# ------------------------------------------------------------------ run


def run(config):
    started = perf_counter()
    witness = config["witness"]
    if (
        config["reference_roster"]["sha256"] != ROSTER_SHA256
        or config["data_mapping"]["sha256"] != MAPPING_SHA256
    ):
        raise ValueError("Supply the pinned development roster and mapping")
    roster = load_reference_roster(config)
    mapping_path = check_file(config["data_mapping"])
    ids = np.array(sorted(roster))
    splits = np.array([roster[s]["split"] for s in ids])
    records = [roster[s]["record_num"] for s in ids]
    families = np.array([canonical_family(r) for r in records])
    train, val = (np.flatnonzero(splits == name) for name in SPLIT_COUNTS)
    if (len(train), len(val)) != tuple(SPLIT_COUNTS.values()):
        raise ValueError("Unexpected development coverage")
    counts, scores, receipts = load_e563(config["e563"], witness, ids, train, val)
    if int(counts.sum()) != witness["residual90_tiles"]:
        raise ValueError("Residual90 tile total differs from E563")

    # Fix every stratum from label-free fields before any outcome is scored.
    cuts = tertile_cuts(counts[train])
    formats = slide_formats(mapping_path, roster, ids[train])
    years = accession_years(families[train])
    verify_training_metadata(formats, years)
    strata = {
        COHORTS[0]: {TILE: tertile_labels(counts[train], cuts), FORMAT: formats},
        COHORTS[1]: {TILE: tertile_labels(counts[val], cuts)},
    }
    val_formats = slide_formats(mapping_path, roster, ids[val], strict=False)
    if val_formats is not None:
        strata[COHORTS[1]][FORMAT] = val_formats
    levels = {TILE: TERTILES, FORMAT: FORMATS}
    blocks = np.char.add(np.char.add(formats, "-"), years.astype(str))
    assignment = {
        cohort: {factor: array_digest(labels) for factor, labels in per.items()}
        for cohort, per in strata.items()
    }

    # Outcomes: labels first, then the E563 witness replay, then the strata.
    mapping = load_membership(mapping_path, labels="dev")
    if any(
        mapping[s].split != sp or mapping[s].record_num != r
        for s, sp, r in zip(ids, splits, records, strict=True)
    ):
        raise ValueError("Development mapping differs from the frozen roster")
    target = np.array([mapping[s].target for s in ids], dtype=np.float64)
    if not np.isfinite(target).all():
        raise ValueError("Missing development labels")
    rows = dict(zip(COHORTS, (train, val), strict=True))
    replay = {}
    for cohort, cohort_rows in rows.items():
        rebuilt = report(
            cohort,
            target[cohort_rows],
            families[cohort_rows],
            {arm: scores[arm][cohort] for arm in SCORED_ARMS},
        )
        replay[cohort] = max_difference(rebuilt, witness["cohorts"][cohort])
        if replay[cohort] > TOL:
            raise ValueError(f"The E563 {cohort} witness did not replay")

    results, draw_sha = {}, {}
    for cohort, cohort_rows in rows.items():
        y, fam = target[cohort_rows], families[cohort_rows]
        score = scores[BASELINE][cohort]
        draws = stratified_record_draws(y >= 0, fam, DRAWS, SEED)
        draw_sha[cohort] = draw_digest(draws)
        if draw_sha[cohort] != witness["cohorts"][cohort]["bootstrap_draw_sha256"]:
            raise ValueError("Bootstrap draws differ from E563")
        results[cohort] = {
            "slides": len(y),
            "families": len(set(fam)),
            "pooled_metrics": arm_metrics(y, score),
            "factors": {
                factor: summarize_factor(y, score, fam, labels, levels[factor], draws)
                for factor, labels in strata[cohort].items()
            },
        }

    primary = COHORTS[0]
    y, fam = target[train], families[train]
    score = scores[BASELINE][primary]
    heterogeneity = {
        factor: permutation_test(
            y, score, fam, labels, levels[factor], np.zeros(len(y), dtype=int), SEED
        )
        for factor, labels in strata[primary].items()
    }
    adjusted = {
        metric: holm(
            {f: test[metric]["p"] for f, test in heterogeneity.items()}, len(FACTORS)
        )
        for metric in METRICS
    }
    for factor, test in heterogeneity.items():
        for metric in METRICS:
            test[metric]["holm_p"] = adjusted[metric][factor]
    results[primary]["heterogeneity"] = heterogeneity
    secondary = permutation_test(
        y, score, fam, strata[primary][TILE], TERTILES, blocks, SEED
    )

    return {
        "experiment": EXPERIMENT,
        "baseline": "E563 " + BASELINE,
        "primary_cohort": primary,
        "inputs": receipts
        | {"roster_sha256": ROSTER_SHA256, "mapping_sha256": MAPPING_SHA256},
        "test_inputs": [],
        "e563_replay": {
            "tolerance": TOL,
            "max_abs_difference": replay,
            "residual90_tiles": int(counts.sum()),
            "bootstrap_draw_sha256": draw_sha,
        },
        "bootstrap": {"draws": DRAWS, "seed": SEED, "unit": "normalized_family"},
        "permutation": {
            "permutations": PERMUTATIONS,
            "seed": SEED,
            "unit": "normalized_family",
            "statistic": "slide-weighted squared deviation of stratum metric from pooled",
        },
        "minimum_reported_stratum_slides": MIN_STRATUM,
        "strata": {
            TILE: {
                "source": "E563 pooled-h1_residual90 counts",
                "training_cut_points": cuts,
                "rule": "t1 <= first cut < t2 <= second cut < t3",
            },
            FORMAT: {
                "source": "development mapping path suffix and root",
                "training_lock": {"format_sha256": FORMAT_SHA, "year_sha256": YEAR_SHA},
                "validation_resolved": val_formats is not None,
            },
        },
        "stratum_assignment_sha256": assignment,
        "join_coverage": {
            cohort: {
                factor: {
                    "available": len(rows[cohort]) if factor in strata[cohort] else 0,
                    "total": len(rows[cohort]),
                }
                for factor in FACTORS
            }
            for cohort in COHORTS
        },
        "blocked_factors": BLOCKED,
        "holm": {"family_size": len(FACTORS), "level": LEVEL},
        "flags": flags(results[primary]["factors"], adjusted),
        "secondary": {"tile_count_tertile_within_format_and_year": secondary},
        "cohorts": results,
        "elapsed_seconds": perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    with open(args.config, "rb") as stream:
        result = run(json.loads(stream.read()))
    print(json.dumps(result, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
