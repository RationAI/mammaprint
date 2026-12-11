"""Score the frozen E563 predictions with a fuller regression and agreement panel (E587).

Reads only the saved E563 outputs (predictions, aggregate and manifest) and the
pinned development roster and mapping. Nothing is refitted and no score moves.

Order of work:

1. Verify the E563 manifest against its pinned SHA-256 and the predictions and
   aggregate against the manifest.
2. Replay the E563 witnesses from the saved predictions: AUROC and index MAE to
   1e-10, wrong signs and strong-case counts exactly, the bootstrap draw digests,
   and the paired H-optimus-1 minus Virchow2 dAUROC and dMAE with their intervals.
   Any difference stops the run before a new metric is computed.
3. Score the panel for both residual90 arms on grouped OOF (primary) and reused
   validation (descriptive) with the E563 normalized-family bootstrap draws, and
   pair the arms draw by draw.

The roster holds train and validation slides only, and test labels are never
parsed. The aggregate carries no slide identifiers.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.stats import rankdata

from preprocessing.slide_statistics import file_digest, load_membership, write_json
from scripts.ml.fit_magnification_mask_screen import (
    auc_draws,
    stratified_record_draws,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e563_h1_residual90_ridge import (
    COHORTS,
    DRAWS,
    ROSTER_SHA256,
    SEED,
    SPLIT_COUNTS,
    STRONG,
    TOL,
    arm_metrics,
    draw_digest,
    paired_contrast,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file


EXPERIMENT = "E587"
H1, VIRCHOW = "h1_residual90", "virchow2_residual90"
ARMS = (H1, VIRCHOW)
CONTRAST = f"{H1}_minus_{VIRCHOW}"
MAPPING_SHA256 = "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"
E563_MANIFEST_SHA256 = (
    "7486f55ac57a509cf1bbed48b7dbda5d92e5b8d4d5d8242aa0a289353e057d68"
)
E563_ARTIFACTS = {
    "predictions": "predictions.private.npz",
    "aggregate": "aggregate.json",
}
RECORDED_BAND = 0.15
PREDICTED_BAND = 0.155  # The frozen E490 low-confidence band.
CUTOFFS = tuple(round(step / 10, 1) for step in range(-6, 7))
MIN_CLASS = {"grouped_oof_1428": 30, "validation_304": 15}
REPLAY_VALUES = ("auroc", "index_mae")
REPLAY_COUNTS = (
    "wrong_signs",
    "strong_high_risk_eligible",
    "strong_high_risk_misses",
    "strong_low_risk_eligible",
    "strong_low_risk_flags",
)
REPLAY_CONTRAST = (
    "delta_auroc",
    "delta_auroc_ci",
    "delta_index_mae",
    "delta_index_mae_ci",
)
SHIFT_METRICS = ("lin_ccc", "calibration_slope", "calibration_intercept")


def cutoff_name(cutoff):
    return f"auroc_cutoff_{cutoff:+.1f}"


BANDS = {"auroc_recorded_band": RECORDED_BAND, "auroc_predicted_band": PREDICTED_BAND}
HIGHER_BETTER = (
    "auroc",
    "pearson",
    "spearman",
    "lin_ccc",
    "r_squared",
    "auprc_low_risk_positive",
    "auprc_high_risk_positive",
    "mcc",
    "balanced_accuracy",
    "sign_kappa",
    "four_tier_exact_accuracy",
    "four_tier_kappa",
    *BANDS,
    *map(cutoff_name, CUTOFFS),
)
LOWER_BETTER = (
    "index_mae",
    "wrong_sign_rate",
    "strong_high_risk_miss_rate",
    "strong_low_risk_flag_rate",
    "calibration_slope_abs_error",
    "calibration_intercept_abs_error",
)
# Subgroup AUROCs checked for a near-zero difference when the whole-range one is not.
EXTREME = tuple(cutoff_name(c) for c in CUTOFFS if abs(c) >= STRONG)


# ------------------------------------------------------------------ metrics
# tiers, kappa and intervals copy the E311 definitions, and correlation and
# sign_kappa the E287 ones (tests check equality). Importing E311 pulls in E287,
# and the two do not fit in the 120 KiB Job payload beside the E563 package.


def tiers(index):
    return np.select([index <= -0.57, index < 0, index <= 0.355], [0, 1, 2], default=3)


def kappa(tier):
    count = int(tier.sum())
    observed_agreement = np.trace(tier) / count
    expected_agreement = (tier.sum(axis=0) @ tier.sum(axis=1)) / count**2
    if expected_agreement == 1:
        return np.nan
    return (observed_agreement - expected_agreement) / (1 - expected_agreement)


def intervals(samples, replicates):
    valid = np.asarray(samples)[np.isfinite(samples)]
    return {
        "ci95": (
            np.quantile(valid, (0.025, 0.975)).tolist()
            if len(valid) >= 0.95 * replicates
            else None
        ),
        "valid_draws": len(valid),
    }


def auroc_from_ranks(labels, ranks):
    """Mann-Whitney AUROC with midranks; ``labels`` marks the positive class."""
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives:
        return np.nan
    u = ranks[labels].sum() - positives * (positives + 1) / 2
    return float(u / (positives * negatives))


def auroc(labels, score):
    return auroc_from_ranks(labels, rankdata(score))


def average_precision(labels, score):
    """Step-wise average precision over distinct thresholds (sklearn definition)."""
    order = np.argsort(-score, kind="stable")
    ordered = score[order]
    last = np.r_[np.flatnonzero(np.diff(ordered)), len(ordered) - 1]
    tp = np.cumsum(labels[order])[last].astype(np.float64)
    if not len(tp) or not tp[-1]:
        return np.nan
    precision = tp / (last + 1)
    recall = tp / tp[-1]
    return float(np.diff(recall, prepend=0.0) @ precision)


def correlation(a, b):
    """Pearson r."""
    a, b = a - a.mean(), b - b.mean()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a @ b) / denominator) if denominator else np.nan


def sign_kappa(labels, calls):
    """Cohen's kappa of the two sign calls."""
    observed, predicted = labels.mean(), calls.mean()
    chance = observed * predicted + (1 - observed) * (1 - predicted)
    agreement = np.mean(labels == calls)
    return float((agreement - chance) / (1 - chance)) if chance < 1 else np.nan


def concordance(target, score):
    """Lin's concordance correlation coefficient with population moments."""
    dt, ds = target - target.mean(), score - score.mean()
    n = len(target)
    denominator = (dt @ dt + ds @ ds) / n + (target.mean() - score.mean()) ** 2
    return float(2 * (dt @ ds) / n / denominator) if denominator else np.nan


def calibration(target, score):
    """Ordinary least squares of the recorded index on the prediction."""
    ds = score - score.mean()
    variance = ds @ ds
    if not variance:
        return np.nan, np.nan
    slope = float(ds @ (target - target.mean()) / variance)
    return slope, float(target.mean() - slope * score.mean())


def r_squared(target, score):
    """Coefficient of determination of the raw prediction (sklearn r2_score)."""
    total = np.sum((target - target.mean()) ** 2)
    return float(1 - np.sum((target - score) ** 2) / total) if total else np.nan


def matthews(labels, calls):
    tp = float(np.sum(labels & calls))
    tn = float(np.sum(~labels & ~calls))
    fp = float(np.sum(~labels & calls))
    fn = float(np.sum(labels & ~calls))
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / denominator if denominator else 0.0


def rate(flags):
    return float(flags.mean()) if len(flags) else np.nan


def tier_table(target, score):
    return np.bincount(4 * tiers(target) + tiers(score), minlength=16).reshape(4, 4)


def panel(target, score):
    """Every panel metric for one (possibly resampled) cohort; NaN where undefined."""
    labels, calls = target >= 0, score >= 0
    slope, intercept = calibration(target, score)
    ranks = rankdata(score)
    table = tier_table(target, score)
    values = {
        "auroc": auroc_from_ranks(labels, ranks),
        "index_mae": float(np.abs(target - score).mean()),
        "pearson": correlation(target, score),
        "spearman": correlation(rankdata(target), ranks),
        "lin_ccc": concordance(target, score),
        "r_squared": r_squared(target, score),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        "auprc_low_risk_positive": average_precision(labels, score),
        "auprc_high_risk_positive": average_precision(~labels, -score),
        "mcc": matthews(labels, calls),
        "balanced_accuracy": (rate(calls[labels]) + rate(~calls[~labels])) / 2,
        "sign_kappa": sign_kappa(labels, calls),
        "four_tier_exact_accuracy": float(np.trace(table) / len(target)),
        "four_tier_kappa": float(kappa(table)),
        "wrong_sign_rate": float(np.mean(labels != calls)),
        "strong_high_risk_miss_rate": rate(calls[target <= -STRONG]),
        "strong_low_risk_flag_rate": rate(~calls[target >= STRONG]),
    }
    for name, width in BANDS.items():
        source = target if name == "auroc_recorded_band" else score
        rows = np.abs(source) < width
        values[name] = auroc(labels[rows], score[rows])
    for cutoff in CUTOFFS:
        values[cutoff_name(cutoff)] = auroc_from_ranks(target >= cutoff, ranks)
    return values


def support(target, score, min_class):
    """Observed class counts for the banded and cutoff AUROCs, and whether each runs."""
    labels = target >= 0
    gates = {}
    for name, width in BANDS.items():
        source = target if name == "auroc_recorded_band" else score
        rows = np.abs(source) < width
        counts = {
            "slides": int(rows.sum()),
            "low_risk": int((rows & labels).sum()),
            "high_risk": int((rows & ~labels).sum()),
        }
        gates[name] = counts | {
            "evaluable": min(counts["low_risk"], counts["high_risk"]) >= min_class
        }
    for cutoff in CUTOFFS:
        above = int((target >= cutoff).sum())
        gates[cutoff_name(cutoff)] = {
            "at_or_above": above,
            "below": len(target) - above,
            "evaluable": min(above, len(target) - above) >= min_class,
        }
    return gates


def bootstrap(target, score, draws):
    rows = [panel(target[draw], score[draw]) for draw in draws]
    return {name: np.array([row[name] for row in rows]) for name in rows[0]}


def finite(value):
    return float(value) if value is not None and np.isfinite(value) else None


def describe(point, samples, gates):
    rows = {}
    for name, value in point.items():
        if name in gates and not gates[name]["evaluable"]:
            rows[name] = {"estimate": None, "ci95": None, "skipped": "class minimum"}
        else:
            rows[name] = {
                "estimate": finite(value),
                **intervals(samples[name], len(samples[name])),
            }
    return rows


def excludes_zero(ci):
    return ci is not None and (ci[0] > 0 or ci[1] < 0)


def contrast_panel(point, samples, gates):
    """Paired H1 minus Virchow2 differences and the two E587 flag rules."""
    rows = {}
    for name in point[H1]:
        if name in gates[H1] and not (
            gates[H1][name]["evaluable"] and gates[VIRCHOW][name]["evaluable"]
        ):
            continue
        delta = samples[H1][name] - samples[VIRCHOW][name]
        rows[name] = {
            "delta": finite(point[H1][name] - point[VIRCHOW][name]),
            **intervals(delta, len(delta)),
        }
    for name, ideal in (("calibration_slope", 1.0), ("calibration_intercept", 0.0)):
        error = {arm: np.abs(samples[arm][name] - ideal) for arm in ARMS}
        rows[f"{name}_abs_error"] = {
            "delta": finite(
                abs(point[H1][name] - ideal) - abs(point[VIRCHOW][name] - ideal)
            ),
            **intervals(error[H1] - error[VIRCHOW], len(error[H1])),
        }
    whole = rows["auroc"]
    direction = np.sign(whole["delta"] or 0.0)
    opposite = []
    for name, row in rows.items():
        orientation = 1 if name in HIGHER_BETTER else -1 if name in LOWER_BETTER else 0
        if orientation and direction and excludes_zero(row["ci95"]):
            better = orientation * (1 if row["ci95"][0] > 0 else -1)
            if better == -direction:
                opposite.append(name)
    near_zero = []
    if excludes_zero(whole["ci95"]):
        near_zero = [
            name
            for name in (*BANDS, *EXTREME)
            if name in rows
            and rows[name]["ci95"] is not None
            and not excludes_zero(rows[name]["ci95"])
        ]
    return rows, {
        "opposite_to_delta_auroc": sorted(opposite),
        "near_zero_while_whole_range_is_not": near_zero,
    }


def strong_transitions(target, candidate, reference):
    """Strong-case calls that the candidate corrects or introduces against the reference."""
    new, old = candidate >= 0, reference >= 0
    high, low = target <= -STRONG, target >= STRONG
    return {
        "strong_high_risk_misses": {
            "reference": int((high & old).sum()),
            "candidate": int((high & new).sum()),
            "corrected": int((high & old & ~new).sum()),
            "introduced": int((high & ~old & new).sum()),
        },
        "strong_low_risk_flags": {
            "reference": int((low & ~old).sum()),
            "candidate": int((low & ~new).sum()),
            "corrected": int((low & ~old & new).sum()),
            "introduced": int((low & old & ~new).sum()),
        },
    }


# ------------------------------------------------------------------ replay


def close(got, want):
    return np.allclose(
        np.asarray(got, float), np.asarray(want, float), rtol=0, atol=TOL
    )


def replay(target, scores, expected):
    """Stop unless the saved predictions reproduce the recorded E563 arm metrics."""
    differences = {}
    for arm, score in scores.items():
        got, want = arm_metrics(target, score), expected[arm]
        if any(got[key] != want[key] for key in REPLAY_COUNTS) or not all(
            close(got[key], want[key]) for key in REPLAY_VALUES
        ):
            raise ValueError(f"{arm} did not replay the E563 witnesses")
        differences[arm] = max(abs(got[key] - want[key]) for key in REPLAY_VALUES)
    return differences


def cohort_report(cohort, target, families, scores, expected):
    replayed = replay(target, scores, expected["arm_metrics"])
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    if draw_digest(draws) != expected["bootstrap_draw_sha256"]:
        raise ValueError("The bootstrap draws differ from E563")
    e563 = paired_contrast(target, scores[H1], scores[VIRCHOW], draws)
    if not all(close(e563[key], expected["contrast"][key]) for key in REPLAY_CONTRAST):
        raise ValueError("The paired H1 minus Virchow2 contrast did not replay E563")
    print(f"{cohort}: the E563 witnesses replayed.", flush=True)

    min_class = MIN_CLASS[cohort]
    point, samples, gates = {}, {}, {}
    for arm, score in scores.items():
        point[arm] = panel(target, score)
        samples[arm] = bootstrap(target, score, draws)
        gates[arm] = support(target, score, min_class)
        shared = auc_draws(target >= 0, score, draws)
        if np.max(np.abs(samples[arm]["auroc"] - shared)) > TOL:
            raise ValueError(
                "Panel AUROC draws differ from the shared paired bootstrap"
            )
    contrast, flags = contrast_panel(point, samples, gates)
    return {
        "slides": len(target),
        "families": len(set(families)),
        "low_risk": int((target >= 0).sum()),
        "high_risk": int((target < 0).sum()),
        "min_class_slides": min_class,
        "bootstrap_draw_sha256": expected["bootstrap_draw_sha256"],
        "e563_replay": {
            "max_abs_difference": replayed,
            "arm_metrics": {arm: arm_metrics(target, s) for arm, s in scores.items()},
            "contrast": {key: e563[key] for key in REPLAY_CONTRAST},
        },
        "arms": {
            arm: {
                "panel": describe(point[arm], samples[arm], gates[arm]),
                "support": gates[arm],
                "four_tier_confusion": tier_table(target, scores[arm]).tolist(),
            }
            for arm in ARMS
        },
        "contrast": {
            "name": CONTRAST,
            "panel": contrast,
            "flags": flags,
            "transitions": strong_transitions(target, scores[H1], scores[VIRCHOW]),
        },
    }


# ------------------------------------------------------------------ inputs


def verify_e563(spec, expected):
    """Check the manifest pin, the artifacts against it and the saved aggregate."""
    if spec["manifest"]["sha256"] != E563_MANIFEST_SHA256:
        raise ValueError("Expected the pinned E563 manifest")
    manifest = json.loads(check_file(spec["manifest"]).read_bytes())
    if (
        manifest.get("experiment") != "E563"
        or manifest.get("roster_sha256") != ROSTER_SHA256
        or manifest.get("mapping_sha256") != MAPPING_SHA256
    ):
        raise ValueError(
            "The E563 manifest names another experiment, roster or mapping"
        )
    paths = {}
    for key, name in E563_ARTIFACTS.items():
        paths[key] = check_file(
            {"path": spec[key]["path"], "sha256": manifest["artifacts"][name]}
        )
    aggregate = json.loads(paths["aggregate"].read_bytes())
    if (
        aggregate.get("experiment") != "E563"
        or aggregate.get("head_sha256") != manifest.get("head_sha256")
        or aggregate.get("paired_family_bootstrap_draws") != DRAWS
        or aggregate.get("paired_family_bootstrap_seed") != SEED
    ):
        raise ValueError("The saved E563 aggregate does not match its manifest")
    for cohort in COHORTS:
        saved, want = aggregate["cohorts"][cohort], expected[cohort]
        if saved["bootstrap_draw_sha256"] != want["bootstrap_draw_sha256"] or not all(
            close(saved["arm_metrics"][arm][key], want["arm_metrics"][arm][key])
            for arm in ARMS
            for key in (*REPLAY_VALUES, *REPLAY_COUNTS)
        ):
            raise ValueError("The saved E563 aggregate differs from the evidence copy")
    receipts = {
        "manifest_sha256": E563_MANIFEST_SHA256,
        "head_sha256": manifest["head_sha256"],
        **{
            f"{key}_sha256": manifest["artifacts"][E563_ARTIFACTS[key]] for key in paths
        },
    }
    return paths["predictions"], receipts


def load_development(config):
    if (
        config["reference_roster"]["sha256"] != ROSTER_SHA256
        or config["data_mapping"]["sha256"] != MAPPING_SHA256
    ):
        raise ValueError("Expected the pinned development roster and mapping")
    roster = load_reference_roster(config)
    mapping = load_membership(check_file(config["data_mapping"]), labels="dev")
    ids = np.array(sorted(roster))
    splits = np.array([roster[s]["split"] for s in ids])
    records = [roster[s]["record_num"] for s in ids]
    if any(
        s not in mapping or mapping[s].split != split or mapping[s].record_num != record
        for s, split, record in zip(ids, splits, records, strict=True)
    ):
        raise ValueError("Development mapping differs from the frozen roster")
    target = np.array([mapping[s].target for s in ids], dtype=np.float64)
    families = np.array([canonical_family(record) for record in records])
    rows = {name: np.flatnonzero(splits == name) for name in SPLIT_COUNTS}
    if {name: len(r) for name, r in rows.items()} != SPLIT_COUNTS or not np.isfinite(
        target
    ).all():
        raise ValueError("Unexpected development coverage")
    return ids, target, families, rows


def load_predictions(path, ids, rows):
    """Saved E563 scores, aligned to the roster order they were written in."""
    with np.load(path, allow_pickle=False) as saved:
        if not (
            np.array_equal(saved["train_ids"], ids[rows["train"]])
            and np.array_equal(saved["val_ids"], ids[rows["val"]])
        ):
            raise ValueError("The E563 prediction order differs from the roster")
        scores = {
            cohort: {
                arm: np.asarray(saved[f"{arm}__{cohort}"], dtype=np.float64)
                for arm in ARMS
            }
            for cohort in COHORTS
        }
    for cohort, split in zip(COHORTS, SPLIT_COUNTS, strict=True):
        for score in scores[cohort].values():
            if score.shape != (SPLIT_COUNTS[split],) or not np.isfinite(score).all():
                raise ValueError("A saved E563 score vector is incomplete")
    return scores


# ------------------------------------------------------------------ run


def run(config, output):
    if output.exists() or not output.parent.is_dir():
        raise ValueError("Use a new output directory under an existing parent")
    started = perf_counter()
    predictions, receipts = verify_e563(config["e563"], config["expected"])
    ids, target, families, rows = load_development(config)
    scores = load_predictions(predictions, ids, rows)
    cohorts = {
        cohort: cohort_report(
            cohort,
            target[rows[split]],
            families[rows[split]],
            scores[cohort],
            config["expected"][cohort],
        )
        for cohort, split in zip(COHORTS, SPLIT_COUNTS, strict=True)
    }
    shift = {}
    for arm in ARMS:
        shift[arm] = {}
        for metric in SHIFT_METRICS:
            oof, val = (
                cohorts[c]["arms"][arm]["panel"][metric]["estimate"] for c in COHORTS
            )
            shift[arm][metric] = {
                COHORTS[0]: oof,
                COHORTS[1]: val,
                "validation_minus_oof": None if None in (oof, val) else val - oof,
            }
    aggregate = {
        "experiment": EXPERIMENT,
        "source_experiment": "E563",
        "e563_inputs": receipts,
        "roster_sha256": ROSTER_SHA256,
        "mapping_sha256": MAPPING_SHA256,
        "test_inputs": [],
        "paired_family_bootstrap_draws": DRAWS,
        "paired_family_bootstrap_seed": SEED,
        "sign_rule": "index >= 0 is low risk",
        "strong_threshold": STRONG,
        "recorded_band": RECORDED_BAND,
        "predicted_band": PREDICTED_BAND,
        "label_cutoffs": list(CUTOFFS),
        "extreme_cutoffs": list(EXTREME),
        "primary_cohort": COHORTS[0],
        "contrast": CONTRAST,
        "cohorts": cohorts,
        "calibration_shift": shift,
        "elapsed_seconds": perf_counter() - started,
    }
    with TemporaryDirectory(prefix=".e587-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        write_json(stage / "aggregate.json", aggregate)
        write_json(
            stage / "manifest.json",
            {
                "experiment": EXPERIMENT,
                "e563_manifest_sha256": E563_MANIFEST_SHA256,
                "roster_sha256": ROSTER_SHA256,
                "mapping_sha256": MAPPING_SHA256,
                "artifacts": {p.name: file_digest(p) for p in sorted(stage.iterdir())},
            },
        )
        aggregate["manifest_sha256"] = file_digest(stage / "manifest.json")
        stage.rename(output)
    return aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    aggregate = run(json.loads(args.config.read_bytes()), args.output)
    print(json.dumps(aggregate, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
