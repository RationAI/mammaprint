"""Fit and compare slide-level ridge heads for a mask and magnification screen."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import roc_auc_score

from ml.ridge_screening import grouped_splits, ridge_path
from preprocessing.slide_statistics import file_digest
from scripts.ml.magnification_mask_policies import (
    cm5_fallback_limits,
    load_reference_roster,
    policies,
)


@dataclass(frozen=True)
class PooledLevel:
    level: str
    policies: tuple[str, ...]
    roster: dict[str, tuple[str, str, float]]
    means: np.ndarray
    counts: np.ndarray
    rows: dict[str, int]
    sha256: str


def load_level(
    level: str, root: Path, config_sha: str, level_settings: dict
) -> PooledLevel:
    directory = root / f"l{level}"
    manifest = json.loads((directory / "manifest.json").read_text())
    path = directory / "pooled.npz"
    bundle_sha = file_digest(path)
    expected_specs = policies(level_settings.get("searches"))
    expected_ids = tuple(spec["id"] for spec in expected_specs)
    if (
        manifest["level"] != int(level)
        or manifest["config_sha256"] != config_sha
        or manifest["pooled_sha256"] != bundle_sha
        or manifest["policies"] != expected_specs
    ):
        raise ValueError(
            f"L{level} does not match the locked config and completed bundle"
        )
    with np.load(path, allow_pickle=False) as bundle:
        slides = bundle["slide_ids"].astype(str)
        splits = bundle["splits"].astype(str)
        records = bundle["records"].astype(str)
        indices = bundle["indices"].astype(np.float64)
        labels = bundle["labels"]
        policy_ids = bundle["policy_ids"].astype(str)
        means = bundle["features"]
        counts = bundle["counts"]
    if (
        slides.ndim != 1
        or not len(slides)
        or not (slides.shape == splits.shape == records.shape == indices.shape)
        or len(set(slides)) != len(slides)
        or not set(splits) <= {"train", "val"}
        or not all(slides)
        or not all(records)
        or not np.isfinite(indices).all()
        or not np.array_equal(labels, indices >= 0)
        or not np.array_equal(policy_ids, expected_ids)
        or means.ndim != 3
        or means.shape[:2] != (len(expected_ids), len(slides))
        or counts.shape != means.shape[:2]
        or not np.isfinite(means).all()
        or not np.issubdtype(counts.dtype, np.integer)
        or (counts < 0).any()
        or (counts[0] == 0).any()
        or (counts[2:] > counts[0]).any()
    ):
        raise ValueError(f"Malformed development bundle for L{level}")
    cm5_caps = cm5_fallback_limits(level_settings) or {"train": 0, "val": 0}
    cm5_fallback = counts[1] == 0
    for split in ("train", "val"):
        if np.count_nonzero(cm5_fallback & (splits == split)) > cm5_caps[split]:
            raise ValueError(f"L{level} exceeds its CM5 fallback cap in {split}")
    if not np.array_equal(means[1, cm5_fallback], means[0, cm5_fallback]):
        raise ValueError(f"L{level} violates the full-tissue CM5 fallback contract")
    if np.any((counts[2:] == 0) & np.any(means[2:] != means[0], axis=2)):
        raise ValueError(f"L{level} violates the full-tissue fallback contract")
    return PooledLevel(
        level,
        expected_ids,
        dict(zip(slides, zip(splits, records, indices, strict=True), strict=True)),
        means,
        counts,
        {slide: row for row, slide in enumerate(slides)},
        bundle_sha,
    )


def common_roster(levels: list[PooledLevel], reference: dict[str, dict] | None = None):
    roster = {}
    for level in levels:
        if level.means.shape[-1] != levels[0].means.shape[-1]:
            raise ValueError("Pool workers must use a common feature width")
        if reference is not None and level.roster.keys() != reference.keys():
            raise ValueError(
                f"L{level.level} does not contain the exact reference roster"
            )
        for slide, row in level.roster.items():
            if reference is not None and row[:2] != (
                reference[slide]["split"],
                reference[slide]["record_num"],
            ):
                raise ValueError(
                    f"L{level.level} disagrees with reference membership for {slide}"
                )
            if roster.setdefault(slide, row) != row:
                raise ValueError(f"Development membership mismatch for {slide}")
    slides = sorted(set.intersection(*(set(level.roster) for level in levels)))
    if not slides:
        raise ValueError(
            "The eligible magnifications have no common development slides"
        )
    split, records, indices = map(
        np.asarray, zip(*(roster[slide] for slide in slides), strict=True)
    )
    train = np.flatnonzero(split == "train")
    val = np.flatnonzero(split == "val")
    target = indices.astype(np.float64)
    if (
        not len(train)
        or len(set(target[val] >= 0)) != 2
        or set(records[train]) & set(records[val])
    ):
        raise ValueError(
            "The common roster needs disjoint training/validation records and both validation classes"
        )
    return np.asarray(slides), records, target, train, val


def reference_training_folds(
    target: np.ndarray, fold_ids: np.ndarray, folds_count: int
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    if set(fold_ids) != set(range(1, folds_count + 1)):
        raise ValueError(
            "Reference training folds do not match the configured fold count"
        )
    labels = target >= 0
    folds = []
    for fold_id in range(1, folds_count + 1):
        fit = np.flatnonzero(fold_ids != fold_id)
        assess = np.flatnonzero(fold_ids == fold_id)
        if len(set(labels[fit])) != 2 or len(set(labels[assess])) != 2:
            raise ValueError(f"Reference fold {fold_id} lacks one of the classes")
        folds.append((fit, assess))
    return tuple(folds)


def stratified_record_draws(
    labels: np.ndarray, records: np.ndarray, iterations: int, seed: int
):
    groups = [np.flatnonzero(records == record) for record in np.unique(records)]
    patterns = {}
    for rows in groups:
        pattern = tuple(np.unique(labels[rows]))
        patterns.setdefault(pattern, []).append(rows)
    rng = np.random.default_rng(seed)
    return [
        np.concatenate(
            [
                group[i]
                for group in patterns.values()
                for i in rng.integers(len(group), size=len(group))
            ]
        )
        for _ in range(iterations)
    ]


def auc_draws(
    labels: np.ndarray, scores: np.ndarray, draws: list[np.ndarray]
) -> np.ndarray:
    """Compute paired bootstrap AUROCs with case multiplicities as sample weights."""
    order = np.argsort(scores, kind="stable")
    groups = np.r_[True, np.diff(scores[order]) != 0].cumsum() - 1
    positive = labels[order]
    values = np.empty(len(draws))
    for i, draw in enumerate(draws):
        weights = np.bincount(draw, minlength=len(labels))[order]
        pos = np.bincount(groups, weights=weights * positive)
        neg = np.bincount(groups, weights=weights * ~positive)
        values[i] = pos @ (np.cumsum(neg) - 0.5 * neg) / (pos.sum() * neg.sum())
    return values


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validation_metrics(target: np.ndarray, pred: np.ndarray) -> dict:
    labels = target >= 0
    calls = pred >= 0
    recall_a = float(calls[labels].mean())
    recall_b = float((~calls[~labels]).mean())
    return {
        "val_auroc": float(roc_auc_score(labels, pred)),
        "val_index_mae": float(np.abs(target - pred).mean()),
        "val_balanced_accuracy": (recall_a + recall_b) / 2,
        "val_recall_a": recall_a,
        "val_recall_b": recall_b,
    }


def validation_bootstrap(
    target: np.ndarray, scores: np.ndarray, weights: np.ndarray, draws: list[np.ndarray]
) -> dict[str, np.ndarray]:
    labels = target >= 0
    calls = scores >= 0
    recall_a = (weights[:, labels] @ calls[labels]) / weights[:, labels].sum(axis=1)
    recall_b = (weights[:, ~labels] @ ~calls[~labels]) / weights[:, ~labels].sum(axis=1)
    return {
        "auroc": auc_draws(labels, scores, draws),
        "index_mae": (weights @ np.abs(target - scores)) / weights.sum(axis=1),
        "balanced_accuracy": (recall_a + recall_b) / 2,
        "recall_a": recall_a,
        "recall_b": recall_b,
    }


def directional_signs(target, old, new):
    strong_index = 0.30
    ref = target >= 0
    a, b = (pred >= 0 for pred in (old, new))
    result = {}
    for name, mask in (
        ("all", np.ones(len(ref), dtype=bool)),
        ("high", target >= strong_index),
        ("low", target <= -strong_index),
    ):
        result[name] = {
            "slides": int(mask.sum()),
            "baseline_misses": int(np.count_nonzero(mask & (a != ref))),
            "candidate_misses": int(np.count_nonzero(mask & (b != ref))),
            "corrected": int(np.count_nonzero(mask & (a != ref) & (b == ref))),
            "introduced": int(np.count_nonzero(mask & (a == ref) & (b != ref))),
        }
    return result


def fit_screen(config_path: Path, root: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    config = json.loads(config_path.read_text())
    settings = config["fit"]
    alphas = tuple(float(alpha) for alpha in settings["alphas"])
    folds_count = int(settings["cv_folds"])
    seed = int(settings["cv_seed"])
    repeats = int(settings["bootstrap_replicates"])
    rank_by = settings.get("rank_by", "val_auroc")
    if rank_by not in ("val_auroc", "train_cv_auroc"):
        raise ValueError("rank_by must be val_auroc or train_cv_auroc")
    if (
        not alphas
        or tuple(sorted(set(alphas))) != alphas
        or min(alphas) <= 0
        or not np.isfinite(alphas).all()
        or repeats < 1
        or folds_count < 2
    ):
        raise ValueError("Invalid ridge penalties, fold count, or bootstrap budget")
    config_sha = file_digest(config_path)
    level_ids = sorted(config["levels"], key=int)
    if not level_ids or any(
        level not in ("1", "2", "3", "4", "5") for level in level_ids
    ):
        raise ValueError("The lock must contain at least one of L1-L5")
    reference = load_reference_roster(config)
    levels = [
        load_level(level, root, config_sha, config["levels"][level])
        for level in level_ids
    ]
    slides, records, target, train, val = common_roster(levels, reference)
    if reference is None:
        folds = grouped_splits(target[train], records[train], folds_count, seed)
        fold_ledger = np.zeros(len(slides), dtype=int)
        for fold_id, (_, assess) in enumerate(folds, start=1):
            fold_ledger[train[assess]] = fold_id
    else:
        fold_ledger = np.array([reference[slide]["fold"] for slide in slides])
        folds = reference_training_folds(target[train], fold_ledger[train], folds_count)
    labs = target[val] >= 0
    draws = stratified_record_draws(labs, records[val], repeats, seed)
    ranking, cv_rows, coverage, predictions = [], [], [], []
    model_ids, weights, biases = [], [], []
    cm5_fallbacks = {}
    for level in levels:
        rows = np.array([level.rows[slide] for slide in slides])
        per_level, boot = [], {}
        tissue_counts = level.counts[0, rows]
        cm5_counts = level.counts[1, rows]
        cm5_fallbacks[f"l{level.level}"] = {
            "train": int(np.count_nonzero(cm5_counts[train] == 0)),
            "val": int(np.count_nonzero(cm5_counts[val] == 0)),
        }
        for policy, means, counts in zip(
            level.policies, level.means, level.counts, strict=True
        ):
            x = means[rows].astype(np.float64)
            n = counts[rows]
            print(f"Fitting L{level.level} {policy}", flush=True)
            cv_auc = []
            for fold_id, (fit, assess) in enumerate(folds, start=1):
                tr, te = train[fit], train[assess]
                coef, intercept = ridge_path(x[tr], target[tr], alphas)
                scores = x[te] @ coef + intercept
                fold_auc = [
                    float(roc_auc_score(target[te] >= 0, col)) for col in scores.T
                ]
                cv_auc.append(fold_auc)
                for alpha, auc, col in zip(alphas, fold_auc, scores.T, strict=True):
                    cv_rows.append(
                        {
                            "level": level.level,
                            "policy": policy,
                            "fold": fold_id,
                            "alpha": alpha,
                            "auroc": auc,
                            "index_mae": float(np.abs(col - target[te]).mean()),
                        }
                    )
            means_auc = np.mean(cv_auc, axis=0)
            best = max(range(len(alphas)), key=lambda i: (means_auc[i], alphas[i]))
            alpha = alphas[best]
            coef, intercept = ridge_path(x[train], target[train], (alpha,))
            pred = x[val] @ coef[:, 0] + intercept[0]
            if not np.isfinite(pred).all():
                raise ValueError(f"Non-finite predictions for L{level.level} {policy}")
            boot[policy] = auc_draws(labs, pred, draws)
            per_level.append(
                dict(
                    level=level.level,
                    policy=policy,
                    alpha=alpha,
                    train_cv_auroc=float(means_auc[best]),
                    **validation_metrics(target[val], pred),
                )
            )
            model_ids.append(f"l{level.level}/{policy}")
            weights.append(coef[:, 0])
            biases.append(intercept[0])
            for split, selection in (("train", train), ("val", val)):
                for label in (False, True):
                    selected = selection[(target[selection] >= 0) == label]
                    counts_group = n[selected]
                    coverage.append(
                        {
                            "level": level.level,
                            "policy": policy,
                            "split": split,
                            "label": int(label),
                            "slides": len(counts_group),
                            "empty": int((counts_group == 0).sum()),
                            "median_tiles": float(np.median(counts_group)),
                            "median_fraction_of_tissue_tiles": (
                                ""
                                if policy == "cm5"
                                else float(
                                    np.median(counts_group / tissue_counts[selected])
                                )
                            ),
                        }
                    )
            for row, value in zip(val, pred, strict=True):
                predictions.append(
                    {
                        "level": level.level,
                        "policy": policy,
                        "slide_id": slides[row],
                        "record_num": records[row],
                        "target": float(target[row]),
                        "predicted_index": float(value),
                        "selected_tiles": int(n[row]),
                    }
                )
        cm5 = next(row for row in per_level if row["policy"] == "cm5")
        tissue = next(row for row in per_level if row["policy"] == "tissue")
        for row in per_level:
            for baseline in (cm5, tissue):
                key = baseline["policy"]
                diff = boot[row["policy"]] - boot[key]
                low, high = map(float, np.quantile(diff, [0.025, 0.975]))
                row[f"delta_auroc_vs_{key}"] = row["val_auroc"] - baseline["val_auroc"]
                row[f"delta_auroc_vs_{key}_low"] = low
                row[f"delta_auroc_vs_{key}_high"] = high
        ranking.extend(per_level)
    ranking.sort(
        key=lambda row: (
            -row[rank_by],
            row["val_index_mae"] if rank_by == "val_auroc" else 0,
            int(row["level"]),
            row["policy"],
        )
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".fit-mask-screen-") as stage:
        dest = Path(stage) / "result"
        dest.mkdir(mode=0o700)
        write_rows(dest / "ranking.csv", ranking)
        write_rows(dest / "training_cv.csv", cv_rows)
        write_rows(dest / "coverage.csv", coverage)
        write_rows(dest / "validation_predictions.csv", predictions)
        write_rows(
            dest / "roster.csv",
            [
                {
                    "slide_id": slide,
                    "record_num": record,
                    "split": "train" if fold else "val",
                    "fold": fold,
                }
                for slide, record, fold in zip(
                    slides, records, fold_ledger, strict=True
                )
            ],
        )
        np.savez(
            dest / "ridge_heads.npz",
            model_ids=model_ids,
            weights=weights,
            intercepts=biases,
        )
        report = [
            "# Mask and magnification CPU screen",
            "",
            f"Common roster: {len(train)} training and {len(val)} validation slides.",
            "Ridge fits the continuous index.",
            (
                "Ranking uses mean training-fold AUROC. The archived validation cohort "
                "informed the refinement design, so its metrics are retrospective."
                if rank_by == "train_cv_auroc"
                else "Ranking uses validation AUROC on the sign of the index."
            ),
            "Confidence intervals are paired by record and descriptive for this screen.",
            "",
            "| Level | Best arm | Training CV AUROC | Validation AUROC | Validation index MAE | Validation ΔAUROC vs CM5 (95% interval) |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for level in level_ids:
            row = next(row for row in ranking if row["level"] == level)
            report.append(
                f"| L{level} | {row['policy']} | {row['train_cv_auroc']:.4f} | "
                f"{row['val_auroc']:.4f} | {row['val_index_mae']:.4f} | "
                f"{row['delta_auroc_vs_cm5']:+.4f} ({row['delta_auroc_vs_cm5_low']:+.4f}, "
                f"{row['delta_auroc_vs_cm5_high']:+.4f}) |"
            )
        for level, fallback in cm5_fallbacks.items():
            if any(fallback.values()):
                report.extend(
                    (
                        "",
                        f"{level.upper()} CM5 used the full-tissue fallback on "
                        f"{fallback['train']} training and {fallback['val']} validation slides.",
                    )
                )
        (dest / "report.md").write_text("\n".join(report) + "\n")
        result = {
            "config_sha256": config_sha,
            "reference_roster_sha256": (
                config["reference_roster"]["sha256"] if reference is not None else None
            ),
            "rank_by": rank_by,
            "cm5_fallbacks": cm5_fallbacks,
            "inputs": {
                f"l{level.level}": {
                    "pooled_sha256": level.sha256,
                    "available": len(level.roster),
                    "excluded_for_common_roster": len(level.roster) - len(slides),
                }
                for level in levels
            },
            "train_slides": len(train),
            "validation_slides": len(val),
            "train_records": len(set(records[train])),
            "validation_records": len(set(records[val])),
            "candidate_heads": len(ranking),
            "cv_candidate_fits": len(cv_rows),
            "artifacts": {
                path.name: file_digest(path) for path in sorted(dest.iterdir())
            },
        }
        (dest / "manifest.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n"
        )
        dest.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "input", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    fit_screen(args.config, args.input, args.output)


if __name__ == "__main__":
    main()
