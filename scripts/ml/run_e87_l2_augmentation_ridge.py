"""Fit E87 L2 CM5 clean and train-only augmentation ridge comparisons.

The JSON config pins a ``reference_roster`` CSV, a ``clean`` pooled NPZ and
three ``augmented`` pooled NPZs named ``rotation``, ``stain``, and
``stain-rotation``. Each pin is an object containing ``path`` and ``sha256``.
The reference roster follows the existing slide_id, split, record_num, fold
contract. Expected sizes default to 1428 training and 304 validation slides;
``expected_slides`` can explicitly pin a different development roster.

The clean NPZ has train_slide_ids, train_indices, train_features, train_counts
and the analogous val_* keys. Each augmented NPZ has only slide_ids, features,
and counts, for training only. IDs are unique strings, indices are continuous
floats, features are unscaled per-slide arithmetic embedding means (rows by
embedding dimensions), and counts are positive integer tile counts. Each view
must contain the full frozen roster for its split and match the clean counts
per training slide. The upstream pooling stage must check coordinate parity
and freeze the source membership before exporting these arrays. The fit keeps
all assessment slides and excludes same-family rows from each fit roster.

An optional encoder_parity pin points to a JSON receipt with status, basis and
input_sha256. The last field binds clean, rotation, stain and stain-rotation to
these exact bundles. Use status verified only for a matching clean-encoder
parity probe or a verified clean control using the same encoder. Without a
receipt, interpret differences as dataset-view effects with encoder parity
unresolved. No test feature, split, or target is an input to this worker.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import digest, file_digest, write_json
from scripts.ml.fit_magnification_mask_screen import (
    auc_draws,
    reference_training_folds,
    stratified_record_draws,
    validation_metrics,
    write_rows,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.run_l2_cm5_mutils_surrogate import canonical_family
from scripts.ml.run_l2_cm5_soft_sign import ALPHA as BASE_HEAD_ALPHA
from scripts.ml.run_l2_cm5_soft_sign import base_heads, purged_indices


ALPHA = 100.0
VIEWS = ("rotation", "stain", "stain-rotation")
ARMS = ("clean", *VIEWS)
BASE_SIZES = {"train": 1428, "val": 304}
FOLDS = 5
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261205
SPLITS = ("train", "val")
CLEAN_KEYS = {
    f"{split}_{key}"
    for split in SPLITS
    for key in ("slide_ids", "indices", "features", "counts")
}


@dataclass(frozen=True)
class Partition:
    ids: list[str]
    families: np.ndarray
    folds: np.ndarray
    means: np.ndarray
    counts: np.ndarray
    targets: np.ndarray


def load_npz(spec, required_keys):
    path = Path(spec["path"])
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != required_keys:
            raise ValueError(f"Unexpected pooled columns in {path.name}")
        if file_digest(path) != spec["sha256"]:
            raise ValueError(f"Pooled bundle checksum mismatch in {path.name}")
        return {key: archive[key] for key in required_keys}


def align_pooled(ids, features, counts, expected_ids, name):
    n = len(expected_ids)
    if (
        ids.shape != (n,)
        or ids.dtype.kind != "U"
        or len(set(ids)) != n
        or set(ids) != set(expected_ids)
    ):
        raise ValueError(f"{name} does not match the complete reference slide cohort")
    if (
        features.ndim != 2
        or features.shape[0] != n
        or not features.shape[1]
        or features.dtype.kind != "f"
        or not np.isfinite(features).all()
    ):
        raise ValueError(f"{name} needs a finite mean-embedding row per slide")
    if counts.shape != (n,) or counts.dtype.kind not in "iu" or (counts <= 0).any():
        raise ValueError(f"{name} needs a positive integer tile count per slide")
    index = {name: i for i, name in enumerate(ids)}
    order = np.array([index[slide] for slide in expected_ids], dtype=np.intp)
    return features[order].astype(np.float64), counts[order], order


def load_inputs(config):
    roster = load_reference_roster(config)
    if roster is None:
        raise ValueError("An independently pinned reference roster is required")
    expected_sizes = config.get("expected_slides", BASE_SIZES)
    if set(expected_sizes) != set(SPLITS) or any(
        type(n) is not int or n <= 0 for n in expected_sizes.values()
    ):
        raise ValueError("expected_slides requires positive train and val counts")
    clean = load_npz(config["clean"], CLEAN_KEYS)
    partitions = {}
    for split in SPLITS:
        ids = sorted(key for key, row in roster.items() if row["split"] == split)
        if len(ids) != expected_sizes[split]:
            raise ValueError(f"Reference {split} roster does not match the pinned size")
        x, counts, order = align_pooled(
            clean[f"{split}_slide_ids"],
            clean[f"{split}_features"],
            clean[f"{split}_counts"],
            ids,
            f"clean {split}",
        )
        targets = clean[f"{split}_indices"]
        if (
            targets.shape != (len(ids),)
            or targets.dtype.kind != "f"
            or not np.isfinite(targets).all()
            or len(set(targets >= 0)) != 2
        ):
            raise ValueError(
                f"Clean {split} needs finite continuous indices from both signs"
            )
        families = np.array(
            [canonical_family(roster[slide]["record_num"]) for slide in ids]
        )
        fold_ids = np.array([roster[slide]["fold"] for slide in ids], dtype=np.intp)
        partitions[split] = Partition(
            ids, families, fold_ids, x, counts, targets[order].astype(np.float64)
        )
    train = partitions["train"]
    if train.means.shape[1] != partitions["val"].means.shape[1]:
        raise ValueError("Clean train and validation embedding widths differ")
    if set(config["augmented"]) != set(VIEWS):
        raise ValueError("Expected the three frozen training-only augmentation views")
    views = {}
    for name in VIEWS:
        source = load_npz(
            config["augmented"][name], {"slide_ids", "features", "counts"}
        )
        mean, view_counts, _ = align_pooled(
            source["slide_ids"], source["features"], source["counts"], train.ids, name
        )
        if mean.shape[1] != train.means.shape[1] or not np.array_equal(
            view_counts, train.counts
        ):
            raise ValueError(
                f"{name} differs from clean on embedding width or per-slide tile counts"
            )
        views[name] = mean
    return partitions, views


def encoder_parity(config):
    spec = config.get("encoder_parity")
    if spec is None:
        return {
            "status": "unresolved",
            "basis": "No encoder parity receipt was supplied",
        }
    path = Path(spec["path"])
    if file_digest(path) != spec["sha256"]:
        raise ValueError("Encoder parity receipt checksum mismatch")
    receipt = json.loads(path.read_bytes())
    expected = {
        "clean": config["clean"]["sha256"],
        **{name: config["augmented"][name]["sha256"] for name in VIEWS},
    }
    if (
        receipt.get("status") not in {"verified", "failed", "unresolved"}
        or not isinstance(receipt.get("basis"), str)
        or not receipt["basis"].strip()
        or receipt.get("input_sha256") != expected
    ):
        raise ValueError(
            "Encoder parity receipt does not bind these four pooled sources"
        )
    return {
        "status": receipt["status"],
        "basis": receipt["basis"],
        "receipt_sha256": spec["sha256"],
    }


def fit_two_view(clean: np.ndarray, augmented: np.ndarray, y: np.ndarray):
    """Solve the exact expected ridge objective with unit total weight per slide."""
    mean_view = (clean + augmented) * 0.5
    difference = (clean - augmented) * 0.5
    x_mean = mean_view.mean(axis=0)
    y_mean = y.mean()
    x = mean_view - x_mean
    gram = x.T @ x + difference.T @ difference
    gram.flat[:: len(gram) + 1] += ALPHA
    w = cho_solve(
        cho_factor(gram, overwrite_a=True, check_finite=False),
        x.T @ (y - y_mean),
        check_finite=False,
    )
    return w, float(y_mean - x_mean @ w)


def fit_heads(clean, gram, views, target, fit):
    weight, bias = base_heads(clean, gram, target[:, None], fit)
    heads = [(weight[:, 0], float(bias[0]))]
    heads.extend(
        fit_two_view(clean[fit], views[name][fit], target[fit]) for name in VIEWS
    )
    return np.column_stack([w for w, _ in heads]), np.array([b for _, b in heads])


def metrics(target, score):
    return {
        key.removeprefix("val_"): value
        for key, value in validation_metrics(target, score).items()
    }


def compare(scope, targets, groups, predictions):
    labels = targets >= 0
    draws = stratified_record_draws(
        labels, groups, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED
    )
    rows = []
    paired = []
    clean_metrics = metrics(targets, predictions[:, 0])
    clean_draws = auc_draws(labels, predictions[:, 0], draws)
    clean_correct = (predictions[:, 0] >= 0) == labels
    for a, arm in enumerate(ARMS):
        score = predictions[:, a]
        current = metrics(targets, score)
        rows.append(
            {
                "scope": scope,
                "arm": arm,
                "slides": len(targets),
                "families": len(set(groups)),
                **current,
            }
        )
        if a:
            correct = (score >= 0) == labels
            diff = auc_draws(labels, score, draws) - clean_draws
            change = np.abs(score - targets) - np.abs(predictions[:, 0] - targets)
            mae_draws = [float(change[index].mean()) for index in draws]
            lo, hi = np.quantile(diff, [0.025, 0.975])
            mae_lo, mae_hi = np.quantile(mae_draws, [0.025, 0.975])
            paired.append(
                {
                    "scope": scope,
                    "arm": arm,
                    "reference": "clean",
                    "slides": len(targets),
                    "delta_auroc": current["auroc"] - clean_metrics["auroc"],
                    "delta_auroc_ci_low": float(lo),
                    "delta_auroc_ci_high": float(hi),
                    "delta_index_mae": float(change.mean()),
                    "delta_index_mae_ci_low": float(mae_lo),
                    "delta_index_mae_ci_high": float(mae_hi),
                    "delta_balanced_accuracy": current["balanced_accuracy"]
                    - clean_metrics["balanced_accuracy"],
                    "sign_errors_corrected": int((correct & ~clean_correct).sum()),
                    "sign_errors_introduced": int((~correct & clean_correct).sum()),
                }
            )
    return rows, paired


def run(config_path: Path, output: Path, blas_threads: int):
    if output.exists() or not output.parent.is_dir() or blas_threads < 1:
        raise ValueError(
            "Use a new output directory under an existing parent and at least one BLAS thread"
        )
    clock = perf_counter()
    if BASE_HEAD_ALPHA != ALPHA:
        raise ValueError("The reused clean ridge head must retain alpha 100")
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    parity = encoder_parity(config)
    partitions, views = load_inputs(config)
    train, val = (partitions[split] for split in SPLITS)
    clean, target = train.means, train.targets
    oof = np.full((len(train.ids), len(ARMS)), np.nan)
    folds, fold_metrics, weights, intercepts = [], [], [], []
    with threadpool_limits(limits=blas_threads, user_api="blas"):
        gram = clean @ clean.T
        for number, (candidates, assess) in enumerate(
            reference_training_folds(target, train.folds, FOLDS), start=1
        ):
            fit = purged_indices(train.families, candidates, assess)
            if len(set(target[fit] >= 0)) != 2 or set(train.families[fit]) & set(
                train.families[assess]
            ):
                raise ValueError(
                    f"Frozen fold {number} is infeasible after accession-family purging"
                )
            w, b = fit_heads(clean, gram, views, target, fit)
            oof[assess] = clean[assess] @ w + b
            weights.append(w.T)
            intercepts.append(b)
            for i, arm in enumerate(ARMS):
                fold_metrics.append(
                    {
                        "fold": number,
                        "arm": arm,
                        **metrics(target[assess], oof[assess, i]),
                    }
                )
            folds.append(
                {
                    "scope": "train_oof",
                    "fold": number,
                    "fit_slides": len(fit),
                    "assess_slides": len(assess),
                    "purged_fit_slides": len(candidates) - len(fit),
                    "fit_families": len(set(train.families[fit])),
                    "assess_families": len(set(train.families[assess])),
                    "fit_roster_sha256": digest([train.ids[i] for i in fit]),
                    "assess_roster_sha256": digest([train.ids[i] for i in assess]),
                }
            )
        final_fit = np.flatnonzero(~np.isin(train.families, val.families))
        if len(set(target[final_fit] >= 0)) != 2:
            raise ValueError(
                "Final ridge fit is infeasible after validation-family purging"
            )
        w, b = fit_heads(clean, gram, views, target, final_fit)
        held = val.means @ w + b
        folds.append(
            {
                "scope": "clean_val",
                "fold": 0,
                "fit_slides": len(final_fit),
                "assess_slides": len(val.ids),
                "purged_fit_slides": len(train.ids) - len(final_fit),
                "fit_families": len(set(train.families[final_fit])),
                "assess_families": len(set(val.families)),
                "fit_roster_sha256": digest([train.ids[i] for i in final_fit]),
                "assess_roster_sha256": digest(val.ids),
            }
        )
        weights.append(w.T)
        intercepts.append(b)
    if not np.isfinite(oof).all() or not np.isfinite(held).all():
        raise ValueError(
            "A fixed-fold or clean validation prediction is missing or nonfinite"
        )
    oof_rows, oof_pair = compare("train_oof", target, train.families, oof)
    val_rows, val_pair = compare("clean_val", val.targets, val.families, held)
    predictions = []
    for scope, part, scores in (
        ("train_oof", train, oof),
        ("clean_val", val, held),
    ):
        for i, slide_id in enumerate(part.ids):
            row = {
                "scope": scope,
                "slide_id": slide_id,
                "record_family": part.families[i],
                "fold": int(part.folds[i]),
                "reference_index": float(part.targets[i]),
            }
            predictions.append(
                {**row, **dict(zip(ARMS, map(float, scores[i]), strict=True))}
            )
    with TemporaryDirectory(prefix=".e87-fit-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        for name, rows in (
            ("metrics.csv", oof_rows + val_rows),
            ("paired_metrics.csv", oof_pair + val_pair),
            ("folds.csv", folds),
            ("fold_metrics.csv", fold_metrics),
            ("predictions.private.csv", predictions),
        ):
            write_rows(stage / name, rows)
        np.savez_compressed(
            stage / "heads.npz",
            arms=ARMS,
            fold=np.r_[np.arange(1, FOLDS + 1), 0],
            weights=weights,
            intercepts=intercepts,
        )
        write_json(
            stage / "manifest.json",
            {
                "experiment": "E87",
                "alpha": ALPHA,
                "fit_views": "equal half-weight clean and augmented mean per slide",
                "evaluation_views": {"train_oof": "clean", "val": "clean"},
                "threshold": "index >= 0",
                "encoder_parity": parity,
                "test_inputs": [],
                "blas_threads": blas_threads,
                "cohort": {
                    "train": len(train.ids),
                    "val": len(val.ids),
                    "embedding_width": clean.shape[1],
                    "train_tile_rows_per_view": int(train.counts.sum()),
                    "clean_val_tile_rows": int(val.counts.sum()),
                    "final_fit_train_slides": len(final_fit),
                    "final_fit_family_purged_train_slides": len(train.ids)
                    - len(final_fit),
                    "complete_case": "required all reference rows and matching train tile counts across every view",
                },
                "bootstrap": {
                    "replicates": BOOTSTRAP_REPLICATES,
                    "seed": BOOTSTRAP_SEED,
                    "unit": "normalized accession family, stratified by family target-sign pattern",
                    "interval_scope": "paired fixed predictions",
                },
                "inputs": {
                    "config_sha256": sha256(config_bytes).hexdigest(),
                    "roster_sha256": config["reference_roster"]["sha256"],
                    "clean_sha256": config["clean"]["sha256"],
                    "augmented_sha256": {
                        name: config["augmented"][name]["sha256"] for name in VIEWS
                    },
                },
                "elapsed_seconds": perf_counter() - clock,
                "worker_sha256": file_digest(Path(__file__)),
                "artifacts": {p.name: file_digest(p) for p in sorted(stage.iterdir())},
            },
        )
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--blas-threads", default=4, type=int)
    args = parser.parse_args()
    run(args.config, args.output, args.blas_threads)


if __name__ == "__main__":
    main()
