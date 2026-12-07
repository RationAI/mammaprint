"""Fit E508 only after the cache receipt and E503 training rows are sealed."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


ALPHAS = np.array([0.03, 0.1, 0.3, 1.0, 3.0, 10.0])
FOLDS = (1, 2, 3, 4, 5)
ARMS = ("mean", "mean_plus_proportions", "mean_plus_deviations")
E503_SHA = "f27eb3d3029102f6e285fce35a54e4cf4e40e3c14fd7b563935c0ce67d91aa8e"


def sealed(path, sha):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{path.name} is not a regular input file")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != sha:
        raise ValueError(f"{path.name} differs from its reviewed digest")
    return path


def canonical_sha(values):
    raw = json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def partitions(folds, families):
    for excluded in itertools.chain(((f,) for f in FOLDS), itertools.combinations(FOLDS, 2)):
        held = np.flatnonzero(np.isin(folds, excluded))
        fit = np.flatnonzero(~np.isin(families, families[held]))
        if len(held) == 0 or len(fit) == 0:
            raise ValueError("An original family-excluded partition is empty")
        name = f"o{excluded[0]}" + (f"_i{excluded[1]}" if len(excluded) == 2 else "")
        yield name, excluded, fit, held


def standardized_kernel(gram, fit, held):
    train = gram[np.ix_(fit, fit)]
    column = train.mean(axis=0)
    center = column.mean()
    energy = train.diagonal().mean() - center
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError("Feature block has zero centered energy in the fit rows")
    cross = gram[np.ix_(held, fit)]
    return (
        (train - column[:, None] - column + center) / energy,
        (cross - cross.mean(axis=1, keepdims=True) - column + center) / energy,
    )


def ridge_path(kernel, target):
    train, cross = kernel
    values, vectors = np.linalg.eigh(train)
    if values[0] < -1e-8:
        raise ValueError("A centered feature kernel is not positive semidefinite")
    centered = vectors.T @ (target - target.mean())
    weights = centered[:, None] / (np.maximum(values, 0)[:, None] + ALPHAS)
    return cross @ (vectors @ weights) + target.mean()


def read_grams(folder, entry, name, ids, mean, counts, fit, families):
    if entry["file"] != f"{name}.npz" or entry["allowed_families_sha256"] != canonical_sha(
        sorted(set(families[fit]))
    ):
        raise ValueError("Cache does not match the family-excluded partition")
    with np.load(sealed(folder / entry["file"], entry["sha256"]), allow_pickle=False) as data:
        if not (
            np.array_equal(data["slide_ids"], ids)
            and np.array_equal(data["mean"], mean)
            and np.array_equal(data["counts"], counts)
        ):
            raise ValueError("Cache row order, parent means, or tile counts differ")
        occupancy, deviations = data["occupancy"], data["residuals"]
    if (
        occupancy.shape != (len(ids), 8)
        or deviations.shape != (len(ids), 8, mean.shape[1])
        or not np.isfinite(occupancy).all()
        or not np.isfinite(deviations).all()
        or np.any(occupancy < 0)
        or not np.allclose(occupancy.sum(axis=1), 1.0, rtol=0, atol=1e-12)
        or np.any(deviations[occupancy == 0] != 0)
        or np.max(np.abs(deviations.sum(axis=1))) > 1e-10
    ):
        raise ValueError("Invalid cached cluster occupancies or deviation mass")
    flattened = deviations.reshape(len(ids), -1)
    return occupancy @ occupancy.T, flattened @ flattened.T


def fit_nested(folds, families, target, mean_gram, cluster_grams):
    parts = list(partitions(folds, families))
    outer = {excluded[0]: (fit, held) for _, excluded, fit, held in parts if len(excluded) == 1}
    totals = {fold: np.zeros((len(ARMS), len(ALPHAS))) for fold in FOLDS}
    counts = dict.fromkeys(FOLDS, 0)
    predictions = np.full((len(target), len(ARMS)), np.nan)
    chosen = {}
    for name, excluded, fit, held in reversed(parts):
        mean = standardized_kernel(mean_gram, fit, held)
        kernels = [mean]
        for gram in cluster_grams(name, fit):
            cluster = standardized_kernel(gram, fit, held)
            kernels.append((mean[0] + cluster[0], mean[1] + cluster[1]))
        paths = np.array([ridge_path(kernel, target[fit]) for kernel in kernels])
        if len(excluded) == 2:
            for fold, inner in (excluded, excluded[::-1]):
                keep = (folds[held] == inner) & np.isin(held, outer[fold][0])
                totals[fold] += np.abs(paths[:, keep, :] - target[held[keep], None]).sum(axis=1)
                counts[fold] += int(keep.sum())
        else:
            fold = excluded[0]
            if counts[fold] != len(fit):
                raise ValueError("Inner evaluations do not cover the exact outer fit rows")
            pick = len(ALPHAS) - 1 - np.argmin(totals[fold][:, ::-1], axis=1)
            predictions[held] = paths[np.arange(len(ARMS)), :, pick].T
            chosen[fold] = dict(zip(ARMS, ALPHAS[pick].tolist(), strict=True))
    if not np.isfinite(predictions).all():
        raise ValueError("Missing out-of-fold predictions")
    return predictions, chosen


def run(cache, inputs, lock_sha):
    from scripts.ml.fit_magnification_mask_screen import (
        auc_draws, directional_signs, stratified_record_draws, validation_metrics,
    )

    lock = json.loads(sealed(inputs / "fit-lock.json", lock_sha).read_bytes())
    if lock["e503_source_manifest_sha256"] != E503_SHA or lock["scope"] != "train_only":
        raise ValueError("Expected the locked E503 training-only attestation")
    manifest = json.loads(sealed(cache / "manifest.json", lock["cache_manifest_sha256"]).read_bytes())
    if (
        manifest["experiment"] != "E508"
        or manifest["scope"] != "train_only"
        or manifest["assay_fit_run"] is not False
        or (manifest["n_train"], manifest["width"], manifest["tiles"]) != (1428, 1536, 4156719)
        or len(manifest["dictionaries"]) != 15
    ):
        raise ValueError("Unexpected E508 production cache")
    with np.load(sealed(inputs / "e503-training.npz", lock["training_attestation_sha256"]), allow_pickle=False) as train:
        if set(train.files) != {"ids", "families", "folds", "target", "scores"}:
            raise ValueError("Expected only the E503 training attestation fields")
        ids, families, folds, target, scores = (train[k] for k in ("ids", "families", "folds", "target", "scores"))
    if (
        any(x.shape != (1428,) for x in (ids, families, folds, target, scores))
        or len(set(ids)) != 1428
        or len(set(families)) != 1413
        or set(folds) != set(FOLDS)
        or not np.isfinite(target).all()
        or not np.isfinite(scores).all()
        or set(target >= 0) != {False, True}
        or canonical_sha(ids.tolist()) != manifest["canonical_slide_order_sha256"]
    ):
        raise ValueError("Unexpected training rows, folds, or reference scores")
    entry = manifest["dictionaries"]["o1"]
    with np.load(sealed(cache / "o1.npz", entry["sha256"]), allow_pickle=False) as data:
        mean, counts = data["mean"], data["counts"]
    if (
        mean.shape != (1428, 1536)
        or not np.isfinite(mean).all()
        or counts.shape != (1428,)
        or counts.sum() != 4156719
        or np.any(counts <= 0)
    ):
        raise ValueError("Unexpected original E508 means or tile counts")
    x = mean.astype(np.float64)

    def clusters(name, fit):
        return read_grams(cache, manifest["dictionaries"][name], name, ids, mean, counts, fit, families)

    mean_gram = x @ x.T
    reference = np.full(len(target), np.nan)
    alpha_one = int(np.flatnonzero(ALPHAS == 1.0)[0])
    for _, excluded, fit, held in partitions(folds, families):
        if len(excluded) == 1:
            kernel = standardized_kernel(mean_gram, fit, held)
            reference[held] = ridge_path(kernel, target[fit])[:, alpha_one]
    parity = float(np.max(np.abs(reference - scores)))
    if not np.isfinite(parity) or parity > 1e-10:
        raise ValueError("Normalized alpha=1 did not reproduce E503 score for score")
    prediction, chosen = fit_nested(folds, families, target, mean_gram, clusters)
    labels = target >= 0
    draws = stratified_record_draws(labels, families, 2000, 508)
    aurocs = [auc_draws(labels, score, draws) for score in prediction.T]
    metrics = {arm: validation_metrics(target, score) for arm, score in zip(ARMS, prediction.T, strict=True)}
    contrasts = {}
    for i, arm in enumerate(ARMS[1:], 1):
        gain = metrics[arm]["val_auroc"] - metrics["mean"]["val_auroc"]
        interval = np.quantile(aurocs[i] - aurocs[0], [0.025, 0.975]).tolist()
        error_delta = np.abs(prediction[:, i] - target) - np.abs(prediction[:, 0] - target)
        contrasts[arm] = {
            "delta_auroc": gain,
            "delta_auroc_ci": interval,
            "delta_mae": float(error_delta.mean()),
            "delta_mae_ci": np.quantile([error_delta[d].mean() for d in draws], [0.025, 0.975]).tolist(),
            "directional_misses": directional_signs(target, prediction[:, 0], prediction[:, i]),
            "passes_spending_screen": gain >= 0.005 and interval[0] > 0,
        }
    return {
        "scope": "train_only", "training_slides": len(ids), "e503_parity_max_abs": parity,
        "fit_lock_sha256": lock_sha, "selected_alpha": chosen, "metrics": metrics,
        "contrasts_vs_tuned_mean": contrasts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "inputs", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--lock-sha256", required=True)
    args = parser.parse_args()
    result = run(args.cache, args.inputs, args.lock_sha256)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
