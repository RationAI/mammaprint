"""Compare pooled, mask-defined, and count-matched L1 means with L2 CM5."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.linalg import eigh
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import (
    _matrix,
    digest,
    file_digest,
    load_membership,
    write_json,
)
from scripts.ml.fit_magnification_mask_screen import (
    auc_draws,
    reference_training_folds,
    stratified_record_draws,
    validation_metrics,
    write_rows,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import SCORE_COLUMNS, Archive, coordinates


BRANCHES = ("both", "epithelial_only", "cancer_only")
L2 = "l2_cm5_locked"
OR = "l1_or_locked"
POOLED = "l2_cm5_plus_pooled_l1_or"
SEPARATE = "l2_cm5_plus_separate_l1"
RANDOM_PREFIX = "l2_cm5_plus_random_"


def check_file(spec: dict) -> Path:
    path = Path(spec["path"])
    if file_digest(path) != spec["sha256"]:
        raise ValueError(f"Checksum mismatch: {path.name}")
    return path


def pool_l1(slide, xy, vectors, scores, policy, seeds):
    if (
        not len(vectors)
        or not np.isfinite(scores).all()
        or ((scores < -1e-8) | (scores > 1 + 1e-8)).any()
    ):
        raise ValueError(f"Missing or invalid L1 tissue scores for {slide}")
    epithelial = scores[:, 0] > policy["epithelium_threshold"]
    cancer = scores[:, 1] > policy["cancer_threshold"]
    masks = (epithelial & cancer, epithelial & ~cancer, cancer & ~epithelial)
    counts = np.asarray([m.sum() for m in masks])
    selected = np.flatnonzero(epithelial | cancer)
    pooled = (
        vectors[selected if len(selected) else slice(None)]
        .mean(axis=0, dtype=np.float64)
        .astype(np.float32)
    )
    branches = np.zeros(
        (1 + len(seeds), len(BRANCHES), vectors.shape[1]), dtype=np.float32
    )
    if not len(selected):
        # The same whole-tissue fallback is visible in the first pool of each arm.
        branches[:, 0] = pooled
        return pooled, branches, counts, len(vectors)
    for branch, mask in enumerate(masks):
        if counts[branch]:
            branches[0, branch] = vectors[mask].mean(axis=0, dtype=np.float64)
    # Canonical coordinate order makes partitions stable under Parquet row reordering.
    xy_selected = xy[selected]
    canonical = selected[np.lexsort((xy_selected[:, 1], xy_selected[:, 0]))]
    for replicate, seed in enumerate(seeds, start=1):
        slide_seed = hashlib.sha256(f"{seed}:{slide}".encode()).digest()[:16]
        shuffled = np.random.default_rng(int.from_bytes(slide_seed, "big")).permutation(
            canonical
        )
        for branch, rows in enumerate(np.split(shuffled, np.cumsum(counts)[:-1])):
            if len(rows):
                branches[replicate, branch] = vectors[rows].mean(
                    axis=0, dtype=np.float64
                )
    return pooled, branches, counts, len(vectors)


def pool_split(spec, slides, policy, seeds, width, scratch, workers):
    archive = Archive.open(spec["uri"])
    if (
        digest(archive.files) != spec["inventory_sha256"]
        or set(slides) - archive.files.keys()
    ):
        raise ValueError("L1 tissue inventory differs from the split lock")

    def pool(slide):
        table = archive.table(slide, scratch, ["x", "y", "embedding", *SCORE_COLUMNS])
        xy = coordinates(table, 224, slide)
        vectors = _matrix(table["embedding"].combine_chunks(), width)
        scores = np.column_stack(
            [table[c].combine_chunks().to_numpy() for c in SCORE_COLUMNS]
        )
        return pool_l1(slide, xy, vectors, scores, policy, seeds)

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for i, row in enumerate(executor.map(pool, slides), start=1):
            rows.append(row)
            if i % 100 == 0 or i == len(slides):
                print(f"Pooled {i}/{len(slides)} L1 bags", flush=True)
    return rows


def load_l2(spec, slides, records, target, splits, width):
    path = check_file(spec)
    with np.load(path, allow_pickle=False) as bundle:
        ids = bundle["slide_ids"].astype(str)
        index = {name: i for i, name in enumerate(ids)}
        if len(index) != len(ids) or set(index) != set(slides):
            raise ValueError("L2 cache has different development slide membership")
        order = np.array([index[slide] for slide in slides])
        for column, expected in (
            ("records", records),
            ("indices", target),
            ("splits", splits),
        ):
            if not np.array_equal(bundle[column][order], expected):
                raise ValueError(f"L2 cache differs on {column}")
        policy = np.flatnonzero(bundle["policy_ids"].astype(str) == "cm5")
        if len(policy) != 1:
            raise ValueError("L2 cache must have exactly one CM5 policy")
        features = bundle["features"][policy[0], order].astype(float)
        counts = bundle["counts"][policy[0], order]
    if (
        features.shape != (len(slides), width)
        or not np.isfinite(features).all()
        or (counts <= 0).any()
    ):
        raise ValueError("Invalid L2 CM5 means or missing tile coverage")
    return features, counts


def solve_dual(gram, target, alphas):
    """Solve centered ridge from a training Gram matrix for every alpha."""
    means = gram.mean(axis=0)
    centered = gram - means[:, None] - means[None, :] + means.mean()
    eigenvalues, basis = eigh(centered, driver="evd", check_finite=False)
    y_mean = target.mean()
    dual = basis @ (
        (basis.T @ (target - y_mean))[:, None]
        / (np.maximum(eigenvalues, 0)[:, None] + alphas)
    )
    return dual, y_mean


def train_arm(name, x, target, train, val, folds, alphas, locked_alpha=None):
    x_train = x[train]
    yt = target[train]
    gram = x_train @ x_train.T
    results = []
    cv_aucs = []
    for fold_number, (fit, assess) in enumerate(folds, start=1):
        fit_gram = gram[np.ix_(fit, fit)]
        dual, y_mean = solve_dual(fit_gram, yt[fit], alphas)
        cross = gram[np.ix_(assess, fit)] - fit_gram.mean(axis=0)
        scores = (cross - cross.mean(axis=1, keepdims=True)) @ dual + y_mean
        aucs = [float(roc_auc_score(yt[assess] >= 0, col)) for col in scores.T]
        cv_aucs.append(aucs)
        for alpha, auc, score in zip(alphas, aucs, scores.T, strict=True):
            results.append(
                {
                    "arm": name,
                    "fold": fold_number,
                    "alpha": float(alpha),
                    "auroc": auc,
                    "index_mae": float(np.abs(score - yt[assess]).mean()),
                }
            )
    means = dict(zip(alphas, np.mean(cv_aucs, axis=0), strict=True))
    alpha = (
        locked_alpha
        if locked_alpha is not None
        else max(means, key=lambda a: (means[a], a))
    )
    dual, y_mean = solve_dual(gram, yt, np.array([alpha]))
    weights = (x_train - x_train.mean(axis=0)).T @ dual[:, 0]
    intercept = float(y_mean - x_train.mean(axis=0) @ weights)
    prediction = x[val] @ weights + intercept
    return float(alpha), float(means[alpha]), results, weights, intercept, prediction


def verify_baselines(spec, slides, records, target, selected, total, predictions):
    with check_file(spec).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_slide = {row["slide_id"]: row for row in rows}
    if len(by_slide) != len(rows) or set(by_slide) != set(slides):
        raise ValueError(
            "Locked validation predictions have different slide membership"
        )
    for i, slide in enumerate(slides):
        row = by_slide[slide]
        if (
            row["record_num"],
            float(row["target"]),
            int(row["selected_tiles"]),
            int(row["total_tiles"]),
        ) != (records[i], target[i], selected[i], total[i]):
            raise ValueError(
                f"Locked OR roster or tile-count parity failed for {slide}"
            )
    errors = {}
    for model, column in ((L2, "L2 CM5"), (OR, "L1 OR")):
        old = np.array([float(by_slide[slide][column]) for slide in slides])
        new = predictions[model]
        if not np.isfinite(old).all() or not np.allclose(old, new, atol=1e-7, rtol=0):
            raise ValueError(f"Locked validation prediction parity failed for {column}")
        if not np.array_equal(old >= 0, new >= 0):
            raise ValueError(f"Locked validation sign parity failed for {column}")
        errors[model] = float(np.max(np.abs(new - old)))
    return errors


def contrast(candidate, reference, target, boot, predictions):
    new, old = predictions[candidate], predictions[reference]
    labels = target >= 0
    right_new, right_old = (new >= 0) == labels, (old >= 0) == labels
    delta = boot[candidate] - boot[reference]
    return {
        "candidate": candidate,
        "reference": reference,
        "delta_auroc": float(roc_auc_score(labels, new) - roc_auc_score(labels, old)),
        "delta_auroc_ci_low": float(np.quantile(delta, 0.025)),
        "delta_auroc_ci_high": float(np.quantile(delta, 0.975)),
        "delta_index_mae": float(
            np.abs(new - target).mean() - np.abs(old - target).mean()
        ),
        "corrected": int((right_new & ~right_old).sum()),
        "introduced": int((~right_new & right_old).sum()),
    }


def run(config_path: Path, scratch: Path, workers: int):
    started = perf_counter()
    config = json.loads(config_path.read_text())
    output = Path(config["output_root"])
    if output.exists():
        raise FileExistsError(output)
    roster = load_reference_roster(config)
    mapping = check_file(
        {"path": config["mapping_path"], "sha256": config["mapping_sha256"]}
    )
    membership = load_membership(mapping, labels="dev")
    slides = np.array(sorted(roster))
    records = np.array([roster[s]["record_num"] for s in slides])
    splits = np.array([roster[s]["split"] for s in slides])
    target = np.array([membership[s].target for s in slides], dtype=float)
    if (
        any(
            (membership[s].record_num, membership[s].split) != (r, p)
            for s, r, p in zip(slides, records, splits, strict=True)
        )
        or not np.isfinite(target).all()
    ):
        raise ValueError("Canonical development roster mismatch")
    train, val = (np.flatnonzero(splits == split) for split in ("train", "val"))
    if [len(train), len(val)] != config["counts"] or len(set(target[val] >= 0)) != 2:
        raise ValueError(
            "Expected fixed train and validation counts and both validation classes"
        )
    folds = reference_training_folds(
        target[train],
        np.array([roster[s]["fold"] for s in slides[train]]),
        config["fit"]["cv_folds"],
    )
    width = config["embedding_width"]
    l2, l2_counts = load_l2(
        config["l2_cm5_cache"], slides, records, target, splits, width
    )
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    policy, seeds, fit = config["policy"], config["random_seeds"], config["fit"]
    if policy != {
        "epithelium_threshold": 0.75,
        "cancer_threshold": 0.86,
        "radius_um": 0,
    }:
        raise ValueError("Expected the locked L1 OR thresholds and zero radius")
    l1 = {}
    for split, indices in (("train", train), ("val", val)):
        l1.update(
            zip(
                indices,
                pool_split(
                    config["l1_tissue"][split],
                    slides[indices],
                    policy,
                    seeds,
                    width,
                    scratch,
                    workers,
                ),
                strict=True,
            )
        )
    pooled, branches, counts, totals = (
        np.stack(block)
        for block in zip(*(l1[i] for i in range(len(slides))), strict=True)
    )
    del l1
    selected = counts.sum(axis=1)
    pooling_seconds = perf_counter() - started
    alphas = np.asarray(fit["alphas"], dtype=float)
    matrices = [(L2, (l2,)), (OR, (pooled,)), (POOLED, (l2, pooled))]
    matrices += [
        (name, (l2, *branches[:, i].transpose(1, 0, 2)))
        for i, name in enumerate(
            [SEPARATE, *[f"{RANDOM_PREFIX}{seed}" for seed in seeds]]
        )
    ]
    predictions, metrics, parameters, cv = {}, {}, {}, []
    with threadpool_limits(limits=workers, user_api="blas"):
        for name, blocks in matrices:
            print(f"Fitting {name}", flush=True)
            result = train_arm(
                name,
                np.column_stack(blocks).astype(float, copy=False),
                target,
                train,
                val,
                folds,
                alphas,
                fit["locked_alpha"] if name in (L2, OR) else None,
            )
            alpha, cv_auc, rows, weight, intercept, pred = result
            predictions[name] = pred
            metrics[name] = {
                "alpha": alpha,
                "train_cv_auroc": cv_auc,
                **validation_metrics(target[val], pred),
            }
            parameters[name + "_weights"] = weight
            parameters[name + "_intercept"] = intercept
            cv.extend(rows)
    parity = verify_baselines(
        config["locked_validation"],
        slides[val],
        records[val],
        target[val],
        selected[val],
        totals[val],
        predictions,
    )
    draws = stratified_record_draws(
        target[val] >= 0,
        records[val],
        fit["bootstrap_replicates"],
        fit["bootstrap_seed"],
    )
    boot = {
        name: auc_draws(target[val] >= 0, pred, draws)
        for name, pred in predictions.items()
    }
    comparisons = [(POOLED, L2), (SEPARATE, L2), (SEPARATE, POOLED)]
    comparisons += [(SEPARATE, f"{RANDOM_PREFIX}{seed}") for seed in seeds]
    paired = [contrast(a, b, target[val], boot, predictions) for a, b in comparisons]
    random_delta = boot[SEPARATE] - np.mean(
        [boot[f"{RANDOM_PREFIX}{seed}"] for seed in seeds], axis=0
    )
    real_vs_random = {
        "delta_auroc": float(np.mean([row["delta_auroc"] for row in paired[3:]])),
        "delta_auroc_95pct": np.quantile(random_delta, [0.025, 0.975]).tolist(),
        "delta_index_mae": float(
            np.mean([row["delta_index_mae"] for row in paired[3:]])
        ),
    }

    with TemporaryDirectory(prefix=".mask-pool-ridge-", dir=output.parent) as temp:
        directory = Path(temp) / "result"
        directory.mkdir(mode=0o700)
        write_rows(directory / "training_cv.csv", cv)
        write_rows(directory / "paired_validation.csv", paired)
        write_rows(
            directory / "validation_predictions.csv",
            [
                {
                    "slide_id": slides[i],
                    "record_num": records[i],
                    "target": target[i],
                    **{name: pred[j] for name, pred in predictions.items()},
                }
                for j, i in enumerate(val)
            ],
        )
        write_rows(
            directory / "coverage.csv",
            [
                {
                    "slide_id": slide,
                    "record_num": records[i],
                    "split": splits[i],
                    "fold": roster[slide]["fold"],
                    "l1_total": int(totals[i]),
                    "l1_or_tiles": int(selected[i]),
                    "l2_cm5_tiles": int(l2_counts[i]),
                    **{
                        name: int(n)
                        for name, n in zip(BRANCHES, counts[i], strict=True)
                    },
                }
                for i, slide in enumerate(slides)
            ],
        )
        np.savez(directory / "ridge_heads.npz", **parameters)
        write_json(
            directory / "metrics.json",
            {
                "metrics": metrics,
                "separate_vs_mean_random_control": real_vs_random,
                "baseline_max_absolute_prediction_error": parity,
                "training_slides": len(train),
                "validation_slides": len(val),
                "validation_records": len(set(records[val])),
                "pooling_and_inputs_seconds": pooling_seconds,
                "elapsed_seconds": perf_counter() - started,
            },
        )
        write_json(
            directory / "manifest.json",
            {
                "config_sha256": file_digest(config_path),
                "artifacts": {
                    p.name: file_digest(p) for p in sorted(directory.iterdir())
                },
            },
        )
        directory.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.config, args.scratch, args.workers)


if __name__ == "__main__":
    main()
