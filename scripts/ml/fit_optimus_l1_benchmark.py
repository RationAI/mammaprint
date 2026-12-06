"""Compare L1 encoders with matched tiles and family-purged nested ridge fits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest, load_membership, write_json
from scripts.ml.fit_magnification_mask_screen import (
    reference_training_folds,
    stratified_record_draws,
    write_rows,
)
from scripts.ml.fit_tiling_values_mask_pools import (
    bootstrap_metrics,
    paired_metrics,
    point_estimates,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.run_l1_mask_pool_ridge import check_file, solve_dual
from scripts.ml.run_l2_cm5_mutils_surrogate import canonical_family
from scripts.ml.run_l2_cm5_soft_sign import purged_indices


GROUPS = ("cm5", "tissue")
DIMENSIONS = {"virchow2": 2560, "h_optimus_0": 1536, "h_optimus_1": 1536}
EXPECTED = {"train": 1428, "val": 304}
ALPHAS = np.array([0.01, 0.1, 1.0, 10.0, 100.0])
FIXED = 2
FOLDS = 5
DRAWS = 2000
SEED = 20261205
MODES = ("nested", "fixed")


def load_pool(spec, group, roster, roster_sha):
    if set(spec) != {"pool", "pool_manifest"}:
        raise ValueError(f"Expected a pool and a pool manifest for {group}")
    path = check_file(spec["pool"])
    receipt = json.loads(check_file(spec["pool_manifest"]).read_bytes())
    if (
        receipt["pooled_sha256"] != spec["pool"]["sha256"]
        or receipt["roster_sha256"] != roster_sha
        or receipt["group"] != group
        or receipt["coordinate_match"] != "exact_set"
        or receipt["dimensions"] != DIMENSIONS
        or receipt["split_counts"] != EXPECTED
    ):
        raise ValueError(f"Pool receipt does not bind the exact matched {group} inputs")

    columns = {"slide_ids", "splits", "records", "folds", "counts", *DIMENSIONS}
    with np.load(path, allow_pickle=False) as arrays:
        if set(arrays.files) != columns:
            raise ValueError(f"Unexpected {group} arrays")
        ids = arrays["slide_ids"]
        if (
            ids.ndim != 1
            or ids.dtype.kind != "U"
            or len(ids) != len(roster)
            or set(ids) != set(roster)
        ):
            raise ValueError(f"{group} requires full exact development coverage")
        splits = arrays["splits"]
        records = arrays["records"]
        folds = arrays["folds"]
        counts = arrays["counts"]
        if (
            any(
                column.shape != ids.shape for column in (splits, records, folds, counts)
            )
            or splits.dtype.kind != "U"
            or records.dtype.kind != "U"
            or folds.dtype.kind not in "iu"
            or counts.dtype.kind not in "iu"
            or (counts <= 0).any()
        ):
            raise ValueError(f"Invalid split or tile coverage in {group}")
        for slide, split, record, fold in zip(ids, splits, records, folds, strict=True):
            row = roster[slide]
            if (split, record, fold) != (row["split"], row["record_num"], row["fold"]):
                raise ValueError(
                    f"{group} split, accession or fold differs from roster"
                )
        order = np.argsort(ids, kind="stable")
        features = {}
        for encoder, dim in DIMENSIONS.items():
            data = arrays[encoder]
            if (
                data.shape != (len(roster), dim)
                or data.dtype != np.float32
                or not np.isfinite(data).all()
            ):
                raise ValueError(f"Invalid pooled {group} {encoder} features")
            features[encoder] = data[order]
        return features, counts[order]


def cross_validation(eligible, folds, family, target):
    """Use exactly the original fold identifiers still present in eligible."""
    result = []
    for k in sorted(set(folds[eligible])):
        assess = eligible[folds[eligible] == k]
        fit = purged_indices(family, eligible[folds[eligible] != k], assess)
        if len(set(target[fit] >= 0)) != 2 or set(family[fit]) & set(family[assess]):
            raise ValueError(
                "An original fold is infeasible after accession-family purge"
            )
        result.append((int(k), fit, assess))
    return result


def dual_predictions(gram, target, fit, assess, alphas):
    """Measure encoder feature energy within the fit partition, then solve every alpha."""
    k = gram[np.ix_(fit, fit)]
    mean = k.mean(axis=0)
    variance = float(k.diagonal().mean() - mean.mean())
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("A fit partition has no usable centered feature energy")
    coefficients, intercept = solve_dual(k / variance, target[fit], alphas)
    cross = (gram[np.ix_(assess, fit)] - mean) / variance
    return cross @ coefficients + intercept, coefficients, float(intercept), variance


def select_alpha(gram, target, eligible, inner):
    from sklearn.metrics import roc_auc_score

    held = np.full((len(target), len(ALPHAS)), np.nan)
    for _, fit, assess in inner:
        held[assess], *_ = dual_predictions(gram, target, fit, assess, ALPHAS)
    if not np.isfinite(held[eligible]).all():
        raise ValueError("Inner OOF scoring omitted eligible rows")
    scores = np.array(
        [
            roc_auc_score(target[eligible] >= 0, held[eligible, i])
            for i in range(len(ALPHAS))
        ]
    )
    chosen = int(np.flatnonzero(scores >= scores.max() - 1e-12)[-1])
    return chosen, scores


def fit_encoder(x, target, val, outer, final_fit, final_inner):
    x = x.astype(np.float64)
    gram = x @ x.T
    result = np.full((len(target), len(MODES)), np.nan)
    ledger = []
    for scope, fold, fit, assess, inner in [
        *outer,
        ("val", 0, final_fit, val, final_inner),
    ]:
        chosen, inner_auc = select_alpha(gram, target, fit, inner)
        all_scores, coefficients, intercept, variance = dual_predictions(
            gram, target, fit, assess, ALPHAS
        )
        result[assess] = all_scores[:, [chosen, FIXED]]
        ledger.append(
            {
                "scope": scope,
                "fold": fold,
                "fit_slides": len(fit),
                "assessed_slides": len(assess),
                "centered_feature_energy": variance,
                "nested_alpha": float(ALPHAS[chosen]),
                "selected_inner_auroc": float(inner_auc[chosen]),
                **{
                    f"inner_auc_{alpha:g}": score
                    for alpha, score in zip(ALPHAS, inner_auc, strict=True)
                },
            }
        )
        if scope == "val":
            center = x[fit].mean(axis=0)
            weights = (
                (x[fit] - center).T @ coefficients[:, [chosen, FIXED]] / variance
            ).T
            bias = intercept - weights @ center
            if not np.allclose(
                x[val] @ weights.T + bias, result[val], rtol=0, atol=1e-10
            ):
                raise RuntimeError(
                    "Stored primal heads disagree with the dual prediction"
                )
    if not np.isfinite(result).all():
        raise RuntimeError("A planned OOF or validation prediction is missing")
    return result, ledger, weights, bias


def summarize(target, families, train, val, scores):
    metrics, comparisons, interactions = [], [], []
    for scope, ids in (("train_oof", train), ("val", val)):
        y = target[ids]
        draws = stratified_record_draws(y >= 0, families[ids], DRAWS, SEED)
        for i, method in enumerate(MODES):
            values = {key: preds[ids, i] for key, preds in scores.items()}
            estimates = {
                key: point_estimates(y, score) for key, score in values.items()
            }
            boot = {
                key: bootstrap_metrics(y, score, draws) for key, score in values.items()
            }
            for (group, encoder), stats in estimates.items():
                metrics.append(
                    {
                        "scope": scope,
                        "method": method,
                        "group": group,
                        "encoder": encoder,
                        **stats,
                    }
                )
                if encoder == "virchow2":
                    continue
                key, reference = (group, encoder), (group, "virchow2")
                reference_stats = estimates[reference]
                comparisons.append(
                    {
                        "scope": scope,
                        "method": method,
                        "group": group,
                        "encoder": encoder,
                        "reference": "virchow2",
                        **paired_metrics(
                            y,
                            stats,
                            [boot[reference]],
                            [reference_stats],
                            boot[key],
                            [values[key], values[reference]],
                        ),
                        "delta_balanced_accuracy": stats["balanced_accuracy"]
                        - reference_stats["balanced_accuracy"],
                        "delta_strong_false_highs": stats["strong_false_highs"]
                        - reference_stats["strong_false_highs"],
                    }
                )
            if {group for group, _ in values} != set(GROUPS):
                continue
            for encoder in ("h_optimus_0", "h_optimus_1"):
                keys = (
                    ("tissue", encoder),
                    ("tissue", "virchow2"),
                    ("cm5", encoder),
                    ("cm5", "virchow2"),
                )
                signs = (1, -1, -1, 1)
                row = {"scope": scope, "method": method, "encoder": encoder}
                for j, metric in enumerate(("auroc", "index_mae")):
                    point = sum(
                        sign * estimates[key][metric]
                        for sign, key in zip(signs, keys, strict=True)
                    )
                    samples = sum(
                        sign * boot[key][j]
                        for sign, key in zip(signs, keys, strict=True)
                    )
                    lo, hi = np.quantile(samples, (0.025, 0.975))
                    row.update(
                        {
                            f"delta_{metric}": point,
                            f"{metric}_ci_low": lo,
                            f"{metric}_ci_high": hi,
                        }
                    )
                interactions.append(row)
    return metrics, comparisons, interactions


def run(config_path, output, threads):
    if output.exists() or not output.parent.is_dir():
        raise ValueError("Supply a new output directory under an existing parent")
    started = perf_counter()
    config = json.loads(config_path.read_bytes())
    roster = load_reference_roster(config)
    if roster is None:
        raise ValueError("Supply the pinned development roster")
    groups = tuple(group for group in GROUPS if group in config["pools"])
    if not groups or set(groups) != set(config["pools"]):
        raise ValueError("Expected CM5 and/or tissue pools")
    mapping = load_membership(check_file(config["data_mapping"]), labels="dev")
    ids = sorted(roster)
    records = np.array([roster[s]["record_num"] for s in ids])
    splits = np.array([roster[s]["split"] for s in ids])
    families = np.array([canonical_family(record) for record in records])
    folds = np.array([roster[s]["fold"] for s in ids])
    if any(
        (mapping[s].split, mapping[s].record_num) != (split, record)
        or mapping[s].target is None
        for s, split, record in zip(ids, splits, records, strict=True)
    ):
        raise ValueError("Development mapping differs from the frozen cohort")
    target = np.array([mapping[s].target for s in ids], dtype=np.float64)
    train, val = (np.flatnonzero(splits == name) for name in EXPECTED)
    if (len(train), len(val)) != tuple(EXPECTED.values()) or not np.isfinite(
        target
    ).all():
        raise ValueError("Unexpected development coverage or nonfinite target")
    # Validate that the reference assignment has every original fold and use it in
    # all validation/tuning stages, purging normalized families at each boundary.
    reference_training_folds(target[train], folds[train], FOLDS)
    outer = [
        ("train_oof", k, fit, assess, cross_validation(fit, folds, families, target))
        for k, fit, assess in cross_validation(train, folds, families, target)
    ]
    final_fit = purged_indices(families, train, val)
    final_inner = cross_validation(final_fit, folds, families, target)
    scores, coverage, ledger, artifacts = {}, [], [], {}
    with threadpool_limits(limits=threads, user_api="blas"):
        for group in groups:
            features, counts = load_pool(
                config["pools"][group],
                group,
                roster,
                config["reference_roster"]["sha256"],
            )
            for scope, idx in (("train", train), ("val", val)):
                coverage.append(
                    {
                        "group": group,
                        "scope": scope,
                        "slides": len(idx),
                        "tiles_per_encoder": int(counts[idx].sum()),
                        "min_tiles_per_slide": int(counts[idx].min()),
                        "median_tiles_per_slide": float(np.median(counts[idx])),
                    }
                )
            for encoder, x in features.items():
                result, rows, w, b = fit_encoder(
                    x, target, val, outer, final_fit, final_inner
                )
                scores[group, encoder] = result
                ledger.extend(
                    {"group": group, "encoder": encoder, **row} for row in rows
                )
                artifacts[f"{group}_{encoder}_weights"] = w
                artifacts[f"{group}_{encoder}_intercepts"] = b
    metrics, comparisons, interactions = summarize(target, families, train, val, scores)

    with TemporaryDirectory(prefix=".optimus-fit-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        write_rows(stage / "metrics.csv", metrics)
        write_rows(stage / "contrasts.csv", comparisons)
        write_rows(stage / "coverage.csv", coverage)
        write_rows(stage / "folds.csv", ledger)
        if interactions:
            write_rows(stage / "interactions.csv", interactions)
        write_rows(
            stage / "predictions.private.csv",
            [
                {
                    "group": group,
                    "encoder": encoder,
                    "method": method,
                    "slide_id": ids[j],
                    "scope": "train_oof" if splits[j] == "train" else "val",
                    "record_num": records[j],
                    "index": float(target[j]),
                    "score": float(predictions[j, i]),
                }
                for (group, encoder), predictions in scores.items()
                for i, method in enumerate(MODES)
                for j in range(len(ids))
            ],
        )
        np.savez_compressed(stage / "ridge-heads.npz", methods=MODES, **artifacts)
        write_json(
            stage / "manifest.json",
            {
                "config_sha256": file_digest(config_path),
                "groups": groups,
                "alphas": ALPHAS.tolist(),
                "fixed_alpha": float(ALPHAS[FIXED]),
                "bootstrap_draws": DRAWS,
                "training_validation_fit_slides": len(final_fit),
                "test_inputs": [],
                "elapsed_seconds": perf_counter() - started,
                "artifacts": {p.name: file_digest(p) for p in sorted(stage.iterdir())},
            },
        )
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args()
    run(args.config, args.output, args.threads)
