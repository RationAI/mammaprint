"""Fit the fixed original training OOF ridge with retained-tile PIQE covariates."""

import argparse
import csv
import os
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from scripts.ml import fit_e147_cluster_conditional_ridge as original


ROOT = Path("outputs/mask-error-driven-loop-20261205")
PROTOCOL_SHA = "98b17d9d362d7a8cc9aae2bc9d04a59ab2dc8b04980562fcd7ec1ae38b9e5522"
E14_SHA = "649e662d975c5d3637479135e33bc816186b6befdc8c332494f974c403c3b33e"
PURGES = (2, 1, 0, 0, 1)
ALPHA, TOL = 100.0, 1e-10
PIQE = ("piqe_clean_mean", "piqe_clean_p10_linear", "piqe_clean_fraction_lt_0_60")
CSV_FIELDS = {
    "slide_id",
    "normalized_family",
    "held_fold",
    "n_original_retained_cm5_tiles",
    *PIQE,
}
COLUMNS = {
    "raw": (),
    "count": (0,),
    "piqe": (1, 2, 3),
    "count_and_piqe": (0, 1, 2, 3),
}
COMPARISONS = (("count_and_piqe", "count"), ("piqe", "raw"), ("count", "raw"))
METRICS = ("auroc", "index_mae", "balanced_accuracy")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def target_vector(path, data):
    with np.load(original.sealed(path, E14_SHA), allow_pickle=False) as archive:
        names, families, folds, y = (
            archive[key].reshape(-1)
            for key in ("slides", "families", "folds", "target")
        )
    rank = np.argsort(names, kind="stable")
    require(
        np.array_equal(names[rank], data.slide_ids)
        and np.array_equal(families[rank], data.families)
        and np.array_equal(folds[rank], data.folds)
        and np.isfinite(y).all(),
        "Training-only source labels, families or folds differ from the original roster",
    )
    return y[rank]


def covariates(path, digest, data):
    with original.sealed(path, digest).open(newline="", encoding="utf-8-sig") as file:
        source = csv.DictReader(file)
        require(
            source.fieldnames is not None
            and len(source.fieldnames) == len(CSV_FIELDS)
            and set(source.fieldnames) == CSV_FIELDS,
            "The sealed PIQE table has an unexpected schema",
        )
        rows = list(source)
    keyed = {row["slide_id"]: row for row in rows}
    require(
        len(rows) == len(keyed) == 1428 and set(keyed) == set(data.slide_ids),
        "PIQE coverage differs from the original training cohort",
    )
    ordered = [keyed[slide] for slide in data.slide_ids]
    require(
        all(
            row["normalized_family"] == family
            and int(row["held_fold"]) == fold
            and int(row["n_original_retained_cm5_tiles"]) == count
            for row, family, fold, count in zip(
                ordered, data.families, data.folds, data.counts, strict=True
            )
        ),
        "PIQE family, held fold or original CM5 count differs",
    )
    qc = np.asarray([[float(row[k]) for k in PIQE] for row in ordered])
    require(
        np.isfinite(qc).all()
        and (qc[:, :2] > 0.5).all()
        and (qc <= 1).all()
        and (qc[:, 2] >= 0).all(),
        "Sealed summaries disagree with retained overlap and fraction bounds",
    )
    return np.column_stack((np.log(data.counts), qc))


def transform(z, fit, held):
    center, sd = z[fit].mean(axis=0), z[fit].std(axis=0)
    valid = np.ptp(z[fit], axis=0) > 0
    scaled = [
        np.divide(z[indices] - center, sd, out=np.zeros_like(z[indices]), where=valid)
        for indices in (fit, held)
    ]
    return *scaled, valid.tolist()


def direct(x_fit, x_held, target):
    offset = x_fit.mean(axis=0)
    design = x_fit - offset
    gram = design.T @ design
    gram.flat[:: len(gram) + 1] += ALPHA
    rhs = design.T @ (target - target.mean())
    coefficients = cho_solve(
        cho_factor(gram, lower=True, overwrite_a=True, check_finite=False),
        rhs,
        check_finite=False,
    )
    return (x_held - offset) @ coefficients + target.mean()


def fit(data, extras, labels, splits):
    means = data.mean.astype(np.float64)
    base = means @ means.T
    result = {name: np.full(len(labels), np.nan) for name in COLUMNS}
    ledger = []
    for fold, expected_purge in zip(original.FOLDS, PURGES, strict=True):
        part = splits[f"o{fold}"]
        learn, held = part.fit, part.held
        purge = len(labels) - len(learn) - len(held)
        require(
            purge == expected_purge
            and not set(data.families[learn]) & set(data.families[held]),
            "Original family-disjoint fit membership changed",
        )
        train, cross, _ = original.block(base, learn, held)
        zfit, zheld, active = transform(extras, learn, held)
        altered = extras.copy()
        altered[held] = 3 + altered[held] * 11
        fit_again, _, active_again = transform(altered, learn, held)
        require(
            np.array_equal(zfit, fit_again) and active == active_again,
            "Held-value perturbation changed fit-only scaling",
        )
        y = labels[learn]
        for arm, cols in COLUMNS.items():
            u, v = zfit[:, cols], zheld[:, cols]
            gram = train + u @ u.T
            gram.flat[:: len(gram) + 1] += ALPHA
            coeff = cho_solve(
                cho_factor(gram, lower=True, overwrite_a=True, check_finite=False),
                y - y.mean(),
                check_finite=False,
            )
            result[arm][held] = (cross + v @ u.T) @ coeff + y.mean()
        independently = direct(
            np.column_stack((means[learn], zfit)),
            np.column_stack((means[held], zheld)),
            y,
        )
        delta = float(np.max(np.abs(independently - result["count_and_piqe"][held])))
        require(delta <= TOL, "Independent primal and dual candidate fits differ")
        ledger.append(
            {
                "held_fold": fold,
                "fit_rows": len(learn),
                "held_rows": len(held),
                "related_training_rows_purged": purge,
                "candidate_primal_dual_max_abs": delta,
                "covariate_columns_active": active,
                "held_perturbation_preserves_fit_scaler": True,
            }
        )
    require(
        all(np.isfinite(v).all() for v in result.values()),
        "Expected every original training row assessed once",
    )
    return result, ledger


def compare(scores, y, families):
    draws = original.stratified_record_draws(y >= 0, families, 2000, 477)
    weights = np.array([np.bincount(draw, minlength=len(y)) for draw in draws])
    observed, bootstrap = {}, {}
    for arm, pred in scores.items():
        observed[arm] = {
            k.removeprefix("val_"): v
            for k, v in original.validation_metrics(y, pred).items()
        }
        bootstrap[arm] = original.validation_bootstrap(y, pred, weights, draws)
        first = original.validation_metrics(y[draws[0]], pred[draws[0]])
        require(
            all(abs(bootstrap[arm][k][0] - first["val_" + k]) <= TOL for k in METRICS),
            "Independent first family resample differs",
        )
    comparisons = {}
    for candidate, base in COMPARISONS:
        paired = {
            k: {
                "delta": observed[candidate][k] - observed[base][k],
                "paired_95": np.quantile(
                    bootstrap[candidate][k] - bootstrap[base][k], [0.025, 0.975]
                ).tolist(),
            }
            for k in METRICS
        }
        comparisons[f"{candidate}_vs_{base}"] = {
            "paired": paired,
            "signs": original.directional_signs(y, scores[base], scores[candidate]),
        }
    return observed, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("roster", "pool", "targets", "e130", "qc", "output"):
        parser.add_argument(f"--{item}", type=Path, required=True)
    parser.add_argument("--qc-sha", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    original.sealed(ROOT / "e477-retained-piqe-oof-protocol.md", PROTOCOL_SHA)
    data, _ = original.read_training(args.roster, args.pool)
    y = target_vector(args.targets, data)
    extras = covariates(args.qc, args.qc_sha, data)
    splits = original.compile_partitions(data)
    with threadpool_limits(2, user_api="blas"):
        predictions, ledger = fit(data, extras, y, splits)
        parity = original.verify_reference(args.e130, data, y, predictions["raw"])
        observed, comparisons = compare(predictions, y, data.families)
    primary = comparisons["count_and_piqe_vs_count"]
    advance = (
        primary["paired"]["auroc"]["paired_95"][0] > 0
        and primary["paired"]["index_mae"]["delta"] <= 0
        and all(
            primary["signs"][side]["candidate_misses"]
            <= primary["signs"][side]["baseline_misses"]
            for side in ("high", "low")
        )
    )
    original.write_json(
        args.output,
        {
            "experiment": "E477",
            "protocol_sha256": PROTOCOL_SHA,
            "worker_sha256": original.file_digest(Path(__file__)),
            "feature_sha256": args.qc_sha,
            "scope": "record_grouped_oof_v1",
            "training_slides": len(y),
            "normalized_training_families": len(set(data.families)),
            "alpha": ALPHA,
            "rowwise_e130_original_raw_score_max_abs": parity,
            "metrics": observed,
            "comparisons": comparisons,
            "primary_advance_criterion_passed": bool(advance),
            "fold_ledger": ledger,
        },
    )


if __name__ == "__main__":
    main()
