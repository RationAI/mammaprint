"""Fit the fixed original OOF ridge with format-conditioned retained PIQE."""

import argparse
import os
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from scripts.ml import audit_e473_original_piqe_covariates as audit
from scripts.ml import audit_e477_retained_piqe_oof as base


ROOT = Path("outputs/mask-error-driven-loop-20261205")
PROTOCOL_SHA = "2a5897c9adfb6a78d105cde0b7f300bb92e9139b0479c8b70940ba97363af636"
MANIFEST_SHA = "cf047512a9775b69d67c61b8b5256e5297fa855dfdb3adc9ac27f8a6534af46d"
QC_SHA = "6eb192b2c4153a2382a742004433f2223b27f9bad8e878cfe8d67445d1b9f9f8"
FORMATS = (".mrxs", ".tiff")
o = base.original
require = base.require


def condition_format(qc, formats, learn, held):
    a = np.zeros((len(learn), qc.shape[1]))
    b = np.zeros((len(held), qc.shape[1]))
    counts = {}
    for form in FORMATS:
        local_fit = formats[learn] == form
        local_held = formats[held] == form
        require(local_fit.any(), "Original fitted formats must both be represented")
        a[local_fit], b[local_held], _ = base.transform(
            qc, learn[local_fit], held[local_held]
        )
        require(
            np.max(np.abs(a[local_fit].mean(axis=0))) < base.TOL,
            "Format-conditioned training centering changed",
        )
        counts[form[1:]] = {"fit": int(local_fit.sum()), "held": int(local_held.sum())}
    return a, b, counts


def solve(train_gram, cross, zfit, zheld, y):
    system = train_gram + zfit @ zfit.T
    system.flat[:: len(system) + 1] += base.ALPHA
    guess = cho_solve(
        cho_factor(system, lower=True, overwrite_a=True, check_finite=False),
        y - y.mean(),
        check_finite=False,
    )
    return (cross + zheld @ zfit.T) @ guess + y.mean()


def fit(data, raw_covariates, formats, y, partitions, gram):
    masks = np.column_stack((raw_covariates[:, 0], formats == ".tiff"))
    qc = raw_covariates[:, 1:]
    control, candidate = (np.full(len(y), np.nan) for _ in range(2))
    ledger = []
    for fold, purge in zip(o.FOLDS, base.PURGES, strict=True):
        part = partitions[f"o{fold}"]
        learn, held = part.fit, part.held
        require(
            len(y) - len(learn) - len(held) == purge, "Original family purge changed"
        )
        train, cross, _ = o.block(gram, learn, held)
        a, b, _ = base.transform(masks, learn, held)
        u, v, counts = condition_format(qc, formats, learn, held)
        zfit, zheld = np.column_stack((a, u)), np.column_stack((b, v))
        control[held] = solve(train, cross, a, b, y[learn])
        candidate[held] = solve(train, cross, zfit, zheld, y[learn])
        check = base.direct(
            np.column_stack((data.mean[learn], zfit)),
            np.column_stack((data.mean[held], zheld)),
            y[learn],
        )
        delta = float(np.max(np.abs(candidate[held] - check)))
        require(
            delta <= base.TOL, "Independent primal format-conditioned solver differs"
        )
        replay = qc.copy()
        replay[held] = 15 * qc[held] + 1
        shifted, _, _ = condition_format(replay, formats, learn, held)
        require(
            np.array_equal(shifted, u),
            "Held QC shift changed the fit-only within-format transform",
        )
        ledger.append(
            {
                "fold": fold,
                "fit_and_held_by_format": counts,
                "max_abs_primal_parity": delta,
            }
        )
    require(
        np.isfinite(control).all() and np.isfinite(candidate).all(),
        "Expected the full original OOF roster",
    )
    return control, candidate, ledger


def paired(y, family, a, b):
    draws = o.stratified_record_draws(y >= 0, family, 2000, 480)
    weights = np.array([np.bincount(draw, minlength=len(y)) for draw in draws])
    results = [o.validation_metrics(y, pred) for pred in (a, b)]
    boot = [o.validation_bootstrap(y, pred, weights, draws) for pred in (a, b)]
    return {
        "slides": len(y),
        "families": len(set(family)),
        "count_and_format": results[0],
        "count_format_and_conditioned_piqe": results[1],
        "paired": {
            key: {
                "delta": results[1][f"val_{key}"] - results[0][f"val_{key}"],
                "paired_95": np.quantile(
                    boot[1][key] - boot[0][key], [0.025, 0.975]
                ).tolist(),
            }
            for key in base.METRICS
        },
        "signs": o.directional_signs(y, a, b),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("roster", "pool", "targets", "e130", "qc", "slides", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    args = p.parse_args()
    os.umask(0o077)
    o.sealed(ROOT / "e480-format-conditioned-retained-piqe-protocol.md", PROTOCOL_SHA)
    data, _ = o.read_training(args.roster, args.pool)
    require(
        args.slides.name == "slides.parquet",
        "Expected exact production slide metadata filename",
    )
    lookup = audit.lookup_source(args.slides.parent, MANIFEST_SHA, set(data.slide_ids))
    formats = np.asarray([lookup[slide][1] for slide in data.slide_ids])
    require(
        set(formats) == set(FORMATS)
        and [int((formats == f).sum()) for f in FORMATS] == [1198, 230],
        "Exact original MRXS and TIFF roster counts changed",
    )
    y = base.target_vector(args.targets, data)
    extra = base.covariates(args.qc, QC_SHA, data)
    plan = o.compile_partitions(data)
    means = data.mean.astype(np.float64)
    with threadpool_limits(2, user_api="blas"):
        gram = means @ means.T
        parity = o.verify_reference(args.e130, data, y, o.fixed_baseline(gram, plan, y))
        a, b, ledger = fit(data, extra, formats, y, plan, gram)
        levels = {
            "all": np.ones(len(y), dtype=bool),
            **{f[1:]: formats == f for f in FORMATS},
        }
        comparisons = {
            case: paired(y[use], data.families[use], a[use], b[use])
            for case, use in levels.items()
        }
    o.write_json(
        args.output,
        {
            "experiment": "E480",
            "protocol_sha256": PROTOCOL_SHA,
            "piqe_csv_sha256": QC_SHA,
            "production_slide_metadata_sha256": MANIFEST_SHA,
            "fixed_alpha": base.ALPHA,
            "e130_raw_training_parity_max_abs": parity,
            "results": comparisons,
            "fold_ledger": ledger,
        },
    )


if __name__ == "__main__":
    main()
