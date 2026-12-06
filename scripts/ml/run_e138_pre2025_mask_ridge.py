"""Fit the fixed, assay-year-ordered E138 mask comparison on local E09 data."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest
from scripts.ml import run_e130_l2_nuisance_ridge as e130
from scripts.ml import run_e133_mask_compartment_fusion as e133


YEAR = 2025
NUISANCE = "cm5_e130_nuisance_metadata_free"


def hashed_head(w, b):
    return hashlib.sha256(np.r_[w, b].astype("<f8").tobytes()).hexdigest()


def all_source_parity(x, y, old_scores, folds, train, val, e09):
    partitions = [
        (train[a], train[b])
        for a, b in e130.reference_training_folds(y[train], folds[train], 5)
    ] + [(train, val)]
    gram = x @ x.T
    errors = []
    for fit, held in partitions:
        weights, intercept = e130.fit_weighted(
            x[fit], gram[np.ix_(fit, fit)], y[fit], np.ones(len(fit))
        )
        errors.append(
            float(np.max(np.abs(x[held] @ weights + intercept - old_scores[held])))
        )
    archived = json.loads(
        e130.locked(e09 / "manifest.json", e130.MANIFEST_SHA).read_text()
    )
    with np.load(
        e130.locked(e09 / "heads.npz", archived["artifacts"]["heads.npz"]),
        allow_pickle=False,
    ) as expected:
        head_gap = max(
            float(np.max(np.abs(weights - expected["l2_cm5_weights"]))),
            float(abs(intercept - expected["l2_cm5_intercept"])),
        )
    if max(*errors, head_gap) > e130.PARITY_TOL:
        raise ValueError("Historical all-source E09 score or head parity failed")
    return {
        "grouped_oof_max_abs": max(errors[:5]),
        "archive_max_abs": errors[-1],
        "archive_coefficients_max_abs": head_gap,
        "archive_all_source_head_sha256": hashed_head(weights, intercept),
    }


def selected_rows(archive, member, policy, selected, shape, dtype):
    """Read only the selected consecutive row spans of a raw NPY policy block."""
    spec = archive.getinfo(f"{member}.npy")
    if spec.compress_type != ZIP_STORED:
        raise ValueError("Sealed E131 pool storage changed")
    with archive.open(spec) as stream:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError("Unexpected NPY format in sealed pool")
        dims, fortran, kind = np.lib.format.read_array_header_1_0(stream)
        if (
            dims != shape
            or fortran
            or kind != np.dtype(dtype)
            or np.any(np.diff(selected) <= 0)
        ):
            raise ValueError("Sealed policy layout or selected row order differs")
        width = int(np.prod(dims[2:], dtype=np.int64))
        base = stream.tell() + policy * dims[1] * width * kind.itemsize
        out = []
        for run in np.split(selected, np.flatnonzero(np.diff(selected) != 1) + 1):
            stream.seek(base + run[0] * width * kind.itemsize)
            n = len(run) * width
            payload = stream.read(n * kind.itemsize)
            if len(payload) != n * kind.itemsize:
                raise ValueError("Incomplete selected pooled row span")
            out.append(
                np.frombuffer(payload, dtype=kind).reshape((len(run), *dims[2:]))
            )
    return np.concatenate(out)


def pooled_compartments(path, source_lock, e09, required, x, baseline_counts):
    provenance = json.loads(e133.sealed(source_lock, e133.E131_LOCK_SHA).read_text())
    if provenance["input_sha256"]["l2_pool"] != e133.POOL_SHA or not set(
        e133.POLICIES
    ) <= set(provenance["policy_ids"]):
        raise ValueError("E138 strict policies are outside the sealed E131 manifest")
    manifest = json.loads(
        e130.locked(e09 / "manifest.json", e130.MANIFEST_SHA).read_text()
    )
    predictions = e130.locked(
        e09 / "predictions.private.csv",
        manifest["artifacts"]["predictions.private.csv"],
    )
    with predictions.open(newline="") as stream:
        ordered_ids = [row["slide_id"] for row in csv.DictReader(stream)]
    shape = (e133.POLICY_COUNT, e133.DEVELOPMENT)
    feature_shape = (*shape, e133.WIDTH)
    with np.load(path, allow_pickle=False) as metadata, ZipFile(path) as archive:
        index = {slide: i for i, slide in enumerate(metadata["slide_ids"].tolist())}
        if set(index) != set(ordered_ids) or len(index) != e133.DEVELOPMENT:
            raise ValueError("E09 and E131 development roster mismatch")
        positions = np.array([index[ordered_ids[row]] for row in required])
        sort = np.argsort(positions)
        revert = np.argsort(sort)
        ordered = positions[sort]
        policies = metadata["policy_ids"].tolist()
        matrix = {}
        coverage = {}
        for name in (*e133.POLICIES, "tissue"):
            if policies.count(name) != 1:
                raise ValueError("Duplicate or missing sealed E131 policy")
            pos = policies.index(name)
            coverage[name] = selected_rows(
                archive, "counts", pos, ordered, shape, "int64"
            )[revert]
            matrix[name] = selected_rows(
                archive, "features", pos, ordered, feature_shape, "float32"
            )[revert].astype(float)
    cm5, _, and_id = e133.POLICIES
    if (
        not np.array_equal(matrix[cm5], x[required])
        or not np.array_equal(coverage[cm5], baseline_counts[required])
        or any(
            ((counts < 0) | (counts > coverage["tissue"])).any()
            for counts in coverage.values()
        )
        or (coverage[and_id] > coverage[cm5]).any()
    ):
        raise ValueError("CM5 identity or the strict policy count geometry differs")
    for arm in e133.POLICIES[1:]:
        missing = coverage[arm] == 0
        if not np.isfinite(matrix[arm]).all() or not np.array_equal(
            matrix[arm][missing], matrix["tissue"][missing]
        ):
            raise ValueError("The original empty mask tissue fallback changed")
    return {arm: matrix[arm] for arm in e133.POLICIES}, {
        arm: coverage[arm] for arm in e133.POLICIES
    }


def forward_fit(matrices, target, year, formats, fit, held):
    predictions, audits = {}, {}
    altered = target.copy()
    altered[held] = 100 - 3 * target[held]
    for arm, x in matrices.items():
        work = x[fit]
        gram = work @ work.T
        weight_args = (work, gram)
        baseline = np.ones(len(fit))
        w, b = e130.fit_weighted(*weight_args, target[fit], baseline)
        replay = e130.fit_weighted(*weight_args, altered[fit], baseline)
        if not np.array_equal(w, replay[0]) or b != replay[1]:
            raise ValueError("Held outcomes changed the fixed forward ridge")
        p_w, p_b, _ = e130.independent_primal(
            work, target[fit], np.empty((len(fit), 0))
        )
        pred = x[held] @ w + b
        audits[arm] = {
            "head_sha256": hashed_head(w, b),
            "independent_primal_max_abs": float(
                np.max(np.abs(pred - (x[held] @ p_w + p_b)))
            ),
            "held_label_perturbation_exact": True,
        }
        predictions[arm] = pred
    x = matrices["cm5"]
    w, b, effects, schema, design = e130.fit_candidate(x, target, year, formats, fit)
    rep = e130.fit_candidate(x, altered, year, formats, fit)
    if not all(
        np.array_equal(a, b) for a, b in zip((w, b, effects), rep[:3], strict=True)
    ):
        raise ValueError("Held outcomes changed the optional nuisance fit")
    if YEAR in schema[0] or np.any(
        e130.held_metadata(np.array([YEAR]), np.array([""]), schema)
    ):
        raise ValueError("The unseen 2025 intercept must stay neutral")
    p_w, p_b, _ = e130.independent_primal(x[fit], target[fit], design)
    predictions[NUISANCE] = x[held] @ w + b
    audits[NUISANCE] = {
        "head_sha256": hashed_head(w, b),
        "independent_primal_max_abs": float(
            np.max(np.abs(predictions[NUISANCE] - (x[held] @ p_w + p_b)))
        ),
        "held_label_perturbation_exact": True,
        "metadata_in_prediction": False,
    }
    if any(
        row["independent_primal_max_abs"] > e130.PARITY_TOL for row in audits.values()
    ):
        raise ValueError("Independent forward scores differ")
    return predictions, audits


def describe_arm(y, score):
    residual = score - y
    metrics = e130.group_metrics(y, score)
    metrics["mean_signed_residual"] = float(residual.mean())
    for direction, which in (
        ("strong_high", y >= e130.STRONG),
        ("strong_low", y <= -e130.STRONG),
    ):
        signed = residual[which]
        metrics[direction] = {
            "mean_signed_residual": float(signed.mean()) if len(signed) else None,
            "under_count": int(np.count_nonzero(signed < 0)),
            "over_count": int(np.count_nonzero(signed > 0)),
        }
    return metrics


def summarize(y, family, scores):
    metrics = {arm: describe_arm(y, p) for arm, p in scores.items()}
    label = y >= 0
    draws = e130.stratified_record_draws(label, family, e130.BOOTSTRAPS, e130.SEED)
    counts = np.array([np.bincount(draw, minlength=len(y)) for draw in draws])
    two = np.unique(label).size == 2
    uncertainty = {}
    for name, score in scores.items():
        base = (
            e130.validation_bootstrap(y, score, counts, draws)
            if two
            else {"index_mae": (counts @ np.abs(score - y)) / counts.sum(axis=1)}
        )
        uncertainty[name] = base | {
            "mean_signed_residual": (counts @ (score - y)) / counts.sum(axis=1)
        }
    paired = {}
    for name, row in metrics.items():
        if name == "cm5":
            continue
        paired[name] = {}
        for key in ("auroc", "index_mae", "balanced_accuracy", "mean_signed_residual"):
            m = f"val_{key}" if key != "mean_signed_residual" else key
            paired[name][key] = {
                "candidate_minus_cm5": row[m] - metrics["cm5"][m]
                if row[m] is not None
                else None,
                "paired_95": np.quantile(
                    uncertainty[name][key] - uncertainty["cm5"][key], [0.025, 0.975]
                ).tolist()
                if key in uncertainty[name]
                else None,
            }
    return {
        "slides": len(y),
        "normalized_families": len(set(family)),
        "reference_a": int(label.sum()),
        "metrics": metrics,
        "paired": paired,
        "directional_sign_misses_and_changes": {
            arm: e130.directional_signs(y, scores["cm5"], value)
            for arm, value in scores.items()
        },
    }


def run(args):
    x, y, reference, years, formats, folds, family, train, val, counts = (
        e130.load_inputs(args)
    )
    primary = train[years[train] == YEAR]
    archive = val[years[val] == YEAR]
    held = np.r_[primary, archive]
    possible = train[(years[train] > 0) & (years[train] < YEAR)]
    fit = e130.purged_indices(family, possible, held)
    if (
        set(family[fit]) & set(family[held])
        or np.unique(y[fit] >= 0).size != 2
        or not (len(primary) and len(archive))
    ):
        raise ValueError(
            "The verified forward fit lacks support or overlaps the held families"
        )
    required = np.unique(np.r_[fit, held])
    if len(required) != len(fit) + len(held):
        raise ValueError("A forward fit or assessment row appears twice")
    read_fit, read_held = (
        np.searchsorted(required, indices) for indices in (fit, held)
    )
    with threadpool_limits(limits=2, user_api="blas"):
        parity = all_source_parity(x, y, reference, folds, train, val, args.e09)
        predictors, coverage = pooled_compartments(
            args.cache, args.e131_lock, args.e09, required, x, counts
        )
        results, audits = forward_fit(
            predictors,
            y[required],
            years[required],
            formats[required],
            read_fit,
            read_held,
        )
        comparisons = {}
        for scope, rows, local in (
            ("training_2025_forward", primary, np.arange(len(primary))),
            ("archived_2025_secondary", archive, np.arange(len(primary), len(held))),
        ):
            groups = {
                "all": np.ones(len(rows), dtype=bool),
                "mrxs": formats[rows] == ".mrxs",
                "tiff": formats[rows] == ".tiff",
            }
            comparisons[scope] = {
                name: summarize(
                    y[rows][mask],
                    family[rows][mask],
                    {arm: values[local][mask] for arm, values in results.items()},
                )
                for name, mask in groups.items()
                if mask.any()
            }
    summary = {
        "experiment": "E138",
        "protocol_sha256": args.protocol_sha256,
        "worker_sha256": file_digest(Path(__file__)),
        "cache_sha256": e130.CACHE_SHA,
        "exact_roster_sha256": e130.ROSTER_SHA,
        "e131_policy_lock_sha256": e133.E131_LOCK_SHA,
        "e09_assay_year_pinned_manifest_sha256": e130.MANIFEST_SHA,
        "format_mapping_sha256": e130.MAPPING_SHA,
        "cutoff_assay_year": YEAR,
        "ridge_alpha": e130.ALPHA,
        "nuisance_alpha": e130.NUISANCE_ALPHA,
        "derived_partition_sha256": {
            k: hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()
            for k, ids in (
                ("fit", fit),
                ("training_2025", primary),
                ("archive_2025", archive),
            )
        },
        "n_fit": len(fit),
        "n_fit_normalized_families": len(set(family[fit])),
        "pre2025_purged_rows": len(possible) - len(fit),
        "fit_assay_year_counts": {
            int(year): int((years[fit] == year).sum()) for year in np.unique(years[fit])
        },
        "held_assessment_families_shared_between_slices": len(
            set(family[primary]) & set(family[archive])
        ),
        "empty_mask_counts_on_fit_and_all_assessment": {
            arm: [int(np.count_nonzero(c[sel] == 0)) for sel in (read_fit, read_held)]
            for arm, c in coverage.items()
        },
        "bootstrap_family_replicates": e130.BOOTSTRAPS,
        "fixed_E09_all_source_parity": parity,
        "forward_head_audits": audits,
        "results": comparisons,
    }
    with args.output.open("x") as handle:
        handle.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "cache",
        "e09",
        "mapping",
        "roster",
        "e131-lock",
        "protocol",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    e130.locked(args.protocol, args.protocol_sha256)
    run(args)


if __name__ == "__main__":
    main()
