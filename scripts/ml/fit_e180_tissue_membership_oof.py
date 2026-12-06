"""Fit the five fixed E180 membership arms on original grouped training OOF only."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest
from scripts.ml.e147_cluster_feature_contract import canonical_sha
from scripts.ml.e180_tissue_membership_contract import ARMS, LOCK_SHA
from scripts.ml.pool_e150_cluster_feature_cache import (
    PARTITION_LOCK_SHA,
    SOURCE_LOCK_SHA,
    checked_json,
    ensure_private_directory,
    publish_lock,
    save_json,
)
from scripts.ml.pool_e180_tissue_membership import load_packet
from scripts.ml.run_e178_l2_tissue_fraction_oof import (
    LOCK_SHA as E178_LOCK_SHA,
)
from scripts.ml.run_e178_l2_tissue_fraction_oof import (
    load_assay_input,
    original_roster,
    paired_metrics,
    pool_prefix,
    primal,
)
from scripts.ml.run_l2_cm5_assay_weighting import ALPHA, fit_weighted


def grouped_heads(means, target, folds, families, plan, *, arms=ARMS):
    """Fit strictly purged partitions, with independent primal ridge replay."""
    if ALPHA != 100:
        raise ValueError("Original raw ridge penalty changed")
    if not arms or len(set(arms)) != len(arms) or not set(arms) <= set(ARMS):
        raise ValueError("Expected distinct original membership arms")
    covered = np.zeros(len(target), dtype=np.int16)
    predictions = np.full((len(arms), len(target)), np.nan)
    records = []
    fit_pairs = []
    for fold in range(1, 6):
        held = np.flatnonzero(folds == fold)
        outer = np.flatnonzero(folds != fold)
        fit = outer[~np.isin(families[outer], families[held])]
        proof = plan["dictionaries"][f"o{fold}"]
        if (
            not len(held)
            or np.unique(target[fit] >= 0).size != 2
            or set(families[held]) & set(families[fit])
            or len(fit) != proof["fit_rows"]
            or canonical_sha(fit.tolist()) != proof["fit_row_ordinals_sha256"]
            or canonical_sha(sorted(set(families[fit])))
            != proof["allowed_families_sha256"]
        ):
            raise ValueError("Original normalized family-purged partition changed")
        fit_pairs.append((fit, held))
        covered[held] += 1
        records.append(
            {
                "fold": fold,
                "fit_rows": len(fit),
                "held_rows": len(held),
                "purged_fit_rows": len(outer) - len(fit),
                "family_overlap": 0,
                "primal_max_absolute_difference_by_arm": {},
            }
        )
    for name, arm, prediction in zip(arms, means, predictions, strict=True):
        x = arm.astype(np.float64)
        gram = x @ x.T
        for (fit, held), row in zip(fit_pairs, records, strict=True):
            train = x[fit]
            y = target[fit]
            weights, bias = fit_weighted(
                train, gram[np.ix_(fit, fit)], y, np.ones(len(fit))
            )
            held_raw = x[held]
            prediction[held] = held_raw @ weights + bias
            independent_w, independent_b = primal(train, y)
            gap = float(
                np.max(
                    np.abs(held_raw @ independent_w + independent_b - prediction[held])
                )
            )
            if not np.isfinite(gap) or gap > 1e-10:
                raise ValueError("Independent primal prediction exceeded tolerance")
            row["primal_max_absolute_difference_by_arm"][name] = gap
    if not np.all(covered == 1) or not np.isfinite(predictions).all():
        raise ValueError(
            "Each original training row requires exactly one valid OOF prediction"
        )
    return predictions, records


def run(args):
    lock = checked_json(args.lock, LOCK_SHA)
    e178 = checked_json(args.e178_lock, E178_LOCK_SHA)
    plan = checked_json(args.partition_lock, PARTITION_LOCK_SHA)
    ensure_private_directory(args.pooled)
    ensure_private_directory(args.output.parent)
    staged = checked_json(args.pooled / "manifest.json", args.pooled_sha256)
    pins = lock["pins"]
    required = {
        "status": "complete",
        "scope": "train_only",
        "training_scope_only": True,
        "arms": list(ARMS),
        "analysis_lock_sha256": LOCK_SHA,
        "source_lock_sha256": SOURCE_LOCK_SHA,
        "partition_lock_sha256": PARTITION_LOCK_SHA,
        "roster_sha256": pins["reference_roster_sha256"],
        "reference_pool_sha256": pins["reference_pool_sha256"],
        "membership_manifest_sha256": args.membership_sha256,
        "original_CM5_mean_bitwise_equal": True,
        "native_coordinate_digests_and_block_counts_verified": True,
    }
    if any(staged.get(key) != value for key, value in required.items()):
        raise ValueError("Protected pooled artifact lacks exact E180 input bindings")
    for key in ("canonical_slide_order_sha256", "n_train", "width", "tiles"):
        if staged[key] != plan[key]:
            raise ValueError("Pooled original training coverage differs from partition")
    file = args.pooled / "pooled.npz"
    if (
        file.is_symlink()
        or file.stat().st_mode & 0o077
        or file.stat().st_size != staged["pooled_bytes"]
        or file_digest(file) != staged["pooled_sha256"]
    ):
        raise ValueError("Sealed protected pooled bytes changed")
    train = pool_prefix(args, e178, original_roster(args, e178), features=True)
    membership = load_packet(
        args.membership,
        args.membership_sha256,
        SimpleNamespace(slide_ids=train["slide_ids"], counts=train["counts"]),
    )
    with np.load(file, allow_pickle=False) as arrays:
        if set(arrays.files) != {"mean", "original_counts", "retained_counts", "arms"}:
            raise ValueError("Unexpected feature cache keys")
        means, retained = arrays["mean"], arrays["retained_counts"]
        if (
            not np.array_equal(arrays["arms"], ARMS)
            or not np.array_equal(arrays["original_counts"], train["counts"])
            or not np.array_equal(retained, membership["retained_counts"])
            or means.dtype != np.float32
            or means.shape != (len(ARMS), *train["features"].shape)
            or not np.isfinite(means).all()
            or not np.array_equal(means[0], train["features"])
            or canonical_sha(train["slide_ids"].tolist())
            != staged["canonical_slide_order_sha256"]
        ):
            raise ValueError(
                "Original bitwise means, counts or row order did not reproduce"
            )
    target, baseline, _, _, original_metrics = load_assay_input(args, e178, train)
    with threadpool_limits(limits=2, user_api="blas"):
        scores, folds = grouped_heads(
            means, target, train["folds"], train["families"], plan
        )
        gap = np.abs(scores[0] - baseline)
        if gap.max() > 1e-10:
            raise ValueError("Original E130 training-only raw OOF cannot be replayed")
        for fold in folds:
            held = train["folds"] == fold["fold"]
            fold["original_E130_max_absolute_difference"] = float(gap[held].max())
        scores[0] = baseline
        results = {
            name: paired_metrics(
                target,
                train["families"],
                comparator,
                scores[1],
                bootstrap=lock["fit"]["bootstrap_draws"],
                seed=lock["fit"]["bootstrap_seed"],
            )
            for name, comparator in zip(
                (ARMS[0], *ARMS[2:]), scores[[0, 2, 3, 4]], strict=True
            )
        }
    for metric, record in results[ARMS[0]]["assessment"].items():
        if (
            abs(
                record["baseline"]
                - original_metrics["metrics"]["baseline"][f"val_{metric}"]
            )
            > 1e-14
        ):
            raise ValueError(
                "Original E130 numerically published metrics did not replay"
            )
    with (
        publish_lock(args.output),
        TemporaryDirectory(prefix=".e180-fit-", dir=args.output.parent) as temp,
    ):
        dest = Path(temp) / "ready"
        dest.mkdir(mode=0o700)
        protected = dest / "scores.private.npz"
        np.savez(protected, arm_names=ARMS, scores=scores)
        save_json(
            dest / "aggregate.json",
            {
                "experiment": "E180",
                "assessment_scope": "Original 1428 training rows, family-purged five-fold OOF",
                "analysis_lock_sha256": LOCK_SHA,
                "pool_manifest_sha256": args.pooled_sha256,
                "membership_manifest_sha256": args.membership_sha256,
                "folds": folds,
                "training_tiles_original": int(train["counts"].sum()),
                "training_tiles_each_nonoriginal_arm": int(retained.sum()),
                "original_E130_score_vector_used_for_metrics": True,
                "candidate_minus_comparator_paired_metrics": results,
                "protected_scores_sha256": file_digest(protected),
                "archived_or_test_rows_assessed": 0,
            },
        )
        dest.rename(args.output)
    print(file_digest(args.output / "aggregate.json"))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "e178-lock",
        "partition-lock",
        "membership",
        "pooled",
        "roster",
        "pool",
        "e130",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--pooled-sha256", required=True)
    parser.add_argument("--membership-sha256", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
