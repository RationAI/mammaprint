"""Verify exact training bag tissue fractions, then run one fixed paired OOF ridge."""

import argparse
import os
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import yaml

from scripts.ml.audit_e161_tiger_held_regions import digest, write_json
from scripts.ml.e147_cluster_feature_contract import (
    DEVELOPMENT,
    POLICY_COUNT,
    TRAIN,
    TRAIN_TILES,
    WIDTH,
    canonical_sha,
    sealed,
    training_span,
)
from scripts.ml.record_families import canonical_family
from scripts.preprocessing.acquire_e161_tiger_roi_pairs import load_pinned


LOCK_SHA = "7b27ccb139ffad9866761691cbcc3f402f437e8870931dbeb0ec6e1eb3fc008c"
STRIDE = 112
SIDE = 224
CHUNK = 65536


def original_roster(args, lock):
    p = lock["pins"]
    path = sealed(args.roster, p["authoritative_roster_sha256"])
    metadata = pd.read_csv(
        path,
        usecols=lock["stage"]["roster_projection"],
        dtype=str,
        keep_default_na=False,
    )
    train = metadata.loc[metadata["split"] == "train"].set_index(
        "slide_id", verify_integrity=True
    )
    if len(train) != TRAIN or set(train["fold"]) != {"1", "2", "3", "4", "5"}:
        raise ValueError("Sealed original training membership and five folds changed")
    return train


def pool_prefix(args, lock, train, *, features=False):
    path = sealed(args.pool, lock["pins"]["original_pool_sha256"])
    with ZipFile(path) as archive, np.load(path, allow_pickle=False) as meta:
        ids = training_span(archive, "slide_ids", (DEVELOPMENT,))
        records = training_span(archive, "records", (DEVELOPMENT,))
        split = training_span(archive, "splits", (DEVELOPMENT,))
        policies = meta["policy_ids"].tolist()
        if (
            set(ids) != set(train.index)
            or len(set(ids)) != TRAIN
            or not np.all(split == "train")
            or not np.array_equal(train.loc[ids, "record_num"].to_numpy(), records)
            or len(policies) != POLICY_COUNT
            or policies.count("cm5") != 1
        ):
            raise ValueError(
                "CM5 prefix is not the exact original labeled training roster"
            )
        policy = policies.index("cm5")
        sizes = training_span(
            archive, "counts", (POLICY_COUNT, DEVELOPMENT), policy, np.dtype("int64")
        )
        order = np.argsort(ids, kind="stable")
        ids, records, sizes = ids[order], records[order], sizes[order]
        if (
            int(sizes.sum()) != TRAIN_TILES
            or np.any(sizes <= 0)
            or int(sizes.sum()) != lock["stage"]["original_CM5_training_tiles"]
            or len(ids) != lock["stage"]["training_roster_rows"]
        ):
            raise ValueError("Original 1,428 training bag counts did not reproduce")
        m = {
            "slide_ids": ids,
            "records": records,
            "counts": sizes,
            "folds": train.loc[ids, "fold"].to_numpy().astype(int),
            "families": np.array([canonical_family(row) for row in records]),
        }
        if features:
            from scripts.ml.fit_e147_cluster_conditional_ridge import (
                e130_training_member,
            )

            m["features"] = training_span(
                archive,
                "features",
                (POLICY_COUNT, DEVELOPMENT, WIDTH),
                policy,
                np.dtype("float32"),
            )[order]
            m["indices"] = e130_training_member(
                archive, "indices", (DEVELOPMENT,), np.dtype("float64")
            )[order]
    return m


def raw_training_route(args, lock, roster):
    metadata = pd.read_csv(
        sealed(args.mapping, lock["pins"]["authoritative_mapping_sha256"]),
        usecols=lock["stage"]["mapping_projection"],
        dtype=str,
        keep_default_na=False,
    )
    train = metadata.loc[metadata["split"] == "train"].copy()
    train["slide_id"] = [Path(p).stem for p in train["path"]]
    selected = train.loc[train["slide_id"].isin(roster["slide_ids"])].set_index(
        "slide_id", verify_integrity=True
    )
    if (
        len(selected) != TRAIN
        or len(train) - len(selected) != 1
        or not np.array_equal(
            selected.loc[roster["slide_ids"], "record_num"].to_numpy(),
            roster["records"],
        )
    ):
        raise ValueError(
            "Complete original exact training membership-to-path mapping is unavailable"
        )
    paths = selected.loc[roster["slide_ids"], "path"].tolist()
    raw = args.raw_l2
    pins = lock["pins"]
    if raw.name != pins["original_raw_tiling_run_id"] or len(set(paths)) != TRAIN:
        raise ValueError(
            "Expected the original tiling source and unique selected WSI paths"
        )
    tiles = sealed(raw / "tiles.parquet", pins["original_raw_tiles_parquet_sha256"])
    slides = sealed(raw / "slides.parquet", pins["original_raw_slides_parquet_sha256"])
    config = yaml.safe_load(
        sealed(
            raw / "config-resolved.yaml",
            pins["original_raw_tiling_resolved_config_sha256"],
        ).read_bytes()
    )
    if (
        config["level"],
        config["stride"],
        config["tile_extent"],
        config["tissue_threshold"],
    ) != (2, STRIDE, SIDE, 0.25):
        raise ValueError("Exact raw original L2 center-tissue geometry changed")
    table = ds.dataset(slides, format="parquet").to_table(
        columns=lock["stage"]["raw_geometry_projection"],
        filter=ds.field("path").isin(paths),
        use_threads=False,
    )
    by_path = {row["path"]: row for row in table.to_pylist()}
    if (
        table.num_rows != TRAIN
        or set(by_path) != set(paths)
        or any(row.null_count for row in table.columns)
    ):
        raise ValueError("Missing or repeated historical training source geometry")
    raw_ids = [by_path[p]["id"] for p in paths]
    sizes = np.array([[by_path[p][f"extent_{a}"] for a in ("x", "y")] for p in paths])
    mpp = np.array([[by_path[p][f"mpp_{a}"] for a in ("x", "y")] for p in paths])
    geometry = [
        [
            by_path[p][col]
            for col in (
                "level",
                "tile_extent_x",
                "tile_extent_y",
                "stride_x",
                "stride_y",
            )
        ]
        for p in paths
    ]
    if (
        len(set(raw_ids)) != TRAIN
        or np.any(sizes <= 0)
        or not np.isfinite(mpp).all()
        or np.any(mpp <= 0)
        or not np.all(np.asarray(geometry) == [2, SIDE, SIDE, STRIDE, STRIDE])
    ):
        raise ValueError("Original unique native L2 raw slide identity differs")
    fmt = np.array([Path(p).suffix.lower() for p in paths])
    return tiles, raw_ids, sizes, fmt


def exact_tile_scan(
    path, raw_ids, extents, expected, lock, *, observe_bag=None, observe_batch=None
):
    membership = pa.array(raw_ids)
    scan = ds.dataset(path, format="parquet").scanner(
        columns=lock["stage"]["raw_tiles_projection"],
        filter=ds.field("slide_id").isin(raw_ids),
        use_threads=False,
        batch_size=CHUNK,
        batch_readahead=1,
        fragment_readahead=1,
    )
    starts = np.concatenate(([0], np.cumsum(expected, dtype=np.int64)))
    keys = np.empty(int(starts[-1]), dtype=np.uint64)
    low_rows = np.empty(len(keys), dtype=bool) if observe_bag is not None else None
    counts = np.zeros_like(expected)
    low = np.zeros_like(expected)
    ties = np.zeros_like(expected)
    phase = np.full((TRAIN, 2), -1, dtype=np.int16)
    overhang = 0
    batches = 0
    for batch in scan.to_batches():
        if not batch.num_rows:
            continue
        batches += 1
        mapped = pc.index_in(batch["slide_id"], value_set=membership)
        if mapped.null_count or any(col.null_count for col in batch.columns):
            raise ValueError(
                "The materialized raw batch contains out-of-roster or null values"
            )
        ordinals = mapped.to_numpy()
        x, y, score = (batch[name].to_numpy() for name in ("x", "y", "tissue_overlap"))
        if (
            x.dtype.kind not in "ui"
            or y.dtype.kind not in "ui"
            or score.dtype != np.float64
            or np.any(x < 0)
            or np.any(y < 0)
            or np.any(np.maximum(x, y) > np.iinfo(np.uint32).max)
            or np.any(x >= extents[ordinals, 0])
            or np.any(y >= extents[ordinals, 1])
            or not np.isfinite(score).all()
            or np.any((score <= 0.25) | (score > 1))
        ):
            raise ValueError(
                "Original raw training gate, tile key domain or native origin changed"
            )
        if observe_batch is not None:
            observe_batch(ordinals, x, y, score)
        overhang += int(
            np.count_nonzero(
                (x + SIDE > extents[ordinals, 0]) | (y + SIDE > extents[ordinals, 1])
            )
        )
        visits = np.argsort(ordinals, kind="stable")
        by_slide = np.split(visits, np.flatnonzero(np.diff(ordinals[visits])) + 1)
        for rows in by_slide:
            i = ordinals[rows[0]]
            first = (x[rows[0]] % STRIDE, y[rows[0]] % STRIDE)
            if phase[i, 0] == -1:
                phase[i] = first
            if np.any(x[rows] % STRIDE != phase[i, 0]) or np.any(
                y[rows] % STRIDE != phase[i, 1]
            ):
                raise ValueError(
                    "Stored original raw training tile keys lose locked lattice phase"
                )
            a, b = starts[i] + counts[i], starts[i] + counts[i] + len(rows)
            if b > starts[i + 1]:
                raise ValueError(
                    "Raw tiling exceeds a frozen per-bag original row count"
                )
            keys[a:b] = (x[rows].astype(np.uint64) << np.uint64(32)) | y[rows].astype(
                np.uint64
            )
            counts[i] += len(rows)
            selected = score[rows] <= 0.50
            hits = int(np.count_nonzero(selected))
            if hits != len(rows) - int(np.count_nonzero(score[rows] > 0.50)):
                raise ValueError(
                    "Independent strict cutoff complement arithmetic differs"
                )
            low[i] += hits
            ties[i] += np.count_nonzero(score[rows] == 0.50)
            if low_rows is not None:
                low_rows[a:b] = selected
    if not np.array_equal(counts, expected):
        raise ValueError("Original exact training count missing for at least one bag")
    for row, (a, b) in enumerate(pairwise(starts)):
        if observe_bag is None:
            if np.unique(keys[a:b]).size != b - a:
                raise ValueError("Duplicate raw training tile key in original full bag")
            continue
        order = np.argsort(keys[a:b])
        sorted_keys = keys[a:b][order]
        if np.any(sorted_keys[:-1] == sorted_keys[1:]):
            raise ValueError("Duplicate raw training tile key in original full bag")
        observe_bag(row, sorted_keys, low_rows[a:b][order])
    return counts, low, ties, overhang, batches


def stage(args, lock):
    roster = pool_prefix(args, lock, original_roster(args, lock))
    tiles, raw_ids, extents, fmt = raw_training_route(args, lock, roster)
    counts, low, ties, overhang, batches = exact_tile_scan(
        tiles, raw_ids, extents, roster["counts"], lock
    )
    if args.output.exists() or args.output.parent.stat().st_mode & 0o077:
        raise ValueError("Require a new destination under owner-only scratch")
    with TemporaryDirectory(prefix=".e178-fractions-", dir=args.output.parent) as temp:
        dest = Path(temp) / "stage"
        dest.mkdir()
        data = dest / "scalar.private.npz"
        np.savez(
            data,
            slide_ids=roster["slide_ids"],
            counts=counts,
            low_counts=low,
            ties=ties,
            formats=fmt,
        )
        receipt = {
            "schema_version": 1,
            "lock_sha256": LOCK_SHA,
            "scalar_sha256": digest(data),
            "canonical_training_slide_order_sha256": canonical_sha(
                roster["slide_ids"].tolist()
            ),
            "training_slides": len(counts),
            "original_training_tiles": int(counts.sum()),
            "low_overlap_tiles": int(low.sum()),
            "exact_half_overlap_tiles": int(ties.sum()),
            "source_footprint_overhangs_kept": overhang,
            "stream_batches": batches,
            "all_original_per_slide_counts_and_unique_coordinates_match": True,
            "raw_tiling_materialized_tile_columns": lock["stage"][
                "raw_tiles_projection"
            ],
        }
        write_json(dest / "manifest.json", receipt)
        dest.rename(args.output)
    print(digest(args.output / "manifest.json"))


def load_assay_input(args, lock, train):
    from scripts.ml.fit_e147_cluster_conditional_ridge import e130_training_member

    p = lock["pins"]
    receipt = load_pinned(
        args.e130 / "aggregate.json", p["original_E130_report_sha256"]
    )
    if (
        receipt["private_scores_sha256"]
        != p["original_E130_private_score_source_sha256"]
        or receipt["development_roster_sha256"] != p["authoritative_roster_sha256"]
        or receipt["embedding_cache_sha256"] != p["original_pool_sha256"]
        or receipt["embedding_ridge_alpha"] != 100
    ):
        raise ValueError("Archived E130 training-only raw baseline provenance differs")
    with ZipFile(
        sealed(
            args.e130 / "scores.private.npz",
            p["original_E130_private_score_source_sha256"],
        )
    ) as array:
        target = e130_training_member(
            array, "labels", (DEVELOPMENT,), np.dtype("float64")
        )
        raw = e130_training_member(
            array, "scores", (DEVELOPMENT, 3), np.dtype("float64")
        )[:, 0]
        for key in ("folds", "families"):
            if not np.array_equal(
                e130_training_member(array, key, (DEVELOPMENT,)), train[key]
            ):
                raise ValueError(
                    "Original E130 training reference order or family differs"
                )
        years = e130_training_member(array, "years", (DEVELOPMENT,))
        formats = e130_training_member(array, "formats", (DEVELOPMENT,))
    if (
        not np.isfinite(target).all()
        or not np.isfinite(raw).all()
        or not np.array_equal(target, train["indices"])
        or np.unique(target >= 0).size != 2
        or not np.isfinite(train["features"]).all()
    ):
        raise ValueError("Original sealed training-only target or score differs")
    return target, raw, years, formats, receipt["results"]["train_oof"]["all"]


def heads(x, y, scalar, gram, fit):
    from scripts.ml.run_l2_cm5_assay_weighting import ALPHA, fit_weighted

    if ALPHA != 100:
        raise ValueError("Original raw alpha-100 recipe changed")
    avg = scalar[fit].mean()
    sd = scalar[fit].std(ddof=0)
    if not sd > 0 or not np.isfinite(sd):
        raise ValueError("No valid training-only scalar variance")
    z = (scalar[fit] - avg) / sd
    core = x[fit]
    add = np.column_stack((core, z))
    k = gram[np.ix_(fit, fit)]
    weights = np.ones(len(fit))
    wb, bb = fit_weighted(core, k, y[fit], weights)
    wc, bc = fit_weighted(add, k + np.outer(z, z), y[fit], weights)
    return wb, bb, wc, bc, float(avg), float(sd)


def primal(x, y):
    from scipy.linalg import cho_factor, cho_solve

    mx = x.mean(axis=0)
    my = y.mean()
    xc = x - mx
    normal = xc.T @ xc
    normal.flat[:: len(mx) + 1] += 100.0
    w = cho_solve(
        cho_factor(normal, lower=True, overwrite_a=True, check_finite=False),
        xc.T @ (y - my),
        check_finite=False,
    )
    return w, float(my - mx @ w)


def paired_metrics(y, f, old, new, *, bootstrap=0, seed=0):
    from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
    from scripts.ml.run_e130_l2_nuisance_ridge import directional_signs
    from scripts.ml.run_l1_or_validation import validation_bootstrap
    from scripts.ml.run_l2_cm5_assay_year import group_metrics

    metrics = {}
    positive = y >= 0
    old_m, new_m = group_metrics(y, old), group_metrics(y, new)
    for metric in ("auroc", "index_mae", "balanced_accuracy"):
        a = old_m[f"val_{metric}"]
        b = new_m[f"val_{metric}"]
        metrics[metric] = {
            "baseline": a,
            "candidate": b,
            "delta": b - a if a is not None and b is not None else None,
        }
    for pred, expected in ((old, old_m), (new, new_m)):
        if np.unique(positive).size == 2:
            diff = pred[positive, None] - pred[None, ~positive]
            independently_ranked = (
                np.count_nonzero(diff > 0) + 0.5 * np.count_nonzero(diff == 0)
            ) / diff.size
            if abs(independently_ranked - expected["val_auroc"]) > 1e-14:
                raise ValueError("Independent positive-negative ranking disagrees")
        if abs(abs(pred - y).sum() / len(y) - expected["val_index_mae"]) > 1e-14:
            raise ValueError("Independent absolute index error disagrees")
    if bootstrap:
        draws = stratified_record_draws(positive, f, bootstrap, seed)
        weights = np.array([np.bincount(draw, minlength=len(y)) for draw in draws])
        a, b = [validation_bootstrap(y, pred, weights, draws) for pred in (old, new)]
        for metric in metrics:
            metrics[metric]["paired_family_95_percent_interval"] = np.quantile(
                b[metric] - a[metric], [0.025, 0.975]
            ).tolist()
    old_good, new_good = (pred >= 0 for pred in (old, new))
    signs = directional_signs(y, old, new)
    for name, mask in (("positive", positive), ("negative", ~positive)):
        m0, m1 = old_good != positive, new_good != positive
        signs[name] = {
            "slides": int(mask.sum()),
            "baseline_misses": int((mask & m0).sum()),
            "candidate_misses": int((mask & m1).sum()),
            "corrected": int((mask & m0 & ~m1).sum()),
            "introduced": int((mask & ~m0 & m1).sum()),
        }
    return {
        "slides": len(y),
        "families": len(set(f)),
        "assessment": metrics,
        "signs": signs,
    }


def fit(args, lock):
    from threadpoolctl import threadpool_limits

    p = lock["pins"]
    train = pool_prefix(args, lock, original_roster(args, lock), features=True)
    provenance = load_pinned(args.stage / "manifest.json", args.stage_sha256)
    partitions = load_pinned(
        args.partition, p["original_E147_normalized_family_partition_sha256"]
    )
    expected_order = canonical_sha(train["slide_ids"].tolist())
    if (
        provenance["lock_sha256"] != LOCK_SHA
        or provenance["canonical_training_slide_order_sha256"] != expected_order
        or partitions["canonical_slide_order_sha256"] != expected_order
        or partitions["scope"] != "train_only"
        or partitions["tiles"] != TRAIN_TILES
        or partitions["n_train"] != TRAIN
    ):
        raise ValueError("Staged training-only fractions and partition locks differ")
    stage_ = sealed(args.stage / "scalar.private.npz", provenance["scalar_sha256"])
    with np.load(stage_, allow_pickle=False) as data:
        if not np.array_equal(
            data["slide_ids"], train["slide_ids"]
        ) or not np.array_equal(data["counts"], train["counts"]):
            raise ValueError("Original per-slide counts or exact staged order changed")
        low = data["low_counts"]
        ties = data["ties"]
        format_ = data["formats"]
    if (
        low.dtype != np.int64
        or ties.dtype != np.int64
        or np.any(low < 0)
        or np.any(low > train["counts"])
        or np.any(ties > low)
        or np.any(ties < 0)
        or low.sum() != provenance["low_overlap_tiles"]
        or ties.sum() != provenance["exact_half_overlap_tiles"]
        or not provenance["all_original_per_slide_counts_and_unique_coordinates_match"]
    ):
        raise ValueError("Failed exact staged count arithmetic")
    y, e130, years, formats, baseline_receipt = load_assay_input(args, lock, train)
    if (
        not np.array_equal(formats, format_)
        or len(set(train["families"])) != lock["fit"]["expected_training_families"]
    ):
        raise ValueError("Training-only format or normalized family coverage changed")
    scalar = low / train["counts"]
    x = train["features"].astype(np.float64)
    family, fold = train["families"], train["folds"]
    baseline, candidate = [np.full(TRAIN, np.nan) for _ in range(2)]
    assess_count = np.zeros(TRAIN, dtype=np.int16)
    receipts = []
    with threadpool_limits(limits=2, user_api="blas"):
        gram = x @ x.T
        for f, purges in zip(
            lock["fit"]["folds"],
            lock["fit"]["held_normalized_family_fit_purges"],
            strict=True,
        ):
            held = np.flatnonzero(fold == f)
            outer = np.flatnonzero(fold != f)
            keep = outer[~np.isin(family[outer], family[held])]
            proof = partitions["dictionaries"][f"o{f}"]
            if (
                len(outer) - len(keep) != purges
                or len(keep) != proof["fit_rows"]
                or set(family[held]) & set(family[keep])
                or canonical_sha(keep.tolist()) != proof["fit_row_ordinals_sha256"]
                or canonical_sha(sorted(set(family[keep])))
                != proof["allowed_families_sha256"]
                or np.unique(y[keep] >= 0).size != 2
                or not len(held)
            ):
                raise ValueError(
                    "Original normalized family-purged partition does not reproduce"
                )
            wb, bb, wc, bc, mu, sigma = heads(x, y, scalar, gram, keep)
            baseline[held] = x[held] @ wb + bb
            assess_x = np.column_stack((x[held], (scalar[held] - mu) / sigma))
            fit_x = np.column_stack((x[keep], (scalar[keep] - mu) / sigma))
            candidate[held] = assess_x @ wc + bc
            a, b = primal(fit_x, y[keep])
            independent = np.abs(assess_x @ a + b - candidate[held]).max().item()
            x2, y2, scalar2, g2 = x.copy(), y.copy(), scalar.copy(), gram.copy()
            x2[held], y2[held], scalar2[held] = (
                -2 * x[held],
                y[held] + 9,
                1 - scalar[held],
            )
            g2[held, :] += 23
            g2[:, held] += 37
            unchanged = heads(x2, y2, scalar2, g2, keep)
            if independent > 1e-10 or not all(
                np.array_equal(before, after)
                for before, after in zip(
                    (wb, bb, wc, bc, mu, sigma), unchanged, strict=True
                )
            ):
                raise ValueError(
                    "Independent primal parity or held perturbation fit check failed"
                )
            max_gap = np.abs(baseline[held] - e130[held]).max().item()
            if max_gap > 1e-10:
                raise ValueError(
                    "Cannot reproduce sealed E130 training-only raw prediction parity"
                )
            assess_count[held] += 1
            receipts.append(
                {
                    "fold": f,
                    "fit_rows": len(keep),
                    "held_rows": len(held),
                    "purged_fit_rows": purges,
                    "family_overlap": 0,
                    "max_baseline_rowwise_E130_error": max_gap,
                    "candidate_dual_vs_independent_primal_max_prediction_error": independent,
                    "training_only_scalar_mean": mu,
                    "training_only_scalar_population_sd": sigma,
                    "standardized_scalar_coefficient": float(wc[-1]),
                    "complete_held_input_perturbation_preserves_heads": True,
                }
            )
            print(
                f"Fold {f} verified: {len(keep)} fit, {len(held)} out-of-fold, E130 parity {max_gap:.3g}.",
                flush=True,
            )
        if not np.all(assess_count == 1) or not np.isfinite(candidate).all():
            raise ValueError(
                "Each exact original training row needs one valid OOF prediction"
            )
        method = lock["readout"]
        summary = paired_metrics(
            y,
            family,
            e130,
            candidate,
            bootstrap=method["paired_family_bootstrap_draws"],
            seed=method["bootstrap_seed"],
        )
        for metric, row in summary["assessment"].items():
            if (
                abs(
                    row["baseline"]
                    - baseline_receipt["metrics"]["baseline"][f"val_{metric}"]
                )
                > 1e-14
            ):
                raise ValueError(
                    "Sealed E130 original OOF metric failed exact numerical parity"
                )
        subgroups = {}
        selected = years == 2025
        for name, mask in (
            ("2025_all", selected),
            ("2025_MRXS", selected & (formats == ".mrxs")),
            ("2025_TIFF", selected & (formats == ".tiff")),
        ):
            if np.any(mask):
                subgroups[name] = paired_metrics(
                    y[mask], family[mask], e130[mask], candidate[mask]
                )
    if args.output.exists() or args.output.parent.stat().st_mode & 0o077:
        raise ValueError("Expected new destination in owner-only scratch")
    with TemporaryDirectory(prefix=".e178-oof-", dir=args.output.parent) as temp:
        dest = Path(temp) / "fit"
        dest.mkdir()
        data = dest / "scores.private.npz"
        np.savez(data, slide_ids=train["slide_ids"], E130_raw=e130, candidate=candidate)
        receipt = {
            "experiment": "E178",
            "analysis_lock_sha256": LOCK_SHA,
            "score_blind_stage_manifest_sha256": args.stage_sha256,
            "original_E130_training_baseline_scores_used_bitwise_for_metrics": True,
            "assessment_scope": lock["scope"],
            "training_only_fit_receipts": receipts,
            "paired_training_OOF": summary,
            "conditional_2025_descriptive": subgroups,
            "verified_training_only_coverage": provenance,
            "scalar_fraction_min_p10_median_p90_max": np.quantile(
                scalar, [0, 0.1, 0.5, 0.9, 1]
            ).tolist(),
            "private_original_ordered_OOF_scores_sha256": digest(data),
            "held_archive_or_test_feature_or_outcome_rows_decoded": 0,
        }
        write_json(dest / "aggregate.json", receipt)
        dest.rename(args.output)
    print(digest(args.output / "aggregate.json"))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    ops = parser.add_subparsers(dest="op", required=True)
    for operation, extra in (
        ("stage", ("mapping", "raw-l2")),
        ("fit", ("stage", "e130", "partition")),
    ):
        one = ops.add_parser(operation)
        for name in ("lock", "pool", "roster", "output", *extra):
            one.add_argument(f"--{name}", type=Path, required=True)
        if operation == "fit":
            one.add_argument("--stage-sha256", required=True)
    args = parser.parse_args()
    lock = load_pinned(args.lock, LOCK_SHA)
    if args.op == "stage":
        stage(args, lock)
    else:
        fit(args, lock)


if __name__ == "__main__":
    main()
