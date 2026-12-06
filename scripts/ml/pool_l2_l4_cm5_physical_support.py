"""Pool cross-level physical support and matched shuffles on training L4 CM5 tiles."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from preprocessing.slide_statistics import (
    _local_dir,
    _matrix,
    _staged_file,
    digest,
    file_digest,
    write_json,
)
from scripts.ml import l2_l4_cm5_footprint as footprint
from scripts.ml.pool_l4_cm5_count_match import (
    COMMON_SOURCE,
    EXTENT,
    GEOMETRY,
    MEAN_TOL,
    SEEDS,
    STRIDE,
    cm5_rows,
    locked,
    raw_geometry,
    training_ids,
)
from scripts.ml.pool_magnification_masks import Archive, coordinates


STRENGTH = 0.75
POLICIES = (
    "cm5",
    "common",
    "complement",
    *(
        f"{orientation}_shuffle_{seed}"
        for seed in SEEDS
        for orientation in ("common", "complement")
    ),
)
NATIVE_ATOL = 1e-10


def l2_raw_geometry(config, slides, scratch):
    uri = config["uri"]
    directory = _local_dir(uri)
    with _staged_file(uri, directory, "slides.parquet", None, scratch) as source:
        if file_digest(source) != config["sha256"]["slides.parquet"]:
            raise ValueError("Pinned L2 CM5 slide geometry digest mismatch")
        source_bytes = source.stat().st_size
        meta = pd.read_parquet(source, columns=["id", *GEOMETRY])
    meta["slide"] = meta["path"].map(lambda p: Path(p).stem)
    meta = meta.loc[meta["slide"].isin(slides)].set_index("slide").sort_index()
    if (
        meta.index.tolist() != slides
        or meta["id"].duplicated().any()
        or meta.isna().any().any()
        or any(
            not meta[key].eq(value).all()
            for key, value in {
                "level": 2,
                "stride_x": STRIDE,
                "stride_y": STRIDE,
                "tile_extent_x": EXTENT,
                "tile_extent_y": EXTENT,
            }.items()
        )
    ):
        raise ValueError("Raw L2 CM5 geometry lacks one exact record per train slide")
    metric = meta[["extent_x", "extent_y", "mpp_x", "mpp_y", "downsample"]].to_numpy(
        dtype=float
    )
    if not np.isfinite(metric).all() or (metric <= 0).any():
        raise ValueError("Invalid L2 native dimensions or pixel spacing")
    with _staged_file(uri, directory, "tiles.parquet", None, scratch) as source:
        if file_digest(source) != config["sha256"]["tiles.parquet"]:
            raise ValueError("Pinned L2 CM5 tile geometry digest mismatch")
        source_bytes += source.stat().st_size
        tiles = pd.read_parquet(
            source,
            columns=["slide_id", "x", "y"],
            filters=[("slide_id", "in", meta["id"].tolist())],
        )
    if tiles.isna().any().any() or any(
        not pd.api.types.is_integer_dtype(tiles[axis]) for axis in ("x", "y")
    ):
        raise ValueError("Raw L2 CM5 requires non-null integer coordinates")
    by_id = {
        index: group[["x", "y"]].to_numpy(dtype=np.int64)
        for index, group in tiles.groupby("slide_id", sort=False)
    }
    if set(by_id) != set(meta["id"]):
        raise ValueError("Raw L2 CM5 tile rows lack exact training coverage")
    result = {}
    for slide, index in meta["id"].items():
        xy = by_id[index]
        order = np.lexsort((xy[:, 1], xy[:, 0]))
        xy = xy[order]
        if (
            len(xy) == 0
            or (xy < 0).any()
            or ((xy - xy[0]) % STRIDE).any()
            or np.any(np.all(xy[1:] == xy[:-1], axis=1))
        ):
            raise ValueError("Raw L2 CM5 has duplicate or off-grid coordinates")
        result[slide] = xy
    return meta[GEOMETRY], result, source_bytes


def ratios(fine, coarse):
    """Stitch two native grids that represent the same level-zero source image."""
    fine_path = fine["path"].str.removeprefix("/mnt/")
    coarse_path = coarse["path"].str.removeprefix("/mnt/")
    if not fine_path.equals(coarse_path):
        raise ValueError("L2 and L4 raw coordinates alias different native slide paths")
    if not fine["level"].eq(2).all() or not coarse["level"].eq(4).all():
        raise ValueError("Expected exact L2 and L4 native geometry")
    axes = ["mpp_x", "mpp_y"]
    native = coarse[axes].to_numpy(dtype=float) / fine[axes].to_numpy(dtype=float)
    scale = coarse["downsample"].to_numpy(dtype=float) / fine["downsample"].to_numpy(
        dtype=float
    )
    disagreement = np.max(np.abs(native - scale[:, None]))
    if (
        not np.isfinite(native).all()
        or not np.isfinite(scale).all()
        or (scale <= 1).any()
        or disagreement > NATIVE_ATOL
    ):
        raise ValueError("Native per-axis spacing and level-downsample ratio disagree")
    return np.repeat(scale[:, None], 2, axis=1), float(disagreement)


def l2_counts(spec, slides):
    with np.load(locked(spec), allow_pickle=False) as archive:
        ids = archive["slide_ids"].astype(str)
        splits = archive["splits"].astype(str)
        policies = archive["policy_ids"].astype(str).tolist()
        row = dict(zip(ids, range(len(ids)), strict=True))
        if (
            len(row) != len(ids)
            or set(ids[splits == "train"]) != set(slides)
            or policies.count("cm5") != 1
        ):
            raise ValueError("Original L2 CM5 pool does not match the frozen roster")
        count = archive["counts"][policies.index("cm5"), [row[s] for s in slides]]
    if (
        count.shape != (len(slides),)
        or count.dtype.kind not in "iu"
        or (count <= 0).any()
    ):
        raise ValueError("Invalid cached L2 CM5 counts")
    return count


def l4_reference(config, slides):
    specs = config["l4_reference_pool"]
    receipt = json.loads(locked(specs["manifest"]).read_bytes())
    if not (
        receipt["level"] == 4
        and receipt["stride_px"] == STRIDE
        and receipt["tile_extent_px"] == EXTENT
        and receipt["embedding_width"] == config["embedding_width"]
        and receipt["scope"] == "training_only_label_free_pooling"
        and receipt["config_sha256"] == config["l4_upstream_config_sha256"]
        and receipt["reference_roster_sha256"] == config["reference_roster"]["sha256"]
        and receipt["pooled_sha256"] == specs["pooled"]["sha256"]
        and receipt["geometry_sha256"]
        == {k: config["geometry"][f"l4_{k}"]["sha256"] for k in ("tissue", "cm5")}
        and receipt["embedding_inventory_sha256"]
        == config["embedding_train"]["inventory_sha256"]
        and receipt["native_geometry_equal"]
        and receipt["stored_tissue_coordinates_reconciled"]
        and receipt["all_original_counts_reproduced"]
        and receipt["cm5_reference_comparison"]["mode"] == COMMON_SOURCE
        and receipt["training_slides"] == len(slides)
        and receipt["excluded_slides"] == 0
    ):
        raise ValueError("Prior same-source L4 pool receipt disagrees with E44 lock")
    with np.load(locked(specs["pooled"]), allow_pickle=False) as archive:
        ids = archive["slide_ids"].astype(str).tolist()
        policies = archive["policy_ids"].astype(str).tolist()
        if ids != slides or any(policies.count(p) != 1 for p in ("tissue", "cm5")):
            raise ValueError("Same-source L4 pool has an unexpected policy or roster")
        arms = [policies.index(p) for p in ("tissue", "cm5")]
        mean = archive["features"][arms]
        count = archive["counts"][arms]
    if (
        mean.shape != (2, len(slides), config["embedding_width"])
        or mean.dtype != np.float32
        or not np.isfinite(mean).all()
        or count.shape != (2, len(slides))
        or count.dtype.kind not in "iu"
        or (count <= 0).any()
        or (count[1] > count[0]).any()
    ):
        raise ValueError("Invalid same-source L4 means or counts")
    return mean, count


def shuffled_centered_weights(slide, support):
    """Give each sign the same shuffle, preserving all within-slide support values."""
    if (
        support.ndim != 1
        or len(support) == 0
        or not np.isfinite(support).all()
        or (support < 0).any()
        or (support > 1).any()
    ):
        raise ValueError("Invalid L4 CM5 footprint fractions")
    centered = support - support.mean()
    shuffled = [centered]
    for seed in SEEDS:
        token = hashlib.sha256(f"{seed}:{slide}".encode()).digest()[:16]
        rng = np.random.default_rng(int.from_bytes(token, "big"))
        shuffled.append(centered[rng.permutation(len(support))])
    offsets = STRENGTH * np.stack(shuffled)
    if (
        not np.array_equal(
            np.sort(offsets, axis=1),
            np.broadcast_to(np.sort(offsets[0]), offsets.shape),
        )
        or (np.abs(offsets) >= 1).any()
        or np.max(np.abs(offsets.mean(axis=1))) > 1e-14
    ):
        raise ValueError("Invalid weight support, normalization or shuffle multiset")
    return offsets


def weighted_summaries(slide, xy, vectors, tissue, cm5_index, fine, ratio):
    """Reconstruct unweighted means and exact complementary CM5 contrast pairs."""
    order = np.lexsort((xy[:, 1], xy[:, 0]))
    if not np.array_equal(xy[order], tissue):
        raise ValueError("Stored tissue coordinates differ from the original scan")
    ordered = vectors[order]
    cm5 = ordered[cm5_index].astype(np.float64)
    support = footprint.covered_fraction(
        fine,
        tissue[cm5_index],
        ratio,
        stride=STRIDE,
        fine_extent=EXTENT,
        coarse_extent=EXTENT,
    )
    offsets = shuffled_centered_weights(slide, support)

    mean = cm5.mean(axis=0)
    # Each opposing weighting pair is centered on the unweighted CM5 mean and
    # sums to N in exact arithmetic. Compute its one contrast once in float64.
    contrast = offsets @ (cm5 - mean) / len(cm5)
    symmetric = np.vstack((mean, np.empty((len(POLICIES) - 1, len(mean)))))
    symmetric[1::2] = mean + contrast
    symmetric[2::2] = mean - contrast
    scale = float(np.max(np.abs(symmetric)))
    if not np.isfinite(symmetric).all() or np.max(
        np.abs((symmetric[1::2] + symmetric[2::2]) * 0.5 - mean)
    ) > 1e-13 * max(1.0, scale):
        raise ValueError("Invalid feature values or unbalanced opposing contrasts")
    features = symmetric.astype(np.float32)
    symmetry_error = float(
        np.max(
            np.abs(
                (features[1::2].astype(float) + features[2::2].astype(float)) * 0.5
                - features[0]
            )
        )
    )
    tissue_mean = ordered.mean(axis=0, dtype=np.float64).astype(np.float32)
    near_zero = int(np.count_nonzero(support <= 0.05))
    near_one = int(np.count_nonzero(support >= 0.95))
    support_qa = (
        near_zero,
        len(cm5) - near_zero - near_one,
        near_one,
        float(support.mean()),
        float(np.ptp(support)),
        float(np.percentile(support, 90) - np.percentile(support, 10)),
    )
    return features, tissue_mean, support_qa, symmetry_error


def pool_one(archive, tissue, indices, fine, transforms, scratch, width, item):
    ordinal, slide = item
    try:
        table = archive.table(slide, scratch, ["x", "y", "embedding"])
        xy = coordinates(table, STRIDE, "archived L4 tissue bag")
        vectors = _matrix(table["embedding"].combine_chunks(), width)
        return weighted_summaries(
            slide,
            xy,
            vectors,
            tissue[slide],
            indices[slide],
            fine[slide],
            transforms[ordinal],
        )
    except Exception as exc:
        raise RuntimeError(
            f"Training bag {ordinal + 1} could not be reconciled or pooled "
            f"({type(exc).__name__})"
        ) from None


def geometry(config, slides, fine_count, coarse_counts, scratch):
    specs = config["geometry"]
    fine_meta, fine, fine_bytes = l2_raw_geometry(specs["l2_cm5"], slides, scratch)
    coarse_meta, tissue, tissue_bytes = raw_geometry(
        specs["l4_tissue"], slides, scratch
    )
    cm5_meta, cm5, cm5_bytes = raw_geometry(specs["l4_cm5"], slides, scratch)
    if not coarse_meta.equals(cm5_meta):
        raise ValueError("L4 tissue and CM5 native geometry disagree")
    transform, maximum_disagreement = ratios(fine_meta, coarse_meta)
    counts = np.asarray(
        [[len(variant[s]) for s in slides] for variant in (fine, tissue, cm5)]
    )
    expected = config["expected"]
    if (
        counts.sum(axis=1).tolist()
        != [expected[p] for p in ("l2_cm5_tiles", "l4_tissue_tiles", "l4_cm5_tiles")]
        or not np.array_equal(counts[0], fine_count)
        or not np.array_equal(counts[1:], coarse_counts)
    ):
        raise ValueError("Raw L2/L4 counts differ from the original training pools")
    indices = {slide: cm5_rows(tissue[slide], cm5[slide]) for slide in slides}
    receipt = {
        "maximum_spacing_vs_downsample_ratio_difference": maximum_disagreement,
        "downsample_ratio_minimum": float(transform.min()),
        "downsample_ratio_maximum": float(transform.max()),
        "raw_geometry_bytes": fine_bytes + tissue_bytes + cm5_bytes,
        "raw_tile_counts": dict(
            zip(
                ("l2_cm5", "l4_tissue", "l4_cm5"),
                map(int, counts.sum(axis=1)),
                strict=True,
            )
        ),
    }
    return fine, tissue, indices, transform, receipt


def run(config_path, scratch, workers):
    config = json.loads(config_path.read_bytes())
    output = Path(config["output_root"])
    if output.exists():
        raise FileExistsError(output)
    if (
        tuple(config["random_seeds"]) != SEEDS
        or config["support_strength"] != STRENGTH
        or not 1 <= workers <= 4
    ):
        raise ValueError("Use the locked seeds/strength and one to four workers")
    if file_digest(Path(footprint.__file__)) != config["footprint_worker_sha256"]:
        raise ValueError(
            "Native footprint implementation differs from the E43 cross-check"
        )

    slides = training_ids(
        config["reference_roster"], config["expected"]["train_slides"]
    )
    fine_count = l2_counts(config["l2_reference_pool"], slides)
    means_ref, coarse_counts = l4_reference(config, slides)
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    fine, tissue, indices, transform, geometry_qa = geometry(
        config, slides, fine_count, coarse_counts, scratch
    )

    source = config["embedding_train"]
    archive = Archive.open(source["artifact_uri"])
    if (
        digest(archive.files) != source["inventory_sha256"]
        or len(archive.files) != source["files"]
        or sum(r["bytes"] for r in archive.files.values()) != source["bytes"]
        or set(slides) - archive.files.keys()
    ):
        raise ValueError("Live train tissue archive inventory mismatch")
    width = config["embedding_width"]
    worker = partial(
        pool_one, archive, tissue, indices, fine, transform, scratch, width
    )
    features = np.empty((len(POLICIES), len(slides), width), dtype=np.float32)
    counts = (
        np.broadcast_to(coarse_counts[1], features.shape[:2]).copy().astype(np.int64)
    )
    max_diff = np.zeros(2)
    max_symmetry = 0.0
    support_rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (mean, tissue_mean, support, symmetry) in enumerate(
            pool.map(worker, enumerate(slides))
        ):
            if sum(support[:3]) != counts[0, i] or not np.isfinite(mean).all():
                raise ValueError(
                    f"Training bag {i + 1} has invalid support or features"
                )
            delta = np.max(
                np.abs(
                    np.stack((tissue_mean, mean[0])).astype(float) - means_ref[:, i]
                ),
                axis=1,
            )
            if (delta > MEAN_TOL).any():
                raise ValueError(
                    f"Training bag {i + 1} failed same-source mean parity "
                    f"(tissue {delta[0]:.3g}, CM5 {delta[1]:.3g})"
                )
            max_diff = np.maximum(max_diff, delta)
            max_symmetry = max(max_symmetry, symmetry)
            support_rows.append(support)
            features[:, i] = mean
            if (i + 1) % 100 == 0 or i + 1 == len(slides):
                print(
                    f"E44: reconciled and pooled {i + 1}/{len(slides)} train bags",
                    flush=True,
                )

    support = np.array(support_rows)
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=".e44-cross-level-support-", dir=output.parent
    ) as temp:
        stage = Path(temp) / "export"
        stage.mkdir(mode=0o700)
        pooled = stage / "pooled.npz"
        np.savez(
            pooled,
            slide_ids=slides,
            policy_ids=POLICIES,
            features=features,
            counts=counts,
        )
        write_json(
            stage / "manifest.json",
            {
                "schema_version": 1,
                "scope": "training_only_label_free_pooling",
                "config_sha256": file_digest(config_path),
                "worker_sha256": file_digest(Path(__file__)),
                "footprint_worker_sha256": config["footprint_worker_sha256"],
                "geometry_crosscheck_sha256": config["geometry_crosscheck_sha256"],
                "l2_coordinate_acquisition_sha256": config[
                    "l2_coordinate_acquisition_sha256"
                ],
                "reference_roster_sha256": config["reference_roster"]["sha256"],
                "l2_reference_pool_sha256": config["l2_reference_pool"]["sha256"],
                "l4_reference_sha256": {
                    k: v["sha256"] for k, v in config["l4_reference_pool"].items()
                },
                "geometry_sha256": {
                    k: v["sha256"] for k, v in config["geometry"].items()
                },
                "embedding_inventory_sha256": source["inventory_sha256"],
                "embedding_width": width,
                "training_slides": len(slides),
                "excluded_slides": 0,
                "geometry_reconciliation": geometry_qa,
                "all_original_coordinates_and_counts_reconciled": True,
                "maximum_absolute_mean_difference": dict(
                    zip(("tissue", "cm5"), max_diff.tolist(), strict=True)
                ),
                "absolute_mean_tolerance": MEAN_TOL,
                "max_exported_opposing_pair_midpoint_difference": max_symmetry,
                "policy_ids": POLICIES,
                "pool_shape": list(features.shape),
                "pooled_tile_counts": dict(
                    zip(POLICIES, map(int, counts.sum(axis=1)), strict=True)
                ),
                "support_strength": STRENGTH,
                "random_seeds": SEEDS,
                "shuffle_policy": "sha256-slide-seeded permutations of lexsorted CM5 coordinates, shared by opposing signs",
                "support_summary": {
                    "tiles_at_or_below_0_05": int(support[:, 0].sum()),
                    "tiles_between_0_05_and_0_95": int(support[:, 1].sum()),
                    "tiles_at_or_above_0_95": int(support[:, 2].sum()),
                    "tile_weighted_average": float(
                        np.average(support[:, 3], weights=counts[0])
                    ),
                    "nonconstant_slides": int(np.count_nonzero(support[:, 4] > 1e-12)),
                    "slides_with_both_extreme_bins": int(
                        np.count_nonzero((support[:, 0] > 0) & (support[:, 2] > 0))
                    ),
                    "median_slide_mean": float(np.median(support[:, 3])),
                    "median_slide_range": float(np.median(support[:, 4])),
                    "median_within_slide_p90_minus_p10": float(
                        np.median(support[:, 5])
                    ),
                },
                "estimated_train_embedding_transfer_bytes": sum(
                    archive.files[s]["bytes"] for s in slides
                ),
                "pooled_bytes": pooled.stat().st_size,
                "pooled_sha256": file_digest(pooled),
            },
        )
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.config, args.scratch, args.workers)


if __name__ == "__main__":
    main()
