"""Stream the frozen L2 CM5 development bags into nested signed-evidence scalars."""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import (
    _matrix,
    _staged_file,
    digest,
    file_digest,
    write_json,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import Archive, coordinates


ROSTER_SHA256 = "04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54"
SPLIT_COUNTS = {"train": 1428, "val": 304}
TILE_COUNTS = {"train": 11_436_024, "val": 2_322_108}
PINNED_SOURCES = {
    "train": {
        "uri": "mlflow-artifacts:/3/b88229631c214c8e8d1161ce5f2ef23b/artifacts/l2_cancer_mask_5_embed_train",
        "inventory_sha256": "fcb9fa3066807588aaf190f6466254d99bbeeb89df3c3b973bb6262a87fb3e2c",
    },
    "val": {
        "uri": "mlflow-artifacts:/3/d47d498ad0524ad2b14a140779a66e4f/artifacts/l2_cancer_mask_5_embed_val",
        "inventory_sha256": "b0053149942a378bf6a6c1ad57f74722cb8643d82b3ee4d72b788393ff168500",
    },
}
FOLDS = tuple(range(1, 6))
WIDTH = 2560
STRIDE = 112
BLOCK_STRIDES = 16
BATCH_ROWS = 1024
SEEDS = (20261205, 20261206, 20261207)
COLUMNS = ["x", "y", "embedding"]
FEATURE_NAMES = (
    "base_score",
    "pupil_mean",
    "pupil_sd",
    "total_spread",
    "covariance",
    "conditional_spread",
    *(f"sham_{seed}" for seed in SEEDS),
)
HEAD_KEYS = {
    "slide_ids",
    "splits",
    "folds",
    "counts",
    "mean_reference",
    "head_names",
    "assay_w",
    "pupil_w",
    "assay_b",
    "pupil_b",
    "allowed",
}


def load_lock(path, checksum):
    if file_digest(path) != checksum:
        raise ValueError("E105 source lock checksum mismatch")
    config = json.loads(path.read_bytes())
    if config != {
        "schema_version": 1,
        "roster_sha256": ROSTER_SHA256,
        "sources": PINNED_SOURCES,
    }:
        raise ValueError("E105 requires the two unchanged L2 CM5 development archives")
    return config["sources"]


def load_head_bank(path, checksum, roster):
    if file_digest(path) != checksum:
        raise ValueError("E105 nested head bank checksum mismatch")
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != HEAD_KEYS:
            raise ValueError(
                "Expected the exact nested head bank schema without labels"
            )
        heads = {name: data[name] for name in HEAD_KEYS}
    n = len(roster)
    h = len(FOLDS) * (len(FOLDS) + 1) + 1
    if (
        any(
            heads[name].shape != (n,)
            for name in ("slide_ids", "splits", "folds", "counts")
        )
        or len(set(heads["slide_ids"])) != n
        or set(heads["slide_ids"]) != set(roster)
        or any(
            heads[name].dtype.kind != "U"
            for name in ("slide_ids", "splits", "head_names")
        )
        or any(heads[name].dtype.kind not in "iu" for name in ("folds", "counts"))
        or (heads["counts"] < 4).any()
        or heads["head_names"].shape != (h,)
        or heads["mean_reference"].shape != (n, WIDTH)
        or heads["mean_reference"].dtype != np.float32
        or not np.isfinite(heads["mean_reference"]).all()
        or any(heads[name].shape != (h, WIDTH) for name in ("assay_w", "pupil_w"))
        or any(heads[name].shape != (h,) for name in ("assay_b", "pupil_b"))
        or any(
            heads[name].dtype != np.float64 or not np.isfinite(heads[name]).all()
            for name in ("assay_w", "pupil_w", "assay_b", "pupil_b")
        )
        or heads["allowed"].shape != (n, h)
        or heads["allowed"].dtype != np.bool_
    ):
        raise ValueError("Unexpected E105 head dimensions, roster, counts or dtypes")
    expected_names = {
        "a",
        *(f"o{i}" for i in FOLDS),
        *(f"a_i{i}" for i in FOLDS),
        *(f"o{o}_i{i}" for o in FOLDS for i in FOLDS if o != i),
    }
    names = {name: index for index, name in enumerate(heads["head_names"])}
    if set(names) != expected_names:
        raise ValueError("Unexpected nested assay and pupil head names")
    expected = np.zeros((n, h), dtype=np.bool_)
    required = np.empty(n, dtype=np.int64)
    for row, slide in enumerate(heads["slide_ids"]):
        reference = roster[slide]
        split, fold = heads["splits"][row], heads["folds"][row]
        if (split, fold) != (reference["split"], reference["fold"]):
            raise ValueError("Head bank changes the frozen slide split or grouped fold")
        allowed = (
            ["a"]
            if split == "val"
            else [
                f"o{fold}",
                f"a_i{fold}",
                *(f"o{o}_i{fold}" for o in FOLDS if o != fold),
            ]
        )
        expected[row, [names[k] for k in allowed]] = True
        required[row] = names[allowed[0]]
    provided = heads["allowed"]
    if (provided & ~expected).any() or not provided[np.arange(n), required].all():
        raise ValueError("Head bank changes which nested directions may score a slide")
    if any(
        int(heads["counts"][heads["splits"] == split].sum()) != total
        for split, total in TILE_COUNTS.items()
    ):
        raise ValueError("Head bank tile counts disagree with the original L2 CM5 pool")
    return heads


def verified_archives(sources, roster):
    archives, receipts = {}, {}
    for split, lock in sources.items():
        archive = Archive.open(lock["uri"])
        admitted = {slide for slide, row in roster.items() if row["split"] == split}
        if (
            digest(archive.files) != lock["inventory_sha256"]
            or not admitted <= archive.files.keys()
            or (archive.files.keys() & roster.keys()) != admitted
            or len(archive.files) != len(admitted) + 1
        ):
            raise ValueError(
                f"Pinned L2 CM5 {split} inventory or split coverage changed"
            )
        files = {slide: archive.files[slide] for slide in sorted(admitted)}
        sizes = [row["bytes"] for row in files.values()]
        if any(type(size) is not int or size <= 0 for size in sizes):
            raise ValueError(
                "Every admitted Parquet requires an exact listed byte count"
            )
        archives[split] = Archive(archive.uri, archive.directory, files)
        receipts[split] = lock | {
            "admitted_slides": len(admitted),
            "excluded_metadata_entries": len(archive.files) - len(admitted),
            "compressed_admitted_bytes": sum(sizes),
            "largest_admitted_parquet_bytes": max(sizes),
            "admitted_inventory_sha256": digest(files),
        }
    return archives, receipts


def project_bag(path, count, reference, directions):
    total = np.zeros(WIDTH, dtype=np.float64)
    projected = np.empty((count, directions.shape[1]), dtype=np.float64)
    chunks = []
    offset = 0
    with pq.ParquetFile(path) as source:
        schema = source.schema_arrow
        if any(schema.names.count(name) != 1 for name in COLUMNS):
            raise ValueError(
                "The L2 CM5 bag must have unambiguous original x, y and embedding columns"
            )
        embedding = schema.field("embedding").type
        if (
            source.metadata.num_rows != count
            or not (
                pa.types.is_list(embedding)
                or pa.types.is_large_list(embedding)
                or pa.types.is_fixed_size_list(embedding)
            )
            or embedding.value_type != pa.float32()
        ):
            raise ValueError("The L2 CM5 bag count or float32 embedding schema changed")
        for batch in source.iter_batches(
            batch_size=BATCH_ROWS, columns=COLUMNS, use_threads=False
        ):
            vectors = _matrix(batch["embedding"], WIDTH).astype(np.float64)
            end = offset + len(vectors)
            if end > count:
                raise ValueError("The original L2 CM5 embedding row count changed")
            total += vectors.sum(axis=0)
            projected[offset:end] = vectors @ directions
            chunks.append(batch.select(["x", "y"]))
            offset = end
    if offset != count or not np.array_equal(
        (total / count).astype(np.float32), reference
    ):
        raise ValueError("The original L2 CM5 count or exact float32 mean changed")
    return coordinates(
        pa.Table.from_batches(chunks), STRIDE, "original L2 CM5"
    ), projected


def block_permutations(xy, slide):
    """Use a canonical coordinate order so each sham is independent of Parquet row order."""
    block_xy = xy // (STRIDE * BLOCK_STRIDES)
    order = np.lexsort((xy[:, 1], xy[:, 0], block_xy[:, 1], block_xy[:, 0]))
    boundaries = np.flatnonzero(np.any(np.diff(block_xy[order], axis=0), axis=1)) + 1
    occupied = np.split(order, boundaries)
    permutations = []
    for seed in SEEDS:
        slide_seed = int(digest([seed, str(slide)])[:16], 16)
        rng = np.random.default_rng(slide_seed)
        assignment = np.empty(len(xy), dtype=np.int64)
        for block in occupied:
            assignment[block] = rng.permutation(block)
        permutations.append(assignment)
    return permutations


def spread(score):
    q10, q90 = np.quantile(score, (0.1, 0.9), method="linear")
    return q90 - q10


def conditional_features(xy, projected, base, pupil_bias, slide):
    k = len(base)
    size = len(xy) // 4
    shams = block_permutations(xy, slide)
    result = np.empty((k, len(FEATURE_NAMES)), dtype=np.float64)
    for index in range(k):
        z = projected[:, index] - projected[:, index].mean()
        pupil = projected[:, k + index] + pupil_bias[index]
        order = np.lexsort((xy[:, 1], xy[:, 0], pupil))
        low, high = order[:size], order[-size:]
        if not size or pupil[low[-1]] >= pupil[high[0]]:
            raise ValueError("Degenerate high/low pupil strata on an eligible head")
        pupil_mean = pupil.mean()
        result[index] = (
            base[index],
            pupil_mean,
            pupil.std(ddof=0),
            spread(z),
            np.dot(z, pupil - pupil_mean) / len(z),
            spread(z[high]) - spread(z[low]),
            *(spread(z[perm[high]]) - spread(z[perm[low]]) for perm in shams),
        )
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite E105 scalar summaries")
    return result


def run(args):
    sources = load_lock(args.source_lock, args.source_lock_sha256)
    roster = load_reference_roster(
        {"reference_roster": {"path": str(args.roster), "sha256": ROSTER_SHA256}}
    )
    if (
        roster is None
        or Counter(row["split"] for row in roster.values()) != SPLIT_COUNTS
    ):
        raise ValueError("The E105 frozen development roster changed")
    heads = load_head_bank(args.head_bank, args.head_sha256, roster)
    output = args.output
    if (
        output.exists()
        or not output.parent.is_dir()
        or not args.scratch.is_dir()
        or args.threads < 1
    ):
        raise ValueError(
            "Use a new output directory, existing output parent and scratch, and positive threads"
        )
    archives, receipts = verified_archives(sources, roster)
    features = np.full(
        (*heads["allowed"].shape, len(FEATURE_NAMES)), np.nan, dtype=np.float64
    )
    begin = perf_counter()
    with threadpool_limits(limits=args.threads, user_api="blas"):
        for row, slide in enumerate(heads["slide_ids"]):
            archive = archives[heads["splits"][row]]
            info = archive.files[slide]
            use = heads["allowed"][row]
            assay = heads["assay_w"][use]
            directions = np.r_[assay, heads["pupil_w"][use]].T
            mean = heads["mean_reference"][row]
            with _staged_file(
                archive.uri,
                archive.directory,
                info["name"],
                info["bytes"],
                args.scratch,
            ) as staged:
                xy, projected = project_bag(
                    staged, int(heads["counts"][row]), mean, directions
                )
            base = mean.astype(np.float64) @ assay.T + heads["assay_b"][use]
            features[row, use] = conditional_features(
                xy, projected, base, heads["pupil_b"][use], slide
            )
            if (row + 1) % 100 == 0:
                print(
                    f"Verified and scored {row + 1}/{len(roster)} admitted L2 CM5 bags",
                    flush=True,
                )
    with TemporaryDirectory(prefix=".e105-pool-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        path = stage / "pooled.npz"
        np.savez_compressed(
            path,
            **{
                k: heads[k]
                for k in (
                    "slide_ids",
                    "splits",
                    "folds",
                    "head_names",
                    "counts",
                    "allowed",
                )
            },
            feature_names=np.asarray(FEATURE_NAMES),
            features=features,
        )
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write_json(
            stage / "manifest.json",
            {
                "experiment": "E105",
                "status": "complete",
                "schema_version": 1,
                "head_sha256": args.head_sha256,
                "pooled_sha256": file_digest(path),
                "source_lock_sha256": args.source_lock_sha256,
                "roster_sha256": ROSTER_SHA256,
                "admitted_slides": len(roster),
                "embedding_rows": int(heads["counts"].sum()),
                "allowed_projection_pairs": int(heads["allowed"].sum()),
                "sources": receipts,
                "stride_pixels": STRIDE,
                "sham_block_strides": BLOCK_STRIDES,
                "sham_seeds": SEEDS,
                "feature_names": FEATURE_NAMES,
                "float32_mean_and_count_exact_bags": len(roster),
                "tile_parquets_opened_outside_roster": 0,
                "blas_threads": args.threads,
                "elapsed_seconds": perf_counter() - begin,
                "peak_rss_bytes": rss if sys.platform == "darwin" else 1024 * rss,
            },
        )
        if output.exists():
            raise FileExistsError(output)
        os.rename(stage, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-lock", "head-bank", "roster", "scratch", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--source-lock-sha256", required=True)
    parser.add_argument("--head-sha256", required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    os.umask(0o077)
    run(args)


if __name__ == "__main__":
    main()
