"""Reduce each admitted H1 bag to count-bearing k-means tokens in private scratch."""

import argparse
import csv
import hashlib
import json
import os
import stat
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits


EMBEDDING_DIM = 1536
MAX_TOKENS = 128


class ContractError(ValueError):
    """An invalid staging input that can be described without case details."""


def admitted_bags(roster: Path, source: Path) -> list[Path]:
    if not stat.S_ISREG(roster.lstat().st_mode) or not source.is_dir():
        raise ContractError(
            "Expected a verified fold roster and a staged bag directory."
        )
    with roster.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        if next(reader, None) != ["slide_id", "family", "fold", "mammaprint_index"]:
            raise ContractError("Expected the verification step's private fold roster.")
        slides = set()
        for row in reader:
            slide = row[0] if row else ""
            if (
                not slide
                or slide in {".", ".."}
                or "\0" in slide
                or Path(slide).name != slide
                or slide in slides
            ):
                raise ContractError("The admitted roster contains invalid slide IDs.")
            slides.add(slide)
    if not slides:
        raise ContractError("The admitted roster has no slides.")
    paths = [source / f"{slide}.parquet" for slide in sorted(slides)]
    if any(not stat.S_ISREG(path.lstat().st_mode) for path in paths):
        raise ContractError("Each admitted bag must be a regular staged file.")
    return paths


def read_h1_bag(path: Path) -> np.ndarray:
    embeddings = pq.read_table(path, columns=["embedding"], use_threads=False)[
        "embedding"
    ].combine_chunks()
    if (
        not len(embeddings)
        or embeddings.null_count
        or not (
            pa.types.is_list(embeddings.type)
            or pa.types.is_large_list(embeddings.type)
            or pa.types.is_fixed_size_list(embeddings.type)
        )
        or not pa.types.is_floating(embeddings.type.value_type)
        or not np.all(
            embeddings.value_lengths().to_numpy(zero_copy_only=False) == EMBEDDING_DIM
        )
    ):
        raise ContractError("Each H1 bag must contain nonempty 1536-wide vectors.")
    bag = np.asarray(
        embeddings.flatten().to_numpy(zero_copy_only=False), dtype=np.float32
    ).reshape(-1, EMBEDDING_DIM)
    if not np.isfinite(bag).all():
        raise ContractError("An H1 bag contains nonfinite embedding values.")
    return bag


def cluster_tokens(bag: np.ndarray, slide_id: str) -> np.ndarray:
    if len(bag) <= MAX_TOKENS:
        centroids = bag
        counts = np.ones(len(bag), dtype=np.int64)
    else:
        seed = int.from_bytes(
            hashlib.blake2s(slide_id.encode(), digest_size=4).digest(), "little"
        )
        labels = MiniBatchKMeans(
            n_clusters=MAX_TOKENS,
            batch_size=1024,
            n_init=1,
            random_state=seed,
        ).fit_predict(bag)
        all_counts = np.bincount(labels, minlength=MAX_TOKENS)
        sums = np.zeros((MAX_TOKENS, bag.shape[1]), dtype=np.float64)
        np.add.at(sums, labels, bag)
        nonempty = all_counts > 0
        counts = all_counts[nonempty]
        # Recompute the means under the final assignments. Mini-batch centers
        # are approximate and otherwise fail to preserve the original bag mean.
        centroids = sums[nonempty] / counts[:, None]

    tokens = np.column_stack((centroids, counts)).astype(np.float32)
    stored_counts = tokens[:, -1].astype(np.int64)
    reconstructed = np.average(tokens[:, :-1], weights=stored_counts, axis=0)
    original = bag.mean(axis=0, dtype=np.float64)
    tolerance = np.finfo(np.float32).eps * np.abs(bag).mean(axis=0, dtype=np.float64)
    if (
        not np.array_equal(stored_counts, counts)
        or stored_counts.sum() != len(bag)
        or not np.all(np.abs(reconstructed - original) <= tolerance + 1e-12)
    ):
        raise ContractError("The stored cluster tokens did not preserve the raw mean.")
    return tokens


def stage_bag(path: Path, *, output: Path) -> tuple[int, int]:
    with threadpool_limits(limits=1):
        bag = read_h1_bag(path)
        tokens = cluster_tokens(bag, path.stem)
    # This preset has no spatial encoding. Coordinates identify tokens solely
    # for compatibility with the parquet bag schema.
    positions = np.arange(len(tokens), dtype=np.int32)
    vectors = pa.FixedSizeListArray.from_arrays(
        pa.array(tokens.ravel()), EMBEDDING_DIM + 1
    )
    pq.write_table(
        pa.table({"x": positions, "y": np.zeros_like(positions), "embedding": vectors}),
        output / path.name,
    )
    return len(bag), len(tokens)


def stage_bags(
    source: Path, roster: Path, output: Path, workers: int
) -> dict[str, int]:
    if os.path.lexists(output) or workers < 1:
        raise ContractError(
            "Use a new private output path and a positive worker count."
        )
    paths = admitted_bags(roster, source.resolve(strict=True))
    with TemporaryDirectory(prefix=".h1-tokens-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        convert = partial(stage_bag, output=stage)
        if workers == 1:
            sizes = list(map(convert, paths))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                sizes = list(pool.map(convert, paths))
        stage.rename(output)
    return {
        "slides": len(paths),
        "raw_tiles": sum(raw for raw, _ in sizes),
        "cluster_tokens": sum(tokens for _, tokens in sizes),
        "max_tokens_per_slide": MAX_TOKENS,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "roster", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    try:
        report = stage_bags(args.input, args.roster, args.output, args.workers)
    except ContractError as error:
        parser.exit(2, f"{error}\n")
    except (OSError, ValueError, csv.Error, pa.ArrowException):
        parser.exit(2, "Could not convert the admitted H1 bags to cluster tokens.\n")
    print(f"h1_cluster_tokens={json.dumps(report, sort_keys=True)}")


if __name__ == "__main__":
    main()
