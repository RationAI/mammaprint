"""Stream one locked L1 development split for a fixed OR mask policy."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import batched
from typing import TYPE_CHECKING

import numpy as np

from preprocessing.slide_statistics import _matrix, digest
from scripts.ml.magnification_mask_policies import RosterRow, policies
from scripts.ml.pool_magnification_masks import (
    SCORE_COLUMNS,
    Archive,
    coordinates,
    mask_groups,
    pool_masks,
)


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


@dataclass(frozen=True)
class PooledSplit:
    slides: tuple[str, ...]
    features: np.ndarray
    selected_counts: np.ndarray
    tissue_counts: np.ndarray
    archive_bytes: int


def pool_split(
    config: dict,
    roster: Mapping[str, RosterRow],
    split: str,
    scratch: Path,
    workers: int,
    *,
    ramp_half_width: float | None = None,
) -> PooledSplit:
    """Verify and pool the requested split in stable roster order."""
    if split not in ("train", "val"):
        raise ValueError(f"Unsupported locked development split: {split}")
    level = config["level"]
    width = int(config["embedding_width"])
    stride = int(level["stride"])
    mpp = float(level["mpp"])
    if (
        level["number"] != 1
        or min(width, stride, workers) <= 0
        or not np.isfinite(mpp)
        or mpp <= 0
    ):
        raise ValueError("Invalid L1 embedding geometry or worker count")
    policy = config["policy"]
    specs = policies(
        [
            {
                "gate": "or",
                "threshold_pairs": [
                    [policy["epithelium_threshold"], policy["cancer_threshold"]]
                ],
                "radii_um": [0],
            }
        ]
    )
    if specs[-1] != policy:
        raise ValueError("The locked policy must use the canonical zero-radius OR rule")
    if ramp_half_width is not None and not 0 < ramp_half_width <= 0.1:
        raise ValueError("Invalid half-width for the score ramp")
    groups = mask_groups(specs, mpp)

    slides = tuple(
        sorted(slide for slide, row in roster.items() if row["split"] == split)
    )
    if not slides:
        raise ValueError(f"The locked {split} split is empty")
    archive = Archive.open(level["tissue"][split])
    expected = level["inventory"][split]
    archive_bytes = sum(entry["bytes"] or 0 for entry in archive.files.values())
    if (
        digest(archive.files) != expected["sha256"]
        or archive_bytes != expected["bytes"]
    ):
        raise ValueError(f"L1 {split} tissue archive differs from its inventory lock")
    missing = set(slides) - archive.files.keys()
    if missing:
        raise ValueError(
            f"L1 {split} tissue archive omits {len(missing)} locked slides"
        )
    if any(
        slide in archive.files for slide, row in roster.items() if row["split"] != split
    ):
        raise ValueError(
            f"L1 {split} tissue archive contains slides locked to another split"
        )
    if any(not archive.files[slide]["bytes"] for slide in slides):
        raise ValueError(
            f"L1 {split} tissue archive lacks file sizes for locked slides"
        )

    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    columns = ["x", "y", "embedding", *SCORE_COLUMNS]

    def pool_slide(slide: str) -> tuple[np.ndarray, int, int]:
        table = archive.table(slide, scratch, columns)
        if not len(table):
            raise ValueError(f"Empty L1 tissue bag for {slide}")
        xy = coordinates(table, stride, slide)
        scores = np.column_stack(
            [table[column].combine_chunks().to_numpy() for column in SCORE_COLUMNS]
        )
        if (
            not np.isfinite(scores).all()
            or ((scores < -1e-8) | (scores > 1 + 1e-8)).any()
        ):
            raise ValueError(f"Invalid epithelial or cancer scores for {slide}")
        vectors = _matrix(table["embedding"].combine_chunks(), width)
        full_mean = vectors.mean(axis=0, dtype=np.float64)
        if ramp_half_width is not None:
            thresholds = np.array(
                [policy["epithelium_threshold"], policy["cancer_threshold"]]
            )
            ramps = np.clip(0.5 + (scores - thresholds) / (2 * ramp_half_width), 0, 1)
            weights = ramps.max(axis=1)
            count = int(np.count_nonzero(weights))
            weighted = (weights @ vectors / weights.sum()) if count else full_mean
            return weighted, count, len(vectors)
        means, counts = pool_masks(xy, vectors, scores, mpp, full_mean, groups)
        return means[0], int(counts[0]), len(vectors)

    features = np.empty((len(slides), width), dtype=np.float32)
    selected = np.empty(len(slides), dtype=np.int64)
    tissue = np.empty(len(slides), dtype=np.int64)
    row_num = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Bound queued downloads so a corrupt bag stops the stream promptly.
        for slide_batch in batched(slides, workers * 4):
            for vector, kept, total in pool.map(pool_slide, slide_batch):
                features[row_num] = vector
                selected[row_num] = kept
                tissue[row_num] = total
                row_num += 1
                if row_num % 100 == 0 or row_num == len(slides):
                    print(
                        f"Pooled {row_num}/{len(slides)} locked L1 {split} slides",
                        flush=True,
                    )
    return PooledSplit(slides, features, selected, tissue, archive_bytes)
