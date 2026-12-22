"""Rebuild the epithelium masks of the October sweep at one level (MP-SWEEP-OCT17-SEEDS-1).

The sweep's ``epithelium_overlap`` counted every nonzero heatmap pixel as epithelium,
but the heatmaps store probability * 255. No tile needs a new embedding:

- ``score`` reads the heatmap pixels of every tile in the level's threshold scan again.
  It publishes a copy of the scan in which ``epithelium_overlap`` is the fraction of
  tile pixels with probability above 0.5. Nothing is published unless the old rule
  reproduces the scan on every tile.
- ``filter`` runs the unchanged ``preprocessing.filter_embeddings`` on that copy and
  names the three datasets ``epithel_p50*``.

Both stages cover all splits, like the original datasets, and never read labels. The
coverage table for choosing the cutoff counts training slides only.
"""

import argparse
import json
import logging
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import pairwise
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import mlflow
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from preprocessing import filter_embeddings as original
from preprocessing.slide_statistics import (
    _local_dir,
    _staged_file,
    file_digest,
    write_json,
)
from scripts.ml.run_e565_1_epithelium_scores import (
    COLUMN,
    SCORES,
    TOLERANCE,
    pixel_scores,
    tile_pixels,
)


EXPERIMENT = "MP-SWEEP-OCT17-SEEDS-1"
FILES = ("slides.parquet", "tiles.parquet")
CUTOFFS = tuple(step / 100 for step in range(5, 100, 5))
OLD_CUTOFF = 0.25
CANCER_CUTOFF = 0.5


def score_slide(task):
    mask, xy, slide = task
    return np.array([pixel_scores(pixels) for pixels in tile_pixels(mask, xy, slide)])


def coverage(scores, cancer, slides):
    """Count the training tiles and slides that each mask keeps."""
    rows = []
    for rule, cutoffs in (
        ("epithelium_area_nonzero", (OLD_CUTOFF,)),
        ("epithelium_area_p50", CUTOFFS),
    ):
        frame = pd.DataFrame(
            {COLUMN: scores[:, SCORES.index(rule)], "cancer_overlap": cancer}
        )
        for cutoff in cutoffs:
            masks = original._selection_masks(frame, cutoff, CANCER_CUTOFF)
            rows.extend(
                {
                    "score": rule,
                    "epithelium_cutoff": cutoff,
                    "strategy": strategy,
                    "tiles": int(keep.sum()),
                    "nonempty_slides": int(np.count_nonzero(np.bincount(slides[keep]))),
                }
                for strategy, keep in masks.items()
            )
    return {
        "tiles": len(slides),
        "slides": int(np.count_nonzero(np.bincount(slides))),
        "masks": rows,
    }


def read_scan(config, output, scratch):
    """Copy the pinned scan files and return the slide rows and the tile table."""
    uri = config["scan"]["uri"]
    for name in FILES:
        with _staged_file(uri, _local_dir(uri), name, None, scratch) as path:
            if file_digest(path) != config["scan"]["sha256"][name]:
                raise ValueError(f"The scan's {name} differs from its pinned checksum")
            shutil.copyfile(path, output / name)
    slides, tiles = (pq.read_table(output / name) for name in FILES)
    ids = slides["id"].combine_chunks().cast(tiles.schema.field("slide_id").type)
    owner = pc.index_in(tiles["slide_id"], value_set=ids)
    if owner.null_count or len(pc.unique(ids)) != len(ids):
        raise ValueError("The scan has unknown or duplicate slide IDs")
    return slides.to_pylist(), tiles, owner.to_numpy().astype(np.int64)


def score(config, scratch, workers):
    name = f"{config['scan']['uri'].rsplit('/', 1)[-1]}_epithel_p50"
    output = scratch / name
    output.mkdir(parents=True)
    slides, tiles, owner = read_scan(config, output, scratch)
    if {slide["level"] for slide in slides} != {config["level"]}:
        raise ValueError("The scan is from another level")
    masks = [
        Path(config["epithelium_root"]) / f"{Path(slide['path']).stem}.tiff"
        for slide in slides
    ]
    order = np.argsort(owner, kind="stable")
    bounds = np.searchsorted(owner[order], np.arange(len(slides) + 1))
    rows = [order[a:b] for a, b in pairwise(bounds)]
    if missing := sum(
        len(r) > 0 and not m.is_file() for r, m in zip(rows, masks, strict=True)
    ):
        raise ValueError(f"{missing} scanned slides have no epithelium heatmap")
    xy = np.column_stack([tiles[axis].to_numpy() for axis in "xy"]).astype(np.int64)
    scores = np.zeros((len(xy), len(SCORES)))
    todo = [i for i, r in enumerate(rows) if len(r)]
    tasks = ((masks[i], xy[rows[i]], slides[i]) for i in todo)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for done, (i, values) in enumerate(
            zip(todo, pool.map(score_slide, tasks), strict=True), 1
        ):
            scores[rows[i]] = values
            if done % 100 == 0 or done == len(todo):
                print(f"Scored {done}/{len(todo)} slides", flush=True)

    archived = tiles[COLUMN].to_numpy()
    nonzero = scores[:, SCORES.index("epithelium_area_nonzero")]
    if wrong := int((~(np.abs(nonzero - archived) <= TOLERANCE)).sum()):
        raise ValueError(f"The old rule does not reproduce {wrong} scan scores")

    position = tiles.schema.get_field_index(COLUMN)
    corrected = tiles.set_column(position, COLUMN, pa.array(scores[:, 0]))
    for i, column in enumerate(SCORES[1:], 1):
        corrected = corrected.append_column(column, pa.array(scores[:, i]))
    pq.write_table(corrected, output / "tiles.parquet")

    splits = original._load_split_map(Path(config["data_mapping"]))
    train = np.array(
        [splits.get(Path(slide["path"]).stem) == "train" for slide in slides]
    )[owner]
    report = {
        "experiment": EXPERIMENT,
        "level": config["level"],
        "source_scan": config["scan"],
        "epithelium_overlap": "fraction of tile pixels with value >= 128 (p > 0.5)",
        "replayed_tiles": len(archived),
        "training_coverage": coverage(
            scores[train], tiles["cancer_overlap"].to_numpy()[train], owner[train]
        ),
        "sha256": {name: file_digest(output / name) for name in FILES},
    }
    write_json(output / "manifest.json", report)
    mlflow.set_experiment(original.DEFAULT_EXPERIMENT)
    with mlflow.start_run(run_name=f"{EXPERIMENT} {name}") as run:
        mlflow.set_tags(
            {"experiment_id": EXPERIMENT, "source_scan_uri": config["scan"]["uri"]}
        )
        original._log_artifacts_with_retries(
            output, name, logging.getLogger(__name__), max_retries=3
        )
        print(json.dumps(report | {"run_id": run.info.run_id}), flush=True)
    return report


def p50_strategies(*args, _strategies=original._strategies):
    """Keep the corrected datasets apart from the old ones in names and tags."""
    return tuple(
        replace(row, slug=row.slug.replace("epithel_", "epithel_p50_", 1))
        for row in _strategies(*args)
    )


def filter_level(config, scratch):
    options = {
        "level": config["level"],
        "tiling-uri": config["scan"]["uri"],
        "embeddings-uri": config["embeddings"]["uri"],
        "embeddings-path": config["embeddings"]["path"],
        "data-mapping": config["data_mapping"],
        "epithelium-threshold": config["epithelium_cutoff"],
        "cancer-threshold": CANCER_CUTOFF,
        "work-dir": scratch,
    }
    argv = ["filter_embeddings", *(f"--{k}={v}" for k, v in options.items())]
    with (
        patch.object(original, "_strategies", p50_strategies),
        patch.object(sys, "argv", argv),
    ):
        original.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score", "filter"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_bytes())
    args.scratch.mkdir(parents=True, exist_ok=True)
    if args.stage == "score":
        score(config, args.scratch, args.workers)
    else:
        filter_level(config, args.scratch)


if __name__ == "__main__":
    main()
