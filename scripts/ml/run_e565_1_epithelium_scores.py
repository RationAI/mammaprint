"""Rescore epithelium on the archived H1 L1 CM5 tiles (E565-1 stage 1).

The archived ``epithelium_overlap`` is mean(pixel != 0). The epithelium heatmaps
store probability * 255, so that rule counts any faint probability as epithelium.
For every archived tile this worker reads the same mask pixels again, with the
overlay call of ``preprocessing.embedding_selection._restore_scores``, and writes

- ``epithelium_area_p50``: fraction of pixels with probability above 0.5,
- ``epithelium_mean_probability``: mean probability,
- ``epithelium_area_nonzero``: the old rule.

Tile coordinates and old scores come from the parent archive. Slide geometry comes
from the frozen selection that produced its tiles. Nothing is published unless the
old rule reproduces the archived score on every tile, which shows that the masks
and the geometry are the original ones.

One run covers either train and validation or test. Labels are never read, and
standard output holds no slide identifiers.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from preprocessing.slide_statistics import (
    _local_dir,
    _staged_file,
    digest,
    file_digest,
    write_json,
)
from scripts.ml.pool_magnification_masks import Archive, coordinates
from scripts.ml.run_e584_h1_laplacian_scores import load_manifest


EXPERIMENT = "E565-1"
COLUMN = "epithelium_overlap"
SCORES = (
    "epithelium_area_p50",
    "epithelium_mean_probability",
    "epithelium_area_nonzero",
)
SCOPES = {"development": ("train", "val"), "test": ("test",)}
FILE = "epithelium-scores-{split}.private.parquet"
STRIDE = 224
BATCH = 128  # Tiles per overlay call, as in the original.
# The old score was stored as mean(pixel != 0) or 1 - mean(pixel == 0). The two
# differ only by float64 rounding, about 1e-16. One changed mask pixel moves a
# tile by about 5e-6 or more, so this tolerance cannot hide a real difference.
TOLERANCE = 1e-12
QUANTILES = (0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)


def tile_pixels(mask, xy, slide):
    """Yield the mask pixels of each tile as the original scorer read them."""
    from ratiopath.tiling.overlays import _tile_overlay
    from shapely.geometry import box

    roi = box(0, 0, slide["tile_extent_x"], slide["tile_extent_y"])
    for start in range(0, len(xy), BATCH):
        rows = xy[start : start + BATCH]
        for overlay in _tile_overlay(
            roi,
            pa.repeat(str(mask), len(rows)),
            pa.array(rows[:, 0], type=pa.int64()),
            pa.array(rows[:, 1], type=pa.int64()),
            pa.repeat(slide["mpp_x"], len(rows)),
            pa.repeat(slide["mpp_y"], len(rows)),
        ):
            yield overlay.compressed()


def pixel_scores(pixels):
    """Return ``SCORES`` in order. Like the original, a tile without pixels gets 0."""
    if not len(pixels):
        return 0.0, 0.0, 0.0
    return (
        float(np.mean(pixels >= 128)),
        float(np.mean(pixels) / 255.0),
        float(np.mean(pixels != 0)),
    )


def score_slide(task):
    """Score one slide and compare the old rule with its archived scores."""
    slide = task["slide"]
    table = task["archive"].table(
        slide["slide_id"], task["scratch"], ["x", "y", COLUMN]
    )
    xy = coordinates(table, STRIDE, "H1 bag")
    column = table[COLUMN].combine_chunks()
    # The re-embedding refused a selection with missing scores, so none may be null.
    if column.type != pa.float64() or column.null_count:
        raise ValueError(f"Expected non-null float64 {COLUMN}")
    archived = column.to_numpy()
    if not np.isfinite(archived).all():
        raise ValueError(f"Expected finite {COLUMN} values")
    if len(xy) != slide["tile_count"]:
        raise ValueError("An archived bag differs from the frozen selection")
    mask = Path(task["masks"]) / Path(slide["path"]).with_suffix(".tiff").name
    if not mask.is_file():
        # The original left such tiles null, so a missing mask was removed later.
        return {"missing_mask": True}
    scores, empty = np.empty((len(xy), len(SCORES))), 0
    for row, pixels in enumerate(tile_pixels(mask, xy, slide)):
        scores[row] = pixel_scores(pixels)
        empty += not len(pixels)
    return {
        "missing_mask": False,
        "xy": xy,
        "scores": scores,
        "tiles_without_mask_pixels": empty,
        "difference": np.abs(scores[:, -1] - archived),
    }


def replay_summary(results):
    """Count, without identifiers, where the old rule misses the archived score."""
    scored = [row for row in results if not row["missing_mask"]]
    return {
        "missing_masks": len(results) - len(scored),
        "mismatched_slides": sum(
            bool((row["difference"] > TOLERANCE).any()) for row in scored
        ),
        "mismatched_tiles": sum(
            int((row["difference"] > TOLERANCE).sum()) for row in scored
        ),
        "max_abs_difference": max(
            (float(row["difference"].max()) for row in scored), default=None
        ),
        "tiles_without_mask_pixels": sum(
            row["tiles_without_mask_pixels"] for row in scored
        ),
    }


def score_table(slides, results):
    tables = []
    for slide, row in zip(slides, results, strict=True):
        columns = {
            "slide_id": pa.repeat(slide, len(row["xy"])),
            "x": row["xy"][:, 0],
            "y": row["xy"][:, 1],
        }
        tables.append(
            pa.table(columns | dict(zip(SCORES, row["scores"].T, strict=True)))
        )
    return pa.concat_tables(tables).combine_chunks()


def split_tasks(config, manifest, split, scratch):
    """Match one archive split to the frozen selection and its pinned inventory."""
    expected = config["archive"][split]
    slides = {
        row["slide_id"]: row
        for row in manifest["slides"]
        if row["split"] == split and row["tile_count"]
    }
    if (len(slides), sum(row["tile_count"] for row in slides.values())) != (
        expected["slides"],
        expected["tiles"],
    ):
        raise ValueError(f"Unexpected {split} slides or tiles in the selection")
    listing = Archive.open(expected["uri"])
    if slides.keys() - listing.files.keys():
        raise ValueError(f"The {split} archive lacks selected slides")
    files = {
        slide: {key: listing.files[slide][key] for key in ("name", "bytes")}
        for slide in sorted(slides)
    }
    if digest(files) != expected["inventory_sha256"]:
        raise ValueError(f"The {split} archive inventory changed")
    return [
        {
            "archive": Archive(listing.uri, listing.directory, {slide: files[slide]}),
            "slide": slides[slide],
            "masks": config["epithelium_root"],
            "scratch": scratch,
        }
        for slide in files
    ]


def run(config, output, scratch, workers):
    if output.exists():
        raise FileExistsError("The score directory already exists")
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    selection = config["selection"]["uri"]
    with _staged_file(
        selection, _local_dir(selection), "manifest.json", None, scratch
    ) as path:
        manifest = load_manifest(path)
    tasks = {
        split: split_tasks(config, manifest, split, scratch)
        for split in SCOPES[config["scope"]]
    }
    queue = [task for split in tasks.values() for task in split]
    results = []
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for row in pool.map(score_slide, queue):
            results.append(row)
            if len(results) % 100 == 0 or len(results) == len(queue):
                print(f"Scored {len(results)}/{len(queue)} slides.", flush=True)
    remaining = iter(results)
    scored = {split: [next(remaining) for _ in rows] for split, rows in tasks.items()}
    replay = {split: replay_summary(rows) for split, rows in scored.items()}
    print(json.dumps({"archived_score_replay": replay}, sort_keys=True), flush=True)
    if any(row["missing_masks"] or row["mismatched_tiles"] for row in replay.values()):
        raise ValueError("The old rule does not reproduce the archived scores")

    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir(mode=0o700)
        artifacts = {}
        for split, rows in scored.items():
            slides = [task["slide"]["slide_id"] for task in tasks[split]]
            table = score_table(slides, rows)
            path = stage / FILE.format(split=split)
            pq.write_table(table, path)
            artifacts[split] = {
                "file": f"{output.name}/{path.name}",
                "sha256": file_digest(path),
                "bytes": path.stat().st_size,
                "slides": len(slides),
                "tiles": table.num_rows,
                "scores": {
                    name: {
                        "mean": float(table[name].to_numpy().mean()),
                        "quantiles": dict(
                            zip(
                                map(str, QUANTILES),
                                np.quantile(table[name].to_numpy(), QUANTILES).tolist(),
                                strict=True,
                            )
                        ),
                    }
                    for name in SCORES
                },
            }
        report = {
            "experiment": EXPERIMENT,
            "stage": "epithelium-scores",
            "scope": config["scope"],
            "inputs": config,
            "selection_epithelium_source": manifest["recovered_score_sources"].get(
                COLUMN
            ),
            "replay_tolerance": TOLERANCE,
            "archived_score_replay": replay,
            "artifacts": artifacts,
        }
        write_json(stage / "manifest.json", report)
        stage.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    report = run(
        json.loads(args.config.read_bytes()), args.output, args.scratch, args.workers
    )
    print(json.dumps(report, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
