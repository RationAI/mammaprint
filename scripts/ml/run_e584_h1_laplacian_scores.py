"""Score the variance of the Laplacian on every L1 CM5 residual90 tile (E584 stage 1).

One shard of the development roster per Job. The worker:

1. verifies the pinned frozen L1 CM5 selection manifest (file SHA-256 and the
   manifest digest) and restricts it to this shard's training and validation
   slides before anything per slide is read;
2. extracts only those slides' frozen tile tables from ``selection/frozen.tar.gz``
   and checks each table against its recorded selection digest;
3. keeps the residual90 tiles (``residual_overlap > 0.90``, the E562 rule) and reads
   each one from the source WSI at the stored level-1 coordinates as a 224 x 224
   RGB tile composited on white (the ``ratiopath`` ``read_tile`` convention);
4. computes the OpenCV BT.601 grayscale and the variance of its 3 x 3 (ksize 1)
   Laplacian with reflect-101 borders, plus the grayscale mean;
5. publishes one Parquet file per slide (``x``, ``y``, ``laplacian_variance``,
   ``gray_mean``) to its own MLflow run in experiment 3, journals progress on the
   project volume so an interrupted shard resumes in the same run, and finishes
   with a private shard manifest.

The test split is never opened: the roster lists only training and validation
slides and the manifest is cut to the shard before any tile table is extracted.
Labels are never read. The printed aggregate holds no slide identifiers.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib
import json
import os
import tarfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from time import perf_counter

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
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import coordinates


EXPERIMENT = "E584"
EXPERIMENT_ID = "3"
WORKFLOW = "e584-l1-cm5-residual90-laplacian-variance"
LEVEL = 1
EXTENT = 224
STRIDE = 224
RESIDUAL_COLUMN = "residual_overlap"
RESIDUAL_CUTOFF = 0.90  # strictly greater, the E562 residual90 rule
SPLITS = ("train", "val")
ROSTER_SHA256 = "04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54"
SELECTION_RUN = "6d2c5bc4b2de4f2b9ef5987a163f2518"
SELECTION_URI = f"mlflow-artifacts:/{EXPERIMENT_ID}/{SELECTION_RUN}/artifacts/selection"
SELECTION_DIGEST = "aa2737f2baa1a0377d6fd77a8c368a94ade287b5bbe14ddf3e40663500c5224d"
MANIFEST_SHA256 = "5c38b300b83646240d56c2de61ddc2d8971624566c65e6961af3fc505f955f5b"
SOURCE_ROOTS = (
    "/mnt/data/MOU/breast/mammaprint",
    "/mnt/projects/quality_control/resampled_mammaprint",
)
# OpenCV 4 cvtColor RGB2GRAY fixed-point BT.601 weights for 8-bit input (sum 2**15).
GRAY_WEIGHTS = np.array((9798, 19235, 3735), dtype=np.int64)
GRAY_SHIFT = 15
SCORE_SCHEMA = pa.schema(
    [
        ("x", pa.int64()),
        ("y", pa.int64()),
        ("laplacian_variance", pa.float64()),
        ("gray_mean", pa.float64()),
    ]
)
QUANTILES = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90)


# ------------------------------------------------------------------ pixels


def grayscale(rgb: np.ndarray) -> np.ndarray:
    """OpenCV ``COLOR_RGB2GRAY`` on uint8: rounded fixed-point BT.601."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an 8-bit RGB tile")
    weighted = rgb.astype(np.int64) @ GRAY_WEIGHTS
    return ((weighted + (1 << (GRAY_SHIFT - 1))) >> GRAY_SHIFT).astype(np.uint8)


def laplacian(gray: np.ndarray) -> np.ndarray:
    """``cv2.Laplacian(gray, cv2.CV_64F, ksize=1)``: 4-neighbour kernel, reflect-101."""
    g = gray.astype(np.float64)
    p = np.pad(g, 1, mode="reflect")
    return p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4.0 * g


def tile_features(rgb: np.ndarray) -> tuple[float, float]:
    """Population variance of the Laplacian and mean of the grayscale tile."""
    gray = grayscale(rgb)
    return float(laplacian(gray).var()), float(gray.mean(dtype=np.float64))


def composite_white(region) -> np.ndarray:
    """Composite an RGBA PIL region on opaque white, as ``ratiopath`` ``read_tile``."""
    from PIL import Image

    background = Image.new("RGBA", region.size, (255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(background, region).convert("RGB"))


def open_openslide(path: str):
    import openslide

    return openslide.OpenSlide(path)


def score_slide(task: dict, opener=open_openslide) -> dict:
    """Read every residual90 tile of one slide and return its features in read order."""
    started = perf_counter()
    if stat := task.get("source_stat"):
        found = os.stat(task["path"])
        if [found.st_size, found.st_mtime_ns] != list(stat):
            raise ValueError("A source WSI changed after the selection was frozen")
    xy = np.asarray(task["xy"], dtype=np.int64)
    values = np.empty((len(xy), 2), dtype=np.float64)
    read_seconds = 0.0
    slide = opener(task["path"])
    try:
        level, size = task["level"], (task["extent_x"], task["extent_y"])
        downsample = slide.level_downsamples[level]
        for i, (x, y) in enumerate(xy):
            tick = perf_counter()
            region = slide.read_region(
                (int(x * downsample), int(y * downsample)), level, size
            )
            rgb = composite_white(region)
            read_seconds += perf_counter() - tick
            if rgb.shape != (size[1], size[0], 3):
                raise ValueError(f"Unexpected tile shape {rgb.shape}")
            values[i] = tile_features(rgb)
    finally:
        slide.close()
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite tile features")
    return {
        "values": values,
        "read_seconds": read_seconds,
        "seconds": perf_counter() - started,
    }


# ------------------------------------------------------------------ selection


def shard_slides(roster: dict, shard: int, shards: int) -> list[str]:
    """Deterministic round robin over the sorted development roster."""
    if not 0 <= shard < shards:
        raise ValueError("Shard index out of range")
    if any(row["split"] not in SPLITS for row in roster.values()):
        raise ValueError("The roster must hold only training and validation slides")
    return sorted(roster)[shard::shards]


def load_manifest(path: Path) -> dict:
    """The pinned frozen-selection manifest, checked by file hash and digest."""
    if file_digest(path) != MANIFEST_SHA256:
        raise ValueError("The selection manifest differs from the pinned file")
    manifest = json.loads(path.read_bytes())
    contents = {key: value for key, value in manifest.items() if key != "digest"}
    recomputed = hashlib.sha256(
        json.dumps(contents, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    if manifest.get("digest") != SELECTION_DIGEST or recomputed != SELECTION_DIGEST:
        raise ValueError("The selection manifest digest differs from the pin")
    if manifest["level"] != LEVEL or (manifest["cap"], manifest["seed"]) != (3000, 42):
        raise ValueError("Expected the L1 cap-3,000 seed-42 selection")
    return manifest


def _source_path(value: str) -> str:
    path = PurePosixPath(value)
    if ".." in path.parts or not any(
        path.is_relative_to(root) and path != PurePosixPath(root)
        for root in SOURCE_ROOTS
    ):
        raise ValueError("A source WSI lies outside the mounted read-only roots")
    return str(path)


def shard_entries(manifest: dict, roster: dict, slides: list[str]) -> dict[str, dict]:
    """Cut the manifest to this shard first; test slides are never looked up."""
    wanted = set(slides)
    entries = {s["slide_id"]: s for s in manifest["slides"] if s["slide_id"] in wanted}
    if set(entries) != wanted:
        raise ValueError("The selection lacks development roster slides")
    for slide_id, entry in entries.items():
        if (
            entry["split"] != roster[slide_id]["split"]
            or (entry["tile_extent_x"], entry["tile_extent_y"]) != (EXTENT, EXTENT)
            or not 0 < entry["tile_count"] <= 3000
            or not isinstance(entry["level"], int)
        ):
            raise ValueError("A selection entry disagrees with the roster or geometry")
        _source_path(entry["path"])
    return entries


def extract_tiles(archive: Path, entries: dict[str, dict], destination: Path) -> dict:
    """Extract only this shard's tile tables and check their selection digests."""
    # Imported here so the stage-2 payload can reuse this module's constants alone.
    from preprocessing.embedding_selection import selection_digest

    members ={f"selection/tiles/{slide}.parquet": slide for slide in entries}
    tables = {}
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            slide = members.get(member.name)
            if slide is None:
                continue
            if not member.isfile() or slide in tables:
                raise ValueError("Unexpected or duplicate frozen tile member")
            target = destination / f"{slide}.parquet"
            with source.extractfile(member) as stream, target.open("wb") as out:
                out.write(stream.read())
            table = pq.read_table(target)
            if (
                table.num_rows != entries[slide]["tile_count"]
                or selection_digest(table) != entries[slide]["selection_digest"]
            ):
                raise ValueError("A frozen tile table differs from its manifest digest")
            tables[slide] = table
            target.unlink()
    if set(tables) != set(entries):
        raise ValueError("The frozen archive lacks shard tile tables")
    return tables


def residual90(table: pa.Table) -> np.ndarray:
    """Residual90 tile coordinates in the selection's (y, x) read order."""
    xy = coordinates(table, STRIDE, "frozen tile table")
    column = table[RESIDUAL_COLUMN].combine_chunks()
    if column.null_count or column.type != pa.float64():
        raise ValueError("Expected non-null float64 residual scores")
    keep = column.to_numpy() > RESIDUAL_CUTOFF
    if not keep.any():
        raise ValueError("A development slide has no residual90 tile")
    return xy[keep]


def score_table(xy: np.ndarray, values: np.ndarray) -> pa.Table:
    """Score rows sorted by x then y, the E565 residual90 coordinate convention."""
    order = np.lexsort((xy[:, 1], xy[:, 0]))
    return pa.table(
        {
            "x": xy[order, 0],
            "y": xy[order, 1],
            "laplacian_variance": values[order, 0],
            "gray_mean": values[order, 1],
        },
        schema=SCORE_SCHEMA,
    )


# ------------------------------------------------------------------ publication


def load_journal(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["slide_id"] in rows:
                raise ValueError("Duplicate journal entry")
            rows[row["slide_id"]] = row
    return rows


def shard_run(client, state: Path, tags: dict[str, str]) -> str:
    marker = state / "identity.json"
    if marker.is_file():
        old = json.loads(marker.read_bytes())
        if old["tags"] != tags:
            raise ValueError("Existing shard state has a different identity")
        run = client.get_run(old["run_id"])
        if run.info.status not in ("RUNNING", "FAILED"):
            raise ValueError("The shard run already finished")
    else:
        run = client.create_run(
            EXPERIMENT_ID,
            tags=tags,
            run_name=f"E584 Laplacian variance shard {tags['shard']}",
        )
        write_json(marker, {"run_id": run.info.run_id, "tags": tags})
    expected = f"mlflow-artifacts:/{EXPERIMENT_ID}/{run.info.run_id}/artifacts"
    if (
        run.info.experiment_id != EXPERIMENT_ID
        or run.info.artifact_uri.rstrip("/") != expected
    ):
        raise ValueError("The shard run resolved outside experiment 3")
    return run.info.run_id


def summarize(rows: list[dict], values: dict[str, np.ndarray]) -> dict:
    """Split-level counts and Laplacian quantiles without slide identifiers."""
    result = {}
    for split in SPLITS:
        chosen = [row for row in rows if row["split"] == split]
        if not chosen:
            continue
        pooled = np.concatenate([values[row["slide_id"]] for row in chosen])
        result[split] = {
            "slides": len(chosen),
            "selection_tiles": sum(row["selection_tiles"] for row in chosen),
            "residual90_tiles": sum(row["tiles"] for row in chosen),
            "laplacian_variance_quantiles": {
                str(q): float(np.quantile(pooled, q)) for q in QUANTILES
            },
            "source_formats": {
                fmt: sum(row["source_format"] == fmt for row in chosen)
                for fmt in sorted({row["source_format"] for row in chosen})
            },
        }
    return result


def run(config: dict, shard: int, shards: int, state: Path, scratch: Path,
        workers: int, client=None, opener=open_openslide) -> dict:
    if config["reference_roster"]["sha256"] != ROSTER_SHA256:
        raise ValueError("Expected the pinned development roster")
    if config["selection"] != {
        "uri": SELECTION_URI,
        "manifest_sha256": MANIFEST_SHA256,
        "digest": SELECTION_DIGEST,
    }:
        raise ValueError("Expected the pinned frozen L1 CM5 selection")
    started = perf_counter()
    if client is None:
        from mlflow import MlflowClient

        client = MlflowClient()
    roster = load_reference_roster(config)
    slides = shard_slides(roster, shard, shards)
    scratch.mkdir(parents=True, exist_ok=True)
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (state / "shard.lock").open("a") as exclusive, TemporaryDirectory(
        prefix="e584-", dir=scratch
    ) as temp:
        fcntl.flock(exclusive.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        work = Path(temp)
        scores_dir = state / "scores"
        scores_dir.mkdir(exist_ok=True)
        uri = config["selection"]["uri"]
        with _staged_file(uri, _local_dir(uri), "manifest.json", None, work) as path:
            manifest = load_manifest(path)
        entries = shard_entries(manifest, roster, slides)
        del manifest
        with _staged_file(uri, _local_dir(uri), "frozen.tar.gz", None, work) as path:
            tables = extract_tiles(path, entries, work)
        tags = {
            "workflow": WORKFLOW,
            "experiment": EXPERIMENT,
            "shard": str(shard),
            "shards": str(shards),
            "selection_run_id": SELECTION_RUN,
            "selection_digest": SELECTION_DIGEST,
            "roster_sha256": ROSTER_SHA256,
            "rule": f"{RESIDUAL_COLUMN} > {RESIDUAL_CUTOFF}",
            "feature": "var(cv2.Laplacian(gray_bt601_u8, CV_64F, ksize=1))",
            "slides_sha256": digest(slides),
        }
        run_id = shard_run(client, state, tags)
        journal_path = state / "progress.jsonl"
        done = load_journal(journal_path)
        if set(done) - set(slides):
            raise ValueError("The journal names slides outside this shard")
        tasks = {}
        for slide in slides:
            entry = entries[slide]
            tasks[slide] = {
                "path": _source_path(entry["path"]),
                "level": entry["level"],
                "extent_x": entry["tile_extent_x"],
                "extent_y": entry["tile_extent_y"],
                "source_stat": entry.get("source_stat"),
                "xy": residual90(tables[slide]),
            }
        todo = [slide for slide in slides if slide not in done]
        values = {}
        pool = None
        try:
            with journal_path.open("a", encoding="utf-8") as journal:
                if workers == 1:
                    results = (score_slide(tasks[s], opener) for s in todo)
                else:
                    # Pickle by the importable module name, not ``__main__``.
                    module = importlib.import_module(
                        "scripts.ml.run_e584_h1_laplacian_scores"
                    )
                    pool = ProcessPoolExecutor(workers, mp_context=get_context("spawn"))
                    results = pool.map(module.score_slide, (tasks[s] for s in todo))
                for index, (slide, result) in enumerate(
                    zip(todo, results, strict=True), start=1
                ):
                    table = score_table(tasks[slide]["xy"], result["values"])
                    output = scores_dir / f"{slide}.parquet"
                    pq.write_table(table, output)
                    client.log_artifact(run_id, str(output), artifact_path="scores")
                    row = {
                        "slide_id": slide,
                        "split": entries[slide]["split"],
                        "source_format": PurePosixPath(entries[slide]["path"])
                        .suffix.lower()
                        .lstrip("."),
                        "selection_tiles": entries[slide]["tile_count"],
                        "tiles": table.num_rows,
                        "coordinates_sha256": hashlib.sha256(
                            np.column_stack(
                                (table["x"].to_numpy(), table["y"].to_numpy())
                            ).astype("<i8").tobytes()
                        ).hexdigest(),
                        "sha256": file_digest(output),
                        "bytes": output.stat().st_size,
                        "read_seconds": result["read_seconds"],
                        "seconds": result["seconds"],
                    }
                    journal.write(json.dumps(row, sort_keys=True) + "\n")
                    journal.flush()
                    os.fsync(journal.fileno())
                    done[slide] = row
                    values[slide] = table["laplacian_variance"].to_numpy()
                    if index % 25 == 0 or index == len(todo):
                        print(f"Scored {index}/{len(todo)} slides.", flush=True)
        except Exception:
            client.set_terminated(run_id, status="FAILED")
            raise
        finally:
            if pool is not None:  # a failure must not drain the queued slides
                pool.shutdown(wait=True, cancel_futures=True)
        rows = [done[slide] for slide in slides]
        listing = {
            Path(item.path).name: item.file_size
            for item in client.list_artifacts(run_id, "scores")
            if not item.is_dir
        }
        if listing != {f"{row['slide_id']}.parquet": row["bytes"] for row in rows}:
            client.set_terminated(run_id, status="FAILED")
            raise ValueError("The published score inventory differs from the journal")
        for slide in slides:
            if slide not in values:  # resumed slides: reread the journaled local copy
                path = scores_dir / f"{slide}.parquet"
                if file_digest(path) != done[slide]["sha256"]:
                    raise ValueError("A journaled score file changed")
                values[slide] = pq.read_table(path)["laplacian_variance"].to_numpy()
        shard_manifest = {
            "experiment": EXPERIMENT,
            "tags": tags,
            "schema": [f"{f.name}:{f.type}" for f in SCORE_SCHEMA],
            "slides": rows,
        }
        path = work / "shard_manifest.json"
        write_json(path, shard_manifest)
        client.log_artifact(run_id, str(path), artifact_path="metadata")
        client.set_terminated(run_id, status="FINISHED")
    aggregate = {
        "experiment": EXPERIMENT,
        "stage": "laplacian-variance-scores",
        "shard": shard,
        "shards": shards,
        "run_id": run_id,
        "test_inputs": [],
        "splits": summarize(rows, values),
        "tile_read_seconds": sum(row["read_seconds"] for row in rows),
        "worker_seconds": sum(row["seconds"] for row in rows),
        "elapsed_seconds": perf_counter() - started,
    }
    write_json(state / "receipt.json", aggregate)
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    os.umask(0o077)
    aggregate = run(
        json.loads(args.config.read_bytes()),
        args.shard,
        args.shards,
        args.state,
        args.scratch,
        args.workers,
    )
    print(json.dumps(aggregate, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
