"""Filter the H-optimus-1 L1 tissue archive to residual90 tiles and publish it (E595 dataset).

This is the E562 procedure applied to the capped L1 tissue sample instead of CM5.
Keep a tile when the saved ``residual_overlap`` clean-area score of the scored
Virchow2 L1 tissue bag on the same coordinate is strictly greater than 0.90.
The H-optimus-1 vectors are copied unchanged, in their original row order.

Unlike E562 there is no Virchow2 residual90 L1 tissue card to compare the kept
set with. Each slide is checked before it is published:

* the H-optimus-1 coordinate set equals the scored Virchow2 coordinate set;
* every vector is float32 with width 1,536;
* the residual score is a finite float in [0, 1];
* when the H-optimus-1 bag carries its own ``residual_overlap`` column, it equals
  the Virchow2 score on every coordinate.

Any mismatch stops the Job. Every slide is published, including a slide whose
bag is empty after filtering, so that the card has one bag per slide; empty bags
are counted. One MLflow run in experiment 3 holds ``<prefix>/embeddings`` and
``<prefix>/embeddings_{train,val,test}``. The test split is filtered by
coordinate for card parity only and is never pooled or scored.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from preprocessing.filter_embeddings import SPLITS, _load_split_map
from preprocessing.slide_statistics import _staged_file, digest, file_digest, write_json
from scripts.preprocessing.filter_e562_h1_l1_cm5_residual90 import (
    COMPARISON,
    CUTOFF,
    EXPERIMENT_ID,
    SCORE_COLUMN,
    FilterError,
    _coordinates,
    check_vectors,
    open_source,
    parent_keep,
    verify_published,
)


WORKFLOW = "e595-h1-l1-tissue-residual90-filter"
WIDTH = 1536
EXPECTED_SLIDES = 2042
EXPECTED_PARENT_TILES = 6_047_856
ROUTE_TILES = 423  # 5 mm2 at the nominal L1 tile area, reported for E596 only
OUTPUT_COLUMNS = ("x", "y", "embedding")
NATIVE_TOLERANCE = 1e-6  # float32 versus float64 copies of the same clean-area fraction
RUN_URI = re.compile(r"mlflow-artifacts:/3/([0-9a-f]{32})/artifacts/(.+)")


def filter_bag(
    h1: pa.Table,
    scores: pd.DataFrame,
    *,
    cutoff: float = CUTOFF,
    width: int = WIDTH,
    source: str = "bag",
) -> tuple[pa.Table, dict[str, int]]:
    """Filter one H-optimus-1 bag with the Virchow2 tissue scores on the same coordinates.

    ``scores`` has columns x, y and residual_overlap for every scored tile. The
    returned table holds only x, y and embedding, in the H-optimus-1 row order.
    """
    check_vectors(h1, width, source)
    h1_xy = _coordinates(h1, f"{source} (H-optimus-1)")
    keep = parent_keep(scores, cutoff)
    scored = _coordinates(
        pa.table({"x": scores["x"].to_numpy(), "y": scores["y"].to_numpy()}),
        f"{source} (scores)",
    ).assign(keep=keep, score=scores[SCORE_COLUMN].to_numpy())
    joined = scored.merge(
        h1_xy.assign(position=np.arange(len(h1_xy))),
        on=["x", "y"],
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if joined["_merge"].ne("both").any():
        raise FilterError(
            f"{source}: scored and H-optimus-1 coordinate sets differ "
            f"({int((joined['_merge'] == 'left_only').sum())} scored only, "
            f"{int((joined['_merge'] == 'right_only').sum())} embedded only)"
        )
    positions = joined["position"].to_numpy(dtype=np.int64)
    native_checked = 0
    if SCORE_COLUMN in h1.column_names:
        native = h1[SCORE_COLUMN].combine_chunks()
        if native.null_count:
            raise FilterError(f"{source}: H-optimus-1 residual scores contain nulls")
        values = native.to_numpy(zero_copy_only=False).astype(np.float64)[positions]
        reference = joined["score"].to_numpy(dtype=np.float64)
        if len(values) and np.max(np.abs(values - reference)) > NATIVE_TOLERANCE:
            raise FilterError(
                f"{source}: H-optimus-1 and Virchow2 residual scores differ"
            )
        native_checked = 1
    mask = np.zeros(len(h1_xy), dtype=bool)
    mask[positions[joined["keep"].to_numpy()]] = True
    counts = {
        "parent_tiles": len(h1_xy),
        "kept_tiles": int(mask.sum()),
        "tiles_at_cutoff": int((scores[SCORE_COLUMN].to_numpy() == cutoff).sum()),
        "native_residual_checked": native_checked,
    }
    return h1.select(list(OUTPUT_COLUMNS)).filter(pa.array(mask)), counts


def read_bag(
    source: dict,
    name: str,
    scratch: Path,
    required: tuple[str, ...],
    optional: tuple[str, ...] = (),
) -> pa.Table:
    """Read the required columns and those optional columns that the bag holds."""
    size = source["files"][Path(name).stem]["bytes"]
    with _staged_file(source["uri"], source["directory"], name, size, scratch) as path:
        present = set(pq.read_schema(path).names)
        columns = [*required, *(c for c in optional if c in present)]
        return pq.read_table(path, columns=columns)


def refuse_placeholders(config: dict) -> None:
    for key in ("scores", "h1_archive"):
        uri = config[key]["uri"]
        if "<" in uri or not RUN_URI.fullmatch(uri):
            raise FilterError(f"{key} is not a published MLflow artifact URI")
    if (
        config["comparison"] != COMPARISON
        or config["score_column"] != SCORE_COLUMN
        or config["cutoff"] != CUTOFF
        or config["publication"]["experiment"] != EXPERIMENT_ID
    ):
        raise FilterError("The rule must be residual_overlap > 0.90 in experiment 3")
    if "test" in Path(config["publication"]["prefix"]).parts:
        raise FilterError("The publication prefix must not name a split")


def process_slide(
    stem: str,
    split: str,
    config: dict,
    sources: dict,
    scratch: Path,
    stage: Path,
    client,
    run_id: str,
) -> dict:
    name = f"{stem}.parquet"
    scores_table = read_bag(sources["scores"], name, scratch, ("x", "y", SCORE_COLUMN))
    h1_table = read_bag(
        sources["h1"], name, scratch, ("x", "y", "embedding"), (SCORE_COLUMN,)
    )
    filtered, counts = filter_bag(
        h1_table,
        scores_table.to_pandas(),
        cutoff=config["cutoff"],
        width=WIDTH,
        source="slide",
    )
    output = stage / name
    pq.write_table(filtered, output)
    receipt = {
        "stem": stem,
        "split": split,
        **counts,
        "published": True,
        "residual_dtype": str(scores_table.schema.field(SCORE_COLUMN).type),
        "sha256": file_digest(output),
        "bytes": output.stat().st_size,
    }
    prefix = config["publication"]["prefix"]
    for part in (f"{prefix}/embeddings", f"{prefix}/embeddings_{split}"):
        client.log_artifact(run_id, str(output), artifact_path=part)
    output.unlink()
    return receipt


def load_journal(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if path.exists():
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["stem"] in rows:
                    raise FilterError("Duplicate publication journal entry")
                rows[row["stem"]] = row
    return rows


def _distribution(values: list[int]) -> dict[str, float]:
    if not values:
        return {}
    array = np.asarray(values, dtype=np.float64)
    return {
        "min": float(array.min()),
        "p05": float(np.quantile(array, 0.05)),
        "median": float(np.median(array)),
        "p95": float(np.quantile(array, 0.95)),
        "max": float(array.max()),
    }


def aggregate(rows: list[dict]) -> dict[str, Any]:
    """Aggregate totals without slide identifiers."""
    keys = (
        "slides_published",
        "parent_tiles",
        "kept_tiles",
        "empty_bags_published",
        "slides_with_removed_tiles",
        "slides_below_route_tiles",
        "tiles_at_cutoff",
        "native_residual_checked_slides",
        "published_bytes",
    )
    per_split: dict[str, dict[str, int]] = {
        split: dict.fromkeys(keys, 0) for split in SPLITS
    }
    kept: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        total = per_split[row["split"]]
        total["slides_published"] += int(row["published"])
        total["parent_tiles"] += row["parent_tiles"]
        total["kept_tiles"] += row["kept_tiles"]
        total["empty_bags_published"] += int(row["kept_tiles"] == 0)
        total["slides_with_removed_tiles"] += int(
            row["kept_tiles"] < row["parent_tiles"]
        )
        total["slides_below_route_tiles"] += int(row["kept_tiles"] <= ROUTE_TILES)
        total["tiles_at_cutoff"] += row["tiles_at_cutoff"]
        total["native_residual_checked_slides"] += row["native_residual_checked"]
        total["published_bytes"] += row["bytes"]
        kept[row["split"]].append(row["kept_tiles"])
    totals = {key: sum(per_split[split][key] for split in SPLITS) for key in keys}
    return {
        "per_split": per_split,
        "totals": totals,
        "kept_fraction": totals["kept_tiles"] / totals["parent_tiles"],
        "kept_tiles_per_slide": {split: _distribution(kept[split]) for split in SPLITS},
        "route_tiles_definition": (
            f"kept tiles <= {ROUTE_TILES}, i.e. under 5 mm2 at 224 px x 0.485 um/px"
        ),
        "residual_score_dtypes": sorted({row["residual_dtype"] for row in rows}),
    }


def publication_run(client, state: Path, tags: dict[str, str]) -> str:
    marker = state / "identity.json"
    if marker.is_file():
        old = json.loads(marker.read_bytes())
        if old["tags"] != tags:
            raise FilterError("Existing publication state has a different identity")
        run = client.get_run(old["run_id"])
    else:
        run = client.create_run(
            EXPERIMENT_ID, tags=tags, run_name="E595 H1 L1 tissue residual90 filter"
        )
        write_json(marker, {"run_id": run.info.run_id, "tags": tags})
    expected_uri = f"mlflow-artifacts:/{EXPERIMENT_ID}/{run.info.run_id}/artifacts"
    if (
        run.info.experiment_id != EXPERIMENT_ID
        or run.info.artifact_uri.rstrip("/") != expected_uri
    ):
        raise FilterError("Publication run resolved outside experiment 3")
    return run.info.run_id


def check_members(
    stems: list[str], scored: set[str], split_map: dict, config: dict
) -> None:
    if (
        set(stems) != scored
        or set(stems) - set(split_map)
        or len(stems) != config["expected"]["slides"]
        or {split_map[s] for s in stems} != set(SPLITS)
    ):
        raise FilterError("Archive members disagree with each other or the mapping")


def run(config: dict, state: Path, scratch: Path, workers: int, client=None) -> dict:
    refuse_placeholders(config)
    started = perf_counter()
    if client is None:
        from mlflow import MlflowClient

        client = MlflowClient()
    split_map = _load_split_map(Path(config["mapping"]["path"]))
    sources = {
        "scores": open_source(config["scores"]["uri"]),
        "h1": open_source(config["h1_archive"]["uri"]),
    }
    stems = sorted(sources["h1"]["files"])
    check_members(stems, set(sources["scores"]["files"]), split_map, config)
    inventory = {
        key: digest({s: v["bytes"] for s, v in sources[key]["files"].items()})
        for key in sources
    }
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (state / "publication.lock").open("a") as exclusive:
        fcntl.flock(exclusive.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        tags = {
            "workflow": WORKFLOW,
            "rule": f"{SCORE_COLUMN} {COMPARISON} {config['cutoff']}",
            "h1_source_uri": config["h1_archive"]["uri"],
            "score_source_uri": config["scores"]["uri"],
            "inventory_sha256": digest(inventory),
        }
        run_id = publication_run(client, state, tags)
        journal_path = state / "progress.jsonl"
        done = load_journal(journal_path)
        todo = [s for s in stems if s not in done]
        scratch.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="e595-", dir=scratch) as temp:
            stage = Path(temp)

            def one(stem: str) -> dict:
                return process_slide(
                    stem,
                    split_map[stem],
                    config,
                    sources,
                    scratch,
                    stage,
                    client,
                    run_id,
                )

            with (
                journal_path.open("a", encoding="utf-8") as journal,
                ThreadPoolExecutor(max_workers=workers) as pool,
            ):
                for index, row in enumerate(pool.map(one, todo), start=1):
                    journal.write(json.dumps(row, sort_keys=True) + "\n")
                    journal.flush()
                    os.fsync(journal.fileno())
                    done[row["stem"]] = row
                    if index % 100 == 0 or index == len(todo):
                        print(
                            f"Filtered and published {index}/{len(todo)} slides.",
                            flush=True,
                        )
        rows = [done[s] for s in stems]
        summary = aggregate(rows)
        totals = summary["totals"]
        if (
            totals["parent_tiles"] != config["expected"]["parent_tiles"]
            or totals["slides_published"] != config["expected"]["slides"]
            or totals["kept_tiles"] > totals["parent_tiles"]
        ):
            client.set_terminated(run_id, status="FAILED")
            raise FilterError("Aggregate counts differ from the pinned archive")
        verify_published(client, run_id, config["publication"]["prefix"], rows)
        summary.update(
            {
                "experiment": "E595",
                "dataset": "H-optimus-1 L1 tissue residual90",
                "rule": tags["rule"],
                "vector_width": WIDTH,
                "vector_dtype": "float32",
                "empty_bag_handling": (
                    "Every slide is published; a slide with no kept tile is an empty "
                    "bag with the same schema and is counted."
                ),
                "test_split": "filtered by coordinate for card parity only; never pooled or scored",
                "run_id": run_id,
                "artifact_prefix": config["publication"]["prefix"],
                "inventory_sha256": inventory,
                "seconds": perf_counter() - started,
            }
        )
        manifest = Path(scratch) / "filter_manifest.json"
        write_json(manifest, summary)
        counts_path = Path(scratch) / "slide_counts.json"
        write_json(
            counts_path,
            {
                r["stem"]: {
                    "split": r["split"],
                    "kept": r["kept_tiles"],
                    "parent": r["parent_tiles"],
                    "sha256": r["sha256"],
                }
                for r in rows
            },
        )
        client.log_artifact(run_id, str(manifest), artifact_path="metadata")
        client.log_artifact(run_id, str(counts_path), artifact_path="metadata")
        client.set_terminated(run_id, status="FINISHED")
        write_json(state / "receipt.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    os.umask(0o077)
    config = json.loads(args.config.read_bytes())
    summary = run(config, args.state, args.scratch, args.workers)
    print(json.dumps(summary, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
