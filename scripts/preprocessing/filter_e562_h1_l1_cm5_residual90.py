"""Filter the H-optimus-1 L1 CM5 archive to residual90 tiles and publish it as splits (E562).

The rule is the Virchow2 residual90 L1 rule: keep a tile when its saved
``residual_overlap`` clean-area score is strictly greater than 0.90 (the
``preprocessing.filter_embeddings`` convention, equality rejected). The scores
come from the scored Virchow2 L1 CM5 parent bags, which sit on the same
coordinates as the H-optimus-1 bags. The H-optimus-1 vectors are copied
unchanged, in their original row order.

Each slide is checked before it is published:

* the H-optimus-1 coordinate set equals the scored parent coordinate set;
* the kept coordinate set equals the coordinate set of the published Virchow2
  residual90 L1 bag (so the per-slide count equals the card count);
* every vector is float32 with width 1,536.

Any mismatch stops the Job. The worker publishes one MLflow run in experiment 3
with ``<prefix>/embeddings`` and ``<prefix>/embeddings_{train,val,test}``, the
layout of the Virchow2 residual90 card. The test split is materialized only for
card parity. It is filtered by coordinate and never pooled or scored.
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
import pyarrow.compute as pc
import pyarrow.parquet as pq

from preprocessing.filter_embeddings import SPLITS, _load_split_map, _threshold_mask
from preprocessing.slide_statistics import (
    _list_files,
    _local_dir,
    _staged_file,
    digest,
    file_digest,
    write_json,
)


EXPERIMENT_ID = "3"
WORKFLOW = "e562-h1-l1-cm5-residual90-filter"
SCORE_COLUMN = "residual_overlap"
CUTOFF = 0.90
COMPARISON = ">"
WIDTH = 1536
STRIDE = 224
EXPECTED_SLIDES = 2040
EXPECTED_PARENT_TILES = 5_929_095
TOLERANCE = 1e-8
RUN_URI = re.compile(r"mlflow-artifacts:/3/([0-9a-f]{32})/artifacts/(.+)")


class FilterError(ValueError):
    """The inputs do not satisfy the residual90 filtering contract."""


def _coordinates(table: pa.Table, source: str) -> pd.DataFrame:
    frame = pd.DataFrame({name: _integer_column(table, name, source) for name in "xy"})
    if frame.duplicated().any():
        raise FilterError(f"Duplicate tile coordinates in {source}")
    return frame


def _integer_column(table: pa.Table, name: str, source: str) -> np.ndarray:
    if name not in table.column_names:
        raise FilterError(f"{source} lacks column {name}")
    column = table[name].combine_chunks()
    if column.null_count or not pa.types.is_integer(column.type):
        raise FilterError(f"Expected non-null integer {name} coordinates in {source}")
    return column.to_numpy()


def check_vectors(table: pa.Table, width: int, source: str) -> None:
    """Require a float32 list column of the given width without nulls."""
    if "embedding" not in table.column_names:
        raise FilterError(f"{source} lacks the embedding column")
    column = table["embedding"].combine_chunks()
    kind = column.type
    if not (
        pa.types.is_list(kind)
        or pa.types.is_large_list(kind)
        or pa.types.is_fixed_size_list(kind)
    ):
        raise FilterError(f"{source} embedding is not a list column")
    if kind.value_type != pa.float32() or column.null_count:
        raise FilterError(f"{source} embedding must be non-null float32 lists")
    if len(column) and not pc.all(pc.equal(pc.list_value_length(column), width)).as_py():
        raise FilterError(f"{source} embedding width differs from {width}")


def parent_keep(scores: pd.DataFrame, cutoff: float = CUTOFF) -> np.ndarray:
    """Keep rule on the saved residual clean-area score: strictly greater than cutoff."""
    values = scores[SCORE_COLUMN].to_numpy()
    if (
        values.dtype.kind != "f"
        or not np.isfinite(values).all()
        or ((values < -TOLERANCE) | (values > 1 + TOLERANCE)).any()
    ):
        raise FilterError("Residual scores must be finite floats in [0, 1]")
    return _threshold_mask(scores, SCORE_COLUMN, cutoff)


def coordinate_set(frame: pd.DataFrame) -> set[tuple[int, int]]:
    return set(zip(frame["x"].tolist(), frame["y"].tolist(), strict=True))


def filter_bag(
    h1: pa.Table,
    scores: pd.DataFrame,
    card_xy: pd.DataFrame | None,
    *,
    cutoff: float = CUTOFF,
    width: int = WIDTH,
    source: str = "bag",
) -> tuple[pa.Table, dict[str, int]]:
    """Filter one H-optimus-1 bag with parent scores; verify against the Virchow2 card bag.

    ``scores`` has columns x, y and residual_overlap for every parent tile.
    ``card_xy`` is the coordinate frame of the published Virchow2 residual90 bag,
    or None when the card has no file for the slide (then nothing may be kept).
    """
    check_vectors(h1, width, source)
    h1_xy = _coordinates(h1, f"{source} (H-optimus-1)")
    scored = _coordinates(
        pa.table({"x": scores["x"].to_numpy(), "y": scores["y"].to_numpy()}),
        f"{source} (scores)",
    ).assign(keep=parent_keep(scores, cutoff))
    # The same left join as filter_embeddings: every scored coordinate needs a vector.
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
    mask = np.zeros(len(h1_xy), dtype=bool)
    mask[joined.loc[joined["keep"], "position"].to_numpy()] = True
    kept_xy = h1_xy[mask]
    expected = coordinate_set(card_xy) if card_xy is not None else set()
    if coordinate_set(kept_xy) != expected or len(kept_xy) != len(expected):
        raise FilterError(
            f"{source}: kept tiles differ from the Virchow2 residual90 bag "
            f"(kept {len(kept_xy)}, card {len(expected)}, "
            f"symmetric difference {len(coordinate_set(kept_xy) ^ expected)})"
        )
    counts = {
        "parent_tiles": len(h1_xy),
        "kept_tiles": int(mask.sum()),
        "card_tiles": len(expected),
        "tiles_at_cutoff": int((scores[SCORE_COLUMN].to_numpy() == cutoff).sum()),
    }
    return h1.filter(pa.array(mask)), counts


def read_bag(source: dict, name: str, columns: list[str], scratch: Path) -> pa.Table:
    size = source["files"][Path(name).stem]["bytes"]
    with _staged_file(source["uri"], source["directory"], name, size, scratch) as path:
        return pq.read_table(path, columns=columns)


def open_source(uri: str) -> dict:
    directory = _local_dir(uri)
    return {"uri": uri, "directory": directory, "files": _list_files(uri, directory)}


def refuse_placeholders(config: dict) -> None:
    for key in ("parent_scores", "virchow_residual90", "h1_archive"):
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


def process_slide(stem: str, split: str, config: dict, sources: dict, scratch: Path, stage: Path, client, run_id: str) -> dict:
    name = f"{stem}.parquet"
    scores_table = read_bag(
        sources["parent"], name, ["x", "y", SCORE_COLUMN], scratch
    )
    scores = scores_table.to_pandas()
    card = sources["card"]
    card_xy = None
    if stem in card["files"]:
        card_xy = _coordinates(
            read_bag(card, name, ["x", "y"], scratch), f"{stem} (Virchow2 residual90)"
        )
    h1_table = read_bag(sources["h1"], name, ["x", "y", "embedding"], scratch)
    filtered, counts = filter_bag(
        h1_table,
        scores,
        card_xy,
        cutoff=config["cutoff"],
        width=WIDTH,
        source="slide",
    )
    receipt = {
        "stem": stem,
        "split": split,
        **counts,
        "published": card_xy is not None,
        "residual_dtype": str(scores_table.schema.field(SCORE_COLUMN).type),
    }
    if card_xy is None:
        return {**receipt, "sha256": None, "bytes": 0}
    output = stage / name
    pq.write_table(filtered, output)
    receipt["sha256"] = file_digest(output)
    receipt["bytes"] = output.stat().st_size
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


def aggregate(rows: list[dict]) -> dict[str, Any]:
    """Aggregate totals without slide identifiers."""
    per_split: dict[str, dict[str, int]] = {
        split: defaultdict(int) for split in SPLITS
    }
    for row in rows:
        total = per_split[row["split"]]
        total["slides_scored"] += 1
        total["slides_published"] += int(row["published"])
        total["parent_tiles"] += row["parent_tiles"]
        total["kept_tiles"] += row["kept_tiles"]
        total["card_tiles"] += row["card_tiles"]
        total["empty_bags_published"] += int(row["published"] and row["kept_tiles"] == 0)
        total["zero_kept_slides_without_card_bag"] += int(
            not row["published"] and row["kept_tiles"] == 0
        )
        total["tiles_at_cutoff"] += row["tiles_at_cutoff"]
        total["published_bytes"] += row["bytes"]
    totals = {
        key: sum(per_split[split][key] for split in SPLITS)
        for key in (
            "slides_scored",
            "slides_published",
            "parent_tiles",
            "kept_tiles",
            "card_tiles",
            "empty_bags_published",
            "zero_kept_slides_without_card_bag",
            "tiles_at_cutoff",
            "published_bytes",
        )
    }
    return {
        "per_split": {split: dict(per_split[split]) for split in SPLITS},
        "totals": totals,
        "kept_fraction": totals["kept_tiles"] / totals["parent_tiles"],
        "residual_score_dtypes": sorted({row["residual_dtype"] for row in rows}),
        "per_slide_kept_equals_virchow2_card": all(
            row["kept_tiles"] == row["card_tiles"] for row in rows
        ),
    }


def verify_published(client, run_id: str, prefix: str, rows: list[dict]) -> None:
    expected: dict[str, dict[str, int]] = defaultdict(dict)
    for row in rows:
        if row["published"]:
            for part in ("embeddings", f"embeddings_{row['split']}"):
                expected[f"{prefix}/{part}"][f"{row['stem']}.parquet"] = row["bytes"]
    for part in (f"{prefix}/embeddings", *(f"{prefix}/embeddings_{s}" for s in SPLITS)):
        listing = {
            Path(item.path).name: item.file_size
            for item in client.list_artifacts(run_id, part)
            if not item.is_dir
        }
        if listing != expected.get(part, {}):
            raise FilterError(
                f"Published inventory differs for {part.rsplit('/', 1)[-1]}: "
                f"{len(listing)} listed, {len(expected.get(part, {}))} expected"
            )


def publication_run(client, state: Path, tags: dict[str, str]) -> str:
    marker = state / "identity.json"
    if marker.is_file():
        old = json.loads(marker.read_bytes())
        if old["tags"] != tags:
            raise FilterError("Existing publication state has a different identity")
        run = client.get_run(old["run_id"])
    else:
        run = client.create_run(
            EXPERIMENT_ID, tags=tags, run_name="E562 H1 L1 CM5 residual90 filter"
        )
        write_json(marker, {"run_id": run.info.run_id, "tags": tags})
    expected_uri = f"mlflow-artifacts:/{EXPERIMENT_ID}/{run.info.run_id}/artifacts"
    if (
        run.info.experiment_id != EXPERIMENT_ID
        or run.info.artifact_uri.rstrip("/") != expected_uri
    ):
        raise FilterError("Publication run resolved outside experiment 3")
    return run.info.run_id


def run(config: dict, state: Path, scratch: Path, workers: int, client=None) -> dict:
    refuse_placeholders(config)
    started = perf_counter()
    if client is None:
        from mlflow import MlflowClient

        client = MlflowClient()
    split_map = _load_split_map(Path(config["mapping"]["path"]))
    sources = {
        "parent": open_source(config["parent_scores"]["uri"]),
        "card": open_source(config["virchow_residual90"]["uri"]),
        "h1": open_source(config["h1_archive"]["uri"]),
    }
    stems = sorted(sources["h1"]["files"])
    if (
        set(stems) != set(sources["parent"]["files"])
        or not set(sources["card"]["files"]) <= set(stems)
        or set(stems) - set(split_map)
        or len(stems) != config["expected"]["slides"]
        or {split_map[s] for s in stems} != set(SPLITS)
    ):
        raise FilterError("Archive members disagree with each other or the mapping")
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
            "score_source_uri": config["parent_scores"]["uri"],
            "card_source_uri": config["virchow_residual90"]["uri"],
            "inventory_sha256": digest(inventory),
        }
        run_id = publication_run(client, state, tags)
        journal_path = state / "progress.jsonl"
        done = load_journal(journal_path)
        todo = [s for s in stems if s not in done]
        scratch.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="e562-", dir=scratch) as temp:
            stage = Path(temp)

            def one(stem: str) -> dict:
                return process_slide(
                    stem, split_map[stem], config, sources, scratch, stage, client, run_id
                )

            with journal_path.open("a", encoding="utf-8") as journal, ThreadPoolExecutor(
                max_workers=workers
            ) as pool:
                for index, row in enumerate(pool.map(one, todo), start=1):
                    journal.write(json.dumps(row, sort_keys=True) + "\n")
                    journal.flush()
                    os.fsync(journal.fileno())
                    done[row["stem"]] = row
                    if index % 100 == 0 or index == len(todo):
                        print(f"Filtered and published {index}/{len(todo)} slides.", flush=True)
        rows = [done[s] for s in stems]
        summary = aggregate(rows)
        totals = summary["totals"]
        if (
            totals["parent_tiles"] != config["expected"]["parent_tiles"]
            or not summary["per_slide_kept_equals_virchow2_card"]
            or totals["kept_tiles"] != totals["card_tiles"]
            or totals["slides_scored"] != config["expected"]["slides"]
        ):
            client.set_terminated(run_id, status="FAILED")
            raise FilterError("Aggregate counts differ from the pinned archive or card")
        verify_published(client, run_id, config["publication"]["prefix"], rows)
        summary.update(
            {
                "experiment": "E562",
                "rule": tags["rule"],
                "vector_width": WIDTH,
                "vector_dtype": "float32",
                "empty_bag_handling": (
                    "A slide with no kept tile is published as an empty bag only when "
                    "the Virchow2 residual90 card also holds an empty bag; a slide with "
                    "no card bag and no kept tile is not published. Both counts are reported."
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
            {r["stem"]: {"split": r["split"], "kept": r["kept_tiles"], "parent": r["parent_tiles"]} for r in rows},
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
