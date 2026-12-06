"""Pool locked E85/E86 bags with exact coordinate and feature matching."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa

from preprocessing.embedding_selection import EMBED_DIM
from preprocessing.slide_statistics import _matrix, digest, file_digest, write_json
from scripts.ml.magnification_mask_policies import SPLITS, load_reference_roster
from scripts.ml.pool_magnification_masks import Archive, coordinates


ROSTER_SHA256 = "04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54"
SPLIT_COUNTS = {"train": 1428, "val": 304}
STRIDES = {"l1": 224, "l2": 112, "l3": 112}
EXPERIMENTS = {"E85", "E86"}
CONTROL_COUNT = 5
BLOCK_ROWS = 1024
SEED_NAMESPACE = "tiling-values-matched-v1"
COLUMNS = ["x", "y", "embedding"]
COVERAGE_COLUMNS = (
    "slide_id",
    "split",
    "fold",
    "record_num",
    "child_card",
    "parent_count",
    "child_count",
    "retained_fraction",
    "status",
)


def load_plan(input_lock: Path, checksum: str, group_names: list[str]) -> dict:
    raw = input_lock.read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError("Follow-up input lock checksum mismatch")
    lock = json.loads(raw)
    if lock["roster_sha256"] != ROSTER_SHA256:
        raise ValueError("Follow-up lock does not bind the original development roster")
    choices = {
        group["group"]: (comparison["experiment"], group, comparison["sources"])
        for comparison in lock["comparisons"]
        if comparison["experiment"] in EXPERIMENTS
        for group in comparison["groups"]
    }
    if (
        not group_names
        or len(set(group_names)) != len(group_names)
        or any(name not in choices for name in group_names)
    ):
        raise ValueError("Select distinct E85/E86 groups from the frozen lock")
    parent = choices[group_names[0]][1]["parent"]
    stride = STRIDES[Path(parent).stem]
    sources = {}
    children = []
    groups = []
    nesting = []
    for name in group_names:
        experiment, group, scoped_sources = choices[name]
        if (
            group["parent"] != parent
            or group["count_controls_per_child"] != CONTROL_COUNT
        ):
            raise ValueError(
                "Combined groups must use the exact same parent and five controls"
            )
        variants = group["variants"]
        for card in (parent, *variants):
            source = scoped_sources[card]
            if Path(card).stem != Path(parent).stem or set(source["splits"]) != set(
                SPLITS
            ):
                raise ValueError(
                    f"Card does not bind the parent level and train/val: {card}"
                )
            if sources.setdefault(card, source) != source:
                raise ValueError(f"Conflicting frozen inventory for {card}")
            for split, entry in source["splits"].items():
                uri = entry["uri"]
                if not re.fullmatch(
                    rf"mlflow-artifacts:/[0-9]+/[a-f0-9]{{32}}/artifacts/(?:[\w-]+/)*[\w-]+_{split}",
                    uri,
                ) or set(uri.split("/")) & {"all", "test"}:
                    raise ValueError(
                        f"Card does not bind an explicit {split} archive: {card}"
                    )
        if experiment == "E86":
            residual, uniform = variants
            if "_qc_residual90/" not in residual or "_qc_uniform90/" not in uniform:
                raise ValueError(
                    f"QC group must bind residual90 then uniform90: {name}"
                )
            nesting.append((residual, uniform))
        children.extend(variants)
        groups.append({"experiment": experiment, "group": name, "children": variants})
    if parent in children or len(children) != len(set(children)):
        raise ValueError(
            "Each child must be distinct from its parent and other children"
        )
    return {
        "card_commit": lock["card_commit"],
        "parent": parent,
        "stride": stride,
        "children": children,
        "groups": groups,
        "nesting": nesting,
        "sources": sources,
    }


def verified_archives(sources: dict, roster: dict) -> tuple[dict, list[dict]]:
    """Verify every selected inventory before opening any member."""
    split_ids = {
        split: {slide for slide, row in roster.items() if row["split"] == split}
        for split in SPLITS
    }
    archives = {}
    receipts = []
    for card, source in sources.items():
        for split, spec in source["splits"].items():
            archive = Archive.open(spec["uri"])
            inventory = {
                stem: {"name": entry["name"], "bytes": entry["bytes"]}
                for stem, entry in archive.files.items()
            }
            files = set(inventory)
            expected = split_ids[split]
            wrong_split = (files & roster.keys()) - expected
            sizes = [entry["bytes"] for entry in inventory.values()]
            if (
                digest(inventory) != spec["inventory_sha256"]
                or not expected <= files
                or wrong_split
                or len(expected) != spec["exact_roster_matches"]
                or sum(sizes) != spec["compressed_listed_bytes"]
                or max(sizes, default=0) != spec["largest_listed_file"]
            ):
                raise ValueError(
                    f"Archived inventory or roster coverage changed for {card} {split}"
                )
            archives[card, split] = archive
            receipts.append(
                {
                    "card": card,
                    "split": split,
                    **spec,
                    "files": len(files),
                    "outside_roster_files": len(files - expected),
                    "roster_file_bytes": sum(
                        inventory[slide]["bytes"] for slide in expected
                    ),
                }
            )
    return archives, receipts


def bag(
    archive: Archive, slide: str, scratch: Path, stride: int
) -> tuple[np.ndarray, np.ndarray]:
    table = archive.table(slide, scratch, COLUMNS)
    if sorted(table.column_names) != sorted(COLUMNS):
        raise ValueError("Expected exactly x, y and embedding columns")
    xy = coordinates(table, stride, "development bag")
    column = table["embedding"]
    if not len(xy) and pa.types.is_null(column.type):
        # An empty subset written from a pandas object column can have a null Arrow type.
        return xy, np.empty((0, EMBED_DIM), dtype=np.float32)
    if (
        not (
            pa.types.is_list(column.type)
            or pa.types.is_large_list(column.type)
            or pa.types.is_fixed_size_list(column.type)
        )
        or column.type.value_type != pa.float32()
        or (
            pa.types.is_fixed_size_list(column.type)
            and column.type.list_size != EMBED_DIM
        )
    ):
        raise ValueError(
            "Expected archived float32 embedding vectors of the original width"
        )
    if not len(xy):
        return xy, np.empty((0, EMBED_DIM), dtype=np.float32)
    vectors = _matrix(column.combine_chunks(), EMBED_DIM)
    return xy, vectors


def parent_mean(vectors: np.ndarray, row_ids: np.ndarray) -> np.ndarray:
    total = np.zeros(EMBED_DIM, dtype=np.float64)
    for start in range(0, len(row_ids), BLOCK_ROWS):
        block = row_ids[start : start + BLOCK_ROWS]
        total += vectors[block].sum(axis=0, dtype=np.float64)
    return (total / len(row_ids)).astype(np.float32)


def arm_metadata(plan: dict) -> list[dict]:
    arms = [
        {
            "arm_id": "parent",
            "role": "parent",
            "source_card": plan["parent"],
            "source_card_path": plan["sources"][plan["parent"]]["path"],
        }
    ]
    for group in plan["groups"]:
        for child in group["children"]:
            arms.append(
                {
                    "arm_id": child,
                    "role": "child",
                    "source_card": child,
                    "source_card_path": plan["sources"][child]["path"],
                    "parent_arm_id": "parent",
                    "group": group["group"],
                    "experiment": group["experiment"],
                }
            )
            for number in range(1, CONTROL_COUNT + 1):
                arms.append(
                    {
                        "arm_id": f"{child}::random_{number}",
                        "role": "random",
                        "source_card": plan["parent"],
                        "source_card_path": plan["sources"][plan["parent"]]["path"],
                        "parent_arm_id": "parent",
                        "matched_child_arm_id": child,
                        "matched_child_card": child,
                        "control_index": number,
                        "group": group["group"],
                        "experiment": group["experiment"],
                    }
                )
    return arms


def pool_slide(plan, archives, row, position, scratch, means, counts, coverage) -> None:
    slide, split = row["slide_id"], row["split"]

    def read(card):
        try:
            return bag(archives[card, split], slide, scratch, plan["stride"])
        except Exception as error:
            detail = str(error).replace(slide, "<slide>")
            raise ValueError(f"Could not read {card}: {detail}") from error

    xy, vectors = read(plan["parent"])
    if not len(xy):
        raise ValueError("Parent has no tiles")
    order = np.lexsort((xy[:, 1], xy[:, 0]))
    keys = pd.MultiIndex.from_arrays(xy[order].T)
    means[0, position] = parent_mean(vectors, order)
    counts[0, position] = len(order)
    child_positions = {}
    for offset, card in enumerate(plan["children"]):
        child_xy, child_vectors = read(card)
        matched = keys.get_indexer(pd.MultiIndex.from_arrays(child_xy.T))
        if (matched < 0).any():
            raise ValueError(f"Child has coordinates outside its exact parent: {card}")
        for start in range(0, len(matched), BLOCK_ROWS):
            block = slice(start, start + BLOCK_ROWS)
            parent_bits = vectors[order[matched[block]]].view(np.uint32)
            if not np.array_equal(parent_bits, child_vectors[block].view(np.uint32)):
                raise ValueError(
                    f"Child embeddings differ at matched coordinates: {card}"
                )
        del child_vectors
        child_positions[card] = np.sort(matched)
        arm = 1 + offset * (1 + CONTROL_COUNT)
        count = len(matched)
        counts[arm : arm + CONTROL_COUNT + 1, position] = count
        if count:
            means[arm, position] = parent_mean(vectors, order[child_positions[card]])
            for number in range(1, CONTROL_COUNT + 1):
                material = digest([SEED_NAMESPACE, card, split, slide, number])
                rng = np.random.Generator(np.random.PCG64(int(material[:32], 16)))
                sampled = np.sort(rng.choice(len(order), size=count, replace=False))
                means[arm + number, position] = parent_mean(vectors, order[sampled])
        coverage.writerow(
            {
                **row,
                "child_card": card,
                "parent_count": len(order),
                "child_count": count,
                "retained_fraction": count / len(order),
                "status": "exact_match" if count else "empty_child",
            }
        )
    for residual, uniform in plan["nesting"]:
        if not np.isin(child_positions[uniform], child_positions[residual]).all():
            raise ValueError(
                f"Uniform90 is not a coordinate subset of residual90: {uniform}"
            )


def run(args: argparse.Namespace) -> None:
    plan = load_plan(args.input_lock, args.input_lock_sha256, args.group)
    roster = load_reference_roster(
        {"reference_roster": {"path": str(args.roster), "sha256": ROSTER_SHA256}}
    )
    if (
        roster is None
        or Counter(row["split"] for row in roster.values()) != SPLIT_COUNTS
    ):
        raise ValueError("Unexpected split counts in the original development roster")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    args.scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        stage = Path(temporary)
        archives, receipts = verified_archives(plan["sources"], roster)
        print(
            f"Verified {len(archives)} inventories for {len(roster)} development slides.",
            flush=True,
        )
        arms = arm_metadata(plan)
        means = np.full((len(arms), len(roster), EMBED_DIM), np.nan, dtype=np.float32)
        counts = np.zeros((len(arms), len(roster)), dtype=np.int64)
        with (stage / "coverage.csv").open("w", encoding="utf-8", newline="") as stream:
            coverage = csv.DictWriter(stream, fieldnames=COVERAGE_COLUMNS)
            coverage.writeheader()
            for position, row in enumerate(roster.values()):
                try:
                    pool_slide(
                        plan,
                        archives,
                        row,
                        position,
                        args.scratch,
                        means,
                        counts,
                        coverage,
                    )
                except ValueError as error:
                    raise ValueError(
                        f"Roster position {position + 1} ({row['split']}): {error}"
                    ) from error
                completed = position + 1
                if completed % 100 == 0 or completed == len(roster):
                    print(
                        f"Pooled {completed}/{len(roster)} development slides.",
                        flush=True,
                    )
        _, postflight_receipts = verified_archives(plan["sources"], roster)
        if postflight_receipts != receipts:
            raise ValueError("Inventory receipts changed during pooling")
        split_values = np.array([row["split"] for row in roster.values()])
        split_masks = {split: split_values == split for split in SPLITS}
        for index, arm in enumerate(arms):
            arm["covered_slides"] = {
                split: int(np.count_nonzero(counts[index, mask]))
                for split, mask in split_masks.items()
            }
        pooled = stage / "pooled.npz"
        np.savez(
            pooled,
            arm_ids=[arm["arm_id"] for arm in arms],
            slide_ids=list(roster),
            splits=split_values,
            folds=[row["fold"] for row in roster.values()],
            records=[row["record_num"] for row in roster.values()],
            means=means,
            counts=counts,
        )
        write_json(
            stage / "manifest.json",
            {
                "schema_version": 1,
                "input_lock_sha256": args.input_lock_sha256,
                "roster_sha256": ROSTER_SHA256,
                "card_commit": plan["card_commit"],
                "worker_sha256": file_digest(Path(__file__)),
                "groups": plan["groups"],
                "qc_subset_checks": [
                    {"uniform": uniform, "residual": residual}
                    for residual, uniform in plan["nesting"]
                ],
                "stride_pixels": plan["stride"],
                "embedding_dim": EMBED_DIM,
                "embedding_parity": "bitwise float32 equality at shared x/y",
                "split_counts": SPLIT_COUNTS,
                "inventory_checks": ["before_member_reads", "after_member_reads"],
                "inventory_receipts": receipts,
                "sampling": {
                    "algorithm": "PCG64 without replacement over parent x/y lexicographic order",
                    "seed": "first 128 SHA-256 bits of compact JSON seed_fields, interpreted big-endian",
                    "seed_fields": [
                        SEED_NAMESPACE,
                        "child_card",
                        "split",
                        "slide_id",
                        "control_index",
                    ],
                    "numpy_version": np.__version__,
                },
                "arms": arms,
                "pooled_sha256": file_digest(pooled),
                "coverage_sha256": file_digest(stage / "coverage.csv"),
            },
        )
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        os.rename(stage, output)
        print(f"Published pooled bundle at {output}.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-lock", type=Path, required=True)
    parser.add_argument("--input-lock-sha256", required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--group", action="append", required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError) as error:
        sys.exit(f"Pooling stopped before publishing a bundle. {error}")


if __name__ == "__main__":
    main()
