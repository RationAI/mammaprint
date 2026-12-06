"""Nominate family-disjoint negative-side OOF pairs, then audit cached assets."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from hashlib import file_digest
from itertools import islice
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import digest as inventory_digest
from scripts.ml.e180_tissue_membership_contract import coordinate_digest, native_keys
from scripts.ml.record_families import canonical_family


LOCK_SHA = "6220778b6ae2d2bb3b863c82a2e3ed5f4a23f7f881e3bbbd40e140c7702917cc"
TRAIN = 1428
THRESHOLD = Decimal("-.30")
MAX_GAP = Decimal(".08")


@dataclass(frozen=True)
class Slide:
    key: str
    family: str
    fold: int
    year: int
    suffix: str
    index: Decimal
    count: int
    ordinal: int
    wrong: bool


@dataclass(frozen=True)
class Edge:
    miss: Slide
    control: Slide
    gap: Decimal
    count_gap: int


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def pin(path, expected):
    require(not path.is_symlink() and sha(path) == expected, "Pinned input changed")
    return path


def read(path, expected=None):
    return json.loads((pin(path, expected) if expected else path).read_bytes())


def write(path, content):
    with path.open("x") as stream:
        json.dump(content, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def project(path, expected, jq):
    """Use identities only from multi-purpose previously used case ledgers."""
    return json.loads(
        subprocess.check_output(["jq", "-c", jq, str(pin(path, expected))])
    )


def training(paths, pins):
    spec = importlib.util.spec_from_file_location(
        "e322_e185_raw_parity", pin(paths["e185_worker"], pins["e185_worker"])
    )
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    lineage = read(paths["e185_lock"], pins["e185_lock"])["inputs_sha256"]
    with threadpool_limits(limits=2):
        data, _ = worker.read_training(worker.ROSTER, worker.MEAN_POOL)
        _, _, _, replay, target, _, parity = worker.heads_and_raw_parity(data, lineage)
    # Derive signs from the unchanged raw scores, after verifying the stored heads.
    raw = worker.load_e130_reference(worker.E130, data, target)
    require(np.array_equal(raw >= 0, replay >= 0), "Replayed raw sign differs")
    reference = read(paths["e09_manifest"], pins["e09_manifest"])
    require(
        reference["artifacts"]["predictions.private.csv"] == pins["e09_rows"],
        "Expected exact E09 decimal source",
    )
    with pin(paths["e09_rows"], pins["e09_rows"]).open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        rows = list(islice(csv.DictReader(stream), TRAIN))
    with ZipFile(
        pin(
            worker.E130 / "scores.private.npz",
            lineage["E130_training_reference_score_capsule"],
        )
    ) as archive:
        years = worker.head_member(archive, "years", TRAIN)
        formats = worker.head_member(archive, "formats", TRAIN)
    lookup = {str(s): i for i, s in enumerate(data.slide_ids)}
    slides = []
    for j, row in enumerate(rows):
        key = row["slide_id"]
        i = lookup[key]
        recorded = Decimal(row["target"])
        year = 0 if row["assay_year"] == "unknown" else int(row["assay_year"])
        require(
            row["scope"] == "train_oof"
            and int(row["fold"]) == data.folds[i]
            and canonical_family(row["record_num"]) == data.families[i]
            and float(recorded) == target[i]
            and year == years[j],
            "Original E09 training decimal, order or E130 lineage changed",
        )
        slides.append(
            Slide(
                key,
                str(data.families[i]),
                int(data.folds[i]),
                year,
                str(formats[j]),
                recorded,
                int(data.counts[i]),
                i,
                bool(raw[i] >= 0),
            )
        )
    require(
        len(slides) == len({s.key for s in slides}) == TRAIN, "Training scope changed"
    )
    return slides, parity


def prior_families(slides, paths, pins):
    lookup = {s.key: s.family for s in slides}
    early = project(paths["e48_ancestor"], pins["e48_ancestor"], "[.[] | .slide_id]")
    archives = project(
        paths["e37_ancestor"], pins["e37_ancestor"], "[.[] | .normalized_record_family]"
    )
    family_lists = {
        "E265_E283_prior_training_cases": {lookup[s] for s in early},
        "E265_E283_prior_archive_family_identities_only": {
            canonical_family(f) for f in archives
        },
    }
    for identifier, key in (("E295", "e295_prior"), ("E320", "e320_prior")):
        entries = project(
            paths[key], pins[key], "[.requests[].control_private | {slide_id, family}]"
        )
        require(
            all(lookup[e["slide_id"]] == e["family"] for e in entries),
            "Prior case identity differs",
        )
        family_lists[identifier] = {e["family"] for e in entries}
    e07 = project(
        paths["e07_prior"], pins["e07_prior"], "[.[] | {slide_id, record_group}]"
    )
    require(
        all(lookup[e["slide_id"]] == canonical_family(e["record_group"]) for e in e07),
        "E07 training identities differ",
    )
    family_lists["E07"] = {lookup[e["slide_id"]] for e in e07}
    require(
        list(map(len, family_lists.values())) == [6, 6, 2, 4, 24],
        "Prior exclusion support changed",
    )
    order = list(family_lists.values())
    require(len(set.union(*order[:3])) == 14, "Original E320 scope changed")
    return set.union(*order), {k: len(v) for k, v in family_lists.items()}


def eligible(slides, blocked):
    def is_known(slide):
        return slide.year in {2023, 2024, 2025, 2026} and slide.suffix in {
            ".mrxs",
            ".tiff",
        }

    strong = [s for s in slides if s.index <= THRESHOLD and s.family not in blocked]
    misses = [s for s in strong if s.wrong]
    controls = defaultdict(list)
    for s in strong:
        if not s.wrong and is_known(s):
            controls[s.fold, s.year, s.suffix].append(s)
    edges = []
    for s in misses:
        if is_known(s):
            for other in controls[s.fold, s.year, s.suffix]:
                gap = abs(s.index - other.index)
                if s.family != other.family and gap <= MAX_GAP:
                    edges.append(Edge(s, other, gap, abs(s.count - other.count)))
    return misses, sorted(edges, key=lambda e: (e.miss.fold, e.miss.key, e.control.key))


def optimize(edges, distinct_fold_limit=None):
    if not edges:
        return []
    incidents = defaultdict(list)
    for j, edge in enumerate(edges):
        incidents["family", edge.miss.family].append(j)
        incidents["family", edge.control.family].append(j)
        if distinct_fold_limit is not None:
            incidents["fold", edge.miss.fold].append(j)
    n = len(edges)
    row, col = zip(
        *[(i, j) for i, js in enumerate(incidents.values()) for j in js], strict=True
    )
    overlap = csr_matrix((np.ones(len(row)), (row, col)), shape=(len(incidents), n))
    constraints = [LinearConstraint(overlap, 0, 1)]
    ones = np.ones(n, dtype=int)
    zeros = np.zeros(n, dtype=int)
    integral = ones.copy()
    low, high = zeros.copy(), ones.copy()
    if distinct_fold_limit is not None:
        constraints.append(LinearConstraint(csr_matrix(ones), 0, distinct_fold_limit))

    def fit(cost, extra=()):
        result = milp(
            cost,
            integrality=integral,
            bounds=Bounds(low, high),
            constraints=[*constraints, *extra],
            options={"mip_rel_gap": 0.0},
        )
        if result.status == 2:
            return None
        require(
            result.success and np.max(np.abs(result.x - np.rint(result.x))) < 1e-5,
            "Could not certify an integral optimum",
        )
        return np.rint(result.x).astype(int)

    ticks = np.asarray([int(e.gap * 1_000_000) for e in edges])
    require(
        all(
            Decimal(int(tick)) == e.gap * 1_000_000
            for tick, e in zip(ticks, edges, strict=True)
        ),
        "Recorded index requires finer exact gap units",
    )
    count_gap = np.asarray([e.count_gap for e in edges])
    sums = []
    for cost in (-ones, ticks, count_gap):
        result = fit(cost)
        require(result is not None, "Earlier optimum was lost")
        objective = int(cost @ result)
        constraints.append(LinearConstraint(csr_matrix(cost), objective, objective))
        sums.append(objective)
    # Fix the earliest available surviving edge, preserving each exact optimum.
    chosen = []
    start = 0
    for _ in range(-sums[0]):
        left, right = start, n - 1
        while left < right:
            midpoint = (left + right) // 2
            predicate = zeros.copy()
            predicate[start : midpoint + 1] = 1
            if (
                fit(zeros, (LinearConstraint(csr_matrix(predicate), 1, np.inf),))
                is None
            ):
                left = midpoint + 1
            else:
                right = midpoint
        low[left] = high[left] = 1
        high[start:left] = 0
        start = left + 1
        chosen.append(left)
    selected = [edges[j] for j in chosen]
    families = {s.family for e in selected for s in (e.miss, e.control)}
    require(
        len(families) == 2 * len(selected)
        and (
            distinct_fold_limit is None
            or len({e.miss.fold for e in selected})
            == len(selected)
            <= distinct_fold_limit
        )
        and [int(cost[chosen].sum()) for cost in (-ones, ticks, count_gap)] == sums,
        "Deterministic tie-break lost the sealed optimum",
    )
    return selected


def selector(paths, pins):
    slides, parity = training(paths, pins)
    blocked, lists = prior_families(slides, paths, pins)
    initial = [s for s in slides if s.index <= THRESHOLD and s.wrong]
    misses, edges = eligible(slides, blocked)
    unrestricted = optimize(edges)
    nominated = optimize(edges, 4)
    used = {s.family for e in nominated for s in (e.miss, e.control)}
    reserve = optimize(
        [e for e in edges if e.miss.family not in used and e.control.family not in used]
    )

    def summarize(edges):
        return {
            "pair_count": len(edges),
            "fold_counts": dict(sorted(Counter(e.miss.fold for e in edges).items())),
            "recorded_index_gap_sum": str(sum((e.gap for e in edges), Decimal(0))),
            "tile_count_gap_sum": sum(e.count_gap for e in edges),
        }

    def identities(edges):
        return [
            {
                "fold": e.miss.fold,
                "index_gap": str(e.gap),
                "tile_count_gap": e.count_gap,
                "rows": {
                    arm: {
                        "slide": s.key,
                        "family": s.family,
                        "ordinal": s.ordinal,
                        "count": s.count,
                    }
                    for arm, s in (("miss", e.miss), ("control", e.control))
                },
            }
            for e in edges
        ]

    return {
        "experiment": "E322",
        "stage": "nomination_before_inventory_and_masks",
        "scope_lock_sha256": LOCK_SHA,
        "training_only_raw_parity": parity,
        "exclusion_list_support": lists,
        "excluded_distinct_families": len(blocked),
        "all_original_strong_wrong_rows": len(initial),
        "all_original_strong_wrong_families": len({s.family for s in initial}),
        "eligible_after_exclusions_strong_wrong_rows": len(misses),
        "eligible_after_exclusions_strong_wrong_families": len(
            {s.family for s in misses}
        ),
        "miss_rows_with_any_match_before_family_assignment": len(
            {e.miss.key for e in edges}
        ),
        "exact_candidate_edges": len(edges),
        "unrestricted_family_disjoint": summarize(unrestricted),
        "distinct_fold_initial_nomination": summarize(nominated),
        "disjoint_reserve_after_nomination": summarize(reserve),
        "private_pairs": {
            "unrestricted": identities(unrestricted),
            "nominated": identities(nominated),
            "reserve": identities(reserve),
        },
    }


def selected_native_tables(root, expected, selected):
    slides = pin(root / "slides.parquet", expected[0])
    tiles = pin(root / "tiles.parquet", expected[1])
    rows = pq.read_table(
        slides,
        columns=[
            "id",
            "path",
            "level",
            "mpp_x",
            "mpp_y",
            "stride_x",
            "stride_y",
            "tile_extent_x",
            "tile_extent_y",
        ],
    ).to_pylist()
    metadata = {
        Path(m["path"]).stem: m for m in rows if Path(m["path"]).stem in selected
    }
    require(set(metadata) == set(selected), "The selected slide metadata is incomplete")
    selected_rows = pq.read_table(
        tiles,
        columns=["slide_id", "x", "y"],
        filters=[("slide_id", "in", [m["id"] for m in metadata.values()])],
    )
    identifiers = np.asarray(selected_rows["slide_id"].to_pylist())
    coordinates = np.column_stack([selected_rows[k].to_numpy() for k in ("x", "y")])
    keys = {}
    for name, row in metadata.items():
        require(
            [
                row[k]
                for k in (
                    "level",
                    "stride_x",
                    "stride_y",
                    "tile_extent_x",
                    "tile_extent_y",
                )
            ]
            == [2, 112, 112, 224, 224],
            "Unexpected grid geometry",
        )
        coords = native_keys(coordinates[identifiers == row["id"]])
        require(
            len(coords) == len(np.unique(coords)),
            "Duplicate coordinates in source grid",
        )
        keys[name] = np.sort(coords)
    return metadata, keys, pq.read_schema(tiles).names


def audit(args, paths, pins):
    seal = read(args.seal, args.seal_sha256)
    require(
        args.seal.read_bytes() == args.repeat_seal.read_bytes()
        and seal["scope_lock_sha256"] == LOCK_SHA,
        "Expected byte-identical frozen nominations",
    )
    nominated = seal["private_pairs"]["nominated"]
    selected = {row["slide"]: row for e in nominated for row in e["rows"].values()}
    source = read(paths["source_lock"], pins["source_lock"])["sources"]["train"]
    index = read(paths["inventory"], pins["inventory"])[source["uri"]]
    listing = index["inventory"]
    require(
        index["inventory_sha256"]
        == source["inventory_sha256"]
        == inventory_digest(listing)
        and len(listing) == 1429,
        "Historical artifact inventory digest differs",
    )
    receipt = read(paths["e291_receipt"], pins["e291_receipt"])["source_sha256"]
    original, raw, _ = selected_native_tables(
        paths["original_tiling"],
        [receipt[f"original_tiling_{k}"] for k in ("slides", "tiles")],
        selected,
    )
    production, masks, columns = selected_native_tables(
        paths["production_scan"],
        [receipt[f"original_production_scan_{k}"] for k in ("slides", "tiles")],
        selected,
    )
    require(
        {"epithelium_overlap", "cancer_overlap"} <= set(columns),
        "Original source score columns are absent",
    )
    named_local = Counter()
    filenames = {f"{name}.parquet" for name in selected}
    for root in args.find_cache_root:
        for folder, _, names in os.walk(root, followlinks=False):
            for name in filenames.intersection(names):
                candidate = Path(folder) / name
                if not candidate.is_symlink() and candidate.is_file():
                    named_local[name] += 1
    private_receipt = []
    aggregate = []
    with np.load(
        pin(
            paths["e180_coordinates"],
            receipt["sealed_original_training_coordinate_digests"],
        ),
        allow_pickle=False,
    ) as g:
        for i, e in enumerate(nominated, 1):
            pair = {
                "nomination": i,
                "fold": e["fold"],
                "index_gap": e["index_gap"],
                "tile_count_gap": e["tile_count_gap"],
                "arms": {},
            }
            for arm, row in e["rows"].items():
                name = row["slide"]
                file = listing[name]
                require(
                    file["name"] == f"{name}.parquet" and file["bytes"] > 0,
                    "Original artifact does not match the fixed nomination",
                )
                digest = coordinate_digest(raw[name])
                expected = g["coordinate_sha256"][row["ordinal"]].decode()
                require(
                    digest == expected
                    and len(raw[name])
                    == g["original_counts"][row["ordinal"]]
                    == row["count"],
                    "Original E180 coordinate lineage changed",
                )
                require(
                    original[name]["path"] == production[name]["path"],
                    "Source WSI registration differs",
                )
                maximum_mpp_error = max(
                    abs(original[name][k] - production[name][k])
                    for k in ("mpp_x", "mpp_y")
                )
                require(maximum_mpp_error <= 0.002, "Source native spacings differ")
                pair["arms"][arm] = {
                    "historical_listed_bytes": file["bytes"],
                    "expected_original_coordinate_rows": len(raw[name]),
                    "original_coordinates_present_in_production_mask_table": int(
                        np.isin(raw[name], masks[name]).sum()
                    ),
                    "same_named_local_regular_files": named_local[file["name"]],
                    "per_embedding_body_hash_available_in_listing": "sha256" in file,
                }
                private_receipt.append(
                    {
                        "nomination": i,
                        "arm": arm,
                        "expected_original_coordinate_sha256": expected,
                        "artifact_uri": source["uri"] + "/" + file["name"],
                        **pair["arms"][arm],
                    }
                )
            aggregate.append(pair)
    write(
        args.private_audit,
        {
            "scope_lock_sha256": LOCK_SHA,
            "selection_sha256": args.seal_sha256,
            "assets": private_receipt,
        },
    )
    return {k: v for k, v in seal.items() if k != "private_pairs"} | {
        "stage": "completed",
        "selection_sha256": args.seal_sha256,
        "historical_inventory_sha256": source["inventory_sha256"],
        "cached_asset_scope": "Nominated pairs only. Registered grid coordinate coverage and score column schema only, no individual mask values or embedding bodies read.",
        "nominated_asset_coverage": aggregate,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("nominate", "audit"), required=True)
    for name in ("lock", "paths", "output", "seal", "repeat-seal", "private-audit"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--seal-sha256")
    parser.add_argument("--find-cache-root", type=Path, action="append", default=[])
    args = parser.parse_args()
    pins = read(args.lock, LOCK_SHA)["pins"]
    paths = {k: Path(v) for k, v in read(args.paths).items()}
    write(
        args.output,
        selector(paths, pins) if args.stage == "nominate" else audit(args, paths, pins),
    )


if __name__ == "__main__":
    main()
