"""Pool development slide embeddings under fixed mask policies at one level."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from preprocessing.slide_statistics import (
    Slide,
    _list_files,
    _local_dir,
    _matrix,
    _staged_file,
    digest,
    file_digest,
    load_membership,
    write_json,
)
from scripts.ml.magnification_mask_policies import (
    SPLITS,
    VARIANTS,
    cm5_fallback_limits,
    load_reference_roster,
    policies,
)


SCORE_COLUMNS = ("epithelium_overlap", "cancer_overlap")


@dataclass(frozen=True)
class Archive:
    uri: str
    directory: Path | None
    files: dict

    @classmethod
    def open(cls, uri: str) -> Archive:
        directory = _local_dir(uri)
        return cls(uri, directory, _list_files(uri, directory))

    def table(self, slide_id: str, scratch: Path, columns: list[str]) -> pa.Table:
        info = self.files[slide_id]
        with _staged_file(
            self.uri, self.directory, info["name"], info["bytes"], scratch
        ) as path:
            return pq.ParquetFile(path).read(columns=columns, use_threads=False)


def coordinates(table: pa.Table, stride: int, source: str) -> np.ndarray:
    columns = [table[column].combine_chunks() for column in ("x", "y")]
    if any(
        column.null_count or not pa.types.is_integer(column.type) for column in columns
    ):
        raise ValueError(f"Expected non-null integer tile coordinates in {source}")
    xy = np.column_stack([column.to_numpy() for column in columns]).astype(np.int64)
    if len(xy) and (
        (xy < 0).any()
        or ((xy - xy[0]) % stride).any()
        or len(np.unique(xy, axis=0)) != len(xy)
    ):
        raise ValueError(f"Off-grid or duplicate tile coordinates in {source}")
    return xy


@dataclass(frozen=True)
class ScoreTable:
    rows: pd.DataFrame
    index: dict
    ids: dict
    checksums: dict
    score_columns: tuple[str, ...] = SCORE_COLUMNS

    def align(
        self, slide_id: str, xy: np.ndarray
    ) -> tuple[np.ndarray | None, str | None]:
        archive_id = self.ids.get(slide_id)
        rows = self.index.get(archive_id)
        if rows is None:
            return None, "no_score_rows"
        scored = self.rows.iloc[rows].set_index(["x", "y"], verify_integrity=True)
        keys = pd.MultiIndex.from_arrays(xy.T, names=["x", "y"])
        order = scored.index.get_indexer(keys)
        if (order < 0).any():
            return None, "missing_score_coordinates"
        return scored.iloc[order][list(self.score_columns)].to_numpy(
            dtype=np.float64
        ), None


def load_scores(
    config: dict,
    roster: set[str],
    level: int,
    stride: int,
    scratch: Path,
    *,
    score_columns: tuple[str, ...] = SCORE_COLUMNS,
) -> ScoreTable:
    uri = config["uri"]
    directory = _local_dir(uri)
    expected_checksums = config.get("sha256")
    checksums = {}
    geometry = {
        "level": level,
        "tile_extent_x": 224,
        "tile_extent_y": 224,
        "stride_x": stride,
        "stride_y": stride,
    }
    with _staged_file(uri, directory, "slides.parquet", None, scratch) as source:
        checksums["slides.parquet"] = file_digest(source)
        slides = pd.read_parquet(source, columns=["id", "path", *geometry])
    slides["stem"] = slides["path"].map(lambda path: Path(path).stem)
    slides = slides.loc[slides["stem"].isin(roster)]
    if (
        slides["id"].isna().any()
        or slides["id"].duplicated().any()
        or slides["stem"].duplicated().any()
        or any(not slides[column].eq(value).all() for column, value in geometry.items())
    ):
        raise ValueError("Invalid score scan slide identities or tile geometry")
    if slides.empty:
        raise ValueError("Score scan and development roster have no shared slides")
    ids = slides.set_index("stem")["id"].to_dict()
    with _staged_file(uri, directory, "tiles.parquet", None, scratch) as source:
        checksums["tiles.parquet"] = file_digest(source)
        scores = pd.read_parquet(
            source,
            columns=["slide_id", "x", "y", *score_columns],
            filters=[("slide_id", "in", list(ids.values()))],
        )
    if expected_checksums is not None and checksums != expected_checksums:
        raise ValueError("Mask score artifact does not match the pinned SHA-256 values")
    return ScoreTable(
        scores,
        scores.groupby("slide_id", sort=False).indices,
        ids,
        checksums,
        score_columns,
    )


@dataclass(frozen=True)
class MaskGroup:
    gate: str
    epithelial_threshold: float
    cancer_threshold: float
    radii_px: np.ndarray
    output_rows: np.ndarray


def mask_groups(policy_specs: list[dict], mpp: float) -> list[MaskGroup]:
    grouped = {}
    for row, policy in enumerate(policy_specs[len(VARIANTS) :]):
        key = (
            policy["gate"],
            policy["epithelium_threshold"],
            policy["cancer_threshold"],
        )
        grouped.setdefault(key, []).append((policy["radius_um"], row))
    groups = []
    for (gate, epithelial, cancer), entries in grouped.items():
        radii, rows = zip(*sorted(entries), strict=True)
        # Same-size tile center distances equal top-left coordinate distances.
        groups.append(
            MaskGroup(gate, epithelial, cancer, np.array(radii) / mpp, np.array(rows))
        )
    return groups


def pool_masks(
    xy: np.ndarray,
    vectors: np.ndarray,
    scores: np.ndarray,
    mpp: float,
    full_mean: np.ndarray,
    groups: list[MaskGroup] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if groups is None:
        groups = mask_groups(policies(), mpp)
    policy_count = sum(len(group.output_rows) for group in groups)
    means = np.repeat(full_mean[None, :], policy_count, axis=0)
    counts = np.zeros(policy_count, dtype=np.int64)
    epithelial, cancer = scores.T
    for group in groups:
        e = epithelial > group.epithelial_threshold
        c = cancer > group.cancer_threshold
        seeds = e & c if group.gate == "and" else e | c
        if not seeds.any():
            continue
        if group.radii_px[-1] == 0:
            row = group.output_rows[0]
            means[row] = vectors[seeds].mean(axis=0, dtype=np.float64)
            counts[row] = seeds.sum()
            continue
        distances = cKDTree(xy[seeds]).query(xy)[0]
        shells = np.searchsorted(group.radii_px + 1e-8, distances, side="left")
        total = np.zeros(vectors.shape[1], dtype=np.float64)
        count = 0
        for shell, row in enumerate(group.output_rows):
            additions = vectors[shells == shell]
            total += additions.sum(axis=0, dtype=np.float64)
            count += len(additions)
            means[row] = total / count
            counts[row] = count
    return means, counts


@dataclass(frozen=True)
class PooledSlide:
    slide: Slide
    means: np.ndarray
    counts: np.ndarray


def pool_slide(
    slide: Slide,
    archives: dict[tuple[str, str], Archive],
    scan: ScoreTable | None,
    width: int,
    mpp: float,
    stride: int,
    scratch: Path,
    groups: list[MaskGroup],
    allow_cm5_fallback: bool,
) -> PooledSlide | str:
    slide_id = slide.slide_id
    tissue = archives[slide.split, "tissue"]
    cm5 = archives[slide.split, "cm5"]
    if slide.target is None:
        return "missing_index"
    if slide_id not in tissue.files:
        return "missing_tissue_embedding"
    has_reference = slide_id in cm5.files
    if not has_reference and not allow_cm5_fallback:
        return "missing_cm5_embedding"
    columns = ["x", "y", "embedding"]
    embedding = tissue.table(
        slide_id, scratch, [*columns, *SCORE_COLUMNS] if scan is None else columns
    )
    if not len(embedding):
        return "empty_tissue_embedding"
    xy = coordinates(embedding, stride, f"tissue/{slide_id}")
    if scan is None:
        scores = np.column_stack(
            [embedding[column].combine_chunks().to_numpy() for column in SCORE_COLUMNS]
        )
    else:
        scores, problem = scan.align(slide_id, xy)
        if problem:
            return problem
        assert scores is not None
    if not np.isfinite(scores).all():
        return "nonfinite_mask_scores"
    if ((scores < -1e-8) | (scores > 1 + 1e-8)).any():
        return "out_of_range_mask_scores"
    vectors = _matrix(embedding["embedding"].combine_chunks(), width)
    tissue_mean = vectors.mean(axis=0, dtype=np.float64)
    reference = cm5.table(slide_id, scratch, columns) if has_reference else None
    if reference is not None and len(reference):
        # CM5 can use another valid grid or sample; its archived mean is the control.
        coordinates(reference, 1, f"cm5/{slide_id}")
        reference_vectors = _matrix(reference["embedding"].combine_chunks(), width)
        reference_mean = reference_vectors.mean(axis=0, dtype=np.float64)
        reference_count = len(reference_vectors)
    elif allow_cm5_fallback:
        reference_mean = tissue_mean
        reference_count = 0
    else:
        return "empty_cm5_embedding"
    means, counts = pool_masks(xy, vectors, scores, mpp, tissue_mean, groups)
    return PooledSlide(
        slide,
        np.array([tissue_mean, reference_mean, *means], dtype=np.float32),
        np.array([len(vectors), reference_count, *counts], dtype=np.int64),
    )


def pool_level(
    config_path: Path, level: int, output: Path, scratch: Path, workers: int
) -> None:
    config = json.loads(config_path.read_text())
    settings = config["levels"][str(level)]
    width = int(config.get("embedding_width", 2560))
    mpp, stride = float(settings["mpp"]), int(settings["stride"])
    if not np.isfinite(mpp) or min(workers, width, mpp, stride) <= 0:
        raise ValueError("Set positive workers, embedding width, MPP, and stride")
    policy_specs = policies(settings.get("searches"))
    groups = mask_groups(policy_specs, mpp)
    cm5_limits = cm5_fallback_limits(settings)
    reference = load_reference_roster(config)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    mapping = Path(config["mapping_path"])
    mapping_sha256 = file_digest(mapping)
    if config.get("mapping_sha256", mapping_sha256) != mapping_sha256:
        raise ValueError("Development mapping checksum mismatch")
    membership = load_membership(mapping, labels="dev")
    if reference is not None:
        for slide_id, row in reference.items():
            slide = membership.get(slide_id)
            if slide is None or (slide.split, slide.record_num) != (
                row["split"],
                row["record_num"],
            ):
                raise ValueError(
                    "Reference slide identity or split differs from the canonical mapping"
                )
    roster = sorted(
        (
            slide
            for slide in membership.values()
            if slide.split in SPLITS
            and (reference is None or slide.slide_id in reference)
        ),
        key=lambda slide: (slide.split, slide.slide_id),
    )
    records: dict[str, str] = {}
    for slide in roster:
        if records.setdefault(slide.record_num, slide.split) != slide.split:
            raise ValueError("A record spans training and validation")
    archives = {
        (split, variant): Archive.open(settings[variant][split])
        for split in SPLITS
        for variant in VARIANTS
    }
    inventory = {}
    for (split, variant), archive in archives.items():
        if any(
            slide_id in membership and membership[slide_id].split != split
            for slide_id in archive.files
        ):
            raise ValueError(
                f"Known slide from another split in {variant}/{split} archive"
            )
        inventory[f"{variant}/{split}"] = {
            "artifact_uri": archive.uri,
            "files": len(archive.files),
            "bytes": sum((entry["bytes"] or 0) for entry in archive.files.values()),
            "unknown_to_mapping": sum(
                slide_id not in membership for slide_id in archive.files
            ),
            "inventory_sha256": digest(archive.files),
        }
    mode = settings["scores"]["mode"]
    if mode not in ("scan", "embedded"):
        raise ValueError(f"Unknown mask score mode {mode!r}")
    scan = (
        load_scores(
            settings["scores"],
            {slide.slide_id for slide in roster},
            level,
            stride,
            scratch,
        )
        if mode == "scan"
        else None
    )

    def process(slide: Slide) -> PooledSlide | str:
        return pool_slide(
            slide,
            archives,
            scan,
            width,
            mpp,
            stride,
            scratch,
            groups,
            cm5_limits is not None,
        )

    results = []
    coverage = []
    exclusions = {split: Counter() for split in SPLITS}
    cm5_fallbacks = dict.fromkeys(SPLITS, 0)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (slide, result) in enumerate(
            zip(roster, pool.map(process, roster), strict=True), 1
        ):
            if isinstance(result, PooledSlide):
                results.append(result)
                status = "included"
                cm5_fallback = int(result.counts[1] == 0)
                cm5_fallbacks[slide.split] += cm5_fallback
            else:
                exclusions[slide.split][result] += 1
                status = result
                cm5_fallback = 0
            coverage.append(
                (slide.slide_id, slide.record_num, slide.split, status, cm5_fallback)
            )
            if i % 100 == 0 or i == len(roster):
                print(
                    f"L{level}: checked {i}/{len(roster)} slides, included {len(results)}",
                    flush=True,
                )

    if reference is not None and any(exclusions.values()):
        raise ValueError(
            f"L{level} cannot reproduce the full reference roster: {exclusions}"
        )
    if cm5_limits is not None and any(
        cm5_fallbacks[split] > cm5_limits[split] for split in SPLITS
    ):
        raise ValueError(
            f"L{level} CM5 fallbacks {cm5_fallbacks} exceed the pinned limits {cm5_limits}"
        )
    if {result.slide.split for result in results} != set(SPLITS):
        raise ValueError(
            f"L{level} lacks fully scored slides in both splits: {exclusions}"
        )
    slide_ids = np.array([result.slide.slide_id for result in results])
    splits = np.array([result.slide.split for result in results])
    indices = np.array([result.slide.target for result in results], dtype=np.float64)
    features = np.stack([result.means for result in results], axis=1)
    counts = np.stack([result.counts for result in results], axis=1)
    grouped_counts = {
        split: {
            "requested_slides": sum(slide.split == split for slide in roster),
            "included_slides": int((splits == split).sum()),
            "excluded_by_reason": dict(exclusions[split]),
        }
        for split in SPLITS
    }
    with TemporaryDirectory(prefix=f".l{level}-mask-pool-", dir=output.parent) as temp:
        staged = Path(temp) / "result"
        staged.mkdir(mode=0o700)
        np.savez(
            staged / "pooled.npz",
            slide_ids=slide_ids,
            splits=splits,
            records=np.array([result.slide.record_num for result in results]),
            indices=indices,
            labels=(indices >= 0).astype(np.int8),
            policy_ids=np.array([policy["id"] for policy in policy_specs]),
            features=features,
            counts=counts,
        )
        with (staged / "coverage.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ("slide_id", "record_num", "split", "status", "cm5_fallback")
            )
            writer.writerows(coverage)
        write_json(
            staged / "manifest.json",
            {
                "schema_version": 1,
                "level": level,
                "nominal_mpp": mpp,
                "stride_px": stride,
                "embedding_width": width,
                "config_sha256": file_digest(config_path),
                "mapping_sha256": mapping_sha256,
                "reference_roster": config.get("reference_roster"),
                "embedding_inventory": inventory,
                "scores": settings["scores"],
                "scored_scan_files_sha256": scan.checksums if scan else {},
                "coverage": grouped_counts,
                "cm5_fallbacks": cm5_fallbacks,
                "policies": policy_specs,
                "empty_selection_policy": "use full-tissue mean with selected count zero",
                "pooled_sha256": file_digest(staged / "pooled.npz"),
                "coverage_sha256": file_digest(staged / "coverage.csv"),
            },
        )
        staged.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--level", required=True, type=int, choices=range(1, 6))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--workers", default=1, type=int)
    args = parser.parse_args()
    pool_level(args.config, args.level, args.output, args.scratch, args.workers)


if __name__ == "__main__":
    main()
