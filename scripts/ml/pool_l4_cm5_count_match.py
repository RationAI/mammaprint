"""Reproduce L4 tissue and CM5 means and pool exact-count tissue controls."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from preprocessing.slide_statistics import (
    _local_dir,
    _matrix,
    _staged_file,
    digest,
    file_digest,
    write_json,
)
from scripts.ml.pool_magnification_masks import Archive, coordinates


LEVEL, STRIDE, EXTENT = 4, 112, 224
MEAN_TOL = 1e-7
REQUIRED_PARITY = "required_parity"
COMMON_SOURCE = "common_source_descriptive"
SEEDS = (20261205, 20261206, 20261207)
POLICIES = ("tissue", "cm5", *(f"random_{seed}" for seed in SEEDS))
GEOMETRY = [
    "path",
    "extent_x",
    "extent_y",
    "tile_extent_x",
    "tile_extent_y",
    "stride_x",
    "stride_y",
    "mpp_x",
    "mpp_y",
    "level",
    "downsample",
]


def locked(spec):
    path = Path(spec["path"])
    if file_digest(path) != spec["sha256"]:
        raise ValueError(f"{path.name} differs from its pinned digest")
    return path


def training_ids(spec, expected):
    raw = locked(spec).read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    header = reader.fieldnames or []
    if len(header) != 4 or set(header) != {"slide_id", "split", "record_num", "fold"}:
        raise ValueError("Unexpected original roster schema")
    train, seen = [], set()
    for row in reader:
        slide, split = row["slide_id"].strip(), row["split"].strip()
        if not slide or slide in seen or split not in {"train", "val"}:
            raise ValueError("Invalid slide identity or split in frozen roster")
        seen.add(slide)
        if split == "train":
            train.append(slide)
    if len(train) != expected:
        raise ValueError("Unexpected training roster count")
    return sorted(train)


def reference(config, slides):
    refs = config["reference_pool"]
    receipt = json.loads(locked(refs["manifest"]).read_bytes())
    if not (
        receipt["level"] == LEVEL
        and receipt["stride_px"] == STRIDE
        and receipt["embedding_width"] == config["embedding_width"]
        and receipt["config_sha256"] == config["upstream_config_sha256"]
        and receipt["reference_roster"] == config["reference_roster"]
        and receipt["pooled_sha256"] == refs["pooled"]["sha256"]
        and receipt["scored_scan_files_sha256"]
        == config["geometry"]["tissue"]["sha256"]
        and receipt["embedding_inventory"]["tissue/train"] == config["embedding_train"]
        and receipt["coverage"]["train"]["included_slides"] == len(slides)
        and receipt["cm5_fallbacks"]["train"] == 0
    ):
        raise ValueError("Prior L4 pooling receipt does not match the E40 input lock")
    with np.load(locked(refs["pooled"]), allow_pickle=False) as archive:
        ids = archive["slide_ids"].astype(str)
        splits = archive["splits"].astype(str)
        row = dict(zip(ids, range(len(ids)), strict=True))
        if len(row) != len(ids) or set(ids[splits == "train"]) != set(slides):
            raise ValueError("Cached L4 training slides differ from the frozen roster")
        policies = archive["policy_ids"].astype(str).tolist()
        if any(policies.count(name) != 1 for name in POLICIES[:2]):
            raise ValueError("Cached L4 tissue and CM5 policies must be unique")
        indices = np.array([row[slide] for slide in slides])
        arms = np.array([policies.index(name) for name in POLICIES[:2]])[:, None]
        # Access columns used for provenance and training feature parity only.
        means = archive["features"][arms, indices]
        counts = archive["counts"][arms, indices]
    if (
        means.shape != (2, len(slides), config["embedding_width"])
        or means.dtype != np.float32
        or not np.isfinite(means).all()
        or counts.shape != (2, len(slides))
        or counts.dtype.kind not in "iu"
        or (counts <= 0).any()
        or (counts[1] > counts[0]).any()
    ):
        raise ValueError("Invalid reference feature or count arrays")
    return means, counts


def raw_geometry(config, slides, scratch, *, level=LEVEL):
    uri = config["uri"]
    directory = _local_dir(uri)
    source_bytes = 0
    with _staged_file(uri, directory, "slides.parquet", None, scratch) as source:
        if file_digest(source) != config["sha256"]["slides.parquet"]:
            raise ValueError("Raw slide geometry changed after the lock")
        source_bytes += source.stat().st_size
        meta = pd.read_parquet(source, columns=["id", *GEOMETRY])
    meta["slide"] = meta["path"].map(lambda p: Path(p).stem)
    meta = meta.loc[meta["slide"].isin(slides)].set_index("slide").sort_index()
    if (
        meta.index.tolist() != slides
        or meta["id"].duplicated().any()
        or meta.isna().any().any()
        or any(
            not meta[key].eq(value).all()
            for key, value in {
                "level": level,
                "stride_x": STRIDE,
                "stride_y": STRIDE,
                "tile_extent_x": EXTENT,
                "tile_extent_y": EXTENT,
            }.items()
        )
    ):
        raise ValueError(
            f"Raw geometry lacks one exact native L{level} record per requested slide"
        )
    metric = meta[["extent_x", "extent_y", "mpp_x", "mpp_y", "downsample"]].to_numpy(
        dtype=float
    )
    if not np.isfinite(metric).all() or (metric <= 0).any():
        raise ValueError("Invalid native L4 dimensions or pixel spacing")
    with _staged_file(uri, directory, "tiles.parquet", None, scratch) as source:
        if file_digest(source) != config["sha256"]["tiles.parquet"]:
            raise ValueError("Raw tile geometry changed after the lock")
        source_bytes += source.stat().st_size
        tiles = pd.read_parquet(
            source,
            columns=["slide_id", "x", "y"],
            filters=[("slide_id", "in", meta["id"].tolist())],
        )
    if tiles.isna().any().any() or any(
        not pd.api.types.is_integer_dtype(tiles[axis]) for axis in ("x", "y")
    ):
        raise ValueError("Raw tile geometries require finite integer coordinates")
    by_id = {
        i: group[["x", "y"]].to_numpy(dtype=np.int64)
        for i, group in tiles.groupby("slide_id", sort=False)
    }
    if set(by_id) != set(meta["id"]):
        raise ValueError("Raw tiling lacks exact requested slide coverage")
    result = {}
    for slide, i in meta["id"].items():
        xy = by_id[i]
        order = np.lexsort((xy[:, 1], xy[:, 0]))
        xy = xy[order]
        if (
            len(xy) == 0
            or (xy < 0).any()
            or ((xy - xy[0]) % STRIDE).any()
            or np.any(np.all(xy[1:] == xy[:-1], axis=1))
        ):
            raise ValueError(
                f"Raw tiling has duplicate or off-grid L{level} coordinates"
            )
        result[slide] = xy
    return meta[GEOMETRY], result, source_bytes


def cm5_rows(tissue, cm5):
    lookup = {tuple(xy): i for i, xy in enumerate(tissue)}
    try:
        return np.array([lookup[tuple(xy)] for xy in cm5], dtype=np.int64)
    except KeyError:
        raise ValueError(
            "Raw CM5 is not an exact subset of tissue coordinates"
        ) from None


def pooling(slide, xy, vectors, tissue, cm5_idx):
    order = np.lexsort((xy[:, 1], xy[:, 0]))
    if not np.array_equal(xy[order], tissue):
        raise ValueError("Stored tissue bag coordinates differ from the original scan")
    ordered = vectors[order]
    rows = [None, cm5_idx]
    for seed in SEEDS:
        material = hashlib.sha256(f"{seed}:{slide}".encode()).digest()[:16]
        rng = np.random.default_rng(int.from_bytes(material, "big"))
        rows.append(np.sort(rng.choice(len(ordered), size=len(cm5_idx), replace=False)))
    means = np.stack(
        [
            (ordered if pick is None else ordered[pick]).mean(axis=0, dtype=np.float64)
            for pick in rows
        ]
    ).astype(np.float32)
    counts = np.asarray(
        [len(ordered), *([len(cm5_idx)] * (len(rows) - 1))], dtype=np.int64
    )
    return means, counts


def pool_slide(archive, tissue, cm5, scratch, width, item):
    i, slide = item
    try:
        table = archive.table(slide, scratch, ["x", "y", "embedding"])
        xy = coordinates(table, STRIDE, "archived L4 tissue bag")
        vectors = _matrix(table["embedding"].combine_chunks(), width)
        return pooling(slide, xy, vectors, tissue[slide], cm5[slide])
    except (ValueError, KeyError) as exc:
        # Provenance validation errors are generic by construction.
        if "archived L4 tissue bag" in str(exc) or "Stored tissue bag" in str(exc):
            raise ValueError(f"Training bag {i + 1} geometry failed: {exc}") from None
        raise ValueError(
            f"Training bag {i + 1} could not be pooled ({type(exc).__name__})"
        ) from None
    except Exception as exc:
        raise RuntimeError(
            f"Training bag {i + 1} could not be read ({type(exc).__name__})"
        ) from None


def run(config_path, scratch, workers):
    config = json.loads(config_path.read_bytes())
    output = Path(config["output_root"])
    if output.exists():
        raise FileExistsError(output)
    if tuple(config["random_seeds"]) != SEEDS or not 1 <= workers <= 4:
        raise ValueError("Use the locked seeds and one to four CPU workers")
    cm5_mode = config.get("cm5_comparison_mode", REQUIRED_PARITY)
    if cm5_mode not in (REQUIRED_PARITY, COMMON_SOURCE):
        raise ValueError("Unknown reference CM5 comparison mode")
    expected = config["expected"]
    slides = training_ids(config["reference_roster"], expected["train_slides"])
    means_ref, counts_ref = reference(config, slides)
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    tissue_meta, tissue, tissue_bytes = raw_geometry(
        config["geometry"]["tissue"], slides, scratch
    )
    cm5_meta, cm5, cm5_bytes = raw_geometry(config["geometry"]["cm5"], slides, scratch)
    if not tissue_meta.equals(cm5_meta):
        raise ValueError(
            "Tissue and CM5 native geometry do not reconcile for every train slide"
        )
    cm5_indices = {slide: cm5_rows(tissue[slide], cm5[slide]) for slide in slides}
    sizes = np.asarray(
        [
            [len(tissue[slide]) for slide in slides],
            [len(cm5[slide]) for slide in slides],
        ]
    )
    if not (
        np.array_equal(sizes, counts_ref)
        and sizes.sum(axis=1).tolist()
        == [expected["tissue_tiles"], expected["cm5_tiles"]]
    ):
        raise ValueError("Raw L4 tile counts differ from the prior pool")
    source = config["embedding_train"]
    archive = Archive.open(source["artifact_uri"])
    if (
        digest(archive.files) != source["inventory_sha256"]
        or len(archive.files) != source["files"]
        or sum(r["bytes"] for r in archive.files.values()) != source["bytes"]
        or set(slides) - archive.files.keys()
    ):
        raise ValueError("Live train tissue archive inventory mismatch")
    worker = partial(
        pool_slide, archive, tissue, cm5_indices, scratch, config["embedding_width"]
    )
    features = np.empty(
        (len(POLICIES), len(slides), config["embedding_width"]), dtype=np.float32
    )
    counts = np.empty((len(POLICIES), len(slides)), dtype=np.int64)
    largest_delta = np.zeros(2)
    cm5_squared_error = 0.0
    cm5_bags_above_tolerance = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (mean, count) in enumerate(pool.map(worker, enumerate(slides))):
            if not np.array_equal(count[:2], counts_ref[:, i]):
                raise ValueError(f"Training bag {i + 1} count parity failed")
            if not np.isfinite(mean).all():
                raise ValueError(f"Training bag {i + 1} produced nonfinite means")
            differences = mean[:2].astype(np.float64) - means_ref[:, i]
            delta = np.max(np.abs(differences), axis=1)
            if delta[0] > MEAN_TOL or (
                cm5_mode == REQUIRED_PARITY and delta[1] > MEAN_TOL
            ):
                raise ValueError(
                    f"Training bag {i + 1} cached mean parity failed "
                    f"(tissue {delta[0]:.3g}, CM5 {delta[1]:.3g})"
                )
            largest_delta = np.maximum(delta, largest_delta)
            cm5_squared_error += float(differences[1] @ differences[1])
            cm5_bags_above_tolerance += int(delta[1] > MEAN_TOL)
            features[:, i], counts[:, i] = mean, count
            if (i + 1) % 100 == 0 or i + 1 == len(slides):
                print(
                    f"L4: verified geometry, counts and tissue means on {i + 1}/{len(slides)} train bags",
                    flush=True,
                )
    if not np.array_equal(counts[2:], np.broadcast_to(counts[1], counts[2:].shape)):
        raise ValueError("Control sample sizes differ from the original CM5 counts")
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".l4-cm5-count-match-", dir=output.parent) as temp:
        stage = Path(temp) / "export"
        stage.mkdir(mode=0o700)
        pooled = stage / "pooled.npz"
        compared_components = len(slides) * config["embedding_width"]
        np.savez(
            pooled,
            slide_ids=slides,
            policy_ids=POLICIES,
            features=features,
            counts=counts,
        )
        write_json(
            stage / "manifest.json",
            {
                "schema_version": 1,
                "scope": "training_only_label_free_pooling",
                "config_sha256": file_digest(config_path),
                "worker_sha256": file_digest(Path(__file__)),
                "level": LEVEL,
                "stride_px": STRIDE,
                "tile_extent_px": EXTENT,
                "embedding_width": config["embedding_width"],
                "reference_roster_sha256": config["reference_roster"]["sha256"],
                "reference_pool_sha256": config["reference_pool"]["pooled"]["sha256"],
                "reference_pool_manifest_sha256": config["reference_pool"]["manifest"][
                    "sha256"
                ],
                "geometry_audit_sha256": config["geometry_audit_sha256"],
                "parity_diagnosis_sha256": config.get("parity_diagnosis_sha256"),
                "geometry_sha256": {
                    k: v["sha256"] for k, v in config["geometry"].items()
                },
                "embedding_inventory_sha256": source["inventory_sha256"],
                "tissue_embedding_inventory_files": source["files"],
                "training_slides": len(slides),
                "excluded_slides": 0,
                "pooled_tile_counts": dict(
                    zip(POLICIES, map(int, counts.sum(axis=1)), strict=True)
                ),
                "native_geometry_equal": True,
                "stored_tissue_coordinates_reconciled": True,
                "all_original_counts_reproduced": True,
                "maximum_absolute_mean_difference": dict(
                    zip(POLICIES[:2], largest_delta.tolist(), strict=True)
                ),
                "absolute_mean_tolerance": MEAN_TOL,
                "cm5_reference_comparison": {
                    "mode": cm5_mode,
                    "maximum_absolute_difference": float(largest_delta[1]),
                    "rms_component_difference": float(
                        np.sqrt(cm5_squared_error / compared_components)
                    ),
                    "bags_above_absolute_threshold": cm5_bags_above_tolerance,
                    "absolute_reporting_threshold": MEAN_TOL,
                    "compared_bags": len(slides),
                    "compared_components": compared_components,
                },
                "random_seeds": SEEDS,
                "sample_policy": "per-slide uniform without replacement from lexsorted tissue coordinates",
                "estimated_train_embedding_transfer_bytes": sum(
                    archive.files[s]["bytes"] for s in slides
                ),
                "raw_geometry_bytes": tissue_bytes + cm5_bytes,
                "pooled_bytes": pooled.stat().st_size,
                "pooled_sha256": file_digest(pooled),
            },
        )
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.config, args.scratch, args.workers)


if __name__ == "__main__":
    main()
