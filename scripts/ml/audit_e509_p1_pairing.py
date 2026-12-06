"""Verify a frozen sample of exact paired P1 training coordinate bags."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from preprocessing.slide_statistics import _staged_file, digest, file_digest
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.p1_region_statistics import STRIDE_PIXELS, WINDOW_STEPS
from scripts.ml.pool_e150_cluster_feature_cache import publish_lock, save_json
from scripts.ml.pool_magnification_masks import Archive, coordinates
from scripts.ml.record_families import canonical_family


TRAIN_ROWS = 1428
FOLDS = (1, 2, 3, 4, 5)
WIDTH = 2560
SEED = "E509-paired-coordinate-sample-20261206"
ROSTER_SHA = "04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54"
SOURCES = {
    "cm5": {
        "uri": "mlflow-artifacts:/3/b88229631c214c8e8d1161ce5f2ef23b/artifacts/l2_cancer_mask_5_embed_train",
        "inventory_sha256": "fcb9fa3066807588aaf190f6466254d99bbeeb89df3c3b973bb6262a87fb3e2c",
        "listed_bytes": 118_022_738_001,
        "largest_listed_file": 404_983_579,
    },
    "tissue": {
        "uri": "mlflow-artifacts:/3/b11db2e5ec074e1da3c172ea41880c5c/artifacts/l2_tissue_only_mask_embed_train",
        "inventory_sha256": "a29b17b999c7fee06a8c0cb59395725e72d4405ad0816f9ce2b88b51809e9d2e",
        "listed_bytes": 155_335_728_499,
        "largest_listed_file": 423_563_643,
    },
}
PROBE_BYTES = len(FOLDS) * sum(x["largest_listed_file"] for x in SOURCES.values())


def choose_pairs(roster):
    selected, families = [], set()
    for fold in FOLDS:
        eligible = (
            slide
            for slide, row in roster.items()
            if row["split"] == "train"
            and row["fold"] == fold
            and canonical_family(row["record_num"]) not in families
        )
        slide = min(
            eligible, key=lambda x: hashlib.sha256(f"{SEED}:{x}".encode()).digest()
        )
        selected.append(slide)
        families.add(canonical_family(roster[slide]["record_num"]))
    return selected


def verify_inventory(archive, specification, roster):
    listed = archive.files
    train = {slide for slide, row in roster.items() if row["split"] == "train"}
    sizes = [item["bytes"] for item in listed.values()]
    if (
        len(train) != TRAIN_ROWS
        or len(listed) != TRAIN_ROWS + 1
        or listed.keys() & roster.keys() != train
        or any(type(size) is not int or size <= 0 for size in sizes)
        or any(item["name"] != f"{slide}.parquet" for slide, item in listed.items())
        or sum(sizes) != specification["listed_bytes"]
        or max(sizes) != specification["largest_listed_file"]
        or digest(listed) != specification["inventory_sha256"]
    ):
        raise ValueError("Pinned original P1 training inventory changed")


def load_grid(path):
    with pq.ParquetFile(path) as source:
        schema = source.schema_arrow
        if any(schema.names.count(name) != 1 for name in ("x", "y", "embedding")):
            raise ValueError("P1 source does not have the original coordinate columns")
        vector = schema.field("embedding").type
        if (
            not (
                pa.types.is_list(vector)
                or pa.types.is_large_list(vector)
                or pa.types.is_fixed_size_list(vector)
            )
            or vector.value_type != pa.float32()
            or (pa.types.is_fixed_size_list(vector) and vector.list_size != WIDTH)
        ):
            raise ValueError(
                "P1 source does not contain original float32 tile embeddings"
            )
        table = source.read(columns=["x", "y"], use_threads=False)
        xy = coordinates(table, STRIDE_PIXELS, "original P1 training bag")
        if (
            len(xy) != source.metadata.num_rows
            or not len(xy)
            or np.any(xy % STRIDE_PIXELS)
        ):
            raise ValueError(
                "P1 coordinates do not share the absolute original L2 grid"
            )
    return xy // STRIDE_PIXELS


def compare_grids(cm5, tissue):
    result = {
        "cm5_tiles": len(cm5),
        "tissue_tiles": len(tissue),
        "paired_tile_coordinates": len(set(map(tuple, cm5)) & set(map(tuple, tissue))),
        "scales": {},
    }
    for steps in WINDOW_STEPS:
        left, right = (set(map(tuple, xy // steps)) for xy in (cm5, tissue))
        result["scales"][str(steps)] = {
            "cm5_regions": len(left),
            "tissue_regions": len(right),
            "cm5_regions_without_tissue_context": len(left - right),
        }
    return result


def audit(config, output, scratch):
    if (
        set(config) != {"reference_roster", "sources", "paired_slots_sha256"}
        or config["sources"] != SOURCES
    ):
        raise ValueError("Expected the exact P1 sample lock")
    if config["reference_roster"]["sha256"] != ROSTER_SHA:
        raise ValueError("Unexpected P1 training roster checksum")
    roster = load_reference_roster(config)
    selected = choose_pairs(roster)
    if digest(selected) != config["paired_slots_sha256"]:
        raise ValueError("Expected the frozen P1 paired sample")
    archives = {name: Archive.open(spec["uri"]) for name, spec in SOURCES.items()}
    for name, archive in archives.items():
        verify_inventory(archive, SOURCES[name], roster)
    used = sum(
        archive.files[slide]["bytes"]
        for slide in selected
        for archive in archives.values()
    )
    if used > PROBE_BYTES:
        raise ValueError("P1 pair sample exceeds the reviewed byte bound")
    with (
        publish_lock(output),
        TemporaryDirectory(prefix=".e509-", dir=output.parent) as temp,
    ):
        ready = Path(temp) / "result"
        ready.mkdir(mode=0o700)
        pairs = []
        for fold, slide in zip(FOLDS, selected, strict=True):
            grids, sources = {}, {}
            for name, archive in archives.items():
                entry = archive.files[slide]
                try:
                    with _staged_file(
                        archive.uri,
                        archive.directory,
                        entry["name"],
                        entry["bytes"],
                        scratch,
                    ) as path:
                        grids[name] = load_grid(path)
                        sources[name] = {
                            "compressed_bytes": entry["bytes"],
                            "sha256": file_digest(path),
                        }
                except (OSError, ValueError, pa.ArrowException):
                    raise ValueError(
                        f"P1 {name} input verification failed for fold {fold}"
                    ) from None
            pairs.append(
                {"fold": fold, "source_bodies": sources, **compare_grids(**grids)}
            )
        all_matched = all(
            not row["cm5_regions_without_tissue_context"]
            for pair in pairs
            for row in pair["scales"].values()
        )
        report = {
            "experiment": "E509",
            "phase": "paired_source_probe",
            "scope": "development_train_only",
            "paired_sample": len(pairs),
            "listed_sample_bytes": used,
            "all_sampled_regions_have_context": all_matched,
            "source_inventory_sha256": {
                name: spec["inventory_sha256"] for name, spec in SOURCES.items()
            },
            "sample_slots_sha256": config["paired_slots_sha256"],
            "pairs": pairs,
        }
        save_json(ready / "manifest.json", report)
        ready.rename(output)
    return {
        "experiment": "E509",
        "phase": "paired_source_probe",
        "paired_sample": len(pairs),
        "all_sampled_regions_have_context": all_matched,
        "manifest_sha256": file_digest(output / "manifest.json"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "output", "scratch"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    print(
        json.dumps(
            audit(json.loads(args.config.read_bytes()), args.output, args.scratch)
        )
    )


if __name__ == "__main__":
    main()
