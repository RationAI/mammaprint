"""Compare L1 H-optimus-1 CM5 mean ridge at 1,000 and 3,000 tiles."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from preprocessing.slide_statistics import (
    _matrix,
    _staged_file,
    digest,
    file_digest,
    write_json,
)
from scripts.ml.export_h1_mil_validation import family_draws, paired
from scripts.ml.fit_l1_cm5_encoder_fusion import E90_BASELINES, training_targets
from scripts.ml.fit_optimus_l1_benchmark import cross_validation, dual_predictions
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import Archive, coordinates
from scripts.ml.pool_optimus_matched import BLOCK_ROWS, STRIDE
from scripts.ml.record_families import canonical_family


TRAIN_ARCHIVE = (
    "mlflow-artifacts:/3/859fac2062e84837b3c2cbe66d4c165a/artifacts/"
    "l1_cancer_mask_5_h_optimus_1_embed_train"
)
# Same train inventory pinned by the E508 source renderer.
TRAIN_INVENTORY_SHA256 = "b3ae5a0c018a553d476ee37264ff95e05374c5d700ee24f3ded88eb5adf16e7f"
TRAIN_LISTED_BYTES = 26_515_863_281
TRAIN_SLIDES = 1428
TRAIN_FAMILIES = 1413
TRAIN_TILES = 4_156_719
WIDTH = 1536
CAP = 1000
MAX_TILES = 3000
SAMPLE_SEED = 42
ALPHA = np.array([1.0], dtype=np.float64)


def verify_archive(archive: Archive, slides: list[str]) -> None:
    files = archive.files
    if set(files) != set(slides) or any(
        entry["name"] != f"{slide}.parquet"
        or type(entry["bytes"]) is not int
        or entry["bytes"] <= 0
        for slide, entry in files.items()
    ):
        raise ValueError("The published H1 train member set changed")
    if (
        sum(entry["bytes"] for entry in files.values()) != TRAIN_LISTED_BYTES
        or digest(files) != TRAIN_INVENTORY_SHA256
    ):
        raise ValueError("The pinned H1 train inventory changed")


def bag_means(path: Path, slide: str) -> tuple[np.ndarray, np.ndarray, int]:
    vectors = []
    positions = []
    full_sum = np.zeros(WIDTH, dtype=np.float64)
    with pq.ParquetFile(path) as parquet:
        count = parquet.metadata.num_rows
        if not 1 <= count <= MAX_TILES or any(
            parquet.schema_arrow.names.count(name) != 1
            for name in ("x", "y", "embedding")
        ):
            raise ValueError("The bag is outside the pinned L1 tile or column contract")
        embedding = parquet.schema_arrow.field("embedding").type
        if (
            not (
                pa.types.is_list(embedding)
                or pa.types.is_large_list(embedding)
                or pa.types.is_fixed_size_list(embedding)
            )
            or embedding.value_type != pa.float32()
        ):
            raise ValueError("The published embedding field must be a float32 list")
        for batch in parquet.iter_batches(
            batch_size=BLOCK_ROWS, columns=["x", "y", "embedding"], use_threads=False
        ):
            matrix = _matrix(batch["embedding"], WIDTH)
            full_sum += matrix.sum(axis=0, dtype=np.float64)
            vectors.append(matrix)
            positions.append(batch.select(["x", "y"]))
    xy = coordinates(pa.Table.from_batches(positions), STRIDE, "H1 L1 training bag")
    full = (full_sum / count).astype(np.float32)
    if count <= CAP:
        return full, full, count
    order = np.lexsort((xy[:, 1], xy[:, 0]))
    seed = hashlib.sha256(f"{SAMPLE_SEED}:{slide}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(seed, "little"))
    sample = np.sort(rng.choice(count, CAP, replace=False))
    capped = np.concatenate(vectors)[order[sample]].mean(axis=0, dtype=np.float64)
    return capped.astype(np.float32), full, count


def grouped_scores(features, targets, folds, families):
    features = features.astype(np.float64)
    gram = features @ features.T
    scores = np.full(len(targets), np.nan)
    for _, fit, held in cross_validation(np.arange(len(targets)), folds, families, targets):
        scores[held] = dual_predictions(gram, targets, fit, held, ALPHA)[0][:, 0]
    if not np.isfinite(scores).all():
        raise ValueError("OOF scoring omitted training rows")
    return scores


def compare(config: dict, output: Path, scratch: Path) -> dict:
    if output.exists() or not output.parent.is_dir() or not scratch.is_dir():
        raise ValueError(
            "Use a new output directory and existing output parent and scratch"
        )
    roster = load_reference_roster(config)
    slides = sorted(slide for slide, row in roster.items() if row["split"] == "train")
    folds = np.asarray([roster[slide]["fold"] for slide in slides])
    families = np.asarray(
        [canonical_family(roster[slide]["record_num"]) for slide in slides]
    )
    if (
        len(slides) != TRAIN_SLIDES
        or len(set(families)) != TRAIN_FAMILIES
        or set(folds) != set(range(1, 6))
    ):
        raise ValueError("The original training folds changed")
    mapping = Path(config["data_mapping"]["path"])
    if file_digest(mapping) != config["data_mapping"]["sha256"]:
        raise ValueError("The pinned mapping changed")
    targets = training_targets(mapping, roster, slides)
    archive = Archive.open(TRAIN_ARCHIVE)
    verify_archive(archive, slides)
    capped, full = (np.empty((len(slides), WIDTH), dtype=np.float32) for _ in range(2))
    counts = np.empty(len(slides), dtype=np.int64)
    for row, slide in enumerate(slides):
        entry = archive.files[slide]
        with _staged_file(
            archive.uri, archive.directory, entry["name"], entry["bytes"], scratch
        ) as staged:
            capped[row], full[row], counts[row] = bag_means(staged, slide)
    if counts.sum() != TRAIN_TILES:
        raise ValueError("The pinned H1 training tile count changed")
    candidate = grouped_scores(capped, targets, folds, families)
    baseline = grouped_scores(full, targets, folds, families)
    draws = family_draws(targets >= 0, families, 2000, 20261207)
    metrics = paired(targets, candidate, baseline, draws)
    expected_auroc, expected_mae, expected_wrong = E90_BASELINES[0]
    if (
        abs(metrics["baseline_auroc"] - expected_auroc) > 1e-10
        or abs(metrics["baseline_mae"] - expected_mae) > 1e-10
        or metrics["baseline_wrong_signs"] != expected_wrong
    ):
        raise ValueError("The full-bag baseline failed exact E90 aggregate parity")
    result = {
        "scope": "original_training_oof",
        "training_slides": len(slides),
        "normalized_families": len(set(families)),
        "candidate_cap": CAP,
        "baseline_cap": MAX_TILES,
        "candidate_tiles": int(np.minimum(counts, CAP).sum()),
        "baseline_tiles": int(counts.sum()),
        "affected_bags": int((counts > CAP).sum()),
        "normalized_ridge_alpha": float(ALPHA[0]),
        "sampling_seed": SAMPLE_SEED,
        "paired_bootstrap_draws": 2000,
        "archive_inventory_sha256": TRAIN_INVENTORY_SHA256,
        "roster_sha256": config["reference_roster"]["sha256"],
        "mapping_sha256": config["data_mapping"]["sha256"],
        "test_access": False,
        **metrics,
    }
    with TemporaryDirectory(prefix=".h1-cap-", dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir(mode=0o700)
        write_json(bundle / "metrics.json", result)
        bundle.rename(output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    result = compare(json.loads(args.config.read_bytes()), args.output, args.scratch)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
