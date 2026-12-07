"""Fit the matched H-optimus-1 L1/L2 CM5 tile-budget comparison."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import (
    _matrix,
    _staged_file,
    file_digest,
    write_json,
)
from scripts.ml.audit_e509_p1_pairing import SOURCES, verify_inventory
from scripts.ml.export_h1_mil_validation import family_draws, paired
from scripts.ml.fit_l1_cm5_encoder_fusion import E90_BASELINES, training_targets
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import Archive, coordinates
from scripts.ml.record_families import canonical_family
from scripts.ml.render_l1_cm5_encoder_fusion_job import FILES
from scripts.ml.run_h1_l1_cap_ridge import (
    MAX_TILES,
    SAMPLE_SEED,
    TRAIN_ARCHIVE,
    TRAIN_FAMILIES,
    TRAIN_SLIDES,
    TRAIN_TILES,
    WIDTH,
    bag_means,
    grouped_scores,
    verify_archive,
)


REVISION = "73eae5560d9850d978f7289a1585a91a90dd7cf1"
L2_TILING = (
    "mlflow-artifacts:/3/c65f9ba257da4595837750ede54d4f25/artifacts/mou_2_224_tissue"
)
L2_STRIDE = 112


def l2_means(tissue, cm5, slide):
    cm5_xy = coordinates(cm5, L2_STRIDE, slide)
    tissue_xy = coordinates(tissue, L2_STRIDE, slide)
    order = np.lexsort((cm5_xy[:, 1], cm5_xy[:, 0]))
    rows = pd.MultiIndex.from_arrays(tissue_xy.T).get_indexer(
        pd.MultiIndex.from_arrays(cm5_xy[order].T)
    )
    if not len(rows) or (rows < 0).any():
        raise ValueError(
            "An original CM5 coordinate is missing from H-optimus-1 L2 tissue"
        )
    vectors = _matrix(tissue["embedding"].take(rows).combine_chunks(), WIDTH)
    count = len(vectors)
    full = vectors.mean(axis=0, dtype=np.float64).astype(np.float32)
    if count <= MAX_TILES:
        return full, full, count
    seed = hashlib.sha256(f"{SAMPLE_SEED}:{slide}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(seed, "little"))
    sample = np.sort(rng.choice(count, MAX_TILES, replace=False))
    capped = vectors[sample].mean(axis=0, dtype=np.float64).astype(np.float32)
    return capped, full, count


def verify_shards(root, training):
    settings = (root / "metadata/encoder.json").read_bytes()
    metadata = json.loads(settings)
    if (
        metadata["encoder_revision"] != REVISION
        or metadata["feature_dim"] != WIDTH
        or metadata["precision"] != "fp32"
        or metadata["dataset"] != L2_TILING
    ):
        raise ValueError("Unexpected shared L2 encoder metadata")
    seen = set()
    sources = set()
    receipts = []
    for shard in range(4):
        raw = (root / "shards" / f"shard-{shard}-of-4.json").read_bytes()
        receipt = json.loads(raw)
        slides = set(receipt["embedded"])
        if (
            receipt["shard_index"] != shard
            or receipt["shard_count"] != 4
            or receipt["failures"]
            or len(slides) != len(receipt["embedded"])
            or slides & seen
            or any(
                Path(slide).name != slide
                or int.from_bytes(hashlib.sha256(slide.encode()).digest()[:8], "big")
                % 4
                != shard
                for slide in slides
            )
        ):
            raise ValueError("Expected four complete and disjoint L2 shard receipts")
        seen.update(slides)
        sources.add(receipt["output_dir"])
        receipts.append(hashlib.sha256(raw).hexdigest())
    if (
        len(seen) != 2042
        or not set(training) <= seen
        or len(sources) != 1
        or {path.stem for path in root.glob("*.parquet")} != seen
    ):
        raise ValueError("The L2 shard receipts do not cover the expected slide cohort")
    return {
        "encoder_metadata_sha256": hashlib.sha256(settings).hexdigest(),
        "shard_receipt_sha256": receipts,
    }


def run(args):
    roster = load_reference_roster(
        {
            "reference_roster": {
                "path": str(args.roster),
                "sha256": FILES["reference_roster"][2],
            }
        }
    )
    slides = sorted(slide for slide, row in roster.items() if row["split"] == "train")
    families = np.asarray(
        [canonical_family(roster[slide]["record_num"]) for slide in slides]
    )
    folds = np.asarray([roster[slide]["fold"] for slide in slides])
    if (
        len(slides) != TRAIN_SLIDES
        or len(set(families)) != TRAIN_FAMILIES
        or file_digest(args.mapping) != FILES["data_mapping"][2]
    ):
        raise ValueError("The original training roster or mapping changed")
    targets = training_targets(args.mapping, roster, slides)
    receipts = verify_shards(args.l2_tissue, slides)
    tissue = Archive.open(str(args.l2_tissue))
    cm5 = Archive.open(SOURCES["cm5"]["uri"])
    verify_inventory(cm5, SOURCES["cm5"], roster)
    l1 = Archive.open(TRAIN_ARCHIVE)
    verify_archive(l1, slides)
    means = np.empty((3, len(slides), WIDTH), dtype=np.float32)
    l1_count = l2_count = l2_capped_count = 0
    for row, slide in enumerate(slides):
        source = l1.files[slide]
        with _staged_file(
            l1.uri, l1.directory, source["name"], source["bytes"], args.scratch
        ) as staged:
            _, means[0, row], count = bag_means(staged, slide)
        l1_count += count
        means[1, row], means[2, row], count = l2_means(
            tissue.table(slide, args.scratch, ["x", "y", "embedding"]),
            cm5.table(slide, args.scratch, ["x", "y"]),
            slide,
        )
        l2_count += count
        l2_capped_count += min(MAX_TILES, count)
    if l1_count != TRAIN_TILES or l2_count != 11_436_024:
        raise ValueError("Original L1 or L2 CM5 tile total changed")
    l1_score, capped_score, full_score = [
        grouped_scores(matrix, targets, folds, families) for matrix in means
    ]
    draws = family_draws(targets >= 0, families, 2000, 20261207)
    level = paired(targets, capped_score, l1_score, draws)
    auc, mae, wrong = E90_BASELINES[0]
    if (
        abs(level["baseline_auroc"] - auc) > 1e-10
        or abs(level["baseline_mae"] - mae) > 1e-10
        or level["baseline_wrong_signs"] != wrong
    ):
        raise ValueError("The L1 reference failed exact E90 parity")
    return {
        "training_slides": len(slides),
        "training_families": len(set(families)),
        "l1_tiles": l1_count,
        "l2_capped_tiles": l2_capped_count,
        "l2_full_tiles": l2_count,
        "l2_source": receipts,
        "l2_vs_l1_at_3000": level,
        "uncapped_vs_3000_at_l2": paired(targets, full_score, capped_score, draws),
        "uncapped_l2_vs_3000_l1": paired(targets, full_score, l1_score, draws),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("roster", "mapping", "l2-tissue", "scratch", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.output.exists()
        or not args.output.parent.is_dir()
        or not args.scratch.is_dir()
    ):
        parser.error("Use a new output file and existing output parent and scratch")
    os.umask(0o077)
    with threadpool_limits(limits=4, user_api="blas"):
        write_json(args.output, run(args))


if __name__ == "__main__":
    main()
