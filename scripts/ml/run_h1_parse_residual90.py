"""Fit three matched H1 and PARSE arms on frozen development Residual90 tiles."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import (
    _matrix,
    _staged_file,
    digest,
    file_digest,
    load_membership,
)
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.fit_optimus_l1_benchmark import cross_validation, dual_predictions
from scripts.ml.fit_tiling_values_mask_pools import point_estimates
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import Archive, coordinates
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e551_midnight_encoder_swap import (
    DRAWS,
    ROSTER_SHA256,
    SEED,
    SPLIT_COUNTS,
    advancement,
    paired_contrast,
)
from scripts.ml.run_e553_parse_expression_stack import (
    ALPHA_PRIMARY,
    GENE,
    parse_ridge_predict,
    stack_predict,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file


EXPERIMENT = "MP-H1-PARSE-RESIDUAL90"
H1 = "h1_only"
PARSE = "parse_only"
COMBINED = "h1_plus_parse"
ARMS = (H1, PARSE, COMBINED)
H1_ROOT = "mlflow-artifacts:/3/859fac2062e84837b3c2cbe66d4c165a/artifacts"
PARSE_ROOT = "mlflow-artifacts:/3/27fade765606433e962ec55cf8bff80d/artifacts"
H1_ORIGINAL_METADATA = (
    "mlflow-artifacts:/3/82ac4250c48a47dd936bafc836f30bb4/artifacts/metadata"
)
H1_ORIGINAL_INVENTORY_SHA256 = (
    "f9c328c178e7cf95d0f94ab53761fc2b0e0a273f04ff3ca889596a7585c250b0"
)
RESIDUAL_REFERENCE_ROOT = "mlflow-artifacts:/3/00d04333a34c4fcca0d66f1ecce52316/artifacts/cancer_mask_5_qc_residual90"
H1_ARCHIVES = {
    split: f"{H1_ROOT}/l1_cancer_mask_5_h_optimus_1_embed_{split}"
    for split in SPLIT_COUNTS
}
INVENTORY_PINS = {
    H1_ARCHIVES[
        "train"
    ]: "b3ae5a0c018a553d476ee37264ff95e05374c5d700ee24f3ded88eb5adf16e7f",
    H1_ARCHIVES[
        "val"
    ]: "d64761802e12224978028f6a4e9677e2a09656f5bbf42f425e51d388fb907e6a",
}
PARENT_TILES = {"train": 4_156_719, "val": 874_536}
RESIDUAL_TILES = {"train": 4_132_220, "val": 870_352}
MAPPING_SHA256 = "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"
PARSE_SELECTION_SHA256 = (
    "5c38b300b83646240d56c2de61ddc2d8971624566c65e6961af3fc505f955f5b"
)
SELECTION_DIGEST = "aa2737f2baa1a0377d6fd77a8c368a94ade287b5bbe14ddf3e40663500c5224d"
GENE_SUBSET_PATH = Path("configs/data/features/parse_gene_subset.tsv")
GENE_SUBSET_SHA256 = "3bfd48a371d835028e21d7017fdbf33d41c0e8511ce57f1b7def031a5058a277"
SHA256 = re.compile(r"[0-9a-f]{64}")
SLIDE_STEM = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
WIDTH = 1536
STRIDE = 224
CAP = 3000
H1_ALPHA = 1.0
QUANTILE = 0.9
RESIDUAL_THRESHOLD = 0.90
TRAIN = "grouped_oof_1428"


def gene_subset() -> list[str]:
    path = check_file({"path": GENE_SUBSET_PATH, "sha256": GENE_SUBSET_SHA256})
    lines = [line for line in path.read_text().splitlines() if line and line[0] != "#"]
    genes = [line.partition("\t")[0] for line in lines[1:]]
    if (
        not lines
        or lines[0].split("\t")[:2] != ["symbol", "group"]
        or len(genes) != 66
        or len(set(genes)) != len(genes)
        or not all(GENE.fullmatch(symbol) for symbol in genes)
    ):
        raise ValueError("Invalid pinned PARSE gene subset")
    return genes


def parse_selection(roster, scratch):
    uri = f"{PARSE_ROOT}/selection"
    with _staged_file(uri, None, "manifest.json", None, scratch) as source:
        if file_digest(source) != PARSE_SELECTION_SHA256:
            raise ValueError("Published PARSE selection manifest checksum differs")
        manifest = json.loads(source.read_bytes())
    witness = manifest.pop("digest")
    content = json.dumps(manifest, sort_keys=True, allow_nan=False).encode()
    if witness != SELECTION_DIGEST or hashlib.sha256(content).hexdigest() != witness:
        raise ValueError("Published PARSE selection digest differs")
    rows = {}
    for entry in manifest["slides"]:
        slide = entry["slide_id"]
        if slide not in roster:
            continue
        if (
            slide in rows
            or entry["split"] != roster[slide]["split"]
            or type(entry["tile_count"]) is not int
            or not 1 <= entry["tile_count"] <= CAP
            or not SHA256.fullmatch(entry["selection_digest"])
        ):
            raise ValueError(
                "PARSE selection disagrees with frozen development membership"
            )
        rows[slide] = entry
    if rows.keys() != roster.keys():
        raise ValueError("PARSE selection has incomplete frozen development coverage")
    return rows


def verify_inventory(archive: Archive, slides) -> dict:
    if archive.files.keys() != set(slides) or any(
        info["name"] != f"{slide}.parquet"
        or type(info["bytes"]) is not int
        or info["bytes"] <= 0
        for slide, info in archive.files.items()
    ):
        raise ValueError(
            "The split archive disagrees with frozen development membership"
        )
    checksum = digest(archive.files)
    expected = INVENTORY_PINS.get(archive.uri)
    if expected is not None and checksum != expected:
        raise ValueError("The pinned split archive inventory changed")
    return {
        "uri": archive.uri,
        "inventory_sha256": checksum,
        "listed_bytes": sum(info["bytes"] for info in archive.files.values()),
        "files": len(archive.files),
    }


def original_h1_receipts(selection, scratch):
    with _staged_file(
        H1_ORIGINAL_METADATA, None, "l1_inventory.json", None, scratch
    ) as path:
        if file_digest(path) != H1_ORIGINAL_INVENTORY_SHA256:
            raise ValueError("Original H1 inventory checksum differs")
        original = json.loads(path.read_bytes())
    if original["missing_or_invalid"] or original["unexpected"]:
        raise ValueError("Original H1 production inventory is incomplete")
    receipts = {}
    for slide, entry in selection.items():
        receipt = original["complete"].get(slide)
        if (
            receipt is None
            or receipt["selection_digest"] != entry["selection_digest"]
            or receipt["split"] != entry["split"]
            or receipt["tiles"] != entry["tile_count"]
            or type(receipt["size"]) is not int
            or receipt["size"] <= 0
            or not SHA256.fullmatch(receipt["sha256"])
        ):
            raise ValueError(
                "Original H1 receipt disagrees with the frozen PARSE selection"
            )
        receipts[slide] = receipt
    return receipts


def read_h1(path: Path, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vectors, positions, residual = [], [], []
    columns = ["x", "y", "embedding", "residual_overlap"]
    with pq.ParquetFile(path) as parquet:
        names = parquet.schema_arrow.names
        if parquet.metadata.num_rows != count or any(
            names.count(name) != 1 for name in columns
        ):
            raise ValueError(
                "H1 parent file disagrees with the frozen row or schema contract"
            )
        embedding = parquet.schema_arrow.field("embedding").type
        if not (
            (
                pa.types.is_list(embedding)
                or pa.types.is_large_list(embedding)
                or pa.types.is_fixed_size_list(embedding)
            )
            and embedding.value_type == pa.float32()
        ):
            raise ValueError("H1 parent embeddings must be lists of float32")
        if parquet.schema_arrow.field("residual_overlap").type != pa.float64():
            raise ValueError(
                "H1 residual overlap must use its native float64 precision"
            )
        for batch in parquet.iter_batches(
            batch_size=512, columns=columns, use_threads=False
        ):
            vectors.append(_matrix(batch["embedding"], WIDTH))
            positions.append(batch.select(["x", "y"]))
            residual.append(batch["residual_overlap"].to_numpy(zero_copy_only=False))
    xy = coordinates(pa.Table.from_batches(positions), STRIDE, "H1 parent")
    overlap = np.concatenate(residual)
    if len(xy) != count or len(overlap) != count:
        raise ValueError("H1 coordinates disagree with the frozen parent count")
    if not np.isfinite(overlap).all() or ((overlap < 0) | (overlap > 1)).any():
        raise ValueError("H1 residual overlap must be finite and in [0, 1]")
    return xy, np.concatenate(vectors), overlap > RESIDUAL_THRESHOLD


def pool_expression(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return values.mean(axis=0), np.quantile(values, QUANTILE, axis=0, method="linear")


def read_parse(slide, selection, genes, scratch):
    with _staged_file(
        f"{PARSE_ROOT}/complete", None, f"{slide}.json", None, scratch
    ) as path:
        receipt = json.loads(path.read_bytes())
    if (
        receipt["selection_digest"] != selection["selection_digest"]
        or type(receipt["tiles"]) is not int
        or receipt["tiles"] != selection["tile_count"]
        or receipt["genes"] != genes
        or not SHA256.fullmatch(receipt["sha256"])
    ):
        raise ValueError("PARSE receipt disagrees with the frozen selection")
    columns = ["slide_id", "x", "y", *genes]
    schema = pa.schema(
        [("slide_id", pa.string()), ("x", pa.int64()), ("y", pa.int64())]
        + [(gene, pa.float16()) for gene in genes]
    )
    with _staged_file(
        f"{PARSE_ROOT}/expression", None, f"{slide}.parquet", None, scratch
    ) as path:
        if file_digest(path) != receipt["sha256"]:
            raise ValueError("PARSE tile file checksum differs from its receipt")
        with pq.ParquetFile(path) as parquet:
            if parquet.metadata.num_rows != receipt[
                "tiles"
            ] or not parquet.schema_arrow.equals(schema):
                raise ValueError("PARSE tile file disagrees with its receipt")
            table = parquet.read(columns=columns, use_threads=False)
    if set(table["slide_id"].to_pylist()) != {slide}:
        raise ValueError("PARSE tile rows do not belong to their frozen slide")
    xy = coordinates(table, STRIDE, "PARSE parent")
    values = np.column_stack(
        [table[gene].combine_chunks().to_numpy(zero_copy_only=False) for gene in genes]
    ).astype(np.float64)
    witness = np.asarray([receipt["mean"], receipt["q90"]], dtype=np.float64)
    if (
        len(xy) != receipt["tiles"]
        or witness.shape != (2, len(genes))
        or not np.isfinite(witness).all()
        or not np.isfinite(values).all()
    ):
        raise ValueError("PARSE tiles and receipt pooling must be complete and finite")
    drift = np.max(np.abs(pool_expression(values) - witness), axis=1)
    return xy, values, drift, receipt["sha256"]


def pool_matched(h1_xy, vectors, parse_xy, expression, residual90):
    """Pool both modalities over identical parent coordinates passing Residual90."""
    h1_order = np.lexsort((h1_xy[:, 1], h1_xy[:, 0]))
    parse_order = np.lexsort((parse_xy[:, 1], parse_xy[:, 0]))
    parent = h1_xy[h1_order]
    if not np.array_equal(parent, parse_xy[parse_order]):
        raise ValueError("H1 and PARSE parent coordinates differ")
    clean = residual90[h1_order]
    if not clean.any():
        raise ValueError(
            "A frozen development slide has no shared Residual90 coordinates"
        )
    h1 = vectors[h1_order[clean]].mean(axis=0, dtype=np.float64).astype(np.float32)
    parse = np.concatenate(pool_expression(expression[parse_order[clean]]))
    return h1, parse, parent[clean]


def collect(config: dict, scratch: Path):
    include_validation = config.get("include_validation", False)
    if type(include_validation) is not bool:
        raise ValueError("include_validation must be boolean")
    if (
        config["reference_roster"]["sha256"] != ROSTER_SHA256
        or config["data_mapping"]["sha256"] != MAPPING_SHA256
    ):
        raise ValueError("The roster and mapping must use the original pins")
    roster = load_reference_roster(config)
    mapping = load_membership(check_file(config["data_mapping"]), labels="dev")
    genes = gene_subset()
    splits = ("train", "val") if include_validation else ("train",)
    roster = {slide: row for slide, row in roster.items() if row["split"] in splits}
    for slide, row in roster.items():
        mapped = mapping.get(slide)
        if (
            not SLIDE_STEM.fullmatch(slide)
            or ".." in slide
            or mapped is None
            or mapped.split != row["split"]
            or mapped.record_num != row["record_num"]
            or mapped.target is None
        ):
            raise ValueError("Mapping disagrees with frozen development membership")
    selection = parse_selection(roster, scratch)
    receipts = original_h1_receipts(selection, scratch)
    slides = sorted(roster)
    folds = np.array([roster[slide]["fold"] for slide in slides])
    target = np.array([mapping[slide].target for slide in slides], dtype=np.float64)
    families = np.array(
        [canonical_family(mapping[slide].record_num) for slide in slides]
    )
    h1 = np.empty((len(slides), WIDTH))
    parse = np.empty((len(slides), 2 * len(genes)))
    rows = {}
    custody = {}
    for split in splits:
        split_rows = np.array(
            [i for i, slide in enumerate(slides) if roster[slide]["split"] == split]
        )
        split_slides = [slides[i] for i in split_rows]
        if len(split_slides) != SPLIT_COUNTS[split]:
            raise ValueError("Frozen cohort count changed")
        if split == "train" and set(folds[split_rows]) != set(range(1, 6)):
            raise ValueError("The five original training fold IDs changed")
        rows[split] = split_rows
        encoder = Archive.open(H1_ARCHIVES[split])
        inventory = verify_inventory(encoder, split_slides)
        counts = np.zeros((len(split_slides), 2), dtype=np.int64)
        drift = np.zeros(2)
        parse_hash, clean_hash = hashlib.sha256(), hashlib.sha256()
        for i, (row, slide) in enumerate(zip(split_rows, split_slides, strict=True)):
            entry = selection[slide]
            receipt = receipts[slide]
            info = encoder.files[slide]
            if info["bytes"] != receipt["size"]:
                raise ValueError(
                    "H1 split archive size differs from original production"
                )
            with _staged_file(
                encoder.uri, encoder.directory, info["name"], info["bytes"], scratch
            ) as path:
                if file_digest(path) != receipt["sha256"]:
                    raise ValueError(
                        "H1 split tile file checksum differs from original production"
                    )
                h1_xy, vectors, residual90 = read_h1(path, entry["tile_count"])
            parse_xy, expression, delta, sha256 = read_parse(
                slide, entry, genes, scratch
            )
            h1[row], parse[row], clean_xy = pool_matched(
                h1_xy, vectors, parse_xy, expression, residual90
            )
            counts[i] = len(h1_xy), len(clean_xy)
            drift = np.maximum(drift, delta)
            parse_hash.update(bytes.fromhex(sha256))
            clean_hash.update(np.asarray((len(clean_xy),), dtype="<i8").tobytes())
            clean_hash.update(clean_xy.astype("<i8").tobytes())
        parent, clean = map(int, counts.sum(axis=0))
        if parent != PARENT_TILES[split] or clean != RESIDUAL_TILES[split]:
            raise ValueError("Frozen cohort tile counts changed")
        custody[split] = {
            "slides": len(split_rows),
            "h1_parse_exact_parent_coordinate_sets": len(split_rows),
            "parent_tiles_per_modality": parent,
            "residual90_published_reference_tiles": RESIDUAL_TILES[split],
            "shared_clean_tiles_per_modality": clean,
            "shared_clean_tiles_min_per_slide": int(counts[:, 1].min()),
            "parent_tiles_excluded_by_residual90_membership": parent - clean,
            "h1_split_archive_inventory": inventory,
            "h1_files_verified_against_original_inventory": len(split_rows),
            "verified_parse_file_hashes_sha256": parse_hash.hexdigest(),
            "shared_clean_coordinate_sets_sha256": clean_hash.hexdigest(),
            "parse_parent_float16_repool_max_abs_mean_difference": float(drift[0]),
            "parse_parent_float16_repool_max_abs_q90_difference": float(drift[1]),
        }
    return h1, parse, target, folds, families, rows, custody


def nested_scores(gram, parse, target, folds, families, fit, held):
    def heads(fit_rows, held_rows):
        h1 = dual_predictions(gram, target, fit_rows, held_rows, (H1_ALPHA,))[0][:, 0]
        gene = parse_ridge_predict(parse, target, fit_rows, held_rows, ALPHA_PRIMARY)
        return h1, gene

    inner = np.full((2, len(target)), np.nan)
    for _, fit_rows, held_rows in cross_validation(fit, folds, families, target):
        inner[:, held_rows] = heads(fit_rows, held_rows)
    if not np.isfinite(inner[:, fit]).all():
        raise ValueError("Inner assessments did not cover every fitting row")
    h1, gene = heads(fit, held)
    return {
        H1: stack_predict([inner[0, fit]], [h1], target[fit]),
        PARSE: gene,
        COMBINED: stack_predict(list(inner[:, fit]), [h1, gene], target[fit]),
    }


def report(cohort, target, families, scores, *, draws_count=DRAWS):
    if not all(np.isfinite(scores[arm]).all() for arm in ARMS):
        raise ValueError("An analysis arm did not produce finite scores for every row")
    draws = stratified_record_draws(target >= 0, families, draws_count, SEED)
    contrasts = {}
    for candidate, baseline in ((COMBINED, H1), (PARSE, H1), (COMBINED, PARSE)):
        contrast = paired_contrast(target, scores[candidate], scores[baseline], draws)
        if cohort == TRAIN and (candidate, baseline) == (COMBINED, H1):
            gate = advancement(contrast)
            contrast["advancement"] = gate
            contrast["promotes_combination"] = (
                gate["passes"] and not gate["strong_high_risk_net_increase_flag"]
            )
        contrasts[f"{candidate}_vs_{baseline}"] = contrast
    return {
        "cohort": cohort,
        "slides": len(target),
        "families": len(set(families)),
        "arm_metrics": {arm: point_estimates(target, scores[arm]) for arm in ARMS},
        "contrasts": contrasts,
    }


def evaluate(h1, parse, target, folds, families, rows, *, draws_count=DRAWS):
    with threadpool_limits(limits=4, user_api="blas"):
        gram = h1 @ h1.T
        train = rows["train"]
        oof = {arm: np.full(len(target), np.nan) for arm in ARMS}
        plan = cross_validation(train, folds, families, target)
        for _, fit, held in plan:
            for arm, scores in nested_scores(
                gram, parse, target, folds, families, fit, held
            ).items():
                oof[arm][held] = scores
        cohorts = {
            TRAIN: report(
                TRAIN,
                target[train],
                families[train],
                {arm: scores[train] for arm, scores in oof.items()},
                draws_count=draws_count,
            )
        }
        if "val" in rows:
            val = rows["val"]
            held = val[~np.isin(families[val], families[train])]
            validation = "reused_validation_family_disjoint"
            scores = nested_scores(gram, parse, target, folds, families, train, held)
            cohorts[validation] = report(
                validation,
                target[held],
                families[held],
                scores,
                draws_count=draws_count,
            ) | {
                "archived_validation_slides": len(val),
                "overlapping_family_slides_excluded": len(val) - len(held),
                "fit_slides": len(train),
            }
    return cohorts, [fold for fold, _, _ in plan]


def run(config: dict, scratch: Path) -> dict:
    with TemporaryDirectory(prefix="h1-parse-residual90-", dir=scratch) as work:
        h1, parse, target, folds, families, rows, custody = collect(config, Path(work))
    cohorts, outer_folds = evaluate(h1, parse, target, folds, families, rows)
    return {
        "experiment": EXPERIMENT,
        "primary_cohort": TRAIN,
        "cohorts": cohorts,
        "outer_folds": outer_folds,
        "h1_normalized_alpha": H1_ALPHA,
        "parse_standardized_alpha": ALPHA_PRIMARY,
        "paired_family_bootstrap_draws": DRAWS,
        "paired_family_bootstrap_seed": SEED,
        "tile_policy": "native frozen CM5 residual_overlap strictly greater than 0.90",
        "custody": custody,
        "roster_sha256": ROSTER_SHA256,
        "mapping_sha256": MAPPING_SHA256,
        "h1_original_inventory_uri": f"{H1_ORIGINAL_METADATA}/l1_inventory.json",
        "h1_original_inventory_sha256": H1_ORIGINAL_INVENTORY_SHA256,
        "residual90_published_reference_uri": RESIDUAL_REFERENCE_ROOT,
        "parse_selection_sha256": PARSE_SELECTION_SHA256,
        "parse_selection_digest": SELECTION_DIGEST,
        "parse_genes_sha256": GENE_SUBSET_SHA256,
        "parse_tiles_uri": f"{PARSE_ROOT}/expression",
        "parse_receipts_uri": f"{PARSE_ROOT}/complete",
        "test_tile_files_read": 0,
        "test_labels_parsed": 0,
    }


def main() -> None:
    os.umask(0o077)
    os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"
    logging.disable(logging.CRITICAL)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = run(json.loads(args.config.read_bytes()), args.scratch)
        print(json.dumps(result, allow_nan=False, sort_keys=True), flush=True)
    # Redact all CLI errors, including unanticipated library errors with slide paths.
    except Exception as exc:  # noqa: BLE001
        parser.exit(1, f"Residual90 scorer failed ({type(exc).__name__})\n")


if __name__ == "__main__":
    main()
