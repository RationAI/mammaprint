"""Reconstruct the archived E636 C=24 interaction arm and score the test split."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import (
    digest,
    file_digest,
    load_membership,
    write_json,
)
from scripts.ml.e595_ridge_core import (
    ARCHIVE_URI,
    POOL_WORKERS,
    TOL,
    WIDTH,
    arm_metrics,
    cross_validation,
    dual_predictions,
    open_archives,
    purged_indices,
    refuse_unpublished,
)
from scripts.ml.panther_core import load_dev_cohort
from scripts.ml.pool_magnification_masks import Archive
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e628_h1_panther_epithelial_fcos import (
    ALPHA_ONE,
    COLUMNS,
    DETECTOR_COLUMNS,
    PARENT_TILES,
    RESIDUAL_COORDINATES,
    RESIDUAL_TILES,
    _mlflow_get,
    extract_clean_bag,
    fetch_fcos_densities,
    subsample_tiles,
    weighted_panther_proto_block,
)
from scripts.ml.run_e636_h1_panther_multiscale_epi_fcos import (
    apply_ols_fcos_interaction,
    fit_multiscale_prototypes,
    gram_ridge_with_fcos_modes,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file


EXPERIMENT = "E642"
ARM = "panther_c24_epi_plus_fcos_inter"
C = 24
OOF = "training-oof.private.npz"
TEST = "test-predictions.private.npz"
TEST_SLIDES = 308


class ReplayMismatchError(ValueError):
    def __init__(self, component: str, differences):
        super().__init__(f"Archived E636 {component} did not replay")
        self.component = component
        self.max_abs_delta = (
            float(np.max(differences)) if np.isfinite(differences).all() else None
        )


def mark(scratch: Path, stage: str) -> None:
    (scratch / "stage").write_text(stage, encoding="utf-8")


def weighted_inputs(archive: Archive, slide: str, scratch: Path):
    vectors, weights, _, xy, parent_tiles = extract_clean_bag(
        archive.table(slide, scratch, list(COLUMNS)), slide
    )
    mean = np.average(vectors, axis=0, weights=weights).astype(np.float32)
    return vectors, weights, mean, xy, parent_tiles


def encode(archive: Archive, slide: str, scratch: Path, model):
    vectors, weights, mean, xy, parent_tiles = weighted_inputs(archive, slide, scratch)
    resp = model.gmm.predict_proba(model.pca.transform(vectors))
    block, _ = weighted_panther_proto_block(vectors, resp, weights)
    return mean, block, len(xy), parent_tiles


def dev_samples(cohort, archives, scratch):
    """Match the original E636 per-slide ordering, tile sample, and spatial replay."""

    def sample(slide):
        archive = archives[cohort.roster[slide]["split"]]
        vectors, _, mean, xy, parent_tiles = weighted_inputs(archive, slide, scratch)
        return mean, subsample_tiles(vectors, slide), xy, parent_tiles

    means = np.empty((len(cohort.ids), WIDTH), dtype=np.float64)
    samples = []
    parent = dict.fromkeys(PARENT_TILES, 0)
    clean = dict.fromkeys(RESIDUAL_TILES, 0)
    coordinates = {split: hashlib.sha256() for split in parent}
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for i, (mean, tiles, xy, count) in enumerate(pool.map(sample, cohort.ids)):
            split = cohort.splits[i]
            means[i] = mean
            samples.append(tiles)
            parent[split] += count
            clean[split] += len(xy)
            coordinates[split].update(np.asarray((len(xy),), dtype="<i8").tobytes())
            coordinates[split].update(np.ascontiguousarray(xy, dtype="<i8").tobytes())
    if (
        parent != PARENT_TILES
        or clean != RESIDUAL_TILES
        or {split: h.hexdigest() for split, h in coordinates.items()}
        != RESIDUAL_COORDINATES
    ):
        raise ValueError("Development tile counts or Residual90 coordinates changed")
    return means, samples


def encode_cohort(ids, splits, archives, scratch, model):
    means = np.empty((len(ids), WIDTH), dtype=np.float64)
    blocks = np.empty((len(ids), C * (1 + WIDTH)), dtype=np.float64)
    clean_total = parent_total = 0

    def bag(row):
        slide, split = row
        return encode(archives[split], slide, scratch, model)

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for i, (mean, block, clean, parent) in enumerate(
            pool.map(bag, zip(ids, splits, strict=True))
        ):
            means[i], blocks[i] = mean, block
            clean_total += clean
            parent_total += parent
    return means, blocks, clean_total, parent_total


def design_gram(means, blocks):
    return means @ means.T + blocks @ blocks.T


def check_replay(actual, expected):
    differences = {name: abs(value - expected[name]) for name, value in actual.items()}
    if any(not np.isfinite(delta) or delta > TOL for delta in differences.values()):
        raise ReplayMismatchError("metrics", list(differences.values()))
    return differences


def check_beta(beta, expected):
    differences = np.abs(np.asarray(beta["interaction"]) - expected)
    if not np.isfinite(differences).all() or np.max(differences) > TOL:
        raise ReplayMismatchError("FCOS interaction coefficients", differences)


def score_development(config, cohort, archives, scratch):
    """Replay original OOF and reconstruct the family-purged validation fit."""
    train, val = cohort.train_idx, cohort.val_idx
    target, families, folds = cohort.target, cohort.families, cohort.folds
    receipts = config["witness"]
    train_density, val_density = fetch_fcos_densities(
        cohort.ids[train], cohort.ids[val], config["fcos"]
    )
    log_density = np.empty(len(cohort.ids), dtype=np.float64)
    log_density[train] = np.log1p(train_density)
    log_density[val] = np.log1p(val_density)
    means, samples = dev_samples(cohort, archives, scratch)
    oof = np.full(len(train), np.nan, dtype=np.float64)

    for fold, fit, held in cross_validation(train, folds, families, target):
        mark(scratch, f"oof-fold-{fold}-fit-prototypes")
        model = fit_multiscale_prototypes(
            np.concatenate([samples[i] for i in fit]), (C,)
        )[C]
        mark(scratch, f"oof-fold-{fold}-encode")
        _, blocks, _, _ = encode_cohort(
            cohort.ids[train], cohort.splits[train], archives, scratch, model
        )
        mark(scratch, f"oof-fold-{fold}-fit-interaction")
        gram = design_gram(means[train], blocks)
        _, _, score, beta = gram_ridge_with_fcos_modes(
            gram,
            None,
            target[train],
            log_density[train],
            families[train],
            folds[train],
            np.searchsorted(train, fit),
            np.searchsorted(train, held),
        )
        mark(scratch, f"oof-fold-{fold}-interaction-check")
        check_beta(beta, receipts["oof_beta"][str(fold)])
        oof[np.searchsorted(train, held)] = score
        del blocks
    if not np.isfinite(oof).all():
        raise ValueError("Incomplete E636 grouped OOF scores")
    mark(scratch, "oof-metrics-check")
    oof_deltas = check_replay(arm_metrics(target[train], oof), receipts["oof_metrics"])

    mark(scratch, "validation-replay")
    fit = purged_indices(families, train, val)
    model = fit_multiscale_prototypes(np.concatenate([samples[i] for i in fit]), (C,))[
        C
    ]
    idx = np.r_[fit, val]
    mark(scratch, "validation-encode")
    _, blocks, _, _ = encode_cohort(
        cohort.ids[idx], cohort.splits[idx], archives, scratch, model
    )
    mark(scratch, "validation-fit-interaction")
    gram = design_gram(means[idx], blocks)
    fit_local, val_local = np.arange(len(fit)), np.arange(len(fit), len(idx))
    val_h1, _, val_score, beta = gram_ridge_with_fcos_modes(
        gram,
        None,
        target[idx],
        log_density[idx],
        families[idx],
        folds[idx],
        fit_local,
        val_local,
    )
    mark(scratch, "validation-replay-check")
    check_beta(beta, receipts["validation_beta"])
    val_deltas = check_replay(
        arm_metrics(target[val], val_score), receipts["validation_metrics"]
    )

    # Retain this exact head for test scoring via its cross Gram against the fit partition.
    h1, dual, intercept, variance = dual_predictions(
        gram, target[idx], fit_local, val_local, ALPHA_ONE
    )
    if not np.allclose(h1[:, 0], val_h1, atol=TOL, rtol=0):
        raise ValueError("Recovered ridge head disagrees with validation replay")
    gram_mean = gram[: len(fit), : len(fit)].mean(axis=0)
    head = (dual[:, 0], intercept, variance, gram_mean, np.asarray(beta["interaction"]))
    return (
        oof,
        {"training_oof": oof_deltas, "validation": val_deltas},
        model,
        fit,
        means[fit],
        blocks[: len(fit)],
        head,
    )


def load_test_density(ids, spec):
    body = _mlflow_get(spec["run_id"], spec["bytes"])
    if hashlib.sha256(body).hexdigest() != spec["sha256"]:
        raise ValueError("FCOS test summary SHA-256 mismatch")
    rows = pq.read_table(io.BytesIO(body), columns=list(DETECTOR_COLUMNS)).to_pylist()
    densities = {}
    allowed = set(ids)
    for row in rows:
        slide = row["slide_id"]
        density, count, area = (row[key] for key in DETECTOR_COLUMNS[2:])
        if (
            row["split"] != "test"
            or slide not in allowed
            or slide in densities
            or type(count) is not int
            or count < 0
            or area is None
            or density is None
            or not np.isfinite(area)
            or area <= 0
            or density != count / area
        ):
            raise ValueError("Invalid FCOS test summary row")
        densities[slide] = density
    if densities.keys() != allowed:
        raise ValueError("FCOS test summary does not cover the frozen test roster")
    return np.array([densities[slide] for slide in ids], dtype=np.float64)


def apply_head(means, blocks, fit_means, fit_blocks, head, density):
    dual, intercept, variance, gram_mean, beta = head
    cross = means @ fit_means.T + blocks @ fit_blocks.T
    h1 = ((cross - gram_mean) / variance) @ dual + intercept
    return apply_ols_fcos_interaction(beta, h1, np.log1p(density))


def run(config: dict, output: Path, scratch: Path) -> dict:
    if output.exists():
        raise FileExistsError("E642 output already exists")
    scratch.mkdir(parents=True, exist_ok=True)
    mark(scratch, "development-inputs")
    cohort = load_dev_cohort(config)
    refuse_unpublished({"h1": config["archive"]})
    archives, archive_receipts = open_archives(config["archive"], cohort.roster)
    if archive_receipts != config["archive"]["inventory"]:
        raise ValueError("E636 development H1 archive inventory changed")
    oof, replay, model, fit, fit_means, fit_blocks, head = score_development(
        config, cohort, archives, scratch
    )

    mark(scratch, "test-inputs")
    mapping = load_membership(check_file(config["data_mapping"]))
    ids = sorted(slide for slide, row in mapping.items() if row.split == "test")
    if len(ids) != TEST_SLIDES or set(ids) & set(cohort.ids):
        raise ValueError("Unexpected frozen test roster")
    test = config["test"]
    uri = test["archive_uri"]
    match = ARCHIVE_URI.fullmatch(uri)
    if match is None or not match[1].endswith("_test"):
        raise ValueError("Expected a published H1 test archive URI")
    archive = Archive.open(uri)
    if archive.files.keys() != set(ids) or any(
        type(row["bytes"]) is not int or row["bytes"] <= 0
        for row in archive.files.values()
    ):
        raise ValueError("H1 test archive does not match the frozen test roster")
    densities = load_test_density(ids, test["fcos"])
    families = {canonical_family(mapping[slide].record_num) for slide in ids}
    overlapping = families & set(cohort.families)
    family_disjoint = np.array(
        [
            canonical_family(mapping[slide].record_num) not in overlapping
            for slide in ids
        ]
    )

    mark(scratch, "test-inference")
    means, blocks, clean, parent = encode_cohort(
        ids, ["test"] * len(ids), {"test": archive}, scratch, model
    )
    if (clean, parent) != (test["kept_tiles"], test["parent_tiles"]):
        raise ValueError("E562 test parent or Residual90 tile count changed")
    predictions = apply_head(means, blocks, fit_means, fit_blocks, head, densities)
    if not np.isfinite(predictions).all():
        raise ValueError("Nonfinite E636 test predictions")

    mark(scratch, "publish")
    result = {
        "experiment": EXPERIMENT,
        "arm": ARM,
        "config_sha256": digest(config),
        "replay_deltas": replay,
        "fit_slides": len(fit),
        "oof_slides": len(oof),
        "test_slides": len(ids),
        "test_family_disjoint_slides": int(family_disjoint.sum()),
        "test_family_overlap_families": len(overlapping),
        "test_parent_tiles": parent,
        "test_residual90_tiles": clean,
        "test_archive_inventory_sha256": digest(archive.files),
        "test_inputs": {"archive_uri": uri, "fcos": test["fcos"]},
        "test_labels_opened": False,
    }
    with TemporaryDirectory(prefix=".e642-", dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir(mode=0o700)
        np.savez_compressed(
            stage / OOF, ids=cohort.ids[cohort.train_idx].astype(str), scores=oof
        )
        np.savez_compressed(
            stage / TEST,
            ids=np.asarray(ids),
            scores=predictions,
            family_disjoint=family_disjoint,
        )
        result["artifacts"] = {name: file_digest(stage / name) for name in (OOF, TEST)}
        write_json(stage / "manifest.json", result)
        stage.rename(output)
    mark(scratch, "done")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        with threadpool_limits(limits=int(os.environ.get("OMP_NUM_THREADS", "4"))):
            result = run(
                json.loads(args.config.read_bytes()), args.output, args.scratch
            )
    except Exception as exc:
        try:
            stage = (args.scratch / "stage").read_text(encoding="utf-8")
        except OSError:
            stage = "startup"
        diagnostic = {
            "experiment": EXPERIMENT,
            "stage": stage,
            "error_type": type(exc).__name__,
        }
        if isinstance(exc, ReplayMismatchError):
            diagnostic.update(component=exc.component, max_abs_delta=exc.max_abs_delta)
        # Exception messages and tracebacks can contain slide identifiers and paths.
        print(json.dumps(diagnostic, sort_keys=True), flush=True)
        raise
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
