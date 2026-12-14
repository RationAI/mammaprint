"""Compare full-rank and PCA H-optimus-1/Virchow2 stacks with the E636 C16 model."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import _matrix
from scripts.ml.e595_ridge_core import (
    POOL_WORKERS,
    STRIDE,
    WIDTH,
    arm_metrics,
    check_embedding_schema,
    cohort_draws,
    cross_validation,
    draw_digest,
    miss_transitions,
    open_archives,
    paired_contrast,
    purged_indices,
    refuse_unpublished,
)
from scripts.ml.encoder_stacking_core import gram_matrix, transport_cohort_partitions
from scripts.ml.panther_core import load_dev_cohort
from scripts.ml.pool_magnification_masks import coordinates
from scripts.ml.run_e628_h1_panther_epithelial_fcos import (
    COLUMNS,
    PARENT_TILES,
    PROTO_C,
    RESIDUAL_COORDINATES,
    RESIDUAL_TILES,
    extract_clean_bag,
    fetch_fcos_densities,
    fit_prototype_model,
    subsample_tiles,
    weighted_panther_proto_block,
)
from scripts.ml.run_e632_h1_v2_panther_c24_fcos import combine_energy_balanced_grams
from scripts.ml.run_e636_h1_panther_multiscale_epi_fcos import (
    gram_ridge_with_fcos_modes,
)


EXPERIMENT = "E657"
ENCODERS = {"h1": WIDTH, "v2": 2560}
PCA_RANK = 256
OOF = "grouped_oof_1428"
VALIDATION = "validation_304"
TIFF = "mrxs_fit_tiff_230"
H1 = "h1_c16"
V2 = "v2_c16"
FULL = "h1_v2_c16_full_rank_stack"
PCA = "h1_v2_c16_pca256_stack"
ARMS = (H1, V2, "h1_c16_pca256", "v2_c16_pca256", FULL, PCA)
CONTRASTS = (
    (FULL, H1),
    (FULL, V2),
    (PCA, H1),
    (PCA, FULL),
    (PCA, "h1_c16_pca256"),
    (PCA, "v2_c16_pca256"),
    ("h1_c16_pca256", H1),
    ("v2_c16_pca256", V2),
)


@dataclass(frozen=True)
class Partition:
    cohort: str
    label: str
    rows: np.ndarray
    fit: np.ndarray
    held: np.ndarray


def partitions(cohort, mapping_path):
    train, val = cohort.train_idx, cohort.val_idx
    result = [
        Partition(OOF, str(fold), train, fit, held)
        for fold, fit, held in cross_validation(
            train, cohort.folds, cohort.families, cohort.target
        )
    ]
    val_fit = purged_indices(cohort.families, train, val)
    result.append(
        Partition(
            VALIDATION, "validation", np.concatenate((val_fit, val)), val_fit, val
        )
    )
    transfer = transport_cohort_partitions(
        mapping_path, cohort.ids[train], cohort.families[train]
    )
    fit_local, held_local = transfer[TIFF]
    result.append(Partition(TIFF, "tiff", train, train[fit_local], train[held_local]))
    return result


def read_matched_bag(h1_archive, v2_archive, slide, scratch):
    h1, weights, _, xy, parent_count = extract_clean_bag(
        h1_archive.table(slide, scratch, list(COLUMNS)), slide
    )
    table = v2_archive.table(slide, scratch, ["x", "y", "embedding"])
    check_embedding_schema(table.schema, ENCODERS["v2"])
    v2_xy = coordinates(table, STRIDE, "Virchow2 Residual90 bag")
    order = np.lexsort((v2_xy[:, 1], v2_xy[:, 0]))
    if not np.array_equal(v2_xy[order], xy):
        raise ValueError("Virchow2 tiles differ from the H1 Residual90 coordinates")
    v2 = _matrix(table["embedding"].combine_chunks(), ENCODERS["v2"])[order]
    return (h1, v2), weights, xy, parent_count


def collect_fold_features(cohort, splits, archives, scratch):
    """Fit separate C16 codebooks and pool matched bags in two archive passes."""
    n = len(cohort.ids)
    means = [np.empty((n, width), dtype=np.float32) for width in ENCODERS.values()]
    samples = {}
    parent_counts = dict.fromkeys(("train", "val"), 0)
    clean_counts = dict.fromkeys(parent_counts, 0)
    coordinate_hashes = {split: hashlib.sha256() for split in parent_counts}

    def read(row):
        split = str(cohort.splits[row])
        slide = str(cohort.ids[row])
        return read_matched_bag(
            archives["h1"][split], archives["v2"][split], slide, scratch
        )

    def sample(row):
        vectors, weights, xy, parent_count = read(row)
        slide_means = [
            np.average(matrix, axis=0, weights=weights) for matrix in vectors
        ]
        tiles = (
            [subsample_tiles(matrix, str(cohort.ids[row])) for matrix in vectors]
            if cohort.splits[row] == "train"
            else None
        )
        return slide_means, tiles, xy, parent_count

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for batch in batched(range(n), POOL_WORKERS):
            for row, (slide_means, tiles, xy, parent_count) in zip(
                batch, pool.map(sample, batch), strict=True
            ):
                for matrix, mean in zip(means, slide_means, strict=True):
                    matrix[row] = mean
                if tiles is not None:
                    samples[row] = tiles
                split = str(cohort.splits[row])
                parent_counts[split] += parent_count
                clean_counts[split] += len(xy)
                coordinate_hashes[split].update(
                    np.asarray((len(xy),), dtype="<i8").tobytes()
                )
                coordinate_hashes[split].update(xy.astype("<i8", copy=False).tobytes())
        digests = {
            split: value.hexdigest() for split, value in coordinate_hashes.items()
        }
        if (
            parent_counts != PARENT_TILES
            or clean_counts != RESIDUAL_TILES
            or digests != RESIDUAL_COORDINATES
        ):
            raise ValueError(
                "Matched encoder tiles differ from the E636 Residual90 witness"
            )

        mark(scratch, "fit-c16-codebooks")
        models = [
            [
                fit_prototype_model(
                    np.concatenate([samples[row][encoder] for row in split.fit])
                )
                for encoder in range(len(ENCODERS))
            ]
            for split in splits
        ]
        del samples

        mark(scratch, "encode-c16-bags")
        blocks = [
            [
                np.empty((len(split.rows), PROTO_C * (1 + width)), np.float32)
                for width in ENCODERS.values()
            ]
            for split in splits
        ]
        destinations = [[] for _ in range(n)]
        for index, split in enumerate(splits):
            for position, row in enumerate(split.rows):
                destinations[row].append((index, position))

        def encode(row):
            vectors, weights, _, _ = read(row)
            for index, position in destinations[row]:
                for matrix, model, block in zip(
                    vectors, models[index], blocks[index], strict=True
                ):
                    resp = model.gmm.predict_proba(model.pca.transform(matrix))
                    block[position] = weighted_panther_proto_block(
                        matrix, resp, weights
                    )[0]

        for batch in batched(range(n), POOL_WORKERS):
            list(pool.map(encode, batch))
    return tuple(gram_matrix(matrix) for matrix in means), blocks, digests


def slide_pca_gram(gram, fit, rank):
    """Return the slide-feature PCA Gram via the equivalent fit-only dual PCA."""
    cross = gram[:, fit]
    row_mean = cross.mean(axis=1)
    fit_mean = row_mean[fit]
    cross = cross - row_mean[:, None] - fit_mean[None, :] + fit_mean.mean()
    k = min(rank, len(fit) - 1)
    if k < 1:
        raise ValueError("Slide PCA requires at least two fit slides")
    values, basis = eigh(cross[fit], subset_by_index=(len(fit) - k, len(fit) - 1))
    keep = values > np.finfo(np.float64).eps * len(fit) * values[-1]
    if not keep.any():
        raise ValueError("Slide PCA found no positive-variance direction")
    features = (cross @ basis[:, keep]) / np.sqrt(values[keep])
    return features @ features.T


def score_partition(split, cohort, log_density, mean_grams, prototype_blocks):
    rows = split.rows
    local = np.full(len(cohort.ids), -1, dtype=np.int64)
    local[rows] = np.arange(len(rows))
    fit, held = local[split.fit], local[split.held]
    g_h1, g_v2 = (
        gram[np.ix_(rows, rows)] + gram_matrix(block)
        for gram, block in zip(mean_grams, prototype_blocks, strict=True)
    )
    p_h1, p_v2 = (slide_pca_gram(gram, fit, PCA_RANK) for gram in (g_h1, g_v2))
    grams = dict(
        zip(
            ARMS,
            (
                g_h1,
                g_v2,
                p_h1,
                p_v2,
                combine_energy_balanced_grams(g_h1, g_v2, fit),
                combine_energy_balanced_grams(p_h1, p_v2, fit),
            ),
            strict=True,
        )
    )
    scores = {}
    baseline_beta = None
    for arm, gram in grams.items():
        _, _, prediction, betas = gram_ridge_with_fcos_modes(
            gram,
            None,
            cohort.target[rows],
            log_density[rows],
            cohort.families[rows],
            cohort.folds[rows],
            fit,
            held,
        )
        scores[arm] = prediction
        if arm == H1:
            baseline_beta = betas["interaction"]
    return scores, baseline_beta


def verify_assessment(cohort, target, families, witness):
    draws = cohort_draws(target, families)
    draw_sha = draw_digest(draws)
    if len(target) != witness["slides"]:
        raise ValueError(f"{cohort} assessment population differs from the witness")
    if draw_sha != witness["bootstrap_draw_sha256"]:
        raise ValueError(f"{cohort} paired bootstrap draws changed")
    return draws


def replay_summary(metrics, witness, betas, tolerances):
    """Keep archived replay status explicit alongside within-run paired results."""
    if "h1_metrics" not in witness:
        return {}
    if set(betas) != set(witness["h1_betas"]):
        raise ValueError("H1 replay partitions differ from E636")

    deltas = {
        key: abs(metrics[key] - value) for key, value in witness["h1_metrics"].items()
    }
    beta_deltas = {
        label: float(np.max(np.abs(np.asarray(beta) - witness["h1_betas"][label])))
        for label, beta in betas.items()
    }
    metric_failures = [
        key
        for key, difference in deltas.items()
        if not np.isfinite(difference)
        or difference
        > tolerances["index_mae" if key == "index_mae" else "other_metrics"]
    ]
    beta_failures = [
        label
        for label, difference in beta_deltas.items()
        if not np.isfinite(difference) or difference > tolerances["beta"]
    ]
    return {
        "passed": not (metric_failures or beta_failures),
        "absolute_tolerances": tolerances,
        "expected_metrics": witness["h1_metrics"],
        "metric_absolute_deltas": {
            key: value if np.isfinite(value) else None for key, value in deltas.items()
        },
        "beta_max_absolute_delta_by_partition": {
            key: value if np.isfinite(value) else None
            for key, value in beta_deltas.items()
        },
        "metrics_outside_tolerance": metric_failures,
        "beta_partitions_outside_tolerance": beta_failures,
    }


def summarize(cohort, target, families, scores, witness, betas, tolerances, draws):
    if set(scores) != set(ARMS) or any(
        pred.shape != target.shape or not np.isfinite(pred).all()
        for pred in scores.values()
    ):
        raise ValueError(f"{cohort} assessment population was not scored completely")
    metrics = {arm: arm_metrics(target, pred) for arm, pred in scores.items()}
    replays = replay_summary(metrics[H1], witness, betas, tolerances)
    contrasts = {
        f"{arm}_minus_{baseline}": (
            paired_contrast(target, scores[arm], scores[baseline], draws)
            | miss_transitions(target, scores[arm], scores[baseline])
            | {
                "role": "primary"
                if cohort == OOF and (arm, baseline) == (FULL, H1)
                else "secondary"
            }
        )
        for arm, baseline in CONTRASTS
    }
    return {
        "slides": len(target),
        "families": len(set(families)),
        "bootstrap_draw_sha256": witness["bootstrap_draw_sha256"],
        "e636_replay": replays,
        "arm_metrics": metrics,
        "contrasts": contrasts,
    }


def mark(scratch, stage):
    (scratch / "stage").write_text(stage, encoding="utf-8")


def run(config: dict, scratch: Path) -> dict:
    started = perf_counter()
    scratch.mkdir(parents=True, exist_ok=True)
    mark(scratch, "open-development-inputs")
    sources = config["archives"]
    if set(sources) != set(ENCODERS) or any(
        set(spec["uris"]) != {"train", "val"} for spec in sources.values()
    ):
        raise ValueError("Expected only the two pinned development archives")
    refuse_unpublished(sources)
    cohort = load_dev_cohort(config)
    splits = partitions(cohort, Path(config["data_mapping"]["path"]))
    held_tiff = next(split.held for split in splits if split.cohort == TIFF)
    rows_by_cohort = {
        OOF: cohort.train_idx,
        VALIDATION: cohort.val_idx,
        TIFF: held_tiff,
    }
    draws_by_cohort = {}
    for name, rows in rows_by_cohort.items():
        mark(scratch, f"verify-{name}-assessment")
        draws_by_cohort[name] = verify_assessment(
            name, cohort.target[rows], cohort.families[rows], config["witnesses"][name]
        )
    mark(scratch, "open-development-archives")
    archives, inventories = {}, {}
    for encoder, source in sources.items():
        archives[encoder], inventories[encoder] = open_archives(source, cohort.roster)
        if inventories[encoder] != source["inventory"]:
            raise ValueError(f"{encoder} development archive inventory changed")

    density = np.empty(len(cohort.ids), dtype=np.float64)
    density[cohort.train_idx], density[cohort.val_idx] = fetch_fcos_densities(
        cohort.ids[cohort.train_idx], cohort.ids[cohort.val_idx], config["fcos"]
    )
    log_density = np.log1p(density)
    mark(scratch, "scan-matched-development-bags")
    means, blocks, digests = collect_fold_features(cohort, splits, archives, scratch)
    results = {
        name: {arm: np.full(len(cohort.ids), np.nan) for arm in ARMS}
        for name in (OOF, VALIDATION, TIFF)
    }
    betas = {name: {} for name in results}
    for split, prototype_blocks in zip(splits, blocks, strict=True):
        mark(scratch, f"score-{split.cohort}-{split.label}")
        scores, beta = score_partition(
            split, cohort, log_density, means, prototype_blocks
        )
        for arm, values in scores.items():
            results[split.cohort][arm][split.held] = values
        betas[split.cohort][split.label] = beta

    summaries = {}
    for name, rows in rows_by_cohort.items():
        mark(scratch, f"summarize-{name}")
        summaries[name] = summarize(
            name,
            cohort.target[rows],
            cohort.families[rows],
            {arm: values[rows] for arm, values in results[name].items()},
            config["witnesses"][name],
            betas[name],
            config["replay_tolerances"],
            draws_by_cohort[name],
        )
    replay_passed = all(
        summaries[name]["e636_replay"]["passed"] for name in (OOF, VALIDATION)
    )
    return {
        "experiment": EXPERIMENT,
        "primary_cohort": OOF,
        "primary_contrast": f"{FULL}_minus_{H1}",
        "e636_replay_passed": replay_passed,
        "stack_encoder_weights": [0.5, 0.5],
        "slide_pca_rank_per_encoder": PCA_RANK,
        "archive_inputs": inventories,
        "clean_coordinate_sha256": digests,
        "test_inputs": [],
        "cohorts": summaries,
        "elapsed_seconds": round(perf_counter() - started, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=int(os.environ.get("OMP_NUM_THREADS", "4"))):
        result = run(json.loads(args.config.read_bytes()), args.scratch)
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
