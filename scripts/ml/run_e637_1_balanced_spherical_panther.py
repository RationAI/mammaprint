"""E637-1: E637 spherical PANTHER C=24 arms with Euclidean-matched block weights.

E637 summed the mean, abundance and shift Grams of unit-L2 tiles with weight 1.
Unit-L2 tiles shrink the mean and shift Grams by a factor of hundreds and leave
the abundance Gram as it was, so E637 changed the kernel balance together with
the geometry. Here each spherical block is scaled to the fit-fold centred energy
of the matching Euclidean C=24 block.

The alpha=1 ridge divides the summed kernel by its fit-fold centred variance, so
a common factor cancels and only the relative block weights matter. Centred
energies add up, so the balanced kernel also has the Euclidean total and every
block meets the same effective penalty as in the reference.

The E637 arms without a spherical PANTHER kernel are not affected and are not
rerun, except the references. The unbalanced spherical arms replay E637.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import _matrix, _staged_file
from scripts.ml.e595_ridge_core import (
    BLOCK_ROWS,
    COHORTS,
    DRAWS,
    POOL_WORKERS,
    SEED,
    STRONG,
    TOL,
    WIDTH,
    arm_metrics,
    cross_validation,
    draw_digest,
    dual_predictions,
    miss_transitions,
    open_archives,
    paired_contrast,
    purged_indices,
    refuse_unpublished,
    score_cohorts,
)
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.panther_core import (
    PCA_DIM,
    PROTO_SEED,
    SAMPLE_PER_SLIDE,
    PrototypeModel,
    check_embedding_schema,
    fit_prototype_models,
    load_dev_cohort,
    panther_blocks,
)
from scripts.ml.run_e628_h1_panther_epithelial_fcos import (
    ALPHA_ONE,
    fetch_fcos_densities,
)
from scripts.ml.run_e637_h1_panther_geometry_kernels import (
    E621_OOF_TOL,
    E621_VAL_TOL,
    PROTO_C,
    _record_stage,
    blend_centered_kernels,
    centered_kernel_variance,
    cosine_kernel,
    kernel_ridge_with_fcos,
    l2_normalize_rows,
    poly2_kernel,
    rbf_kernel_median_heuristic,
    sample_dual_means_and_tiles,
)


EXPERIMENT = "E637-1"
BLOCKS = ("mean", "pi", "shift")
UNBALANCED = dict.fromkeys(BLOCKS, 1.0)
E637_TOL = 1e-5
SPH, CONTROL, BLEND = (
    "sph_panther_c24",
    "sph_panther_c24_random_control",
    "eucl_plus_sph_panther_c24",
)
SPH_KERNELS = ("sph_panther_c24_lin_plus_rbf", "sph_panther_c24_poly2")
REFERENCE = "eucl_panther_c24"
# These arms are also stacked with FCOS, as in E637.
FCOS_ARMS = (REFERENCE, SPH, BLEND, f"{SPH}_balanced", f"{BLEND}_balanced")
CONTRASTS = (
    ("sph_uniform", "eucl_uniform"),
    (REFERENCE, "eucl_uniform"),
    *((arm, REFERENCE) for arm in (SPH, BLEND, *SPH_KERNELS)),
    *((f"{arm}_balanced", REFERENCE) for arm in (SPH, BLEND, *SPH_KERNELS)),
    *((f"{arm}_balanced", arm) for arm in (SPH, CONTROL, BLEND, *SPH_KERNELS)),
    (f"{SPH}_balanced", "eucl_uniform"),
    (f"{SPH}_balanced", "sph_uniform"),
    (SPH, CONTROL),
    (f"{SPH}_balanced", f"{CONTROL}_balanced"),
    (CONTROL, "sph_uniform"),
    (f"{CONTROL}_balanced", "sph_uniform"),
    *((f"{arm}_plus_fcos", f"{REFERENCE}_plus_fcos") for arm in FCOS_ARMS[1:]),
)


def balance_factors(
    reference: dict[str, np.ndarray], grams: dict[str, np.ndarray], fit_idx: np.ndarray
) -> dict[str, float]:
    """Scale each block to the fit-fold centred energy of its reference block."""
    return {
        name: centered_kernel_variance(reference[name], fit_idx)
        / centered_kernel_variance(grams[name], fit_idx)
        for name in BLOCKS
    }


def weighted_sum(grams: dict[str, np.ndarray], factors: dict[str, float]) -> np.ndarray:
    return (
        factors["mean"] * grams["mean"]
        + factors["pi"] * grams["pi"]
        + factors["shift"] * grams["shift"]
    )


def partition_kernels(
    eucl: dict[str, np.ndarray],
    sph: dict[str, np.ndarray],
    random_shift: np.ndarray,
    fit_idx: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict]:
    """Build the reference and the unbalanced and balanced spherical kernels.

    The control takes the factors of the arm it controls, so the two kernels
    differ only in the permuted tile-to-prototype assignment.
    """
    factors = balance_factors(eucl, sph, fit_idx)
    kernels = {REFERENCE: weighted_sum(eucl, UNBALANCED)}
    for suffix, weights in (("", UNBALANCED), ("_balanced", factors)):
        k_sph = weighted_sum(sph, weights)
        k_rbf, _ = rbf_kernel_median_heuristic(k_sph, fit_idx)
        kernels |= {
            f"{SPH}{suffix}": k_sph,
            f"{CONTROL}{suffix}": weighted_sum(sph | {"shift": random_shift}, weights),
            f"{BLEND}{suffix}": blend_centered_kernels(
                kernels[REFERENCE], k_sph, fit_idx, 0.5
            ),
            f"{SPH_KERNELS[0]}{suffix}": blend_centered_kernels(
                k_sph, k_rbf, fit_idx, weight_b=0.5
            ),
            f"{SPH_KERNELS[1]}{suffix}": poly2_kernel(cosine_kernel(k_sph)),
        }
    energy = {
        name: {b: centered_kernel_variance(grams[b], fit_idx) for b in BLOCKS}
        for name, grams in (("eucl", eucl), ("sph", sph))
    }
    energy["sph"]["random_shift"] = centered_kernel_variance(random_shift, fit_idx)
    return kernels, {"centered_energy": energy, "sph_factors": factors}


def replay_difference(
    metrics: dict, arm: str, expected: dict[str, float], tolerance: float
) -> dict[str, float | bool]:
    difference = {m: abs(metrics[arm][m] - expected[m]) for m in ("auroc", "index_mae")}
    return difference | {"passed": all(d <= tolerance for d in difference.values())}


def check_replay(result: dict) -> None:
    """Refuse a run whose uniform mean differs from E563.

    The E621 and E637 differences are only reported. A prototype fit is not exactly
    repeatable, because k-means adds the partial sums of its threads in the order in
    which they finish. Every contrast here compares arms fitted in the same run.
    """
    for cohort, summary in result["cohorts"].items():
        if not summary["replay_abs_diff"]["E563"]["eucl_uniform"]["passed"]:
            raise ValueError(f"{cohort} eucl_uniform failed the E563 replay")


def summarize_cohort(
    cohort: str,
    target: np.ndarray,
    families: np.ndarray,
    scores: dict[str, np.ndarray],
    witness: dict,
) -> dict:
    if not all(np.isfinite(s).all() for s in scores.values()):
        raise ValueError(f"{cohort} has unscored slides")
    metrics = {arm: arm_metrics(target, s) for arm, s in scores.items()}
    e563 = witness["e563"][cohort]
    e637 = witness["e637"][cohort]
    replay = {
        "E563": {
            "eucl_uniform": replay_difference(
                metrics, "eucl_uniform", e563["arm_metrics"]["h1_residual90"], TOL
            )
        },
        "E621/E632": {
            REFERENCE: replay_difference(
                metrics,
                REFERENCE,
                witness["e621_c24"][cohort],
                E621_OOF_TOL if cohort == "grouped_oof_1428" else E621_VAL_TOL,
            )
        },
        "E637": {
            arm: replay_difference(metrics, arm, e637[arm], E637_TOL)
            for arm in metrics
            if "_balanced" not in arm
        },
    }
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    if draw_digest(draws) != e563["bootstrap_draw_sha256"]:
        raise ValueError(f"{cohort} bootstrap draws differ from E563")
    return {
        "slides": len(target),
        "high_risk": int((target < 0.0).sum()),
        "strong_high_risk": int((target <= -STRONG).sum()),
        "bootstrap_draw_sha256": draw_digest(draws),
        "replay_abs_diff": replay,
        "arm_metrics": metrics,
        "contrasts": {
            f"{cand}_minus_{base}": paired_contrast(
                target, scores[cand], scores[base], draws
            )
            | miss_transitions(target, scores[cand], scores[base])
            for cand, base in CONTRASTS
        },
    }


def _gram(features: np.ndarray) -> np.ndarray:
    x = np.asarray(features, dtype=np.float64)
    return x @ x.T


def run(config: dict, scratch: Path, threads: int = 4) -> dict:
    started = perf_counter()
    _record_stage(scratch, "startup")
    refuse_unpublished({"h1_residual90": config["archive"]})
    cohort = load_dev_cohort(config)
    ids, folds, families = cohort.ids, cohort.folds, cohort.families
    target, train, val = cohort.target, cohort.train_idx, cohort.val_idx
    _record_stage(scratch, "cohort_loaded")

    density = np.empty(len(ids), dtype=np.float64)
    density[train], density[val] = fetch_fcos_densities(
        ids[train], ids[val], config["fcos"]
    )
    log_density = np.log1p(density)
    _record_stage(scratch, "fcos_loaded")

    archives, receipts = open_archives(config["archive"], cohort.roster)
    for scope, expected in config["archive"]["inventory"].items():
        for field in ("uri", "members", "listed_bytes", "inventory_sha256"):
            if receipts[scope][field] != expected[field]:
                raise ValueError(
                    f"{scope} archive {field} differs from pinned E563 receipt"
                )

    def _staged(slide: str):
        archive = archives[cohort.roster[slide]["split"]]
        info = archive.files[slide]
        return _staged_file(
            archive.uri, archive.directory, info["name"], info["bytes"], scratch
        )

    # Pass 1: exact Euclidean + unit-L2 slide means and matched 64-tile subsamples.
    def _pass1(
        slide: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        with _staged(slide) as staged:
            return sample_dual_means_and_tiles(staged, slide, WIDTH, SAMPLE_PER_SLIDE)

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        pooled = list(pool.map(_pass1, [str(s) for s in ids]))
    means = {
        "eucl": np.stack([row[0] for row in pooled]),
        "sph": np.stack([row[1] for row in pooled]),
    }
    samples = {
        "eucl": [row[2] for row in pooled],
        "sph": [row[3] for row in pooled],
    }
    del pooled
    _record_stage(scratch, "pass1_complete")

    with threadpool_limits(limits=threads, user_api="blas"):
        uniform = {
            geom: score_cohorts(means[geom], target, families, folds, train, val)
            for geom in ("eucl", "sph")
        }

    # Fold-honest partitions (5 OOF folds + 1 family-purged val fit).
    partitions = [
        (f"fold_{fold_idx}", train[fit_local], train[held_local])
        for fold_idx, (_, fit_local, held_local) in enumerate(
            cross_validation(
                np.arange(len(train)), folds[train], families[train], target[train]
            )
        )
    ]
    partitions.append(("val_purged", purged_indices(families, train, val), val))

    models: dict[tuple[str, str], PrototypeModel] = {}
    with threadpool_limits(limits=threads, user_api="blas"):
        for part, fit_idx, _ in partitions:
            _record_stage(scratch, f"fit_proto_{part}")
            for geom in ("eucl", "sph"):
                models[part, geom] = fit_prototype_models(
                    np.concatenate([samples[geom][int(i)] for i in fit_idx], axis=0),
                    proto_counts=(PROTO_C,),
                    pca_dim=PCA_DIM,
                    seed=PROTO_SEED,
                )[PROTO_C]
    samples.clear()

    needed = {part: np.union1d(fit, held) for part, fit, held in partitions}
    position = {
        part: {int(s): pos for pos, s in enumerate(rows)}
        for part, rows in needed.items()
    }
    arm_scores: dict[str, dict[str, np.ndarray]] = {
        coh: {"eucl_uniform": uniform["eucl"][coh], "sph_uniform": uniform["sph"][coh]}
        for coh in COHORTS
    }
    cohort_rows = dict(zip(COHORTS, (train, val), strict=True))
    row_of = {
        coh: {int(s): pos for pos, s in enumerate(rows)}
        for coh, rows in cohort_rows.items()
    }
    partition_log: dict[str, list[dict]] = {coh: [] for coh in COHORTS}

    # Disk-backed memmaps on /scratch keep peak RAM low across all 6 partitions.
    block_dir = scratch / "e637_1_blocks"
    block_dir.mkdir(parents=True, exist_ok=True)
    try:
        pi: dict[tuple[str, str], np.ndarray] = {}
        shift: dict[tuple[str, str], np.memmap] = {}
        for part, rows in needed.items():
            for geom in ("eucl", "sph"):
                pi[part, geom] = np.empty((len(rows), PROTO_C), dtype=np.float32)
            for name in ("eucl", "sph", "random"):
                shift[part, name] = np.memmap(
                    block_dir / f"{part}_{name}_shift.f32",
                    dtype=np.float32,
                    mode="w+",
                    shape=(len(rows), PROTO_C * WIDTH),
                )

        _record_stage(scratch, "pass2_stream")

        def _pass2(idx: int) -> None:
            slide = str(ids[idx])
            chunks: list[np.ndarray] = []
            with _staged(slide) as staged, pq.ParquetFile(staged) as source:
                check_embedding_schema(source.schema_arrow, WIDTH)
                for batch in source.iter_batches(
                    batch_size=BLOCK_ROWS, columns=["embedding"], use_threads=False
                ):
                    chunks.append(_matrix(batch["embedding"], WIDTH))
            eucl = np.concatenate(chunks, axis=0)
            sph = l2_normalize_rows(eucl)
            for part, positions in position.items():
                if idx not in positions:
                    continue
                pos = positions[idx]
                # Same permutation seed as the E637 control.
                rand_seed = int.from_bytes(
                    hashlib.sha256(
                        f"{PROTO_SEED}:sph:{part}:{slide}".encode()
                    ).digest()[:8],
                    "little",
                )
                b_e = panther_blocks(eucl, models[part, "eucl"])
                b_s = panther_blocks(sph, models[part, "sph"], random_seed=rand_seed)
                pi[part, "eucl"][pos] = b_e["pi"]
                pi[part, "sph"][pos] = b_s["pi"]
                shift[part, "eucl"][pos] = b_e["shift"]
                shift[part, "sph"][pos] = b_s["shift"]
                shift[part, "random"][pos] = b_s["random_shift"]

        with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
            for _ in pool.map(_pass2, range(len(ids))):
                pass

        with threadpool_limits(limits=threads, user_api="blas"):
            for part, fit_idx, held_idx in partitions:
                _record_stage(scratch, f"score_{part}")
                coh = "validation_304" if part == "val_purged" else "grouped_oof_1428"
                rows = needed[part]
                fit_l = np.array([position[part][int(i)] for i in fit_idx])
                held_l = np.array([position[part][int(i)] for i in held_idx])
                out_rows = [row_of[coh][int(i)] for i in held_idx]
                blocks = {
                    geom: {
                        "mean": _gram(means[geom][rows]),
                        "pi": _gram(pi[part, geom]),
                        "shift": _gram(shift[part, geom]),
                    }
                    for geom in ("eucl", "sph")
                }
                kernels, energy = partition_kernels(
                    blocks["eucl"], blocks["sph"], _gram(shift[part, "random"]), fit_l
                )
                betas: dict[str, list[float]] = {}
                for arm, gram in kernels.items():
                    if arm in FCOS_ARMS:
                        held, stacked, betas[arm] = kernel_ridge_with_fcos(
                            gram,
                            target[rows],
                            log_density[rows],
                            families[rows],
                            folds[rows],
                            fit_l,
                            held_l,
                        )
                        predictions = {arm: held, f"{arm}_plus_fcos": stacked}
                    else:
                        predictions = {
                            arm: dual_predictions(
                                gram, target[rows], fit_l, held_l, ALPHA_ONE
                            )[0][:, 0]
                        }
                    for name, values in predictions.items():
                        arm_scores[coh].setdefault(
                            name, np.full(len(cohort_rows[coh]), np.nan)
                        )[out_rows] = values
                # The GMM variance floor is the other setting with an absolute
                # scale. It stays as in E637, so record how much it adds.
                floor = {}
                for geom in ("eucl", "sph"):
                    gmm = models[part, geom].gmm
                    share = gmm.reg_covar / gmm.covariances_
                    floor[geom] = {
                        "median": float(np.median(share)),
                        "max": float(share.max()),
                    }
                partition_log[coh].append(
                    {
                        "partition": part,
                        **energy,
                        "gmm_variance_floor_share": floor,
                        "fcos_betas": betas,
                    }
                )
    finally:
        shutil.rmtree(block_dir, ignore_errors=True)

    cohorts_out = {
        coh: summarize_cohort(
            coh, target[rows], families[rows], arm_scores[coh], config["witness"]
        )
        | {"partitions": partition_log[coh]}
        for coh, rows in cohort_rows.items()
    }
    _record_stage(scratch, "done")
    return {
        "experiment": EXPERIMENT,
        "proto_c": PROTO_C,
        "pca_dim": PCA_DIM,
        "sample_per_slide": SAMPLE_PER_SLIDE,
        "primary_cohort": "grouped_oof_1428",
        "primary_contrast": f"{SPH}_balanced_minus_{REFERENCE}",
        "archive_inputs": receipts,
        "test_inputs": [],
        "cohorts": cohorts_out,
        "elapsed_seconds": round(perf_counter() - started, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--scratch", required=True)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args()
    os.umask(0o077)
    with threadpool_limits(limits=args.threads):
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        try:
            result = run(config, Path(args.scratch), threads=args.threads)
        except Exception as error:
            # The Job hides stderr because messages can hold slide identifiers.
            frame = traceback.extract_tb(error.__traceback__)[-1]
            place = f"{Path(frame.filename).name}:{frame.lineno}"
            print(f"{type(error).__name__} at {place}", flush=True)
            raise
    # Aggregates only, printed before the check so that a refused run can be read.
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    check_replay(result)


if __name__ == "__main__":
    main()
