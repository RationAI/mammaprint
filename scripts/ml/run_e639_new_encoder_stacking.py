"""Multi-encoder weighted kernel ridge and PCA-projection stacking of new encoders (E639).

Combines H-optimus-1 (E563 baseline) with Prov-GigaPath (E573), Midnight-12k (E549),
and Midnight-12k-SPECTRA (E550) on identical L1 CM5 Residual90 development tiles.
Refuses to run until all three new-encoder dataset cards publish verified MLflow
run IDs (no <run_id> placeholders, no test split URIs).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest, load_membership, write_json
from scripts.ml.e595_ridge_core import point_estimates
from scripts.ml.encoder_stacking_core import (
    error_overlap_table,
    fit_kernel_ridge,
    fit_pca_concat_ridge,
    fit_single_ridge,
    gram_matrix,
    nested_kernel_mixture_oof_and_val,
    nested_score_stacker_oof_and_val,
    paired_contrast,
    pool_gigapath_shards,
    pool_residual90_archive,
    score_pca_concat_oof_and_val,
    score_single_oof,
    score_single_val,
    simplex_weight_grid,
    transport_cohort_partitions,
)
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e638_published_encoder_stacking import (
    ROSTER_SHA256,
    SPLIT_COUNTS,
    load_e563_pooled,
    refuse_test_or_placeholder,
    verify_replay,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file


EXPERIMENT = "E639"
BASELINE = "h1_residual90"
ALPHA = 1.0
DRAWS = 2000
SEED = 20261205
NEW_ENCODERS = ("prov_gigapath", "midnight_12k", "midnight_12k_spectra")
SHARD_URI = re.compile(r"mlflow-artifacts:/3/[a-f0-9]{32}/artifacts")


def refuse_unpublished_new_encoders(config: dict) -> None:
    """Fail closed if any new-encoder archive still contains placeholders or test URIs."""
    giga = config["new_encoders"]["prov_gigapath"]
    shards = giga.get("shards", {})
    if set(shards) != {"0", "1", "2", "3"}:
        raise ValueError("Prov-GigaPath requires exactly 4 shard artifact URIs")
    for shard, uri in shards.items():
        if not isinstance(uri, str) or "<" in uri or not SHARD_URI.fullmatch(uri):
            raise ValueError(f"Prov-GigaPath shard {shard} is unpublished or invalid: {uri!r}")
    for name in ("midnight_12k", "midnight_12k_spectra"):
        refuse_test_or_placeholder(config["new_encoders"][name]["uris"])


def evaluate_cohort(
    cohort: str,
    target: np.ndarray,
    families: np.ndarray,
    arm_preds: dict[str, np.ndarray],
    baseline_arm: str,
    overlap_pairs: tuple[tuple[str, str], ...],
) -> dict:
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    draw_sha = hashlib.sha256(np.ascontiguousarray(draws).tobytes()).hexdigest()
    metrics = {arm: point_estimates(target, pred) for arm, pred in arm_preds.items()}
    contrasts = {}
    for arm, pred in arm_preds.items():
        if arm == baseline_arm:
            continue
        role = "primary_vs_e563" if cohort == "grouped_oof_1428" else f"descriptive_{cohort}"
        contrasts[f"{arm}_minus_{baseline_arm}"] = paired_contrast(
            target, pred, arm_preds[baseline_arm], draws, role
        )
    overlaps = {
        f"{a}__vs__{b}": error_overlap_table(target, arm_preds[a], arm_preds[b])
        for a, b in overlap_pairs
        if a in arm_preds and b in arm_preds
    }
    return {
        "cohort": cohort,
        "slides": int(len(target)),
        "families": int(len(set(families))),
        "bootstrap_draw_sha256": draw_sha,
        "arm_metrics": metrics,
        "contrasts": contrasts,
        "error_overlap": overlaps,
    }


def score_all_arms(
    matrices: dict[str, np.ndarray],
    target: np.ndarray,
    folds: np.ndarray,
    families: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    transport: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[dict[str, dict[str, np.ndarray]], dict]:
    """Evaluate standalone new encoders, pairwise/multi-encoder kernel ridges, PCA concat, and score stackers."""
    grams = {name: gram_matrix(mat) for name, mat in matrices.items()}
    grid_2 = simplex_weight_grid(2)
    grid_3 = simplex_weight_grid(3, step_denom=5)
    grid_4 = simplex_weight_grid(4, step_denom=4)

    oof: dict[str, np.ndarray] = {}
    val: dict[str, np.ndarray] = {}
    selection_meta: dict = {}

    # 1. Standalone baselines and new encoders
    for name, gram in grams.items():
        oof[name] = score_single_oof(gram, target, folds, families, train_idx, ALPHA)
        val[name] = score_single_val(gram, target, families, train_idx, val_idx, ALPHA)

    # 2. Pairwise stacking against H-optimus-1 for each new encoder
    for enc in NEW_ENCODERS:
        k_arm = f"h1_plus_{enc}_nested_kernel"
        oof[k_arm], val[k_arm], selection_meta[k_arm] = nested_kernel_mixture_oof_and_val(
            (grams[BASELINE], grams[enc]),
            target,
            folds,
            families,
            train_idx,
            val_idx,
            grid_2,
            ALPHA,
        )
        s_arm = f"h1_plus_{enc}_score_stack"
        oof[s_arm], val[s_arm], selection_meta[s_arm] = nested_score_stacker_oof_and_val(
            (grams[BASELINE], grams[enc]),
            target,
            folds,
            families,
            train_idx,
            val_idx,
            ALPHA,
        )
        for dim in (256, 512):
            p_arm = f"h1_plus_{enc}_pca{dim}_concat"
            oof[p_arm], val[p_arm] = score_pca_concat_oof_and_val(
                (matrices[BASELINE], matrices[enc]),
                dim,
                (0.5, 0.5),
                target,
                folds,
                families,
                train_idx,
                val_idx,
                ALPHA,
            )

    # 3. Three-encoder & four-encoder joint stacking
    for label, members, grid in (
        ("h1_gigapath_midnight12k_nested_simplex_kernel", (BASELINE, "prov_gigapath", "midnight_12k"), grid_3),
        ("h1_gigapath_midnight_spectra_nested_simplex_kernel", (BASELINE, "prov_gigapath", "midnight_12k_spectra"), grid_3),
        ("all4_h1_gigapath_midnights_nested_simplex_kernel", (BASELINE, *NEW_ENCODERS), grid_4),
    ):
        oof[label], val[label], selection_meta[label] = nested_kernel_mixture_oof_and_val(
            tuple(grams[m] for m in members),
            target,
            folds,
            families,
            train_idx,
            val_idx,
            grid,
            ALPHA,
        )

    oof["all4_h1_gigapath_midnights_score_stack"], val["all4_h1_gigapath_midnights_score_stack"], selection_meta["all4_h1_gigapath_midnights_score_stack"] = (
        nested_score_stacker_oof_and_val(
            tuple(grams[m] for m in (BASELINE, *NEW_ENCODERS)),
            target,
            folds,
            families,
            train_idx,
            val_idx,
            ALPHA,
        )
    )
    oof["all4_h1_gigapath_midnights_pca256_concat"], val["all4_h1_gigapath_midnights_pca256_concat"] = (
        score_pca_concat_oof_and_val(
            tuple(matrices[m] for m in (BASELINE, *NEW_ENCODERS)),
            256,
            (0.25, 0.25, 0.25, 0.25),
            target,
            folds,
            families,
            train_idx,
            val_idx,
            ALPHA,
        )
    )

    preds_by_cohort: dict[str, dict[str, np.ndarray]] = {
        "grouped_oof_1428": oof,
        "validation_304": val,
    }

    # 4. Secondary transport cohorts using val-selected kernel weights
    if transport:
        for tname, (fit_local, held_local) in transport.items():
            fit_global = train_idx[fit_local]
            held_global = train_idx[held_local]
            tpreds = {
                name: fit_single_ridge(gram, target, fit_global, held_global, ALPHA)
                for name, gram in grams.items()
            }
            for enc in NEW_ENCODERS:
                k_arm = f"h1_plus_{enc}_nested_kernel"
                w = tuple(selection_meta[k_arm]["val_weights"])
                tpreds[k_arm] = fit_kernel_ridge(
                    (grams[BASELINE], grams[enc]), w, target, fit_global, held_global, ALPHA
                )
            w4 = tuple(selection_meta["all4_h1_gigapath_midnights_nested_simplex_kernel"]["val_weights"])
            tpreds["all4_h1_gigapath_midnights_nested_simplex_kernel"] = fit_kernel_ridge(
                tuple(grams[m] for m in (BASELINE, *NEW_ENCODERS)),
                w4,
                target,
                fit_global,
                held_global,
                ALPHA,
            )
            tpreds["all4_h1_gigapath_midnights_pca256_concat"] = fit_pca_concat_ridge(
                tuple(matrices[m] for m in (BASELINE, *NEW_ENCODERS)),
                256,
                (0.25, 0.25, 0.25, 0.25),
                target,
                fit_global,
                held_global,
                ALPHA,
            )
            preds_by_cohort[tname] = tpreds

    return preds_by_cohort, selection_meta


def run(config: dict, output: Path, scratch: Path, threads: int = 4) -> dict:
    started = perf_counter()
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("Supply a new output directory under the mounted project parent")
    refuse_unpublished_new_encoders(config)

    roster = load_reference_roster(config)
    if config["reference_roster"]["sha256"] != ROSTER_SHA256:
        raise ValueError("Reference roster SHA-256 differs from frozen lock")
    mapping_path = check_file(config["data_mapping"])
    mapping = load_membership(mapping_path, labels="dev")

    ids = np.array(sorted(roster), dtype=object)
    splits = np.array([roster[s]["split"] for s in ids], dtype=object)
    records = np.array([roster[s]["record_num"] for s in ids], dtype=object)
    folds = np.array([roster[s]["fold"] for s in ids], dtype=np.int64)
    families = np.array([canonical_family(r) for r in records], dtype=object)
    target = np.array([mapping[s].target for s in ids], dtype=np.float64)
    train_idx = np.flatnonzero(splits == "train")
    val_idx = np.flatnonzero(splits == "val")
    if len(train_idx) != SPLIT_COUNTS["train"] or len(val_idx) != SPLIT_COUNTS["val"]:
        raise ValueError("Unexpected development split sizes")

    h1_feat, h1_counts = load_e563_pooled(
        config["e563"], "h1_residual90", ids, config["data_mapping"]["sha256"], ROSTER_SHA256
    )
    v2_feat, v2_counts = load_e563_pooled(
        config["e563"], "virchow2_residual90", ids, config["data_mapping"]["sha256"], ROSTER_SHA256
    )
    if not np.array_equal(h1_counts, v2_counts):
        raise ValueError("E563 H1 and Virchow2 Residual90 tile counts differ")

    scratch.mkdir(parents=True, exist_ok=True)
    order = [str(s) for s in ids]
    giga_feat, giga_receipts = pool_gigapath_shards(
        config["new_encoders"]["prov_gigapath"]["shards"],
        order,
        roster,
        h1_counts,
        config["coordinates"],
        scratch / "prov_gigapath",
    )
    midnight_feats, midnight_receipts, midnight_digests = {}, {}, {}
    for name in ("midnight_12k", "midnight_12k_spectra"):
        midnight_feats[name], midnight_receipts[name], midnight_digests[name] = pool_residual90_archive(
            config["new_encoders"][name],
            order,
            roster,
            h1_counts,
            config["residual90"],
            scratch / name,
        )

    transport = transport_cohort_partitions(
        mapping_path, ids[train_idx], families[train_idx], production=True
    )
    matrices = {
        "h1_residual90": h1_feat,
        "virchow2_residual90": v2_feat,
        "prov_gigapath": giga_feat,
        "midnight_12k": midnight_feats["midnight_12k"],
        "midnight_12k_spectra": midnight_feats["midnight_12k_spectra"],
    }

    with threadpool_limits(limits=threads, user_api="blas"):
        preds_by_cohort, selection_meta = score_all_arms(
            matrices, target, folds, families, train_idx, val_idx, transport=transport
        )

    replays = {
        arm: {
            cohort: verify_replay(
                arm,
                cohort,
                target[train_idx if cohort == "grouped_oof_1428" else val_idx],
                preds_by_cohort[cohort][arm],
                config["witnesses"][cohort][arm],
            )
            for cohort in ("grouped_oof_1428", "validation_304")
        }
        for arm in ("h1_residual90", "virchow2_residual90")
    }

    overlap_pairs = (
        ("h1_residual90", "prov_gigapath"),
        ("h1_residual90", "midnight_12k"),
        ("h1_residual90", "midnight_12k_spectra"),
        ("h1_residual90", "virchow2_residual90"),
        ("prov_gigapath", "midnight_12k"),
        ("prov_gigapath", "midnight_12k_spectra"),
        ("midnight_12k", "midnight_12k_spectra"),
    )
    cohort_context = {
        "grouped_oof_1428": (target[train_idx], families[train_idx]),
        "validation_304": (target[val_idx], families[val_idx]),
        **{
            tname: (target[train_idx[held_local]], families[train_idx[held_local]])
            for tname, (_, held_local) in transport.items()
        },
    }
    cohorts_out = {
        cname: evaluate_cohort(
            cname,
            cohort_context[cname][0],
            cohort_context[cname][1],
            preds_by_cohort[cname],
            BASELINE,
            overlap_pairs,
        )
        for cname in preds_by_cohort
    }

    aggregate = {
        "experiment": EXPERIMENT,
        "baseline_arm": BASELINE,
        "primary_cohort": "grouped_oof_1428",
        "recipe": "L1 CM5 Residual90 mean pooling, fit-only centered energy normalization, ridge alpha 1, pairwise & multi-encoder nested kernel ridges, fit-only PCA 256/512 concat, and score stackers",
        "paired_family_bootstrap_draws": DRAWS,
        "paired_family_bootstrap_seed": SEED,
        "test_inputs": [],
        "e563_replays": replays,
        "prov_gigapath_receipts": giga_receipts,
        "midnight_receipts": midnight_receipts,
        "midnight_coordinate_digests": midnight_digests,
        "nested_selection": selection_meta,
        "cohorts": cohorts_out,
        "elapsed_seconds": perf_counter() - started,
    }

    with TemporaryDirectory(prefix=".e639-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        for name in NEW_ENCODERS:
            np.savez_compressed(
                stage / f"pooled-{name}_residual90.private.npz",
                slide_ids=ids,
                counts=h1_counts,
                features=matrices[name],
            )
        np.savez_compressed(
            stage / "predictions.private.npz",
            train_ids=ids[train_idx],
            val_ids=ids[val_idx],
            **{
                f"{cohort}__{arm}": scores
                for cohort, arms in preds_by_cohort.items()
                for arm, scores in arms.items()
            },
        )
        write_json(stage / "aggregate.json", aggregate)
        write_json(
            stage / "manifest.json",
            {
                "experiment": EXPERIMENT,
                "roster_sha256": ROSTER_SHA256,
                "mapping_sha256": config["data_mapping"]["sha256"],
                "e563_manifest_sha256": config["e563"]["manifest_sha256"],
                "artifacts": {p.name: file_digest(p) for p in sorted(stage.iterdir())},
            },
        )
        stage.rename(output)
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args()
    os.umask(0o077)
    aggregate = run(
        json.loads(args.config.read_bytes()), args.output, args.scratch, args.threads
    )
    print(json.dumps(aggregate, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
