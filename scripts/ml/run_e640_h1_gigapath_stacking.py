"""Partial cross-encoder stacking: H-optimus-1 + Prov-GigaPath (+ Virchow2) on L1 CM5 Residual90 (E640).

Tests whether Prov-GigaPath (ViT-g/14, 1,536d, distinct architecture and pretraining corpus)
adds orthogonal signal to frozen H-optimus-1 via nested weighted multi-kernel ridge and nested
OLS score stacking on identical L1 CM5 Residual90 coordinates, without waiting for the still-running
Midnight-12k/SPECTRA embeddings (which remain queued for E639). Development splits only; test
split is never opened.
"""

from __future__ import annotations

import argparse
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
    draws_digest,
    error_overlap_table,
    fit_kernel_ridge,
    fit_single_ridge,
    gram_matrix,
    nested_kernel_mixture_oof_and_val,
    nested_score_stacker_oof_and_val,
    paired_contrast,
    pool_gigapath_shards,
    score_single_oof,
    score_single_val,
    simplex_weight_grid,
    transport_cohort_partitions,
)
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e638_published_encoder_stacking import (
    ALPHA,
    BASELINE,
    DRAWS,
    ROSTER_SHA256,
    SEED,
    SPLIT_COUNTS,
    load_e563_pooled,
    verify_replay,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file


EXPERIMENT = "E640"
RUN_ID = re.compile(r"^[a-f0-9]{32}$")
SHARD_URI = re.compile(r"^mlflow-artifacts:/3/([a-f0-9]{32})/artifacts$")


def require_published_gigapath(spec: dict) -> None:
    shards = spec.get("shards") or {}
    if set(shards) != {"0", "1", "2", "3"}:
        raise ValueError("E640 requires all 4 published Prov-GigaPath shards (0..3)")
    for sid, base in shards.items():
        if not isinstance(base, str) or "<" in base or ">" in base:
            raise ValueError(f"Unpublished placeholder URI for Prov-GigaPath shard {sid}: {base!r}")
        if not SHARD_URI.fullmatch(base):
            raise ValueError(f"Malformed Prov-GigaPath shard {sid} URI: {base!r}")


def evaluate_cohort(
    cohort: str,
    target: np.ndarray,
    families: np.ndarray,
    arm_preds: dict[str, np.ndarray],
    baseline_arm: str,
    overlap_pairs: tuple[tuple[str, str], ...],
) -> dict:
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    draw_sha = draws_digest(draws)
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
    """Fit standalone, pairwise H1+GigaPath, and 3-encoder H1+GigaPath+V2 stackers."""
    h1 = matrices["h1_residual90"]
    v2 = matrices["virchow2_residual90"]
    gp = matrices["prov_gigapath_residual90"]

    g_h1, g_v2, g_gp = gram_matrix(h1), gram_matrix(v2), gram_matrix(gp)
    grid_2 = simplex_weight_grid(2)
    grid_3 = simplex_weight_grid(3, step_denom=5)

    oof: dict[str, np.ndarray] = {}
    val: dict[str, np.ndarray] = {}
    selection_meta: dict = {}

    for name, gram in (
        ("h1_residual90", g_h1),
        ("virchow2_residual90", g_v2),
        ("prov_gigapath_residual90", g_gp),
    ):
        oof[name] = score_single_oof(gram, target, folds, families, train_idx, ALPHA)
        val[name] = score_single_val(gram, target, families, train_idx, val_idx, ALPHA)

    oof["h1_gigapath_nested_kernel"], val["h1_gigapath_nested_kernel"], selection_meta["h1_gigapath_nested_kernel"] = (
        nested_kernel_mixture_oof_and_val(
            (g_h1, g_gp), target, folds, families, train_idx, val_idx, grid_2, ALPHA
        )
    )
    oof["h1_gigapath_score_stack"], val["h1_gigapath_score_stack"], selection_meta["h1_gigapath_score_stack"] = (
        nested_score_stacker_oof_and_val(
            (g_h1, g_gp), target, folds, families, train_idx, val_idx, ALPHA
        )
    )
    (
        oof["h1_gigapath_v2_nested_simplex_kernel"],
        val["h1_gigapath_v2_nested_simplex_kernel"],
        selection_meta["h1_gigapath_v2_nested_simplex_kernel"],
    ) = nested_kernel_mixture_oof_and_val(
        (g_h1, g_gp, g_v2), target, folds, families, train_idx, val_idx, grid_3, ALPHA
    )
    (
        oof["h1_gigapath_v2_score_stack"],
        val["h1_gigapath_v2_score_stack"],
        selection_meta["h1_gigapath_v2_score_stack"],
    ) = nested_score_stacker_oof_and_val(
        (g_h1, g_gp, g_v2), target, folds, families, train_idx, val_idx, ALPHA
    )

    preds_by_cohort: dict[str, dict[str, np.ndarray]] = {
        "grouped_oof_1428": oof,
        "validation_304": val,
    }

    if transport:
        w_pair = tuple(selection_meta["h1_gigapath_nested_kernel"]["val_weights"])
        w_tri = tuple(selection_meta["h1_gigapath_v2_nested_simplex_kernel"]["val_weights"])
        for tname, (fit_local, held_local) in transport.items():
            fit_g = train_idx[fit_local]
            held_g = train_idx[held_local]
            preds_by_cohort[tname] = {
                "h1_residual90": fit_single_ridge(g_h1, target, fit_g, held_g, ALPHA),
                "virchow2_residual90": fit_single_ridge(g_v2, target, fit_g, held_g, ALPHA),
                "prov_gigapath_residual90": fit_single_ridge(g_gp, target, fit_g, held_g, ALPHA),
                "h1_gigapath_nested_kernel": fit_kernel_ridge(
                    (g_h1, g_gp), w_pair, target, fit_g, held_g, ALPHA
                ),
                "h1_gigapath_v2_nested_simplex_kernel": fit_kernel_ridge(
                    (g_h1, g_gp, g_v2), w_tri, target, fit_g, held_g, ALPHA
                ),
            }

    return preds_by_cohort, selection_meta


def run(config: dict, output: Path, scratch: Path, threads: int = 4) -> dict:
    started = perf_counter()
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("Supply a new output directory under the mounted project parent")
    require_published_gigapath(config["prov_gigapath"])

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
    gp_feat, gp_receipts = pool_gigapath_shards(
        config["prov_gigapath"]["shards"],
        [str(s) for s in ids],
        roster,
        h1_counts,
        config["residual90"],
        scratch,
    )

    transport = transport_cohort_partitions(
        mapping_path, ids[train_idx], families[train_idx], production=True
    )

    with threadpool_limits(limits=threads, user_api="blas"):
        preds_by_cohort, selection_meta = score_all_arms(
            {
                "h1_residual90": h1_feat,
                "virchow2_residual90": v2_feat,
                "prov_gigapath_residual90": gp_feat,
            },
            target,
            folds,
            families,
            train_idx,
            val_idx,
            transport=transport,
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
        ("h1_residual90", "prov_gigapath_residual90"),
        ("h1_residual90", "virchow2_residual90"),
        ("prov_gigapath_residual90", "virchow2_residual90"),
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
        "recipe": "L1 CM5 Residual90 mean pooling, fit-only centered energy normalization, ridge alpha 1, nested weighted multi-kernel ridge and nested OLS score stacker (H1 + Prov-GigaPath + Virchow2)",
        "paired_family_bootstrap_draws": DRAWS,
        "paired_family_bootstrap_seed": SEED,
        "test_inputs": [],
        "e563_replays": replays,
        "prov_gigapath_receipts": gp_receipts,
        "nested_selection": selection_meta,
        "cohorts": cohorts_out,
        "elapsed_seconds": perf_counter() - started,
    }

    with TemporaryDirectory(prefix=".e640-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        np.savez_compressed(
            stage / "pooled-prov_gigapath_residual90.private.npz",
            slide_ids=ids,
            counts=h1_counts,
            features=gp_feat,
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
