"""Cross-encoder stacking and PCA-projection ablation on published L1 CM5 Residual90 encoders (E638).

Compares H-optimus-1 (E563 baseline), Virchow2 (E563 Residual90), and H-optimus-0
(filtered in memory to native residual_overlap > 0.90 on exact matched coordinates)
across standalone ridges, nested weighted multi-kernel ridges, fit-only PCA 256D/512D
projected concatenations, nested score stackers, and pairwise error-overlap / oracle
union tables. Development splits only; test split is never opened.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import (
    file_digest,
    load_membership,
    write_json,
)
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
from scripts.ml.run_l1_mask_pool_ridge import check_file


EXPERIMENT = "E638"
BASELINE = "h1_residual90"
ALPHA = 1.0
DRAWS = 2000
SEED = 20261205
ROSTER_SHA256 = "04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54"
SPLIT_COUNTS = {"train": 1428, "val": 304}
WIDTHS = {"h1_residual90": 1536, "virchow2_residual90": 2560, "h0_residual90": 1536}
REPLAY_TOL = 1e-10
ARCHIVE_URI = re.compile(
    r"mlflow-artifacts:/3/[a-f0-9]{32}/artifacts/(?:[a-zA-Z0-9_-]+/)*([a-zA-Z0-9_-]+)"
)

E563_POOLED_FILES = {
    "h1_residual90": "pooled-h1_residual90.private.npz",
    "virchow2_residual90": "pooled-virchow2_residual90.private.npz",
}


def refuse_test_or_placeholder(uris: dict[str, str]) -> None:
    if set(uris) != {"train", "val"}:
        raise ValueError("Only development train and val splits are permitted")
    for split, uri in uris.items():
        if not isinstance(uri, str) or "<" in uri or ">" in uri:
            raise ValueError(f"Unpublished placeholder URI for {split}: {uri!r}")
        match = ARCHIVE_URI.fullmatch(uri)
        if not match:
            raise ValueError(f"Malformed MLflow URI for {split}: {uri!r}")
        if "test" in match.group(1).lower():
            raise ValueError(f"Test split URI is forbidden: {uri!r}")


def load_e563_pooled(
    e563_spec: dict,
    arm: str,
    ids: np.ndarray,
    mapping_sha: str,
    roster_sha: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Load and cryptographically verify a pre-pooled Residual90 array from E563."""
    root = Path(e563_spec["directory"])
    manifest_path = check_file(
        {"path": str(root / "manifest.json"), "sha256": e563_spec["manifest_sha256"]}
    )
    manifest = json.loads(manifest_path.read_bytes())
    if (
        manifest["experiment"] != "E563"
        or manifest["roster_sha256"] != roster_sha
        or manifest["mapping_sha256"] != mapping_sha
    ):
        raise ValueError("E563 manifest does not bind this roster and mapping")
    filename = E563_POOLED_FILES[arm]
    path = check_file(
        {"path": str(root / filename), "sha256": manifest["artifacts"][filename]}
    )
    with np.load(path, allow_pickle=False) as arrays:
        if set(arrays.files) != {"slide_ids", "counts", "features"}:
            raise ValueError(f"Unexpected arrays in {filename}")
        observed, counts, features = (
            arrays["slide_ids"],
            arrays["counts"],
            arrays["features"],
        )
    width = WIDTHS[arm]
    if (
        not np.array_equal(observed, ids)
        or counts.shape != ids.shape
        or ((counts <= 0) | (counts > 3000)).any()
        or features.shape != (len(ids), width)
        or features.dtype != np.float32
        or not np.isfinite(features).all()
    ):
        raise ValueError(f"E563 pooled matrix {arm} failed alignment or finiteness check")
    return features, counts


def verify_replay(
    label: str, cohort: str, target: np.ndarray, preds: np.ndarray, expected: dict
) -> dict:
    est = point_estimates(target, preds)
    diff = max(
        abs(est["auroc"] - expected["auroc"]),
        abs(est["index_mae"] - expected["index_mae"]),
    )
    if diff > REPLAY_TOL:
        raise ValueError(
            f"Replay check failed for {label} on {cohort}: max abs diff {diff}"
        )
    return {"expected": expected, "observed": {"auroc": est["auroc"], "index_mae": est["index_mae"]}, "max_abs_difference": float(diff)}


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
    # Direct projection vs weighted kernel contrast on H1+V2
    if "h1_v2_pca256_equal_concat" in arm_preds and "h1_v2_nested_kernel" in arm_preds:
        contrasts["h1_v2_pca256_equal_concat_minus_h1_v2_nested_kernel"] = paired_contrast(
            target,
            arm_preds["h1_v2_pca256_equal_concat"],
            arm_preds["h1_v2_nested_kernel"],
            draws,
            "projection_vs_weighted_kernel",
        )
    if "h1_v2_pca512_equal_concat" in arm_preds and "h1_v2_nested_kernel" in arm_preds:
        contrasts["h1_v2_pca512_equal_concat_minus_h1_v2_nested_kernel"] = paired_contrast(
            target,
            arm_preds["h1_v2_pca512_equal_concat"],
            arm_preds["h1_v2_nested_kernel"],
            draws,
            "projection_vs_weighted_kernel",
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
    """Run all standalone, kernel-stacking, PCA-concat, and score-stacking arms."""
    h1, v2, h0 = (
        matrices["h1_residual90"],
        matrices["virchow2_residual90"],
        matrices["h0_residual90"],
    )
    g_h1, g_v2, g_h0 = gram_matrix(h1), gram_matrix(v2), gram_matrix(h0)
    grid_2 = simplex_weight_grid(2)
    grid_3 = simplex_weight_grid(3, step_denom=5)

    oof: dict[str, np.ndarray] = {}
    val: dict[str, np.ndarray] = {}
    selection_meta: dict = {}

    # 1. Standalone encoders
    for name, gram in (
        ("h1_residual90", g_h1),
        ("virchow2_residual90", g_v2),
        ("h0_residual90", g_h0),
    ):
        oof[name] = score_single_oof(gram, target, folds, families, train_idx, ALPHA)
        val[name] = score_single_val(gram, target, families, train_idx, val_idx, ALPHA)

    # 2. Single-encoder PCA controls (isolate projection from stacking)
    for dim in (256, 512):
        oof[f"h1_pca{dim}_only"], val[f"h1_pca{dim}_only"] = score_pca_concat_oof_and_val(
            (h1,), dim, (1.0,), target, folds, families, train_idx, val_idx, ALPHA
        )

    # 3. H1 + Virchow2: weighted kernel ridge, PCA 256/512 concat, score stacker
    oof["h1_v2_nested_kernel"], val["h1_v2_nested_kernel"], selection_meta["h1_v2_nested_kernel"] = (
        nested_kernel_mixture_oof_and_val(
            (g_h1, g_v2), target, folds, families, train_idx, val_idx, grid_2, ALPHA
        )
    )
    for dim in (256, 512):
        oof[f"h1_v2_pca{dim}_equal_concat"], val[f"h1_v2_pca{dim}_equal_concat"] = (
            score_pca_concat_oof_and_val(
                (h1, v2), dim, (0.5, 0.5), target, folds, families, train_idx, val_idx, ALPHA
            )
        )
    oof["h1_v2_score_stack"], val["h1_v2_score_stack"], selection_meta["h1_v2_score_stack"] = (
        nested_score_stacker_oof_and_val(
            (g_h1, g_v2), target, folds, families, train_idx, val_idx, ALPHA
        )
    )

    # 4. H1 + H0: weighted kernel ridge and PCA 256 concat
    oof["h1_h0_nested_kernel"], val["h1_h0_nested_kernel"], selection_meta["h1_h0_nested_kernel"] = (
        nested_kernel_mixture_oof_and_val(
            (g_h1, g_h0), target, folds, families, train_idx, val_idx, grid_2, ALPHA
        )
    )
    oof["h1_h0_pca256_equal_concat"], val["h1_h0_pca256_equal_concat"] = (
        score_pca_concat_oof_and_val(
            (h1, h0), 256, (0.5, 0.5), target, folds, families, train_idx, val_idx, ALPHA
        )
    )

    # 5. Three-encoder stacking: H1 + H0 + Virchow2
    (
        oof["h1_h0_v2_nested_simplex_kernel"],
        val["h1_h0_v2_nested_simplex_kernel"],
        selection_meta["h1_h0_v2_nested_simplex_kernel"],
    ) = nested_kernel_mixture_oof_and_val(
        (g_h1, g_h0, g_v2), target, folds, families, train_idx, val_idx, grid_3, ALPHA
    )
    (
        oof["h1_h0_v2_score_stack"],
        val["h1_h0_v2_score_stack"],
        selection_meta["h1_h0_v2_score_stack"],
    ) = nested_score_stacker_oof_and_val(
        (g_h1, g_h0, g_v2), target, folds, families, train_idx, val_idx, ALPHA
    )

    preds_by_cohort: dict[str, dict[str, np.ndarray]] = {
        "grouped_oof_1428": oof,
        "validation_304": val,
    }

    # 6. Optional secondary transport cohorts (MRXS->TIFF, 2023-24->2025)
    if transport:
        w_h1_v2 = tuple(selection_meta["h1_v2_nested_kernel"]["val_weights"])
        w_h1_h0 = tuple(selection_meta["h1_h0_nested_kernel"]["val_weights"])
        w_3enc = tuple(selection_meta["h1_h0_v2_nested_simplex_kernel"]["val_weights"])
        for tname, (fit_local, held_local) in transport.items():
            fit_global = train_idx[fit_local]
            held_global = train_idx[held_local]
            tpreds = {
                "h1_residual90": fit_single_ridge(g_h1, target, fit_global, held_global, ALPHA),
                "virchow2_residual90": fit_single_ridge(g_v2, target, fit_global, held_global, ALPHA),
                "h0_residual90": fit_single_ridge(g_h0, target, fit_global, held_global, ALPHA),
                "h1_v2_nested_kernel": fit_kernel_ridge((g_h1, g_v2), w_h1_v2, target, fit_global, held_global, ALPHA),
                "h1_v2_pca256_equal_concat": fit_pca_concat_ridge((h1, v2), 256, (0.5, 0.5), target, fit_global, held_global, ALPHA),
                "h1_h0_nested_kernel": fit_kernel_ridge((g_h1, g_h0), w_h1_h0, target, fit_global, held_global, ALPHA),
                "h1_h0_v2_nested_simplex_kernel": fit_kernel_ridge((g_h1, g_h0, g_v2), w_3enc, target, fit_global, held_global, ALPHA),
            }
            preds_by_cohort[tname] = tpreds

    return preds_by_cohort, selection_meta


def run(config: dict, output: Path, scratch: Path, threads: int = 4) -> dict:
    started = perf_counter()
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("Supply a new output directory under the mounted project parent")
    refuse_test_or_placeholder(config["h0_archive"]["uris"])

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
    h0_feat, h0_receipts, h0_coord_digests = pool_residual90_archive(
        config["h0_archive"],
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
                "h0_residual90": h0_feat,
            },
            target,
            folds,
            families,
            train_idx,
            val_idx,
            transport=transport,
        )

    replays = {}
    for arm in ("h1_residual90", "virchow2_residual90"):
        replays[arm] = {
            cohort: verify_replay(
                arm,
                cohort,
                target[train_idx if cohort == "grouped_oof_1428" else val_idx],
                preds_by_cohort[cohort][arm],
                config["witnesses"][cohort][arm],
            )
            for cohort in ("grouped_oof_1428", "validation_304")
        }

    overlap_pairs = (
        ("h1_residual90", "virchow2_residual90"),
        ("h1_residual90", "h0_residual90"),
        ("h0_residual90", "virchow2_residual90"),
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
        "recipe": "L1 CM5 Residual90 mean pooling, fit-only centered energy normalization, ridge alpha 1, nested kernel weights and fit-only PCA 256/512 concat",
        "paired_family_bootstrap_draws": DRAWS,
        "paired_family_bootstrap_seed": SEED,
        "test_inputs": [],
        "e563_replays": replays,
        "h0_archive_receipts": h0_receipts,
        "h0_coordinate_digests": h0_coord_digests,
        "nested_selection": selection_meta,
        "cohorts": cohorts_out,
        "elapsed_seconds": perf_counter() - started,
    }

    with TemporaryDirectory(prefix=".e638-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        np.savez_compressed(
            stage / "pooled-h0_residual90.private.npz",
            slide_ids=ids,
            counts=h1_counts,
            features=h0_feat,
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
