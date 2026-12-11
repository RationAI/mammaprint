"""Fold-honest MRXS/TIFF file-format alignment on H-optimus-1 residual90 means (E627).

Reads E563's cached ``pooled-h1_residual90.private.npz`` and the pinned
development mapping (verified against the E492/E590 format locks). Replays
E563 to 1e-10 before evaluating label-free, fit-only domain alignment arms:

1. ``e563_baseline``: exact E563 normalized alpha-1 ridge (replay witness).
2. ``format_mean_align``: shift TIFF slide means to the fit-fold MRXS mean.
3. ``format_mean_std_align``: per-dimension mean + shrunk variance alignment.
4. ``format_coral_pca64``: shrunk CORAL covariance alignment in fit-only PCA(64)
   subspace plus exact mean shift in the orthogonal complement.
5. ``format_score_offset``: scalar TIFF calibration offset fitted on fit-fold
   E563 residuals (tests 1D bias vs high-dimensional feature shift).
6. ``format_permuted_control``: matched negative control applying
   ``format_mean_align`` to within-fold permuted format labels (exact counts).

Reports overall grouped training OOF (1,428 slides) and descriptive validation
(304 slides) metrics and paired family-bootstrap 95% CIs, PLUS stratified MRXS
and TIFF AUROC/MAE to directly test closing E590's +0.022 TIFF MAE gap.
The test split is never opened and no slide identifier is emitted.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import load_membership
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.fit_optimus_l1_benchmark import cross_validation, dual_predictions
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.record_families import canonical_family
from scripts.ml.run_l2_cm5_soft_sign import purged_indices
from scripts.ml.run_e563_h1_residual90_ridge import (
    DRAWS,
    ROSTER_SHA256,
    SEED,
    SPLIT_COUNTS,
    STRONG,
    TOL,
    arm_metrics,
    draw_digest,
    paired_contrast,
    score_cohorts,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file


EXPERIMENT = "E627"
MAPPING_SHA256 = "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"
POOL_NAME = "pooled-h1_residual90.private.npz"
FORMATS = ("mrxs", "tiff")
FORMAT_ROOTS = {
    ".mrxs": PurePosixPath("/mnt/data/MOU/breast/mammaprint"),
    ".tiff": PurePosixPath("/mnt/projects/quality_control/resampled_mammaprint"),
}
FORMAT_SHA = "baa15ae845c9d20b6891d317655100330a974c605a447522e71fee57ac52aea3"
FORMAT_COUNTS = {"mrxs": 1198, "tiff": 230}
ALPHA = np.array([1.0], dtype=np.float64)
VAL_FORMAT_SHA = "92ce0c23f551e90086022982d30ee517b0096016643bc117d9ead42a097c97fa"
VAL_FORMAT_COUNTS = {"mrxs": 255, "tiff": 49}
CORAL_RANK = 64
CORAL_SHRINK = 0.05
VAR_SHRINK = 0.10
PERM_SEED = 20261211


def array_digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def slide_formats(mapping_path: Path, roster: dict, ids: np.ndarray) -> np.ndarray:
    """Resolve file format from the pinned development mapping (E492/E590 roots)."""
    wanted = set(ids)
    observed: dict[str, str] = {}
    with open(mapping_path, newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["split"] not in SPLIT_COUNTS:
                continue
            path = PurePosixPath(row["path"])
            if path.stem not in wanted:
                continue
            ext = path.suffix.casefold()
            if roster[path.stem]["split"] != row["split"] or path.stem in observed:
                raise ValueError("Ambiguous development format record")
            if path.parent != FORMAT_ROOTS.get(ext):
                raise ValueError("Development format path outside E492 roots")
            observed[path.stem] = ext[1:]
    if set(observed) != wanted:
        raise ValueError("Missing development format record")
    return np.asarray([observed[slide] for slide in ids], dtype="<U4")


def load_e563_pool(
    spec: dict, witness: dict, ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, str]]:
    """Read and verify E563 cached slide-mean embeddings bound by manifest SHA-256."""
    if spec["manifest"]["sha256"] != witness["manifest_sha256"]:
        raise ValueError("E563 manifest pin differs from witness")
    manifest = json.loads(check_file(spec["manifest"]).read_bytes())
    artifacts = manifest["artifacts"]
    if (
        manifest["experiment"] != "E563"
        or manifest["roster_sha256"] != ROSTER_SHA256
        or manifest["mapping_sha256"] != MAPPING_SHA256
        or manifest["head_sha256"] != witness["head_sha256"]
        or artifacts.get("reference-head.npz") != witness["head_sha256"]
    ):
        raise ValueError("E563 manifest does not bind this roster and head")
    pool_path = check_file({"path": spec["pool"]["path"], "sha256": artifacts[POOL_NAME]})
    with np.load(pool_path, allow_pickle=False) as arrays:
        if set(arrays.files) != {"slide_ids", "counts", "features"}:
            raise ValueError("Unexpected E563 pool arrays")
        observed = arrays["slide_ids"]
        counts = arrays["counts"]
        features = arrays["features"]
    if observed.shape != ids.shape or not np.array_equal(observed, ids):
        raise ValueError("E563 pool slide order differs from development roster")
    if features.shape != (len(ids), 1536) or not np.isfinite(features).all():
        raise ValueError("Unexpected E563 pool features shape or non-finite values")
    return (
        features.astype(np.float64, copy=False),
        counts.astype(np.int64, copy=False),
        {
            "e563_manifest_sha256": witness["manifest_sha256"],
            "e563_head_sha256": witness["head_sha256"],
            "e563_pool_sha256": artifacts[POOL_NAME],
        },
    )


def _sym_matrix_power(mat: np.ndarray, power: float) -> np.ndarray:
    """Symmetric positive-definite matrix power via eigendecomposition."""
    evals, evecs = np.linalg.eigh(0.5 * (mat + mat.T))
    evals = np.maximum(evals, 1e-12)
    return (evecs * (evals**power)) @ evecs.T


def fit_and_apply_alignment(
    x_fit: np.ndarray,
    fmt_fit: np.ndarray,
    x_held: np.ndarray,
    fmt_held: np.ndarray,
    method: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Fit label-free TIFF->MRXS alignment on fit fold and transform fit+held."""
    mrxs_fit = fmt_fit == "mrxs"
    tiff_fit = fmt_fit == "tiff"
    tiff_held = fmt_held == "tiff"
    if not mrxs_fit.any() or not tiff_fit.any():
        raise ValueError("Fit partition must contain both MRXS and TIFF slides")

    xf = np.asarray(x_fit, dtype=np.float64).copy()
    xh = np.asarray(x_held, dtype=np.float64).copy()
    mu_m = xf[mrxs_fit].mean(axis=0)
    mu_t = xf[tiff_fit].mean(axis=0)
    delta_mu = mu_m - mu_t
    rms_all = float(np.sqrt(np.mean(np.sum((xf - xf.mean(axis=0)) ** 2, axis=1))))
    diag = {
        "mean_shift_l2": float(np.linalg.norm(delta_mu)),
        "mean_shift_over_rms": float(np.linalg.norm(delta_mu) / max(rms_all, 1e-12)),
        "fit_mrxs_count": int(mrxs_fit.sum()),
        "fit_tiff_count": int(tiff_fit.sum()),
    }

    if method == "mean":
        xf[tiff_fit] += delta_mu
        if tiff_held.any():
            xh[tiff_held] += delta_mu
        return xf, xh, diag

    if method == "mean_std":
        var_m = xf[mrxs_fit].var(axis=0)
        var_t = xf[tiff_fit].var(axis=0)
        floor = VAR_SHRINK * float(np.mean(var_m))
        scale = np.sqrt((var_m + floor) / (var_t + floor))
        xf[tiff_fit] = (xf[tiff_fit] - mu_t) * scale + mu_m
        if tiff_held.any():
            xh[tiff_held] = (xh[tiff_held] - mu_t) * scale + mu_m
        diag["scale_min"] = float(scale.min())
        diag["scale_max"] = float(scale.max())
        diag["scale_median"] = float(np.median(scale))
        return xf, xh, diag

    if method == "coral_pca64":
        centered_m = xf[mrxs_fit] - mu_m
        _, _, vt = np.linalg.svd(centered_m, full_matrices=False)
        k = min(CORAL_RANK, vt.shape[0], int(tiff_fit.sum()) - 1)
        basis = vt[:k].T  # (d, k)
        proj_m = centered_m @ basis
        proj_t = (xf[tiff_fit] - mu_t) @ basis
        cov_m = (proj_m.T @ proj_m) / max(len(proj_m) - 1, 1)
        cov_t = (proj_t.T @ proj_t) / max(len(proj_t) - 1, 1)
        reg = CORAL_SHRINK * float(np.trace(cov_m) / k)
        eye = np.eye(k, dtype=np.float64)
        coral_map = _sym_matrix_power(cov_t + reg * eye, -0.5) @ _sym_matrix_power(
            cov_m + reg * eye, 0.5
        )
        # Map x_t -> mu_m + (x_t - mu_t) + ((x_t - mu_t) @ U) @ (M - I) @ U^T
        delta_map = coral_map - eye
        for arr, mask in ((xf, tiff_fit), (xh, tiff_held)):
            if mask.any():
                c_t = arr[mask] - mu_t
                arr[mask] = mu_m + c_t + ((c_t @ basis) @ delta_map) @ basis.T
        diag["coral_rank"] = int(k)
        diag["coral_map_fro_diff"] = float(np.linalg.norm(delta_map, ord="fro"))
        return xf, xh, diag

    raise ValueError(f"Unknown alignment method: {method}")


def ridge_predict_partition(
    x_fit: np.ndarray, y_fit: np.ndarray, x_held: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fit E563 normalized alpha-1 ridge on (x_fit, y_fit); return (fit_pred, held_pred)."""
    combined = np.vstack([x_fit, x_held]).astype(np.float64, copy=False)
    gram = combined @ combined.T
    n_fit = len(x_fit)
    fit_idx = np.arange(n_fit)
    held_idx = np.arange(n_fit, len(combined))
    y_all = np.concatenate([y_fit, np.zeros(len(x_held), dtype=np.float64)])
    held_pred, _, _, _ = dual_predictions(gram, y_all, fit_idx, held_idx, ALPHA)
    fit_pred, _, _, _ = dual_predictions(gram, y_all, fit_idx, fit_idx, ALPHA)
    return fit_pred[:, 0], held_pred[:, 0]


def score_partition_arms(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    fmt_fit: np.ndarray,
    x_held: np.ndarray,
    fmt_held: np.ndarray,
    perm_rng: np.random.Generator,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    """Score all format-alignment arms on one (fit, held) partition."""
    preds: dict[str, np.ndarray] = {}
    diags: dict[str, dict[str, float]] = {}

    # Scalar score-offset arm from unaligned E563 fit residuals.
    base_fit_pred, base_held_pred = ridge_predict_partition(x_fit, y_fit, x_held)
    resid = y_fit - base_fit_pred
    tiff_shift = float(resid[fmt_fit == "tiff"].mean() - resid[fmt_fit == "mrxs"].mean())
    offset_pred = base_held_pred.copy()
    offset_pred[fmt_held == "tiff"] += tiff_shift
    preds["format_score_offset"] = offset_pred
    diags["format_score_offset"] = {"fit_tiff_minus_mrxs_residual": tiff_shift}

    for arm_name, method in (
        ("format_mean_align", "mean"),
        ("format_mean_std_align", "mean_std"),
        ("format_coral_pca64", "coral_pca64"),
    ):
        xf, xh, diag = fit_and_apply_alignment(x_fit, fmt_fit, x_held, fmt_held, method)
        _, held_pred = ridge_predict_partition(xf, y_fit, xh)
        preds[arm_name] = held_pred
        diags[arm_name] = diag

    # Matched negative control: permute format labels within fit and held separately.
    perm_fit = fmt_fit[perm_rng.permutation(len(fmt_fit))]
    perm_held = fmt_held[perm_rng.permutation(len(fmt_held))]
    xf_p, xh_p, diag_p = fit_and_apply_alignment(
        x_fit, perm_fit, x_held, perm_held, "mean"
    )
    _, held_pred_p = ridge_predict_partition(xf_p, y_fit, xh_p)
    preds["format_permuted_control"] = held_pred_p
    diags["format_permuted_control"] = diag_p
    return preds, diags


def summarize_stratum(
    target: np.ndarray,
    families: np.ndarray,
    scores: dict[str, np.ndarray],
    mask: np.ndarray,
) -> dict:
    """Metrics and paired contrasts restricted to one format stratum."""
    y_s = target[mask]
    f_s = families[mask]
    draws = stratified_record_draws(y_s >= 0, f_s, DRAWS, SEED)
    metrics = {arm: arm_metrics(y_s, s[mask]) for arm, s in scores.items()}
    contrasts = {
        f"{arm}_minus_e563_baseline": paired_contrast(
            y_s, scores[arm][mask], scores["e563_baseline"][mask], draws
        )
        for arm in scores
        if arm != "e563_baseline"
    }
    return {
        "slides": int(mask.sum()),
        "families": len(set(f_s)),
        "arm_metrics": metrics,
        "contrasts": contrasts,
    }


def summarize_cohort(
    cohort: str,
    target: np.ndarray,
    families: np.ndarray,
    formats: np.ndarray,
    scores: dict[str, np.ndarray],
    expected_baseline: dict[str, float],
    expected_draw_sha: str,
    diagnostics: list[dict],
) -> dict:
    metrics = {arm: arm_metrics(target, s) for arm, s in scores.items()}
    replay = {
        m: abs(metrics["e563_baseline"][m] - expected_baseline[m])
        for m in ("auroc", "index_mae")
    }
    if not all(delta <= TOL for delta in replay.values()):
        raise ValueError(f"{cohort} failed E563 replay witness: {replay}")
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    if draw_digest(draws) != expected_draw_sha:
        raise ValueError(f"{cohort} bootstrap draws differ from E563")
    high_risk = target <= -STRONG

    def _contrast(cand: str, base: str) -> dict:
        base_miss = scores[base] >= 0
        cand_miss = scores[cand] >= 0
        return paired_contrast(target, scores[cand], scores[base], draws) | {
            "strong_high_risk_misses_corrected": int(
                (high_risk & base_miss & ~cand_miss).sum()
            ),
            "strong_high_risk_misses_introduced": int(
                (high_risk & ~base_miss & cand_miss).sum()
            ),
        }

    contrasts = {
        f"{arm}_minus_e563_baseline": _contrast(arm, "e563_baseline")
        for arm in scores
        if arm != "e563_baseline"
    }
    for arm in ("format_mean_align", "format_mean_std_align", "format_coral_pca64"):
        contrasts[f"{arm}_minus_format_permuted_control"] = _contrast(
            arm, "format_permuted_control"
        )

    by_format = {
        fmt: summarize_stratum(target, families, scores, formats == fmt)
        for fmt in FORMATS
    }
    tiff_minus_mrxs_mae = {
        arm: float(
            by_format["tiff"]["arm_metrics"][arm]["index_mae"]
            - by_format["mrxs"]["arm_metrics"][arm]["index_mae"]
        )
        for arm in scores
    }
    return {
        "cohort": cohort,
        "slides": len(target),
        "families": len(set(families)),
        "baseline_replay_absolute_differences": replay,
        "arm_metrics": metrics,
        "contrasts": contrasts,
        "by_format": by_format,
        "tiff_minus_mrxs_mae": tiff_minus_mrxs_mae,
        "fold_diagnostics": diagnostics,
    }


def run(config: dict, threads: int = 2) -> dict:
    started = perf_counter()
    roster = load_reference_roster(config)
    if roster is None or config["reference_roster"]["sha256"] != ROSTER_SHA256:
        raise ValueError("Supply the pinned development roster")
    mapping_path = check_file(config["data_mapping"])
    mapping = load_membership(mapping_path, labels="dev")
    ids = np.array(sorted(roster))
    splits = np.array([roster[s]["split"] for s in ids])
    records = np.array([roster[s]["record_num"] for s in ids])
    folds = np.array([roster[s]["fold"] for s in ids])
    families = np.array([canonical_family(r) for r in records])
    if any(
        mapping[s].split != sp or mapping[s].record_num != r or mapping[s].target is None
        for s, sp, r in zip(ids, splits, records, strict=True)
    ):
        raise ValueError("Development mapping differs from the frozen roster")
    target = np.array([mapping[s].target for s in ids], dtype=np.float64)
    train, val = (np.flatnonzero(splits == name) for name in SPLIT_COUNTS)
    if (len(train), len(val)) != tuple(SPLIT_COUNTS.values()):
        raise ValueError("Unexpected development coverage")

    formats = slide_formats(mapping_path, roster, ids)
    train_formats = formats[train]
    val_formats = formats[val]
    if (
        array_digest(train_formats) != FORMAT_SHA
        or {f: int((train_formats == f).sum()) for f in FORMATS} != FORMAT_COUNTS
    ):
        raise ValueError("Training format lock mismatch")
    if (
        array_digest(val_formats) != VAL_FORMAT_SHA
        or {f: int((val_formats == f).sum()) for f in FORMATS} != VAL_FORMAT_COUNTS
    ):
        raise ValueError("Validation format lock mismatch")

    features, counts, receipts = load_e563_pool(config["e563"], config["witness"], ids)
    if int(counts.sum()) != config["witness"]["residual90_tiles"]:
        raise ValueError("Residual90 tile count differs from E563 witness")

    arm_names = (
        "format_score_offset",
        "format_mean_align",
        "format_mean_std_align",
        "format_coral_pca64",
        "format_permuted_control",
    )

    with threadpool_limits(limits=threads, user_api="blas"):
        e563_scores = score_cohorts(features, target, families, folds, train, val)
        oof_scores: dict[str, np.ndarray] = {
            "e563_baseline": e563_scores["grouped_oof_1428"],
            **{name: np.full(len(train), np.nan, dtype=np.float64) for name in arm_names},
        }
        oof_diags: list[dict] = []
        perm_rng = np.random.default_rng(PERM_SEED)
        for fold_id, fit_idx, held_idx in cross_validation(
            train, folds, families, target
        ):
            preds, diags = score_partition_arms(
                features[fit_idx],
                target[fit_idx],
                formats[fit_idx],
                features[held_idx],
                formats[held_idx],
                perm_rng,
            )
            local_held = np.searchsorted(train, held_idx)
            for name, values in preds.items():
                oof_scores[name][local_held] = values
            oof_diags.append({"fold": int(fold_id), **diags})
        if any(not np.isfinite(arr).all() for arr in oof_scores.values()):
            raise ValueError("Incomplete OOF predictions")

        val_fit = purged_indices(families, train, val)
        val_preds, val_diag = score_partition_arms(
            features[val_fit],
            target[val_fit],
            formats[val_fit],
            features[val],
            formats[val],
            perm_rng,
        )
        val_scores = {"e563_baseline": e563_scores["validation_304"], **val_preds}

    return {
        "experiment": EXPERIMENT,
        "recipe": (
            "Fold-honest label-free TIFF->MRXS embedding alignment "
            f"(mean, mean+shrunk-std var_shrink={VAR_SHRINK}, "
            f"CORAL-PCA({CORAL_RANK}) shrink={CORAL_SHRINK}, scalar score offset, "
            f"permuted-format control) + E563 normalized alpha=1 ridge"
        ),
        "baseline_arm": "e563_baseline",
        "primary_cohort": "grouped_oof_1428",
        "inputs": receipts
        | {
            "roster_sha256": ROSTER_SHA256,
            "mapping_sha256": MAPPING_SHA256,
            "train_format_sha256": FORMAT_SHA,
            "val_format_sha256": VAL_FORMAT_SHA,
        },
        "test_inputs": [],
        "paired_family_bootstrap_draws": DRAWS,
        "paired_family_bootstrap_seed": SEED,
        "cohorts": {
            "grouped_oof_1428": summarize_cohort(
                "grouped_oof_1428",
                target[train],
                families[train],
                train_formats,
                oof_scores,
                config["witness"]["cohorts"]["grouped_oof_1428"]["arm_metrics"][
                    "h1_residual90"
                ],
                config["witness"]["cohorts"]["grouped_oof_1428"][
                    "bootstrap_draw_sha256"
                ],
                oof_diags,
            ),
            "validation_304": summarize_cohort(
                "validation_304",
                target[val],
                families[val],
                val_formats,
                val_scores,
                config["witness"]["cohorts"]["validation_304"]["arm_metrics"][
                    "h1_residual90"
                ],
                config["witness"]["cohorts"]["validation_304"]["bootstrap_draw_sha256"],
                [{"scope": "validation_304", **val_diag}],
            ),
        },
        "elapsed_seconds": perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2, choices=range(1, 5))
    args = parser.parse_args()
    os.umask(0o077)
    result = run(json.loads(args.config.read_bytes()), threads=args.threads)
    print(json.dumps(result, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
