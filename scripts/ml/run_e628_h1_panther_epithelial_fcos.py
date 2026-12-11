"""Combine the three verified orthogonal wins on H1 L1 CM5 residual90 (E628).

Tests the full factorial combination of:
1. E619 PANTHER distributional prototype pooling (C=16, fold-honest PCA(64)+diag-GMM),
2. E565 epithelial tile weighting (w = 0.5 + 0.5 * epithelium_overlap, 0 learned params),
3. E492/E548 metadata-free frozen FCOS mitotic density (3-param OLS on inner-OOF score
   + log1p(density_per_mm2), strictly fold-honest).

Streams the verified parent H-optimus-1 L1 CM5 archive (filtering residual_overlap > 0.90
with exact E565 tile-count and coordinate-SHA-256 verification) and fetches the pinned
FCOS training shards (32 shards from E492 lock) and validation summary (pinned SHA-256).
Replays BOTH E563 (uniform) and E565 (epithelial_weighted) to <= 1e-10 before reporting
any contrast. Includes a matched permuted-weight PANTHER control and nested inner-CV
block-weighted dual ridge arms. The test split is never opened and no slide ID is emitted.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from urllib.parse import urlparse

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import _matrix, load_membership
from scripts.ml.e595_ridge_core import (
    DRAWS,
    POOL_WORKERS,
    ROSTER_SHA256,
    SEED,
    SPLIT_COUNTS,
    STRIDE,
    STRONG,
    TOL,
    WIDTH,
    arm_metrics,
    check_embedding_schema,
    cross_validation,
    draw_digest,
    dual_predictions,
    open_archives,
    paired_contrast,
    purged_indices,
    refuse_unpublished,
    score_cohorts,
)
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import coordinates
from scripts.ml.record_families import canonical_family
from scripts.ml.run_l1_mask_pool_ridge import check_file


EXPERIMENT = "E628"
MASK_COLUMNS = ("residual_overlap", "epithelium_overlap")
COLUMNS = ("x", "y", "embedding", *MASK_COLUMNS)
MAPPING_SHA256 = "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"
PARENT_TILES = {"train": 4_156_719, "val": 874_536}
RESIDUAL_TILES = {"train": 4_132_220, "val": 870_352}
RESIDUAL_COORDINATES = {
    "train": "1519444c284a380499a2340ad44106e0e4f5ed2bd94d8199c1b5d9dfd68b2f50",
    "val": "23538b4debd042cca42a837c6dda54aea3b7353fb6916f9f79946fe4dcfa9734",
}
E565_PERM_SEED = 20261210
PROTO_C = 16
PCA_DIM = 64
SAMPLE_PER_SLIDE = 64
PROTO_SEED = 20261211
PROTO_WEIGHTS = (0.25, 0.5, 1.0, 2.0, 4.0)
RIDGE_ALPHAS = np.array([0.1, 0.3, 1.0, 3.0, 10.0], dtype=np.float64)
ALPHA_ONE = np.array([1.0], dtype=np.float64)

DETECTOR_COLUMNS = (
    "slide_id",
    "split",
    "density_per_mm2",
    "sample_mitoses",
    "sample_cancer_mm2",
)
DETECTOR_DTYPE = [("density", "<f8"), ("count", "<i8"), ("sample_area", "<f8")]
FCOS_VAL_RUN = "2bac62f47e094d08872806075c6f7074"
FCOS_VAL_SHA256 = "db2eba4ab2d6af0a02d6280bbca3c059523faae18acf0d45e88ad689f6f36410"
FCOS_VAL_BYTES = 21848


@dataclass(frozen=True)
class PrototypeModel:
    """Fold-honest PCA + diagonal GMM prototype assigner."""

    pca: PCA
    gmm: GaussianMixture
    components: int


def array_digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def canonical_sha(values: list[str]) -> str:
    return hashlib.sha256(
        json.dumps(values, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def extract_clean_bag(
    table: pa.Table, slide: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Filter residual_overlap > 0.90, sort by (x, y), and return vectors + weights."""
    check_embedding_schema(table.schema, WIDTH)
    xy = coordinates(table, STRIDE, "H1 bag")
    overlaps = []
    for name in MASK_COLUMNS:
        if table.schema.names.count(name) != 1:
            raise ValueError(f"Missing or ambiguous {name} field")
        col = table[name].combine_chunks()
        if col.type != pa.float64() or col.null_count:
            raise ValueError(f"Expected non-null float64 {name}")
        vals = col.to_numpy()
        if not np.isfinite(vals).all() or ((vals < 0) | (vals > 1)).any():
            raise ValueError(f"Expected finite {name} values in [0, 1]")
        overlaps.append(vals)
    residual, epithelial = overlaps
    kept = np.flatnonzero(residual > 0.90)
    if not len(kept):
        raise ValueError("An H1 bag has no Residual90 tiles")
    clean_xy = xy[kept]
    kept = kept[np.lexsort((clean_xy[:, 1], clean_xy[:, 0]))]
    vectors = _matrix(table["embedding"].combine_chunks(), WIDTH)[kept]
    weights = (0.5 + 0.5 * epithelial[kept]).astype(np.float64, copy=False)
    key = hashlib.sha256(f"{E565_PERM_SEED}:{slide}".encode()).digest()
    shuffled = np.random.default_rng(int.from_bytes(key, "little")).permutation(weights)
    return vectors, weights, shuffled, xy[kept], len(xy)


def subsample_tiles(
    vectors: np.ndarray, slide: str, sample_cap: int = SAMPLE_PER_SLIDE
) -> np.ndarray:
    """Deterministic per-slide tile subsample matching E619."""
    count = len(vectors)
    if count <= sample_cap:
        return vectors.astype(np.float32, copy=True)
    key = hashlib.sha256(f"{PROTO_SEED}:{slide}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(key, "little"))
    chosen = np.sort(rng.choice(count, size=sample_cap, replace=False))
    return vectors[chosen].astype(np.float32, copy=True)


def fit_prototype_model(
    samples: np.ndarray,
    components: int = PROTO_C,
    pca_dim: int = PCA_DIM,
    seed: int = PROTO_SEED,
) -> PrototypeModel:
    """Fit fold-honest PCA + diagonal GMM on outer-training tile subsamples."""
    n_samples, width = samples.shape
    dim = min(pca_dim, n_samples - 1, width)
    pca = PCA(n_components=dim, svd_solver="randomized", random_state=seed)
    projected = pca.fit_transform(samples.astype(np.float32, copy=False))
    gmm = GaussianMixture(
        n_components=components,
        covariance_type="diag",
        n_init=2,
        max_iter=150,
        reg_covar=1e-4,
        random_state=seed + components,
    )
    gmm.fit(projected)
    return PrototypeModel(pca=pca, gmm=gmm, components=components)


def weighted_panther_proto_block(
    vectors: np.ndarray,
    resp: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Compute PANTHER prototype block ``[pi, sqrt(pi) * (mu_c - bag_mean)]``.

    When ``weights`` is ``None`` (or constant), this reproduces E619's exact
    uniform PANTHER block. With E565 tile weights ``w_i = 0.5 + 0.5 * epi_i``,
    every tile contributes proportional to ``w_i`` to the slide mean, prototype
    proportions ``pi_c``, and prototype means ``mu_c``.
    """
    x = vectors.astype(np.float64, copy=False)
    r = resp.astype(np.float64, copy=False)
    if weights is None:
        total_w = float(len(x))
        w_resp = r
        bag_mean = x.mean(axis=0)
    else:
        w = np.asarray(weights, dtype=np.float64)
        total_w = float(w.sum())
        if total_w <= 0.0:
            raise ValueError("Non-positive tile weights")
        w_resp = r * w[:, None]
        bag_mean = (w @ x) / total_w

    counts_c = w_resp.sum(axis=0)  # (C,)
    pi = counts_c / total_w
    proto_means = np.divide(
        w_resp.T @ x,
        np.maximum(counts_c, 1e-12)[:, None],
        out=np.zeros((r.shape[1], x.shape[1]), dtype=np.float64),
    )
    sqrt_pi = np.sqrt(np.maximum(pi, 0.0))[:, None]
    shift = (sqrt_pi * (proto_means - bag_mean[None, :])).ravel()
    proto_block = np.concatenate([pi, shift]).astype(np.float32)
    eff_c = float(1.0 / np.square(pi).sum()) if pi.sum() > 0 else 0.0
    return proto_block, eff_c


def _mlflow_get(run_id: str, expected_bytes: int) -> bytes:
    """Fetch an exact-size summary.parquet artifact from the cluster MLflow service."""
    uri = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow-s3.rationai-mlflow")
    parsed = urlparse(uri)
    host = parsed.hostname or "mlflow-s3.rationai-mlflow"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn_cls = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )
    path = f"/api/2.0/mlflow-artifacts/artifacts/3/{run_id}/artifacts/summary.parquet"
    conn = conn_cls(host, port, timeout=30)
    try:
        conn.request("GET", path, headers={"Accept-Encoding": "identity"})
        with conn.getresponse() as resp:
            if resp.status != 200:
                raise ValueError(f"MLflow artifact GET failed ({resp.status})")
            body = resp.read(expected_bytes + 1)
    finally:
        conn.close()
    if len(body) != expected_bytes or body[:4] != b"PAR1" or body[-4:] != b"PAR1":
        raise ValueError("Detector summary.parquet byte size or Parquet magic mismatch")
    return body


def fetch_fcos_densities(
    train_ids: np.ndarray, val_ids: np.ndarray, fcos_spec: dict
) -> tuple[np.ndarray, np.ndarray]:
    """Fetch and cryptographically verify pinned train (32 shards) & val FCOS densities."""
    if canonical_sha(train_ids.tolist()) != fcos_spec["canonical_training_order_sha256"]:
        raise ValueError("Training slide order differs from E492 FCOS lock")
    train_measures = np.empty(len(train_ids), dtype=DETECTOR_DTYPE)
    for shard in fcos_spec["train_shards"]:
        ids_in_shard = train_ids[shard["shard"] :: 32]
        if len(ids_in_shard) != shard["training_rows"]:
            raise ValueError("FCOS shard row count mismatch")
        body = _mlflow_get(shard["run_id"], shard["bytes"])
        rows = pq.read_table(
            io.BytesIO(body), columns=list(DETECTOR_COLUMNS)
        ).to_pylist()
        by_slide = {}
        allowed = set(ids_in_shard)
        for row in rows:
            s = row["slide_id"]
            if row["split"] != "train" or s not in allowed or s in by_slide:
                raise ValueError("Unexpected training FCOS shard row")
            d, c, a = (
                row["density_per_mm2"],
                row["sample_mitoses"],
                row["sample_cancer_mm2"],
            )
            if (
                type(c) is not int
                or c < 0
                or not math.isfinite(a)
                or a <= 0
                or not math.isfinite(d)
                or d != c / a
            ):
                raise ValueError("Invalid training FCOS density record")
            by_slide[s] = (d, c, a)
        if set(by_slide) != allowed:
            raise ValueError("Missing slide in training FCOS shard")
        values = np.asarray([by_slide[s] for s in ids_in_shard], dtype=DETECTOR_DTYPE)
        if array_digest(values) != shard["numeric_witness_sha256"]:
            raise ValueError(f"Training FCOS shard {shard['shard']} digest mismatch")
        train_measures[shard["shard"] :: 32] = values

    if array_digest(train_measures) != fcos_spec["train_numeric_witness_sha256"]:
        raise ValueError("Full training FCOS numeric witness mismatch")

    val_body = _mlflow_get(FCOS_VAL_RUN, FCOS_VAL_BYTES)
    if hashlib.sha256(val_body).hexdigest() != FCOS_VAL_SHA256:
        raise ValueError("Validation FCOS summary.parquet SHA-256 mismatch")
    val_rows = pq.read_table(
        io.BytesIO(val_body), columns=["slide_id", "split", "density_per_mm2"]
    ).to_pylist()
    val_map = {}
    allowed_val = set(val_ids)
    for row in val_rows:
        s = row["slide_id"]
        if row["split"] != "val" or s not in allowed_val or s in val_map:
            raise ValueError("Unexpected validation FCOS row")
        d = float(row["density_per_mm2"])
        if not math.isfinite(d) or d < 0:
            raise ValueError("Invalid validation FCOS density")
        val_map[s] = d
    if set(val_map) != allowed_val:
        raise ValueError("Missing slide in validation FCOS summary")
    val_density = np.asarray([val_map[s] for s in val_ids], dtype=np.float64)
    return train_measures["density"].astype(np.float64, copy=True), val_density


def fit_ols_fcos_stacker(
    h1_scores: np.ndarray, log_density: np.ndarray, target: np.ndarray
) -> np.ndarray:
    """Fit exact 3-parameter OLS stacker [1, h1_score, log1p(density)] -> target."""
    design = np.column_stack(
        [np.ones(len(target), dtype=np.float64), h1_scores, log_density]
    )
    beta, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    return beta.astype(np.float64)


def apply_ols_fcos_stacker(
    beta: np.ndarray, h1_scores: np.ndarray, log_density: np.ndarray
) -> np.ndarray:
    return beta[0] + beta[1] * h1_scores + beta[2] * log_density


def gram_ridge_with_inner_fcos(
    g_mean: np.ndarray,
    g_proto: np.ndarray | None,
    target: np.ndarray,
    log_density: np.ndarray,
    families: np.ndarray,
    folds: np.ndarray,
    fit_idx: np.ndarray,
    held_idx: np.ndarray,
    *,
    w_proto: float = 1.0,
    alpha: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (held_h1_pred, held_fcos_pred, beta) using inner-OOF stacker fitting."""
    gram = (
        g_mean
        if g_proto is None
        else g_mean + (w_proto * w_proto) * g_proto
    )
    alpha_arr = np.array([alpha], dtype=np.float64)
    held_h1, *_ = dual_predictions(gram, target, fit_idx, held_idx, alpha_arr)
    held_h1 = held_h1[:, 0]

    # Inner family-grouped OOF predictions on fit_idx so OLS never sees in-sample scores.
    local_map = {int(g): i for i, g in enumerate(fit_idx)}
    inner_oof = np.full(len(fit_idx), np.nan, dtype=np.float64)
    for _, in_fit, in_held in cross_validation(fit_idx, folds, families, target):
        p, *_ = dual_predictions(gram, target, in_fit, in_held, alpha_arr)
        inner_oof[[local_map[int(g)] for g in in_held]] = p[:, 0]
    if not np.isfinite(inner_oof).all():
        raise ValueError("Incomplete inner-OOF predictions for FCOS stacker")

    beta = fit_ols_fcos_stacker(inner_oof, log_density[fit_idx], target[fit_idx])
    held_fcos = apply_ols_fcos_stacker(beta, held_h1, log_density[held_idx])
    return held_h1, held_fcos, beta


def nested_tuned_block_ridge_with_fcos(
    g_mean: np.ndarray,
    g_proto: np.ndarray,
    target: np.ndarray,
    log_density: np.ndarray,
    families: np.ndarray,
    folds: np.ndarray,
    fit_idx: np.ndarray,
    held_idx: np.ndarray,
    weights: tuple[float, ...] = PROTO_WEIGHTS,
    alphas: np.ndarray = RIDGE_ALPHAS,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Tune (w_proto, alpha) by inner family-grouped MSE, then stack inner-OOF + FCOS."""
    local_map = {int(g): i for i, g in enumerate(fit_idx)}
    inner_splits = cross_validation(fit_idx, folds, families, target)
    best_mse = float("inf")
    best_w = 1.0
    best_alpha = 1.0
    best_inner_oof: np.ndarray | None = None

    for w in weights:
        gram = g_mean + (w * w) * g_proto
        oof = np.full((len(fit_idx), len(alphas)), np.nan, dtype=np.float64)
        for _, in_fit, in_held in inner_splits:
            preds, *_ = dual_predictions(gram, target, in_fit, in_held, alphas)
            oof[[local_map[int(g)] for g in in_held]] = preds
        mses = np.mean(np.square(oof - target[fit_idx][:, None]), axis=0)
        idx = int(np.argmin(mses))
        if float(mses[idx]) < best_mse:
            best_mse = float(mses[idx])
            best_w = float(w)
            best_alpha = float(alphas[idx])
            best_inner_oof = oof[:, idx].copy()

    assert best_inner_oof is not None
    gram_best = g_mean + (best_w * best_w) * g_proto
    held_h1, *_ = dual_predictions(
        gram_best, target, fit_idx, held_idx, np.array([best_alpha], dtype=np.float64)
    )
    held_h1 = held_h1[:, 0]
    beta = fit_ols_fcos_stacker(best_inner_oof, log_density[fit_idx], target[fit_idx])
    held_fcos = apply_ols_fcos_stacker(beta, held_h1, log_density[held_idx])
    return held_h1, held_fcos, {
        "w_proto": best_w,
        "alpha": best_alpha,
        "inner_cv_mse": best_mse,
        "fcos_beta": beta.tolist(),
    }


def summarize_cohort(
    cohort: str,
    target: np.ndarray,
    families: np.ndarray,
    scores: dict[str, np.ndarray],
    expected_uniform: dict[str, float],
    expected_epi: dict[str, float],
    expected_draw_sha: str,
    meta: dict,
) -> dict:
    metrics = {arm: arm_metrics(target, s) for arm, s in scores.items()}
    replay_uniform = {
        m: abs(metrics["uniform"][m] - expected_uniform[m])
        for m in ("auroc", "index_mae")
    }
    replay_epi = {
        m: abs(metrics["epithelial_weighted"][m] - expected_epi[m])
        for m in ("auroc", "index_mae")
    }
    if not all(d <= TOL for d in replay_uniform.values()):
        raise ValueError(f"{cohort} failed E563 uniform replay: {replay_uniform}")
    if not all(d <= TOL for d in replay_epi.values()):
        raise ValueError(f"{cohort} failed E565 epithelial replay: {replay_epi}")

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
        f"{arm}_minus_uniform": _contrast(arm, "uniform")
        for arm in scores
        if arm != "uniform"
    }
    key_pairs = (
        ("panther_c16_epithelial", "panther_c16_uniform"),
        ("panther_c16_epithelial", "panther_c16_permuted"),
        ("panther_c16_epithelial", "epithelial_weighted"),
        ("panther_c16_uniform_plus_fcos", "panther_c16_uniform"),
        ("panther_c16_epithelial_plus_fcos", "panther_c16_epithelial"),
        ("panther_c16_epithelial_plus_fcos", "panther_c16_uniform"),
        ("panther_c16_epithelial_plus_fcos", "panther_c16_uniform_plus_fcos"),
        ("panther_c16_epithelial_plus_fcos", "epithelial_plus_fcos"),
        ("panther_c16_epithelial_plus_fcos", "uniform_plus_fcos"),
        ("panther_c16_epithelial_tuned_plus_fcos", "panther_c16_epithelial_plus_fcos"),
        ("panther_c16_epithelial_tuned_plus_fcos", "panther_c16_uniform"),
    )
    for cand, base in key_pairs:
        contrasts[f"{cand}_minus_{base}"] = _contrast(cand, base)

    return {
        "cohort": cohort,
        "slides": len(target),
        "families": len(set(families)),
        "replay_e563_uniform_abs_diff": replay_uniform,
        "replay_e565_epithelial_abs_diff": replay_epi,
        "arm_metrics": metrics,
        "contrasts": contrasts,
        **meta,
    }


def run(config: dict, scratch: Path, threads: int) -> dict:
    if not scratch.is_dir():
        raise ValueError("Expected an existing scratch directory")
    refuse_unpublished({"h1_cm5_parent": config["archive"]})
    started = perf_counter()

    if (
        config["reference_roster"]["sha256"] != ROSTER_SHA256
        or config["data_mapping"]["sha256"] != MAPPING_SHA256
    ):
        raise ValueError("Expected pinned development roster and mapping")
    roster = load_reference_roster(config)
    mapping = load_membership(check_file(config["data_mapping"]), labels="dev")
    ids = np.array(sorted(roster))
    splits = np.array([roster[s]["split"] for s in ids])
    records = np.array([roster[s]["record_num"] for s in ids])
    folds = np.array([roster[s]["fold"] for s in ids])
    families = np.array([canonical_family(r) for r in records])
    if any(
        mapping[s].split != sp or mapping[s].record_num != r or mapping[s].target is None
        for s, sp, r in zip(ids, splits, records, strict=True)
    ):
        raise ValueError("Development mapping differs from frozen roster")
    target = np.array([mapping[s].target for s in ids], dtype=np.float64)
    train, val = (np.flatnonzero(splits == name) for name in SPLIT_COUNTS)
    if (len(train), len(val)) != tuple(SPLIT_COUNTS.values()):
        raise ValueError("Unexpected development coverage")

    # Fetch and cryptographically verify pinned FCOS densities for all 1,732 slides.
    train_density, val_density = fetch_fcos_densities(
        ids[train], ids[val], config["fcos"]
    )
    density = np.empty(len(ids), dtype=np.float64)
    density[train] = train_density
    density[val] = val_density
    log_density = np.log1p(density)

    archives, receipts = open_archives(config["archive"], roster)
    if receipts != config["archive"]["inventory"]:
        raise ValueError("H1 CM5 parent archive inventory changed")

    # Pass 1: exact E565 means, coordinate-digest check, and E619 deterministic subsamples.
    def _pass1(
        slide: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        archive = archives[roster[slide]["split"]]
        vectors, w_epi, w_perm, clean_xy, n_parent = extract_clean_bag(
            archive.table(slide, scratch, list(COLUMNS)), slide
        )
        m_u = vectors.mean(axis=0, dtype=np.float64).astype(np.float32)
        m_e = np.average(vectors, axis=0, weights=w_epi).astype(np.float32)
        m_p = np.average(vectors, axis=0, weights=w_perm).astype(np.float32)
        sample = subsample_tiles(vectors, slide)
        return m_u, m_e, m_p, sample, clean_xy, n_parent

    mean_uniform = np.empty((len(ids), WIDTH), dtype=np.float32)
    mean_epi = np.empty((len(ids), WIDTH), dtype=np.float32)
    mean_perm = np.empty((len(ids), WIDTH), dtype=np.float32)
    samples_by_slide: list[np.ndarray] = []
    parent_counts = {"train": 0, "val": 0}
    clean_counts = {"train": 0, "val": 0}
    coord_hashes = {"train": hashlib.sha256(), "val": hashlib.sha256()}

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for idx, (m_u, m_e, m_p, sample, clean_xy, n_parent) in enumerate(
            pool.map(_pass1, [str(s) for s in ids])
        ):
            sp = str(splits[idx])
            mean_uniform[idx] = m_u
            mean_epi[idx] = m_e
            mean_perm[idx] = m_p
            samples_by_slide.append(sample)
            parent_counts[sp] += n_parent
            clean_counts[sp] += len(clean_xy)
            coord_hashes[sp].update(
                np.asarray((len(clean_xy),), dtype="<i8").tobytes()
            )
            coord_hashes[sp].update(
                np.ascontiguousarray(clean_xy, dtype="<i8").tobytes()
            )

    if parent_counts != PARENT_TILES or clean_counts != RESIDUAL_TILES:
        raise ValueError(f"Tile counts mismatch: {parent_counts}, {clean_counts}")
    observed_coords = {sp: h.hexdigest() for sp, h in coord_hashes.items()}
    if observed_coords != RESIDUAL_COORDINATES:
        raise ValueError(f"Residual90 coordinate digest mismatch: {observed_coords}")

    # Baseline E563 & E565 scores + mean-only + FCOS stackers.
    outer_splits = cross_validation(train, folds, families, target)
    val_fit = purged_indices(families, train, val)

    with threadpool_limits(limits=threads, user_api="blas"):
        u_scores = score_cohorts(mean_uniform, target, families, folds, train, val)
        e_scores = score_cohorts(mean_epi, target, families, folds, train, val)

        oof_scores: dict[str, np.ndarray] = {
            "uniform": u_scores["grouped_oof_1428"],
            "epithelial_weighted": e_scores["grouped_oof_1428"],
        }
        val_scores: dict[str, np.ndarray] = {
            "uniform": u_scores["validation_304"],
            "epithelial_weighted": e_scores["validation_304"],
        }

        gm_uniform = mean_uniform.astype(np.float64) @ mean_uniform.astype(np.float64).T
        gm_epi = mean_epi.astype(np.float64) @ mean_epi.astype(np.float64).T
        gm_perm = mean_perm.astype(np.float64) @ mean_perm.astype(np.float64).T

        # Mean + FCOS arms (strictly inner-OOF fitted stacker).
        fcos_betas_oof: dict[str, list[dict]] = {}
        fcos_betas_val: dict[str, list[float]] = {}
        for base_arm, gm in (
            ("uniform", gm_uniform),
            ("epithelial", gm_epi),
        ):
            oof_fcos = np.full(len(train), np.nan, dtype=np.float64)
            rows = []
            for fold_id, fit_idx, held_idx in outer_splits:
                _, h_fcos, beta = gram_ridge_with_inner_fcos(
                    gm, None, target, log_density, families, folds, fit_idx, held_idx
                )
                oof_fcos[np.searchsorted(train, held_idx)] = h_fcos
                rows.append({"fold": int(fold_id), "beta": beta.tolist()})
            oof_scores[f"{base_arm}_plus_fcos"] = oof_fcos
            fcos_betas_oof[f"{base_arm}_plus_fcos"] = rows

            # Validation stacker fitted on the 1,428 grouped training OOF scores (exact E547/E548).
            base_oof_key = "uniform" if base_arm == "uniform" else "epithelial_weighted"
            beta_val = fit_ols_fcos_stacker(
                oof_scores[base_oof_key][np.searchsorted(train, val_fit)],
                log_density[val_fit],
                target[val_fit],
            )
            val_scores[f"{base_arm}_plus_fcos"] = apply_ols_fcos_stacker(
                beta_val, val_scores[base_oof_key], log_density[val]
            )
            fcos_betas_val[f"{base_arm}_plus_fcos"] = beta_val.tolist()

        # Fit 6 fold-honest PANTHER C=16 prototype models (5 outer CV + 1 val fit).
        partitions: list[tuple[str, np.ndarray, np.ndarray]] = [
            (f"fold_{fold_id}", fit_idx, held_idx)
            for fold_id, fit_idx, held_idx in outer_splits
        ] + [("val_fit", val_fit, val)]

        models: dict[str, PrototypeModel] = {}
        for part_name, fit_idx, _ in partitions:
            fit_samples = np.concatenate([samples_by_slide[int(i)] for i in fit_idx], axis=0)
            models[part_name] = fit_prototype_model(fit_samples)

    # Pass 2: encode every slide across all 6 partition models in ONE single parallel archive pass!
    proto_dim = PROTO_C + PROTO_C * WIDTH
    n_slides = len(ids)
    proto_u = {
        p: np.empty((n_slides, proto_dim), dtype=np.float32) for p, _, _ in partitions
    }
    proto_e = {
        p: np.empty((n_slides, proto_dim), dtype=np.float32) for p, _, _ in partitions
    }
    proto_p = {
        p: np.empty((n_slides, proto_dim), dtype=np.float32) for p, _, _ in partitions
    }
    eff_u_sum = {p: 0.0 for p, _, _ in partitions}
    eff_e_sum = {p: 0.0 for p, _, _ in partitions}

    def _pass2(
        slide: str,
    ) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float, float]]:
        archive = archives[roster[slide]["split"]]
        vectors, w_epi, w_perm, _, _ = extract_clean_bag(
            archive.table(slide, scratch, list(COLUMNS)), slide
        )
        vec32 = vectors.astype(np.float32, copy=False)
        out = {}
        for part_name, model in models.items():
            proj = model.pca.transform(vec32)
            resp = model.gmm.predict_proba(proj)
            bu, eu = weighted_panther_proto_block(vectors, resp, None)
            be, ee = weighted_panther_proto_block(vectors, resp, w_epi)
            bp, _ = weighted_panther_proto_block(vectors, resp, w_perm)
            out[part_name] = (bu, be, bp, eu, ee)
        return out

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for idx, encoded in enumerate(pool.map(_pass2, [str(s) for s in ids])):
            for part_name, (bu, be, bp, eu, ee) in encoded.items():
                proto_u[part_name][idx] = bu
                proto_e[part_name][idx] = be
                proto_p[part_name][idx] = bp
                eff_u_sum[part_name] += eu
                eff_e_sum[part_name] += ee

    # Score all PANTHER + epithelial + FCOS arms strictly fold-honestly.
    panther_arms = (
        "panther_c16_uniform",
        "panther_c16_uniform_plus_fcos",
        "panther_c16_epithelial",
        "panther_c16_epithelial_plus_fcos",
        "panther_c16_permuted",
        "panther_c16_epithelial_tuned",
        "panther_c16_epithelial_tuned_plus_fcos",
    )
    for arm in panther_arms:
        oof_scores[arm] = np.full(len(train), np.nan, dtype=np.float64)

    tuned_ledger_oof: list[dict] = []
    fcos_betas_oof["panther_c16_uniform_plus_fcos"] = []
    fcos_betas_oof["panther_c16_epithelial_plus_fcos"] = []

    with threadpool_limits(limits=threads, user_api="blas"):
        for part_name, fit_idx, held_idx in partitions:
            bu = proto_u[part_name].astype(np.float64)
            be = proto_e[part_name].astype(np.float64)
            bp = proto_p[part_name].astype(np.float64)
            gp_u = bu @ bu.T
            gp_e = be @ be.T
            gp_p = bp @ bp.T

            h_u, h_u_fcos, b_u = gram_ridge_with_inner_fcos(
                gm_uniform, gp_u, target, log_density, families, folds, fit_idx, held_idx
            )
            h_e, h_e_fcos, b_e = gram_ridge_with_inner_fcos(
                gm_epi, gp_e, target, log_density, families, folds, fit_idx, held_idx
            )
            h_p, *_ = dual_predictions(
                gm_perm + gp_p, target, fit_idx, held_idx, ALPHA_ONE
            )
            h_p = h_p[:, 0]

            h_et, h_et_fcos, tuned_info = nested_tuned_block_ridge_with_fcos(
                gm_epi, gp_e, target, log_density, families, folds, fit_idx, held_idx
            )

            if part_name == "val_fit":
                val_scores["panther_c16_uniform"] = h_u
                val_scores["panther_c16_epithelial"] = h_e
                val_scores["panther_c16_permuted"] = h_p
                val_scores["panther_c16_epithelial_tuned"] = h_et

                # Fit validation FCOS stackers on grouped training OOF (family-purged).
                val_fit_local = np.searchsorted(train, val_fit)
                for base_key in (
                    "panther_c16_uniform",
                    "panther_c16_epithelial",
                    "panther_c16_epithelial_tuned",
                ):
                    if not np.isfinite(oof_scores[base_key][val_fit_local]).all():
                        raise ValueError(f"Missing OOF scores before val stacker: {base_key}")
                    b_val = fit_ols_fcos_stacker(
                        oof_scores[base_key][val_fit_local],
                        log_density[val_fit],
                        target[val_fit],
                    )
                    val_scores[f"{base_key}_plus_fcos"] = apply_ols_fcos_stacker(
                        b_val, val_scores[base_key], log_density[val]
                    )
                    fcos_betas_val[f"{base_key}_plus_fcos"] = b_val.tolist()
                tuned_ledger_val = {"scope": "validation_304", **tuned_info}
            else:
                local_held = np.searchsorted(train, held_idx)
                fold_num = int(part_name.split("_")[1])
                oof_scores["panther_c16_uniform"][local_held] = h_u
                oof_scores["panther_c16_uniform_plus_fcos"][local_held] = h_u_fcos
                oof_scores["panther_c16_epithelial"][local_held] = h_e
                oof_scores["panther_c16_epithelial_plus_fcos"][local_held] = h_e_fcos
                oof_scores["panther_c16_permuted"][local_held] = h_p
                oof_scores["panther_c16_epithelial_tuned"][local_held] = h_et
                oof_scores["panther_c16_epithelial_tuned_plus_fcos"][local_held] = (
                    h_et_fcos
                )
                fcos_betas_oof["panther_c16_uniform_plus_fcos"].append(
                    {"fold": fold_num, "beta": b_u.tolist()}
                )
                fcos_betas_oof["panther_c16_epithelial_plus_fcos"].append(
                    {"fold": fold_num, "beta": b_e.tolist()}
                )
                tuned_ledger_oof.append({"fold": fold_num, **tuned_info})

    if any(not np.isfinite(s).all() for s in oof_scores.values()):
        raise ValueError("Incomplete OOF predictions")

    eff_summary = {
        "uniform_mean_effective_c": {
            p: eff_u_sum[p] / n_slides for p, _, _ in partitions
        },
        "epithelial_mean_effective_c": {
            p: eff_e_sum[p] / n_slides for p, _, _ in partitions
        },
    }

    return {
        "experiment": EXPERIMENT,
        "recipe": (
            f"Factorial combination of E619 PANTHER (C={PROTO_C}, PCA={PCA_DIM}), "
            "E565 epithelial tile weighting (w = 0.5 + 0.5 * epithelium_overlap), and "
            "E492/E548 metadata-free frozen FCOS mitotic density (inner-OOF 3-param OLS), "
            "plus matched permuted-weight PANTHER control and nested block-weighted dual ridge"
        ),
        "baseline_arm": "uniform",
        "primary_cohort": "grouped_oof_1428",
        "archive_inputs": receipts,
        "tile_verification": {
            "parent_tiles": parent_counts,
            "residual90_tiles": clean_counts,
            "residual90_coordinate_sha256": observed_coords,
        },
        "effective_prototypes": eff_summary,
        "test_inputs": [],
        "paired_family_bootstrap_draws": DRAWS,
        "paired_family_bootstrap_seed": SEED,
        "cohorts": {
            "grouped_oof_1428": summarize_cohort(
                "grouped_oof_1428",
                target[train],
                families[train],
                oof_scores,
                config["witness"]["e563"]["grouped_oof_1428"]["arm_metrics"][
                    "h1_residual90"
                ],
                config["witness"]["e565"]["grouped_oof_1428"]["arm_metrics"][
                    "epithelial_weighted"
                ],
                config["witness"]["e563"]["grouped_oof_1428"]["bootstrap_draw_sha256"],
                {
                    "fcos_stacker_betas": fcos_betas_oof,
                    "nested_block_ridge": tuned_ledger_oof,
                },
            ),
            "validation_304": summarize_cohort(
                "validation_304",
                target[val],
                families[val],
                val_scores,
                config["witness"]["e563"]["validation_304"]["arm_metrics"][
                    "h1_residual90"
                ],
                config["witness"]["e565"]["validation_304"]["arm_metrics"][
                    "epithelial_weighted"
                ],
                config["witness"]["e563"]["validation_304"]["bootstrap_draw_sha256"],
                {
                    "fcos_stacker_betas": fcos_betas_val,
                    "nested_block_ridge": [tuned_ledger_val],
                },
            ),
        },
        "elapsed_seconds": perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    os.umask(0o077)
    result = run(json.loads(args.config.read_bytes()), args.scratch, args.threads)
    print(json.dumps(result, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
