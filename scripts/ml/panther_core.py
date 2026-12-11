"""Lightweight shared PANTHER prototype-pooling helpers (no legacy L2 imports)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pyarrow.parquet as pq
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

from preprocessing.slide_statistics import _matrix
from scripts.ml.e595_ridge_core import BLOCK_ROWS, check_embedding_schema


if TYPE_CHECKING:
    from pathlib import Path


PCA_DIM = 64
SAMPLE_PER_SLIDE = 64
PROTO_SEED = 20261211


@dataclass(frozen=True)
class PrototypeModel:
    """Fold-honest PCA + diagonal GMM prototype assigner."""

    pca: PCA
    gmm: GaussianMixture
    components: int


def sample_slide_mean_and_tiles(
    path: Path, slide: str, width: int, sample_cap: int = SAMPLE_PER_SLIDE
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute exact slide mean and a deterministic tile subsample in one pass."""
    chunks: list[np.ndarray] = []
    with pq.ParquetFile(path) as source:
        check_embedding_schema(source.schema_arrow, width)
        for batch in source.iter_batches(
            batch_size=BLOCK_ROWS, columns=["embedding"], use_threads=False
        ):
            chunks.append(_matrix(batch["embedding"], width))
    if not chunks:
        raise ValueError("Empty embedding bag")
    matrix = np.concatenate(chunks, axis=0)
    count = len(matrix)
    mean = matrix.mean(axis=0, dtype=np.float64).astype(np.float32)
    if count <= sample_cap:
        sample = matrix.astype(np.float32, copy=True)
    else:
        key = hashlib.sha256(f"{PROTO_SEED}:{slide}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(key, "little"))
        chosen = np.sort(rng.choice(count, size=sample_cap, replace=False))
        sample = matrix[chosen].astype(np.float32, copy=True)
    return mean, sample, count


def fit_prototype_models(
    samples: np.ndarray,
    proto_counts: tuple[int, ...],
    pca_dim: int = PCA_DIM,
    seed: int = PROTO_SEED,
) -> dict[int, PrototypeModel]:
    """Fit one shared PCA and diagonal GMMs for each prototype count on training tiles."""
    n_samples, width = samples.shape
    dim = min(pca_dim, n_samples - 1, width)
    pca = PCA(n_components=dim, svd_solver="randomized", random_state=seed)
    projected = pca.fit_transform(samples.astype(np.float32, copy=False))
    models: dict[int, PrototypeModel] = {}
    for c in proto_counts:
        gmm = GaussianMixture(
            n_components=c,
            covariance_type="diag",
            n_init=2,
            max_iter=150,
            reg_covar=1e-4,
            random_state=seed + c,
        )
        gmm.fit(projected)
        models[c] = PrototypeModel(pca=pca, gmm=gmm, components=c)
    return models


def panther_blocks(
    matrix: np.ndarray,
    model: PrototypeModel,
    *,
    include_sd: bool = False,
    random_seed: int | None = None,
) -> dict[str, np.ndarray | float]:
    """Compute PANTHER prototype blocks (pi, shift, optional sd, optional random shift)."""
    x = matrix.astype(np.float64, copy=False)
    projected = model.pca.transform(matrix.astype(np.float32, copy=False))
    resp = model.gmm.predict_proba(projected).astype(np.float64, copy=False)
    n = float(len(x))
    counts_c = resp.sum(axis=0)
    pi = counts_c / n
    denom = np.maximum(counts_c, 1e-8)[:, None]
    proto_means = (resp.T @ x) / denom
    bag_mean = x.mean(axis=0)
    sqrt_pi = np.sqrt(np.maximum(pi, 0.0))[:, None]
    shift = (sqrt_pi * (proto_means - bag_mean[None, :])).ravel().astype(np.float32)
    eff_c = float(1.0 / np.square(pi).sum()) if pi.sum() > 0 else 0.0
    out: dict[str, np.ndarray | float] = {
        "pi": pi.astype(np.float32),
        "shift": shift,
        "eff_c": eff_c,
    }
    if include_sd:
        proto_sq = (resp.T @ np.square(x)) / denom
        proto_var = np.maximum(0.0, proto_sq - np.square(proto_means))
        out["sd"] = (sqrt_pi * np.sqrt(proto_var)).ravel().astype(np.float32)
    if random_seed is not None:
        rng = np.random.default_rng(random_seed)
        perm_resp = resp[rng.permutation(len(resp))]
        perm_means = (perm_resp.T @ x) / denom
        out["random_shift"] = (
            (sqrt_pi * (perm_means - bag_mean[None, :])).ravel().astype(np.float32)
        )
    return out
