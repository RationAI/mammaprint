"""Lightweight shared PANTHER prototype-pooling helpers (no legacy L2 imports)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pyarrow.parquet as pq
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

from preprocessing.slide_statistics import _matrix, load_membership
from scripts.ml.e595_ridge_core import (
    BLOCK_ROWS,
    ROSTER_SHA256,
    SPLIT_COUNTS,
    check_embedding_schema,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.record_families import canonical_family
from scripts.ml.run_l1_mask_pool_ridge import check_file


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


@dataclass(frozen=True)
class DevCohort:
    """Verified development roster, targets, family groups, and split indices."""

    roster: dict
    ids: np.ndarray
    splits: np.ndarray
    records: np.ndarray
    folds: np.ndarray
    families: np.ndarray
    target: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray


def load_dev_cohort(
    config: dict,
    *,
    expected_roster_sha256: str | None = None,
    expected_split_counts: dict[str, int] | None = None,
) -> DevCohort:
    """Load and cryptographically verify the development roster and target mapping."""
    roster = load_reference_roster(config)
    if roster is None:
        raise ValueError("Supply the pinned development roster")
    expected_sha = (
        ROSTER_SHA256 if expected_roster_sha256 is None else expected_roster_sha256
    )
    if config["reference_roster"]["sha256"] != expected_sha:
        raise ValueError("Reference roster digest differs from pinned SHA-256")
    mapping = load_membership(check_file(config["data_mapping"]), labels="dev")
    ids = np.array(sorted(roster), dtype=object)
    splits = np.array([roster[s]["split"] for s in ids], dtype=object)
    records = np.array([roster[s]["record_num"] for s in ids], dtype=object)
    folds = np.array([roster[s]["fold"] for s in ids], dtype=np.int64)
    families = np.array([canonical_family(r) for r in records], dtype=object)
    if any(
        mapping[s].split != sp
        or mapping[s].record_num != r
        or mapping[s].target is None
        for s, sp, r in zip(ids, splits, records, strict=True)
    ):
        raise ValueError("Development mapping differs from the frozen roster")
    target = np.array([mapping[s].target for s in ids], dtype=np.float64)
    train_idx = np.flatnonzero(splits == "train")
    val_idx = np.flatnonzero(splits == "val")
    counts = SPLIT_COUNTS if expected_split_counts is None else expected_split_counts
    if len(train_idx) != counts["train"] or len(val_idx) != counts["val"]:
        raise ValueError("Unexpected development roster split counts")
    return DevCohort(
        roster=roster,
        ids=ids,
        splits=splits,
        records=records,
        folds=folds,
        families=families,
        target=target,
        train_idx=train_idx,
        val_idx=val_idx,
    )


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
