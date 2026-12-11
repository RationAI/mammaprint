"""Shared canonical family-grouped fold splitting and grokking diagnostics for E624-E626."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from ml.data.datasets._sources import load_labeled_slides
from ml.data.datasets.labels import LabelMode
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.record_families import canonical_family


ROSTER_PATH = Path(
    "/mnt/projects/mammaprint/magnification-mask-screen/20261204/report/roster.csv"
)
ROSTER_SHA256 = "04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54"
DATA_MAPPING_PATH = Path("/mnt/projects/mammaprint/data_mapping.csv")
MAPPING_SHA256 = "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"
STRONG_HIGH_RISK_CUTOFF = -0.30


@dataclass(frozen=True)
class SlideEntry:
    slide_id: str
    path: Path
    target: float
    family: str
    fold: int


@dataclass(frozen=True)
class FoldPartitions:
    outer_fold: int
    inner_fit: tuple[SlideEntry, ...]
    inner_val: tuple[SlideEntry, ...]
    outer_assess: tuple[SlideEntry, ...]
    archived_val: tuple[SlideEntry, ...]


def verify_file_sha256(path: Path, expected_sha256: str | None) -> None:
    if expected_sha256 is None:
        return
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f"Checksum mismatch for {path}: expected {expected_sha256}, got {actual}"
        )


def load_fold_partitions(
    *,
    train_dir: Path,
    val_dir: Path,
    roster_path: Path = ROSTER_PATH,
    roster_sha256: str | None = ROSTER_SHA256,
    data_mapping_path: Path = DATA_MAPPING_PATH,
    mapping_sha256: str | None = MAPPING_SHA256,
    outer_fold: int = 1,
    inner_val_fraction: float = 0.10,
    split_seed: int = 20261211,
) -> FoldPartitions:
    """Build accession-family-purged inner_fit / inner_val / outer_assess / archived_val partitions."""
    if not 0.0 < inner_val_fraction < 0.5:
        raise ValueError("inner_val_fraction must lie in (0, 0.5).")
    verify_file_sha256(data_mapping_path, mapping_sha256)
    roster_sha = (
        roster_sha256
        if roster_sha256 is not None
        else hashlib.sha256(roster_path.read_bytes()).hexdigest()
    )
    roster = load_reference_roster(
        {"reference_roster": {"path": str(roster_path), "sha256": roster_sha}}
    )
    assert roster is not None

    labels_df = load_labeled_slides(data_mapping_path, LabelMode.INDEX)
    targets = {
        str(row["name"]): float(row["mammaprint_index"])
        for _, row in labels_df.iterrows()
    }

    train_entries: list[SlideEntry] = []
    val_entries: list[SlideEntry] = []
    for slide_id in sorted(roster):
        row = roster[slide_id]
        if slide_id not in targets or not np.isfinite(targets[slide_id]):
            raise ValueError(f"Missing or non-finite index target for slide {slide_id}")
        split = row["split"]
        base_dir = train_dir if split == "train" else val_dir
        path = base_dir / f"{slide_id}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing embedding parquet for {slide_id}: {path}")
        if pq.read_metadata(path).num_rows == 0:
            raise ValueError(f"Empty embedding parquet for {slide_id}: {path}")
        entry = SlideEntry(
            slide_id=slide_id,
            path=path,
            target=targets[slide_id],
            family=canonical_family(row["record_num"]),
            fold=int(row["fold"]),
        )
        if split == "train":
            train_entries.append(entry)
        else:
            val_entries.append(entry)

    outer_assess = [e for e in train_entries if e.fold == outer_fold]
    if not outer_assess:
        raise ValueError(f"Outer fold {outer_fold} is empty in {roster_path}")
    assess_families = {e.family for e in outer_assess}
    outer_fit = [
        e for e in train_entries if e.fold != outer_fold and e.family not in assess_families
    ]
    if not outer_fit:
        raise ValueError(f"Outer fit partition is empty after family purge for fold {outer_fold}")

    # Deterministic family-grouped inner-val selection stratified by majority assay sign.
    by_family: dict[str, list[SlideEntry]] = {}
    for entry in outer_fit:
        by_family.setdefault(entry.family, []).append(entry)

    pos_families = sorted(
        fam for fam, items in by_family.items() if np.mean([x.target for x in items]) >= 0.0
    )
    neg_families = sorted(
        fam for fam, items in by_family.items() if np.mean([x.target for x in items]) < 0.0
    )
    rng = np.random.default_rng(split_seed + outer_fold)
    inner_val_families: set[str] = set()
    for group in (pos_families, neg_families):
        if not group:
            continue
        n_pick = max(1, int(round(len(group) * inner_val_fraction)))
        chosen = rng.choice(len(group), size=min(n_pick, max(1, len(group) - 1)), replace=False)
        inner_val_families.update(group[int(i)] for i in chosen)

    inner_val = [e for e in outer_fit if e.family in inner_val_families]
    inner_fit = [e for e in outer_fit if e.family not in inner_val_families]
    if not inner_fit or not inner_val:
        raise ValueError("Inner fit/val split produced an empty partition.")

    # Hard leak assertions across all three training-derived partitions.
    f_fit = {e.family for e in inner_fit}
    f_ival = {e.family for e in inner_val}
    if (f_fit & f_ival) or (f_fit & assess_families) or (f_ival & assess_families):
        raise AssertionError("Accession-family leakage detected between fold partitions!")

    return FoldPartitions(
        outer_fold=outer_fold,
        inner_fit=tuple(inner_fit),
        inner_val=tuple(inner_val),
        outer_assess=tuple(outer_assess),
        archived_val=tuple(val_entries),
    )


def read_bag_embeddings(
    path: Path,
    *,
    need_coords: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Read float32 embeddings (N, D) and optional int64/float32 (x, y) coords (N, 2)."""
    columns = ["embedding", "x", "y"] if need_coords else ["embedding"]
    table = pq.read_table(path, columns=columns)
    emb_rows = table.column("embedding").to_pylist()
    if not emb_rows:
        raise ValueError(f"Empty embedding bag: {path}")
    emb = np.asarray(emb_rows, dtype=np.float32)
    coords: np.ndarray | None = None
    if need_coords:
        xs = table.column("x").to_numpy(zero_copy_only=False).astype(np.float32)
        ys = table.column("y").to_numpy(zero_copy_only=False).astype(np.float32)
        coords = np.stack([xs, ys], axis=1)
    return emb, coords


def module_l2_norm(module: nn.Module) -> float:
    sq = 0.0
    for param in module.parameters():
        sq += float(param.detach().float().square().sum().item())
    return float(sq**0.5)


def total_grad_norm(parameters) -> float:
    sq = 0.0
    for param in parameters:
        if param.grad is not None:
            sq += float(param.grad.detach().float().square().sum().item())
    return float(sq**0.5)


def evaluate_regression_metrics(
    preds: np.ndarray, targets: np.ndarray
) -> dict[str, float | int]:
    """Compute MSE, MAE, AUROC, scale statistics, wrong signs, and strong high-risk misses."""
    p = np.asarray(preds, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    diff = p - y
    y_bin = (y >= 0.0).astype(np.int32)
    auroc = (
        float(roc_auc_score(y_bin, p))
        if np.isfinite(p).all() and len(np.unique(y_bin)) == 2
        else float("nan")
    )
    wrong_signs = int(np.sum((p >= 0.0) != (y >= 0.0)))
    strong_hr_mask = y <= STRONG_HIGH_RISK_CUTOFF
    strong_hr_total = int(np.sum(strong_hr_mask))
    strong_hr_misses = int(np.sum(strong_hr_mask & (p >= 0.0)))
    return {
        "mse": float(np.mean(diff * diff)),
        "mae": float(np.mean(np.abs(diff))),
        "auroc": auroc,
        "pred_std": float(np.std(p)),
        "target_std": float(np.std(y)),
        "pred_to_target_std_ratio": float(np.std(p) / max(float(np.std(y)), 1e-12)),
        "wrong_signs": wrong_signs,
        "strong_high_risk_misses": strong_hr_misses,
        "strong_high_risk_total": strong_hr_total,
    }


def detect_grokking(
    train_mse: list[float],
    val_mse: list[float],
    val_auroc: list[float],
    weight_norm: list[float],
    *,
    mem_threshold: float = 0.005,
    min_delay: int = 25,
) -> dict[str, Any]:
    """Flag delayed post-memorization validation gains accompanied by norm shrinkage."""
    tr = np.asarray(train_mse, dtype=np.float64)
    vm = np.asarray(val_mse, dtype=np.float64)
    va = np.asarray(val_auroc, dtype=np.float64)
    wn = np.asarray(weight_norm, dtype=np.float64)
    n_ep = len(tr)
    mem_hits = np.flatnonzero(tr < mem_threshold)
    mem_ep = int(mem_hits[0]) if len(mem_hits) > 0 else None
    best_mse_ep = int(np.nanargmin(vm))
    best_auc_ep = int(np.nanargmax(va)) if np.isfinite(va).any() else 0

    post_mem_auroc_gain = None
    post_mem_mse_rel_drop = None
    grokking_detected = False
    if mem_ep is not None and mem_ep + 1 < n_ep:
        auc_mem = float(va[mem_ep])
        mse_mem = float(vm[mem_ep])
        best_post_auc = float(np.nanmax(va[mem_ep + 1 :]))
        best_post_mse = float(np.nanmin(vm[mem_ep + 1 :]))
        post_mem_auroc_gain = best_post_auc - auc_mem
        post_mem_mse_rel_drop = (mse_mem - best_post_mse) / max(mse_mem, 1e-9)
        norm_fell = float(wn[-1]) < float(wn[mem_ep]) * 0.95
        delayed = (best_mse_ep >= mem_ep + min_delay) or (best_auc_ep >= mem_ep + min_delay)
        grokking_detected = bool(
            delayed
            and norm_fell
            and (post_mem_mse_rel_drop >= 0.10 or post_mem_auroc_gain >= 0.03)
        )

    return {
        "memorization_epoch": mem_ep,
        "best_val_mse_epoch": best_mse_ep,
        "best_val_mse": float(vm[best_mse_ep]),
        "best_val_auroc_epoch": best_auc_ep,
        "best_val_auroc": float(va[best_auc_ep]) if np.isfinite(va[best_auc_ep]) else None,
        "norm_start": float(wn[0]),
        "norm_peak": float(np.max(wn)),
        "norm_end": float(wn[-1]),
        "post_memorization_auroc_gain": post_mem_auroc_gain,
        "post_memorization_mse_rel_drop": post_mem_mse_rel_drop,
        "grokking_detected": grokking_detected,
    }
