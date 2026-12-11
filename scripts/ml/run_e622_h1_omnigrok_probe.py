"""GPU-parallel 32-arm Omnigrok & lazy-to-rich MLP probe on cached H1 Residual90 slide means (E622).

Computes exact slide-level mean embeddings once from the pinned H-optimus-1 L1 CM5
residual90 train (1,428) and validation (304) bags, verifies the normalized alpha-1
ridge anchor (E563), and runs all 32 arms of the grid:

    init_scale   in (0.01, 0.1, 1.0, 3.0)
    weight_decay in (0.0, 1e-3, 1e-2, 1e-1)
    dropout      in (0.0, 0.5)

simultaneously in lockstep on a single GPU via a 32-way batched 2-layer MLP
(1536 -> 256 -> 1) with exact per-arm decoupled AdamW updates over 500 epochs,
constant LR, and no early stopping.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from sklearn.metrics import roc_auc_score

from ml.data.datasets._sources import available_slides, load_labeled_slides
from ml.data.datasets.labels import LabelMode


EXPERIMENT = "E622"
INIT_SCALES: tuple[float, ...] = (0.01, 0.1, 1.0, 3.0)
WEIGHT_DECAYS: tuple[float, ...] = (0.0, 1e-3, 1e-2, 1e-1)
DROPOUTS: tuple[float, ...] = (0.0, 0.5)
SAMPLE_EPOCHS: tuple[int, ...] = (
    0,
    1,
    2,
    5,
    10,
    20,
    35,
    50,
    75,
    100,
    150,
    200,
    300,
    400,
    499,
)


@dataclass(frozen=True)
class ArmSpec:
    index: int
    name: str
    init_scale: float
    weight_decay: float
    dropout: float


def build_grid(
    init_scales: tuple[float, ...] = INIT_SCALES,
    weight_decays: tuple[float, ...] = WEIGHT_DECAYS,
    dropouts: tuple[float, ...] = DROPOUTS,
) -> list[ArmSpec]:
    """Return the Cartesian product of Omnigrok probe arms."""
    arms: list[ArmSpec] = []
    idx = 0
    for gain in init_scales:
        for wd in weight_decays:
            for drop in dropouts:
                name = f"gain_{gain:g}_wd_{wd:g}_drop_{drop:g}"
                arms.append(
                    ArmSpec(
                        index=idx,
                        name=name,
                        init_scale=float(gain),
                        weight_decay=float(wd),
                        dropout=float(drop),
                    )
                )
                idx += 1
    return arms


def _bag_mean(path: Path) -> np.ndarray:
    """Stream one Parquet bag via zero-copy PyArrow and return its exact float64-accumulated mean."""
    total: np.ndarray | None = None
    count = 0
    with pq.ParquetFile(path) as source:
        for batch in source.iter_batches(
            batch_size=4096, columns=["embedding"], use_threads=False
        ):
            col = batch.column(0)
            n = len(col)
            if n == 0:
                continue
            if col.null_count != 0:
                raise ValueError(f"Unexpected null embeddings in {path}")
            if pa.types.is_fixed_size_list(col.type):
                dim = int(col.type.list_size)
                vals = col.flatten().to_numpy(zero_copy_only=False)
            elif pa.types.is_list(col.type) or pa.types.is_large_list(col.type):
                offsets = col.offsets.to_numpy(zero_copy_only=False)
                diffs = np.diff(offsets)
                dim = int(diffs[0])
                if not bool(np.all(diffs == dim)):
                    raise ValueError(f"Inconsistent embedding lengths in {path}")
                vals = col.flatten().to_numpy(zero_copy_only=False)
            else:
                raise TypeError(f"Unsupported embedding column type: {col.type}")
            mat = np.asarray(vals, dtype=np.float32).reshape(n, dim)
            batch_sum = mat.sum(axis=0, dtype=np.float64)
            if total is None:
                total = batch_sum
            else:
                total += batch_sum
            count += n
    if total is None or count == 0:
        raise ValueError(f"Empty embedding bag: {path}")
    return (total / count).astype(np.float32)


def load_split_means(
    embeddings_dir: Path,
    data_mapping: Path,
    split: str,
    workers: int = 8,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Compute exact slide means and targets for a split using production label rules."""
    slides = load_labeled_slides(data_mapping, LabelMode.INDEX)
    present = available_slides({1: embeddings_dir})
    nonempty = {
        sid
        for sid in present
        if pq.read_metadata(embeddings_dir / f"{sid}.parquet").num_rows > 0
    }
    subset = slides[slides["name"].isin(nonempty)].reset_index(drop=True)
    if "split" in subset.columns:
        unexpected = subset.loc[subset["split"].ne(split), "name"]
        if not unexpected.empty:
            raise ValueError(
                f"Split '{split}' contains unexpected slide(s): "
                f"{', '.join(unexpected.head(5))}"
            )
    subset = subset.sort_values("name").reset_index(drop=True)
    slide_ids = subset["name"].tolist()
    targets = subset["mammaprint_index"].to_numpy(dtype=np.float32)
    if len(slide_ids) == 0 or not np.isfinite(targets).all():
        raise ValueError(f"Invalid or empty targets for split '{split}'")
    paths = [embeddings_dir / f"{sid}.parquet" for sid in slide_ids]
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        means = np.stack(list(pool.map(_bag_mean, paths)), axis=0)
    print(
        f"[E622] Computed {len(slide_ids)} '{split}' slide means in {perf_counter() - started:.1f}s",
        file=sys.stderr,
        flush=True,
    )
    return means, targets, slide_ids


def normalized_ridge_anchor(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    alpha: float = 1.0,
) -> dict[str, float]:
    """Fit E563-style centered-feature-energy normalized alpha-1 ridge as anchor."""
    xt = x_train.astype(np.float64, copy=False)
    yt = y_train.astype(np.float64, copy=False)
    xv = x_val.astype(np.float64, copy=False)
    yv = y_val.astype(np.float64, copy=False)
    center = xt.mean(axis=0)
    xc = xt - center
    energy = float(np.mean(np.sum(xc * xc, axis=1)))
    gram = (xc @ xc.T) / energy
    y_mean = float(yt.mean())
    dual = np.linalg.solve(
        gram + alpha * np.eye(len(xt), dtype=np.float64), yt - y_mean
    )
    preds = (((xv - center) @ xc.T) / energy) @ dual + y_mean
    return {
        "val_mse": float(np.mean((preds - yv) ** 2)),
        "val_mae": float(np.mean(np.abs(preds - yv))),
        "val_auroc": float(roc_auc_score((yv >= 0.0).astype(np.int32), preds)),
    }


class BatchedParallelMLP:
    """Run A independent 2-layer MLPs with per-arm init, dropout, and AdamW in parallel."""

    def __init__(
        self,
        arms: list[ArmSpec],
        in_dim: int,
        hidden_dim: int,
        lr: float,
        seed: int,
        device: torch.device,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        self.arms = arms
        self.num_arms = len(arms)
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.lr = float(lr)
        self.beta1, self.beta2 = betas
        self.eps = float(eps)
        self.device = device
        self.step_count = 0

        # Initialize each arm deterministically with exact Xavier uniform bounds.
        gen = torch.Generator(device="cpu").manual_seed(seed)
        w1_list: list[torch.Tensor] = []
        w2_list: list[torch.Tensor] = []
        for arm in arms:
            w1 = torch.empty((hidden_dim, in_dim), dtype=torch.float32)
            w2 = torch.empty((1, hidden_dim), dtype=torch.float32)
            bound1 = arm.init_scale * math.sqrt(6.0 / (in_dim + hidden_dim))
            bound2 = arm.init_scale * math.sqrt(6.0 / (hidden_dim + 1))
            w1.uniform_(-bound1, bound1, generator=gen)
            w2.uniform_(-bound2, bound2, generator=gen)
            w1_list.append(w1)
            w2_list.append(w2)

        self.w1 = torch.stack(w1_list, dim=0).to(device).requires_grad_(True)
        self.b1 = torch.zeros(
            (self.num_arms, 1, hidden_dim), dtype=torch.float32, device=device
        ).requires_grad_(True)
        self.w2 = torch.stack(w2_list, dim=0).to(device).requires_grad_(True)
        self.b2 = torch.zeros(
            (self.num_arms, 1, 1), dtype=torch.float32, device=device
        ).requires_grad_(True)

        self.params = [self.w1, self.b1, self.w2, self.b2]
        self.exp_avg = [torch.zeros_like(p) for p in self.params]
        self.exp_avg_sq = [torch.zeros_like(p) for p in self.params]

        self.wd = torch.tensor(
            [arm.weight_decay for arm in arms], dtype=torch.float32, device=device
        ).view(self.num_arms, 1, 1)
        self.keep_prob = torch.tensor(
            [1.0 - arm.dropout for arm in arms], dtype=torch.float32, device=device
        ).view(self.num_arms, 1, 1)
        self.has_dropout = any(arm.dropout > 0.0 for arm in arms)

    def forward(
        self,
        x: torch.Tensor,
        *,
        training: bool,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Forward pass across all A arms: x (B, D) -> preds (A, B)."""
        batch = x.shape[0]
        h_in = x.unsqueeze(0).expand(self.num_arms, batch, self.in_dim)
        if training and self.has_dropout:
            u1 = torch.rand(
                (self.num_arms, batch, self.in_dim),
                generator=rng,
                device=self.device,
                dtype=torch.float32,
            )
            m1 = (u1 < self.keep_prob).to(torch.float32) / self.keep_prob
            h_in = h_in * m1

        h = torch.bmm(h_in, self.w1.transpose(1, 2)) + self.b1  # (A, B, H)
        h = torch.relu(h)

        if training and self.has_dropout:
            u2 = torch.rand(
                (self.num_arms, batch, self.hidden_dim),
                generator=rng,
                device=self.device,
                dtype=torch.float32,
            )
            m2 = (u2 < self.keep_prob).to(torch.float32) / self.keep_prob
            h = h * m2

        out = torch.bmm(h, self.w2.transpose(1, 2)) + self.b2  # (A, B, 1)
        return out.squeeze(-1)

    @torch.no_grad()
    def adamw_step(self) -> None:
        """Exact per-arm decoupled AdamW step matching torch.optim.AdamW."""
        self.step_count += 1
        bc1 = 1.0 - self.beta1**self.step_count
        bc2 = 1.0 - self.beta2**self.step_count
        step_size = self.lr / bc1
        sqrt_bc2 = math.sqrt(bc2)

        decay_factor = 1.0 - self.lr * self.wd
        for param, m, v in zip(
            self.params, self.exp_avg, self.exp_avg_sq, strict=True
        ):
            grad = param.grad
            assert grad is not None
            param.mul_(decay_factor)
            m.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
            v.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)
            denom = (v.sqrt() / sqrt_bc2).add_(self.eps)
            param.addcdiv_(m, denom, value=-step_size)
            param.grad = None

    @torch.no_grad()
    def l2_norms(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return per-arm L2 norms: (total, layer1, layer2)."""
        n1_sq = (
            self.w1.detach().float().square().sum(dim=(1, 2))
            + self.b1.detach().float().square().sum(dim=(1, 2))
        )
        n2_sq = (
            self.w2.detach().float().square().sum(dim=(1, 2))
            + self.b2.detach().float().square().sum(dim=(1, 2))
        )
        total = (n1_sq + n2_sq).sqrt().cpu().numpy()
        return total, n1_sq.sqrt().cpu().numpy(), n2_sq.sqrt().cpu().numpy()


def run_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    arms: list[ArmSpec] | None = None,
    hidden_dim: int = 256,
    epochs: int = 500,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 0,
    device: torch.device | None = None,
    memorization_mse_threshold: float = 0.005,
    trajectory_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Train all probe arms simultaneously on one device and analyze grokking."""
    started = perf_counter()
    if arms is None:
        arms = build_grid()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    xt = torch.from_numpy(x_train.astype(np.float32, copy=False)).to(device)
    yt = torch.from_numpy(y_train.astype(np.float32, copy=False)).to(device)
    xv = torch.from_numpy(x_val.astype(np.float32, copy=False)).to(device)
    yv = torch.from_numpy(y_val.astype(np.float32, copy=False)).to(device)
    yv_bin = (y_val >= 0.0).astype(np.int32)
    n_train = len(x_train)

    model = BatchedParallelMLP(
        arms=arms,
        in_dim=x_train.shape[1],
        hidden_dim=hidden_dim,
        lr=lr,
        seed=seed,
        device=device,
    )
    perm_gen = torch.Generator(device="cpu").manual_seed(seed + 1000)
    drop_gen = torch.Generator(device=device).manual_seed(seed + 2000)

    n_arms = len(arms)
    train_mse_hist = np.empty((epochs, n_arms), dtype=np.float64)
    val_mse_hist = np.empty((epochs, n_arms), dtype=np.float64)
    val_mae_hist = np.empty((epochs, n_arms), dtype=np.float64)
    val_auroc_hist = np.empty((epochs, n_arms), dtype=np.float64)
    norm_hist = np.empty((epochs, n_arms), dtype=np.float64)

    traj_handle = (
        trajectory_jsonl.open("w", encoding="utf-8")
        if trajectory_jsonl is not None
        else None
    )
    try:
        for epoch in range(epochs):
            order = torch.randperm(n_train, generator=perm_gen)
            for start in range(0, n_train, batch_size):
                idx = order[start : start + batch_size].to(device)
                preds = model.forward(xt[idx], training=True, rng=drop_gen)
                diff = preds - yt[idx].unsqueeze(0)
                # Mean over batch per arm, summed across independent arms.
                loss = diff.square().mean(dim=1).sum()
                loss.backward()
                model.adamw_step()

            with torch.no_grad():
                tr_preds = model.forward(xt, training=False)
                va_preds = model.forward(xv, training=False)
                tr_mse = (
                    (tr_preds - yt.unsqueeze(0)).square().mean(dim=1).cpu().numpy()
                )
                va_diff = va_preds - yv.unsqueeze(0)
                va_mse = va_diff.square().mean(dim=1).cpu().numpy()
                va_mae = va_diff.abs().mean(dim=1).cpu().numpy()
                va_preds_np = va_preds.cpu().numpy()
                norms, _, _ = model.l2_norms()

            aucs = np.empty(n_arms, dtype=np.float64)
            for k in range(n_arms):
                if np.isfinite(va_preds_np[k]).all() and len(np.unique(yv_bin)) == 2:
                    aucs[k] = float(roc_auc_score(yv_bin, va_preds_np[k]))
                else:
                    aucs[k] = float("nan")

            train_mse_hist[epoch] = tr_mse
            val_mse_hist[epoch] = va_mse
            val_mae_hist[epoch] = va_mae
            val_auroc_hist[epoch] = aucs
            norm_hist[epoch] = norms

            if traj_handle is not None:
                traj_handle.write(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "train_mse": tr_mse.tolist(),
                            "val_mse": va_mse.tolist(),
                            "val_mae": va_mae.tolist(),
                            "val_auroc": aucs.tolist(),
                            "weight_norm_l2": norms.tolist(),
                        }
                    )
                    + "\n"
                )
                if epoch % 25 == 0 or epoch == epochs - 1:
                    traj_handle.flush()
    finally:
        if traj_handle is not None:
            traj_handle.close()

    # Summarize every arm and evaluate the grokking detector.
    arm_summaries: list[dict[str, Any]] = []
    grokking_arms: list[str] = []
    for arm in arms:
        k = arm.index
        tr = train_mse_hist[:, k]
        vm = val_mse_hist[:, k]
        vmae = val_mae_hist[:, k]
        vauc = val_auroc_hist[:, k]
        wn = norm_hist[:, k]

        mem_hits = np.flatnonzero(tr < memorization_mse_threshold)
        mem_ep = int(mem_hits[0]) if len(mem_hits) > 0 else None
        best_mse_ep = int(np.nanargmin(vm))
        best_mae_ep = int(np.nanargmin(vmae))
        best_auc_ep = int(np.nanargmax(vauc))

        post_mem_auroc_gain = None
        post_mem_mse_rel_drop = None
        grokking_detected = False
        if mem_ep is not None and mem_ep + 1 < epochs:
            auc_at_mem = float(vauc[mem_ep])
            mse_at_mem = float(vm[mem_ep])
            best_post_auc = float(np.nanmax(vauc[mem_ep + 1 :]))
            best_post_mse = float(np.nanmin(vm[mem_ep + 1 :]))
            post_mem_auroc_gain = best_post_auc - auc_at_mem
            post_mem_mse_rel_drop = (mse_at_mem - best_post_mse) / max(mse_at_mem, 1e-9)
            norm_fell = float(wn[-1]) < float(wn[mem_ep]) * 0.95
            delayed = (best_mse_ep >= mem_ep + 25) or (best_auc_ep >= mem_ep + 25)
            grokking_detected = bool(
                delayed
                and norm_fell
                and (post_mem_mse_rel_drop >= 0.10 or post_mem_auroc_gain >= 0.03)
            )
            if grokking_detected:
                grokking_arms.append(arm.name)

        key_epochs = sorted(
            {e for e in SAMPLE_EPOCHS if e < epochs}
            | {0, epochs - 1, best_mse_ep, best_auc_ep}
            | ({mem_ep} if mem_ep is not None else set())
        )
        sampled_curve = [
            {
                "epoch": int(e),
                "train_mse": float(tr[e]),
                "val_mse": float(vm[e]),
                "val_mae": float(vmae[e]),
                "val_auroc": float(vauc[e]),
                "weight_norm_l2": float(wn[e]),
            }
            for e in key_epochs
        ]

        arm_summaries.append(
            {
                "arm": arm.name,
                "init_scale": arm.init_scale,
                "weight_decay": arm.weight_decay,
                "dropout": arm.dropout,
                "memorization_epoch": mem_ep,
                "best_val_mse": float(vm[best_mse_ep]),
                "best_val_mse_epoch": best_mse_ep,
                "best_val_mae": float(vmae[best_mae_ep]),
                "best_val_mae_epoch": best_mae_ep,
                "best_val_auroc": float(vauc[best_auc_ep]),
                "best_val_auroc_epoch": best_auc_ep,
                "final_train_mse": float(tr[-1]),
                "final_val_mse": float(vm[-1]),
                "final_val_mae": float(vmae[-1]),
                "final_val_auroc": float(vauc[-1]),
                "norm_start": float(wn[0]),
                "norm_peak": float(np.max(wn)),
                "norm_end": float(wn[-1]),
                "post_memorization_auroc_gain": post_mem_auroc_gain,
                "post_memorization_mse_rel_drop": post_mem_mse_rel_drop,
                "grokking_detected": grokking_detected,
                "sampled_curve": sampled_curve,
            }
        )

    ridge = normalized_ridge_anchor(x_train, y_train, x_val, y_val, alpha=1.0)
    peak_vram_bytes = (
        int(torch.cuda.max_memory_allocated(device))
        if device.type == "cuda"
        else 0
    )

    return {
        "experiment": EXPERIMENT,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "cpu",
        "peak_vram_bytes": peak_vram_bytes,
        "train_slides": int(len(x_train)),
        "val_slides": int(len(x_val)),
        "feature_dim": int(x_train.shape[1]),
        "hidden_dim": int(hidden_dim),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "seed": int(seed),
        "num_parallel_arms": n_arms,
        "memorization_mse_threshold": float(memorization_mse_threshold),
        "ridge_anchor": ridge,
        "grokking_arms": grokking_arms,
        "any_grokking_detected": bool(grokking_arms),
        "arms": arm_summaries,
        "elapsed_seconds": perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument(
        "--data-mapping",
        type=Path,
        default=Path("/mnt/projects/mammaprint/data_mapping.csv"),
    )
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--trajectory-jsonl", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    os.umask(0o077)
    x_train, y_train, _ = load_split_means(
        args.train_dir, args.data_mapping, "train", workers=args.workers
    )
    x_val, y_val, _ = load_split_means(
        args.val_dir, args.data_mapping, "val", workers=args.workers
    )
    summary = run_probe(
        x_train,
        y_train,
        x_val,
        y_val,
        hidden_dim=args.hidden_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        trajectory_jsonl=args.trajectory_jsonl,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
