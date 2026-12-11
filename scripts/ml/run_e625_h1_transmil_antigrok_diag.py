"""E625: Fold-0 200-epoch unstopped anti-grokking & cold-start diagnostic for E610 TransMIL + PPEG.

Runs one specified arm (designed to launch all 3 arms concurrently on a single
NVIDIA A40 sharing one staged H-optimus-1 L1 CM5 residual90 embedding cache):
  - e610_baseline_lookahead_ppeg: E610 nominal (Lookahead-RAdam lr=2e-4, wd=1e-5, batch 1, no warmup, real-grid PPEG)
  - e625_antigrok_adamw_ppeg:     E625 anti-grokking (5-ep warmup, grad_clip=1.0, accum=8, decoupled AdamW wd=1e-2, head drop=0.5, attn/drop_path=0.1, scaled init, real-grid PPEG)
  - e625_antigrok_adamw_nope:     E625 anti-grokking with PPEG replaced by identity (spatial attribution control)
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch import nn

from ml.models.aggregators.transmil_ppeg import Lookahead, TransMILPPEG
from scripts.ml.grokking_fold_utils import (
    DATA_MAPPING_PATH,
    MAPPING_SHA256,
    ROSTER_PATH,
    ROSTER_SHA256,
    FoldPartitions,
    SlideEntry,
    detect_grokking,
    evaluate_regression_metrics,
    load_fold_partitions,
    module_l2_norm,
    numpy_to_tensor,
    read_bag_embeddings,
    total_grad_norm,
)


EXPERIMENT = "E625"


@dataclass(frozen=True)
class E625ArmConfig:
    name: str
    optimizer_kind: str  # "lookahead_radam" or "adamw"
    ppeg_mode: str  # "real_grid" or "identity"
    lr: float
    weight_decay: float
    warmup_epochs: int
    grad_accum_slides: int
    grad_clip_val: float | None
    dropout: float
    attn_dropout: float
    drop_path: float
    head_dropout: float
    head_init_gain: float
    residual_init_scale: float | None


ARM_CONFIGS: dict[str, E625ArmConfig] = {
    "e610_baseline_lookahead_ppeg": E625ArmConfig(
        name="e610_baseline_lookahead_ppeg",
        optimizer_kind="lookahead_radam",
        ppeg_mode="real_grid",
        lr=2e-4,
        weight_decay=1e-5,
        warmup_epochs=0,
        grad_accum_slides=1,
        grad_clip_val=None,
        dropout=0.1,
        attn_dropout=0.1,
        drop_path=0.0,
        head_dropout=0.0,
        head_init_gain=1.0,
        residual_init_scale=None,
    ),
    "e625_antigrok_adamw_ppeg": E625ArmConfig(
        name="e625_antigrok_adamw_ppeg",
        optimizer_kind="adamw",
        ppeg_mode="real_grid",
        lr=2e-4,
        weight_decay=1e-2,
        warmup_epochs=5,
        grad_accum_slides=8,
        grad_clip_val=1.0,
        dropout=0.1,
        attn_dropout=0.1,
        drop_path=0.1,
        head_dropout=0.5,
        head_init_gain=0.1,
        residual_init_scale=0.5,
    ),
    "e625_antigrok_adamw_nope": E625ArmConfig(
        name="e625_antigrok_adamw_nope",
        optimizer_kind="adamw",
        ppeg_mode="identity",
        lr=2e-4,
        weight_decay=1e-2,
        warmup_epochs=5,
        grad_accum_slides=8,
        grad_clip_val=1.0,
        dropout=0.1,
        attn_dropout=0.1,
        drop_path=0.1,
        head_dropout=0.5,
        head_init_gain=0.1,
        residual_init_scale=0.5,
    ),
}


def _raster_order_bag(
    emb: np.ndarray, coords: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Order tiles in canonical raster order (y, then x) as specified in E610."""
    if len(coords) > 1:
        y = coords[:, 1]
        x = coords[:, 0]
        if bool(np.all((y[:-1] < y[1:]) | ((y[:-1] == y[1:]) & (x[:-1] <= x[1:])))):
            return emb, coords
    order = np.lexsort((coords[:, 0], coords[:, 1]))
    return emb[order], coords[order]


def _adamw_param_groups(
    model: nn.Module, lr: float, weight_decay: float
) -> list[dict[str, Any]]:
    """Split weight decay off LayerNorms, biases, and CLS token."""
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.ndim <= 1
            or name.endswith(".bias")
            or "norm" in name.lower()
            or "cls_token" in name
        ):
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "lr": lr, "weight_decay": weight_decay},
        {"params": no_decay, "lr": lr, "weight_decay": 0.0},
    ]


@torch.no_grad()
def _evaluate_split(
    model: TransMILPPEG,
    entries: tuple[SlideEntry, ...],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    preds = np.empty(len(entries), dtype=np.float64)
    targets = np.array([e.target for e in entries], dtype=np.float64)
    for i, entry in enumerate(entries):
        emb, coords = read_bag_embeddings(entry.path, need_coords=True)
        assert coords is not None
        emb, coords = _raster_order_bag(emb, coords)
        bag_t = numpy_to_tensor(emb, device)
        coords_t = numpy_to_tensor(coords, device)
        pred = model(bag_t, coords_t)
        preds[i] = float(pred.item())
    metrics: dict[str, Any] = evaluate_regression_metrics(preds, targets)
    const_mae = float(np.mean(np.abs(targets - np.mean(targets))))
    ratio = float(metrics["pred_to_target_std_ratio"])
    metrics["constant_mean_mae"] = const_mae
    metrics["scale_gate_pass"] = bool(
        metrics["mae"] < const_mae and 0.5 <= ratio <= 2.0
    )
    return metrics


def run_arm(
    partitions: FoldPartitions,
    arm: E625ArmConfig,
    *,
    epochs: int = 200,
    embed_dim: int = 512,
    num_heads: int = 8,
    num_landmarks: int = 64,
    seed: int = 0,
    device: torch.device | None = None,
    trajectory_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Train one E625 TransMIL+PPEG arm on canonical outer fold with full stability/grokking logging."""
    started = perf_counter()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    first_emb, _ = read_bag_embeddings(partitions.inner_fit[0].path, need_coords=False)
    in_dim = int(first_emb.shape[1])

    model = TransMILPPEG(
        in_dim=in_dim,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_landmarks=num_landmarks,
        ppeg_mode=arm.ppeg_mode,
        dropout=arm.dropout,
        attn_dropout=arm.attn_dropout,
        drop_path=arm.drop_path,
        head_dropout=arm.head_dropout,
        head_init_gain=arm.head_init_gain,
        residual_init_scale=arm.residual_init_scale,
    ).to(device)

    if arm.optimizer_kind == "lookahead_radam":
        base_opt = torch.optim.RAdam(
            model.parameters(), lr=arm.lr, weight_decay=arm.weight_decay
        )
        optimizer: Any = Lookahead(base_opt, k=5, alpha=0.5)
    elif arm.optimizer_kind == "adamw":
        optimizer = torch.optim.AdamW(
            _adamw_param_groups(model, lr=arm.lr, weight_decay=arm.weight_decay)
        )
    else:
        raise ValueError(f"Unknown optimizer_kind: {arm.optimizer_kind}")

    rng = np.random.default_rng(seed + 200)
    fit_entries = partitions.inner_fit

    train_mse_hist: list[float] = []
    ival_mse_hist: list[float] = []
    ival_auc_hist: list[float] = []
    norm_total_hist: list[float] = []
    stall_epochs = 0
    best_ival_mse = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())

    traj_handle = (
        trajectory_jsonl.open("w", encoding="utf-8")
        if trajectory_jsonl is not None
        else None
    )
    try:
        for epoch in range(epochs):
            # Linear LR warmup over warmup_epochs (1e-6 -> arm.lr).
            if arm.warmup_epochs > 0 and epoch < arm.warmup_epochs:
                frac = float(epoch + 1) / float(arm.warmup_epochs)
                cur_lr = 1e-6 + frac * (arm.lr - 1e-6)
            else:
                cur_lr = arm.lr
            for group in optimizer.param_groups:
                group["lr"] = cur_lr

            model.train()
            order = rng.permutation(len(fit_entries))
            optimizer.zero_grad(set_to_none=True)
            accum = 0
            epoch_sq_err = 0.0
            step_grad_norms: list[float] = []

            for step_i, idx in enumerate(order):
                entry = fit_entries[int(idx)]
                emb, coords = read_bag_embeddings(entry.path, need_coords=True)
                assert coords is not None
                emb, coords = _raster_order_bag(emb, coords)
                bag_t = numpy_to_tensor(emb, device)
                coords_t = numpy_to_tensor(coords, device)
                target = torch.tensor(entry.target, dtype=torch.float32, device=device)

                pred = model(bag_t, coords_t)
                loss = (pred - target).square()
                epoch_sq_err += float(loss.detach().item())

                denom = min(arm.grad_accum_slides, len(order) - (step_i - accum))
                (loss / max(denom, 1)).backward()
                accum += 1
                if accum >= arm.grad_accum_slides or step_i == len(order) - 1:
                    if arm.grad_clip_val is not None:
                        nn.utils.clip_grad_norm_(model.parameters(), arm.grad_clip_val)
                    step_grad_norms.append(total_grad_norm(model.parameters()))
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    accum = 0

            train_mse = epoch_sq_err / len(fit_entries)
            ival_metrics = _evaluate_split(model, partitions.inner_val, device)
            if float(ival_metrics["pred_std"]) < 1e-3:
                stall_epochs += 1

            n_enc = module_l2_norm(model.encoder)
            n_agg = model.aggregator_l2_norm()
            n_head = module_l2_norm(model.head)
            n_tot = float((n_enc**2 + n_agg**2 + n_head**2) ** 0.5)
            gap = float(ival_metrics["mse"] - train_mse)
            mean_gn = float(np.mean(step_grad_norms)) if step_grad_norms else 0.0

            train_mse_hist.append(train_mse)
            ival_mse_hist.append(float(ival_metrics["mse"]))
            ival_auc_hist.append(float(ival_metrics["auroc"]))
            norm_total_hist.append(n_tot)

            # Ignore warmup epochs for best-checkpoint selection when warmup is enabled.
            eligible = epoch >= arm.warmup_epochs or epochs <= arm.warmup_epochs
            if eligible and float(ival_metrics["mse"]) < best_ival_mse:
                best_ival_mse = float(ival_metrics["mse"])
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())

            if traj_handle is not None:
                traj_handle.write(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "lr": cur_lr,
                            "train_mse": train_mse,
                            "inner_val_mse": float(ival_metrics["mse"]),
                            "inner_val_mae": float(ival_metrics["mae"]),
                            "inner_val_auroc": float(ival_metrics["auroc"]),
                            "pred_to_target_std_ratio": float(
                                ival_metrics["pred_to_target_std_ratio"]
                            ),
                            "scale_gate_pass": bool(ival_metrics["scale_gate_pass"]),
                            "val_minus_train_loss": gap,
                            "norm_encoder": n_enc,
                            "norm_aggregator": n_agg,
                            "norm_head": n_head,
                            "norm_total": n_tot,
                            "grad_norm_total": mean_gn,
                        }
                    )
                    + "\n"
                )
                traj_handle.flush()

            if epoch == 0 or (epoch + 1) % 5 == 0 or epoch == epochs - 1:
                print(
                    f"[E625 {arm.name}] ep={epoch + 1}/{epochs} lr={cur_lr:.2e} "
                    f"train_mse={train_mse:.5f} ival_mse={ival_metrics['mse']:.5f} "
                    f"ival_auc={ival_metrics['auroc']:.4f} scale_ok={ival_metrics['scale_gate_pass']} "
                    f"norm={n_tot:.2f} elapsed={perf_counter() - started:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        if traj_handle is not None:
            traj_handle.close()

    model.load_state_dict(best_state)
    best_ival = _evaluate_split(model, partitions.inner_val, device)
    outer_assess = _evaluate_split(model, partitions.outer_assess, device)
    archived_val = _evaluate_split(model, partitions.archived_val, device)
    grok = detect_grokking(train_mse_hist, ival_mse_hist, ival_auc_hist, norm_total_hist)
    peak_vram = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    )

    return {
        "experiment": EXPERIMENT,
        "arm": arm.name,
        "ppeg_mode": arm.ppeg_mode,
        "outer_fold": partitions.outer_fold,
        "partition_counts": {
            "inner_fit": len(partitions.inner_fit),
            "inner_val": len(partitions.inner_val),
            "outer_assess": len(partitions.outer_assess),
            "archived_val": len(partitions.archived_val),
        },
        "epochs": epochs,
        "seed": seed,
        "device": str(device),
        "peak_vram_bytes": peak_vram,
        "cold_start_stall_epochs": stall_epochs,
        "best_inner_val_epoch": best_epoch,
        "best_inner_val_metrics": best_ival,
        "outer_assess_metrics": outer_assess,
        "archived_val_descriptive_metrics": archived_val,
        "final_train_mse": float(train_mse_hist[-1]),
        "final_inner_val_mse": float(ival_mse_hist[-1]),
        "grokking_summary": grok,
        "elapsed_seconds": perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=sorted(ARM_CONFIGS), required=True)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--roster", type=Path, default=ROSTER_PATH)
    parser.add_argument("--data-mapping", type=Path, default=DATA_MAPPING_PATH)
    parser.add_argument("--outer-fold", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--embed-dim", type=int, default=512)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--num-landmarks", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--trajectory-jsonl", type=Path, default=None)
    args = parser.parse_args()

    os.umask(0o077)
    partitions = load_fold_partitions(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        roster_path=args.roster,
        roster_sha256=ROSTER_SHA256,
        data_mapping_path=args.data_mapping,
        mapping_sha256=MAPPING_SHA256,
        outer_fold=args.outer_fold,
    )
    summary = run_arm(
        partitions,
        ARM_CONFIGS[args.arm],
        epochs=args.epochs,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        num_landmarks=args.num_landmarks,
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
