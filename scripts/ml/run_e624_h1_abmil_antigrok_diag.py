"""E624: Fold-0 200-epoch unstopped anti-grokking diagnostic for E609 gated ABMIL on 512-tile bags.

Runs one specified arm (designed to launch all 4 arms concurrently on a single
NVIDIA A40 sharing one staged H-optimus-1 L1 CM5 residual90 embedding cache):
  - e609_baseline_512:          E609 arm A default (gain=1.0, uniform wd=1e-3, drop=0.25, std AttentionMIL, const LR)
  - e609_baseline_512_repl:     E609 arm B default (+ p=0.25 outer-fit mean tile replacement)
  - e624_antigrok_512_const:    E624 anti-grokking (gain=0.1, encoder+head wd=1e-2/drop=0.5, agg wd=0/z-scored beta=5, const LR)
  - e624_antigrok_512_repl_cos: E624 full prescription (+ p=0.25 tile replacement, slow cosine to 1e-5)
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch import nn

from torch.nn.functional import linear as linear_fn

from ml.models.aggregators import AttentionMIL
from ml.models.attention_diagnostics import attention_deletion
from ml.models.encoders import TileProjector
from ml.models.heads import LinearHead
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


EXPERIMENT = "E624"


@dataclass(frozen=True)
class E624ArmConfig:
    name: str
    init_gain: float | None
    use_layernorm: bool
    encoder_head_dropout: float
    encoder_head_wd: float
    agg_wd: float
    agg_lr_scale: float
    standardize_logits: bool
    logit_scale: float
    tile_replace_prob: float
    scheduler: str  # "constant" or "cosine"
    lr: float = 1e-4
    eta_min: float = 1e-5


ARM_CONFIGS: dict[str, E624ArmConfig] = {
    "e609_baseline_512": E624ArmConfig(
        name="e609_baseline_512",
        init_gain=None,
        use_layernorm=True,
        encoder_head_dropout=0.25,
        encoder_head_wd=1e-3,
        agg_wd=1e-3,
        agg_lr_scale=1.0,
        standardize_logits=False,
        logit_scale=1.0,
        tile_replace_prob=0.0,
        scheduler="constant",
    ),
    "e609_baseline_512_repl": E624ArmConfig(
        name="e609_baseline_512_repl",
        init_gain=None,
        use_layernorm=True,
        encoder_head_dropout=0.25,
        encoder_head_wd=1e-3,
        agg_wd=1e-3,
        agg_lr_scale=1.0,
        standardize_logits=False,
        logit_scale=1.0,
        tile_replace_prob=0.25,
        scheduler="constant",
    ),
    "e624_antigrok_512_const": E624ArmConfig(
        name="e624_antigrok_512_const",
        init_gain=0.1,
        use_layernorm=True,
        encoder_head_dropout=0.5,
        encoder_head_wd=1e-2,
        agg_wd=0.0,
        agg_lr_scale=5.0,
        standardize_logits=True,
        logit_scale=5.0,
        tile_replace_prob=0.0,
        scheduler="constant",
    ),
    "e624_antigrok_512_repl_cos": E624ArmConfig(
        name="e624_antigrok_512_repl_cos",
        init_gain=0.1,
        use_layernorm=True,
        encoder_head_dropout=0.5,
        encoder_head_wd=1e-2,
        agg_wd=0.0,
        agg_lr_scale=5.0,
        standardize_logits=True,
        logit_scale=5.0,
        tile_replace_prob=0.25,
        scheduler="cosine",
    ),
}


class E624ABMILModel(nn.Module):
    def __init__(
        self,
        in_dim: int,
        proj_dim: int,
        attention_dim: int,
        arm: E624ArmConfig,
    ) -> None:
        super().__init__()
        self.encoder = TileProjector(
            in_dim=in_dim,
            out_dim=proj_dim,
            dropout=arm.encoder_head_dropout,
            hidden_dim=proj_dim,
            use_layernorm=arm.use_layernorm,
            weight_init_gain=arm.init_gain,
        )
        self.aggregator = AttentionMIL(
            feature_dim=proj_dim,
            attention_dim=attention_dim,
            standardize_logits=arm.standardize_logits,
            logit_scale=arm.logit_scale,
        )
        self.head = LinearHead(
            in_dim=proj_dim,
            out_dim=1,
            dropout=arm.encoder_head_dropout,
            weight_init_gain=1.0 if arm.init_gain is None else arm.init_gain,
        )

    def forward(self, bag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tiles = self.encoder(bag)
        slide_vec, attn = self.aggregator(tiles)
        pred = self.head(slide_vec).squeeze(-1)
        return pred, attn


def compute_fit_tile_mean(
    entries: tuple[SlideEntry, ...], workers: int = 4
) -> np.ndarray:
    """Compute the exact mean tile embedding across inner_fit slides only."""

    def _sum_count(entry: SlideEntry) -> tuple[np.ndarray, int]:
        emb, _ = read_bag_embeddings(entry.path, need_coords=False)
        return emb.sum(axis=0, dtype=np.float64), len(emb)

    total: np.ndarray | None = None
    count = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for part_sum, part_n in pool.map(_sum_count, entries):
            total = part_sum if total is None else total + part_sum
            count += part_n
    if total is None or count == 0:
        raise ValueError("Cannot compute fold-training tile mean from empty slides.")
    return (total / count).astype(np.float32)


def _sample_bag_for_training(
    bag: np.ndarray,
    *,
    train_tile_cap: int,
    replace_prob: float,
    fold_mean_tile: np.ndarray | None,
    rng: np.random.Generator,
) -> np.ndarray:
    if len(bag) > train_tile_cap:
        idx = rng.choice(len(bag), size=train_tile_cap, replace=False)
        bag = np.array(bag[idx], dtype=np.float32, copy=True, order="C")
    else:
        bag = np.array(bag, dtype=np.float32, copy=True, order="C")
    if replace_prob > 0.0:
        if fold_mean_tile is None:
            raise ValueError("fold_mean_tile is required when replace_prob > 0.")
        mask = rng.random(len(bag)) < replace_prob
        if mask.any():
            bag[mask] = fold_mean_tile
    return bag


@torch.no_grad()
def _evaluate_split(
    model: E624ABMILModel,
    entries: tuple[SlideEntry, ...],
    device: torch.device,
    *,
    compute_faithfulness: bool = False,
    faithfulness_seed: int = 0,
) -> tuple[dict[str, Any], list[float], list[float]]:
    model.eval()
    preds = np.empty(len(entries), dtype=np.float64)
    targets = np.array([e.target for e in entries], dtype=np.float64)
    ess_fracs: list[float] = []
    top_masses: list[float] = []
    faith_scores: list[float] = []
    gen = torch.Generator(device="cpu").manual_seed(faithfulness_seed)

    for i, entry in enumerate(entries):
        bag_np, _ = read_bag_embeddings(entry.path, need_coords=False)
        bag = numpy_to_tensor(bag_np, device)
        tiles = model.encoder(bag)
        values, logits = model.aggregator.attention_inputs(tiles)
        weights = logits.float().softmax(dim=0)
        slide_vec = torch.mv(values.t(), weights.to(values.dtype))
        pred = model.head(slide_vec).squeeze(-1)
        preds[i] = float(pred.item())
        count = weights.numel()
        decile_size = (count + 9) // 10
        ess_fracs.append(float(1.0 / (count * weights.square().sum().item())))
        top_masses.append(float(weights.topk(decile_size).values.sum().item()))
        if compute_faithfulness and count >= 20:
            tile_scores = linear_fn(values, model.head.linear.weight).squeeze(-1)
            res = attention_deletion(logits, tile_scores, gen, random_repeats=20)
            faith_scores.append(float(res.faithfulness))

    metrics: dict[str, Any] = evaluate_regression_metrics(preds, targets)
    metrics["attention_ess_frac"] = float(np.mean(ess_fracs))
    metrics["attention_top_decile_mass"] = float(np.mean(top_masses))
    if compute_faithfulness:
        metrics["attention_faithfulness"] = (
            float(np.mean(faith_scores)) if faith_scores else None
        )
    return metrics, ess_fracs, top_masses


def run_arm(
    partitions: FoldPartitions,
    arm: E624ArmConfig,
    *,
    epochs: int = 200,
    train_tile_cap: int = 512,
    grad_accum_slides: int = 8,
    proj_dim: int = 256,
    attention_dim: int = 256,
    seed: int = 0,
    device: torch.device | None = None,
    trajectory_jsonl: Path | None = None,
    workers: int = 4,
) -> dict[str, Any]:
    """Train one E624 arm on canonical outer fold with per-epoch grokking & ESS logging."""
    started = perf_counter()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    first_emb, _ = read_bag_embeddings(partitions.inner_fit[0].path, need_coords=False)
    in_dim = int(first_emb.shape[1])

    fold_mean_tile = (
        compute_fit_tile_mean(partitions.inner_fit, workers=workers)
        if arm.tile_replace_prob > 0.0
        else None
    )

    model = E624ABMILModel(
        in_dim=in_dim,
        proj_dim=proj_dim,
        attention_dim=attention_dim,
        arm=arm,
    ).to(device)

    optimizer = torch.optim.AdamW(
        [
            {
                "params": list(model.encoder.parameters())
                + list(model.head.parameters()),
                "lr": arm.lr,
                "weight_decay": arm.encoder_head_wd,
            },
            {
                "params": list(model.aggregator.parameters()),
                "lr": arm.lr * arm.agg_lr_scale,
                "weight_decay": arm.agg_wd,
            },
        ]
    )
    if arm.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(epochs, 1), eta_min=arm.eta_min
        )
    else:
        scheduler = torch.optim.lr_scheduler.ConstantLR(
            optimizer, factor=1.0, total_iters=0
        )

    rng = np.random.default_rng(seed + 100)
    fit_entries = partitions.inner_fit

    train_mse_hist: list[float] = []
    ival_mse_hist: list[float] = []
    ival_auc_hist: list[float] = []
    norm_total_hist: list[float] = []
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
            model.train()
            order = rng.permutation(len(fit_entries))
            optimizer.zero_grad(set_to_none=True)
            accum = 0
            epoch_sq_err = 0.0
            step_grad_norms: list[float] = []

            for step_i, idx in enumerate(order):
                entry = fit_entries[int(idx)]
                bag_np, _ = read_bag_embeddings(entry.path, need_coords=False)
                sampled = _sample_bag_for_training(
                    bag_np,
                    train_tile_cap=train_tile_cap,
                    replace_prob=arm.tile_replace_prob,
                    fold_mean_tile=fold_mean_tile,
                    rng=rng,
                )
                bag = numpy_to_tensor(sampled, device)
                target = torch.tensor(entry.target, dtype=torch.float32, device=device)
                pred, _ = model(bag)
                loss = (pred - target).square()
                epoch_sq_err += float(loss.detach().item())

                denom = min(grad_accum_slides, len(order) - (step_i - accum))
                (loss / max(denom, 1)).backward()
                accum += 1
                if accum >= grad_accum_slides or step_i == len(order) - 1:
                    step_grad_norms.append(total_grad_norm(model.parameters()))
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    accum = 0

            scheduler.step()
            train_mse = epoch_sq_err / len(fit_entries)
            ival_metrics, _, _ = _evaluate_split(
                model, partitions.inner_val, device, compute_faithfulness=False
            )
            n_enc = module_l2_norm(model.encoder)
            n_agg = module_l2_norm(model.aggregator)
            n_head = module_l2_norm(model.head)
            n_tot = float((n_enc**2 + n_agg**2 + n_head**2) ** 0.5)
            gap = float(ival_metrics["mse"] - train_mse)
            mean_gn = float(np.mean(step_grad_norms)) if step_grad_norms else 0.0

            train_mse_hist.append(train_mse)
            ival_mse_hist.append(float(ival_metrics["mse"]))
            ival_auc_hist.append(float(ival_metrics["auroc"]))
            norm_total_hist.append(n_tot)

            if float(ival_metrics["mse"]) < best_ival_mse:
                best_ival_mse = float(ival_metrics["mse"])
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())

            if traj_handle is not None:
                traj_handle.write(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "train_mse": train_mse,
                            "inner_val_mse": float(ival_metrics["mse"]),
                            "inner_val_mae": float(ival_metrics["mae"]),
                            "inner_val_auroc": float(ival_metrics["auroc"]),
                            "val_minus_train_loss": gap,
                            "norm_encoder": n_enc,
                            "norm_aggregator": n_agg,
                            "norm_head": n_head,
                            "norm_total": n_tot,
                            "grad_norm_total": mean_gn,
                            "attention_ess_frac": float(ival_metrics["attention_ess_frac"]),
                            "attention_top_decile_mass": float(
                                ival_metrics["attention_top_decile_mass"]
                            ),
                            "lr_head": float(optimizer.param_groups[0]["lr"]),
                            "lr_agg": float(optimizer.param_groups[1]["lr"]),
                        }
                    )
                    + "\n"
                )
                traj_handle.flush()

            if epoch == 0 or (epoch + 1) % 5 == 0 or epoch == epochs - 1:
                print(
                    f"[E624 {arm.name}] ep={epoch + 1}/{epochs} "
                    f"train_mse={train_mse:.5f} ival_mse={ival_metrics['mse']:.5f} "
                    f"ival_auc={ival_metrics['auroc']:.4f} ess={ival_metrics['attention_ess_frac']:.3f} "
                    f"norm={n_tot:.2f} elapsed={perf_counter() - started:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        if traj_handle is not None:
            traj_handle.close()

    # Evaluate best inner-val checkpoint on outer-fold assess and archived val (descriptive).
    model.load_state_dict(best_state)
    best_ival, _, _ = _evaluate_split(
        model,
        partitions.inner_val,
        device,
        compute_faithfulness=True,
        faithfulness_seed=seed,
    )
    outer_assess_metrics, _, _ = _evaluate_split(
        model,
        partitions.outer_assess,
        device,
        compute_faithfulness=True,
        faithfulness_seed=seed + 1,
    )
    archived_val_metrics, _, _ = _evaluate_split(
        model,
        partitions.archived_val,
        device,
        compute_faithfulness=False,
    )
    grok = detect_grokking(train_mse_hist, ival_mse_hist, ival_auc_hist, norm_total_hist)
    peak_vram = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    )

    return {
        "experiment": EXPERIMENT,
        "arm": arm.name,
        "outer_fold": partitions.outer_fold,
        "partition_counts": {
            "inner_fit": len(partitions.inner_fit),
            "inner_val": len(partitions.inner_val),
            "outer_assess": len(partitions.outer_assess),
            "archived_val": len(partitions.archived_val),
        },
        "epochs": epochs,
        "train_tile_cap": train_tile_cap,
        "grad_accum_slides": grad_accum_slides,
        "seed": seed,
        "device": str(device),
        "peak_vram_bytes": peak_vram,
        "best_inner_val_epoch": best_epoch,
        "best_inner_val_metrics": best_ival,
        "outer_assess_metrics": outer_assess_metrics,
        "archived_val_descriptive_metrics": archived_val_metrics,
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
    parser.add_argument("--train-tile-cap", type=int, default=512)
    parser.add_argument("--grad-accum-slides", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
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
        train_tile_cap=args.train_tile_cap,
        grad_accum_slides=args.grad_accum_slides,
        seed=args.seed,
        trajectory_jsonl=args.trajectory_jsonl,
        workers=args.workers,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
