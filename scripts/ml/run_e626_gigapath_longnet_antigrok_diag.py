"""E626: Fold-0 30-epoch LP-FT anti-grokking & memorization-guard diagnostic for E608 Prov-GigaPath LongNet.

Runs one specified arm (designed to launch all 3 arms concurrently on a single
NVIDIA A40 sharing one staged I06 Prov-GigaPath L1 CM5 residual90 embedding cache):
  - e608_baseline_single_stage: Cohen et al. single-stage fine-tuning (lr=2.5e-4, wd=0.05, layer_decay=0.95, drop_path=0.0, head drop=0.1)
  - e626_lpft_antigrok:         Two-stage LP-FT (5ep frozen head warmup gain=0.1/drop=0.5/wd=1e-2 -> unfrozen lr=1e-4, layer_decay=0.85, drop_path=0.1, L2-SP=1e-3)
  - e626_lpft_high_wd:          Two-stage LP-FT + high weight decay (wd=0.2) grokking / over-regularization probe
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import math
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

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
    read_bag_embeddings,
    total_grad_norm,
)
from scripts.ml.prov_gigapath_longnet import (
    GIGAPATH_CODE_COMMIT,
    GIGAPATH_COORD_SCALE,
    GIGAPATH_HF_REVISION,
    build_prov_gigapath_slide_encoder,
    rescale_coords_to_gigapath,
)


EXPERIMENT = "E626"
FEAT_LAYER_INDEX = 11
LAYER_ID_RE = re.compile(r"layers\.(\d+)\.")


@dataclass(frozen=True)
class E626ArmConfig:
    name: str
    lp_epochs: int
    lp_lr: float
    lp_wd: float
    ft_lr: float
    ft_wd: float
    layer_decay: float
    warmup_epochs: int
    drop_path: float
    head_dropout: float
    head_init_gain: float
    l2_sp_lambda: float
    min_lr: float = 1e-6


ARM_CONFIGS: dict[str, E626ArmConfig] = {
    "e608_baseline_single_stage": E626ArmConfig(
        name="e608_baseline_single_stage",
        lp_epochs=0,
        lp_lr=0.0,
        lp_wd=0.0,
        ft_lr=2.5e-4,
        ft_wd=0.05,
        layer_decay=0.95,
        warmup_epochs=1,
        drop_path=0.0,
        head_dropout=0.1,
        head_init_gain=1.0,
        l2_sp_lambda=0.0,
    ),
    "e626_lpft_antigrok": E626ArmConfig(
        name="e626_lpft_antigrok",
        lp_epochs=5,
        lp_lr=1e-3,
        lp_wd=1e-2,
        ft_lr=1e-4,
        ft_wd=0.05,
        layer_decay=0.85,
        warmup_epochs=2,
        drop_path=0.1,
        head_dropout=0.5,
        head_init_gain=0.1,
        l2_sp_lambda=1e-3,
    ),
    "e626_lpft_high_wd": E626ArmConfig(
        name="e626_lpft_high_wd",
        lp_epochs=5,
        lp_lr=1e-3,
        lp_wd=1e-2,
        ft_lr=1e-4,
        ft_wd=0.2,
        layer_decay=0.85,
        warmup_epochs=2,
        drop_path=0.1,
        head_dropout=0.5,
        head_init_gain=0.1,
        l2_sp_lambda=1e-3,
    ),
}


def _supports_all_layer_embed(backbone: nn.Module) -> bool:
    try:
        sig = inspect.signature(backbone.forward)
    except (TypeError, ValueError):
        return False
    return "all_layer_embed" in sig.parameters


def _forward_cls(
    backbone: nn.Module,
    x_t: Tensor,
    c_t: Tensor,
    *,
    use_all_layer_embed: bool,
    layer_idx: int = FEAT_LAYER_INDEX,
) -> Tensor:
    """Forward LongNet and extract the official layer-11 CLS readout."""
    out = (
        backbone(x_t, c_t, all_layer_embed=True)
        if use_all_layer_embed
        else backbone(x_t, c_t)
    )
    return _extract_cls_readout(out, layer_idx=layer_idx)


def _extract_cls_readout(out: Any, *, layer_idx: int = FEAT_LAYER_INDEX) -> Tensor:
    """Handle slide encoder outputs returning either a Tensor or list of layer CLS tensors."""
    if isinstance(out, (list, tuple)):
        feat = out[layer_idx] if len(out) > layer_idx else out[-1]
    else:
        feat = out
    if feat.ndim == 3:
        feat = feat[:, 0, :]
    elif feat.ndim == 1:
        feat = feat.unsqueeze(0)
    return feat


def _layer_id_for_param(name: str, num_layers: int) -> int:
    match = LAYER_ID_RE.search(name)
    if match:
        return min(int(match.group(1)) + 1, num_layers)
    if any(k in name for k in ("patch_embed", "pos_embed", "cls_token")):
        return 0
    return num_layers + 1


def build_layer_decay_param_groups(
    backbone: nn.Module,
    head: nn.Module,
    *,
    base_lr: float,
    weight_decay: float,
    layer_decay: float,
    num_layers: int = 12,
) -> list[dict[str, Any]]:
    """Build decoupled AdamW groups with exponential layer-wise LR decay."""
    groups: dict[tuple[float, float], list[nn.Parameter]] = {}

    def _add(param: nn.Parameter, lr: float, wd: float) -> None:
        groups.setdefault((lr, wd), []).append(param)

    for name, param in backbone.named_parameters():
        if not param.requires_grad:
            continue
        lid = _layer_id_for_param(name, num_layers)
        scale = layer_decay ** (num_layers + 1 - lid)
        no_decay = param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower()
        _add(param, base_lr * scale, 0.0 if no_decay else weight_decay)

    for name, param in head.named_parameters():
        if not param.requires_grad:
            continue
        no_decay = param.ndim <= 1 or name.endswith(".bias")
        _add(param, base_lr, 0.0 if no_decay else weight_decay)

    return [
        {"params": params, "lr": lr, "base_lr": lr, "weight_decay": wd}
        for (lr, wd), params in groups.items()
    ]


def snapshot_backbone_weights(backbone: nn.Module) -> dict[str, Tensor]:
    """Freeze a reference copy W_0 of pretrained weights for drift monitoring and L2-SP."""
    return {
        name: param.detach().clone()
        for name, param in backbone.named_parameters()
        if param.requires_grad
    }


def compute_backbone_drift(
    backbone: nn.Module,
    reference: dict[str, Tensor],
) -> tuple[float, dict[str, float]]:
    """Return total ||W - W_0||_2 and per-block drift norms."""
    total_sq = 0.0
    block_sq: dict[str, float] = {}
    for name, param in backbone.named_parameters():
        if name not in reference:
            continue
        diff_sq = float(
            (param.detach().float() - reference[name].float()).square().sum().item()
        )
        total_sq += diff_sq
        match = LAYER_ID_RE.search(name)
        bucket = f"layer_{match.group(1)}" if match else "stem_or_norm"
        block_sq[bucket] = block_sq.get(bucket, 0.0) + diff_sq
    per_block = {k: float(math.sqrt(v)) for k, v in sorted(block_sq.items())}
    return float(math.sqrt(total_sq)), per_block


def l2_sp_penalty(backbone: nn.Module, reference: dict[str, Tensor]) -> Tensor:
    """Differentiable 0.5 * ||W - W_0||_2^2 penalty anchoring fine-tuning to pretrained W_0."""
    terms = [
        (param - reference[name]).square().sum()
        for name, param in backbone.named_parameters()
        if param.requires_grad and name in reference
    ]
    if not terms:
        return torch.zeros((), device=next(backbone.parameters()).device)
    return 0.5 * torch.stack(terms).sum()


@torch.no_grad()
def _evaluate_split(
    backbone: nn.Module,
    head: nn.Module,
    entries: tuple[SlideEntry, ...],
    *,
    y_mean: float,
    y_std: float,
    device: torch.device,
    use_amp: bool,
    use_all_layer_embed: bool,
) -> dict[str, Any]:
    backbone.eval()
    head.eval()
    preds_raw = np.empty(len(entries), dtype=np.float64)
    targets_raw = np.array([e.target for e in entries], dtype=np.float64)
    for i, entry in enumerate(entries):
        emb, coords = read_bag_embeddings(entry.path, need_coords=True)
        assert coords is not None
        coords = rescale_coords_to_gigapath(coords)
        x_t = torch.from_numpy(emb).unsqueeze(0).to(device, non_blocking=True)
        c_t = torch.from_numpy(coords).unsqueeze(0).to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            cls_vec = _forward_cls(
                backbone, x_t, c_t, use_all_layer_embed=use_all_layer_embed
            )
            pred_z = head(cls_vec).squeeze()
        preds_raw[i] = float(pred_z.item()) * y_std + y_mean
    return evaluate_regression_metrics(preds_raw, targets_raw)


def run_arm(
    partitions: FoldPartitions,
    arm: E626ArmConfig,
    *,
    epochs: int = 30,
    grad_accum_slides: int = 32,
    seed: int = 0,
    device: torch.device | None = None,
    use_amp: bool | None = None,
    weights_path: Path | None = None,
    trajectory_jsonl: Path | None = None,
    encoder_factory: Callable[[int, float], tuple[nn.Module, int]] | None = None,
) -> dict[str, Any]:
    """Train one E626 Prov-GigaPath LongNet arm with LP-FT, L2-SP, drift & grokking diagnostics."""
    started = perf_counter()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if use_amp is None:
        use_amp = device.type == "cuda"

    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    first_emb, _ = read_bag_embeddings(partitions.inner_fit[0].path, need_coords=False)
    in_dim = int(first_emb.shape[1])

    # Z-score index strictly on inner_fit (keep float32; never truncate to long!).
    fit_targets = np.array([e.target for e in partitions.inner_fit], dtype=np.float64)
    y_mean = float(np.mean(fit_targets))
    y_std = float(max(np.std(fit_targets), 1e-8))

    if encoder_factory is not None:
        backbone, embed_dim = encoder_factory(in_dim, arm.drop_path)
    else:
        backbone, embed_dim = build_prov_gigapath_slide_encoder(
            in_chans=in_dim,
            drop_path_rate=arm.drop_path,
            weights_path=weights_path,
        )
    use_all_layer_embed = _supports_all_layer_embed(backbone)
    backbone = backbone.to(device)
    head = LinearHead(
        in_dim=embed_dim,
        out_dim=1,
        dropout=arm.head_dropout,
        weight_init_gain=arm.head_init_gain,
    ).to(device)

    w0_snapshot = snapshot_backbone_weights(backbone)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    # Configure Stage 1 (optional frozen LP warmup) or immediate Stage 2 FT.
    def _configure_stage(stage: str) -> torch.optim.Optimizer:
        if stage == "lp":
            for p in backbone.parameters():
                p.requires_grad_(False)
            return torch.optim.AdamW(
                head.parameters(), lr=arm.lp_lr, weight_decay=arm.lp_wd
            )
        for p in backbone.parameters():
            p.requires_grad_(True)
        groups = build_layer_decay_param_groups(
            backbone,
            head,
            base_lr=arm.ft_lr,
            weight_decay=arm.ft_wd,
            layer_decay=arm.layer_decay,
        )
        return torch.optim.AdamW(groups)

    in_lp = arm.lp_epochs > 0
    optimizer = _configure_stage("lp" if in_lp else "ft")

    rng = np.random.default_rng(seed + 300)
    fit_entries = partitions.inner_fit
    ft_total = max(epochs - arm.lp_epochs, 1)

    train_mse_raw_hist: list[float] = []
    ival_mse_hist: list[float] = []
    ival_auc_hist: list[float] = []
    norm_total_hist: list[float] = []
    best_ival_mse = float("inf")
    best_epoch = 0
    best_backbone_state = copy.deepcopy(backbone.state_dict())
    best_head_state = copy.deepcopy(head.state_dict())
    epoch5_states: tuple[dict[str, Any], dict[str, Any]] | None = None

    traj_handle = (
        trajectory_jsonl.open("w", encoding="utf-8")
        if trajectory_jsonl is not None
        else None
    )
    try:
        for epoch in range(epochs):
            # Transition from Stage 1 (LP) to Stage 2 (FT).
            if in_lp and epoch == arm.lp_epochs:
                in_lp = False
                optimizer = _configure_stage("ft")

            stage = "lp" if in_lp else "ft"
            if stage == "ft":
                ft_ep = epoch - arm.lp_epochs
                if arm.warmup_epochs > 0 and ft_ep < arm.warmup_epochs:
                    lr_mult = float(ft_ep + 1) / float(arm.warmup_epochs)
                else:
                    progress = float(ft_ep - arm.warmup_epochs) / float(
                        max(ft_total - arm.warmup_epochs, 1)
                    )
                    lr_mult = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
                for g in optimizer.param_groups:
                    base = float(g["base_lr"])
                    g["lr"] = arm.min_lr + lr_mult * max(base - arm.min_lr, 0.0)

            backbone.train(not in_lp)
            head.train()
            order = rng.permutation(len(fit_entries))
            optimizer.zero_grad(set_to_none=True)
            accum = 0
            epoch_sq_err_raw = 0.0
            step_grad_norms: list[float] = []

            for step_i, idx in enumerate(order):
                entry = fit_entries[int(idx)]
                emb, coords = read_bag_embeddings(entry.path, need_coords=True)
                assert coords is not None
                coords = rescale_coords_to_gigapath(coords)
                x_t = torch.from_numpy(emb).unsqueeze(0).to(device, non_blocking=True)
                c_t = torch.from_numpy(coords).unsqueeze(0).to(device, non_blocking=True)
                target_z = torch.tensor(
                    (entry.target - y_mean) / y_std, dtype=torch.float32, device=device
                )

                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    if in_lp:
                        with torch.no_grad():
                            cls_vec = _forward_cls(
                                backbone,
                                x_t,
                                c_t,
                                use_all_layer_embed=use_all_layer_embed,
                            )
                    else:
                        cls_vec = _forward_cls(
                            backbone,
                            x_t,
                            c_t,
                            use_all_layer_embed=use_all_layer_embed,
                        )
                    pred_z = head(cls_vec).squeeze()
                    loss = (pred_z - target_z).square()
                    if not in_lp and arm.l2_sp_lambda > 0.0:
                        loss = loss + arm.l2_sp_lambda * l2_sp_penalty(
                            backbone, w0_snapshot
                        )

                pred_raw = float(pred_z.detach().item()) * y_std + y_mean
                epoch_sq_err_raw += (pred_raw - entry.target) ** 2

                denom = min(grad_accum_slides, len(order) - (step_i - accum))
                scaler.scale(loss / max(denom, 1)).backward()
                accum += 1
                if accum >= grad_accum_slides or step_i == len(order) - 1:
                    scaler.unscale_(optimizer)
                    active_params = [
                        p for g in optimizer.param_groups for p in g["params"]
                    ]
                    nn.utils.clip_grad_norm_(active_params, 1.0)
                    step_grad_norms.append(total_grad_norm(active_params))
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    accum = 0

            train_mse_raw = epoch_sq_err_raw / len(fit_entries)
            ival_metrics = _evaluate_split(
                backbone,
                head,
                partitions.inner_val,
                y_mean=y_mean,
                y_std=y_std,
                device=device,
                use_amp=use_amp,
                use_all_layer_embed=use_all_layer_embed,
            )
            drift_total, drift_blocks = compute_backbone_drift(backbone, w0_snapshot)
            n_backbone = module_l2_norm(backbone)
            n_head = module_l2_norm(head)
            n_tot = float((n_backbone**2 + n_head**2) ** 0.5)
            gap = float(ival_metrics["mse"] - train_mse_raw)
            mean_gn = float(np.mean(step_grad_norms)) if step_grad_norms else 0.0

            train_mse_raw_hist.append(train_mse_raw)
            ival_mse_hist.append(float(ival_metrics["mse"]))
            ival_auc_hist.append(float(ival_metrics["auroc"]))
            norm_total_hist.append(n_tot)

            if float(ival_metrics["mse"]) < best_ival_mse:
                best_ival_mse = float(ival_metrics["mse"])
                best_epoch = epoch
                best_backbone_state = copy.deepcopy(backbone.state_dict())
                best_head_state = copy.deepcopy(head.state_dict())

            if epoch == 4:
                epoch5_states = (
                    copy.deepcopy(backbone.state_dict()),
                    copy.deepcopy(head.state_dict()),
                )

            if traj_handle is not None:
                traj_handle.write(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "stage": stage,
                            "train_mse": train_mse_raw,
                            "inner_val_mse": float(ival_metrics["mse"]),
                            "inner_val_mae": float(ival_metrics["mae"]),
                            "inner_val_auroc": float(ival_metrics["auroc"]),
                            "val_minus_train_loss": gap,
                            "backbone_drift_l2": drift_total,
                            "backbone_drift_per_block": drift_blocks,
                            "norm_backbone": n_backbone,
                            "norm_head": n_head,
                            "norm_total": n_tot,
                            "grad_norm_total": mean_gn,
                        }
                    )
                    + "\n"
                )
    finally:
        if traj_handle is not None:
            traj_handle.close()

    # Final-epoch (blind) outer-assess metrics for direct comparison with inner-val selection.
    final_outer = _evaluate_split(
        backbone,
        head,
        partitions.outer_assess,
        y_mean=y_mean,
        y_std=y_std,
        device=device,
        use_amp=use_amp,
        use_all_layer_embed=use_all_layer_embed,
    )
    epoch5_outer = None
    if epoch5_states is not None:
        backbone.load_state_dict(epoch5_states[0])
        head.load_state_dict(epoch5_states[1])
        epoch5_outer = _evaluate_split(
            backbone,
            head,
            partitions.outer_assess,
            y_mean=y_mean,
            y_std=y_std,
            device=device,
            use_amp=use_amp,
            use_all_layer_embed=use_all_layer_embed,
        )

    backbone.load_state_dict(best_backbone_state)
    head.load_state_dict(best_head_state)
    best_ival = _evaluate_split(
        backbone,
        head,
        partitions.inner_val,
        y_mean=y_mean,
        y_std=y_std,
        device=device,
        use_amp=use_amp,
        use_all_layer_embed=use_all_layer_embed,
    )
    best_outer = _evaluate_split(
        backbone,
        head,
        partitions.outer_assess,
        y_mean=y_mean,
        y_std=y_std,
        device=device,
        use_amp=use_amp,
        use_all_layer_embed=use_all_layer_embed,
    )
    archived_val = _evaluate_split(
        backbone,
        head,
        partitions.archived_val,
        y_mean=y_mean,
        y_std=y_std,
        device=device,
        use_amp=use_amp,
        use_all_layer_embed=use_all_layer_embed,
    )
    best_drift_total, best_drift_blocks = compute_backbone_drift(backbone, w0_snapshot)
    grok = detect_grokking(
        train_mse_raw_hist, ival_mse_hist, ival_auc_hist, norm_total_hist, min_delay=10
    )
    peak_vram = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    )

    return {
        "experiment": EXPERIMENT,
        "arm": arm.name,
        "encoder_revision": GIGAPATH_HF_REVISION,
        "code_commit": GIGAPATH_CODE_COMMIT,
        "feat_layer_index": FEAT_LAYER_INDEX,
        "outer_fold": partitions.outer_fold,
        "partition_counts": {
            "inner_fit": len(partitions.inner_fit),
            "inner_val": len(partitions.inner_val),
            "outer_assess": len(partitions.outer_assess),
            "archived_val": len(partitions.archived_val),
        },
        "epochs": epochs,
        "grad_accum_slides": grad_accum_slides,
        "seed": seed,
        "device": str(device),
        "peak_vram_bytes": peak_vram,
        "best_inner_val_epoch": best_epoch,
        "best_inner_val_metrics": best_ival,
        "outer_assess_best_inner_ckpt": best_outer,
        "outer_assess_blind_epoch5_ckpt": epoch5_outer,
        "outer_assess_blind_final_ckpt": final_outer,
        "archived_val_descriptive_metrics": archived_val,
        "best_ckpt_backbone_drift_l2": best_drift_total,
        "best_ckpt_backbone_drift_per_block": best_drift_blocks,
        "grokking_summary": grok,
        "elapsed_seconds": perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=sorted(ARM_CONFIGS), required=True)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--weights-path", type=Path, default=None)
    parser.add_argument("--roster", type=Path, default=ROSTER_PATH)
    parser.add_argument("--data-mapping", type=Path, default=DATA_MAPPING_PATH)
    parser.add_argument("--outer-fold", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--grad-accum-slides", type=int, default=32)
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
        grad_accum_slides=args.grad_accum_slides,
        seed=args.seed,
        weights_path=args.weights_path,
        trajectory_jsonl=args.trajectory_jsonl,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
