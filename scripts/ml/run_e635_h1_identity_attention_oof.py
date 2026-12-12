"""E635: Full 5-fold x 3-seed grouped OOF evaluation of E623 IdentityEncoder + z-scored AttentionMIL.

Follows up directly on E623 (which verified zero grokking across 300 epochs, cured uniform
attention collapse with ESS/N 0.125-0.258 and positive deletion faithfulness +0.023 to +0.032,
peaked early at epochs 8-22 confirming 50 epochs is sufficient, and reached validation-only
archived_val_304 AUROC 0.8617 / MAE 0.1766 in control_300ep and MSE 0.04695 / MAE 0.1728 in
antigrok_head_reg).

Because E623 trained on all 1,428 slides with a single seed and selected checkpoints directly
on archived_val_304, E635 runs an honest nested 5-fold x 3-seed record_grouped_oof_v1
evaluation (30 fits total, 50-epoch cosine schedule, 10% family-grouped inner-val MSE
checkpointing) comparing E623's two contrasting head regimes against an exact in-job replay
of the E563 normalized alpha-1 slide-mean ridge with paired 2,000-draw family-bootstrap
95% CIs (seed 20261205):
  - e635_id_attn_nominal:  IdentityEncoder + z-scored AttentionMIL (attention_dim=512,
                           logit_scale=5.0, agg_wd=0.0, agg_lr_scale=5.0) + LinearHead
                           (head_dropout=0.0, head_wd=1e-3, init_gain=0.01).
  - e635_id_attn_head_reg: identical aggregator + anti-grokking head regularization
                           (head_dropout=0.5, head_wd=1e-2, init_gain=0.01).

Supports sharded execution across parallel GPU workers (`--worker-index k --num-workers W`)
writing per-fit `.npz`/`.json` artifacts, followed by `--aggregate` to assemble the full
1,428-slide grouped OOF and 304-slide archived validation report with zero slide IDs.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch import nn

from ml.models.aggregators.attention import AttentionMIL
from ml.models.heads.linear import LinearHead
from scripts.ml.e563_ridge_helpers import (
    ALPHA,
    DRAWS,
    SEED as BOOTSTRAP_SEED,
    arm_metrics,
    cross_validation,
    draw_digest,
    dual_predictions,
    paired_contrast,
    purged_indices,
    stratified_record_draws,
)
from scripts.ml.grokking_fold_utils import (
    DATA_MAPPING_PATH,
    MAPPING_SHA256,
    ROSTER_PATH,
    ROSTER_SHA256,
    FoldPartitions,
    SlideEntry,
    load_fold_partitions,
    numpy_to_tensor,
    read_bag_embeddings,
)


EXPERIMENT = "E635"
OUTER_FOLDS = (1, 2, 3, 4, 5)
SEEDS = (0, 1, 2)


@dataclass(frozen=True)
class E635ArmConfig:
    name: str
    head_dropout: float
    head_wd: float
    head_init_gain: float = 0.01
    agg_wd: float = 0.0
    agg_lr_scale: float = 5.0
    logit_scale: float = 5.0
    lr: float = 1e-4
    eta_min: float = 1e-5


ARM_CONFIGS: dict[str, E635ArmConfig] = {
    "e635_id_attn_nominal": E635ArmConfig(
        name="e635_id_attn_nominal",
        head_dropout=0.0,
        head_wd=1e-3,
    ),
    "e635_id_attn_head_reg": E635ArmConfig(
        name="e635_id_attn_head_reg",
        head_dropout=0.5,
        head_wd=1e-2,
    ),
}


class E635IdentityAttentionModel(nn.Module):
    """IdentityEncoder + z-scored AttentionMIL + LinearHead matching E620/E623."""

    def __init__(
        self,
        in_dim: int,
        *,
        attention_dim: int = 512,
        logit_scale: float = 5.0,
        head_dropout: float = 0.0,
        head_init_gain: float = 0.01,
    ) -> None:
        super().__init__()
        self.aggregator = AttentionMIL(
            feature_dim=in_dim,
            attention_dim=attention_dim,
            normalize_features=True,
            standardize_logits=True,
            logit_scale=logit_scale,
        )
        self.head = LinearHead(
            in_dim=in_dim,
            out_dim=1,
            dropout=head_dropout,
            weight_init_gain=head_init_gain,
        )

    def forward(self, bag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled, attn = self.aggregator(bag)
        pred = self.head(pooled).squeeze(-1)
        return pred, attn


@torch.no_grad()
def _predict_entries(
    model: E635IdentityAttentionModel,
    entries: tuple[SlideEntry, ...],
    device: torch.device,
) -> tuple[np.ndarray, float, float]:
    """Return full-bag predictions plus mean attention ESS/N and top-decile mass."""
    model.eval()
    preds = np.empty(len(entries), dtype=np.float64)
    ess_fracs: list[float] = []
    top_masses: list[float] = []
    for i, entry in enumerate(entries):
        bag_np, _ = read_bag_embeddings(entry.path, need_coords=False)
        bag = numpy_to_tensor(bag_np, device)
        values, logits = model.aggregator.attention_inputs(bag)
        weights = logits.float().softmax(dim=0)
        slide_vec = torch.mv(values.t(), weights.to(values.dtype))
        preds[i] = float(model.head(slide_vec).squeeze(-1).item())
        count = weights.numel()
        decile_size = (count + 9) // 10
        ess_fracs.append(float(1.0 / (count * weights.square().sum().item())))
        top_masses.append(float(weights.topk(decile_size).values.sum().item()))
    return preds, float(np.mean(ess_fracs)), float(np.mean(top_masses))


def fit_single_fold_seed(
    partitions: FoldPartitions,
    arm: E635ArmConfig,
    *,
    outer_fold: int,
    seed: int,
    epochs: int = 50,
    train_tile_cap: int = 512,
    grad_accum_slides: int = 4,
    attention_dim: int = 512,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Fit one (arm, outer_fold, seed) model selecting best inner-val MSE checkpoint."""
    started = perf_counter()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fit_seed = seed * 100 + outer_fold
    torch.manual_seed(fit_seed)
    np.random.seed(fit_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(fit_seed)

    first_emb, _ = read_bag_embeddings(partitions.inner_fit[0].path, need_coords=False)
    in_dim = int(first_emb.shape[1])

    model = E635IdentityAttentionModel(
        in_dim=in_dim,
        attention_dim=attention_dim,
        logit_scale=arm.logit_scale,
        head_dropout=arm.head_dropout,
        head_init_gain=arm.head_init_gain,
    ).to(device)

    y_fit_mean = float(np.mean([e.target for e in partitions.inner_fit]))
    with torch.no_grad():
        model.head.linear.bias.fill_(y_fit_mean)

    # Mirror MammaprintModule optimizer groups: aggregator gets agg_lr_scale & agg_wd,
    # head gets base lr & head_wd (biases / LayerNorms excluded from weight decay).
    agg_params = list(model.aggregator.parameters())
    head_decay: list[torch.nn.Parameter] = []
    head_no_decay: list[torch.nn.Parameter] = []
    for name, p in model.head.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith(".bias") or p.ndim == 1:
            head_no_decay.append(p)
        else:
            head_decay.append(p)

    param_groups = [
        {"params": agg_params, "lr": arm.lr * arm.agg_lr_scale, "weight_decay": arm.agg_wd},
        {"params": head_decay, "lr": arm.lr, "weight_decay": arm.head_wd},
    ]
    if head_no_decay:
        param_groups.append({"params": head_no_decay, "lr": arm.lr, "weight_decay": 0.0})

    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=arm.eta_min
    )

    rng = np.random.default_rng(fit_seed)
    y_ival = np.array([e.target for e in partitions.inner_val], dtype=np.float64)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_ival_mse = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(partitions.inner_fit))
        optimizer.zero_grad(set_to_none=True)
        tr_sq_err = 0.0
        accum = 0
        for step_idx, idx in enumerate(order):
            entry = partitions.inner_fit[int(idx)]
            bag_np, _ = read_bag_embeddings(entry.path, need_coords=False)
            n = bag_np.shape[0]
            if n > train_tile_cap:
                chosen = rng.choice(n, size=train_tile_cap, replace=False)
                bag_np = bag_np[chosen]
            bag = numpy_to_tensor(bag_np, device)
            pred, _ = model(bag)
            target = torch.tensor(entry.target, dtype=pred.dtype, device=device)
            loss = (pred - target).square()
            tr_sq_err += float(loss.detach().item())
            (loss / grad_accum_slides).backward()
            accum += 1
            if accum == grad_accum_slides or step_idx == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum = 0

        scheduler.step()
        tr_mse = tr_sq_err / len(partitions.inner_fit)
        ival_preds, _, _ = _predict_entries(model, partitions.inner_val, device)
        ival_mse = float(np.mean((ival_preds - y_ival) ** 2))
        if ival_mse < best_ival_mse:
            best_ival_mse = ival_mse
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch in (1, 10, 25, epochs) or epoch % 10 == 0:
            print(
                f"[E635 {arm.name} f={outer_fold} s={seed}] ep={epoch}/{epochs} "
                f"tr_mse={tr_mse:.5f} ival_mse={ival_mse:.5f} "
                f"best={best_ival_mse:.5f}@ep{best_epoch} elapsed={perf_counter()-started:.1f}s",
                flush=True,
            )

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    assess_preds, assess_ess, assess_top10 = _predict_entries(
        model, partitions.outer_assess, device
    )
    val_preds, val_ess, val_top10 = _predict_entries(
        model, partitions.archived_val, device
    )
    peak_vram = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    )

    return {
        "experiment": EXPERIMENT,
        "arm": arm.name,
        "outer_fold": outer_fold,
        "seed": seed,
        "epochs": epochs,
        "best_inner_val_epoch": best_epoch,
        "best_inner_val_mse": best_ival_mse,
        "assess_ess_frac": assess_ess,
        "assess_top_decile_mass": assess_top10,
        "val_ess_frac": val_ess,
        "val_top_decile_mass": val_top10,
        "peak_vram_bytes": peak_vram,
        "elapsed_seconds": perf_counter() - started,
        "assess_slide_ids": [e.slide_id for e in partitions.outer_assess],
        "assess_preds": assess_preds,
        "val_slide_ids": [e.slide_id for e in partitions.archived_val],
        "val_preds": val_preds,
    }


def _slide_mean(path: Path) -> np.ndarray:
    emb, _ = read_bag_embeddings(path, need_coords=False)
    return np.asarray(emb, dtype=np.float64).mean(axis=0)


def replay_e563_ridge(
    train_entries: list[SlideEntry],
    val_entries: list[SlideEntry],
    *,
    workers: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact E563 normalized alpha-1 slide-mean ridge replay on the identical bags."""
    all_entries = train_entries + val_entries
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        means = list(ex.map(_slide_mean, [e.path for e in all_entries]))
    x = np.stack(means, axis=0)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.where(norms == 0, 1.0, norms)
    gram = x @ x.T

    n_train = len(train_entries)
    train_idx = np.arange(n_train)
    val_idx = np.arange(n_train, len(all_entries))
    targets = np.array([e.target for e in all_entries], dtype=np.float64)
    families = np.array([e.family for e in all_entries], dtype=object)
    folds = np.array([e.fold for e in all_entries], dtype=np.int64)

    oof_preds = np.full(n_train, np.nan, dtype=np.float64)
    for _, fit, assess in cross_validation(train_idx, folds, families, targets):
        pred, _, _, _ = dual_predictions(gram, targets, fit, assess, ALPHA)
        oof_preds[assess] = pred[:, 0]
    if not np.isfinite(oof_preds).all():
        raise RuntimeError("E563 OOF replay left non-finite entries")

    fit_all = purged_indices(families, train_idx, val_idx)
    val_pred, _, _, _ = dual_predictions(gram, targets, fit_all, val_idx, ALPHA)
    return oof_preds, val_pred[:, 0]


def aggregate_fits(
    *,
    fit_dir: Path,
    train_dir: Path,
    val_dir: Path,
    roster_path: Path = ROSTER_PATH,
    roster_sha256: str | None = ROSTER_SHA256,
    data_mapping_path: Path = DATA_MAPPING_PATH,
    mapping_sha256: str | None = MAPPING_SHA256,
    arms: tuple[str, ...] = tuple(ARM_CONFIGS),
    outer_folds: tuple[int, ...] = OUTER_FOLDS,
    seeds: tuple[int, ...] = SEEDS,
    workers: int = 8,
    draws_count: int = DRAWS,
) -> dict[str, Any]:
    """Assemble all fold x seed fits, replay E563, and compute paired family-bootstrap CIs."""
    by_id_train: dict[str, SlideEntry] = {}
    archived_val: tuple[SlideEntry, ...] | None = None
    for fold in outer_folds:
        parts = load_fold_partitions(
            train_dir=train_dir,
            val_dir=val_dir,
            roster_path=roster_path,
            roster_sha256=roster_sha256,
            data_mapping_path=data_mapping_path,
            mapping_sha256=mapping_sha256,
            outer_fold=fold,
            inner_val_fraction=0.10,
        )
        for e in parts.outer_assess:
            by_id_train[e.slide_id] = e
        if archived_val is None:
            archived_val = parts.archived_val
    assert archived_val is not None

    train_entries = [by_id_train[sid] for sid in sorted(by_id_train)]
    val_entries = list(archived_val)
    train_id_to_idx = {e.slide_id: i for i, e in enumerate(train_entries)}
    val_id_to_idx = {e.slide_id: i for i, e in enumerate(val_entries)}

    y_train = np.array([e.target for e in train_entries], dtype=np.float64)
    fam_train = np.array([e.family for e in train_entries], dtype=object)
    y_val = np.array([e.target for e in val_entries], dtype=np.float64)
    fam_val = np.array([e.family for e in val_entries], dtype=object)
    train_fam_set = set(fam_train.tolist())
    val_disjoint_mask = np.array([f not in train_fam_set for f in fam_val], dtype=bool)

    e563_oof, e563_val = replay_e563_ridge(train_entries, val_entries, workers=workers)

    oof_draws = stratified_record_draws(
        y_train >= 0, fam_train, draws_count, BOOTSTRAP_SEED
    )
    val_draws = stratified_record_draws(
        y_val >= 0, fam_val, draws_count, BOOTSTRAP_SEED
    )

    arm_oof_ens: dict[str, np.ndarray] = {}
    arm_val_ens: dict[str, np.ndarray] = {}
    arms_report: dict[str, Any] = {}

    for arm_name in arms:
        per_seed_oof: dict[int, np.ndarray] = {
            s: np.full(len(train_entries), np.nan, dtype=np.float64) for s in seeds
        }
        val_stack: list[np.ndarray] = []
        best_epochs: list[int] = []
        ess_assess: list[float] = []
        top10_assess: list[float] = []
        ess_val: list[float] = []
        peak_vrams: list[int] = []
        elapsed_list: list[float] = []

        for fold in outer_folds:
            for seed in seeds:
                npz_path = fit_dir / f"{arm_name}_f{fold}_s{seed}.npz"
                meta_path = fit_dir / f"{arm_name}_f{fold}_s{seed}.json"
                if not npz_path.is_file() or not meta_path.is_file():
                    raise FileNotFoundError(f"Missing fit artifact: {npz_path}")
                data = np.load(npz_path, allow_pickle=False)
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                for sid, pred in zip(
                    data["assess_slide_ids"].tolist(),
                    data["assess_preds"].tolist(),
                    strict=True,
                ):
                    per_seed_oof[seed][train_id_to_idx[str(sid)]] = float(pred)

                val_vec = np.full(len(val_entries), np.nan, dtype=np.float64)
                for sid, pred in zip(
                    data["val_slide_ids"].tolist(),
                    data["val_preds"].tolist(),
                    strict=True,
                ):
                    val_vec[val_id_to_idx[str(sid)]] = float(pred)
                if not np.isfinite(val_vec).all():
                    raise RuntimeError(f"Non-finite val predictions in {npz_path}")
                val_stack.append(val_vec)
                best_epochs.append(int(meta["best_inner_val_epoch"]))
                ess_assess.append(float(meta["assess_ess_frac"]))
                top10_assess.append(float(meta["assess_top_decile_mass"]))
                ess_val.append(float(meta["val_ess_frac"]))
                peak_vrams.append(int(meta["peak_vram_bytes"]))
                elapsed_list.append(float(meta["elapsed_seconds"]))

        for seed, vec in per_seed_oof.items():
            if not np.isfinite(vec).all():
                raise RuntimeError(f"Missing OOF slides for {arm_name} seed {seed}")

        oof_ens = np.mean(np.stack([per_seed_oof[s] for s in seeds], axis=0), axis=0)
        val_ens = np.mean(np.stack(val_stack, axis=0), axis=0)
        arm_oof_ens[arm_name] = oof_ens
        arm_val_ens[arm_name] = val_ens

        blend_oof = 0.5 * e563_oof + 0.5 * oof_ens
        blend_val = 0.5 * e563_val + 0.5 * val_ens

        arms_report[arm_name] = {
            "oof_ensemble_metrics": arm_metrics(y_train, oof_ens),
            "oof_vs_e563": paired_contrast(y_train, oof_ens, e563_oof, oof_draws),
            "oof_per_seed_metrics": {
                f"seed_{s}": arm_metrics(y_train, per_seed_oof[s]) for s in seeds
            },
            "oof_blend50_e563_metrics": arm_metrics(y_train, blend_oof),
            "oof_blend50_vs_e563": paired_contrast(
                y_train, blend_oof, e563_oof, oof_draws
            ),
            "archived_val_ensemble_metrics": arm_metrics(y_val, val_ens),
            "archived_val_vs_e563": paired_contrast(
                y_val, val_ens, e563_val, val_draws
            ),
            "archived_val_disjoint_metrics": arm_metrics(
                y_val[val_disjoint_mask], val_ens[val_disjoint_mask]
            ),
            "archived_val_blend50_metrics": arm_metrics(y_val, blend_val),
            "archived_val_blend50_vs_e563": paired_contrast(
                y_val, blend_val, e563_val, val_draws
            ),
            "diagnostics": {
                "fits_completed": len(outer_folds) * len(seeds),
                "mean_best_inner_val_epoch": float(np.mean(best_epochs)),
                "min_best_inner_val_epoch": int(min(best_epochs)),
                "max_best_inner_val_epoch": int(max(best_epochs)),
                "mean_attention_ess_frac": float(np.mean(ess_assess)),
                "mean_val_attention_ess_frac": float(np.mean(ess_val)),
                "mean_attention_top_decile_mass": float(np.mean(top10_assess)),
                "max_peak_vram_bytes": int(max(peak_vrams)),
                "mean_fit_seconds": float(np.mean(elapsed_list)),
            },
        }

    head_to_head: dict[str, Any] = {}
    if (
        "e635_id_attn_head_reg" in arm_oof_ens
        and "e635_id_attn_nominal" in arm_oof_ens
    ):
        head_to_head["head_reg_minus_nominal_oof"] = paired_contrast(
            y_train,
            arm_oof_ens["e635_id_attn_head_reg"],
            arm_oof_ens["e635_id_attn_nominal"],
            oof_draws,
        )
        head_to_head["head_reg_minus_nominal_archived_val"] = paired_contrast(
            y_val,
            arm_val_ens["e635_id_attn_head_reg"],
            arm_val_ens["e635_id_attn_nominal"],
            val_draws,
        )

    return {
        "experiment": EXPERIMENT,
        "protocol": "5-fold x 3-seed record_grouped_oof_v1 (50-epoch cosine, IdentityEncoder + z-scored AttentionMIL, inner-val MSE checkpointing)",
        "counts": {
            "oof_slides": int(len(train_entries)),
            "oof_families": int(len(set(fam_train.tolist()))),
            "archived_val_slides": int(len(val_entries)),
            "archived_val_families": int(len(set(fam_val.tolist()))),
            "archived_val_disjoint_slides": int(val_disjoint_mask.sum()),
        },
        "bootstrap": {
            "draws": int(draws_count),
            "seed": int(BOOTSTRAP_SEED),
            "oof_draw_digest": draw_digest(oof_draws),
            "val_draw_digest": draw_digest(val_draws),
        },
        "e563_replay": {
            "oof": arm_metrics(y_train, e563_oof),
            "archived_val": arm_metrics(y_val, e563_val),
            "archived_val_disjoint": arm_metrics(
                y_val[val_disjoint_mask], e563_val[val_disjoint_mask]
            ),
        },
        "arms": arms_report,
        "head_to_head": head_to_head,
    }


def _all_tasks(
    arms: tuple[str, ...], folds: tuple[int, ...], seeds: tuple[int, ...]
) -> list[tuple[str, int, int]]:
    return [(arm, fold, seed) for arm in arms for fold in folds for seed in seeds]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--fit-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--train-tile-cap", type=int, default=512)
    parser.add_argument("--grad-accum-slides", type=int, default=4)
    parser.add_argument("--attention-dim", type=int, default=512)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--arms", nargs="+", default=list(ARM_CONFIGS))
    parser.add_argument("--folds", type=int, nargs="+", default=list(OUTER_FOLDS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--roster-path", type=Path, default=ROSTER_PATH)
    parser.add_argument("--data-mapping-path", type=Path, default=DATA_MAPPING_PATH)
    parser.add_argument("--skip-checksum", action="store_true")
    args = parser.parse_args(argv)

    roster_sha = None if args.skip_checksum else ROSTER_SHA256
    mapping_sha = None if args.skip_checksum else MAPPING_SHA256
    arms = tuple(args.arms)
    folds = tuple(args.folds)
    seeds = tuple(args.seeds)

    if args.aggregate:
        summary = aggregate_fits(
            fit_dir=args.fit_dir,
            train_dir=args.train_dir,
            val_dir=args.val_dir,
            roster_path=args.roster_path,
            roster_sha256=roster_sha,
            data_mapping_path=args.data_mapping_path,
            mapping_sha256=mapping_sha,
            arms=arms,
            outer_folds=folds,
            seeds=seeds,
            workers=args.workers,
        )
        text = json.dumps(summary, indent=2, sort_keys=True) + "\n"
        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(text, encoding="utf-8")
        print(text, end="", flush=True)
        return 0

    args.fit_dir.mkdir(parents=True, exist_ok=True)
    tasks = _all_tasks(arms, folds, seeds)
    my_tasks = [
        t for idx, t in enumerate(tasks) if idx % args.num_workers == args.worker_index
    ]
    partitions_cache: dict[int, FoldPartitions] = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for arm_name, fold, seed in my_tasks:
        stem = f"{arm_name}_f{fold}_s{seed}"
        npz_path = args.fit_dir / f"{stem}.npz"
        meta_path = args.fit_dir / f"{stem}.json"
        if npz_path.is_file() and meta_path.is_file():
            print(f"[E635] skipping existing {stem}", flush=True)
            continue
        if fold not in partitions_cache:
            partitions_cache[fold] = load_fold_partitions(
                train_dir=args.train_dir,
                val_dir=args.val_dir,
                roster_path=args.roster_path,
                roster_sha256=roster_sha,
                data_mapping_path=args.data_mapping_path,
                mapping_sha256=mapping_sha,
                outer_fold=fold,
                inner_val_fraction=0.10,
            )
        result = fit_single_fold_seed(
            partitions_cache[fold],
            copy.deepcopy(ARM_CONFIGS[arm_name]),
            outer_fold=fold,
            seed=seed,
            epochs=args.epochs,
            train_tile_cap=args.train_tile_cap,
            grad_accum_slides=args.grad_accum_slides,
            attention_dim=args.attention_dim,
            device=device,
        )
        np.savez(
            npz_path,
            assess_slide_ids=np.asarray(result["assess_slide_ids"], dtype=str),
            assess_preds=result["assess_preds"],
            val_slide_ids=np.asarray(result["val_slide_ids"], dtype=str),
            val_preds=result["val_preds"],
        )
        meta = {
            k: v
            for k, v in result.items()
            if k not in {"assess_slide_ids", "assess_preds", "val_slide_ids", "val_preds"}
        }
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    sys.exit(main())
