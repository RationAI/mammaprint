"""Reproduce the failed L3 spatial Transformer fits on small synthetic bags.

One Adam step moves every weight by about the learning rate, so it moves the
prediction by about lr * |gradient|_1. That sum grows roughly as width ** 1.5.
Narrow models therefore need a larger learning rate to show the same failure.
Learning rates here are stated for the real width and rescaled to the test width.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn

from ml.models.aggregators import AttentionMIL, SpatialTransformerMIL
from ml.models.encoders import IdentityEncoder
from ml.models.heads import LinearHead
from ml.models.module import MammaprintModule


REAL_WIDTH = 2560
RECORDED = {"lr": 1e-3, "head_dropout": 0.5}
CHANGES = {
    "recorded recipe": {},
    "positional scale 0": {"pe_scale": 0.0},
    "features times 0.1": {"feature_scale": 0.1},
    "features standardized per tile": {"standardize": True},
    "weight decay 0": {"weight_decay": 0.0},
    "AdamW": {"optimizer": torch.optim.AdamW},
    "gradient clipping at 1": {"clip": 1.0},
    "warm-up over 1000 steps": {"warmup": 1000},
    "encoder dropout 0": {"dropout": 0.0},
    "head gain 0.01": {"head_gain": 0.01},
    "all queries in the last layer": {"cls_query_only": False},
    "head dropout 0": {"head_dropout": 0.0},
    "LayerNorm before the head": {"readout_norm": True},
    "lr 1e-5": {"lr": 1e-5},
    "lr 1e-5 and head dropout 0": {"lr": 1e-5, "head_dropout": 0.0},
}


def synthetic_bags(width, count, seed=1234, feature_scale=1.0, standardize=False):
    """Bags whose mean feature carries a learnable index with SD about 0.3."""
    rng = np.random.default_rng(seed)
    offset, basis = rng.normal(size=width), rng.normal(size=(8, width))
    direction = rng.normal(size=8)
    direction /= np.linalg.norm(direction)
    bags = []
    for _ in range(count):
        latent, tiles = rng.normal(size=8), int(rng.integers(16, 65))
        features = offset + 0.2 * latent @ basis + 0.5 * rng.normal(size=(tiles, width))
        coordinates = rng.integers(0, 40, size=(tiles, 2)) * 224 * 1.94
        index = 0.08 + 0.27 * (latent @ direction) + 0.12 * rng.normal()
        features *= feature_scale
        if standardize:
            features -= features.mean(1, keepdims=True)
            features /= features.std(1, keepdims=True)
        bags.append(
            (
                torch.tensor(np.c_[features, coordinates], dtype=torch.float32),
                torch.tensor([index], dtype=torch.float32),
            )
        )
    return bags


def build(
    width,
    *,
    pe_scale=0.1,
    dropout=0.1,
    cls_query_only=True,
    head_dropout=RECORDED["head_dropout"],
    head_gain=1.0,
    readout_norm=False,
):
    aggregator = SpatialTransformerMIL(
        width,
        tile_extent=224,
        mpp=1.94,
        pe_scale=pe_scale,
        dropout=dropout,
        final_cls_query_only=cls_query_only,
    )
    head = LinearHead(width, dropout=head_dropout, weight_init_gain=head_gain)
    if readout_norm:
        head = nn.Sequential(nn.LayerNorm(width), head)
    return MammaprintModule(IdentityEncoder(width), aggregator, head)


def train(
    width,
    seed,
    *,
    epochs=8,
    lr=RECORDED["lr"],
    weight_decay=1e-3,
    optimizer=torch.optim.Adam,
    clip=None,
    warmup=0,
    feature_scale=1.0,
    standardize=False,
    **model_options,
):
    """Return the epoch with the lowest validation MSE, as the recorded fits did."""
    bags = synthetic_bags(width, 300, 1234, feature_scale, standardize)
    fit, held = bags[:200], bags[200:]
    target = torch.cat([y for _, y in held]).double().numpy()
    fit_mean = float(torch.cat([y for _, y in fit]).double().mean())

    torch.manual_seed(seed)
    module = build(width, **model_options)
    step_lr = lr * (REAL_WIDTH / width) ** 1.5
    solver = optimizer(module.parameters(), lr=step_lr, weight_decay=weight_decay)
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(solver, factor=0.5, patience=3)
    order = torch.Generator().manual_seed(seed)
    rows, step = [], 0
    for epoch in range(1, epochs + 1):
        module.train()
        for i in torch.randperm(len(fit), generator=order).tolist():
            step += 1
            if step <= warmup:
                for group in solver.param_groups:
                    group["lr"] = step_lr * step / warmup
            bag, index = fit[i]
            solver.zero_grad()
            nn.functional.mse_loss(module(bag)[0], index).backward()
            if clip is not None:
                nn.utils.clip_grad_norm_(module.parameters(), clip)
            solver.step()
        module.eval()
        with torch.no_grad():
            predicted = torch.cat([module(bag)[0] for bag, _ in held]).double().numpy()
        mse = float(np.square(predicted - target).mean())
        plateau.step(mse)
        rows.append(
            {
                "epoch": epoch,
                "validation_mse": mse,
                "validation_mae": float(np.abs(predicted - target).mean()),
                "validation_spearman": float(spearmanr(predicted, target)[0]),
            }
        )
    return {
        "constant_mae": float(np.abs(target - fit_mean).mean()),
        "selected": min(rows, key=lambda row: row["validation_mse"]),
    }


def first_step(width, attention=False):
    """Change in one prediction after one recorded Adam step, at the real rate."""
    torch.manual_seed(0)
    bag, _ = synthetic_bags(width, 1)[0]
    if attention:
        bag = bag[:, :-2]
        module = MammaprintModule(
            IdentityEncoder(width), AttentionMIL(width, 512), LinearHead(width)
        )
    else:
        module = build(width)
    module.eval()
    solver = torch.optim.Adam(
        module.parameters(), lr=RECORDED["lr"], weight_decay=1e-3, foreach=False
    )
    before = module(bag)[0]
    before.sum().backward()
    gradient = sum(
        float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None
    )
    solver.zero_grad()
    nn.functional.mse_loss(module(bag)[0], before.detach() + 0.3).backward()
    solver.step()
    with torch.no_grad():
        moved = float((module(bag)[0] - before).abs())
    return {
        "width": width,
        "model": "gated attention" if attention else "spatial Transformer",
        "lr_times_gradient_l1": RECORDED["lr"] * gradient,
        "prediction_change": moved,
    }


def run(job):
    torch.set_num_threads(2)
    name, width, epochs, seed = job
    fit = train(width, seed, epochs=epochs, **CHANGES[name])
    return {"change": name, "width": width, "epochs": epochs, "seed": seed, **fit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(2)
    # The real width needs about 3 GB for a moment.
    steps = [
        first_step(width, attention)
        for width in (256, 640, REAL_WIDTH)
        for attention in (False, True)
    ]
    jobs = [(name, 256, 8, seed) for name in CHANGES for seed in range(3)]
    jobs += [
        (name, 512, 5, seed)
        for name in ("lr 1e-5", "lr 1e-5 and head dropout 0")
        for seed in range(3)
    ]
    # Dropout draws from the global generator, so each fit needs its own process.
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run, jobs))
    print(json.dumps({"first_step": steps, "fits": rows}, indent=1))


if __name__ == "__main__":
    main()
