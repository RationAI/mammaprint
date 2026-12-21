"""Train H-optimus-1 itself on the index, starting exactly at the E563 ridge (E661).

Every earlier model here reads frozen tile embeddings. This worker adapts the
encoder with rank-8 LoRA on the attention layers of its last eight blocks, using
the slide index as the only label.

A slide has up to 3,000 tiles, too many to push gradients through. The stored
E563 slide mean already covers all of them, so sampled tiles are only used to
estimate how the adapter *changes* that mean (a control variate):

    prediction = E563 score + w . mean over K tiles of (adapted CLS - frozen CLS)

``w`` is the frozen E563 ridge weight. With the adapter at zero the prediction is
the E563 score bit for bit, so any difference is what encoder training added.

Training residuals must be honest: a ridge scored on its own fit rows hides the
errors the encoder should learn. Each training slide is therefore scored by a
cross-fitted ridge that excludes its original fold and accession family. An inner
validation set (10% of families) picks the epoch, and epoch 0 (no change) is a
candidate, so a run that learns nothing returns the baseline.

``fit`` runs one outer fold on one GPU. ``--arm shuffled`` permutes the training
residuals across slides and must show no gain. ``aggregate`` joins the five folds
on CPU. The test split is never listed or read. H-optimus-1 is CC BY-NC-ND 4.0, so
the adapter is kept on the protected project volume and never published.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from preprocessing.slide_statistics import _local_dir, _staged_file, write_json
from scripts.ml import e595_ridge_core as core
from scripts.ml import run_e584_h1_laplacian_scores as selection
from scripts.ml.e563_residual_core import (
    Development,
    compare,
    load_development,
    outer_fold,
    residual_correlation,
    ridge_head,
)
from scripts.ml.magnification_mask_policies import load_reference_roster


EXPERIMENT = "E661"
ARMS = ("lora", "shuffled")
FOLDS = (1, 2, 3, 4, 5)
MODEL_ID = "bioptimus/H-optimus-1"
REVISION = "73eae5560d9850d978f7289a1585a91a90dd7cf1"
SEED = 20261221
TAIL_BLOCKS = 8
RANK = 8
EPOCHS = 8
TRAIN_TILES = 32
INNER_TILES = 64
SCORE_TILES = 256
BATCH_SLIDES = 2
STEP_SLIDES = 8
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01
INNER_FRACTION = 0.10
FROZEN_TOL = 1e-4
# Pilot gate: about 94% of true correlations of 0.17 pass, and 9% of null effects.
MIN_PILOT_R = 0.08


# ------------------------------------------------------------------ partitions


def inner_validation(families: np.ndarray, target: np.ndarray, seed: int) -> np.ndarray:
    """Mask of 10% of accession families, stratified by assay sign."""
    names, first = np.unique(families, return_index=True)
    rng = np.random.default_rng(seed)
    chosen: list[str] = []
    for sign in (False, True):
        group = names[(target[first] >= 0) == sign]
        chosen.extend(rng.permutation(group)[: round(len(group) * INNER_FRACTION)])
    return np.isin(families, chosen)


def training_plan(dev: Development, fold: int, arm: str) -> dict:
    """Rows, baseline scores, ridge weights and residual targets for one outer fold."""
    fit, held = outer_fold(dev, fold)
    inner = inner_validation(dev.families[fit], dev.target[fit], SEED + fold)
    learn, check = fit[~inner], fit[inner]
    weights, base = np.empty((len(learn), dev.features.shape[1])), np.empty(len(learn))
    for _, rows, assess in core.cross_validation(
        learn, dev.folds, dev.families, dev.target
    ):
        weight, intercept = ridge_head(dev.features, dev.target, rows)
        at = np.searchsorted(learn, assess)
        weights[at] = weight
        base[at] = dev.features[assess] @ weight + intercept
    residual = dev.target[learn] - base
    if arm == "shuffled":
        residual = np.random.default_rng(SEED + 100 + fold).permutation(residual)
    check_weight, check_intercept = ridge_head(dev.features, dev.target, learn)
    score_weight, _ = ridge_head(dev.features, dev.target, fit)
    if set(dev.families[learn]) & set(dev.families[check]) or set(
        dev.families[fit]
    ) & set(dev.families[held]):
        raise ValueError("An accession family crosses a partition")
    return {
        "learn": learn,
        "check": check,
        "held": held,
        "learn_weight": weights,
        "learn_residual": residual,
        "check_weight": check_weight,
        "check_residual": dev.target[check]
        - (dev.features[check] @ check_weight + check_intercept),
        "score_weight": score_weight,
    }


# ------------------------------------------------------------------ encoder


def add_lora(module, tail: int, rank: int) -> list:
    """Freeze the ViT and wrap the tail attention projections with rank-r updates."""
    import torch
    from torch import nn

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear):
            super().__init__()
            self.base, self.enabled = base, True
            device = base.weight.device
            self.down = nn.Parameter(torch.empty(rank, base.in_features, device=device))
            self.up = nn.Parameter(torch.zeros(base.out_features, rank, device=device))
            nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

        def forward(self, x):
            out = self.base(x)
            if not self.enabled:
                return out
            return out + (x @ self.down.t().to(x.dtype)) @ self.up.t().to(x.dtype)

    module.requires_grad_(False)
    layers = []
    for block in module.blocks[-tail:]:
        for name in ("qkv", "proj"):
            layer = LoRALinear(getattr(block.attn, name))
            setattr(block.attn, name, layer)
            layers.append(layer)
    return layers


class DeltaEncoder:
    """Adapted minus frozen CLS token; the frozen trunk runs once per tile."""

    def __init__(self, module, tail: int = TAIL_BLOCKS, rank: int = RANK):
        self.module, self.tail = module.eval(), tail
        self.layers = add_lora(module, tail, rank)
        self.checked = False

    def parameters(self) -> list:
        return [p for layer in self.layers for p in (layer.down, layer.up)]

    def state(self) -> list:
        return [p.detach().cpu().clone() for p in self.parameters()]

    def load(self, state: list) -> None:
        for parameter, value in zip(self.parameters(), state, strict=True):
            parameter.data.copy_(value)

    def _head(self, tokens):
        m = self.module
        for block in m.blocks[-self.tail :]:
            tokens = block(tokens)
        return m.forward_head(m.norm(tokens)).float()

    def _set(self, enabled: bool) -> None:
        for layer in self.layers:
            layer.enabled = enabled

    def __call__(self, images):
        import torch

        m = self.module
        with torch.no_grad():
            self._set(False)
            tokens = m.norm_pre(m.patch_drop(m._pos_embed(m.patch_embed(images))))
            for block in m.blocks[: -self.tail]:
                tokens = block(tokens)
            frozen = self._head(tokens)
            if not self.checked:
                # The split forward must be the production forward.
                direct = m(images).float()
                error = (direct - frozen).norm() / direct.norm()
                if not error <= FROZEN_TOL:
                    raise ValueError(f"Split forward differs from the ViT: {error}")
                self.checked = True
        self._set(True)
        return self._head(tokens) - frozen


def load_encoder(device):
    from preprocessing.tile_encoders import HOptimus

    return DeltaEncoder(HOptimus(version=1, revision=REVISION).module.to(device))


# ------------------------------------------------------------------ tiles


def tile_sample(slide: str, count: int, size: int, draw: int) -> np.ndarray:
    """Deterministic tile subset; bags smaller than ``size`` repeat tiles."""
    key = hashlib.sha256(f"{SEED}:{slide}:{draw}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(key, "little"))
    return np.sort(rng.choice(count, size=size, replace=count < size))


class SlideTiles:
    """One item is one slide: ``size`` RGB tiles read at the stored coordinates."""

    def __init__(self, slides: list[dict], size: int, draw: int):
        self.slides, self.size, self.draw = slides, size, draw

    def __len__(self) -> int:
        return len(self.slides)

    def __getitem__(self, index: int):
        import torch
        from ratiopath.openslide import OpenSlide

        slide = self.slides[index]
        if stat := slide["source_stat"]:
            found = os.stat(slide["path"])
            if [found.st_size, found.st_mtime_ns] != list(stat):
                raise ValueError("A source WSI changed after the selection was frozen")
        rows = tile_sample(slide["slide_id"], len(slide["xy"]), self.size, self.draw)
        reader = OpenSlide(slide["path"])
        try:
            tiles = [
                reader.read_tile(
                    int(x), int(y), selection.EXTENT, selection.EXTENT, slide["level"]
                )
                for x, y in slide["xy"][rows]
            ]
        finally:
            reader.close()
        return index, torch.from_numpy(np.stack(tiles))


def loader(slides: list[dict], size: int, draw: int, workers: int):
    from torch.utils.data import DataLoader

    extra = {"multiprocessing_context": "spawn", "timeout": 900} if workers else {}
    return DataLoader(
        SlideTiles(slides, size, draw),
        batch_size=BATCH_SLIDES,
        num_workers=workers,
        pin_memory=workers > 0,
        **extra,
    )


def staged_slides(config: dict, roster: dict, slides: list[str], work: Path) -> dict:
    """Pinned residual90 tile coordinates of the requested development slides."""
    uri = config["selection"]["uri"]
    with _staged_file(uri, _local_dir(uri), "manifest.json", None, work) as path:
        manifest = selection.load_manifest(path)
    entries = selection.shard_entries(manifest, roster, slides)
    with _staged_file(uri, _local_dir(uri), "frozen.tar.gz", None, work) as path:
        tables = selection.extract_tiles(path, entries, work)
    return {
        slide: {
            "slide_id": slide,
            "path": selection._source_path(entry["path"]),
            "level": entry["level"],
            "source_stat": entry.get("source_stat"),
            "xy": selection.residual90(tables[slide]),
        }
        for slide, entry in entries.items()
    }


# ------------------------------------------------------------------ training


class Trainer:
    def __init__(self, encoder, device, workers: int):
        import torch

        from preprocessing.tile_encoders import ENCODERS

        spec = ENCODERS["h_optimus_1"]
        self.encoder, self.device, self.workers = encoder, device, workers
        self.mean = torch.tensor(spec.mean, device=device) * 255
        self.scale = (torch.tensor(spec.std, device=device) * 255).reciprocal()
        self.tiles = 0

    def delta(self, images, weight):
        """Mean change of the predicted index for each slide in the batch."""
        import torch

        slides, size = images.shape[:2]
        flat = images.to(self.device, non_blocking=True).flatten(0, 1).float()
        flat = flat.sub_(self.mean).mul_(self.scale).permute(0, 3, 1, 2)
        with torch.autocast(
            self.device.type, torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            change = self.encoder(flat)
        self.tiles += len(flat)
        change = change.view(slides, size, -1).mean(dim=1)
        return (change * weight.to(change)).sum(dim=-1)

    def score(self, slides: list[dict], weight: np.ndarray, size: int) -> np.ndarray:
        """Predicted index change on a fixed tile draw."""
        import torch

        result = np.full(len(slides), np.nan)
        w = torch.from_numpy(weight).float()
        with torch.inference_mode():
            for index, images in loader(slides, size, -1, self.workers):
                result[index.numpy()] = self.delta(images, w).cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite slide scores")
        return result

    def fit(self, plan: dict, learn: list[dict], check: list[dict]) -> list[dict]:
        import torch

        parameters = self.encoder.parameters()
        optimizer = torch.optim.AdamW(
            parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
        )
        steps = EPOCHS * math.ceil(len(learn) / STEP_SLIDES)
        warmup = max(1, steps // (2 * EPOCHS))
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda s: min((s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * s / steps))),
        )
        weight = torch.from_numpy(plan["learn_weight"]).float()
        residual = torch.from_numpy(plan["learn_residual"]).float()
        baseline = float(np.mean(plan["check_residual"] ** 2))
        history = [{"epoch": 0, "inner_mse": baseline, "train_mse": None}]
        best, state = baseline, self.encoder.state()
        for epoch in range(1, EPOCHS + 1):
            started, total = perf_counter(), 0.0
            order = np.random.default_rng(SEED + epoch).permutation(len(learn))
            chunks = [
                order[i : i + STEP_SLIDES] for i in range(0, len(order), STEP_SLIDES)
            ]
            batches = iter(
                loader([learn[i] for i in order], TRAIN_TILES, epoch, self.workers)
            )
            for chunk in chunks:
                for _ in range(math.ceil(len(chunk) / BATCH_SLIDES)):
                    index, images = next(batches)
                    rows = order[index.numpy()]
                    error = self.delta(images, weight[rows]) - residual[rows].to(
                        self.device
                    )
                    (error.square().sum() / len(chunk)).backward()
                    total += float(error.detach().square().sum())
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                schedule.step()
            change = self.score(check, plan["check_weight"], INNER_TILES)
            row = {
                "epoch": epoch,
                "train_mse": total / len(learn),
                "inner_mse": float(np.mean((plan["check_residual"] - change) ** 2)),
                "seconds": perf_counter() - started,
            }
            history.append(row)
            print(json.dumps(row), flush=True)
            if row["inner_mse"] < best:
                best, state = row["inner_mse"], self.encoder.state()
        self.encoder.load(state)
        return history


def fit_fold(
    config: dict,
    fold: int,
    arm: str,
    output: Path,
    scratch: Path,
    *,
    workers: int = 12,
    device: str = "cuda:0",
    encoder_factory=load_encoder,
) -> dict:
    import torch

    started = perf_counter()
    if arm not in ARMS or fold not in FOLDS:
        raise ValueError("Unknown arm or fold")
    name = f"{arm}-fold{fold}"
    if (output / f"{name}.json").exists():
        raise ValueError(f"{name} already finished")
    dev = load_development(config)
    plan = training_plan(dev, fold, arm)
    roster = load_reference_roster(config)
    scratch.mkdir(parents=True, exist_ok=True)
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    wanted = [*plan["learn"], *plan["check"], *plan["held"], *dev.val]
    with TemporaryDirectory(prefix="e661-", dir=scratch) as temp:
        slides = staged_slides(
            config, roster, [str(s) for s in dev.ids[wanted]], Path(temp)
        )

    def bags(rows) -> list[dict]:
        return [slides[str(s)] for s in dev.ids[rows]]

    target = torch.device(device)
    torch.manual_seed(SEED + fold)
    trainer = Trainer(encoder_factory(target), target, workers)
    ticked = perf_counter()
    history = trainer.fit(plan, bags(plan["learn"]), bags(plan["check"]))
    best = min(history, key=lambda row: row["inner_mse"])
    changes = {
        key: trainer.score(bags(rows), plan["score_weight"], SCORE_TILES)
        if best["epoch"]
        else np.zeros(len(rows))
        for key, rows in (("held", plan["held"]), ("val", dev.val))
    }
    held = np.searchsorted(dev.train, plan["held"])
    residual = dev.target[plan["held"]] - dev.scores[core.COHORTS[0]][held]
    link = residual_correlation(residual, changes["held"], dev.families[plan["held"]])
    np.savez(
        output / f"{name}.private.npz",
        held_ids=dev.ids[plan["held"]],
        held=changes["held"],
        val_ids=dev.ids[dev.val],
        val=changes["val"],
    )
    torch.save(trainer.encoder.state(), output / f"{name}-adapter.private.pt")
    result = {
        "experiment": EXPERIMENT,
        "arm": arm,
        "fold": fold,
        "slides": {k: len(plan[k]) for k in ("learn", "check", "held")},
        "best_epoch": best["epoch"],
        "history": history,
        "held_residual_correlation": link,
        "held_change_sd": float(changes["held"].std()),
        "continue": bool(best["epoch"] > 0 and link["r"] >= MIN_PILOT_R),
        "tiles_per_second": trainer.tiles / (perf_counter() - ticked),
        "peak_vram_bytes": torch.cuda.max_memory_allocated(target)
        if target.type == "cuda"
        else 0,
        "baseline_replay": dev.replay,
        "seconds": perf_counter() - started,
        "test_inputs": [],
    }
    write_json(output / f"{name}.json", result)
    return result


# ------------------------------------------------------------------ aggregate


def aggregate(config: dict, output: Path) -> dict:
    """Five-fold paired comparison with E563; every fold must be present."""
    dev = load_development(config)
    oof, val = (dev.scores[cohort] for cohort in core.COHORTS)
    change, refits, runs = np.full(len(dev.train), np.nan), [], []
    position = {s: i for i, s in enumerate(dev.ids[dev.train])}
    for fold in FOLDS:
        runs.append(json.loads((output / f"lora-fold{fold}.json").read_bytes()))
        with np.load(
            output / f"lora-fold{fold}.private.npz", allow_pickle=False
        ) as data:
            change[[position[s] for s in data["held_ids"]]] = data["held"]
            if not np.array_equal(data["val_ids"], dev.ids[dev.val]):
                raise ValueError("Validation rows are out of roster order")
            refits.append(data["val"])
    if not np.isfinite(change).all():
        raise ValueError("The five folds do not cover the training roster")
    target, families = dev.target[dev.train], dev.families[dev.train]
    result = {
        "experiment": EXPERIMENT,
        core.COHORTS[0]: {
            "baseline": core.arm_metrics(target, oof),
            "residual_correlation": residual_correlation(
                target - oof, change, families
            ),
            **compare(target, oof + change, oof, families),
        },
        core.COHORTS[1]: compare(
            dev.target[dev.val],
            val + np.mean(refits, axis=0),
            val,
            dev.families[dev.val],
        ),
        "folds": [
            {k: run[k] for k in ("fold", "best_epoch", "held_residual_correlation")}
            for run in runs
        ],
        "test_inputs": [],
    }
    np.savez(output / "predictions.private.npz", ids=dev.ids[dev.train], change=change)
    write_json(output / "aggregate.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "aggregate"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=Path("/scratch/e661"))
    parser.add_argument("--fold", type=int, choices=FOLDS)
    parser.add_argument("--arm", choices=ARMS, default="lora")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    config = json.loads(args.config.read_bytes())
    if args.stage == "aggregate":
        result = aggregate(config, args.output)
    else:
        if args.fold is None:
            parser.error("fit needs --fold")
        result = fit_fold(
            config, args.fold, args.arm, args.output, args.scratch, workers=args.workers
        )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
