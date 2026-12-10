"""Capture development-fold predictions and evaluate pooled out-of-fold results."""

import argparse
import csv
import hashlib
import math
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from lightning.pytorch import Callback

from ml.ridge_screening import ridge_path
from preprocessing.slide_statistics import _matrix, write_json
from scripts.ml.evaluate_e511_three_arm_endpoints import fixed_coverage_mask
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.fit_tiling_values_mask_pools import bootstrap_metrics, point_estimates


ARMS = ("agent", "query", "gated", "mean")
FOLDS = (1, 2, 3, 4, 5)
FILENAME = "outer-predictions.private.csv"
CAPPED_FILENAME = "outer-capped-predictions.private.csv"
EXPERIMENTS = {
    "agent": (ARMS, "agent", ("ridge", "mean", "gated", "query"), 2560),
    "sampling": (
        ("uniform1024", "uniform256", "spatial256"),
        "spatial256",
        ("uniform256", "uniform1024", "ridge"),
        2560,
    ),
    "clusters": (
        ("weighted", "transformer"),
        "transformer",
        ("weighted", "ridge"),
        1536,
    ),
}
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
BOOTSTRAP_SEED = 20261210
BOOTSTRAP_DRAWS = 2000


class OuterPredictions(Callback):
    """Capture the normal single-device test pass on the inner-MAE checkpoint."""

    def __init__(self, capped_tiles: int | None = None):
        if capped_tiles is not None and capped_tiles < 1:
            raise ValueError("The fixed inference tile budget must be positive")
        self.capped_tiles = capped_tiles

    def on_test_start(self, trainer, pl_module):
        best = trainer.checkpoint_callback.best_model_path
        if not best or not trainer.ckpt_path or Path(best) != Path(trainer.ckpt_path):
            raise RuntimeError(
                "Outer scoring requires the selected inner-MAE checkpoint"
            )
        self.rows = []
        self.capped_rows = []
        self.batch_scores = []
        self.handle = pl_module.register_forward_hook(self.capture)

    def capture(self, module, args, output):
        self.batch_scores.append(float(output[0].detach().item()))

    def on_test_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0
    ):
        if len(self.batch_scores) != len(batch):
            raise RuntimeError("Unexpected number of outer predictions")
        self.rows.extend(
            (sample[2]["slide_id"], score)
            for sample, score in zip(batch, self.batch_scores, strict=True)
        )
        if self.capped_tiles is not None:
            for (bag, _, metadata), score in zip(batch, self.batch_scores, strict=True):
                slide = metadata["slide_id"]
                if len(bag) > self.capped_tiles:
                    key = hashlib.sha256(f"{BOOTSTRAP_SEED}:{slide}".encode()).digest()
                    rng = np.random.default_rng(int.from_bytes(key[:8], "little"))
                    indices = rng.choice(
                        len(bag), size=self.capped_tiles, replace=False
                    )
                    indices = torch.as_tensor(indices, device=bag.device)
                    score = float(pl_module.forward(bag[indices])[0].detach().item())
                self.capped_rows.append((slide, score))
        self.batch_scores.clear()

    def on_test_end(self, trainer, pl_module):
        self.handle.remove()
        self.handle = None
        write_predictions(FILENAME, self.rows)
        if self.capped_tiles is not None:
            write_predictions(CAPPED_FILENAME, self.capped_rows)

    def on_exception(self, trainer, pl_module, exception):
        if getattr(self, "handle", None) is not None:
            self.handle.remove()
            self.handle = None


def write_predictions(filename, rows):
    if not rows or not all(math.isfinite(score) for _, score in rows):
        raise RuntimeError("Outer predictions must be nonempty and finite")
    path = Path(os.environ["TRAIN_RUN_DIR"]) / filename
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("slide_id", "prediction"))
        writer.writerows(rows)


def load_predictions(path, expected):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    result = {row["slide_id"]: float(row["prediction"]) for row in rows}
    if (
        len(result) != len(rows)
        or result.keys() != expected
        or not all(math.isfinite(score) for score in result.values())
    ):
        raise ValueError("An outer prediction file does not match the sealed fold")
    return result


def slide_mean(path, width=2560):
    total = np.zeros(width, dtype=np.float64)
    count = 0
    with pq.ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(columns=["embedding"], batch_size=512):
            tile_vectors = _matrix(batch.column(0), width)
            total += tile_vectors.sum(axis=0, dtype=np.float64)
            count += batch.num_rows
    if count == 0:
        raise ValueError("An admitted ridge bag has no tiles")
    return total / count


def held_predictions(
    folds, runs, rows, target, *, arms=ARMS, ridge_folds=None, width=2560, capped=False
):
    ids = {row["slide_id"]: index for index, row in enumerate(rows)}
    if len(ids) != len(rows):
        raise ValueError("Duplicate slides in the sealed roster")
    paths = {}
    held_indices = {}
    scores = {arm: np.full(len(rows), np.nan) for arm in arms}
    partitions = {}
    for fold in FOLDS:
        part = folds / f"fold-{fold}"
        held = {row["slide_id"] for row in rows if int(row["fold"]) == fold}
        partition_paths = {
            split: {p.stem: p for p in (part / split).glob("*.parquet")}
            for split in ("train", "val", "held")
        }
        parts = {split: set(files) for split, files in partition_paths.items()}
        if (
            parts["held"] != held
            or not all(parts.values())
            or set.union(*parts.values()) - ids.keys()
            or sum(map(len, parts.values())) != len(set.union(*parts.values()))
        ):
            raise ValueError(
                "A local partition differs from the sealed development roster"
            )
        families = {
            split: {rows[ids[slide]]["family"] for slide in slides}
            for split, slides in parts.items()
        }
        if sum(map(len, families.values())) != len(set.union(*families.values())):
            raise ValueError("A family crosses gradient, checkpoint or held partitions")
        if not capped:
            for split, files in partition_paths.items():
                if ridge_folds is None:
                    paths.update(files)
                else:
                    raw = ridge_folds / f"fold-{fold}" / split
                    if {path.stem for path in raw.glob("*.parquet")} != files.keys():
                        raise ValueError("Raw and cluster fold assignments differ")
                    paths.update(
                        {slide: raw / path.name for slide, path in files.items()}
                    )
        partitions[fold] = {
            split: np.array([ids[slide] for slide in sorted(slides)])
            for split, slides in parts.items()
        }
        held_indices[fold] = partitions[fold]["held"]
        filename = CAPPED_FILENAME if capped else FILENAME
        for arm in arms:
            values = load_predictions(runs / f"{arm}-fold-{fold}" / filename, held)
            for slide, score in values.items():
                scores[arm][ids[slide]] = score

    if not all(np.isfinite(values).all() for values in scores.values()):
        raise ValueError("Each arm must cover the complete outer assessment roster")
    if capped:
        return scores, {}, held_indices

    scores["ridge"] = np.full(len(rows), np.nan)
    matrix = np.stack([slide_mean(paths[slide], width) for slide in ids])
    selected = {}
    for fold, part in partitions.items():
        train, inner, held = (part[key] for key in ("train", "val", "held"))
        weights, bias = ridge_path(matrix[train], target[train], RIDGE_ALPHAS)
        inner_scores = matrix[inner] @ weights + bias
        mae = np.abs(inner_scores - target[inner, None]).mean(axis=0)
        best = min(range(len(RIDGE_ALPHAS)), key=lambda i: (mae[i], -RIDGE_ALPHAS[i]))
        scores["ridge"][held] = matrix[held] @ weights[:, best] + bias[best]
        selected[str(fold)] = RIDGE_ALPHAS[best]
    if not all(np.isfinite(values).all() for values in scores.values()):
        raise ValueError("Each arm must cover the complete outer assessment roster")
    return scores, selected, held_indices


def summarize(
    rows,
    target,
    scores,
    held_indices,
    *,
    candidate="agent",
    controls=("ridge", "mean", "gated", "query"),
):
    ids = [row["slide_id"] for row in rows]
    families = np.array([row["family"] for row in rows])
    draws = stratified_record_draws(
        target >= 0, families, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED
    )
    metrics = {}
    misses = {}
    boot = {}
    for arm, pred in scores.items():
        correct = (pred >= 0) == (target >= 0)
        high = (target <= -0.30) & ~correct
        low = (target >= 0.30) & ~correct
        match = fixed_coverage_mask(pred, ids)
        misses[arm] = {
            "high_zero": high,
            "low_zero": low,
            "high_matched": high & match,
            "low_matched": low & match,
        }
        metrics[arm] = (
            point_estimates(target, pred)
            | {key: int(mask.sum()) for key, mask in misses[arm].items()}
            | {
                "matched_answers": int(match.sum()),
                "matched_correct": int((match & correct).sum()),
            }
        )
        boot[arm] = bootstrap_metrics(target, pred, draws)

    def compare(proposed, control):
        paired = {}
        for i, key in enumerate(("auroc", "index_mae")):
            paired[key] = {
                "delta": metrics[proposed][key] - metrics[control][key],
                "interval_95": np.quantile(
                    boot[proposed][i] - boot[control][i], [0.025, 0.975]
                ).tolist(),
            }
        for key, mask in misses[proposed].items():
            reference = misses[control][key]
            paired[key] = {
                "introduced": int((mask & ~reference).sum()),
                "resolved": int((reference & ~mask).sum()),
            }
        return paired

    contrasts = {control: compare(candidate, control) for control in controls}
    primary = contrasts[controls[0]]
    gate = (
        primary["auroc"]["delta"] >= 0.005
        and primary["auroc"]["interval_95"][0] > 0
        and primary["index_mae"]["delta"] < 0
        and primary["high_zero"]["introduced"] == 0
        and metrics[candidate]["high_matched"] <= metrics[controls[0]]["high_matched"]
    )
    report = {
        "scope": "original_development_oof",
        "slides": len(rows),
        "families": len(set(families)),
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "metrics": metrics,
        "by_fold": {
            str(fold): {
                arm: point_estimates(target[held], pred[held])
                for arm, pred in scores.items()
            }
            for fold, held in held_indices.items()
        },
        f"{candidate}_minus_control": contrasts,
        "primary_gate_passed": bool(gate),
    }
    if "uniform1024" in scores and "uniform256" in scores:
        report["uniform256_minus_uniform1024"] = compare("uniform256", "uniform1024")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folds", "runs", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--experiment", choices=EXPERIMENTS, default="agent")
    parser.add_argument("--ridge-folds", type=Path)
    args = parser.parse_args()
    if args.experiment == "clusters" and args.ridge_folds is None:
        parser.error("Cluster evaluation requires the raw fold root for CPU ridge")
    with (args.folds / "roster.private.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        rows = list(csv.DictReader(stream))
    target = np.array([float(row["mammaprint_index"]) for row in rows])
    if len(rows) != 1428 or not np.isfinite(target).all():
        raise ValueError("Expected the complete original development roster")
    arms, candidate, controls, width = EXPERIMENTS[args.experiment]
    scores, selected, held = held_predictions(
        args.folds,
        args.runs,
        rows,
        target,
        arms=arms,
        ridge_folds=args.ridge_folds,
        width=width,
    )
    report = summarize(
        rows, target, scores, held, candidate=candidate, controls=controls
    )
    report |= {"experiment": args.experiment, "ridge_alpha_by_fold": selected}
    if args.experiment == "sampling":
        capped, _, held = held_predictions(
            args.folds, args.runs, rows, target, arms=arms, capped=True
        )
        report["common_uniform_256_inference"] = summarize(
            rows, target, capped, held, candidate=candidate, controls=controls[:-1]
        )
    write_json(args.output, report)
    print(args.output.read_text(encoding="utf-8"), end="", flush=True)


if __name__ == "__main__":
    main()
