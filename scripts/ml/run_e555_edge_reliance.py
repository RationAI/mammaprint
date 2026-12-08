"""E555-E558: measure and reduce how much CM5-L2-Lin-Attn-Reg relies on tissue-edge tiles.

One self-contained CPU worker with two commands:

``ablate`` (E555)
    Replays the frozen CM5-L2-Lin-Attn-Reg-s2 checkpoint on the 304 archived
    validation slides. It drops tiles by fixed edge and quality policies at
    inference, compares each policy with count-matched random drops, and computes
    the exact leave-one-out (LOO) effect of every tile on the full bag.

``train`` (E556-E558)
    Retrains the same gated-attention MIL recipe (Adam 1e-3, weight decay 1e-3,
    ReduceLROnPlateau 0.5/3, early stopping 10 on validation MSE, at most 100
    epochs, one slide per step) for one or more arms and seeds:

    * ``baseline``: the full CM5 bags (paired control in this pipeline).
    * ``edge_gate``: drop tiles within ``edge_um`` of the outer tissue boundary.
    * ``bounded``: clip per-tile outputs to each slide's 5th-95th percentiles
      before attention pooling.
    * ``erased``: remove the linear edge and residual-artifact concepts from
      the embeddings with a LEACE eraser fitted on training tiles.

Edge distance is measured on the L2 stride grid of the slide's tissue-and-QC
passing tiles (the threshold-scan table) after filling enclosed holes, so fat
lumens and artifact islands inside the section do not count as edges.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import ndimage


WIDTH = 2560
HIDDEN = 512
DROPOUT = 0.5
SCORES = ("tissue", "blur", "folding", "residual", "epithelium", "cancer")
EDGE_CUTOFFS_UM = (200.0, 400.0)
CLEAN_CUTOFF = 0.9
RANDOM_DRAWS = 10
BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20261208
BOUNDED_QUANTILE = 0.05
ERASER_TILES_PER_SLIDE = 256
PROBE_TILES_PER_SLIDE = 64
PARITY_TOLERANCE = 1e-5
LN_EPS = 1e-5
ARMS = ("baseline", "edge_gate", "bounded", "erased")


# --------------------------------------------------------------------------- inputs


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checked(path: Path, expected: str, label: str) -> Path:
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(
            f"{label} checksum {actual} differs from the pinned {expected}"
        )
    return path


def download(uri: str, destination: Path, attempts: int = 4) -> Path:
    """Download one MLflow artifact file into ``destination`` with retries."""
    from mlflow.artifacts import download_artifacts

    destination.mkdir(parents=True, exist_ok=True)
    for attempt in range(attempts):
        try:
            return Path(download_artifacts(artifact_uri=uri, dst_path=str(destination)))
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * (attempt + 1))
    raise AssertionError("unreachable")


def list_bags(uri: str) -> dict[str, int]:
    from mlflow.artifacts import list_artifacts

    files = {}
    for info in list_artifacts(artifact_uri=uri):
        name = Path(info.path).name
        if not info.is_dir and name.endswith(".parquet"):
            files[name[: -len(".parquet")]] = int(info.file_size or 0)
    return files


def labeled_slides(mapping: Path) -> dict[str, float]:
    table = pd.read_csv(mapping)
    table = table.dropna(subset=["mammaprint_index"])
    names = table["path"].map(lambda value: Path(value).stem)
    if names.duplicated().any():
        raise ValueError("The label mapping has duplicate slide stems")
    return dict(zip(names, table["mammaprint_index"].astype(float), strict=True))


@dataclass(frozen=True)
class ScanTable:
    """Tissue-and-QC passing L2 tiles with their mask scores, per slide stem."""

    rows: pd.DataFrame
    index: dict[str, np.ndarray]
    geometry: dict[str, tuple[int, float]]

    @classmethod
    def load(cls, spec: dict, stems: set[str], scratch: Path) -> ScanTable:
        directory = scratch / "scan"
        paths = {}
        for name in ("slides.parquet", "tiles.parquet"):
            path = download(f"{spec['uri']}/{name}", directory)
            paths[name] = checked(path, spec["sha256"][name], name)
        slides = pd.read_parquet(
            paths["slides.parquet"],
            columns=["id", "path", "level", "stride_x", "stride_y", "mpp_x"],
        )
        slides["stem"] = slides["path"].map(lambda value: Path(value).stem)
        slides = slides[slides["stem"].isin(stems)]
        if slides["stem"].duplicated().any() or slides["id"].duplicated().any():
            raise ValueError("Duplicate slide identities in the threshold scan")
        if not (
            slides["level"].eq(2).all()
            and slides["stride_x"].eq(slides["stride_y"]).all()
        ):
            raise ValueError("Expected L2 square-stride threshold-scan geometry")
        stem_of = dict(zip(slides["id"], slides["stem"], strict=True))
        columns = ["slide_id", "x", "y", *(f"{name}_overlap" for name in SCORES)]
        rows = pd.read_parquet(
            paths["tiles.parquet"],
            columns=columns,
            filters=[("slide_id", "in", list(stem_of))],
        )
        rows["slide_id"] = rows["slide_id"].map(stem_of)
        geometry = {
            stem: (int(stride), float(mpp))
            for stem, stride, mpp in zip(
                slides["stem"], slides["stride_x"], slides["mpp_x"], strict=True
            )
        }
        index = {
            stem: np.asarray(ix)
            for stem, ix in rows.groupby("slide_id").indices.items()
        }
        return cls(rows, index, geometry)

    def tile_features(self, stem: str, xy: np.ndarray) -> np.ndarray:
        """Return (N, 8) float32 columns: six scores, outer and any-boundary distance."""
        if stem not in self.index:
            raise ValueError(f"No threshold-scan rows for {stem}")
        rows = self.rows.iloc[self.index[stem]]
        scan_xy = rows[["x", "y"]].to_numpy(np.int64)
        stride, mpp = self.geometry[stem]
        outer, any_boundary = edge_distances(scan_xy, xy, stride, mpp)
        keyed = rows.set_index(["x", "y"], verify_integrity=True)
        order = keyed.index.get_indexer(pd.MultiIndex.from_arrays(xy.T))
        if (order < 0).any():
            raise ValueError(f"{stem}: bag tiles missing from the threshold scan")
        scores = keyed.iloc[order][[f"{name}_overlap" for name in SCORES]].to_numpy()
        return np.column_stack((scores, outer, any_boundary)).astype(np.float32)


FEATURE_COLUMNS = (*SCORES, "edge_outer_um", "edge_any_um")


def edge_distances(
    candidates: np.ndarray, query: np.ndarray, stride: int, mpp: float
) -> tuple[np.ndarray, np.ndarray]:
    """Distance (µm) from each query tile cell to the nearest cell outside the set.

    ``candidates`` are the tissue-and-QC passing tile origins of one slide. The
    outer distance fills enclosed holes first; the any-boundary distance does not.
    """
    origin = candidates.min(axis=0)
    if ((candidates - origin) % stride).any() or ((query - origin) % stride).any():
        raise ValueError("Tile origins are off the stride grid")
    cells = (candidates - origin) // stride
    occupied = np.zeros((cells[:, 1].max() + 3, cells[:, 0].max() + 3), dtype=bool)
    occupied[cells[:, 1] + 1, cells[:, 0] + 1] = True
    any_boundary = ndimage.distance_transform_edt(occupied)
    outer = ndimage.distance_transform_edt(ndimage.binary_fill_holes(occupied))
    q = (query - origin) // stride + 1
    if (
        (q < 1).any()
        or (q[:, 0] >= occupied.shape[1] - 1).any()
        or (q[:, 1] >= occupied.shape[0] - 1).any()
        or not occupied[q[:, 1], q[:, 0]].all()
    ):
        raise ValueError("Bag tiles are not a subset of the threshold-scan tiles")
    scale = stride * mpp
    return outer[q[:, 1], q[:, 0]] * scale, any_boundary[q[:, 1], q[:, 0]] * scale


def read_bag(path: Path) -> tuple[np.ndarray, np.ndarray]:
    table = pq.read_table(path, columns=["x", "y", "embedding"])
    xy = np.column_stack(
        [table[name].to_numpy().astype(np.int64) for name in ("x", "y")]
    )
    flat = table["embedding"].combine_chunks()
    values = flat.values.to_numpy(zero_copy_only=False)
    if len(values) != len(xy) * WIDTH:
        raise ValueError(f"{path.name}: expected {WIDTH}-wide embeddings")
    return xy, values.reshape(len(xy), WIDTH).astype(np.float32, copy=False)


@dataclass
class Cohort:
    split: str
    stems: list[str]
    target: np.ndarray
    inventory_sha256: str


def stage_split(
    spec: dict,
    split: str,
    labels: dict[str, float],
    expected: int,
    scan: ScanTable,
    cache: Path,
    workers: int,
    *,
    keep_float32: bool,
) -> Cohort:
    """Download one split, align scores and write per-slide caches.

    Each slide becomes ``<stem>.npy`` (float16, or float32 for ``keep_float32``)
    plus ``<stem>.features.npy``. Empty bags are excluded like the training
    dataset does, and the remaining count must equal ``expected``.
    """
    files = list_bags(spec["embeddings"][split])
    inventory = hashlib.sha256(json.dumps(sorted(files.items())).encode()).hexdigest()
    candidates = sorted(stem for stem in files if stem in labels)
    directory = cache / split
    directory.mkdir(parents=True, exist_ok=True)
    uri = spec["embeddings"][split]

    def stage(stem: str) -> str | None:
        target = directory / f"{stem}.npy"
        if target.exists():
            return stem
        with tempfile.TemporaryDirectory(dir=cache) as temporary:
            path = download(f"{uri}/{stem}.parquet", Path(temporary))
            if pq.read_metadata(path).num_rows == 0:
                return None
            xy, embeddings = read_bag(path)
        features = scan.tile_features(stem, xy)
        stored = embeddings.astype(np.float32 if keep_float32 else np.float16)
        if not np.isfinite(stored).all():
            raise ValueError(f"{stem}: embeddings overflow the cache dtype")
        np.save(directory / f"{stem}.xy.npy", xy)
        np.save(directory / f"{stem}.features.npy", features)
        np.save(directory / f"{stem}.tmp.npy", stored)
        (directory / f"{stem}.tmp.npy").rename(target)
        return stem

    staged = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for done, stem in enumerate(executor.map(stage, candidates), start=1):
            if stem is not None:
                staged.append(stem)
            if done % 100 == 0 or done == len(candidates):
                print(f"Staged {done}/{len(candidates)} {split} bags", flush=True)
    if len(staged) != expected:
        raise ValueError(
            f"Expected {expected} non-empty {split} bags, found {len(staged)}"
        )
    target = np.array([labels[stem] for stem in staged], dtype=np.float32)
    return Cohort(split, staged, target, inventory)


class Bags:
    """Memory-mapped cached bags with per-tile features."""

    def __init__(self, cache: Path, cohort: Cohort) -> None:
        self.directory = cache / cohort.split
        self.cohort = cohort

    def __len__(self) -> int:
        return len(self.cohort.stems)

    def embeddings(self, i: int) -> np.ndarray:
        return np.load(self.directory / f"{self.cohort.stems[i]}.npy", mmap_mode="r")

    def features(self, i: int) -> np.ndarray:
        return np.load(self.directory / f"{self.cohort.stems[i]}.features.npy")

    def xy(self, i: int) -> np.ndarray:
        return np.load(self.directory / f"{self.cohort.stems[i]}.xy.npy")


# --------------------------------------------------------------------------- model


def build_model(*, bounded_quantile: float | None = None):
    import torch
    from torch import nn

    class Aggregator(nn.Module):
        """Same parameters and maths as ml.models.aggregators.AttentionMIL."""

        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(WIDTH)
            self.attention_v = nn.Linear(WIDTH, HIDDEN)
            self.attention_u = nn.Linear(WIDTH, HIDDEN)
            self.attention_weights = nn.Linear(HIDDEN, 1)

        def forward(self, bag):
            bag = self.norm(bag)
            gate = torch.tanh(self.attention_v(bag)) * torch.sigmoid(
                self.attention_u(bag)
            )
            return bag, self.attention_weights(gate).squeeze(-1)

    class Head(nn.Module):
        """Same parameters as ml.models.heads.LinearHead."""

        def __init__(self) -> None:
            super().__init__()
            self.dropout = nn.Dropout(p=DROPOUT)
            self.linear = nn.Linear(WIDTH, 1)
            nn.init.xavier_uniform_(self.linear.weight, gain=1.0)
            nn.init.zeros_(self.linear.bias)

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.aggregator = Aggregator()
            self.head = Head()
            self.bounded_quantile = bounded_quantile

        def forward(self, bag):
            """Return (prediction, attention, per-tile output)."""
            features, scores = self.aggregator(bag)
            attention = torch.softmax(scores, dim=0)
            if self.bounded_quantile is None:
                pooled = (attention.unsqueeze(-1) * features).sum(dim=0)
                prediction = self.head.linear(self.head.dropout(pooled)).squeeze(-1)
                with torch.no_grad():
                    tiles = self.head.linear(features).squeeze(-1)
                return prediction, attention, tiles
            # One dropout mask per bag matches dropout on the pooled vector.
            if self.training:
                keep = torch.rand(WIDTH, device=bag.device) >= DROPOUT
                features = features * keep / (1 - DROPOUT)
            tiles = self.head.linear(features).squeeze(-1)
            q = self.bounded_quantile
            bounds = torch.quantile(tiles.detach(), torch.tensor([q, 1 - q]))
            clipped = torch.clamp(tiles, min=bounds[0], max=bounds[1])
            return (attention * clipped).sum(), attention, clipped

    return Model()


def leave_one_out(
    prediction: float, attention: np.ndarray, tiles: np.ndarray
) -> np.ndarray:
    """Exact full-minus-without-tile change for softmax attention with a linear head.

    The prediction is ``sum_i a_i t_i`` where ``t_i`` already includes the bias.
    Removing tile ``i`` renormalizes the remaining weights by ``1 - a_i``.
    """
    attention = attention.astype(np.float64)
    tiles = tiles.astype(np.float64)
    if len(attention) == 1:
        return np.zeros(1)
    without = (prediction - attention * tiles) / (1.0 - attention)
    return prediction - without


def row_normalize(x: np.ndarray) -> np.ndarray:
    mean = x.mean(axis=1, keepdims=True)
    var = x.var(axis=1, keepdims=True)
    return (x - mean) / np.sqrt(var + LN_EPS)


@dataclass(frozen=True)
class Eraser:
    """Rank-k LEACE eraser: ``x' = x - ((x - mean) @ right) @ left.T``."""

    mean: np.ndarray
    left: np.ndarray
    right: np.ndarray

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return x - ((x - self.mean) @ self.right) @ self.left.T

    @classmethod
    def fit(cls, x: np.ndarray, z: np.ndarray, shrinkage: float = 1e-3) -> Eraser:
        """Least-squares concept erasure (Belrose et al., 2023) for concepts ``z``.

        Moments are accumulated in float64 chunks so the tile sample stays float32.
        """
        z = z.astype(np.float64)
        n, chunk = len(x), 16384
        mean = np.zeros(x.shape[1])
        for start in range(0, n, chunk):
            mean += x[start : start + chunk].sum(axis=0, dtype=np.float64)
        mean /= n
        z_centered = z - z.mean(axis=0)
        cov = np.zeros((x.shape[1], x.shape[1]))
        cross = np.zeros((x.shape[1], z.shape[1]))
        for start in range(0, n, chunk):
            block = x[start : start + chunk].astype(np.float64) - mean
            cov += block.T @ block
            cross += block.T @ z_centered[start : start + chunk]
        cov /= n - 1
        cross /= n - 1
        cov += shrinkage * np.trace(cov) / len(cov) * np.eye(len(cov))
        values, vectors = np.linalg.eigh(cov)
        whiten = (vectors / np.sqrt(values)) @ vectors.T
        unwhiten = (vectors * np.sqrt(values)) @ vectors.T
        basis, singular, _ = np.linalg.svd(whiten @ cross, full_matrices=False)
        basis = basis[:, singular > singular.max() * 1e-8]
        return cls(
            mean.astype(np.float32),
            (unwhiten @ basis).astype(np.float32),
            (whiten @ basis).astype(np.float32),
        )


# --------------------------------------------------------------------------- policies


def drop_mask(policy: str, features: np.ndarray) -> np.ndarray:
    """Return True for tiles the policy removes."""
    col = {name: features[:, i] for i, name in enumerate(FEATURE_COLUMNS)}
    if policy == "full":
        return np.zeros(len(features), dtype=bool)
    if policy.startswith("edge") and policy.endswith("_outer"):
        return col["edge_outer_um"] <= float(policy[4:-6])
    if policy.startswith("edge") and policy.endswith("_any"):
        return col["edge_any_um"] <= float(policy[4:-4])
    if policy == "residual_dirty":
        return col["residual"] <= CLEAN_CUTOFF
    if policy == "tissue_partial":
        return col["tissue"] < CLEAN_CUTOFF
    if policy == "edge200_outer_or_residual_dirty":
        return drop_mask("edge200_outer", features) | drop_mask(
            "residual_dirty", features
        )
    raise ValueError(f"Unknown policy {policy}")


ABLATION_POLICIES = (
    "edge200_outer",
    "edge400_outer",
    "edge200_any",
    "residual_dirty",
    "tissue_partial",
    "edge200_outer_or_residual_dirty",
)


def random_rows(stem: str, policy: str, draw: int, n: int, k: int) -> np.ndarray:
    material = hashlib.sha256(
        f"{BOOTSTRAP_SEED}:{stem}:{policy}:{draw}".encode()
    ).digest()
    rng = np.random.default_rng(int.from_bytes(material[:16], "big"))
    return rng.choice(n, size=k, replace=False)


# --------------------------------------------------------------------------- metrics


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    positive = positive.astype(bool)
    n_pos, n_neg = positive.sum(), (~positive).sum()
    if not n_pos or not n_neg:
        return float("nan")
    ranks = pd.Series(score).rank(method="average").to_numpy()
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    error = prediction - target
    called, truth = prediction > 0, target > 0
    tp = int((called & truth).sum())
    fp = int((called & ~truth).sum())
    fn = int((~called & truth).sum())
    tn = int((~called & ~truth).sum())
    return {
        "mse": float(np.mean(error**2)),
        "mae": float(np.mean(np.abs(error))),
        "f1_at_zero": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        "sensitivity_at_zero": tp / (tp + fn) if tp + fn else float("nan"),
        "specificity_at_zero": tn / (tn + fp) if tn + fp else float("nan"),
        "sign_auroc": auroc(prediction, truth),
    }


def paired_bootstrap(
    candidate: np.ndarray, reference: np.ndarray, target: np.ndarray
) -> dict[str, list[float] | float]:
    """Slide bootstrap of candidate-minus-reference MSE, MAE and sign AUROC."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(target)
    deltas = {"mse": [], "mae": [], "sign_auroc": []}
    for _ in range(BOOTSTRAP):
        rows = rng.integers(0, n, n)
        a, b = (
            metrics(candidate[rows], target[rows]),
            metrics(reference[rows], target[rows]),
        )
        for key in deltas:
            deltas[key].append(a[key] - b[key])
    point_a, point_b = metrics(candidate, target), metrics(reference, target)
    return {f"delta_{key}": point_a[key] - point_b[key] for key in deltas} | {
        f"delta_{key}_ci95": [
            float(np.nanpercentile(values, 2.5)),
            float(np.nanpercentile(values, 97.5)),
        ]
        for key, values in deltas.items()
    }


def loo_summary(loo: np.ndarray, edge: np.ndarray) -> dict[str, float]:
    magnitude = np.abs(loo)
    total = magnitude.sum()
    k = max(1, round(0.01 * len(loo)))
    order = np.argsort(loo)
    return {
        "edge_tile_share": float(edge.mean()),
        "edge_abs_loo_share": float(magnitude[edge].sum() / total)
        if total
        else float("nan"),
        "edge_signed_loo_sum": float(loo[edge].sum()),
        "top1pct_lowering_at_edge": float(edge[order[:k]].mean()),
        "top1pct_raising_at_edge": float(edge[order[-k:]].mean()),
    }


# --------------------------------------------------------------------------- ablate


def run_ablation(config: dict, scratch: Path, workers: int) -> None:
    import torch

    torch.set_num_threads(workers)
    output = Path(config["output_root"])
    if output.exists():
        raise FileExistsError(output)
    inputs = config["inputs"]
    labels = labeled_slides(
        checked(Path(inputs["mapping"]["path"]), inputs["mapping"]["sha256"], "mapping")
    )
    checkpoint = checked(
        download(inputs["checkpoint"]["uri"], scratch / "checkpoint"),
        inputs["checkpoint"]["sha256"],
        "checkpoint",
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    callbacks = state["callbacks"]
    best = [
        v["best_model_score"]
        for k, v in callbacks.items()
        if k.startswith("ModelCheckpoint")
    ]
    model = build_model()
    model.load_state_dict(state["state_dict"], strict=True)
    model.eval()

    val_names = list_bags(inputs["embeddings"]["val"])
    scan = ScanTable.load(inputs["scores"], set(val_names) & set(labels), scratch)
    cache = scratch / "cache"
    cohort = stage_split(
        inputs,
        "val",
        labels,
        config["counts"]["val"],
        scan,
        cache,
        workers,
        keep_float32=True,
    )
    del scan
    bags = Bags(cache, cohort)

    policies = ("full", *ABLATION_POLICIES)
    predictions = {p: np.zeros(len(bags)) for p in policies}
    controls = {p: np.zeros((len(bags), RANDOM_DRAWS)) for p in ABLATION_POLICIES}
    slide_rows, tile_frames = [], []
    with torch.no_grad():
        for i in range(len(bags)):
            stem = cohort.stems[i]
            x = torch.from_numpy(np.array(bags.embeddings(i), dtype=np.float32))
            features = bags.features(i)
            prediction, attention, tiles = model(x)
            pred = float(prediction)
            predictions["full"][i] = pred
            loo = leave_one_out(pred, attention.numpy(), tiles.numpy())
            edge = drop_mask("edge200_outer", features)
            row = {
                "slide": stem,
                "target": float(cohort.target[i]),
                "tiles": len(x),
                "prediction_full": pred,
            }
            row |= loo_summary(loo, edge)
            for policy in ABLATION_POLICIES:
                drop = drop_mask(policy, features)
                k = int(drop.sum())
                row[f"dropped_{policy}"] = k
                if k == 0 or k == len(x):
                    predictions[policy][i] = pred
                    controls[policy][i] = pred
                    continue
                predictions[policy][i] = float(model(x[~drop])[0])
                for draw in range(RANDOM_DRAWS):
                    keep = np.ones(len(x), dtype=bool)
                    keep[random_rows(stem, policy, draw, len(x), k)] = False
                    controls[policy][i, draw] = float(model(x[keep])[0])
                row[f"prediction_{policy}"] = predictions[policy][i]
                row[f"random_mean_{policy}"] = float(controls[policy][i].mean())
            slide_rows.append(row)
            frame = pd.DataFrame(features, columns=FEATURE_COLUMNS)
            xy = bags.xy(i)
            frame.insert(0, "y", xy[:, 1])
            frame.insert(0, "x", xy[:, 0])
            frame.insert(0, "slide", stem)
            frame["attention"] = attention.numpy()
            frame["tile_output"] = tiles.numpy()
            frame["loo"] = loo
            tile_frames.append(frame)
            if (i + 1) % 25 == 0 or i + 1 == len(bags):
                print(f"Replayed {i + 1}/{len(bags)} validation slides", flush=True)

    target = cohort.target.astype(np.float64)
    full_mse = metrics(predictions["full"], target)["mse"]
    if best and abs(full_mse - float(best[0])) > PARITY_TOLERANCE:
        raise ValueError(
            f"Replay MSE {full_mse} differs from checkpoint best score {float(best[0])}"
        )
    summary = {
        "experiment": config["experiment"],
        "checkpoint_best_valid_mse": float(best[0]) if best else None,
        "replay_valid_mse": full_mse,
        "val_slides": len(bags),
        "val_inventory_sha256": cohort.inventory_sha256,
        "policies": {},
    }
    summary["full"] = metrics(predictions["full"], target)
    for policy in ABLATION_POLICIES:
        random_mean = controls[policy].mean(axis=1)
        summary["policies"][policy] = {
            "metrics": metrics(predictions[policy], target),
            "random_control_metrics": metrics(random_mean, target),
            "versus_full": paired_bootstrap(
                predictions[policy], predictions["full"], target
            ),
            "versus_count_matched_random": paired_bootstrap(
                predictions[policy], random_mean, target
            ),
            "mean_delta_prediction": float(
                np.mean(predictions[policy] - predictions["full"])
            ),
            "mean_abs_delta_prediction": float(
                np.mean(np.abs(predictions[policy] - predictions["full"]))
            ),
            "random_mean_abs_delta_prediction": float(
                np.mean(np.abs(random_mean - predictions["full"]))
            ),
            "mean_dropped_fraction": float(
                np.mean([r[f"dropped_{policy}"] / r["tiles"] for r in slide_rows])
            ),
        }
    slides = pd.DataFrame(slide_rows)
    summary["loo_edge200_outer"] = {
        key: float(slides[key].median())
        for key in (
            "edge_tile_share",
            "edge_abs_loo_share",
            "top1pct_lowering_at_edge",
            "top1pct_raising_at_edge",
        )
    } | {
        "mean_edge_signed_loo_sum": float(slides["edge_signed_loo_sum"].mean()),
        "slides_edge_share_above_tile_share": int(
            (slides["edge_abs_loo_share"] > slides["edge_tile_share"]).sum()
        ),
    }
    output.mkdir(parents=True)
    slides.to_csv(output / "slides.csv", index=False)
    pd.concat(tile_frames, ignore_index=True).to_parquet(
        output / "tiles.parquet", index=False
    )
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


# --------------------------------------------------------------------------- train


def fit_eraser(train: Bags, cutoff_um: float) -> Eraser:
    rows, concepts = [], []
    for i in range(len(train)):
        rng = np.random.default_rng([BOOTSTRAP_SEED, i])
        x = train.embeddings(i)
        pick = rng.choice(
            len(x), size=min(len(x), ERASER_TILES_PER_SLIDE), replace=False
        )
        pick.sort()
        features = train.features(i)[pick]
        rows.append(row_normalize(np.asarray(x[pick], dtype=np.float32)))
        concepts.append(
            np.column_stack(
                (
                    features[:, FEATURE_COLUMNS.index("edge_outer_um")] <= cutoff_um,
                    features[:, FEATURE_COLUMNS.index("residual")] <= CLEAN_CUTOFF,
                )
            )
        )
    return Eraser.fit(np.concatenate(rows), np.concatenate(concepts).astype(np.float64))


def probe_auroc(bags: Bags, transform, cutoff_um: float) -> dict[str, float]:
    """Held-out linear probe AUROC for each concept, trained on half the slides."""
    from sklearn.linear_model import LogisticRegression

    xs, zs, group = [], [], []
    for i in range(len(bags)):
        rng = np.random.default_rng([BOOTSTRAP_SEED, 7, i])
        x = bags.embeddings(i)
        pick = np.sort(
            rng.choice(len(x), size=min(len(x), PROBE_TILES_PER_SLIDE), replace=False)
        )
        features = bags.features(i)[pick]
        xs.append(transform(np.asarray(x[pick], dtype=np.float32)))
        zs.append(
            np.column_stack(
                (
                    features[:, FEATURE_COLUMNS.index("edge_outer_um")] <= cutoff_um,
                    features[:, FEATURE_COLUMNS.index("residual")] <= CLEAN_CUTOFF,
                )
            )
        )
        group.append(np.full(len(pick), i % 2))
    x, z, group = np.concatenate(xs), np.concatenate(zs), np.concatenate(group)
    result = {}
    for j, name in enumerate(("edge", "residual_dirty")):
        probe = LogisticRegression(max_iter=2000, C=1.0)
        probe.fit(x[group == 0], z[group == 0, j])
        result[name] = auroc(probe.decision_function(x[group == 1]), z[group == 1, j])
    return result


def bag_tensor(bags: Bags, i: int, arm: str, cutoff_um: float, eraser: Eraser | None):
    import torch

    x = np.asarray(bags.embeddings(i), dtype=np.float32)
    if arm == "edge_gate":
        drop = drop_mask(f"edge{int(cutoff_um)}_outer", bags.features(i))
        if drop.all():
            drop[:] = False
        x = x[~drop]
    if arm == "erased":
        x = eraser(row_normalize(x))
    return torch.from_numpy(np.ascontiguousarray(x))


def predict(
    model, bags: Bags, arm: str, cutoff_um: float, eraser: Eraser | None
) -> np.ndarray:
    import torch

    model.eval()
    with torch.no_grad():
        return np.array(
            [
                float(model(bag_tensor(bags, i, arm, cutoff_um, eraser))[0])
                for i in range(len(bags))
            ]
        )


def train_one(job: tuple) -> dict:
    """Fit one arm and seed with the original Lightning recipe; returns a record."""
    import torch

    arm, seed, threads, cache, cohorts, cutoff_um, eraser, output = job
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    train, val = (Bags(cache, cohorts[split]) for split in ("train", "val"))
    model = build_model(bounded_quantile=BOUNDED_QUANTILE if arm == "bounded" else None)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    rng = np.random.default_rng(seed)
    y_train = torch.from_numpy(cohorts["train"].target.astype(np.float32))
    best, best_state, best_epoch, wait, history = math.inf, None, -1, 0, []
    for epoch in range(100):
        started = time.perf_counter()
        model.train()
        losses = []
        for i in rng.permutation(len(train)):
            prediction = model(bag_tensor(train, i, arm, cutoff_um, eraser))[0]
            loss = (prediction - y_train[i]) ** 2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        valid = float(
            np.mean(
                (predict(model, val, arm, cutoff_um, eraser) - cohorts["val"].target)
                ** 2
            )
        )
        scheduler.step(valid)
        history.append(
            {
                "epoch": epoch,
                "train_mse": float(np.mean(losses)),
                "valid_mse": valid,
                "lr": optimizer.param_groups[0]["lr"],
                "seconds": time.perf_counter() - started,
            }
        )
        print(
            f"{arm} seed {seed} epoch {epoch}: train {history[-1]['train_mse']:.5f} valid {valid:.5f}",
            flush=True,
        )
        if valid < best:
            best, best_epoch, wait = valid, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= 10:
                break
    model.load_state_dict(best_state)
    run_dir = output / f"{arm}-seed{seed}"
    run_dir.mkdir(parents=True)
    torch.save(best_state, run_dir / "best.pt")
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

    target = cohorts["val"].target.astype(np.float64)
    own = predict(model, val, arm, cutoff_um, eraser)
    record = {
        "arm": arm,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_valid_mse": best,
        "own_bags": metrics(own, target),
    }
    # Cross-evaluate on the other bag policy and measure edge reliance on full bags.
    if arm in ("baseline", "edge_gate"):
        other = "edge_gate" if arm == "baseline" else "baseline"
        record[f"{other}_bags"] = metrics(
            predict(model, val, other, cutoff_um, eraser), target
        )
    rows = []
    model.eval()
    with torch.no_grad():
        for i in range(len(val)):
            x = bag_tensor(
                val, i, "erased" if arm == "erased" else "baseline", cutoff_um, eraser
            )
            # Per-tile outputs include the bias. For the bounded arm the clip bounds
            # are held fixed, so its LOO is a first-order approximation.
            prediction, attention, tiles = model(x)
            loo = leave_one_out(float(prediction), attention.numpy(), tiles.numpy())
            edge = drop_mask(f"edge{int(cutoff_um)}_outer", val.features(i))
            rows.append(
                {"slide": cohorts["val"].stems[i], "prediction_own": own[i]}
                | loo_summary(loo, edge)
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(run_dir / "val_slides.csv", index=False)
    record["val_predictions"] = own.tolist()
    record["loo_edge"] = {
        key: float(frame[key].median())
        for key in (
            "edge_tile_share",
            "edge_abs_loo_share",
            "top1pct_lowering_at_edge",
            "top1pct_raising_at_edge",
        )
    } | {"mean_edge_signed_loo_sum": float(frame["edge_signed_loo_sum"].mean())}
    write_json(run_dir / "record.json", record)
    return record


def run_training(config: dict, scratch: Path, workers: int) -> None:
    import multiprocessing

    output = Path(config["output_root"])
    if output.exists():
        raise FileExistsError(output)
    arms, seeds = config["arms"], config["seeds"]
    if not set(arms) <= set(ARMS) or len(set(seeds)) != len(seeds):
        raise ValueError("Unknown arm or duplicate seed")
    inputs = config["inputs"]
    labels = labeled_slides(
        checked(Path(inputs["mapping"]["path"]), inputs["mapping"]["sha256"], "mapping")
    )
    names = set(list_bags(inputs["embeddings"]["train"])) | set(
        list_bags(inputs["embeddings"]["val"])
    )
    scan = ScanTable.load(inputs["scores"], names & set(labels), scratch)
    cache = scratch / "cache"
    cohorts = {
        split: stage_split(
            inputs,
            split,
            labels,
            config["counts"][split],
            scan,
            cache,
            workers,
            keep_float32=False,
        )
        for split in ("train", "val")
    }
    del scan
    cutoff = float(config["edge_um"])
    eraser, probes = None, {}
    if "erased" in arms:
        eraser = fit_eraser(Bags(cache, cohorts["train"]), cutoff)
        val = Bags(cache, cohorts["val"])
        probes = {
            "before": probe_auroc(val, row_normalize, cutoff),
            "after": probe_auroc(val, lambda x: eraser(row_normalize(x)), cutoff),
        }
        print(f"Concept probes: {probes}", flush=True)
    output.mkdir(parents=True)
    runs = [(arm, seed) for arm in arms for seed in seeds]
    threads = max(1, workers // len(runs))
    jobs = [
        (arm, seed, threads, cache, cohorts, cutoff, eraser, output)
        for arm, seed in runs
    ]
    context = multiprocessing.get_context("spawn")
    with context.Pool(len(runs)) as pool:
        records = pool.map(train_one, jobs)
    summary = {
        "experiment": config["experiment"],
        "arms": arms,
        "seeds": seeds,
        "edge_um": cutoff,
        "inventories": {s: c.inventory_sha256 for s, c in cohorts.items()},
        "counts": {s: len(c.stems) for s, c in cohorts.items()},
        "val_slides": cohorts["val"].stems,
        "val_target": cohorts["val"].target.astype(float).tolist(),
        "concept_probes": probes,
        "runs": records,
    }
    summarize_arms(summary)
    write_json(output / "summary.json", summary)
    print(
        json.dumps(
            {
                k: v
                for k, v in summary.items()
                if k not in ("runs", "val_slides", "val_target")
            },
            indent=2,
        ),
        flush=True,
    )


def summarize_arms(summary: dict, baseline: dict | None = None) -> None:
    """Seed-mean metrics per arm and paired bootstraps against the baseline arm."""
    baseline = baseline or summary
    target = np.asarray(summary["val_target"])
    if baseline["val_slides"] != summary["val_slides"]:
        raise ValueError("Arms were evaluated on different validation slides")

    def seed_mean(source: dict, arm: str) -> np.ndarray:
        rows = [r for r in source["runs"] if r["arm"] == arm]
        return np.mean([r["val_predictions"] for r in rows], axis=0)

    reference = (
        seed_mean(baseline, "baseline")
        if any(r["arm"] == "baseline" for r in baseline["runs"])
        else None
    )
    for arm in summary["arms"]:
        rows = [r for r in summary["runs"] if r["arm"] == arm]
        prediction = seed_mean(summary, arm)
        entry = {
            "seed_mean_prediction_metrics": metrics(prediction, target),
            "mean_of_seed_metrics": {
                key: float(np.mean([r["own_bags"][key] for r in rows]))
                for key in rows[0]["own_bags"]
            },
            "edge_abs_loo_share": float(
                np.mean([r["loo_edge"]["edge_abs_loo_share"] for r in rows])
            ),
            "top1pct_lowering_at_edge": float(
                np.mean([r["loo_edge"]["top1pct_lowering_at_edge"] for r in rows])
            ),
        }
        if reference is not None and arm != "baseline":
            entry["versus_baseline_seed_mean"] = paired_bootstrap(
                prediction, reference, target
            )
        summary[f"{arm}_summary"] = entry


def run_compare(config: dict) -> None:
    """Pair finished E557/E558 arms with the E556 baseline arm."""
    baseline = json.loads(
        (Path(config["baseline_summary"])).read_text(encoding="utf-8")
    )
    result = {}
    for path in config["arm_summaries"]:
        summary = json.loads(Path(path).read_text(encoding="utf-8"))
        summarize_arms(summary, baseline)
        result[summary["experiment"]] = {
            k: v for k, v in summary.items() if k.endswith("_summary")
        }
    output = Path(config["output"])
    if output.exists():
        raise FileExistsError(output)
    write_json(output, result)
    print(json.dumps(result, indent=2), flush=True)


# --------------------------------------------------------------------------- cli


def write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("ablate", "train", "compare"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.command == "compare":
        run_compare(config)
        return
    if args.scratch is None:
        parser.error("--scratch is required for ablate and train")
    args.scratch.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    if args.command == "ablate":
        run_ablation(config, args.scratch, args.workers)
    else:
        run_training(config, args.scratch, args.workers)
    shutil.rmtree(args.scratch / "cache", ignore_errors=True)


if __name__ == "__main__":
    main()
