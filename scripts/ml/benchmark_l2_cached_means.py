"""Compare the L2 mean-linear training loop on tile bags and cached slide means."""

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn


EXPERIMENT = "E517"
FEATURES = 2560
COUNTS = {"train": 96, "val": 32}
SEEDS = (0, 1)
SELECTION_SEED = b"E517-cached-mean-pilot-v1\0"
MAX_INPUT_BYTES = 28 * 2**30
ATOL = 1e-6
SOURCES = {
    "train": ("b88229631c214c8e8d1161ce5f2ef23b", "l2_cancer_mask_5_embed_train"),
    "val": ("d47d498ad0524ad2b14a140779a66e4f", "l2_cancer_mask_5_embed_val"),
}
TRACKING = "http://mlflow-s3.rationai-mlflow"
CHUNK = 4 * 2**20


def verify_pin(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Frozen input checksum differs")


def select_train_val(roster, mapping):
    """Choose cases by hash of ID within the frozen development splits."""
    pools = {split: set() for split in COUNTS}
    seen = set()
    with roster.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            slide, split = row["slide_id"], row["split"]
            if split not in pools:
                continue
            if not slide or Path(slide).name != slide or slide in seen:
                raise ValueError("Invalid or duplicate development slide ID")
            seen.add(slide)
            pools[split].add(slide)
    if {split: len(slides) for split, slides in pools.items()} != {
        "train": 1428,
        "val": 304,
    }:
        raise ValueError("Unexpected frozen development roster counts")
    selected = {
        split: sorted(
            slides,
            key=lambda slide: (
                hashlib.sha256(SELECTION_SEED + slide.encode()).digest(),
                slide,
            ),
        )[: COUNTS[split]]
        for split, slides in pools.items()
    }
    splits = {slide: split for split, slides in selected.items() for slide in slides}
    labels = {}
    with mapping.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            slide = Path(row["path"]).stem
            if slide not in splits:
                continue
            if row["split"] != splits[slide] or slide in labels:
                raise ValueError("Selected mapping rows differ from the frozen split")
            value = float(row["mammaprint_index"])
            if not math.isfinite(value):
                raise ValueError("Selected label is not finite")
            labels[slide] = value
    if labels.keys() != splits.keys():
        raise ValueError("Selected labels are incomplete")
    return selected, labels


def remote_bag(split, slide):
    run, folder = SOURCES[split]
    return (
        f"{TRACKING}/api/2.0/mlflow-artifacts/artifacts/3/"
        f"{run}/artifacts/{folder}/{quote(slide + '.parquet', safe='')}"
    )


def source_size(source):
    if isinstance(source, Path):
        size = source.stat().st_size
    else:
        request = Request(
            source, headers={"Accept-Encoding": "identity"}, method="HEAD"
        )
        with urlopen(request, timeout=60) as response:
            size = int(response.headers["Content-Length"])
    if not 0 < size <= MAX_INPUT_BYTES:
        raise ValueError("Invalid embedding object size")
    return size


def stage_bag(source, destination, size):
    digest = hashlib.sha256()
    written = 0
    with (
        (
            source.open("rb")
            if isinstance(source, Path)
            else urlopen(source, timeout=120)
        ) as stream,
        destination.open("xb") as target,
    ):
        while chunk := stream.read(CHUNK):
            written += len(chunk)
            if written > size:
                raise ValueError("Embedding object exceeds its advertised size")
            digest.update(chunk)
            target.write(chunk)
    if written != size:
        raise ValueError("Embedding object byte length changed")
    return digest.hexdigest()


def stage_inputs(selected, augmented, scratch):
    paths = {}
    inputs = []
    for split, slides in selected.items():
        for ordinal, slide in enumerate(slides):
            sources = [("clean", remote_bag(split, slide))]
            if split == "train":
                sources.append(("augmented", augmented / f"{slide}.parquet"))
            for view, source in sources:
                key = (slide, view)
                paths[key] = scratch / f"{split}-{ordinal}-{view}.parquet"
                inputs.append((source, paths[key]))
    with ThreadPoolExecutor(max_workers=4) as executor:
        sizes = list(executor.map(source_size, (source for source, _ in inputs)))
        if sum(sizes) > MAX_INPUT_BYTES or sum(sizes) > shutil.disk_usage(scratch).free:
            raise ValueError("Selected inputs exceed the pod scratch budget")
        hashes = list(
            executor.map(
                stage_bag,
                (source for source, _ in inputs),
                (path for _, path in inputs),
                sizes,
            )
        )
    return paths, sum(sizes), hashlib.sha256("".join(hashes).encode()).hexdigest()


def read_bag_mean(path, width=FEATURES):
    # Match the production SingleScaleDataset read/stack and MeanPool reduction.
    frame = pd.read_parquet(path, columns=["embedding"])
    if frame.empty:
        raise ValueError("The benchmark requires nonempty tile bags")
    matrix = np.stack(frame["embedding"].tolist(), dtype=np.float32)
    if matrix.shape != (len(frame), width):
        raise ValueError("Tile vector dimensions differ from the configured model")
    return torch.from_numpy(matrix).mean(dim=0)


def verify_view_coordinates(selected, paths):
    schema = pa.schema([("x", pa.int64()), ("y", pa.int64())])
    for slide in selected["train"]:
        clean = pq.read_table(paths[slide, "clean"], columns=["x", "y"]).cast(schema)
        augmented = pq.read_table(paths[slide, "augmented"], columns=["x", "y"]).cast(
            schema
        )
        if not clean.num_rows or any(c.null_count for c in clean):
            raise ValueError("The clean bag needs nonempty, non-null coordinates")
        if not clean.equals(augmented):
            raise ValueError("Clean and augmented ordered coordinates differ")


def prepare_schedule(slides, seed, mixed):
    order = torch.randperm(
        len(slides), generator=torch.Generator().manual_seed(seed)
    ).tolist()
    views = np.random.default_rng(np.random.SeedSequence([seed]).spawn(1)[0])
    return tuple(
        (slides[i], "augmented" if mixed and views.random() < 0.5 else "clean")
        for i in order
    )


def timed_epoch(load, train, val, labels, seed, width=FEATURES):
    torch.manual_seed(seed)
    dropout = nn.Dropout(p=0.5)
    head = nn.Linear(width, 1)
    nn.init.xavier_uniform_(head.weight)
    nn.init.zeros_(head.bias)
    optimizer = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-3)
    loss = nn.MSELoss()
    outputs = []
    data_seconds = 0.0
    train_started = time.perf_counter()
    for key in train:
        read_started = time.perf_counter()
        mean = load(key)
        data_seconds += time.perf_counter() - read_started
        prediction = head(dropout(mean))
        value = loss(prediction, labels[key[0]])
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        optimizer.step()
        outputs.append((prediction.item(), value.item()))
    train_seconds = time.perf_counter() - train_started
    dropout.eval()
    val_started = time.perf_counter()
    with torch.inference_mode():
        for key in val:
            read_started = time.perf_counter()
            mean = load(key)
            data_seconds += time.perf_counter() - read_started
            prediction = head(dropout(mean))
            outputs.append((prediction.item(), loss(prediction, labels[key[0]]).item()))
    val_seconds = time.perf_counter() - val_started
    return np.asarray(outputs), {
        "train_seconds": train_seconds,
        "validation_seconds": val_seconds,
        "data_seconds": data_seconds,
        "total_seconds": train_seconds + val_seconds,
    }


def compare(selected, labels, raw, cache):
    val = tuple((slide, "clean") for slide in selected["val"])
    targets = {
        slide: torch.tensor([value], dtype=torch.float32)
        for slide, value in labels.items()
    }
    loaders = {"full_bag": raw, "cached_mean": cache.__getitem__}
    report = {}
    for mixed, arm in ((False, "clean"), (True, "clean_or_augmented")):
        measures = []
        for index, seed in enumerate(SEEDS):
            schedule = prepare_schedule(selected["train"], seed, mixed)
            order = tuple(loaders) if index == 0 else tuple(reversed(loaders))
            trials = {
                name: timed_epoch(loaders[name], schedule, val, targets, seed)
                for name in order
            }
            reference, reference_time = trials["full_bag"]
            candidate, candidate_time = trials["cached_mean"]
            difference = np.max(np.abs(reference - candidate), axis=0)
            if not np.isfinite(difference).all() or np.any(difference > ATOL):
                raise ValueError("Prediction or per-step loss failed numerical parity")
            measures.append(
                {
                    "seed": seed,
                    "timing_order": list(order),
                    "augmented_steps": sum(view == "augmented" for _, view in schedule),
                    "max_prediction_abs_delta": float(difference[0]),
                    "max_loss_abs_delta": float(difference[1]),
                    "full_bag": reference_time,
                    "cached_mean": candidate_time,
                }
            )
            print(
                f"{EXPERIMENT} completed paired timing arm={arm} seed={seed}",
                flush=True,
            )
        report[arm] = measures
    return report


def run(config, scratch):
    os.umask(0o077)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    roster, mapping = (Path(config[name]["path"]) for name in ("roster", "mapping"))
    for name, path in (("roster", roster), ("mapping", mapping)):
        verify_pin(path, config[name]["sha256"])
    selected, labels = select_train_val(roster, mapping)
    staging_started = time.perf_counter()
    paths, staged_bytes, staged_digest = stage_inputs(
        selected, Path(config["augmented"]), scratch
    )
    verify_view_coordinates(selected, paths)
    staging_seconds = time.perf_counter() - staging_started
    print(f"{EXPERIMENT} staged {len(paths)} verified bags", flush=True)
    cache_started = time.perf_counter()
    cache = {key: read_bag_mean(path) for key, path in paths.items()}
    cache_seconds = time.perf_counter() - cache_started

    def raw(key):
        return read_bag_mean(paths[key])

    timings = compare(selected, labels, raw, cache)
    report = {
        "experiment": EXPERIMENT,
        "scope": "paired_cpu_train_and_archived_validation_loop_pilot",
        "test_inputs": [],
        "slides": {split: len(rows) for split, rows in selected.items()},
        "staged_bags": len(paths),
        "staged_bytes": staged_bytes,
        "ordered_bag_hashes_sha256": staged_digest,
        "staging_and_coordinate_verification_seconds": staging_seconds,
        "shared_cache_build_seconds": cache_seconds,
        "shared_cache_bytes": sum(t.numel() * t.element_size() for t in cache.values()),
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "parity_max_abs_tolerance": ATOL,
        "epochs_per_fit": 1,
        "timings": timings,
    }
    payload = json.dumps(report, sort_keys=True, allow_nan=False)
    (scratch / "aggregate.json").write_text(payload + "\n", encoding="utf-8")
    print(payload, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(json.loads(args.config.read_bytes()), args.scratch)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        HTTPException,
        pa.ArrowException,
    ) as error:
        # Exception messages from dataset and transport readers can contain slide IDs.
        parser.exit(1, f"{EXPERIMENT} benchmark failed ({type(error).__name__})\n")


if __name__ == "__main__":
    main()
