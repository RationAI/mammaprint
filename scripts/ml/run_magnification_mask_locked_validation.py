"""Evaluate one prespecified L1 mask on the archived validation roster."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from ml.ridge_screening import ridge_path
from preprocessing.slide_statistics import (
    _matrix,
    digest,
    file_digest,
    load_membership,
    write_json,
)
from scripts.ml.fit_magnification_mask_screen import (
    auc_draws,
    stratified_record_draws,
    validation_metrics,
    write_rows,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import (
    SCORE_COLUMNS,
    Archive,
    coordinates,
    mask_groups,
    pool_masks,
)
from scripts.ml.run_magnification_mask_gp import parse_policy


def checked_file(spec: dict) -> Path:
    path = Path(spec["path"])
    if file_digest(path) != spec["sha256"]:
        raise ValueError(f"Artifact checksum mismatch: {path.name}")
    return path


def pool_split(spec, slides, policy, width, scratch, workers):
    archive = Archive.open(spec["uri"])
    if (
        digest(archive.files) != spec["inventory_sha256"]
        or set(slides) - archive.files.keys()
    ):
        raise ValueError("Tissue inventory differs from the split lock")
    groups = mask_groups([{"id": "tissue"}, {"id": "cm5"}, policy], 0.485)

    def pool(slide):
        table = archive.table(slide, scratch, ["x", "y", "embedding", *SCORE_COLUMNS])
        xy = coordinates(table, 224, slide)
        vectors = _matrix(table["embedding"].combine_chunks(), width)
        scores = np.column_stack(
            [table[c].combine_chunks().to_numpy() for c in SCORE_COLUMNS]
        )
        if (
            not len(vectors)
            or not np.isfinite(scores).all()
            or ((scores < -1e-8) | (scores > 1 + 1e-8)).any()
        ):
            raise ValueError("Missing or invalid L1 tissue scores")
        means, counts = pool_masks(
            xy, vectors, scores, 0.485, vectors.mean(axis=0, dtype=np.float64), groups
        )
        return means[0].astype(np.float32), int(counts[0]), len(vectors)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        rows = list(executor.map(pool, slides))
    vectors, selected, total = zip(*rows, strict=True)
    return np.stack(vectors), np.asarray(selected), np.asarray(total)


def baseline_predictions(path, slides, records, target):
    expected = dict(zip(slides, zip(records, target, strict=True), strict=True))
    scores = {"L1 CM5": {}, "L2 CM5": {}}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            model = f"L{row['level']} CM5"
            if row["policy"] != "cm5" or model not in scores:
                continue
            slide = row["slide_id"]
            pred = float(row["predicted_index"])
            if (
                slide in scores[model]
                or expected.get(slide) != (row["record_num"], float(row["target"]))
                or not np.isfinite(pred)
            ):
                raise ValueError(
                    "Archived CM5 prediction does not match the locked validation roster"
                )
            scores[model][slide] = pred
    if any(values.keys() != expected.keys() for values in scores.values()):
        raise ValueError("Missing archived CM5 predictions")
    return {
        name: np.array([values[slide] for slide in slides])
        for name, values in scores.items()
    }


def run(config_path: Path, output: Path, scratch: Path, workers: int) -> None:
    config = json.loads(config_path.read_text())
    roster = load_reference_roster(config)
    spec = config["validation"]
    with checked_file(spec["winner_ranking"]).open(newline="") as stream:
        winner = next(csv.DictReader(stream))
    if winner["id"] != spec["policy"] or float(winner["alpha"]) != spec["alpha"]:
        raise ValueError("Locked policy or alpha differs from the published GP winner")
    policy = parse_policy(spec["policy"])
    if policy["gate"] != "or" or policy["radius_um"] != 0:
        raise ValueError("Expected the locked zero-radius OR policy")
    if output.exists():
        raise FileExistsError(output)
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    mapping = checked_file(
        {"path": config["mapping_path"], "sha256": config["mapping_sha256"]}
    )
    members = load_membership(mapping, labels="dev")
    if not roster or any(
        slide not in members
        or (members[slide].split, members[slide].record_num)
        != (row["split"], row["record_num"])
        for slide, row in roster.items()
    ):
        raise ValueError("Reference and canonical roster disagree")
    train, val = (
        sorted(slide for slide, row in roster.items() if row["split"] == split)
        for split in ("train", "val")
    )
    if [len(train), len(val)] != spec["counts"]:
        raise ValueError("Unexpected split counts")
    y_train = np.asarray([members[slide].target for slide in train], dtype=float)
    target = np.asarray([members[slide].target for slide in val], dtype=float)
    records = np.asarray([roster[slide]["record_num"] for slide in val])
    labels = target >= 0
    if (
        not np.isfinite(y_train).all()
        or not np.isfinite(target).all()
        or len(set(labels)) != 2
    ):
        raise ValueError("Valid train and validation labels are required")
    baseline = baseline_predictions(
        checked_file(spec["baseline_predictions"]), val, records, target
    )
    print(
        f"Pooling the frozen L1 OR policy for {len(train)} train and {len(val)} validation slides",
        flush=True,
    )
    x_train, _, _ = pool_split(
        spec["tissue"]["train"],
        train,
        policy,
        config["embedding_width"],
        scratch,
        workers,
    )
    x_val, counts, total = pool_split(
        spec["tissue"]["val"], val, policy, config["embedding_width"], scratch, workers
    )
    with threadpool_limits(limits=workers, user_api="blas"):
        weights, intercept = ridge_path(
            x_train.astype(float), y_train, (spec["alpha"],)
        )
    challenger = x_val @ weights[:, 0] + intercept[0]
    predictions = {"L1 OR": challenger, **baseline}
    metrics = {
        name: validation_metrics(target, pred) for name, pred in predictions.items()
    }
    draws = stratified_record_draws(
        labels, records, spec["bootstrap_replicates"], spec["seed"]
    )
    challenger_auc = auc_draws(labels, challenger, draws)
    paired = {}
    for model, original in baseline.items():
        a = (challenger >= 0) == labels
        b = (original >= 0) == labels
        paired[model] = {
            "delta_auroc": metrics["L1 OR"]["val_auroc"] - metrics[model]["val_auroc"],
            "delta_auroc_95pct": np.quantile(
                challenger_auc - auc_draws(labels, original, draws), [0.025, 0.975]
            ).tolist(),
            "delta_index_mae": metrics["L1 OR"]["val_index_mae"]
            - metrics[model]["val_index_mae"],
            "delta_balanced_accuracy": metrics["L1 OR"]["val_balanced_accuracy"]
            - metrics[model]["val_balanced_accuracy"],
            "corrected": int(np.count_nonzero(a & ~b)),
            "introduced": int(np.count_nonzero(~a & b)),
        }
    with TemporaryDirectory(prefix=".locked-validation-", dir=output.parent) as temp:
        directory = Path(temp) / "result"
        directory.mkdir(mode=0o700)
        write_rows(
            directory / "validation_predictions.csv",
            [
                {
                    "slide_id": slide,
                    "record_num": record,
                    "target": value,
                    "selected_tiles": int(n),
                    "total_tiles": int(t),
                    **{name: float(pred[i]) for name, pred in predictions.items()},
                }
                for i, (slide, record, value, n, t) in enumerate(
                    zip(val, records, target, counts, total, strict=True)
                )
            ],
        )
        np.savez(
            directory / "ridge_head.npz", weights=weights[:, 0], intercept=intercept[0]
        )
        write_json(
            directory / "metrics.json",
            {
                "policy": spec["policy"],
                "alpha": spec["alpha"],
                "training_slides": len(train),
                "validation_slides": len(val),
                "validation_records": len(set(records)),
                "metrics": metrics,
                "paired": paired,
                "fallback_slides": int(np.sum(counts == 0)),
                "median_retention": float(np.median(counts / total)),
            },
        )
        write_json(
            directory / "manifest.json",
            {
                "config_sha256": file_digest(config_path),
                "artifacts": {
                    path.name: file_digest(path) for path in sorted(directory.iterdir())
                },
            },
        )
        directory.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "output", "scratch"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.config, args.output, args.scratch, args.workers)


if __name__ == "__main__":
    main()
