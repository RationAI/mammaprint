"""Evaluate frozen Skrede field probabilities inside reviewed TCGA polygons."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.run_skrede_tumour_field_pilot import (
    CLASSES,
    CONTEXTS,
    FOOTPRINT,
    MODEL_SHA256,
    SOURCE_REVISION,
    load_model,
    max_rss_mib,
    predict,
    read_context,
)


def reviewed_metrics(
    labels: np.ndarray, probabilities: np.ndarray, called: np.ndarray
) -> dict:
    malignant = labels == 2
    nonmalignant = labels == 1
    n_malignant = int(malignant.sum())
    n_nonmalignant = int(nonmalignant.sum())
    true_positive = int((called & malignant).sum())
    false_positive = int((called & nonmalignant).sum())
    sensitivity = true_positive / n_malignant if n_malignant else None
    specificity = 1 - false_positive / n_nonmalignant if n_nonmalignant else None
    dice_denominator = n_malignant + true_positive + false_positive
    both = n_malignant > 0 and n_nonmalignant > 0
    return {
        "labelled_pixels": len(labels),
        "malignant_pixels": n_malignant,
        "nonmalignant_pixels": n_nonmalignant,
        "auroc": float(roc_auc_score(malignant, probabilities)) if both else None,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": (sensitivity + specificity) / 2 if both else None,
        "dice_reviewed_only": 2 * true_positive / dice_denominator
        if dice_denominator
        else None,
        "malignant_mean_probability": float(
            probabilities[malignant].mean(dtype=np.float64)
        )
        if n_malignant
        else None,
        "nonmalignant_mean_probability": float(
            probabilities[nonmalignant].mean(dtype=np.float64)
        )
        if n_nonmalignant
        else None,
    }


def read_labels(folder: Path, field: dict) -> np.ndarray:
    spec = field["labels"]
    path = folder / spec["path"]
    if path.resolve().parent != folder.resolve() or file_digest(path) != spec["sha256"]:
        raise ValueError(f"Sparse label checksum or path changed for {field['alias']}")
    with Image.open(path) as image:
        if image.mode != "L" or image.size != (FOOTPRINT, FOOTPRINT):
            raise ValueError(
                "Expected an 8-bit sparse label mask on the exact footprint"
            )
        labels = np.asarray(image)
    if not set(np.unique(labels)) <= {0, 1, 2} or not labels.any():
        raise ValueError(
            "Sparse label image must have reviewed primary reference pixels"
        )
    return labels


def evaluate_field(model, normalize, folder: Path, field: dict):
    alias = field["alias"]
    contexts = [
        read_context(folder, alias, field["size"][str(size)], size) for size in CONTEXTS
    ]
    start = (CONTEXTS[1] - CONTEXTS[0]) // 2
    region = slice(start, start + CONTEXTS[0])
    if not np.array_equal(contexts[0][0], contexts[1][0][region, region]):
        raise ValueError(
            f"The paired contexts disagree on shared H&E pixels for {alias}"
        )
    labels = read_labels(folder, field)
    maps, rows = [], []
    valid = labels > 0
    for size, (image, roi) in zip(CONTEXTS, contexts, strict=True):
        probabilities, seconds = predict(model, normalize, image, roi)
        tumour = probabilities[2]
        called = probabilities.argmax(axis=0) == 2
        maps.append(probabilities)
        rows.append(
            {
                "case_alias": field["case_alias"],
                "alias": alias,
                "context_pixels": size,
                "forward_seconds": seconds,
                "mean_tumour_probability_all_footprint": float(
                    tumour.mean(dtype=np.float64)
                ),
                **reviewed_metrics(labels[valid], tumour[valid], called[valid]),
            }
        )
    flip = (maps[0].argmax(axis=0) == 2) != (maps[1].argmax(axis=0) == 2)
    paired = {
        "case_alias": field["case_alias"],
        "alias": alias,
        "labelled_pixels": int(valid.sum()),
        "mean_absolute_probability_change_reviewed": float(
            np.abs(maps[1][2] - maps[0][2])[valid].mean(dtype=np.float64)
        ),
        "changed_tumour_argmax_reviewed": int((flip & valid).sum()),
    }
    return labels, np.stack(maps), rows, paired


def by_case(fields, labels, probabilities):
    groups = defaultdict(list)
    for i, field in enumerate(fields):
        groups[field["case_alias"]].append(i)
    rows = []
    for size_index, size in enumerate(CONTEXTS):
        for case_alias, members in (
            *sorted(groups.items()),
            ("all_selected_fields", list(range(len(fields)))),
        ):
            reference = labels[members]
            reviewed = reference > 0
            modeled = probabilities[members, size_index]
            rows.append(
                {
                    "case_alias": case_alias,
                    "context_pixels": size,
                    "fields": len(members),
                    **reviewed_metrics(
                        reference[reviewed],
                        modeled[:, 2][reviewed],
                        (modeled.argmax(axis=1) == 2)[reviewed],
                    ),
                }
            )
    return rows


def write_rows(path: Path, rows: list[dict]):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(
    author: Path,
    checkpoint: Path,
    fields: Path,
    expectation: str,
    output: Path,
    threads: int,
):
    start = perf_counter()
    if output.exists():
        raise FileExistsError(output)
    manifest_path = fields / "manifest.json"
    if file_digest(manifest_path) != expectation:
        raise ValueError("The external field geometry changed after the sampling lock")
    spec = json.loads(manifest_path.read_bytes())
    entries = spec["fields"]
    aliases = [field["alias"] for field in entries]
    if (
        not aliases
        or len(set(aliases)) != len(aliases)
        or any(Path(alias).name != alias or not alias for alias in aliases)
    ):
        raise ValueError("Expected unique, paired external field aliases")

    torch.set_num_threads(threads)
    model, normalize, receipt = load_model(author, checkpoint)
    labels, maps, results, changes = [], [], [], []
    for entry in entries:
        sparse, probabilities, rows, paired = evaluate_field(
            model, normalize, fields, entry
        )
        labels.append(sparse)
        maps.append(probabilities)
        results.extend(rows)
        changes.append(paired)
        print(f"Scored reviewed footprint {entry['alias']} at both sizes", flush=True)
    labels = np.stack(labels)
    maps = np.stack(maps)
    cases = by_case(entries, labels, maps)

    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".tcga-mask-reference-", dir=output.parent) as temp:
        result = Path(temp) / "result"
        result.mkdir(mode=0o700)
        write_rows(result / "per-field.csv", results)
        write_rows(result / "per-slide.csv", cases)
        write_rows(result / "paired-context.csv", changes)
        np.savez_compressed(
            result / "reviewed-footprints.npz",
            aliases=aliases,
            context_pixels=CONTEXTS,
            classes=CLASSES,
            labels=labels,
            probabilities=maps,
        )
        write_json(
            result / "manifest.json",
            receipt
            | {
                "checkpoint_sha256": MODEL_SHA256,
                "author_source_revision": SOURCE_REVISION,
                "field_manifest_sha256": expectation,
                "worker_sha256": file_digest(Path(__file__)),
                "label_codes": {"unannotated": 0, "nonmalignant": 1, "malignant": 2},
                "footprint_pixels": FOOTPRINT,
                "fields": len(aliases),
                "slides_scored": len({field["case_alias"] for field in entries}),
                "context_pixel_sizes": CONTEXTS,
                "primary_context_pixels": 1344,
                "torch_threads": threads,
                "device": "cpu",
                "precision": "float32",
                "peak_rss_mib": max_rss_mib(),
                "elapsed_seconds": perf_counter() - start,
                "artifacts": {p.name: file_digest(p) for p in result.iterdir()},
            },
        )
        result.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("author", "checkpoint", "fields", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--fields-sha256", required=True)
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    os.umask(0o077)
    run(
        args.author,
        args.checkpoint,
        args.fields,
        args.fields_sha256,
        args.output,
        args.threads,
    )


if __name__ == "__main__":
    main()
