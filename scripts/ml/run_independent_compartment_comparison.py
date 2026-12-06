"""Score the frozen TIL and L2/L4 models before opening independent outcomes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import _matrix, digest, file_digest, write_json
from scripts.ml.compartment_summary_inference import (
    RAW,
    TIL_CHALLENGER,
    bag_features,
    score_features,
)
from scripts.ml.fit_magnification_mask_screen import write_rows
from scripts.ml.independent_compartment_metrics import (
    L4,
    PRIMARY,
    TIL_INCREMENT,
    evaluate_scores,
)
from scripts.ml.pool_magnification_masks import Archive, coordinates
from scripts.ml.run_magnification_mask_independent import exclude_used, load_cohort
from scripts.ml.run_magnification_mask_locked_validation import checked_file


WIDTH = 2560
STRIDE = 112
IDENTITY = ("slide_id", "record_num", "patient_id")
L2_MODELS = (*PRIMARY, TIL_INCREMENT[0])
MODELS = (*L2_MODELS, *L4)
L2_ARMS = (RAW, TIL_CHALLENGER, "calibrated_mean")
HEAD_DIGESTS = {
    "compartment": "c3e8e7f354cf214beb4368d847a363df29e66f8d4849231355fc7232efc57e32",
    "l4_comparator": "e8226addfc9091fe0b5fd42380c700546158c9b7b3099a2bb085eb8466781db3",
}
L4_SHAPES = {
    "base_weights": (2, WIDTH),
    "base_intercepts": (2,),
    "calibrated_l2_weight": (1,),
    "calibrated_l2_intercept": (1,),
    "l2_l4_weights": (2,),
    "l2_l4_intercept": (1,),
}
CONFIG_FIELDS = {
    "score": {"phase", "cohort", "previously_used_roster", "archives", "heads"},
    "evaluate": {
        "phase",
        "cohort",
        "scoring_output",
        "outcomes",
        "bootstrap_replicates",
        "seed",
    },
}


def open_archive(spec: dict) -> Archive:
    archive = Archive.open(spec["uri"])
    if digest(archive.files) != spec["inventory_sha256"]:
        raise ValueError("CM5 archive inventory checksum mismatch")
    return archive


def load_head(spec: dict, name: str) -> dict[str, np.ndarray]:
    if spec["sha256"] != HEAD_DIGESTS[name]:
        raise ValueError(f"Expected the frozen {name} parameter bundle")
    with np.load(checked_file(spec), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def score_l4(parameters, l2, l4):
    weights = parameters["base_weights"]
    intercepts = parameters["base_intercepts"]
    numeric = np.column_stack((l2 @ weights[0], l4 @ weights[1])) + intercepts
    baseline = (
        numeric[:, 0] * parameters["calibrated_l2_weight"][0]
        + parameters["calibrated_l2_intercept"][0]
    )
    fusion = numeric @ parameters["l2_l4_weights"] + parameters["l2_l4_intercept"][0]
    return np.column_stack((baseline, fusion))


def score(config: dict, roster: list[dict], scratch: Path) -> tuple[list[dict], dict]:
    exclude_used(roster, config["previously_used_roster"])
    slides = [row["slide_id"] for row in roster]
    archives, heads = config["archives"], config["heads"]
    with_l4 = "l4_cm5" in archives
    expected_archives = {"l2_cm5", "l4_cm5"} if with_l4 else {"l2_cm5"}
    expected_heads = {"compartment", "l4_comparator"} if with_l4 else {"compartment"}
    if archives.keys() != expected_archives or heads.keys() != expected_heads:
        raise ValueError("Expected the L2 inputs and, optionally, both L4 inputs")
    l2_archive = open_archive(archives["l2_cm5"])
    if l2_archive.files.keys() != set(slides):
        raise ValueError("L2 CM5 inventory must match the complete roster")
    compartment = load_head(heads["compartment"], "compartment")
    if (
        compartment["stage_one_weight"].shape != (WIDTH,)
        or int(compartment["tile_stride_l2"]) != STRIDE
    ):
        raise ValueError("Compartment head does not match the archived L2 grid")

    def read_bag(archive, slide):
        table = archive.table(slide, scratch, ["x", "y", "embedding"])
        if not len(table):
            raise ValueError("A listed CM5 slide has an empty bag")
        vectors = _matrix(table["embedding"].combine_chunks(), WIDTH)
        return vectors, coordinates(table, STRIDE, slide)

    def pool_l2(slide):
        vectors, xy = read_bag(l2_archive, slide)
        return bag_features(compartment, vectors, xy)

    with (
        threadpool_limits(limits=1, user_api="blas"),
        ThreadPoolExecutor(max_workers=4) as executor,
    ):
        means, summaries = zip(*executor.map(pool_l2, slides), strict=True)
        l2 = np.stack(means)
        summary = {
            name: np.concatenate([row[name] for row in summaries])
            for name in summaries[0]
        }
        outputs = score_features(compartment, l2, summary, L2_ARMS)
        l2_scores = np.column_stack([outputs[arm] for arm in L2_ARMS])
        paired = {}
        if with_l4:
            l4_archive = open_archive(archives["l4_cm5"])
            if not l4_archive.files.keys() <= set(slides):
                raise ValueError("L4 CM5 inventory includes slides outside the roster")
            l4_head = load_head(heads["l4_comparator"], "l4_comparator")
            if l4_head.keys() != L4_SHAPES.keys() or any(
                value.shape != L4_SHAPES[name]
                or value.dtype != np.float64
                or not np.isfinite(value).all()
                for name, value in l4_head.items()
            ):
                raise ValueError("Invalid L4 comparator parameters")

            def pool_l4(slide):
                vectors, _ = read_bag(l4_archive, slide)
                return vectors.mean(axis=0, dtype=np.float64).astype(np.float32)

            indices = [i for i, slide in enumerate(slides) if slide in l4_archive.files]
            if indices:
                l4 = np.stack(list(executor.map(pool_l4, (slides[i] for i in indices))))
                scores = score_l4(l4_head, l2[indices], l4)
                if not np.isfinite(scores).all():
                    raise ValueError("Nonfinite frozen L4 scores")
                paired = dict(zip(indices, scores.tolist(), strict=True))

    if not np.isfinite(l2_scores).all():
        raise ValueError("Nonfinite frozen L2 scores")
    rows = [
        row | dict(zip(MODELS, [*l2_scores[i], *paired.get(i, ("", ""))], strict=True))
        for i, row in enumerate(roster)
    ]
    return rows, {
        "l2_slides": len(rows),
        "l4_requested": with_l4,
        "l4_paired_slides": len(paired),
    }


def read_rows(path: Path, header: tuple[str, ...]) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(header):
            raise ValueError("Unexpected CSV columns")
        rows = list(reader)
    if any(row.keys() != set(header) or None in row.values() for row in rows):
        raise ValueError("Unexpected CSV values")
    return rows


def cohort_lock(spec: dict) -> dict:
    return {
        "cohort_id": spec["id"],
        "roster_sha256": spec["roster"]["sha256"],
        "provenance_sha256": spec["provenance"]["sha256"],
    }


def evaluate(config: dict, roster: list[dict]) -> dict:
    scoring = config["scoring_output"]
    path = checked_file(scoring["manifest"])
    manifest = json.loads(path.read_text())
    expected = cohort_lock(config["cohort"]) | {
        "phase": "score",
        "config_sha256": scoring["config_sha256"],
    }
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("Prediction manifest does not match the frozen comparison")
    rows = read_rows(
        checked_file(
            {
                "path": path.parent / "predictions.csv",
                "sha256": manifest["artifacts"]["predictions.csv"],
            }
        ),
        IDENTITY + MODELS,
    )
    if [{k: row[k] for k in IDENTITY} for row in rows] != roster:
        raise ValueError("Predictions do not match the locked cohort")
    predictions = {
        name: np.array([float(row[name]) for row in rows]) for name in L2_MODELS
    }
    pairs = [bool(row["l4_baseline"]) and bool(row["l4_fusion"]) for row in rows]
    coverage = manifest["coverage"]
    if (
        not np.isfinite(np.stack(list(predictions.values()))).all()
        or coverage["l2_slides"] != len(rows)
        or coverage["l4_paired_slides"] != sum(pairs)
        or any(bool(row["l4_baseline"]) != bool(row["l4_fusion"]) for row in rows)
        or (not coverage["l4_requested"] and any(pairs))
    ):
        raise ValueError(
            "Prediction values or coverage differ from the frozen comparison"
        )
    if coverage["l4_requested"]:
        for name in L4:
            values = np.array(
                [
                    float(row[name]) if paired else np.nan
                    for row, paired in zip(rows, pairs, strict=True)
                ]
            )
            if not np.isfinite(values[pairs]).all():
                raise ValueError("Nonfinite paired L4 predictions")
            predictions[name] = values
    outcomes = read_rows(
        checked_file(config["outcomes"]), ("slide_id", "mammaprint_index")
    )
    target_by_slide = {
        row["slide_id"]: float(row["mammaprint_index"]) for row in outcomes
    }
    if len(target_by_slide) != len(outcomes) or target_by_slide.keys() != {
        row["slide_id"] for row in roster
    }:
        raise ValueError("Outcomes must match the complete frozen roster exactly")
    return evaluate_scores(
        np.array([target_by_slide[row["slide_id"]] for row in roster]),
        np.array([row["patient_id"] for row in roster]),
        predictions,
        config["bootstrap_replicates"],
        config["seed"],
    )


def run(config_path: Path, phase: str, scratch: Path, output: Path) -> None:
    contents = config_path.read_bytes()
    config = json.loads(contents)
    if config.keys() != CONFIG_FIELDS[phase] or config["phase"] != phase:
        raise ValueError("Unexpected config fields or phase")
    if output.exists():
        raise FileExistsError(output)
    roster = load_cohort(config["cohort"])
    manifest = cohort_lock(config["cohort"]) | {
        "phase": phase,
        "config_sha256": hashlib.sha256(contents).hexdigest(),
    }
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".compartment-cohort-", dir=output.parent) as temp:
        result = Path(temp) / phase
        result.mkdir(mode=0o700)
        if phase == "score":
            scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
            rows, coverage = score(config, roster, scratch)
            write_rows(result / "predictions.csv", rows)
            manifest["coverage"] = coverage
        else:
            write_json(result / "metrics.json", evaluate(config, roster))
        manifest["artifacts"] = {p.name: file_digest(p) for p in result.iterdir()}
        write_json(result / "manifest.json", manifest)
        result.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=tuple(CONFIG_FIELDS))
    for name in ("config", "scratch", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.config, args.phase, args.scratch, args.output)


if __name__ == "__main__":
    main()
