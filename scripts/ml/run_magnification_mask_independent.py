"""Score a new roster with frozen heads, then evaluate its locked predictions."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from preprocessing.slide_statistics import _matrix, digest, file_digest, write_json
from scripts.ml.fit_magnification_mask_screen import (
    auc_draws,
    stratified_record_draws,
    validation_metrics,
    write_rows,
)
from scripts.ml.pool_magnification_masks import Archive, coordinates
from scripts.ml.run_magnification_mask_gp import parse_policy
from scripts.ml.run_magnification_mask_locked_validation import checked_file, pool_split


MODELS = ("l2_cm5", "l1_or", "cm5_equal_average")
OR_POLICY = "or_e0.75_c0.86_r0.00um"


def load_cohort(spec: dict) -> list[dict]:
    roster = checked_file(spec["roster"])
    provenance = json.loads(checked_file(spec["provenance"]).read_text())
    if (
        provenance.get("cohort_id") != spec["id"]
        or provenance.get("roster_sha256") != spec["roster"]["sha256"]
        or provenance.get("untouched") is not True
        or provenance.get("patient_disjoint") is not True
        or not provenance.get("dataset_owner")
    ):
        raise ValueError(
            "Cohort provenance does not confirm untouched, patient-disjoint use"
        )
    with roster.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["slide_id", "record_num", "patient_id"]:
            raise ValueError(
                "Expected the locked roster columns and no outcome columns"
            )
        rows = list(reader)
    if (
        not rows
        or len(rows) != spec["slides"]
        or len({row["slide_id"] for row in rows}) != len(rows)
    ):
        raise ValueError("Empty, incomplete, or duplicate cohort roster")
    patients = {}
    for row in rows:
        if (
            not all(
                isinstance(value, str) and value and value == value.strip()
                for value in row.values()
            )
            or Path(row["slide_id"]).name != row["slide_id"]
            or patients.setdefault(row["record_num"], row["patient_id"])
            != row["patient_id"]
        ):
            raise ValueError("Invalid slide, record, or patient identifier")
    return sorted(rows, key=lambda row: row["slide_id"])


def exclude_used(cohort, known) -> None:
    new_slides = {row["slide_id"] for row in cohort}
    new_records = {row["record_num"] for row in cohort}
    with checked_file(known).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if (
                Path(row["path"]).stem in new_slides
                or row["record_num"].strip() in new_records
            ):
                raise ValueError(
                    "Cohort overlaps the original project record or slide roster"
                )


def heads(spec: dict, width: int):
    with np.load(checked_file(spec["cm5"]), allow_pickle=False) as data:
        ids = data["model_ids"].astype(str).tolist()
        models = {
            f"l{level}_cm5": (
                data["weights"][ids.index(f"l{level}/cm5")],
                float(data["intercepts"][ids.index(f"l{level}/cm5")]),
            )
            for level in (1, 2)
        }
    with np.load(checked_file(spec["l1_or"]), allow_pickle=False) as data:
        models["l1_or"] = (data["weights"], float(data["intercept"]))
    if any(
        w.shape != (width,) or not np.isfinite(w).all() or not np.isfinite(b)
        for w, b in models.values()
    ):
        raise ValueError("Frozen head dimensions or coefficients are invalid")
    return models


def cm5_features(spec, slides, width, scratch, workers, stride):
    archive = Archive.open(spec["uri"])
    if digest(archive.files) != spec["inventory_sha256"] or set(archive.files) != set(
        slides
    ):
        raise ValueError("CM5 embedding inventory does not equal the locked cohort")

    def pool(slide):
        table = archive.table(slide, scratch, ["x", "y", "embedding"])
        if not len(table):
            raise ValueError("A cohort slide has an empty CM5 bag")
        coordinates(table, stride, slide)
        vectors = _matrix(table["embedding"].combine_chunks(), width)
        return vectors.mean(axis=0, dtype=np.float64).astype(np.float32)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        return np.stack(list(executor.map(pool, slides)))


def score(config: dict, scratch: Path) -> list[dict]:
    roster = load_cohort(config["cohort"])
    exclude_used(roster, config["previously_used_roster"])
    slides = [row["slide_id"] for row in roster]
    width = config["embedding_width"]
    model = heads(config["heads"], width)
    if config["or_policy"] != OR_POLICY or config["cutoff"] != 0:
        raise ValueError("The mask or cutoff differs from the frozen comparison")
    sources = config["archives"]
    a = cm5_features(sources["l1_cm5"], slides, width, scratch, 4, 224)
    b = cm5_features(sources["l2_cm5"], slides, width, scratch, 4, 112)
    if set(Archive.open(sources["l1_tissue"]["uri"]).files) != set(slides):
        raise ValueError(
            "L1 tissue embedding inventory does not equal the locked cohort"
        )
    x, counts, totals = pool_split(
        sources["l1_tissue"], slides, parse_policy(OR_POLICY), width, scratch, 4
    )
    l1 = a @ model["l1_cm5"][0] + model["l1_cm5"][1]
    l2 = b @ model["l2_cm5"][0] + model["l2_cm5"][1]
    challenger = x @ model["l1_or"][0] + model["l1_or"][1]
    if not np.isfinite(np.stack([l1, l2, challenger])).all():
        raise ValueError("Frozen scores contain non-finite values")
    return [
        row
        | {
            "l2_cm5": float(l2[i]),
            "l1_or": float(challenger[i]),
            "cm5_equal_average": float(0.5 * (l1[i] + l2[i])),
            "or_selected_tiles": int(counts[i]),
            "or_total_tiles": int(totals[i]),
        }
        for i, row in enumerate(roster)
    ]


def evaluate(config: dict) -> tuple[dict, list[dict]]:
    roster = load_cohort(config["cohort"])
    scoring = config["scoring_output"]
    folder = Path(scoring["path"])
    manifest = json.loads((folder / "manifest.json").read_text())
    if (
        manifest["config_sha256"] != scoring["config_sha256"]
        or manifest["cohort_id"] != config["cohort"]["id"]
        or manifest["roster_sha256"] != config["cohort"]["roster"]["sha256"]
    ):
        raise ValueError("Prediction manifest does not match the frozen comparison")
    path = checked_file(
        {
            "path": folder / "predictions.csv",
            "sha256": manifest["artifacts"]["predictions.csv"],
        }
    )
    with path.open(newline="") as stream:
        blinded = list(csv.DictReader(stream))
    if [
        {k: row[k] for k in ("slide_id", "record_num", "patient_id")} for row in blinded
    ] != roster:
        raise ValueError("Predictions do not match the locked cohort")
    with checked_file(config["outcomes"]).open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["slide_id", "mammaprint_index"]:
            raise ValueError("Expected exactly the locked outcome columns")
        rows = list(reader)
    outcome = {row["slide_id"]: float(row["mammaprint_index"]) for row in rows}
    if len(rows) != len(outcome) or outcome.keys() != {
        row["slide_id"] for row in roster
    }:
        raise ValueError("Outcomes must match the complete locked roster exactly")
    target = np.array([outcome[row["slide_id"]] for row in blinded])
    labels = target >= 0
    if not np.isfinite(target).all() or len(set(labels)) != 2 or config["cutoff"] != 0:
        raise ValueError("Both classes and the frozen cutoff are required")
    pred = {name: np.array([float(row[name]) for row in blinded]) for name in MODELS}
    patients = np.array([row["patient_id"] for row in blinded])
    draws = stratified_record_draws(
        labels, patients, config["bootstrap_replicates"], config["seed"]
    )
    metrics = {
        name: validation_metrics(target, values) for name, values in pred.items()
    }
    reference = auc_draws(labels, pred["l2_cm5"], draws)
    correct = (pred["l2_cm5"] >= 0) == labels
    paired = {}
    for name in MODELS[1:]:
        challenger = (pred[name] >= 0) == labels
        paired[name] = {
            "delta_auroc": metrics[name]["val_auroc"] - metrics["l2_cm5"]["val_auroc"],
            "paired_95pct": np.quantile(
                auc_draws(labels, pred[name], draws) - reference, [0.025, 0.975]
            ).tolist(),
            "corrected": int(np.count_nonzero(challenger & ~correct)),
            "introduced": int(np.count_nonzero(~challenger & correct)),
        }
    selected = np.array([int(row["or_selected_tiles"]) for row in blinded])
    totals = np.array([int(row["or_total_tiles"]) for row in blinded])
    return {
        "slides": len(target),
        "patients": len(set(patients)),
        "metrics": metrics,
        "paired_vs_l2_cm5": paired,
        "l1_or_empty": int(np.count_nonzero(selected == 0)),
        "l1_or_median_retention": float(np.median(selected / totals)),
    }, [
        row | {"mammaprint_index": float(value)}
        for row, value in zip(blinded, target, strict=True)
    ]


def run(config_path: Path, phase: str, scratch: Path, output: Path) -> None:
    config = json.loads(config_path.read_text())
    if config["phase"] != phase or output.exists():
        raise ValueError("Phase differs from the lock or output already exists")
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".locked-cohort-", dir=output.parent) as temp:
        result = Path(temp) / phase
        result.mkdir(mode=0o700)
        if phase == "score":
            if "outcomes" in config:
                raise ValueError("The scoring lock must not contain outcome inputs")
            write_rows(result / "predictions.csv", score(config, scratch))
        else:
            metrics, rows = evaluate(config)
            write_json(result / "metrics.json", metrics)
            write_rows(result / "evaluated_predictions.csv", rows)
        write_json(
            result / "manifest.json",
            {
                "config_sha256": file_digest(config_path),
                "cohort_id": config["cohort"]["id"],
                "roster_sha256": config["cohort"]["roster"]["sha256"],
                "artifacts": {p.name: file_digest(p) for p in (result.iterdir())},
            },
        )
        result.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("score", "evaluate"))
    for name in ("config", "scratch", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.phase, args.scratch, args.output)


if __name__ == "__main__":
    main()
