"""Compare sealed Skrede and BEETLE probabilities on paired TCGA footprints."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.beetle_roi_inference import RUNTIME_LABELS
from scripts.ml.evaluate_tcga_skrede_mask_reference import (
    read_labels,
    reviewed_metrics,
    write_rows,
)
from scripts.ml.run_skrede_tumour_field_pilot import CLASSES
from scripts.ml.run_tcga_beetle_mask_reference import (
    SCORE_ARTIFACT,
    check_probabilities,
    load_manifest,
)


SKREDE_ARTIFACT = "reviewed-footprints.npz"
CONTEXT_UM = (672, 1344)
VIEWS = ("skrede_tumour", "beetle_invasive", "beetle_total_epithelium")


def align_beetle(probabilities: np.ndarray) -> np.ndarray:
    # Average each softmax channel over the exact 1 µm reference cell.
    if probabilities.ndim != 5 or probabilities.shape[-2:] != (448, 448):
        raise ValueError("Expected native 448x448 probabilities")
    shape = (*probabilities.shape[:3], 224, 2, 224, 2)
    return (
        probabilities.reshape(shape)
        .mean(axis=(4, 6), dtype=np.float64)
        .astype(np.float32)
    )


def specificity_at_count(labels: np.ndarray, scores: np.ndarray, required: int) -> dict:
    positive = scores[labels == 2]
    negative = scores[labels == 1]
    if not 0 <= required <= len(positive):
        raise ValueError("Required malignant pixel count is outside reviewed support")
    if not len(positive) or not len(negative):
        return {"threshold": None, "sensitivity": None, "specificity": None}
    if required == 0:
        return {"threshold": None, "sensitivity": 0.0, "specificity": 1.0}
    rank = len(positive) - required
    threshold = np.partition(positive, rank)[rank]
    return {
        "threshold": float(threshold),
        "sensitivity": float((positive >= threshold).mean()),
        "specificity": float((negative < threshold).mean()),
    }


def model_views(skrede: np.ndarray, beetle: np.ndarray):
    skrede_classes = skrede.argmax(axis=1)
    beetle_classes = beetle.argmax(axis=1)
    return (
        (skrede[:, 2], skrede_classes == 2),
        (beetle[:, 3], beetle_classes == 3),
        (beetle[:, 2] + beetle[:, 3], np.isin(beetle_classes, (2, 3))),
    )


def regression_counts(reference, baseline, challenger) -> dict:
    negative, positive = reference == 1, reference == 2
    return {
        "false_positive_corrected": int((negative & baseline & ~challenger).sum()),
        "false_positive_added": int((negative & ~baseline & challenger).sum()),
        "true_positive_lost": int((positive & baseline & ~challenger).sum()),
        "true_positive_recovered": int((positive & ~baseline & challenger).sum()),
    }


def evaluate_group(reference, views, context: int, group: str, members: list[int]):
    labels = reference[members]
    reviewed = labels > 0
    labels = labels[reviewed]
    baseline = views[0][1][members][reviewed]
    positives = labels == 2
    required95 = math.ceil(0.95 * int(positives.sum()))
    required_skrede = int((baseline & positives).sum())
    rows = []
    for name, (scores, calls) in zip(VIEWS, views, strict=True):
        reviewed_scores, reviewed_calls = (
            scores[members][reviewed],
            calls[members][reviewed],
        )
        at95 = specificity_at_count(labels, reviewed_scores, required95)
        at_skrede = specificity_at_count(labels, reviewed_scores, required_skrede)
        rows.append(
            {
                "group": group,
                "context_um": context,
                "view": name,
                "fields": len(members),
                **reviewed_metrics(labels, reviewed_scores, reviewed_calls),
                **{f"at_95_{key}": value for key, value in at95.items()},
                **{
                    f"at_matched_skrede_{key}": value
                    for key, value in at_skrede.items()
                },
                **regression_counts(labels, baseline, reviewed_calls),
            }
        )
    return rows


def routing_rows(fields, labels, skrede, beetle) -> list[dict]:
    wide_skrede = skrede[:, 1].argmax(axis=1) == 2
    both_skrede = wide_skrede & (skrede[:, 0].argmax(axis=1) == 2)
    called = beetle[:, 1].argmax(axis=1)
    rows = []
    for index, field in enumerate(fields):
        for stratum, mask in (
            ("persistent_skrede_false_positive", (labels == 1) & both_skrede),
            ("wide_skrede_true_positive", (labels == 2) & wide_skrede),
            ("wide_skrede_false_negative", (labels == 2) & ~wide_skrede),
        ):
            classes = called[index][mask[index]]
            counts = np.bincount(classes, minlength=len(RUNTIME_LABELS))
            rows.append(
                {
                    "case_alias": field["case_alias"],
                    "field_alias": field["alias"],
                    "stratum": stratum,
                    "pixels": len(classes),
                    **{
                        f"beetle_code_{code}": int(value)
                        for code, value in enumerate(counts)
                    },
                }
            )
    return rows


def macro_rows(slide_rows):
    metric_names = (
        "auroc",
        "sensitivity",
        "specificity",
        "dice_reviewed_only",
        "at_95_specificity",
        "at_95_sensitivity",
        "at_matched_skrede_specificity",
        "at_matched_skrede_sensitivity",
    )
    results = []
    for context in CONTEXT_UM:
        for view in VIEWS:
            rows = [
                row
                for row in slide_rows
                if row["context_um"] == context
                and row["view"] == view
                and row["group"] != "all_selected_fields"
            ]
            results.append(
                {
                    "context_um": context,
                    "view": view,
                    "slides": len(rows),
                    **{
                        key: float(np.mean([row[key] for row in rows]))
                        for key in metric_names
                    },
                }
            )
    return results


def evaluate_transferred_thresholds(reference, views, groups, lock: dict):
    thresholds = lock["thresholds"]
    if not (
        lock["posterior_rule"] == ">="
        and set(thresholds) == set(VIEWS)
        and all(0 <= score <= 1 for score in thresholds.values())
    ):
        raise ValueError("Invalid locked score thresholds")
    rows = []
    for group, members in groups:
        labels = reference[members]
        positive = labels == 2
        negative = labels == 1
        malignant = int(positive.sum())
        nonmalignant = int(negative.sum())
        if not malignant or not nonmalignant:
            raise ValueError(f"Both reviewed classes are required for {group}")
        for name, (scores, _) in zip(VIEWS, views, strict=True):
            called = scores[members] >= thresholds[name]
            true_positive = int((called & positive).sum())
            false_positive = int((called & negative).sum())
            rows.append(
                {
                    "group": group,
                    "context_um": 1344,
                    "view": name,
                    "frozen_threshold": thresholds[name],
                    "reviewed_malignant": malignant,
                    "reviewed_nonmalignant": nonmalignant,
                    "true_positive": true_positive,
                    "false_positive": false_positive,
                    "sensitivity": true_positive / malignant,
                    "specificity": 1 - false_positive / nonmalignant,
                }
            )
    return rows


def transferred_decision(rows: list[dict]) -> dict:
    by_group = defaultdict(dict)
    for row in rows:
        by_group[row["group"]][row["view"]] = row
    pooled = by_group.pop("all_selected_fields")
    baseline, candidate = VIEWS[0], VIEWS[2]
    paired_sensitivity = {
        group: views[candidate]["sensitivity"] - views[baseline]["sensitivity"]
        for group, views in by_group.items()
    }
    macro = {
        name: {
            metric: float(np.mean([views[name][metric] for views in by_group.values()]))
            for metric in ("sensitivity", "specificity")
        }
        for name in VIEWS
    }
    specificity_gain = (
        pooled[candidate]["specificity"] - pooled[baseline]["specificity"]
    )
    criteria = {
        "pooled_candidate_sensitivity_at_least_0_95": (
            20 * pooled[candidate]["true_positive"]
            >= 19 * pooled[candidate]["reviewed_malignant"]
        ),
        "pooled_specificity_gain_positive": (
            pooled[candidate]["false_positive"] < pooled[baseline]["false_positive"]
        ),
        "no_slide_sensitivity_loss_exceeding_0_05": all(
            20 * (views[candidate]["true_positive"] - views[baseline]["true_positive"])
            >= -views[candidate]["reviewed_malignant"]
            for views in by_group.values()
        ),
    }
    return {
        "pooled_specificity_gain": specificity_gain,
        "per_slide_sensitivity_change": paired_sensitivity,
        "slide_macro": macro,
        "criteria": criteria,
        "advance_candidate_for_selection_rule": all(criteria.values()),
    }


def load_comparison(args):
    reference_sha = args.e60_fields_sha256
    fields = load_manifest(args.e60_fields / "manifest.json", reference_sha)["fields"]
    contexts = list(CONTEXT_UM)
    comparison = []
    reference = np.stack([read_labels(args.e60_fields, field) for field in fields])
    for path, digest, artifact, key, classes, side, receipt_key in (
        (
            args.skrede,
            args.skrede_sha256,
            SKREDE_ARTIFACT,
            "context_pixels",
            CLASSES,
            224,
            "field_manifest_sha256",
        ),
        (
            args.beetle,
            args.beetle_sha256,
            SCORE_ARTIFACT,
            "context_um",
            tuple(RUNTIME_LABELS),
            448,
            "e60_fields_sha256",
        ),
    ):
        manifest = load_manifest(path / "manifest.json", digest)
        score_path = path / artifact
        if (
            manifest[receipt_key] != reference_sha
            or file_digest(score_path) != manifest["artifacts"][artifact]
        ):
            raise ValueError("The score files differ from their geometry or byte locks")
        with np.load(score_path, allow_pickle=False) as scores:
            if (
                scores["aliases"].tolist() != [field["alias"] for field in fields]
                or scores[key].tolist() != contexts
                or scores["classes"].tolist() != list(classes)
                or (
                    "labels" in scores
                    and not np.array_equal(scores["labels"], reference)
                )
            ):
                raise ValueError(
                    "The two score arrays are not aligned to the reviewed reference"
                )
            probabilities = scores["probabilities"]
        if probabilities.shape != (
            len(fields),
            len(contexts),
            len(classes),
            side,
            side,
        ):
            raise ValueError("Unexpected sealed score dimensions")
        check_probabilities(probabilities, channel_axis=2)
        comparison.append(probabilities)
    return fields, reference, comparison[0], align_beetle(comparison[1])


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    fields, reference, skrede, beetle = load_comparison(args)
    cases = defaultdict(list)
    for index, field in enumerate(fields):
        cases[field["case_alias"]].append(index)
    case_groups = (*cases.items(), ("all_selected_fields", list(range(len(fields)))))
    field_groups = [(f["alias"], [i]) for i, f in enumerate(fields)]
    case_rows, field_rows = [], []
    for index, um in enumerate(CONTEXT_UM):
        views = model_views(skrede[:, index], beetle[:, index])
        for group, members in case_groups:
            case_rows.extend(evaluate_group(reference, views, um, group, members))
        for group, members in field_groups:
            field_rows.extend(evaluate_group(reference, views, um, group, members))
    transfer_rows = None
    if args.threshold_lock:
        lock = load_manifest(args.threshold_lock, args.threshold_lock_sha256)
        views = model_views(skrede[:, 1], beetle[:, 1])
        transfer_rows = evaluate_transferred_thresholds(
            reference, views, case_groups, lock
        )

    args.output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=".tcga-mask-comparison-", dir=args.output.parent
    ) as temp:
        folder = Path(temp) / "result"
        folder.mkdir(mode=0o700)
        write_rows(folder / "per-slide.csv", case_rows)
        write_rows(folder / "per-field.csv", field_rows)
        write_rows(folder / "macro-slide.csv", macro_rows(case_rows))
        write_rows(
            folder / "wide-context-routing.csv",
            routing_rows(fields, reference, skrede, beetle),
        )
        transfer_receipt = {}
        if transfer_rows is not None:
            write_rows(folder / "transferred-thresholds.csv", transfer_rows)
            write_json(
                folder / "transferred-decision.json",
                transferred_decision(transfer_rows),
            )
            transfer_receipt = {"threshold_lock_sha256": args.threshold_lock_sha256}
        write_json(
            folder / "manifest.json",
            {
                "artifacts": {
                    path.name: file_digest(path) for path in folder.iterdir()
                },
                "beetle_manifest_sha256": args.beetle_sha256,
                "e60_fields_sha256": args.e60_fields_sha256,
                "evaluator_sha256": file_digest(Path(__file__)),
                "skrede_manifest_sha256": args.skrede_sha256,
                "inputs": {
                    "malignant": int((reference == 2).sum()),
                    "nonmalignant": int((reference == 1).sum()),
                    "unreviewed": int((reference == 0).sum()),
                },
                "primary_context_um": 1344,
                "primary_view": "beetle_total_epithelium"
                if transfer_rows
                else "beetle_invasive",
            }
            | transfer_receipt,
        )
        folder.rename(args.output)
    print(file_digest(args.output / "manifest.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("e60-fields", "skrede", "beetle", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("e60-fields-sha256", "skrede-sha256", "beetle-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--threshold-lock", type=Path)
    parser.add_argument("--threshold-lock-sha256")
    args = parser.parse_args()
    if bool(args.threshold_lock) != bool(args.threshold_lock_sha256):
        parser.error("Provide both --threshold-lock and --threshold-lock-sha256")
    run(args)


if __name__ == "__main__":
    main()
