"""Evaluate frozen BEETLE epithelium on registered BCSS vessel fields."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.beetle_roi_inference import (
    CHECKPOINT_SHA256,
    CORE,
    RUNTIME_LABELS,
    SPACING_UM,
    BeetleROI,
)
from scripts.ml.evaluate_tcga_skrede_mask_reference import write_rows
from scripts.ml.run_skrede_tumour_field_pilot import max_rss_mib
from scripts.ml.run_tcga_beetle_mask_reference import check_probabilities, load_manifest


ZONES = (
    "vessel_interior",
    "vessel_inner_boundary",
    "proximal_stroma",
    "distal_stroma",
    "tumour",
)
SIDE = 2688
TRIM = 16
REFERENCE_SIDE = CORE // 2 - 2 * TRIM


def verified_path(field, kind):
    p = Path(field[f"{kind}_path"])
    if file_digest(p) != field[f"{kind}_sha256"]:
        raise ValueError(f"{kind} asset digest changed")
    return p


def align(probabilities):
    half = CORE // 2
    small = (
        probabilities.reshape(len(RUNTIME_LABELS), half, 2, half, 2)
        .mean(axis=(2, 4), dtype=np.float64)
        .astype(np.float32)
    )
    return small[:, TRIM:-TRIM, TRIM:-TRIM]


def score_fields(fields, model):
    a = (SIDE - CORE) // 2
    box = (a, a, a + CORE, a + CORE)
    probabilities, timing = [], []
    for field in fields:
        if (
            field["output_um_per_pixel"] != [SPACING_UM, SPACING_UM]
            or field["model_core_xyxy"] != list(box)
            or field["reference_core_guard_um_each_side"] != TRIM
        ):
            raise ValueError("The manifest geometry disagrees with the frozen protocol")
        with Image.open(verified_path(field, "rgb")) as image:
            if image.mode != "RGB" or image.size != (SIDE, SIDE):
                raise ValueError("The registered context must be a 2688x2688 RGB image")
            rgb = np.asarray(image)
        result = model.predict_center(rgb, spacing_um=SPACING_UM, center_xyxy=box)
        if result.center_xyxy != box or result.probabilities.shape != (
            len(RUNTIME_LABELS),
            CORE,
            CORE,
        ):
            raise ValueError("BEETLE returned the wrong footprint")
        check_probabilities(result.probabilities, channel_axis=0)
        probabilities.append(align(result.probabilities))
        timing.append(
            {
                "case": field["case"],
                "seconds": result.seconds,
                "windows": result.windows,
                "full_context_windows": result.full_windows,
            }
        )
    return probabilities, timing


def evaluate(field, prob, threshold):
    total = prob[2] + prob[3]
    winner = prob.argmax(axis=0)
    call = total >= threshold
    winner_epi = np.isin(winner, (2, 3))
    support = np.zeros((REFERENCE_SIDE, REFERENCE_SIDE), dtype=bool)
    rows = []
    with np.load(verified_path(field, "zones"), allow_pickle=False) as zones:
        for name in ZONES:
            choice = zones[name]
            if (
                choice.shape != support.shape
                or choice.dtype != bool
                or np.any(choice & support)
            ):
                raise ValueError(
                    f"Wrong shape or overlapping reference zones for {name}"
                )
            support |= choice
            n = int(choice.sum())
            if n != field["core_reference_counts"][name] or (
                name != "tumour" and n == 0
            ):
                raise ValueError(f"Unexpected reference support for {name}")
            positive = int(call[choice].sum())
            winner_positive = int(winner_epi[choice].sum())
            rows.append(
                {
                    "case": field["case"],
                    "zone": name,
                    "pixels": n,
                    "threshold_positive": positive,
                    "winner_positive": winner_positive,
                    "threshold_positive_fraction": positive / n if n else None,
                    "winner_positive_fraction": winner_positive / n if n else None,
                    "mean_epithelium": float(total[choice].mean(dtype=np.float64))
                    if n
                    else None,
                    **{
                        f"mean_p{i}": float(p[choice].mean(dtype=np.float64))
                        if n
                        else None
                        for i, p in enumerate(prob)
                    },
                }
            )
    return rows


def contrasts(rows):
    cases = {r["case"]: {} for r in rows}
    for row in rows:
        cases[row["case"]][row["zone"]] = row
    answer = []
    for case, by_zone in cases.items():
        distal = by_zone["distal_stroma"]["threshold_positive_fraction"]
        answer.append(
            {
                "case": case,
                **{
                    f"{name}_minus_distal": by_zone[name]["threshold_positive_fraction"]
                    - distal
                    for name in ZONES[:3]
                },
            }
        )
    primary = [r["vessel_interior_minus_distal"] for r in answer]
    midpoint = float(np.median(primary))
    positive = sum(p > 0 for p in primary)
    return answer, {
        "median_vessel_interior_minus_distal": midpoint,
        "positive_patients": positive,
        "enrich_vessel_contours": positive >= 3 and midpoint > 0.05,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fields", "thresholds", "protocol", "preflight", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("fields", "thresholds", "protocol"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    started = perf_counter()
    if args.output.exists() or file_digest(args.protocol) != args.protocol_sha256:
        raise ValueError("The output exists or protocol digest changed")
    fields = load_manifest(args.fields, args.fields_sha256)["fields"]
    if len(fields) != 4 or len({f["case"] for f in fields}) != 4:
        raise ValueError("Expected the four frozen distinct patients")
    thresholds = load_manifest(args.thresholds, args.thresholds_sha256)
    threshold = thresholds["thresholds"]["beetle_total_epithelium"]
    if thresholds["posterior_rule"] != ">=" or not 0 <= threshold <= 1:
        raise ValueError("The frozen total epithelial cutoff is invalid")
    model = BeetleROI(args.preflight, args.threads)
    scores, timing = score_fields(fields, model)
    rows = [
        r
        for f, p in zip(fields, scores, strict=True)
        for r in evaluate(f, p, threshold)
    ]
    paired, decision = contrasts(rows)
    with TemporaryDirectory(prefix=".e72-", dir=args.output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        np.savez_compressed(
            stage / "registered-posteriors.npz",
            cases=[f["case"] for f in fields],
            probabilities=np.stack(scores),
        )
        write_rows(stage / "zones.csv", rows)
        write_rows(stage / "paired.csv", paired)
        write_json(stage / "decision.json", decision)
        write_json(
            stage / "manifest.json",
            {
                "fields_sha256": args.fields_sha256,
                "thresholds_sha256": args.thresholds_sha256,
                "protocol_sha256": args.protocol_sha256,
                "checkpoints_sha256": CHECKPOINT_SHA256,
                "script_sha256": file_digest(Path(__file__)),
                "threads": args.threads,
                "cutoff": threshold,
                "timing": timing,
                "elapsed_seconds": perf_counter() - started,
                "peak_rss_mib": max_rss_mib(),
                "artifacts": {p.name: file_digest(p) for p in stage.iterdir()},
            },
        )
        stage.rename(args.output)


if __name__ == "__main__":
    main()
