"""Evaluate fixed CM5 mask-cutoff perturbations on the previously used archive."""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest
from scripts.ml.compartment_summary_inference import RAW, score_features
from scripts.ml.fit_magnification_mask_screen import validation_metrics, write_rows
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_cm5_cutoff_sensitivity import POLICIES, THRESHOLDS, WIDTH
from scripts.ml.run_independent_compartment_comparison import (
    HEAD_DIGESTS,
    load_head,
    score_l4,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file
from scripts.ml.run_l2_cm5_mutils_surrogate import canonical_family, json_lock, publish


E26 = Path("/private/tmp/e26-compartment-summary.WjlqsGlS")
E30 = Path("/private/tmp/mp-e30-compartment-lock.Z1FwfkmJ/frozen/parameters.npz")
E49 = Path("/private/tmp/e49-l4-score-comparator.Vd8BEf2f/result/parameters.npz")
E26_MANIFEST = "c3ac15bcfb39e556625f25d622d13bb26ada0e5c181f4394df9f23aba301bfc6"
E26_PREDICTIONS = "410f0ae683335b3b6e99d31a1f6da4160f2ed4f7f83cf5ec449683210469f55d"
ARCHIVED, SAME_SOURCE, LOWER, NOMINAL, UPPER = range(len(POLICIES))
POOL_FIELDS = {
    "slide_ids",
    "policies",
    "means",
    "counts",
    "nominal_lost",
    "nominal_added",
    "tissue_counts",
}


@dataclass(frozen=True)
class Reference:
    slides: tuple[str, ...]
    target: np.ndarray
    raw_l2: np.ndarray
    roster_sha256: str
    validation_slides_with_training_family: int


@dataclass(frozen=True)
class Pool:
    means: np.ndarray
    counts: np.ndarray
    summary: dict


def _checked(path: Path, sha256: str) -> Path:
    return check_file({"path": str(path), "sha256": sha256})


def load_reference(root: Path) -> Reference:
    output = root / "result"
    manifest = json.loads(_checked(output / "manifest.json", E26_MANIFEST).read_bytes())
    config = json.loads(
        _checked(root / "inputs.json", manifest["config_sha256"]).read_bytes()
    )
    if manifest["artifacts"]["predictions.private.csv"] != E26_PREDICTIONS:
        raise ValueError("The E26 archived target ledger differs from its fixed hash")
    base = json_lock(config["base"])
    roster = load_reference_roster(base)
    if roster is None:
        raise ValueError("The E26 archived validation roster must be frozen")
    slides = tuple(
        sorted(slide for slide, row in roster.items() if row["split"] == "val")
    )
    if len(slides) != manifest["validation_slides"] or len(slides) != 304:
        raise ValueError("The E26 archived validation roster must contain 304 slides")
    targets = {}
    with _checked(output / "predictions.private.csv", E26_PREDICTIONS).open(
        newline=""
    ) as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "val":
                continue
            slide = row["slide_id"]
            if (
                slide not in roster
                or roster[slide]["split"] != "val"
                or roster[slide]["record_num"] != row["record_num"]
                or int(row["fold"]) != 0
                or slide in targets
            ):
                raise ValueError(
                    "The archived target ledger disagrees with the E26 roster"
                )
            targets[slide] = (float(row["target"]), float(row["l2_cm5"]))
    if set(targets) != set(slides):
        raise ValueError("The archived target ledger does not cover the frozen roster")
    target, raw_l2 = np.array([targets[slide] for slide in slides]).T
    if not (
        np.isfinite(target).all()
        and np.isfinite(raw_l2).all()
        and (target >= 0).any()
        and (target < 0).any()
    ):
        raise ValueError(
            "The archived ledger requires finite scores and both assay signs"
        )
    train_families = {
        canonical_family(row["record_num"])
        for row in roster.values()
        if row["split"] == "train"
    }
    return Reference(
        slides,
        target,
        raw_l2,
        base["reference_roster"]["sha256"],
        sum(
            canonical_family(roster[slide]["record_num"]) in train_families
            for slide in slides
        ),
    )


def load_pool(
    directory: Path, level: int, report: dict, slides: tuple[str, ...]
) -> Pool:
    artifact = f"l{level}.npz"
    if report["artifact"] != artifact:
        raise ValueError(f"Unexpected L{level} pool filename")
    with np.load(
        _checked(directory / artifact, report["sha256"]), allow_pickle=False
    ) as data:
        if set(data.files) != POOL_FIELDS:
            raise ValueError(f"Unexpected L{level} pool fields")
        if (
            tuple(data["slide_ids"].tolist()) != slides
            or tuple(data["policies"].tolist()) != POLICIES
        ):
            raise ValueError(f"L{level} pool has different roster order or policies")
        means, counts = data["means"], data["counts"]
        lost, added, tissue = (
            data[key] for key in ("nominal_lost", "nominal_added", "tissue_counts")
        )
    shape = (len(slides), len(POLICIES))
    if (
        means.shape != (*shape, WIDTH)
        or means.dtype != np.float32
        or counts.shape != shape
        or any(array.shape != (len(slides),) for array in (lost, added, tissue))
        or any(
            array.dtype.kind not in "iu" or (array < 0).any()
            for array in (counts, lost, added, tissue)
        )
    ):
        raise ValueError(f"Invalid L{level} mean or tile-count arrays")
    if (
        (counts > tissue[:, None]).any()
        or (counts[:, NOMINAL] <= 0).any()
        or (counts[:, LOWER] < counts[:, NOMINAL]).any()
        or (counts[:, NOMINAL] < counts[:, UPPER]).any()
        or not np.isfinite(means[counts > 0]).all()
        or not np.isnan(means[counts == 0]).all()
    ):
        raise ValueError(f"Invalid L{level} nested cutoff bags or missing-mean markers")
    if (
        lost.any()
        or added.any()
        or not np.array_equal(counts[:, ARCHIVED], counts[:, NOMINAL])
        or not np.array_equal(counts[:, SAME_SOURCE], counts[:, NOMINAL])
        or not np.array_equal(means[:, SAME_SOURCE], means[:, NOMINAL])
    ):
        raise ValueError(
            f"L{level} nominal cutoff did not reproduce exact archived CM5 membership"
        )
    summary = {
        "slides": len(slides),
        "tissue_tiles": int(tissue.sum()),
        "nominal_exact_slides": len(slides),
        "nominal_missing_cm5_tiles": int(lost.sum()),
        "nominal_additional_tiles": int(added.sum()),
        "lower_added_tiles": int(counts[:, LOWER].sum() - counts[:, NOMINAL].sum()),
        "upper_removed_tiles": int(counts[:, NOMINAL].sum() - counts[:, UPPER].sum()),
        "empty_lower_slides": int(np.count_nonzero(counts[:, LOWER] == 0)),
        "empty_nominal_slides": int(np.count_nonzero(counts[:, NOMINAL] == 0)),
        "empty_upper_slides": int(np.count_nonzero(counts[:, UPPER] == 0)),
    }
    if any(report.get(key) != value for key, value in summary.items()):
        raise ValueError(f"L{level} pool arrays disagree with the manifest coverage")
    return Pool(means, counts, summary)


def _outcomes(target: np.ndarray, scores: np.ndarray) -> dict:
    labels = target >= 0
    wrong = (scores >= 0) != labels
    both_signs = labels.any() and (~labels).any()
    observed = validation_metrics(target, scores) if both_signs else {}
    return {
        "auroc": observed.get("val_auroc"),
        "index_mae": float(np.abs(target - scores).mean()) if len(target) else None,
        "balanced_accuracy": observed.get("val_balanced_accuracy"),
        "wrong_signs": int(wrong.sum()),
        "strong_wrong_signs": int(np.count_nonzero(wrong & (np.abs(target) >= 0.30))),
    }


def compare(model, contrast, level, target, reference, candidate, cohort_size) -> dict:
    if reference.shape != target.shape or candidate.shape != target.shape:
        raise ValueError("A comparison must use identical paired score and assay rows")
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError("A supported CM5 comparison produced nonfinite scores")
    ref, new = (_outcomes(target, score) for score in (reference, candidate))
    labels = target >= 0
    strong = np.abs(target) >= 0.30
    old_wrong, new_wrong = ((score >= 0) != labels for score in (reference, candidate))
    flips = old_wrong != new_wrong
    recovered, introduced = old_wrong & ~new_wrong, ~old_wrong & new_wrong
    shift = candidate - reference
    status = (
        "evaluated"
        if ref["auroc"] is not None
        else "one_class"
        if len(target)
        else "no_common_support"
    )
    row = {
        "model": model,
        "contrast": contrast,
        "varied_levels": level,
        "status": status,
        "paired_slides": len(target),
        "excluded_slides": cohort_size - len(target),
        "strong_slides": int(strong.sum()),
        "sign_flips": int(flips.sum()),
        "recovered": int(recovered.sum()),
        "introduced": int(introduced.sum()),
        "strong_sign_flips": int(np.count_nonzero(flips & strong)),
        "strong_recovered": int(np.count_nonzero(recovered & strong)),
        "strong_introduced": int(np.count_nonzero(introduced & strong)),
    }
    for metric in ref:
        row[f"reference_{metric}"], row[f"candidate_{metric}"] = (
            ref[metric],
            new[metric],
        )
        if metric in ("auroc", "index_mae", "balanced_accuracy"):
            row[f"delta_{metric}"] = (
                new[metric] - ref[metric] if ref[metric] is not None else None
            )
    quantiles = (("min", 0), ("p05", 0.05), ("median", 0.50), ("p95", 0.95), ("max", 1))
    for stem, data in (("score_shift", shift), ("absolute_score_shift", np.abs(shift))):
        values = (
            np.quantile(data, [q for _, q in quantiles])
            if len(data)
            else [None] * len(quantiles)
        )
        row.update(
            {
                f"{stem}_{key}": val
                for (key, _), val in zip(quantiles, values, strict=True)
            }
        )
    return row


def evaluate(reference: Reference, l2: Pool, l4: Pool, e30: dict, e49: dict):
    n = len(reference.slides)
    all_rows = np.ones(n, dtype=bool)
    l2_cutoff = (l2.counts[:, LOWER:] > 0).all(axis=1)
    fusion_cutoff = l2_cutoff & (l4.counts[:, LOWER:] > 0).all(axis=1)

    def raw(policy, rows):
        return score_features(e30, l2.means[rows, policy], {}, (RAW,))[RAW]

    def fusion(l2_policy, l4_policy, rows):
        return score_l4(e49, l2.means[rows, l2_policy], l4.means[rows, l4_policy])[:, 1]

    def row(model, contrast, levels, rows, baseline, challenger):
        return compare(
            model, contrast, levels, reference.target[rows], baseline, challenger, n
        )

    raw_archived = raw(ARCHIVED, all_rows)
    max_e30_delta = float(np.max(np.abs(raw_archived - reference.raw_l2)))
    if max_e30_delta > 1e-10:
        raise ValueError("E30 raw L2 does not reproduce the archived E26 prediction")
    fusion_archived = fusion(ARCHIVED, ARCHIVED, all_rows)
    source = "same_source_minus_archived"
    results = [
        row(
            "e30_raw_l2_cm5",
            source,
            "l2",
            all_rows,
            raw_archived,
            raw(SAME_SOURCE, all_rows),
        ),
        *(
            row(
                "e49_l2_l4_fusion",
                source,
                levels,
                all_rows,
                fusion_archived,
                fusion(a, b, all_rows),
            )
            for levels, a, b in (
                ("l2", SAME_SOURCE, ARCHIVED),
                ("l4", ARCHIVED, SAME_SOURCE),
                ("l2+l4", SAME_SOURCE, SAME_SOURCE),
            )
        ),
    ]
    raw_nominal = raw(NOMINAL, l2_cutoff)
    fusion_nominal = fusion(NOMINAL, NOMINAL, fusion_cutoff)
    for changed in (LOWER, UPPER):
        contrast = f"{POLICIES[changed]}_minus_nominal"
        results.append(
            row(
                "e30_raw_l2_cm5",
                contrast,
                "l2",
                l2_cutoff,
                raw_nominal,
                raw(changed, l2_cutoff),
            )
        )
        results.extend(
            row(
                "e49_l2_l4_fusion",
                contrast,
                levels,
                fusion_cutoff,
                fusion_nominal,
                fusion(a, b, fusion_cutoff),
            )
            for levels, a, b in (
                ("l2", changed, NOMINAL),
                ("l4", NOMINAL, changed),
                ("l2+l4", changed, changed),
            )
        )
    return results, {
        "archived_source_comparison_slides": n,
        "l2_cutoff_common_support_slides": int(l2_cutoff.sum()),
        "fusion_cutoff_common_support_slides": int(fusion_cutoff.sum()),
        "strong_validation_slides": int(
            np.count_nonzero(np.abs(reference.target) >= 0.30)
        ),
        "validation_slides_with_training_family": reference.validation_slides_with_training_family,
        "e30_vs_e26_archived_l2_max_abs_difference": max_e30_delta,
    }


def run(
    pooled: Path,
    manifest_sha256: str,
    output: Path,
    e26: Path = E26,
    e30: Path = E30,
    e49: Path = E49,
) -> None:
    start = perf_counter()
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads(
        _checked(pooled / "manifest.json", manifest_sha256).read_bytes()
    )
    reference = load_reference(e26)
    if (
        tuple(manifest["policies"]) != POLICIES
        or tuple(manifest["thresholds"]) != THRESHOLDS
        or manifest["roster_sha256"] != reference.roster_sha256
        or set(manifest["level_reports"]) != {"2", "4"}
    ):
        raise ValueError("Pool manifest does not describe the locked E57 comparison")
    l2, l4 = (
        load_pool(
            pooled, level, manifest["level_reports"][str(level)], reference.slides
        )
        for level in (2, 4)
    )
    heads = {
        name: load_head({"path": str(path), "sha256": HEAD_DIGESTS[name]}, name)
        for name, path in (("compartment", e30), ("l4_comparator", e49))
    }
    with threadpool_limits(limits=2, user_api="blas"):
        comparisons, coverage = evaluate(
            reference, l2, l4, heads["compartment"], heads["l4_comparator"]
        )
    summary = {
        "scope": "descriptive sensitivity on the previously used archived validation split",
        "pool_manifest_sha256": manifest_sha256,
        "pool_config_sha256": manifest["config_sha256"],
        "roster_sha256": reference.roster_sha256,
        "e26_manifest_sha256": E26_MANIFEST,
        "e26_predictions_sha256": E26_PREDICTIONS,
        "heads_sha256": {name: HEAD_DIGESTS[name] for name in heads},
        "worker_sha256": file_digest(Path(__file__)),
        "strict_cutoffs": THRESHOLDS,
        "score_sign_cutoff": 0.0,
        "strong_abs_index_cutoff": 0.30,
        "coverage": coverage,
        "levels": {
            "2": l2.summary | {"pool_sha256": manifest["level_reports"]["2"]["sha256"]},
            "4": l4.summary | {"pool_sha256": manifest["level_reports"]["4"]["sha256"]},
        },
        "comparisons": len(comparisons),
        "fit_count": 0,
        "elapsed_seconds": perf_counter() - start,
    }
    publish(
        output,
        summary,
        lambda stage: write_rows(stage / "comparisons.csv", comparisons),
    )
    print(
        json.dumps(
            {"coverage": coverage, "comparisons": len(comparisons)}, sort_keys=True
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pooled", type=Path, required=True)
    parser.add_argument("--pool-manifest-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--e26", type=Path, default=E26)
    parser.add_argument("--e30", type=Path, default=E30)
    parser.add_argument("--e49", type=Path, default=E49)
    args = parser.parse_args()
    os.umask(0o077)
    run(
        args.pooled,
        args.pool_manifest_sha256,
        args.output,
        args.e26,
        args.e30,
        args.e49,
    )


if __name__ == "__main__":
    main()
