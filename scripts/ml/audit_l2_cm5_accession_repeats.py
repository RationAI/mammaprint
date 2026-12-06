"""Measure score disagreement between L2 CM5 slides with the same accession key."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest
from scripts.ml.fit_magnification_mask_screen import write_rows
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.run_l1_mask_pool_ridge import load_l2
from scripts.ml.run_l1_or_validation import load_cohorts
from scripts.ml.run_l2_cm5_mutils_surrogate import canonical_family
from scripts.ml.run_l2_cm5_score_shape import verify_baseline
from scripts.ml.run_l2_cm5_tile_dispersion import ridge


def matching_controls(pairs, slide, family, split, formats, target):
    singletons = np.flatnonzero(~np.isin(family, [family[a] for a, _ in pairs]))
    used = set()
    for pair in pairs:
        comparison = []
        for i in pair:
            pool = singletons[
                (split[singletons] == split[i])
                & (formats[singletons] == formats[i])
                & ((target[singletons] >= 0) == (target[i] >= 0))
            ]
            available = [j for j in pool if j not in used and j not in comparison]
            if not available:
                break
            comparison.append(
                min(available, key=lambda j: (abs(target[i] - target[j]), slide[j]))
            )
        if len(comparison) == 2:
            used.update(comparison)
            yield pair, comparison


def summary(rows):
    groups = {
        "all_matched": rows,
        "identical_reference_index": [
            r for r in rows if r["repeat_target_abs_delta"] == 0
        ],
    }
    for name, group in groups.items():
        if group:
            yield {
                "scope": name,
                "accession_pairs": len(group),
                "cross_split_pairs": sum(row["cross_split"] for row in group),
                "same_file_format_pairs": sum(row["same_file_format"] for row in group),
                "median_repeat_absolute_target_difference": float(
                    np.median([r["repeat_target_abs_delta"] for r in group])
                ),
                "median_control_absolute_target_difference": float(
                    np.median([r["control_target_abs_delta"] for r in group])
                ),
                "median_repeat_absolute_score_difference": float(
                    np.median([r["repeat_score_abs_delta"] for r in group])
                ),
                "median_control_absolute_score_difference": float(
                    np.median([r["control_score_abs_delta"] for r in group])
                ),
                "repeat_prediction_sign_disagreements": sum(
                    r["repeat_score_sign_disagrees"] for r in group
                ),
                "control_prediction_sign_disagreements": sum(
                    r["control_score_sign_disagrees"] for r in group
                ),
                "repeat_reference_sign_disagreements": sum(
                    r["repeat_target_sign_disagrees"] for r in group
                ),
            }


def run(config_path, workers):
    start = perf_counter()
    cfg = json.loads(config_path.read_bytes())
    out = Path(cfg["output_root"])
    if out.exists():
        raise FileExistsError(out)
    if workers < 1:
        raise ValueError("Expected at least one worker")
    roster = load_reference_roster(cfg)
    if roster is None:
        raise ValueError("Expected the locked development roster")
    co = load_cohorts(cfg, roster)
    fit, val = co["train"], co["val"]
    counts = [len(fit.slides), len(val.slides)]
    if counts != cfg["counts"]:
        raise ValueError("Unexpected split coverage")
    slides = np.asarray(fit.slides + val.slides)
    records, target = (
        np.concatenate((fit.records, val.records)),
        np.concatenate((fit.target, val.target)),
    )
    family = np.array([canonical_family(s) for s in records])
    splits = np.repeat(("train", "val"), counts)
    train, assess = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "val")
    features, _ = load_l2(
        cfg["l2_cm5_cache"], slides, records, target, splits, cfg["embedding_width"]
    )
    with Path(cfg["mapping_path"]).open(newline="", encoding="utf-8-sig") as f:
        formats_by_id = {
            Path(row["path"]).stem: Path(row["path"]).suffix.lower()
            for row in csv.DictReader(f)
            if row["split"] in {"train", "val"}
        }
    formats = np.array([formats_by_id[s] for s in slides])
    groups = defaultdict(list)
    for i, key in enumerate(family):
        groups[key].append(i)
    if any(len(members) > 2 for members in groups.values()):
        raise ValueError(
            "Specify the pairing rule for an accession with more than two slides"
        )
    pairs = sorted(
        (
            tuple(sorted(members, key=lambda i: slides[i]))
            for members in groups.values()
            if len(members) == 2
        ),
        key=lambda rows: slides[rows[0]],
    )
    matched = list(matching_controls(pairs, slides, family, splits, formats, target))
    private = []
    with threadpool_limits(limits=workers, user_api="blas"):
        _, error = verify_baseline(
            cfg, {(): ridge(features, target, train)}, features, assess, val
        )
        for repeat, control in matched:
            a, b = repeat
            c, d = control
            holding = np.array([*repeat, *control])
            training = train[~np.isin(family[train], family[holding])]
            w, intercept = ridge(features, target, training)
            z = features[holding] @ w + intercept
            row = {
                "repeat_slide_1": slides[a],
                "repeat_slide_2": slides[b],
                "control_slide_1": slides[c],
                "control_slide_2": slides[d],
                "cross_split": bool(splits[a] != splits[b]),
                "same_file_format": bool(formats[a] == formats[b]),
                "repeat_target_abs_delta": float(abs(target[a] - target[b])),
                "control_target_abs_delta": float(abs(target[c] - target[d])),
                "repeat_score_abs_delta": float(abs(z[0] - z[1])),
                "control_score_abs_delta": float(abs(z[2] - z[3])),
                "repeat_score_sign_disagrees": bool((z[0] >= 0) != (z[1] >= 0)),
                "control_score_sign_disagrees": bool((z[2] >= 0) != (z[3] >= 0)),
                "repeat_target_sign_disagrees": bool(
                    (target[a] >= 0) != (target[b] >= 0)
                ),
                "mean_control_index_match_distance": float(
                    (abs(target[a] - target[c]) + abs(target[b] - target[d])) / 2
                ),
                "repeat_matching_exact_record": bool(records[a] == records[b]),
                "training_slides": len(training),
            }
            private.append(row)
    if not private:
        raise ValueError("No complete repeat/control pairs")
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".l2-cm5-repeat-", dir=out.parent) as stage:
        temp = Path(stage) / "result"
        temp.mkdir(mode=0o700)
        write_rows(temp / "summary.csv", list(summary(private)))
        write_rows(temp / "pairs.private.csv", private)
        manifest = {
            "scope": "development_accession_repeats_descriptive",
            "config_sha256": file_digest(config_path),
            "train_slides": counts[0],
            "validation_slides": counts[1],
            "duplicate_accessions": len(pairs),
            "matched_pairs": len(private),
            "exact_record_pairs": sum(
                row["repeat_matching_exact_record"] for row in private
            ),
            "median_control_index_match_distance": float(
                np.median([r["mean_control_index_match_distance"] for r in private])
            ),
            "baseline_parity_error": error,
            "cpu_threads": workers,
            "elapsed_seconds": perf_counter() - start,
            "artifacts": {p.name: file_digest(p) for p in sorted(temp.iterdir())},
        }
        (temp / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        temp.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--workers", default=2, type=int)
    args = parser.parse_args()
    run(args.config, args.workers)


if __name__ == "__main__":
    main()
