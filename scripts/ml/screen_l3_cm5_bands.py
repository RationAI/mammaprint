"""Compare a two-band CM5 core representation with matched mean-only and frozen heads."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.special import expit
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import _staged_file, file_digest, write_json
from scripts.ml.build_l3_context_dataset import Archive, load_cohort, load_score_table
from scripts.ml.cm5_objective import _validation
from scripts.ml.cm5_regularization import DEFAULT_CUTOFF, PENALTIES, _cross_validate
from scripts.ml.screen_l3_bounded_context import feature_matrix, frozen_baseline
from scripts.ml.screen_l3_context import SPLITS, WIDTH, fit_model, load_bag, write_csv


CM5_SCORE_URI = (
    "mlflow-artifacts:/3/06de9794199446c79c7edf732cfc3f82/artifacts/"
    "mou_3_224_cancer_mask"
)
CM5_SCORE_HASHES = {
    "slides.parquet": "4b2e834a5ea254901b3c2afb76e51210f65ccc0ef740068a170daa61ef24f966",
    "tiles.parquet": "4d7b9729ae7a3811094ed1499e4eaf6c448bf3b3b0344b98f1b013eacf5a4f46",
}
ARMS = ("mean_only", "two_band")
BAND_CUTOFF = 0.70
RECALL_TOLERANCE = 0.02


def pool_slide(path, scores, expected_mean, expected_count):
    xy, vectors = load_bag(path)
    index = pd.MultiIndex.from_arrays(xy.T, names=["x", "y"])
    if (
        len(xy) != expected_count
        or not scores.index.is_unique
        or len(scores) != expected_count
    ):
        raise ValueError(
            f"Archived CM5 coordinate count or uniqueness mismatch: {path.name}"
        )
    overlap = scores.reindex(index)
    if not overlap.between(0.5, 1.0, inclusive="right").all():
        raise ValueError(f"Missing or invalid archived CM5 cancer score: {path.name}")
    np.testing.assert_allclose(
        vectors.mean(axis=0, dtype=np.float64),
        expected_mean,
        rtol=2e-6,
        atol=2e-7,
        err_msg=path.name,
    )
    low = overlap.le(BAND_CUTOFF).to_numpy()
    low_count = int(low.sum())
    if 0 < low_count < len(low):
        low_mean = vectors[low].mean(axis=0, dtype=np.float64)
        high_mean = vectors[~low].mean(axis=0, dtype=np.float64)
        contrast = (high_mean - low_mean).astype(np.float32)
    else:
        contrast = np.zeros(WIDTH, dtype=np.float32)
    return contrast, low_count


def assemble(inputs, roster, full_mean, score_uri, scratch, workers):
    score_rows, groups, ids, columns, hashes = load_score_table(
        score_uri, set(roster.slide_id), scratch
    )
    if score_uri == CM5_SCORE_URI and hashes != CM5_SCORE_HASHES:
        raise ValueError("Published CM5 mask-score checksums changed")
    if "cancer_overlap" not in columns or set(ids) != set(roster.slide_id):
        raise ValueError("CM5 cancer scores must cover the full development roster")
    scores = score_rows.loc[:, ["x", "y", "cancer_overlap"]]
    del score_rows
    archives = {
        split: Archive.open(inputs["sources"][split]["cm5"]) for split in SPLITS
    }
    for split, archive in archives.items():
        expected = set(roster.loc[roster.split.eq(split), "slide_id"])
        if (
            archive.directory is None
            and not archive.uri.endswith(f"/embeddings_{split}")
        ) or expected - archive.files.keys():
            raise ValueError(f"Missing or incorrect frozen {split} CM5 archive")

    def pool_one(row):
        indexed = (
            scores.iloc[groups[ids[row.slide_id]]].set_index(["x", "y"]).cancer_overlap
        )
        archive = archives[row.split]
        item = archive.files[row.slide_id]
        with _staged_file(
            archive.uri, archive.directory, item["name"], item["bytes"], scratch
        ) as path:
            return pool_slide(path, indexed, full_mean[row.Index], row.cm5_tiles)

    contrast = np.empty_like(full_mean)
    low_count = np.empty(len(roster), dtype=np.int64)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (delta, count) in enumerate(pool.map(pool_one, roster.itertuples())):
            contrast[i], low_count[i] = delta, count
            if (i + 1) % 100 == 0 or i + 1 == len(roster):
                print(f"Verified and pooled {i + 1}/{len(roster)} CM5 bags", flush=True)
    return contrast, low_count, hashes


def comparison_data(roster, folds_path, frozen):
    train, val = (np.flatnonzero(roster.split.eq(s)) for s in SPLITS)
    labels = roster.label.to_numpy(dtype=np.int64)
    folds = pd.read_csv(folds_path).set_index("slide_id").fold
    fold_ids = folds.reindex(roster.slide_id).fillna(-1).to_numpy(dtype=np.int64)
    if not np.array_equal(np.flatnonzero(fold_ids < 0), val):
        raise ValueError("Fold ledger disagrees with the historical splits")
    pairs = tuple(
        (train[fold_ids[train] != i], train[fold_ids[train] == i]) for i in range(5)
    )
    for fit, holdout in pairs:
        if any(np.unique(labels[part]).size != 2 for part in (fit, holdout)):
            raise ValueError("Each grouped training fold needs both labels")
    return SimpleNamespace(
        train=train,
        val=val,
        labels=labels,
        index=roster.recorded_index.to_numpy(),
        records=roster.record_num.to_numpy(),
        ids=roster.slide_id.to_numpy(),
        folds=pairs,
        frozen_p=expit(frozen[val]),
    )


def fit_arm(data, x):
    arm_data = SimpleNamespace(**vars(data), x=x)
    chosen_c, oof, cv, selected, rows, fold_ids = _cross_validate(arm_data)
    scaler, model = fit_model(x[data.train], data.labels[data.train], chosen_c)
    probability = model.predict_proba(scaler.transform(x[data.val]))[:, 1]
    return chosen_c, cv, rows, fold_ids, oof[selected], probability, scaler, model


def write_report(path, result):
    lines = [
        "# Two-band CM5 pooling",
        "",
        "The refits share the model class, penalty grid, grouped folds and 0.5 cutoff.",
        "Penalty selection uses pooled out-of-fold balanced accuracy on training only.",
        "",
        "| Model | Balanced accuracy | A recall | B recall | AUROC | Brier |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in result["validation"]["all"].items():
        lines.append(
            f"| {name} | {row['balanced_accuracy']:.2%} | {row['A_recall']:.2%} | "
            f"{row['B_recall']:.2%} | {row['AUROC']:.4f} | {row['Brier']:.4f} |"
        )
    lines.extend(
        ("", "Paired validation comparisons with 95% record-bootstrap intervals.", "")
    )
    for name, row in result["paired_validation"]["all"].items():
        lo, hi = row["record_bootstrap_95"]
        high = result["paired_validation"]["at_least_0.30"][name]
        lines.append(
            f"- {name} {100 * row['balanced_accuracy_delta']:+.2f} pp "
            f"({100 * lo:+.2f} to {100 * hi:+.2f} pp), {row['fixed']} fixed and "
            f"{row['introduced']} introduced. For |index| ≥ 0.30, {high['fixed']} fixed "
            f"and {high['introduced']} introduced."
        )
    lines.extend(("", "Two-band promotion checks", ""))
    for name, value in result["promotion_checks"].items():
        lines.append(f"- {name.replace('_', ' ')} {'pass' if value else 'hold'}")
    path.write_text("\n".join(lines) + "\n")


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    args.scratch.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    inputs, features, roster = load_cohort(args.run_dir)
    head = json.loads(args.reference_head.read_text())
    frozen, _, _, parity = frozen_baseline(
        inputs, head, features, roster, args.scratch, args.reference_dir
    )
    print(
        f"Verified frozen M3-S1 validation logits (max error {parity:.6g})", flush=True
    )
    full_mean = feature_matrix(features, "cm5_mean", np.ones(len(roster), dtype=bool))
    data = comparison_data(roster, args.run_dir / "training_folds.csv", frozen)
    with threadpool_limits(2):
        contrast, lower, score_hashes = assemble(
            inputs, roster, full_mean, args.score_uri, args.scratch, args.workers
        )
        total = roster.cm5_tiles.to_numpy(dtype=np.int64)
        higher = total - lower
        share = (lower / total).astype(np.float32)
        matrices = (full_mean, np.column_stack((full_mean, contrast, share)))
        models, outputs = {}, {}
        predictions = {"frozen": (data.frozen_p, DEFAULT_CUTOFF, True)}
        cv, cv_rows = {}, []
        for name, x in zip(ARMS, matrices, strict=True):
            print(f"Fitting {name}", flush=True)
            c, scores, rows, folds, oof, p, scaler, model = fit_arm(data, x)
            predictions[name] = (p, DEFAULT_CUTOFF, True)
            outputs[name] = (folds, oof, p)
            cv[name] = {
                "chosen_C": c,
                "oof_balanced_accuracy_by_C": dict(
                    zip(map(str, PENALTIES), scores, strict=True)
                ),
            }
            cv_rows.extend((name, *row) for row in rows)
            models.update(
                {
                    f"{name}_center": scaler.mean_,
                    f"{name}_scale": scaler.scale_,
                    f"{name}_weight": model.coef_[0],
                    f"{name}_bias": model.intercept_[0],
                    f"{name}_C": c,
                }
            )

    validation, paired = _validation(
        data,
        predictions,
        {},
        [("mean_only", "frozen"), ("two_band", "frozen"), ("two_band", "mean_only")],
    )
    base, two = (validation["all"][m] for m in ("frozen", "two_band"))
    high = paired["at_least_0.30"]["two_band_minus_frozen"]
    result = {
        "frozen_checkpoint_sha256": head["checkpoint_sha256"],
        "frozen_validation_max_logit_error": parity,
        "source_inputs_sha256": {
            name: file_digest(args.run_dir / name)
            for name in ("inputs.json", "features.parquet", "training_folds.csv")
        },
        "mask_score_uri": args.score_uri,
        "mask_score_sha256": score_hashes,
        "band_threshold": BAND_CUTOFF,
        "decision_cutoff": DEFAULT_CUTOFF,
        "fit_count": len(cv_rows) + len(ARMS),
        "C_selection": "Highest pooled training OOF balanced accuracy at 0.5; ties favor smaller C",
        "training_cv": cv,
        "cohort": {
            split: {
                "slides": len(ids),
                "cm5_tiles": int(total[ids].sum()),
                "lower_band_tiles": int(lower[ids].sum()),
                "higher_band_tiles": int(higher[ids].sum()),
                "slides_without_lower_band": int((lower[ids] == 0).sum()),
                "slides_without_higher_band": int((higher[ids] == 0).sum()),
            }
            for split, ids in (("train", data.train), ("val", data.val))
        },
        "validation": validation,
        "paired_validation": paired,
        "promotion_checks": {
            "balanced_accuracy_above_frozen": two["balanced_accuracy"]
            > base["balanced_accuracy"],
            "balanced_accuracy_above_mean_refit": two["balanced_accuracy"]
            > validation["all"]["mean_only"]["balanced_accuracy"],
            "class_recall_within_two_points": min(
                two[f"{y}_recall"] - base[f"{y}_recall"] for y in ("A", "B")
            )
            >= -RECALL_TOLERANCE,
            "no_net_increase_in_high_index_errors": high["fixed"] >= high["introduced"],
        },
    }
    with TemporaryDirectory(prefix=".l3-cm5-bands-", dir=args.output.parent) as temp:
        stage = Path(temp) / "results"
        stage.mkdir(mode=0o700)
        ledger = roster.loc[
            :, ["slide_id", "split", "record_num", "label", "recorded_index"]
        ].copy()
        ledger["frozen_p_A"] = np.nan
        ledger.loc[data.val, "frozen_p_A"] = data.frozen_p
        for arm, (fold_ids, oof, p) in outputs.items():
            if "fold" in ledger and not np.array_equal(ledger.fold, fold_ids):
                raise ValueError("Refits used different training folds")
            ledger["fold"] = fold_ids
            ledger.loc[data.train, f"{arm}_p_A"] = oof
            ledger.loc[data.val, f"{arm}_p_A"] = p
        ledger.to_csv(stage / "predictions.csv", index=False)
        arrays = {
            "slide_id": roster.slide_id,
            "split": roster.split,
            "cm5_tiles": total,
            "lower_band_tiles": lower,
            "higher_band_tiles": higher,
            "lower_band_fraction": share,
            "cm5_mean": pa.FixedSizeListArray.from_arrays(
                pa.array(full_mean.ravel()), WIDTH
            ),
            "higher_minus_lower_mean": pa.FixedSizeListArray.from_arrays(
                pa.array(contrast.ravel()), WIDTH
            ),
        }
        pq.write_table(
            pa.table(arrays), stage / "core_band_features.parquet", compression="zstd"
        )
        np.savez_compressed(stage / "heads.npz", **models)
        write_csv(
            stage / "training_cv.csv",
            ["model", "C", "fold", "balanced_accuracy"],
            cv_rows,
        )
        write_json(stage / "results.json", result)
        write_report(stage / "report.md", result)
        stage.rename(args.output)
    print(f"Completed {result['fit_count']} fits and wrote {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("run-dir", "reference-head", "scratch", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--score-uri", default=CM5_SCORE_URI)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least one")
    run(args)


if __name__ == "__main__":
    main()
