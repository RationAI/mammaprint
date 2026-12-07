"""Replay the original grouped PIQE fit with a matched format ablation."""

import csv
import io
import json
import os
import stat
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import BadZipFile

import numpy as np
import pyarrow as pa
from threadpoolctl import threadpool_limits

from scripts.ml import audit_e480_format_conditioned_piqe as historical
from scripts.ml import run_e536_coordinate_parity as transport
from scripts.ml.assemble_e492_train_inputs import array_digest, digest_bytes, load_lock
from scripts.ml.e147_cluster_feature_contract import TRAIN_TILES, WIDTH, Training
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.record_families import canonical_family


EXPERIMENT = "E543"
SCOPE = "record_grouped_oof_v1"
SCRATCH = Path("/scratch")
OUTPUT = SCRATCH / "e543-retained-piqe-metadata.json"
LOCK = transport.compiler.LOCK
LOCK_SHA = transport.compiler.binder.LOCK_SHA
base, original, require = historical.base, historical.o, historical.require
PROTECTED = {
    "roster": Path("/inputs/roster.csv"),
    "clean": Path("/inputs/clean.npz"),
    "reference": Path("/inputs/predictions.private.npz"),
}
SHA = {
    "roster": original.ROSTER_SHA,
    "clean": "65f8ad24c26b82d8f680b19905565814827de62515872d61cffdc9145ea3e484",
    "reference": "28d6474b13b96ff4cdf6abfd18615f6d42443720c944dd7bc1d9eee7b2f8af2f",
}
CLEAN_MEMBERS = ("train_slide_ids", "train_features", "train_counts", "train_indices")
REFERENCE_MEMBERS = ("ids", "folds", "raw_l2_cm5_alpha100")
DRAWS, SEED = 2000, 480
RAW = "raw_clean_embedding"
COUNT = "raw_count"
COUNT_FORMAT = "raw_count_format"
POOLED = "raw_count_piqe_pooled"
POOLED_FORMAT = "raw_count_format_piqe_pooled"
CONDITIONED = "raw_count_piqe_within_format"
CONDITIONED_FORMAT = "raw_count_format_piqe_within_format"
CONTRASTS = {
    "pooled_piqe_without_format": (POOLED, COUNT),
    "pooled_piqe_with_format_indicator": (POOLED_FORMAT, COUNT_FORMAT),
    "within_format_piqe_without_indicator": (CONDITIONED, COUNT),
    "within_format_piqe_with_indicator": (CONDITIONED_FORMAT, COUNT_FORMAT),
    "format_indicator_without_piqe": (COUNT_FORMAT, COUNT),
    "format_indicator_with_pooled_piqe": (POOLED_FORMAT, POOLED),
    "format_indicator_with_conditioned_piqe": (CONDITIONED_FORMAT, CONDITIONED),
    "within_format_scaling_without_indicator": (CONDITIONED, POOLED),
    "within_format_scaling_with_indicator": (CONDITIONED_FORMAT, POOLED_FORMAT),
    "count_vs_clean_embedding": (COUNT, RAW),
}
LEGACY_POINTS = {
    RAW: (0.842294033741577, 0.16516122953750065),
    COUNT: (0.8425399636023805, 0.1651225315805599),
    POOLED: (0.8422369780138704, 0.16525709248655096),
    COUNT_FORMAT: (0.8425871821356549, 0.1651286648605038),
    CONDITIONED_FORMAT: (0.8421504107028673, 0.1652925141802306),
}


def load_training(paths, lock):
    require(set(paths) == set(PROTECTED), "Unexpected protected inputs")
    for role, path in paths.items():
        require(stat.S_ISREG(path.lstat().st_mode), "Protected input must be regular")
        original.sealed(path, SHA[role])
    roster = load_reference_roster(
        {"reference_roster": {"path": str(paths["roster"]), "sha256": SHA["roster"]}}
    )
    train = {slide: row for slide, row in roster.items() if row["split"] == "train"}
    with np.load(paths["clean"], allow_pickle=False) as archive:
        ids, mean, counts, y = (archive[name] for name in CLEAN_MEMBERS)
    with np.load(paths["reference"], allow_pickle=False) as archive:
        old_ids, old_folds, reference = (archive[name] for name in REFERENCE_MEMBERS)
    count = original.TRAIN
    require(
        ids.shape == (count,)
        and ids.dtype.kind == "U"
        and len(set(ids)) == count
        and set(ids) == set(train)
        and mean.shape == (count, WIDTH)
        and mean.dtype == np.dtype("<f4")
        and np.isfinite(mean).all()
        and counts.shape == (count,)
        and counts.dtype.kind in "iu"
        and (counts > 0).all()
        and counts.sum() == TRAIN_TILES
        and y.shape == (count,)
        and y.dtype.kind == "f"
        and np.isfinite(y).all()
        and len(set(y >= 0)) == 2,
        "Original clean training arrays differ",
    )
    order = np.argsort(ids, kind="stable")
    ids, mean, counts, y = (
        ids[order],
        mean[order],
        counts[order],
        y[order].astype("<f8"),
    )
    records = [train[slide]["record_num"] for slide in ids]
    families = np.asarray([canonical_family(record) for record in records])
    folds = np.asarray([train[slide]["fold"] for slide in ids], dtype="<i8")
    serial = io.BytesIO()
    np.lib.format.write_array(serial, y, version=(1, 0), allow_pickle=False)
    require(
        original.canonical_sha(ids.tolist()) == lock["canonical_training_order_sha256"]
        and original.canonical_sha(records) == lock["canonical_raw_records_sha256"]
        and original.canonical_sha(families.tolist())
        == lock["canonical_family_order_sha256"]
        and len(set(families)) == lock["normalized_family_count"]
        and array_digest(folds) == lock["canonical_folds_sha256"]
        and array_digest(mean) == lock["l2_mean_array_sha256"]
        and digest_bytes(serial.getvalue()) == lock["e130_training_targets_npy_sha256"]
        and np.array_equal(old_ids, ids)
        and np.array_equal(old_folds, folds)
        and reference.shape == (count,)
        and reference.dtype == np.dtype("<f8")
        and np.isfinite(reference).all(),
        "Original E130 training witnesses or E492 score order differ",
    )
    return Training(ids, families, folds, mean, counts), y, reference


def replay_piqe(stage, data, lock):
    audit = historical.audit
    lookup = audit.lookup_source(stage, historical.MANIFEST_SHA, set(data.slide_ids))
    formats = np.asarray([lookup[slide][1] for slide in data.slide_ids])
    require(
        set(formats) == set(historical.FORMATS)
        and [(formats == f).sum() for f in historical.FORMATS] == [1198, 230]
        and array_digest(np.asarray([f[1:] for f in formats], dtype="<U4"))
        == lock["format_array_sha256"],
        "The original PIQE format witness differs",
    )
    accum = audit.aggregate_original(stage / "tiles.parquet", lookup)
    summary = stage / "piqe-retained-cm5.training.private.csv"
    with summary.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            (
                "slide_id",
                "normalized_family",
                "held_fold",
                "n_original_retained_cm5_tiles",
                *base.PIQE,
            )
        )
        for slide, family, fold, count in zip(
            data.slide_ids, data.families, data.folds, data.counts, strict=True
        ):
            fragments = accum.pop(slide)
            coords = np.concatenate([keys for keys, _ in fragments])
            scores = np.concatenate([values for _, values in fragments])
            require(
                len(coords) == len(scores) == count
                and len(np.unique(coords)) == count
                and np.all(
                    np.isfinite(scores)
                    & (scores > np.array(list(audit.GATES.values())))
                    & (scores <= 1)
                ),
                "Original retained tile coordinates, count or QC gates differ",
            )
            writer.writerow(
                (slide, family, fold, count, *audit.primary_stats(scores[:, 0]))
            )
    require(not accum, "Unexpected retained tile bag")
    return base.covariates(summary, historical.QC_SHA, data), formats


def fit_without_format(train, cross, covariates, y, learn, held):
    """The primary comparison has no scanner metadata input."""
    a, b, _ = base.transform(covariates, learn, held)
    return (
        {
            COUNT: historical.solve(train, cross, a[:, :1], b[:, :1], y),
            POOLED: historical.solve(train, cross, a, b, y),
        },
        a,
        b,
    )


def fit(data, covariates, formats, y, partitions, gram, raw):
    fitted = {
        arm: np.full(len(y), np.nan)
        for arm in (
            COUNT,
            COUNT_FORMAT,
            POOLED,
            POOLED_FORMAT,
            CONDITIONED,
            CONDITIONED_FORMAT,
        )
    }
    ledger = []
    means = data.mean.astype(np.float64)
    format_ind = formats == ".tiff"
    for fold, purge in zip(original.FOLDS, base.PURGES, strict=True):
        part = partitions[f"o{fold}"]
        learn, held = part.fit, part.held
        require(
            len(y) - len(learn) - len(held) == purge
            and not set(data.families[learn]) & set(data.families[held]),
            "Original family-disjoint fit membership changed",
        )
        train, cross, _ = original.block(gram, learn, held)
        blind, pooled_fit, pooled_held = fit_without_format(
            train, cross, covariates, y[learn], learn, held
        )
        for arm, scores in blind.items():
            fitted[arm][held] = scores
        with_format = np.column_stack((covariates[:, 0], format_ind))
        format_fit, format_held, _ = base.transform(with_format, learn, held)
        qc = covariates[:, 1:]
        within_fit, within_held, format_counts = historical.condition_format(
            qc, formats, learn, held
        )
        designs = {
            COUNT_FORMAT: (format_fit, format_held),
            POOLED_FORMAT: (
                np.column_stack((format_fit, pooled_fit[:, 1:])),
                np.column_stack((format_held, pooled_held[:, 1:])),
            ),
            CONDITIONED: (
                np.column_stack((pooled_fit[:, 0], within_fit)),
                np.column_stack((pooled_held[:, 0], within_held)),
            ),
            CONDITIONED_FORMAT: (
                np.column_stack((format_fit, within_fit)),
                np.column_stack((format_held, within_held)),
            ),
        }
        for arm, (a, b) in designs.items():
            fitted[arm][held] = historical.solve(train, cross, a, b, y[learn])

        shifted = 15 * covariates[held] + 1
        perturbed = covariates.copy()
        perturbed[held] = shifted
        scaled_again, _, _ = base.transform(perturbed, learn, held)
        within_again, _, _ = historical.condition_format(
            perturbed[:, 1:], formats, learn, held
        )
        require(
            np.array_equal(pooled_fit, scaled_again)
            and np.array_equal(within_fit, within_again),
            "Held values changed fit-only scaling",
        )
        checks = {}
        for arm, (a, b) in (
            (POOLED, (pooled_fit, pooled_held)),
            (CONDITIONED_FORMAT, designs[CONDITIONED_FORMAT]),
        ):
            direct = base.direct(
                np.column_stack((means[learn], a)),
                np.column_stack((means[held], b)),
                y[learn],
            )
            checks[arm] = original.check_rowwise(fitted[arm][held], direct)
        ledger.append(
            {
                "held_fold": fold,
                "fit_rows": len(learn),
                "held_rows": len(held),
                "related_training_rows_purged": purge,
                "fit_and_held_by_format": format_counts,
                "primal_dual_max_abs": checks,
            }
        )
    require(
        all(np.isfinite(scores).all() for scores in fitted.values()),
        "Missing original held scores",
    )
    return {RAW: raw, **fitted}, ledger


def summarize(y, families, scores):
    draws = original.stratified_record_draws(y >= 0, families, DRAWS, SEED)
    weights = np.array([np.bincount(draw, minlength=len(y)) for draw in draws])
    points = {arm: original.validation_metrics(y, pred) for arm, pred in scores.items()}
    bootstrap = {
        arm: original.validation_bootstrap(y, pred, weights, draws)
        for arm, pred in scores.items()
    }
    paired = {}
    for name, (candidate, control) in CONTRASTS.items():
        paired[name] = {
            "candidate": candidate,
            "control": control,
            "paired": {
                k: {
                    "delta": points[candidate][f"val_{k}"]
                    - points[control][f"val_{k}"],
                    "paired_95": np.quantile(
                        bootstrap[candidate][k] - bootstrap[control][k], [0.025, 0.975]
                    ).tolist(),
                }
                for k in base.METRICS
            },
            "signs": original.directional_signs(y, scores[control], scores[candidate]),
        }
    interaction = {}
    for k in base.METRICS:
        p = {arm: values[f"val_{k}"] for arm, values in points.items()}
        b = {arm: values[k] for arm, values in bootstrap.items()}
        values = (b[CONDITIONED_FORMAT] - b[POOLED_FORMAT]) - (
            b[CONDITIONED] - b[POOLED]
        )
        interaction[k] = {
            "delta": (p[CONDITIONED_FORMAT] - p[POOLED_FORMAT])
            - (p[CONDITIONED] - p[POOLED]),
            "paired_95": np.quantile(values, [0.025, 0.975]).tolist(),
        }
    return {
        "slides": len(y),
        "families": len(set(families)),
        "metrics": points,
        "comparisons": paired,
        "format_indicator_and_scaling_interaction": interaction,
    }


def verify_legacy(points):
    differences = {}
    for arm, expected in LEGACY_POINTS.items():
        observed = [points[arm][k] for k in ("val_auroc", "val_index_mae")]
        differences[arm] = original.check_rowwise(
            np.asarray(observed), np.asarray(expected)
        )
    return differences


def run(scratch, paths=PROTECTED, fetch=transport.fetch_object):
    network = {
        "requests": 0,
        "body_bytes_read": 0,
        "verified_body_bytes": 0,
        "accepted_framing": {"content_length": 0, "chunked": 0},
        "chunked_overrun_bytes": 0,
    }
    result = {
        "experiment": EXPERIMENT,
        "scope": SCOPE,
        "status": "blocked",
        "tiler_transport": network,
    }
    failed_stage = "protected_training_inputs"
    try:
        lock = load_lock(LOCK)
        data, y, reference = load_training(paths, lock)
        partitions = original.compile_partitions(data)
        failed_stage = "archived_raw_held_score_parity"
        with threadpool_limits(4, user_api="blas"):
            means = data.mean.astype(np.float64)
            gram = means @ means.T
            raw = original.fixed_baseline(gram, partitions, y)
            score_delta = original.check_rowwise(raw, reference)
            require(
                np.array_equal(raw >= 0, reference >= 0),
                "Original held zero calls differ",
            )
            with TemporaryDirectory(prefix="e543-", dir=scratch) as area:
                failed_stage = "tiler_transport"
                work = Path(area)
                deadline = monotonic() + transport.TRANSFER_SECONDS
                for name in transport.TILER:
                    fetch(name, work / name, deadline, network)
                failed_stage = "original_piqe_csv_and_formats"
                covariates, formats = replay_piqe(work, data, lock)
            failed_stage = "private_scratch_cleanup"
            require(not work.exists(), "Expected private tiler and CSV cleanup")
            failed_stage = "fixed_oof_and_legacy_metric_parity"
            scores, ledger = fit(data, covariates, formats, y, partitions, gram, raw)
            masks = {
                "all": np.ones(len(y), dtype=bool),
                **{f[1:]: formats == f for f in historical.FORMATS},
            }
            comparisons = {
                label: summarize(
                    y[use],
                    data.families[use],
                    {name: values[use] for name, values in scores.items()},
                )
                for label, use in masks.items()
            }
            differences = verify_legacy(comparisons["all"]["metrics"])
        result.update(
            status="completed",
            alpha=base.ALPHA,
            sign_cutoff=0,
            bootstrap={
                "draws": DRAWS,
                "seed": SEED,
                "unit": "normalized_family",
                "pairing": "common draws within each reporting cohort",
            },
            input_sha256=SHA
            | {
                "e492_training_lock": LOCK_SHA,
                "e480_piqe_csv": historical.QC_SHA,
                **{name: spec[1] for name, spec in transport.TILER.items()},
            },
            e492_raw_held_score_parity_max_abs=score_delta,
            e477_and_e480_published_point_max_abs=differences,
            fold_ledger=ledger,
            results=comparisons,
        )
    except transport.ProjectionError as error:
        result.update(stage=failed_stage, reason=str(error))
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        EOFError,
        BadZipFile,
        pa.ArrowException,
    ):
        result.update(stage=failed_stage, reason="source_or_invariant_failed")
    return result


def main():
    os.umask(0o077)
    result = run(SCRATCH)
    original.write_json(OUTPUT, result)
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
    return int(result["status"] != "completed")


if __name__ == "__main__":
    raise SystemExit(main())
