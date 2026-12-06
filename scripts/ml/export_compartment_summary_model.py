"""Freeze and verify the E26 final models using only the archived development inputs."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import _matrix, file_digest
from scripts.ml import compartment_summary_inference as inference
from scripts.ml import run_l2_cm5_compartment_summary as e26
from scripts.ml.pool_magnification_masks import coordinates
from scripts.ml.run_l1_mask_pool_ridge import check_file
from scripts.ml.run_l2_cm5_mutils_context import STRIDE, load_pupils


ATOL = 1e-10
OLD = "calibrated_plus_old_epithelium"


def fixed_final_parameters(x, target, family, fold_id, train, val, summaries):
    """Recreate only the E26 archived comparison fit and retain its coefficients."""
    fit = e26.purged_indices(family, train, val)
    if not len(fit):
        raise ValueError("No training rows after accession-family purge")
    labels = target[:, None]
    gram = x @ x.T
    cross_fitted = np.full(len(fit), np.nan)
    for fold in np.unique(fold_id[fit]):
        mask = fold_id[fit] == fold
        out = fit[mask]
        inner = e26.purged_indices(family, fit[~mask], out)
        if not len(inner):
            raise ValueError("Empty purged inner fit")
        weight, intercept = e26.base_heads(x, gram, labels, inner)
        cross_fitted[mask] = (x[out] @ weight + intercept)[:, 0]
    if not np.isfinite(cross_fitted).all():
        raise ValueError("Incomplete cross-fitted stage-one scores")
    weight, intercept = e26.base_heads(x, gram, labels, fit)
    design = np.column_stack((cross_fitted, summaries[fit]))
    center, sd = design.mean(axis=0), design.std(axis=0)
    if sd[0] <= 1e-12:
        raise ValueError("Degenerate cross-fitted slide scores")
    scale = np.where(sd > 1e-12, sd, 1.0)
    z = (design - center) / scale
    parameters = {
        "stage_one_weight": weight[:, 0],
        "stage_one_intercept": intercept[0],
        "meta_center": center,
        "meta_scale": scale,
        "stage_one_alpha": np.asarray(e26.ALPHA),
        "stage_two_alpha": np.asarray(e26.STAGE_TWO_ALPHA),
        "tile_stride_l2": np.asarray(STRIDE),
        "tile_extent_l2": np.asarray(224),
        "embedding_level": np.asarray(2),
        "weight_floor": np.asarray(e26.WEIGHT_FLOOR),
        "pupil_fold": np.asarray(0),
    }
    for arm, columns in e26.ARMS.items():
        w, b = e26.ridge_path(z[:, columns], target[fit], (e26.STAGE_TWO_ALPHA,))
        parameters.update(
            {
                f"{arm}_columns": np.asarray(columns, dtype=np.int64),
                f"{arm}_weight": w[:, 0],
                f"{arm}_intercept": b[0],
            }
        )
    return parameters, len(fit)


def verify_reference(path, expected_sha, lock_path, lock):
    manifest_path = check_file({"path": path, "sha256": expected_sha})
    manifest = json.loads(manifest_path.read_bytes())
    if (
        manifest["config_sha256"] != file_digest(lock_path)
        or manifest["worker_sha256"] != lock["worker"]["sha256"]
        or manifest["input_manifest_sha256"]
        != {key: lock[key]["manifest"]["sha256"] for key in ("e21", "e24")}
        or manifest["stage_one_alpha"] != e26.ALPHA
        or manifest["stage_two_alpha"] != e26.STAGE_TWO_ALPHA
        or tuple(manifest["summary_columns"]) != e26.SUMMARY_NAMES
    ):
        raise ValueError("Reference result does not match the fixed E26 experiment")
    sources = {
        name: check_file({"path": manifest_path.parent / name, "sha256": sha})
        for name, sha in manifest["artifacts"].items()
    }
    return manifest, sources


def get_pupil(path, expected_sha, width, context_dir, context_manifest, prefix):
    source = {"path": path, "sha256": expected_sha}
    weights, bias = load_pupils(source, width)
    context_path = check_file(
        {
            "path": context_dir / "heads.npz",
            "sha256": context_manifest["artifacts"]["heads.npz"],
        }
    )
    with np.load(context_path, allow_pickle=False) as proof:
        np.testing.assert_array_equal(proof["pupil_folds"], np.arange(e26.FOLDS + 1))
        np.testing.assert_array_equal(weights, proof[f"{prefix}pupil_weights"])
        np.testing.assert_array_equal(bias, proof[f"{prefix}pupil_intercepts"])
    row_weight, row_bias = weights[0].astype("<f4"), np.asarray(bias[0], dtype="<f8")
    return (row_weight, row_bias), {
        "source_bundle_sha256": expected_sha,
        "context_heads_sha256": context_manifest["artifacts"]["heads.npz"],
        "fold_zero_weight_le_float32_sha256": hashlib.sha256(
            row_weight.tobytes()
        ).hexdigest(),
        "fold_zero_intercept_le_float64_sha256": hashlib.sha256(
            row_bias.tobytes()
        ).hexdigest(),
    }


def enforce_parity(observed, expected, description):
    np.testing.assert_allclose(
        observed, expected, rtol=0, atol=ATOL, err_msg=description
    )
    return float(np.max(np.abs(observed - expected)))


def archived_predictions(reference_path, slides, target, records, val):
    rows = [r for r in e26.csv_rows(reference_path) if r["split"] == "val"]
    expected = {r["slide_id"]: r for r in rows}
    if len(expected) != len(rows) or set(expected) != set(slides[val]):
        raise ValueError(
            "Frozen reference must have one row per archived validation slide"
        )
    aligned = [expected[s] for s in slides[val]]
    np.testing.assert_array_equal([r["record_num"] for r in aligned], records[val])
    np.testing.assert_array_equal([float(r["target"]) for r in aligned], target[val])
    if any(int(r["fold"]) != 0 for r in aligned):
        raise ValueError("Archived reference does not use final head zero")
    return {arm: np.array([float(r[arm]) for r in aligned]) for arm in inference.ARMS}


def check_one_bag(parameters, probe, probe_sha, means, summaries, expected, count):
    path = check_file({"path": probe, "sha256": probe_sha})
    parquet = pq.ParquetFile(path)
    tile_count = parquet.metadata.num_rows
    if tile_count not in count:
        raise ValueError("Bag tile count does not occur in the locked validation split")
    table = parquet.read(columns=["x", "y", "embedding"], use_threads=False)
    xy = coordinates(table, STRIDE, "archived validation bag")
    embeddings = _matrix(table["embedding"].combine_chunks(), means.shape[1])
    arms = tuple(arm for arm in inference.ARMS if arm != OLD)
    raw_mean, observed = inference.bag_features(parameters, embeddings, xy, arms=arms)
    matches = np.flatnonzero((count == tile_count) & (means == raw_mean).all(axis=1))
    if len(matches) != 1:
        raise ValueError(
            "Bag must match exactly one cached archived-validation mean and count"
        )
    index = matches[0]
    summary_error = {
        name: enforce_parity(values, summaries[name][index : index + 1], name)
        for name, values in observed.items()
    }
    actual = inference.score_features(parameters, raw_mean, observed, arms)
    return {
        "archived_validation_bag_sha256": probe_sha,
        "tile_count": tile_count,
        "raw_mean_exact": True,
        "weight_summary_max_abs_error": summary_error,
        "bag_inference_max_abs_error": {
            arm: enforce_parity(scores, expected[arm][index : index + 1], arm)
            for arm, scores in actual.items()
        },
        "checked_arms": arms,
        "old_epithelium_arm_input": "archived slide summaries in the 304-slide replay",
    }


def export(args):
    lock = json.loads(args.config.read_bytes())
    worker = check_file(lock["worker"])
    if file_digest(Path(e26.__file__)) != file_digest(worker):
        raise ValueError("Imported E26 source differs from its frozen lock")
    if (
        e26.RAW,
        *e26.ARMS,
    ) != inference.ARMS or inference.FEATURES[1:] != e26.SUMMARY_NAMES:
        raise ValueError("Inference constants differ from E26")
    reference, reference_paths = verify_reference(
        args.reference, args.reference_sha256, args.config, lock
    )
    base = e26.json_lock(lock["base"])
    cfg_epi, epi, epi_path = e26.manifest_sources(lock["e21"], base, False)
    cfg_til, til, til_path = e26.manifest_sources(lock["e24"], base, True)
    if (
        cfg_epi["l2_cm5"] != cfg_til["l2_cm5"]
        or epi["pupil_heads_sha256"] != til["pupil_heads_sha256"]
    ):
        raise ValueError(
            "Context runs must share the archived L2 CM5 and epithelial pupil inputs"
        )
    roster = e26.load_reference_roster(base)
    co = e26.load_cohorts(base, roster)
    train_co, val_co = co["train"], co["val"]
    counts = [len(train_co.slides), len(val_co.slides)]
    if counts != base["counts"] or counts != [
        reference["train_slides"],
        reference["validation_slides"],
    ]:
        raise ValueError("Frozen cohort size differs between the lock and reference")
    slides = np.asarray(train_co.slides + val_co.slides)
    records = np.r_[train_co.records, val_co.records]
    target = np.r_[train_co.target, val_co.target]
    family = np.array([e26.canonical_family(s) for s in records])
    folds = np.array([roster[s]["fold"] for s in slides])
    split = np.repeat(("train", "val"), counts)
    train, val = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    width = base["embedding_width"]
    x, count = e26.load_l2(base["l2_cm5_cache"], slides, records, target, split, width)
    cached = np.empty((len(x), len(e26.SUMMARY_NAMES)))
    for name, rows, core_key in (
        ("train", train, "train_core_tiles"),
        ("val", val, "validation_core_tiles"),
    ):
        epi_rows = e26.coverage_rows(epi_path, epi, name)
        til_rows = e26.coverage_rows(til_path, til, name)
        if any(
            run[core_key] != int(count[rows].sum()) for run in (epi, til, reference)
        ):
            raise ValueError("Source context tile totals do not reconcile")
        summaries, _ = e26.join_summaries(
            epi_rows, til_rows, slides[rows], count[rows], (0,)
        )
        cached[rows] = summaries[:, 0]

    epithelial, epi_receipt = get_pupil(
        args.epithelial_pupil,
        cfg_epi["pupil_heads"]["sha256"],
        width,
        epi_path,
        epi,
        "",
    )
    more_epithelial, _ = get_pupil(
        args.epithelial_pupil,
        cfg_til["pupil_heads"]["sha256"],
        width,
        til_path,
        til,
        "",
    )
    for a, b in zip(epithelial, more_epithelial, strict=True):
        np.testing.assert_array_equal(a, b)
    til_pupil, til_receipt = get_pupil(
        args.til_pupil,
        cfg_til["til_pupil_heads"]["sha256"],
        width,
        til_path,
        til,
        "til_",
    )
    expected = archived_predictions(
        reference_paths["predictions.private.csv"], slides, target, records, val
    )
    archived = {name: cached[val, i] for i, name in enumerate(e26.SUMMARY_NAMES)}
    with threadpool_limits(limits=args.workers, user_api="blas"):
        blas = e26.blas_configuration(args.workers)
        parameters, fit_count = fixed_final_parameters(
            x, target, family, folds, train, val, cached
        )
        parameters.update(
            epithelial_pupil_weight=epithelial[0],
            epithelial_pupil_intercept=epithelial[1],
            til_pupil_weight=til_pupil[0],
            til_pupil_intercept=til_pupil[1],
        )
        audit = {}
        details = {
            "scope": "fixed E26 archived-validation fit, exploratory independent-cohort challenger",
            "challenger": inference.TIL_CHALLENGER,
            "training_fit_rows_after_family_purge": fit_count,
            "archived_parity_rows": len(val),
            "fixed_arms": inference.ARMS,
            "source_worker_sha256": lock["worker"]["sha256"],
            "source_input_lock_sha256": file_digest(args.config),
            "source_reference_manifest_sha256": args.reference_sha256,
            "source_reference_predictions_sha256": reference["artifacts"][
                "predictions.private.csv"
            ],
            "source_reference_metrics_sha256": reference["artifacts"]["metrics.csv"],
            "cm5_pooled_mean_source_sha256": base["l2_cm5_cache"]["sha256"],
            "pupils": {
                "fold": 0,
                "epithelial": epi_receipt,
                "constrained_til": til_receipt,
            },
            "feature_order": inference.FEATURES,
            "embedding": {
                "model": "Virchow2",
                "level": 2,
                "width": width,
                "tile_extent_l2_px": 224,
                "stride_l2_px": STRIDE,
                "nominal_spacing_um_per_px": 0.97,
                "membership": "complete existing L2 CM5 archive bag",
                "mean": "arithmetic mean across all archived rows in float64, then cast to float32",
            },
            "recipe": {
                "stage_one": "dot(cached raw mean cast to float64, stage_one_weight) + stage_one_intercept",
                "pupil": "fold zero affine tile score in float64, clipped to [0,1]",
                "weights": "0.25 + 0.75 * clipped learned score, or existing aligned epithelial overlap",
                "summaries": "population mean and standard deviation (ddof 0) across complete CM5 bag",
                "stage_two": "select each arm's columns, subtract matching meta_center and divide by matching meta_scale, then apply its affine head",
                "sign_cutoff": "index score >= 0",
            },
            "verification": audit,
            "atol": ATOL,
            "blas": blas,
        }

        def write(stage):
            path = stage / "parameters.npz"
            np.savez(path, **parameters)
            shutil.copyfile(inference.__file__, stage / "score.py")
            with np.load(path, allow_pickle=False) as frozen:
                replay = inference.score_features(frozen, x[val], archived)
                audit["archived_prediction_max_abs_error_by_arm"] = {
                    arm: enforce_parity(replay[arm], expected[arm], arm)
                    for arm in inference.ARMS
                }
                if args.probe_bag is not None:
                    audit["archived_bag"] = check_one_bag(
                        frozen,
                        args.probe_bag,
                        args.probe_sha256,
                        x[val],
                        archived,
                        expected,
                        count[val],
                    )
            for name, p in reference_paths.items():
                check_file({"path": p, "sha256": reference["artifacts"][name]})

        e26.publish(args.output, details, write)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "reference", "epithelial-pupil", "til-pupil", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--reference-sha256", required=True)
    parser.add_argument("--probe-bag", type=Path)
    parser.add_argument("--probe-sha256")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if (args.probe_bag is None) != (args.probe_sha256 is None):
        parser.error("--probe-bag and --probe-sha256 must be supplied together")
    if args.workers < 1:
        parser.error("--workers must be positive")
    os.umask(0o077)
    export(args)


if __name__ == "__main__":
    main()
