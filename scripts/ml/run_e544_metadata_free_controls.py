"""Replay the original grouped L2 CM5 controls without clinical covariates."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import write_json
from scripts.ml import assemble_e492_train_inputs as binder
from scripts.ml import run_e143_sending_institution_calibration as sender
from scripts.ml.e147_cluster_feature_contract import FOLDS, sealed
from scripts.ml.fit_optimus_l1_benchmark import cross_validation
from scripts.ml.fit_tiling_values_mask_pools import bootstrap_metrics, point_estimates
from scripts.ml.run_e492_nested_optimus_mitosis import contrast_row, directional_signs


RAW, GLOBAL = "raw_l2_cm5_alpha100", "global_calibration"
RAW_WITNESS_SHA = "28d6474b13b96ff4cdf6abfd18615f6d42443720c944dd7bc1d9eee7b2f8af2f"
SCOPE = "original_training_folds_l2_cm5_metadata_free_controls"
EXPECTED = {
    RAW: {"auroc": 0.842294033741577, "index_mae": 0.16516122953750176},
    GLOBAL: {"auroc": 0.8422330431360977, "index_mae": 0.16539024512477765},
}
TOL = 1e-10
DRAWS, SEED = 2000, 20261205


def fit(features, target, folds, families):
    x = features.astype(np.float64)
    gram = x @ x.T
    all_rows = np.arange(len(target))
    # E143 skips fitting offsets for an empty list of eligible institutions.
    domains = np.full(len(target), "")
    partitions = cross_validation(all_rows, folds, families, target)
    if tuple(number for number, *_ in partitions) != FOLDS:
        raise ValueError("The five original folds are required")
    scores = np.full((len(target), 2), np.nan)
    audit = []
    for number, allowed, held in partitions:
        values, effects, inner, added, _ = sender.compare_partition(
            x, gram, target, families, folds, domains, allowed, held, (), {}
        )
        sender.verify_perturbation(
            x,
            gram,
            target,
            families,
            folds,
            domains,
            allowed,
            held,
            (),
            {},
            values,
            effects,
        )
        if effects or np.any(added) or not np.array_equal(values[:, 1], values[:, 2]):
            raise ValueError("The score with the sending offset omitted changed")
        scores[held] = values[:, :2]
        audit.append(
            {
                "fold": number,
                "fit_rows": len(allowed),
                "held_rows": len(held),
                "family_purge_rows": len(target) - len(allowed) - len(held),
                "inner_folds": inner,
            }
        )
    if not np.isfinite(scores).all():
        raise ValueError("The grouped fit omitted a finite score")
    return dict(zip((RAW, GLOBAL), scores.T, strict=True)), audit


def raw_witness_error(path, ids, folds, replay):
    with np.load(sealed(path, RAW_WITNESS_SHA), allow_pickle=False) as archive:
        archived = archive[RAW]
        if (
            not np.array_equal(ids, archive["ids"])
            or not np.array_equal(folds, archive["folds"])
            or archived.shape != replay.shape
            or not np.isfinite(archived).all()
        ):
            raise ValueError("The verified E492 raw training witness changed")
    error = float(np.max(np.abs(archived - replay)))
    if error > TOL:
        raise ValueError("The raw fit failed rowwise parity with the E492 witness")
    return error


def aggregate(target, families, predictions, *, draws_count=DRAWS):
    draws = sender.stratified_record_draws(target >= 0, families, draws_count, SEED)
    points = {arm: point_estimates(target, score) for arm, score in predictions.items()}
    boot = {
        arm: bootstrap_metrics(target, score, draws)
        for arm, score in predictions.items()
    }
    contrast = contrast_row(
        "primary",
        "difference",
        GLOBAL,
        RAW,
        {GLOBAL: 1, RAW: -1},
        points,
        boot,
        directional_signs(target, predictions[RAW], predictions[GLOBAL]),
    )
    return points, contrast


def run(config):
    sources = {key: Path(path) for key, path in config["sources"].items()}
    lock = binder.load_lock(Path(config["source_lock"]))
    arrays = binder.incumbent(
        sources["roster"], sources["l2-pool"], sources["mapping"], lock
    )
    families = np.array([binder.canonical_family(s) for s in arrays["records"]])
    with threadpool_limits(limits=4, user_api="blas"):
        predictions, audits = fit(
            arrays["l2"], arrays["target"], arrays["folds"], families
        )
        raw_error = raw_witness_error(
            sources["raw-witness"], arrays["ids"], arrays["folds"], predictions[RAW]
        )
        metrics, contrast = aggregate(arrays["target"], families, predictions)
    endpoint_error = {
        arm: {key: abs(metrics[arm][key] - value) for key, value in expected.items()}
        for arm, expected in EXPECTED.items()
    }
    if any(error > TOL for arm in endpoint_error.values() for error in arm.values()):
        raise ValueError("The published grouped control endpoints failed parity")
    return {
        "experiment": "E544",
        "scope": SCOPE,
        "rows": len(families),
        "normalized_families": len(set(families)),
        "fit_audits": audits,
        "held_and_purged_label_perturbation_exact": True,
        "arm_metrics": metrics,
        "paired_global_minus_raw": contrast,
        "paired_family_bootstraps": DRAWS,
        "paired_family_bootstrap_seed": SEED,
        "equivalent_controls": {"E130": RAW, "E143": GLOBAL, "E289": GLOBAL},
        "raw_e492_rowwise_max_absolute_difference": raw_error,
        "published_endpoint_absolute_difference": endpoint_error,
        "source_lock_sha256": binder.LOCK_SHA,
        "raw_training_witness_sha256": RAW_WITNESS_SHA,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = run(json.loads(args.config.read_bytes()))
        write_json(args.output, result)
    except Exception as error:
        raise SystemExit(f"E544 replay failed ({type(error).__name__})") from None
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
