"""Freeze the E90 H-optimus-1 reference on the sealed development cohort."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest, load_membership, write_json
from scripts.ml.e147_cluster_feature_contract import sealed
from scripts.ml.fit_e498_l1_cm5_feature_fusion import (
    E90_METRICS,
    E90_METRICS_SHA,
    H1,
    load_training,
)
from scripts.ml.fit_magnification_mask_screen import write_rows
from scripts.ml.fit_optimus_l1_benchmark import (
    cross_validation,
    dual_predictions,
    load_pool,
    purged_indices,
)
from scripts.ml.fit_tiling_values_mask_pools import point_estimates
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.record_families import canonical_family


ALPHA = np.array([1.0], dtype=np.float64)
TOL = 1e-10
FUSION_MANIFEST = Path(
    "outputs/mask-error-driven-loop-20261205/e498-l1-feature-fusion/"
    "local-results/manifest.json"
)
FUSION_MANIFEST_SHA = "6599d983d183e22131e868f625e8726864baef1752f4a53f2918756abd6f16f9"


def affine(x, target, gram, fit, assess):
    scores, coefficients, intercept, energy = dual_predictions(
        gram, target, fit, assess, ALPHA
    )
    center = x[fit].mean(axis=0)
    weights = (x[fit] - center).T @ coefficients[:, 0] / energy
    bias = float(intercept - center @ weights)
    delta = float(np.max(np.abs(x[assess] @ weights + bias - scores[:, 0])))
    if delta > TOL:
        raise ValueError("Affine head does not reproduce the exact dual scores")
    return scores[:, 0], weights, bias, energy, delta


def published_parity(scopes):
    with sealed(E90_METRICS, E90_METRICS_SHA).open(newline="") as stream:
        rows = {
            row["scope"]: row
            for row in csv.DictReader(stream)
            if row["method"] == "fixed"
            and row["group"] == "cm5"
            and row["encoder"] == H1
        }
    deltas = {}
    for scope, y, score in scopes:
        current = point_estimates(y, score)
        error = max(
            abs(value - float(rows[scope][name])) for name, value in current.items()
        )
        if error > TOL:
            raise ValueError(f"Reference metrics do not reproduce the E90 {scope} row")
        deltas[scope] = error
    return deltas


def freeze(config_path, exact_oof, protected_output):
    if protected_output.exists() or not protected_output.parent.is_dir():
        raise ValueError("Supply an unused destination under an owner-only parent")
    if protected_output.parent.stat().st_mode & 0o077:
        raise ValueError("The output parent must be owner-only")
    config = json.loads(config_path.read_bytes())
    train_ids, train_families, train_folds, train_target, features = load_training(
        config
    )
    roster = load_reference_roster(config)
    mapping = load_membership(Path(config["data_mapping"]["path"]), labels="dev")
    ids = np.asarray(sorted(roster))
    splits = np.asarray([roster[s]["split"] for s in ids])
    records = np.asarray([roster[s]["record_num"] for s in ids])
    if set(splits) != {"train", "val"} or any(
        (mapping[s].split, mapping[s].record_num) != (split, record)
        or mapping[s].target is None
        for s, split, record in zip(ids, splits, records, strict=True)
    ):
        raise ValueError("The E90 roster and exact development mapping disagree")
    target = np.asarray([mapping[s].target for s in ids], dtype=np.float64)
    folds = np.asarray([roster[s]["fold"] for s in ids])
    families = np.asarray([canonical_family(record) for record in records])
    train, val = (np.flatnonzero(splits == name) for name in ("train", "val"))
    matrices, counts = load_pool(
        config["cm5_pool"], "cm5", roster, config["reference_roster"]["sha256"]
    )
    for original, sealed_train in zip(
        (ids[train], families[train], folds[train], target[train], matrices[H1][train]),
        (train_ids, train_families, train_folds, train_target, features[0]),
        strict=True,
    ):
        if not np.array_equal(original, sealed_train):
            raise ValueError(
                "Development extraction differs from the canonical training input"
            )
    x = matrices[H1].astype(np.float64)
    gram = x @ x.T
    oof = np.full(len(ids), np.nan)
    ledger = []
    for fold, fit, assess in cross_validation(train, folds, families, target):
        oof[assess] = dual_predictions(gram, target, fit, assess, ALPHA)[0][:, 0]
        ledger.append(
            {"fold": fold, "fitting_slides": len(fit), "held_slides": len(assess)}
        )
    fusion = json.loads(sealed(FUSION_MANIFEST, FUSION_MANIFEST_SHA).read_bytes())
    with np.load(
        sealed(exact_oof, fusion["artifacts"]["predictions.private.npz"]),
        allow_pickle=False,
    ) as data:
        if not np.array_equal(data["ids"], train_ids) or not np.array_equal(
            data["folds"], train_folds
        ):
            raise ValueError("Independent E498 reference rows or folds differ")
        oof_delta = float(np.max(np.abs(oof[train] - data[H1])))
        if not np.isfinite(oof_delta) or oof_delta > TOL:
            raise ValueError(
                "Per-slide training OOF scores differ from the E90 reference replay"
            )
    archive_fit = purged_indices(families, train, val)
    archive_score, _, _, _, archive_delta = affine(x, target, gram, archive_fit, val)
    _, weights, intercept, energy, deployment_delta = affine(
        x, target, gram, train, train
    )
    scopes = (
        ("train_oof", target[train], oof[train]),
        ("val", target[val], archive_score),
    )
    e90_deltas = published_parity(scopes)

    with TemporaryDirectory(prefix=".e503-", dir=protected_output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        np.savez(
            stage / "reference-head.npz",
            weights=weights,
            intercept=np.float64(intercept),
        )
        np.savez_compressed(
            stage / "predictions.private.npz",
            ids=ids,
            families=families,
            folds=folds,
            splits=splits,
            target=target,
            scores=np.where(splits == "train", oof, np.nan),
            archive_ids=ids[val],
            archive_scores=archive_score,
        )
        write_rows(
            stage / "metrics.csv",
            [
                {"scope": scope, "slides": len(y), **point_estimates(y, score)}
                for scope, y, score in scopes
            ],
        )
        write_rows(stage / "folds.csv", ledger)
        write_json(
            stage / "manifest.json",
            {
                "experiment": "E503",
                "encoder": H1,
                "scale": "L1",
                "mask": "CM5",
                "feature": "mean_of_raw_L1_CM5_embeddings",
                "normalized_ridge_alpha": float(ALPHA[0]),
                "embedding_width": int(weights.size),
                "deployment_fit_slides": len(train),
                "development_training_families": len(set(train_families)),
                "archive_evaluation_fit_slides": len(archive_fit),
                "archive_evaluation_slides": len(val),
                "deployment_centered_feature_energy": energy,
                "train_oof_rowwise_parity_vs_e498_max_abs": oof_delta,
                "point_metric_max_abs_delta_vs_e90": e90_deltas,
                "deployment_affine_dual_max_abs_delta": deployment_delta,
                "archived_affine_dual_max_abs_delta": archive_delta,
                "prediction_zero_cutoff": 0.0,
                "test_rows_opened": 0,
                "pool_source_sha256": config["cm5_pool"]["pool"]["sha256"],
                "pool_receipt_sha256": config["cm5_pool"]["pool_manifest"]["sha256"],
                "roster_sha256": config["reference_roster"]["sha256"],
                "mapping_sha256": config["data_mapping"]["sha256"],
                "e498_parity_manifest_sha256": FUSION_MANIFEST_SHA,
                "training_tiles": int(counts[train].sum()),
                "artifacts": {p.name: file_digest(p) for p in sorted(stage.iterdir())},
            },
        )
        stage.rename(protected_output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--exact-oof", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    with threadpool_limits(limits=4, user_api="blas"):
        freeze(args.config, args.exact_oof, args.output)
    print(
        json.dumps(
            {
                "status": "frozen",
                "manifest_sha256": file_digest(args.output / "manifest.json"),
            }
        )
    )


if __name__ == "__main__":
    main()
