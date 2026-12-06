"""Freeze the E492-comparable three-head protocol on original training rows."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.assemble_e492_train_inputs import (
    LOCK_SHA,
    detector,
    incumbent,
    l1_features,
    load_lock,
)
from scripts.ml.audit_h1_reference_followups import (
    E492_FIT,
    E492_MANIFEST,
    E503_MANIFEST,
    verified_document,
    verified_predictions,
)
from scripts.ml.e147_cluster_feature_contract import sealed
from scripts.ml.fit_optimus_l1_benchmark import cross_validation
from scripts.ml.freeze_e503_h1_reference import TOL, affine
from scripts.ml.run_e492_nested_optimus_mitosis import (
    ARMS,
    INCUMBENT,
    INCUMBENT_ALPHA,
    NORMALIZED_ALPHA,
    OPTIMUS,
    base_scores,
    fit_nested_optimus_mitosis,
    stacker_inputs,
    training_arrays,
    verify_incumbent,
)
from scripts.ml.run_l2_cm5_assay_weighting import fit_weighted


ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "outputs/mask-error-driven-loop-20261205/e492-training-source-lock.json"
E503 = ROOT / "outputs/h1-reference-review-20261206/e503/manifest.json"
E491_THRESHOLD = 0.155319934171661
EXPECTED_ANSWERS = 662
DENSITY = OPTIMUS + "_mitosis"
THREE_ARMS = (INCUMBENT, OPTIMUS, DENSITY)


def fixed_margin(scores, desired):
    """Use the smallest retained margin, keeping every exact boundary tie."""
    margin = np.abs(scores)
    threshold = float(
        np.partition(margin, len(margin) - desired)[len(margin) - desired]
    )
    if int((margin >= threshold).sum()) != desired:
        raise ValueError("An exact boundary tie prevents the frozen coverage match")
    return threshold


def freeze(config_path, l2_path, detector_path, e492_scores, e503_head, output):
    if (
        output.exists()
        or output.is_symlink()
        or not output.parent.is_dir()
        or output.parent.is_symlink()
        or output.parent.stat().st_mode & 0o077
        or output.parent.stat().st_uid != os.geteuid()
    ):
        raise ValueError("Use a new child in an owner-only output directory")
    config = json.loads(config_path.read_bytes())
    lock = load_lock(LOCK)
    roster = sealed(
        Path(config["reference_roster"]["path"]), lock["original_roster_sha256"]
    )
    mapping = sealed(
        Path(config["data_mapping"]["path"]), lock["original_mapping_sha256"]
    )
    l2_path = sealed(l2_path, lock["original_l2_pooled_sha256"])
    values = incumbent(roster, l2_path, mapping, lock)
    values.update(
        l1_features(
            Path(config["cm5_pool"]["pool"]["path"]),
            Path(config["cm5_pool"]["pool_manifest"]["path"]),
            roster,
            values,
            lock,
        )
    )
    values["density"] = detector(values["ids"], lock, detector_path)
    data = training_arrays(values, production=True)
    published = verified_predictions(
        E492_FIT / "manifest.json",
        E492_MANIFEST,
        e492_scores,
        data.ids,
        data.folds,
        ARMS,
    )
    reproduction, _ = fit_nested_optimus_mitosis(data)
    deltas = {
        arm: float(np.max(np.abs(reproduction[arm] - published[arm])))
        for arm in THREE_ARMS
    }
    if any(delta > TOL for delta in deltas.values()) or any(
        not np.array_equal(reproduction[arm] >= 0, published[arm] >= 0)
        for arm in THREE_ARMS
    ):
        raise ValueError("Frozen arms must reproduce the published grouped E492 scores")
    incumbent_parity = verify_incumbent(data.ids, reproduction[INCUMBENT])

    h1 = data.features["l1_optimus_1"].astype(np.float64)
    l2 = data.features["l2"].astype(np.float64)
    gram = h1 @ h1.T
    rows = np.arange(len(data.ids))
    h1_oof = np.full(len(rows), np.nan)
    for _, fit, held in cross_validation(rows, data.folds, data.families, data.target):
        h1_oof[held] = base_scores("l1_optimus_1", h1, gram, data.target, fit, held)
    fmt, years = np.unique(data.formats), np.unique(data.years)
    stack = stacker_inputs(h1_oof, data.formats, data.years, fmt, years)
    stack_plus = np.column_stack((stack, np.log1p(data.density)))
    terms = []
    for design in (stack, stack_plus):
        coef, _, rank, _ = np.linalg.lstsq(design, data.target, rcond=None)
        if rank != design.shape[1] or not np.isfinite(coef).all():
            raise ValueError("Degenerate final training-only stacker design")
        terms.append(coef)

    _, checked_h1, checked_bias, energy, affine_delta = affine(
        h1, data.target, gram, rows, rows
    )
    e503_fit = verified_document(E503, E503_MANIFEST)
    e503_head = sealed(e503_head, e503_fit["artifacts"]["reference-head.npz"])
    with np.load(e503_head, allow_pickle=False) as frozen:
        h1_weights, h1_bias = frozen["weights"], float(frozen["intercept"])
    base_delta = float(
        np.max(np.abs(h1 @ (checked_h1 - h1_weights) + checked_bias - h1_bias))
    )
    if base_delta > TOL:
        raise ValueError("The final H1 base does not match the frozen E503 head")
    l2_weights, l2_bias = fit_weighted(l2, l2 @ l2.T, data.target, np.ones(len(rows)))

    n = int((np.abs(published[INCUMBENT]) >= E491_THRESHOLD).sum())
    if n != EXPECTED_ANSWERS:
        raise ValueError(
            "The original E491 threshold no longer gives the pinned coverage"
        )
    margins = {INCUMBENT: E491_THRESHOLD} | {
        arm: fixed_margin(published[arm], n) for arm in (OPTIMUS, DENSITY)
    }
    strong = data.target <= -0.30
    with TemporaryDirectory(prefix=".e511-", dir=output.parent) as temp:
        stage = Path(temp) / "ready"
        stage.mkdir(mode=0o700)
        heads = stage / "three-arm-heads.npz"
        np.savez(
            heads,
            l2_weights=l2_weights,
            l2_intercept=np.float64(l2_bias),
            h1_weights=h1_weights,
            h1_intercept=np.float64(h1_bias),
            no_density_stack=terms[0],
            density_stack=terms[1],
            format_levels=fmt,
            year_levels=years,
        )
        metadata = {
            "experiment": "E511",
            "scope": "development_training_only_head_freeze",
            "training_slides": len(rows),
            "training_families": len(set(data.families)),
            "test_rows_opened": 0,
            "external_rows_opened": 0,
            "alpha_l2_raw": INCUMBENT_ALPHA,
            "alpha_h1_normalized": NORMALIZED_ALPHA,
            "h1_centered_training_energy": energy,
            "h1_affine_verification_max_abs": affine_delta,
            "h1_affine_vs_frozen_E503_max_abs": base_delta,
            "oof_reproduction_max_abs_by_arm": deltas,
            "e130_attestation": incumbent_parity,
            "format_indicator_levels": fmt.tolist(),
            "year_indicator_levels": years.tolist(),
            "unseen_format_or_year": "All-zero indicator block, per E492 encoding; disclose its use.",
            "stack_coefficient_order_without_density": [
                "intercept",
                "h1_alpha1_base",
                *[f"format={x}" for x in fmt[1:]],
                *[f"accession_year={x}" for x in years[1:]],
            ],
            "stack_density_final_term": "log1p(strict score >0.548 in-tumor count / sampled tumor mm2)",
            "selection_thresholds": {
                "target_answered_training_oof": n,
                "absolute_score_thresholds": margins,
                "tie_rule": "Accept all equality at the boundary; no development boundary tie changed the target count.",
            },
            "diagnostic_oof_strong_high_risk_misses": {
                arm: int((strong & (published[arm] >= 0)).sum()) for arm in THREE_ARMS
            },
            "diagnostic_oof_strong_high_risk_denominator": int(strong.sum()),
            "sources": {
                "training_lock_sha256": LOCK_SHA,
                "e492_manifest_sha256": E492_MANIFEST,
                "e492_oof_sha256": file_digest(e492_scores),
                "e503_manifest_sha256": E503_MANIFEST,
                "e503_head_sha256": file_digest(e503_head),
            },
            "head_bundle_sha256": file_digest(heads),
            "worker_sha256": file_digest(Path(__file__)),
        }
        write_json(stage / "manifest.json", metadata)
        for path in stage.iterdir():
            path.chmod(0o600)
        stage.rename(output)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "config",
        "l2-pool",
        "detector-summary",
        "e492-oof",
        "e503-head",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    with threadpool_limits(limits=4, user_api="blas"):
        result = freeze(
            args.config,
            args.l2_pool,
            args.detector_summary,
            args.e492_oof,
            args.e503_head,
            args.output,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
