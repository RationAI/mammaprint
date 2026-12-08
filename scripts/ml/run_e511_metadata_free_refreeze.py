"""Freeze metadata-free E511 heads on original training data and retain them privately."""

import argparse
import json
import os
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml import run_e492_nested_optimus_mitosis as e492
from scripts.ml import run_e523_h1_density_exposure as e523
from scripts.ml import run_e526_accession_transfer as e526
from scripts.ml import run_e533_training_head_compiler as e533
from scripts.ml import run_e542_metadata_ablation as e542
from scripts.ml import run_e547_metadata_free_h1_compiler as e547
from scripts.ml.assemble_e492_train_inputs import BindingError
from scripts.ml.evaluate_e511_three_arm_endpoints import (
    ARMS,
    DENSITY,
    FROZEN_ABSOLUTE_CUTOFFS,
    NOMINAL_ANSWER_NUMERATOR,
)
from scripts.ml.fit_tiling_values_mask_pools import point_estimates
from scripts.ml.run_e492_protected_fit import FitStageError
from scripts.ml.run_e516_cross_scale_density import verify_parity, verify_reference
from scripts.ml.run_l2_cm5_assay_weighting import ALPHA as L2_ALPHA
from scripts.ml.run_l2_cm5_assay_weighting import fit_weighted


SCOPE = "development_training_only_metadata_free_head_freeze"
E547_PACKET_SHA256 = "0f0998402d55e6b9925d21f50dd8c571989b847dc5c2d0ae65342b285ea25128"
INCUMBENT, OPTIMUS = ARMS[0], ARMS[1]
HEAD_FIELDS = (
    "l2_weights",
    "l2_intercept",
    "h1_weights",
    "h1_intercept",
    "h1_fcos_weights",
    "h1_fcos_intercept",
    "h1_fcos_log_density_weight",
)
ARM_LABELS = {
    INCUMBENT: "Raw L2 CM5 ridge alpha 100",
    OPTIMUS: "H-optimus-1 L1 CM5 ridge with intercept and H1 base only",
    DENSITY: "Same stacker plus log1p FCOS in-tumour density per sampled cancer mm2",
}


def fixed_margin(scores, desired):
    """Use the smallest retained margin and refuse a tie across the boundary."""
    margin = np.abs(scores)
    if not 0 < desired < len(margin):
        raise ValueError("Impossible frozen answer count")
    threshold = float(
        np.partition(margin, len(margin) - desired)[len(margin) - desired]
    )
    if int((margin >= threshold).sum()) != desired:
        raise ValueError("An exact boundary tie prevents the frozen coverage match")
    return threshold


def compile_l2(l2, target):
    """Fit the raw L2 head and check it against the direct centred ridge."""
    n = len(target)
    weights, intercept = fit_weighted(l2, l2 @ l2.T, target, np.ones(n))
    centred = l2 - l2.mean(axis=0)
    kernel = centred @ centred.T
    direct = (
        kernel @ np.linalg.solve(kernel + L2_ALPHA * np.eye(n), target - target.mean())
        + target.mean()
    )
    delta = e533.checked_delta(l2 @ weights + intercept, direct)
    return weights, np.float64(intercept), delta


def compile_all(data, original_oof, published):
    target = data.target.astype(np.float64)
    l2_weights, l2_intercept, l2_delta = compile_l2(
        data.features["l2"].astype(np.float64), target
    )
    heads, checks = e547.compile_heads(
        data.features[e526.H1_KEY], target, data.density, original_oof, published
    )
    heads = {"l2_weights": l2_weights, "l2_intercept": l2_intercept} | heads
    e533.require(set(heads) == set(HEAD_FIELDS), "unexpected metadata-free head fields")
    return heads, checks | {"l2_direct_affine_max_abs": l2_delta}


def verify_e547_packet(heads, folder):
    """Require the H1 heads to be byte-identical to the verified E547 packet."""
    packet = e547.checked_packet(
        folder, {k: v for k, v in heads.items() if k in e547.HEAD_FIELDS}
    )
    e533.require(
        e533.sha(packet) == E547_PACKET_SHA256,
        "the metadata-free H1 heads differ from the verified E547 packet",
    )
    return E547_PACKET_SHA256


def frozen_thresholds(oof, answers=NOMINAL_ANSWER_NUMERATOR):
    """Original L2 cutoff plus matched-coverage margins for the metadata-free stackers."""
    return {INCUMBENT: FROZEN_ABSOLUTE_CUTOFFS[INCUMBENT]} | {
        arm: fixed_margin(oof[arm], answers) for arm in (OPTIMUS, DENSITY)
    }


def write_freeze(output, heads, metadata):
    """Stage heads and manifest privately, then rename them into a new directory."""
    if os.path.lexists(output) or not output.parent.is_dir():
        raise ValueError("Use a new child of an existing protected directory")
    with TemporaryDirectory(prefix=".e511-mf-", dir=output.parent) as temp:
        stage = Path(temp) / "ready"
        stage.mkdir(mode=0o700)
        bundle = stage / "three-arm-heads.npz"
        with open(
            bundle, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)
        ) as stream:
            np.savez(stream, **heads)
        with np.load(bundle, allow_pickle=False) as archive:
            e533.require(
                set(archive.files) == set(HEAD_FIELDS)
                and all(np.array_equal(archive[k], v) for k, v in heads.items()),
                "retained head bundle failed round-trip",
            )
        manifest = metadata | {"head_bundle_sha256": file_digest(bundle)}
        write_json(stage / "manifest.json", manifest)
        for path in stage.iterdir():
            path.chmod(0o600)
        stage.rename(output)
    return manifest, file_digest(output / "manifest.json")


def run(config, scratch, output):
    scratch.mkdir(mode=0o700, exist_ok=True)
    e533.require(
        not scratch.is_symlink()
        and scratch.stat().st_mode & 0o077 == 0
        and scratch.stat().st_uid == os.geteuid(),
        "require owner-only freeze scratch",
    )
    e533.require(not os.path.lexists(output), "the freeze directory already exists")
    lock = e526.binder.load_lock(Path(config["binder"]["lock"]["path"]))
    with TemporaryDirectory(prefix="e511-mf-", dir=scratch) as work:
        work = Path(work)
        inputs, _, detector_sha = e523.bind_inputs(config, work)
        data, lock_sha = e492.load_inputs(inputs)
        e533.require(lock_sha == e526.binder.LOCK_SHA, "E492 source lock changed")
        reference, witness = verify_reference(Path(config["e492_fit"]), inputs, data)
        original_oof = e526.witness_scores(
            Path(config["e508_lock"]), Path(config["e503_training"]), data
        )
        with threadpool_limits(limits=4, user_api="blas"):
            ablation, _, _ = e542.fit_ablation(data, include_policy=False)
            replay = {
                INCUMBENT: ablation[INCUMBENT],
                OPTIMUS: ablation[e542.model(OPTIMUS, "both")],
                DENSITY: ablation[e542.model(DENSITY, "both")],
            }
            oof_proof = e533.oof_receipt(data, replay, reference)
            h1_proof = verify_parity(
                {e526.H1: e533.h1_oof(data)}, {e526.H1: original_oof}, data.ids
            )
            free_oof = {
                INCUMBENT: reference[INCUMBENT],
                OPTIMUS: ablation[e542.model(OPTIMUS, "neither")],
                DENSITY: ablation[e542.model(DENSITY, "neither")],
            }
            e533.require(
                all(np.isfinite(v).all() for v in free_oof.values()),
                "metadata-free OOF scores are incomplete",
            )
            thresholds = frozen_thresholds(free_oof)
            published = e533.verified_published_head(lock)
            first, checks = compile_all(data, original_oof, published)
            second, _ = compile_all(data, original_oof, published)
            e533.require(
                all(np.array_equal(first[k], second[k]) for k in HEAD_FIELDS),
                "the two compiler passes differ",
            )
            packet_sha = verify_e547_packet(first, work / "e547-packet")
            strong = data.target <= -0.30
            metadata = {
                "experiment": "E511",
                "scope": SCOPE,
                "metadata_inputs": "none",
                "training_slides": len(data.ids),
                "training_families": len(set(data.families)),
                "test_rows_opened": 0,
                "external_rows_opened": 0,
                "alpha_l2_raw": L2_ALPHA,
                "alpha_h1_normalized": e492.NORMALIZED_ALPHA,
                "arm_labels": ARM_LABELS,
                "head_fields": list(HEAD_FIELDS),
                "feature_fields": ["ids", "l2", "h1", "density"],
                "stack_density_term": "log1p(strict score >0.548 in-tumour count / sampled tumour mm2)",
                "selection_thresholds": {
                    "target_answered_training_oof": NOMINAL_ANSWER_NUMERATOR,
                    "absolute_score_thresholds": thresholds,
                    "source": "L2 keeps the original E491 cutoff. The two stackers use the smallest margin of the metadata-free nested E542 training OOF scores that keeps the same 662 answers.",
                },
                "compiler_checks": checks,
                "e547_h1_packet_sha256": packet_sha,
                "metadata_free_oof_point_estimates": {
                    arm: point_estimates(data.target, free_oof[arm]) for arm in ARMS
                },
                "diagnostic_oof_strong_high_risk_misses": {
                    arm: int((strong & (free_oof[arm] >= 0)).sum()) for arm in ARMS
                },
                "diagnostic_oof_strong_high_risk_denominator": int(strong.sum()),
                "sources": {
                    "training_lock_sha256": e526.binder.LOCK_SHA,
                    "e503_manifest_sha256": e533.MANIFEST_PIN[1],
                    "e503_head_sha256": e533.HEAD_PIN[1],
                    "e503_training_witness_sha256": e526.E503_TRAINING_SHA,
                    "detector_training_numeric_witness_sha256": detector_sha,
                },
                "worker_sha256": file_digest(Path(__file__)),
            }
            manifest, manifest_sha = write_freeze(output, first, metadata)
    return {
        "experiment": "E511",
        "scope": SCOPE,
        "training_slides": manifest["training_slides"],
        "training_families": manifest["training_families"],
        "manifest_sha256": manifest_sha,
        "head_bundle_sha256": manifest["head_bundle_sha256"],
        "absolute_score_thresholds": thresholds,
        "e492_original_oof_parity": oof_proof,
        "e503_original_h1_oof_parity": h1_proof,
        "source_witness_sha256": witness
        | {
            "detector_training_numeric_witness": detector_sha,
            "e503_published_manifest": e533.MANIFEST_PIN[1],
            "e503_published_affine": e533.HEAD_PIN[1],
            "e503_training_witness": e526.E503_TRAINING_SHA,
        },
        "compiler_checks": checks,
        "coefficients_in_output": False,
        "case_level_outputs": False,
        "archive_feature_values_decoded": False,
        "historical_test_values_decoded": False,
        "independent_cases_scored": False,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_bytes())
        outcome = run(config, args.scratch, args.output)
        print(json.dumps(outcome, allow_nan=False, sort_keys=True), flush=True)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        ArithmeticError,
        np.linalg.LinAlgError,
        HTTPException,
        BindingError,
        FitStageError,
    ):
        parser.exit(
            1, "E511 metadata-free custody, parity, freeze or write check failed\n"
        )


if __name__ == "__main__":
    main()
