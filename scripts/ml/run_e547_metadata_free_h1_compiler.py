"""Compile and discard two metadata-free H1 affines using original training only."""

import argparse
import json
import os
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import run_e492_nested_optimus_mitosis as e492
from scripts.ml import run_e523_h1_density_exposure as e523
from scripts.ml import run_e526_accession_transfer as e526
from scripts.ml import run_e533_training_head_compiler as e533
from scripts.ml.assemble_e492_train_inputs import BindingError
from scripts.ml.fit_optimus_l1_benchmark import dual_predictions
from scripts.ml.run_e516_cross_scale_density import verify_parity, verify_reference


SCOPE = "original_training_only_metadata_free_h1_compiler"
HEAD_FIELDS = {
    "h1_weights",
    "h1_intercept",
    "h1_fcos_weights",
    "h1_fcos_intercept",
    "h1_fcos_log_density_weight",
}


def compile_heads(h1, target, density, h1_oof, published):
    """Use E533's normalized-ridge parity and compose with the exact E503 affine."""
    h1 = h1.astype(np.float64)
    target = target.astype(np.float64)
    rows = np.arange(len(target))
    direct, dual, intercept, energy = dual_predictions(
        h1 @ h1.T, target, rows, rows, (e492.NORMALIZED_ALPHA,)
    )
    center = h1.mean(axis=0)
    rebuilt_weights = (h1 - center).T @ dual[:, 0] / energy
    rebuilt_intercept = intercept - center @ rebuilt_weights
    weights, published_intercept = published
    direct_h1 = direct[:, 0]
    check = e533.checked_delta
    checks = {
        "rebuilt_h1_affine_max_abs": check(
            h1 @ rebuilt_weights + rebuilt_intercept, direct_h1
        ),
        "published_e503_affine_max_abs": check(
            h1 @ weights + published_intercept, direct_h1
        ),
        "published_e503_weights_max_abs_difference": check(rebuilt_weights, weights),
        "published_e503_intercept_abs_difference": check(
            np.asarray(rebuilt_intercept), np.asarray(published_intercept)
        ),
    }
    ones = np.ones(len(target))
    log_density = np.log1p(density.astype(np.float64))
    oof_design = np.column_stack((ones, h1_oof))
    direct_design = np.column_stack((ones, direct_h1))
    heads = {}
    for arm, include_density in (("h1", False), ("h1_fcos", True)):
        train, reference = oof_design, direct_design
        if include_density:
            train = np.column_stack((train, log_density))
            reference = np.column_stack((reference, log_density))
        beta = e533.ols(train, target)
        heads[f"{arm}_weights"] = beta[1] * weights
        heads[f"{arm}_intercept"] = beta[0] + beta[1] * published_intercept
        prediction = h1 @ heads[f"{arm}_weights"] + heads[f"{arm}_intercept"]
        if include_density:
            heads[f"{arm}_log_density_weight"] = beta[2]
            prediction += beta[2] * log_density
        checks[f"{arm}_direct_affine_max_abs"] = check(prediction, reference @ beta)
    return heads, checks


def checked_packet(folder, heads):
    e533.require(set(heads) == HEAD_FIELDS, "unexpected metadata-free affine fields")
    folder.mkdir(mode=0o700)
    path = folder / "heads.npz"
    with open(
        path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)
    ) as stream:
        np.savez(stream, **heads)
    with np.load(path, allow_pickle=False) as archive:
        e533.require(
            len(archive.files) == len(HEAD_FIELDS)
            and set(archive.files) == HEAD_FIELDS
            and all(
                np.array_equal(archive[name], value) for name, value in heads.items()
            ),
            "disposable affine packet failed round-trip",
        )
    return path.read_bytes()


def run(config, scratch):
    scratch.mkdir(mode=0o700, exist_ok=True)
    e533.require(
        not scratch.is_symlink()
        and scratch.stat().st_mode & 0o077 == 0
        and scratch.stat().st_uid == os.geteuid(),
        "require owner-only compiler scratch",
    )
    lock = e526.binder.load_lock(Path(config["binder"]["lock"]["path"]))
    with TemporaryDirectory(prefix="e547-disposable-", dir=scratch) as work:
        work = Path(work)
        inputs, _, detector_sha = e523.bind_inputs(config, work)
        data, lock_sha = e492.load_inputs(inputs)
        e533.require(lock_sha == e526.binder.LOCK_SHA, "E492 source lock changed")
        reference, witness = verify_reference(Path(config["e492_fit"]), inputs, data)
        original_oof = e526.witness_scores(
            Path(config["e508_lock"]), Path(config["e503_training"]), data
        )
        with threadpool_limits(limits=4, user_api="blas"):
            replay, folds = e492.fit_nested_optimus_mitosis(data)
            oof_proof = e533.oof_receipt(data, replay, reference)
            h1_proof = verify_parity(
                {e526.H1: e533.h1_oof(data)}, {e526.H1: original_oof}, data.ids
            )
            published = e533.verified_published_head(lock)
            packets, receipts = [], []
            for name in ("first", "second"):
                heads, checks = compile_heads(
                    data.features[e526.H1_KEY],
                    data.target,
                    data.density,
                    original_oof,
                    published,
                )
                packet = checked_packet(work / name, heads)
                packets.append(packet)
                receipts.append({"packet_sha256": e533.sha(packet), **checks})
            e533.require(
                packets[0] == packets[1] and receipts[0] == receipts[1],
                "the disposable compiler passes differ",
            )
    return {
        "experiment": "E547",
        "scope": SCOPE,
        "training_slides": len(data.ids),
        "training_families": len(set(data.families)),
        "original_nested_fold_counts": [
            {
                name: value
                for name, value in fold.items()
                if name not in {"formats_fit", "years_fit"}
            }
            for fold in folds
        ],
        "fold_array_sha256": e526.binder.array_digest(data.folds.astype("<i8")),
        "family_order_sha256": e526.canonical_sha(data.families.tolist()),
        "source_witness_sha256": witness
        | {
            "detector_training_numeric_witness": detector_sha,
            "e503_published_manifest": e533.MANIFEST_PIN[1],
            "e503_published_affine": e533.HEAD_PIN[1],
            "e503_training_witness": e526.E503_TRAINING_SHA,
        },
        "e492_original_oof_parity": oof_proof,
        "e503_original_h1_oof_parity": h1_proof,
        "h1_normalized_alpha": e492.NORMALIZED_ALPHA,
        "stacker_inputs": {
            "h1": ["intercept", "h1_oof"],
            "h1_fcos": ["intercept", "h1_oof", "log1p_fcos_density"],
        },
        "compiler_passes": receipts,
        "compiler_packets_byte_identical": True,
        "coefficients_retained": False,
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
    args = parser.parse_args()
    try:
        outcome = run(json.loads(args.config.read_bytes()), args.scratch)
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
    ):
        parser.exit(
            1, "E547 original-training custody, parity or compiler check failed\n"
        )


if __name__ == "__main__":
    main()
