"""Verify a new disposable derivation of the three fixed E511 recipes."""

import argparse
import hashlib
import io
import json
import os
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import run_e492_nested_optimus_mitosis as e492
from scripts.ml import run_e523_h1_density_exposure as e523
from scripts.ml import run_e526_accession_transfer as e526
from scripts.ml.evaluate_e511_three_arm_endpoints import (
    ARMS,
    FROZEN_ABSOLUTE_CUTOFFS,
    NOMINAL_ANSWER_NUMERATOR,
    fixed_coverage_mask,
)
from scripts.ml.fit_optimus_l1_benchmark import dual_predictions
from scripts.ml.fit_tiling_values_mask_pools import point_estimates
from scripts.ml.run_e516_cross_scale_density import verify_parity, verify_reference
from scripts.ml.run_l2_cm5_assay_weighting import ALPHA as L2_ALPHA
from scripts.ml.run_l2_cm5_assay_weighting import fit_weighted


SCOPE = "prospective_original_training_only_recipe_compiler"
RUN = "6ccdfbca0ba34b558db641a4024b3d5b"
HOST = "mlflow-s3.rationai-mlflow"
MANIFEST_PIN = (1660, e526.E503_MANIFEST_SHA)
HEAD_PIN = (12814, "5a03d9010f1337f6194adf098e5270d50835760b7300e784232b000c29ee0d43")
PINS = {"manifest.json": MANIFEST_PIN, "reference-head.npz": HEAD_PIN}
PARITY_ATOL = 1e-10
HEAD_FIELDS = {
    "l2_weights",
    "l2_intercept",
    "h1_weights",
    "h1_intercept",
    "no_density_stack",
    "density_stack",
    "format_levels",
    "year_levels",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def fetch_published(name):
    size, expected_sha = PINS[name]
    path = f"/api/2.0/mlflow-artifacts/artifacts/3/{RUN}/artifacts/{name}"
    connection = HTTPConnection(HOST, timeout=30)
    try:
        connection.request("GET", path, headers={"Accept-Encoding": "identity"})
        with connection.getresponse() as response:
            length = response.headers.get_all("Content-Length")
            coding = response.headers.get_all("Transfer-Encoding")
            require(
                response.status == 200
                and response.headers.get_all("Content-Encoding") in (None, ["identity"])
                and (
                    (length == [str(size)] and coding is None)
                    or (length is None and coding == ["chunked"] and response.chunked)
                )
                and response.headers.get_content_type()
                in {
                    "application/json",
                    "application/octet-stream",
                    "application/zip",
                    "application/x-npz",
                    "text/plain",
                },
                "E503 publication transport differs from reviewed scope",
            )
            raw = response.read(size + 1)
    finally:
        connection.close()
    require(
        len(raw) == size and sha(raw) == expected_sha, "E503 publication pin differs"
    )
    return raw


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def verified_published_head(lock, fetch=fetch_published):
    raw = fetch("manifest.json")
    require((len(raw), sha(raw)) == MANIFEST_PIN, "E503 manifest pin differs")
    doc = json.loads(raw)
    expected = {
        "experiment": "E503",
        "encoder": "h_optimus_1",
        "scale": "L1",
        "mask": "CM5",
        "embedding_width": 1536,
        "normalized_ridge_alpha": 1.0,
        "deployment_fit_slides": 1428,
        "development_training_families": 1413,
        "test_rows_opened": 0,
        "pool_source_sha256": lock["e90_cm5_pool_sha256"],
        "pool_receipt_sha256": lock["e90_cm5_manifest_sha256"],
        "roster_sha256": lock["original_roster_sha256"],
        "mapping_sha256": lock["original_mapping_sha256"],
    }
    require(
        all(doc.get(k) == v for k, v in expected.items())
        and doc["artifacts"]["reference-head.npz"] == HEAD_PIN[1],
        "E503 deployment head does not share the exact training lineage",
    )
    raw_head = fetch("reference-head.npz")
    require((len(raw_head), sha(raw_head)) == HEAD_PIN, "E503 head pin differs")
    with np.load(io.BytesIO(raw_head), allow_pickle=False) as archive:
        require(
            sorted(archive.files) == ["intercept", "weights"],
            "unexpected E503 head fields",
        )
        weights, intercept = archive["weights"], archive["intercept"]
    require(
        weights.shape == (1536,)
        and intercept.shape == ()
        and weights.dtype == intercept.dtype == np.dtype("<f8")
        and np.isfinite(weights).all()
        and np.isfinite(intercept),
        "unexpected E503 affine schema",
    )
    return weights, intercept


def checked_delta(actual, expected):
    require(
        actual.shape == expected.shape
        and np.isfinite(actual).all()
        and np.isfinite(expected).all()
        and np.allclose(actual, expected, rtol=0, atol=PARITY_ATOL),
        "fixed numerical comparator differs",
    )
    return float(np.max(np.abs(actual - expected)))


def cutoff_receipt(new, old, ids, cutoff, *, desired=NOMINAL_ANSWER_NUMERATOR):
    orig = np.abs(old)
    replayed = np.abs(new)
    require(0 < desired < len(orig), "impossible frozen coverage")
    expected = orig >= cutoff
    order = np.argsort(orig, kind="stable")
    ref_boundary = float(orig[order[-desired]])
    require(
        int(expected.sum()) == desired
        and orig[order[-desired - 1]] < ref_boundary
        and int((orig == cutoff).sum()) <= 1,
        "published numerical threshold misses exact no-tie coverage",
    )
    replay_order = np.argsort(replayed, kind="stable")
    replay_boundary = float(replayed[replay_order[-desired]])
    require(
        replayed[replay_order[-desired - 1]] < replay_boundary
        and abs(replay_boundary - ref_boundary) <= PARITY_ATOL
        and np.array_equal(replayed >= replay_boundary, expected),
        "replayed ranking membership differs from the frozen numeric mask",
    )
    literal_disagreement = (replayed >= cutoff) != expected
    require(
        int(literal_disagreement.sum()) <= 1
        and not np.any(
            literal_disagreement
            & ((orig != cutoff) | (np.abs(replayed - cutoff) > PARITY_ATOL))
        ),
        "replayed literal boundary changed beyond an exact-equality rounding tie",
    )
    if desired == NOMINAL_ANSWER_NUMERATOR and len(ids) == e492.TRAIN_ROWS:
        require(
            np.array_equal(expected, fixed_coverage_mask(old, ids))
            and np.array_equal(expected, fixed_coverage_mask(new, ids)),
            "published and replayed E511 ordered answer masks differ",
        )
    return {
        "cutoff": cutoff,
        "answers": desired,
        "unique_boundary": True,
        "ordered_answer_mask_sha256": sha(expected.astype(np.uint8).tobytes()),
        "replayed_boundary_max_abs_error": abs(replay_boundary - ref_boundary),
        "literal_cutoff_rounding_disagreements": int(literal_disagreement.sum()),
    }


def oof_receipt(data, current, previous):
    rowwise = verify_parity(current, previous, data.ids)
    aggregations = {}
    for arm in ARMS:
        observed = point_estimates(data.target, current[arm])
        original = point_estimates(data.target, previous[arm])
        deltas = {
            key: abs(observed[key] - original[key])
            for key in ("auroc", "index_mae", "wrong_signs")
        }
        require(max(deltas.values()) <= PARITY_ATOL, "E492 OOF point metrics differ")
        aggregations[arm] = {
            "point_absolute_differences": deltas,
            "coverage": cutoff_receipt(
                current[arm], previous[arm], data.ids, FROZEN_ABSOLUTE_CUTOFFS[arm]
            ),
        }
    return {"rowwise_parity": rowwise, "arms": aggregations}


def h1_oof(data):
    h1 = data.features["l1_optimus_1"].astype(np.float64)
    gram = h1 @ h1.T
    result = np.full(len(h1), np.nan)
    for _, fit, held in e492.cross_validation(
        np.arange(len(h1)), data.folds, data.families, data.target
    ):
        result[held] = e492.base_scores(
            "l1_optimus_1", h1, gram, data.target, fit, held
        )
    require(np.isfinite(result).all(), "incomplete H1 original OOF input for stack")
    return result


def ols(design, target):
    coef, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    require(
        rank == design.shape[1] and np.isfinite(coef).all(),
        "rank-deficient fixed final stacker",
    )
    return coef


def compile_heads(data, h1_out_of_fold, published):
    """Compile the exact final recipes, plus independent affine checks."""
    y = data.target.astype(np.float64)
    n = len(y)
    rows = np.arange(n)
    h1 = data.features["l1_optimus_1"].astype(np.float64)
    l2 = data.features["l2"].astype(np.float64)
    l2_weights, l2_intercept = fit_weighted(l2, l2 @ l2.T, y, np.ones(n))
    centered_l2 = l2 - l2.mean(axis=0)
    kernel = centered_l2 @ centered_l2.T
    direct_l2 = (
        kernel @ np.linalg.solve(kernel + L2_ALPHA * np.eye(n), y - y.mean()) + y.mean()
    )
    l2_delta = checked_delta(l2 @ l2_weights + l2_intercept, direct_l2)

    direct_h1, dual, intercept, energy = dual_predictions(
        h1 @ h1.T, y, rows, rows, (e492.NORMALIZED_ALPHA,)
    )
    h1_center = h1.mean(axis=0)
    h1_weights = (h1 - h1_center).T @ dual[:, 0] / energy
    h1_intercept = np.float64(intercept - h1_center @ h1_weights)
    fitted_h1 = h1 @ h1_weights + h1_intercept
    h1_delta = checked_delta(fitted_h1, direct_h1[:, 0])
    h1_reference_delta = checked_delta(
        h1 @ published[0] + published[1], direct_h1[:, 0]
    )

    h1_weight_delta = checked_delta(h1_weights, published[0])
    h1_intercept_delta = checked_delta(
        np.atleast_1d(h1_intercept), np.atleast_1d(published[1])
    )

    formats, years = np.unique(data.formats), np.unique(data.years)
    matrix = e492.stacker_inputs(
        h1_out_of_fold, data.formats, data.years, formats, years
    )
    log_density = np.log1p(data.density.astype(np.float64))
    stack, stack_density = (
        ols(matrix, y),
        ols(np.column_stack((matrix, log_density)), y),
    )

    # Independently assemble direct fitted values from the original category semantics.
    base = stack[0] + stack[1] * direct_h1[:, 0]
    with_density = stack_density[0] + stack_density[1] * direct_h1[:, 0]
    matches = [
        *(data.formats == level for level in formats[1:]),
        *(data.years == level for level in years[1:]),
    ]
    for pos, chosen in enumerate(matches, start=2):
        base[chosen] += stack[pos]
        with_density[chosen] += stack_density[pos]
    with_density += stack_density[-1] * log_density
    after = e492.stacker_inputs(fitted_h1, data.formats, data.years, formats, years)
    without = checked_delta(after @ stack, base)
    withdet = checked_delta(
        np.column_stack((after, log_density)) @ stack_density, with_density
    )

    return {
        "l2_weights": l2_weights,
        "l2_intercept": np.float64(l2_intercept),
        "h1_weights": h1_weights,
        "h1_intercept": h1_intercept,
        "no_density_stack": stack,
        "density_stack": stack_density,
        "format_levels": formats,
        "year_levels": years,
    }, {
        "l2_direct_affine_max_abs": l2_delta,
        "h1_direct_affine_max_abs": h1_delta,
        "published_e503_affine_vs_recompiled_direct_max_abs": h1_reference_delta,
        "published_e503_weight_max_abs_difference": h1_weight_delta,
        "published_e503_intercept_abs_difference": h1_intercept_delta,
        "no_density_direct_affine_max_abs": without,
        "density_direct_affine_max_abs": withdet,
    }


def checked_packet(folder, heads):
    require(
        set(heads) == HEAD_FIELDS
        and folder.stat().st_mode & 0o077 == 0
        and folder.stat().st_uid == os.geteuid(),
        "packet requires exact fields and owner-only scratch",
    )
    path = folder / "heads.npz"
    with path.open("xb") as file:
        np.savez(file, **heads)
    path.chmod(0o600)
    with np.load(path, allow_pickle=False) as archived:
        require(
            set(archived.files) == HEAD_FIELDS
            and all(np.array_equal(archived[k], v) for k, v in heads.items()),
            "protected coefficient packet did not round-trip",
        )
    return sha(path.read_bytes())


def run(config, scratch):
    Path(scratch).mkdir(mode=0o700, exist_ok=True)
    require(
        not scratch.is_symlink()
        and scratch.stat().st_mode & 0o077 == 0
        and scratch.stat().st_uid == os.geteuid(),
        "expected owner-only Job scratch",
    )
    lock = e526.binder.load_lock(Path(config["binder"]["lock"]["path"]))
    with TemporaryDirectory(prefix="e533-disposable-", dir=scratch) as work:
        work = Path(work)
        fit_inputs, _, detector_sha = e523.bind_inputs(config, work)
        data, lock_sha = e492.load_inputs(fit_inputs)
        require(lock_sha == e526.binder.LOCK_SHA, "E492 source lock changed")
        reference, witness = verify_reference(
            Path(config["e492_fit"]), fit_inputs, data
        )
        h1_reference = e526.witness_scores(
            Path(config["e508_lock"]), Path(config["e503_training"]), data
        )
        with threadpool_limits(limits=4, user_api="blas"):
            replay, folds = e492.fit_nested_optimus_mitosis(data)
            proof = oof_receipt(data, replay, reference)
            base = h1_oof(data)
            h1_parity = verify_parity(
                {e526.H1: base}, {e526.H1: h1_reference}, data.ids
            )
            published = verified_published_head(lock)
            receipts = []
            for run_id in ("first", "second"):
                folder = work / run_id
                folder.mkdir(mode=0o700)
                heads, checks = compile_heads(data, base, published)
                receipts.append(
                    {"packet_sha256": checked_packet(folder, heads), **checks}
                )
            require(
                receipts[0] == receipts[1], "the two disposable compiler passes differ"
            )
    return {
        "experiment": "E533",
        "scope": SCOPE,
        "training_slides": len(data.ids),
        "training_families": len(set(data.families)),
        "original_nested_fold_counts": folds,
        "training_metadata_sha256": {
            "folds": e526.binder.array_digest(data.folds.astype("<i8")),
            "families": e526.canonical_sha(data.families.tolist()),
        },
        "source_witness_sha256": witness
        | {
            "detector_training_numeric_witness": detector_sha,
            "e503_published_manifest": MANIFEST_PIN[1],
            "e503_published_affine": HEAD_PIN[1],
            "e503_training_witness": e526.E503_TRAINING_SHA,
        },
        "l2_alpha": L2_ALPHA,
        "h1_normalized_alpha": e492.NORMALIZED_ALPHA,
        "e492_original_oof_parity": proof,
        "e503_original_h1_oof_parity": h1_parity,
        "deterministic_disposable_compiler_passes": receipts,
        "case_level_outputs": False,
        "coefficients_retained": False,
        "original_e511_freeze_verified_or_replaced": False,
        "original_e153_reverified": False,
        "independent_cases_scored": False,
        "archive_feature_values_decoded": False,
        "historical_test_values_decoded": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        config = json.loads(args.config.read_bytes())
        outcome = json.dumps(run(config, args.scratch), allow_nan=False, sort_keys=True)
        with args.output.open("x") as file:
            file.write(outcome + "\n")
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        ArithmeticError,
        np.linalg.LinAlgError,
        HTTPException,
    ):
        parser.exit(
            1, "E533 original-training custody, parity or compiler check failed\n"
        )
    print(outcome)


if __name__ == "__main__":
    main()
