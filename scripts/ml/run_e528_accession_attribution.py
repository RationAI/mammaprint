"""Decompose the fixed E526 forward encoder, tiling and ridge recipe contrast."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import run_e526_accession_transfer as e526
from scripts.ml.e147_cluster_feature_contract import sealed
from scripts.ml.evaluate_e511_three_arm_endpoints import (
    answer_summary,
    fixed_coverage_mask,
)
from scripts.ml.fit_optimus_l1_benchmark import dual_predictions
from scripts.ml.fit_tiling_values_mask_pools import bootstrap_metrics, point_estimates
from scripts.ml.run_e512_protected_density import E492_FIT_SHA, TRAIN_FAMILIES
from scripts.ml.run_e520_h1_directional_loss import paired_index
from scripts.ml.run_e521_l2_dropout_expectation import directional_transitions


E526_AGGREGATE = "outputs/experiment-overview/evidence/e526-accession-transfer-aggregate-20261207.json"
E526_AGGREGATE_SHA = "c2b0eef9618e9bc5c092ecf82c0d5c5eeec0e2991d89b7d6d8226309217fef2e"
E492_RECEIPT_SHA = "4b6dfbe171eadf86f1527ab4cedbe8d0f283f197a5c6853805264dfb33714eae"
E492_PREDICTIONS_SHA = (
    "28d6474b13b96ff4cdf6abfd18615f6d42443720c944dd7bc1d9eee7b2f8af2f"
)
H1, V2_L2_RAW = e526.H1, e526.L2
V2_L1 = "virchow2_l1_cm5_normalized_alpha1"
V2_L2 = "virchow2_l2_cm5_normalized_alpha1"
STEPS = {
    "matched_l1_encoder": (H1, V2_L1),
    "virchow2_published_scale": (V2_L1, V2_L2),
    "l2_ridge_recipe": (V2_L2, V2_L2_RAW),
}
TOTAL = "e526_total"
METRICS = ("auroc", "index_mae")
TELESCOPE_ATOL = 1e-14


def require_training_receipt(arrays, receipt):
    binder = e526.binder
    if (
        receipt["experiment"] != "E492"
        or receipt["schema_version"] != 1
        or receipt["scope"] != "train_only"
        or receipt["training_rows"] != e526.e492.TRAIN_ROWS
        or receipt["source_lock_sha256"] != binder.LOCK_SHA
        or "density" in arrays
        or set(receipt["arrays"]) != set(arrays) | {"density"}
    ):
        raise ValueError(
            "Require the original E492 training receipt without reading density"
        )
    for key, array in arrays.items():
        expected = {
            "sha256": binder.array_digest(array),
            "shape": list(array.shape),
            "dtype": array.dtype.str,
        }
        if receipt["arrays"][key] != expected:
            raise ValueError(f"Original E492 training array differs for {key}")


def bind_inputs(config):
    binder = e526.binder
    sources = {key: Path(path) for key, path in config["sources"].items()}
    lock = binder.load_lock(Path(config["lock"]))
    arrays = binder.incumbent(
        sources["roster"], sources["l2-pool"], sources["mapping"], lock
    )
    arrays.update(
        binder.l1_features(
            sources["l1-pool"], sources["l1-manifest"], sources["roster"], arrays, lock
        )
    )
    root = Path(config["e492_fit"])
    manifest = json.loads(sealed(root / "manifest.json", E492_FIT_SHA).read_bytes())
    receipt = json.loads(
        sealed(root / "training-input-receipt.json", E492_RECEIPT_SHA).read_bytes()
    )
    require_training_receipt(arrays, receipt)
    if (
        manifest["experiment"] != "E492"
        or manifest["scope"] != "train_oof"
        or manifest["archive_inputs"] != []
        or manifest["test_inputs"] != []
        or manifest["train_rows"] != e526.e492.TRAIN_ROWS
        or manifest["folds"] != 5
        or manifest["source_lock_sha256"] != binder.LOCK_SHA
        or manifest["inputs_manifest_sha256"] != E492_RECEIPT_SHA
        or manifest["artifacts"]["predictions.private.npz"] != E492_PREDICTIONS_SHA
        or receipt["canonical_training_order_sha256"]
        != lock["canonical_training_order_sha256"]
    ):
        raise ValueError(
            "Original E492 fit manifest does not bind the training witnesses"
        )
    data = SimpleNamespace(
        ids=arrays["ids"],
        families=np.array([binder.canonical_family(s) for s in arrays["records"]]),
        folds=arrays["folds"],
        target=arrays["target"],
        years=arrays["years"],
        features={key: arrays[key] for key in e526.e492.WIDTHS},
    )
    if len(set(data.families)) != TRAIN_FAMILIES:
        raise ValueError("Original E492 normalized family roster differs")
    with np.load(
        sealed(root / "predictions.private.npz", E492_PREDICTIONS_SHA),
        allow_pickle=False,
    ) as archive:
        if (
            set(archive.files) != {"ids", "folds", *e526.e492.ARMS}
            or not np.array_equal(archive["ids"], data.ids)
            or not np.array_equal(archive["folds"], data.folds)
        ):
            raise ValueError(
                "Original E492 predictions do not match bound training rows"
            )
        l2 = archive[V2_L2_RAW]
    h1 = e526.witness_scores(
        Path(config["e508_lock"]), Path(config["e503_training"]), data
    )
    return data, {V2_L2_RAW: l2, H1: h1}


def forward_scores(data, fit_rows, held_rows):
    # Match E526's row order and keep 2026 out of the forward kernel and outcomes.
    selected = np.r_[fit_rows, held_rows]
    fit = np.arange(len(fit_rows))
    held = np.arange(len(fit_rows), len(selected))
    y_fit = data.target[fit_rows]
    # The normalized recipe receives only the outcomes at fitting positions.
    target = np.r_[y_fit, np.full(len(held), np.nan)]
    scores, energy = {}, {}
    for arm, source in ((H1, "l1_optimus_1"), (V2_L1, "l1_virchow2"), (V2_L2, "l2")):
        matrix = data.features[source][selected].astype(np.float64)
        gram = matrix @ matrix.T
        predictions, _, _, variance = dual_predictions(gram, target, fit, held, (1.0,))
        scores[arm] = predictions[:, 0]
        energy[arm] = variance
        if source == "l2":
            scores[V2_L2_RAW] = e526.e492.base_scores(
                "l2", matrix, gram, target, fit, held
            )
    return scores, energy


def check_replay(actual, expected):
    """The sanitized E526 aggregate attests floats and exact count/digest fields."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError("E526 replay schema differs")
        for key in expected:
            check_replay(actual[key], expected[key])
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError("E526 replay list differs")
        for left, right in zip(actual, expected, strict=True):
            check_replay(left, right)
    elif isinstance(expected, float):
        if not np.isclose(actual, expected, rtol=0, atol=e526.PARITY_ATOL):
            raise ValueError("E526 replay numerical result differs")
    elif actual != expected:
        raise ValueError("E526 replay exact field differs")


def directional_report(target, ids, before, after):
    policies = {}
    for name, fixed in (("zero_cutoff", False), ("matched_coverage", True)):
        result = directional_transitions(
            target, before, after, ids, fixed_coverage=fixed
        )
        for risk in ("strong_high_risk", "strong_low_risk"):
            counts = result[risk]
            for side in ("before", "after"):
                counts[f"{side}_correctly_answered"] = (
                    counts[f"{side}_answered"] - counts[f"{side}_misses"]
                )
        policies[name] = result
    return policies


def telescoping_receipt(points, boot):
    receipt = {}
    for i, metric in enumerate(METRICS):
        direct_point = points[H1][metric] - points[V2_L2_RAW][metric]
        bridge_point = sum(
            points[a][metric] - points[b][metric] for a, b in STEPS.values()
        )
        direct_draws = boot[H1][i] - boot[V2_L2_RAW][i]
        bridge_draws = sum(boot[a][i] - boot[b][i] for a, b in STEPS.values())
        point_error = abs(direct_point - bridge_point)
        draw_error = float(np.max(np.abs(direct_draws - bridge_draws)))
        if max(point_error, draw_error) > TELESCOPE_ATOL:
            raise ValueError("Bridge contrasts do not reproduce direct E526 contrast")
        receipt[metric] = {
            "sum_of_step_points": float(bridge_point),
            "point_max_abs_delta": float(point_error),
            "draw_max_abs_delta": draw_error,
            "direct_draws_sha256": e526.binder.array_digest(direct_draws.astype("<f8")),
            "summed_draws_sha256": e526.binder.array_digest(bridge_draws.astype("<f8")),
        }
    return {"absolute_tolerance": TELESCOPE_ATOL, "metrics": receipt}


def evaluate(target, ids, families, scores, *, draw_count=e526.e492.DRAWS):
    if any(
        score.shape != target.shape or not np.isfinite(score).all()
        for score in scores.values()
    ):
        raise ValueError("Incomplete attribution scores")
    draws = e526.e492.stratified_record_draws(
        target >= 0, families, draw_count, e526.e492.SEED
    )
    digest = hashlib.sha256()
    for draw in draws:
        digest.update(np.asarray((len(draw),), dtype="<i8").tobytes())
        digest.update(draw.astype("<i8").tobytes())
    points = {arm: point_estimates(target, score) for arm, score in scores.items()}
    boot = {
        arm: bootstrap_metrics(target, score, draws) for arm, score in scores.items()
    }
    masks = {arm: fixed_coverage_mask(score, ids) for arm, score in scores.items()}
    contrasts = {
        name: {
            "paired": paired_index({a: 1, b: -1}, points, boot),
            **directional_report(target, ids, scores[b], scores[a]),
        }
        for name, (a, b) in (STEPS | {TOTAL: (H1, V2_L2_RAW)}).items()
    }
    primary = contrasts["matched_l1_encoder"]["paired"]
    return {
        "arm_metrics": points,
        "matched_coverage": {
            arm: answer_summary(target, scores[arm], mask)
            for arm, mask in masks.items()
        },
        "mask_ties": {
            arm: e526.tie_counts(scores[arm], mask) for arm, mask in masks.items()
        },
        "contrasts": contrasts,
        "paired_family_bootstrap_draws": draw_count,
        "paired_family_bootstrap_seed": e526.e492.SEED,
        "paired_family_bootstrap_draw_sha256": digest.hexdigest(),
        "telescoping_replay": telescoping_receipt(points, boot),
        "descriptive_primary_support": {
            "auroc_gain_and_positive_paired_lower": primary["auroc"]["delta"]
            >= e526.MIN_AUROC_GAIN
            and primary["auroc"]["quantiles_025_500_975"][0] > 0,
            "nonworse_mae_paired_upper": primary["index_mae"]["quantiles_025_500_975"][
                2
            ]
            <= 0,
        },
    }


def check_forward_replay(report, published):
    for field in ("arm_metrics", "matched_coverage", "mask_ties"):
        for arm in (H1, V2_L2_RAW):
            check_replay(report[field][arm], published[field][arm])
    check_replay(
        report["contrasts"][TOTAL], published["contrasts"][f"{H1}_vs_{V2_L2_RAW}"]
    )
    for field in ("paired_family_bootstrap_draws", "paired_family_bootstrap_seed"):
        check_replay(report[field], published[field])


def run(config):
    with threadpool_limits(limits=4, user_api="blas"):
        data, references = bind_inputs(config)
        published = json.loads(
            sealed(Path(E526_AGGREGATE), E526_AGGREGATE_SHA).read_bytes()
        )
        fit, held, partition = e526.partition(data)
        partition_payload = json.dumps(
            partition, sort_keys=True, allow_nan=False
        ).encode()
        partition_sha = hashlib.sha256(partition_payload).hexdigest()
        support = e526.support_gates(partition)
        check_replay(json.loads(partition_payload), published["partition"])
        check_replay(partition_sha, published["partition_sha256"])
        check_replay(support, published["support_gates"])
        if not all(support.values()):
            raise ValueError("E526 forward support is insufficient")
        parity = e526.replay(data, references)
        scores, energy = forward_scores(data, fit, held)
        result = evaluate(
            data.target[held], data.ids[held], data.families[held], scores
        )
        check_forward_replay(result, published)
    return {
        "experiment": "E528",
        "scope": partition["scope"],
        "purpose": "attribution_on_reused_2025_accessions",
        "partition": partition,
        "partition_sha256": partition_sha,
        "support_gates": support,
        "original_grouped_oof_parity": parity,
        "normalized_fit_feature_energy": energy,
        "published_e526_forward_replay": "passed",
        "source_witness_sha256": {
            "e526_aggregate": E526_AGGREGATE_SHA,
            "e492_source_lock": e526.binder.LOCK_SHA,
            "e492_fit": E492_FIT_SHA,
            "e492_training_receipt": E492_RECEIPT_SHA,
            "e492_predictions": E492_PREDICTIONS_SHA,
            "e503_training_witness": e526.E503_TRAINING_SHA,
            "e508_training_lock": e526.E508_LOCK_SHA,
        },
        "archive_feature_values_decoded": [],
        "test_inputs": [],
        "detector_inputs": [],
        "raw_bag_inputs": [],
        **result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text())
        encoded = json.dumps(run(config), allow_nan=False, sort_keys=True)
        with args.output.open("x") as out:
            out.write(encoded + "\n")
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        ArithmeticError,
        np.linalg.LinAlgError,
        e526.binder.BindingError,
    ):
        parser.exit(1, "E528 attestations or fixed attribution failed\n")
    print(encoded)


if __name__ == "__main__":
    main()
