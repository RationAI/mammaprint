"""Fit the fixed E516 cross-scale score and density comparison on training OOF."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import run_e492_nested_optimus_mitosis as e492
from scripts.ml.assemble_e492_train_inputs import LOCK_SHA
from scripts.ml.e147_cluster_feature_contract import sealed
from scripts.ml.evaluate_e511_three_arm_endpoints import (
    DENSITY,
    answer_summary,
    fixed_coverage_mask,
)
from scripts.ml.fit_tiling_values_mask_pools import bootstrap_metrics, point_estimates
from scripts.ml.run_e492_protected_fit import FitStageError, build_fit_inputs
from scripts.ml.run_e512_protected_density import (
    E492_FIT_SHA,
    TRAIN_FAMILIES,
    directional_misses,
)


INCUMBENT = e492.INCUMBENT
BASE = e492.OPTIMUS
FUSION = "h1_l2_score"
FUSION_DENSITY = "h1_l2_score_mitosis"
ARMS = (INCUMBENT, BASE, DENSITY, FUSION, FUSION_DENSITY)
PRIMARY = (FUSION_DENSITY, DENSITY)
SECONDARY = (
    (FUSION, BASE),
    (FUSION_DENSITY, FUSION),
    (DENSITY, BASE),
    (FUSION_DENSITY, BASE),
    (FUSION_DENSITY, INCUMBENT),
)
PARITY_ATOL = 1e-10
MIN_AUROC_GAIN = 0.005


def fit(data):
    y = data.target.astype(float)
    keys = ("l1_optimus_1", "l2")
    matrices = {key: data.features[key].astype(float) for key in keys}
    grams = {key: x @ x.T for key, x in matrices.items()}
    density = np.log1p(data.density.astype(float))
    predictions = {arm: np.full(len(y), np.nan) for arm in ARMS}
    for fold, training, held in e492.cross_validation(
        np.arange(len(y)), data.folds, data.families, y
    ):
        inner = e492.cross_validation(training, data.folds, data.families, y)
        if {k for k, _, _ in inner} != set(range(1, 6)) - {fold} or not np.array_equal(
            np.sort(np.concatenate([h for _, _, h in inner])), training
        ):
            raise ValueError(f"Original inner assessments differ in fold {fold}")
        inner_scores = np.full((len(y), len(keys)), np.nan)
        held_scores = np.empty((len(held), len(keys)))
        for column, key in enumerate(keys):
            x, gram = matrices[key], grams[key]
            held_scores[:, column] = e492.base_scores(key, x, gram, y, training, held)
            for _, inner_fit, inner_held in inner:
                inner_scores[inner_held, column] = e492.base_scores(
                    key, x, gram, y, inner_fit, inner_held
                )
        predictions[INCUMBENT][held] = held_scores[:, 1]
        formats = np.unique(data.formats[training])
        years = np.unique(data.years[training])
        train_x = e492.stacker_inputs(
            inner_scores[training, 0],
            data.formats[training],
            data.years[training],
            formats,
            years,
        )
        held_x = e492.stacker_inputs(
            held_scores[:, 0], data.formats[held], data.years[held], formats, years
        )
        for arm, columns in (
            (BASE, ()),
            (DENSITY, ((density[training], density[held]),)),
            (FUSION, ((inner_scores[training, 1], held_scores[:, 1]),)),
            (
                FUSION_DENSITY,
                (
                    (density[training], density[held]),
                    (inner_scores[training, 1], held_scores[:, 1]),
                ),
            ),
        ):
            train = np.column_stack((train_x, *(a for a, _ in columns)))
            test = np.column_stack((held_x, *(b for _, b in columns)))
            beta, _, rank, _ = np.linalg.lstsq(train, y[training], rcond=None)
            if rank != train.shape[1]:
                raise ValueError(f"Degenerate stacker design in outer fold {fold}")
            predictions[arm][held] = test @ beta
    if not all(np.isfinite(score).all() for score in predictions.values()):
        raise ValueError("An arm did not score every original held row")
    return predictions


def verify_reference(directory, fitted_inputs, data):
    manifest = json.loads(
        sealed(directory / "manifest.json", E492_FIT_SHA).read_bytes()
    )
    receipt_sha = manifest["inputs_manifest_sha256"]
    receipt = json.loads(
        sealed(directory / "training-input-receipt.json", receipt_sha).read_bytes()
    )
    rebound = json.loads(Path(fitted_inputs["inputs_manifest"]["path"]).read_bytes())
    if (
        manifest["experiment"] != "E492"
        or manifest["scope"] != "train_oof"
        or manifest["train_rows"] != e492.TRAIN_ROWS
        or manifest["folds"] != 5
        or manifest["source_lock_sha256"] != LOCK_SHA
        or manifest["archive_inputs"] != []
        or manifest["test_inputs"] != []
        or receipt["scope"] != "train_only"
        or receipt["source_lock_sha256"] != LOCK_SHA
        or receipt["arrays"] != rebound["arrays"]
        or len(set(data.families)) != TRAIN_FAMILIES
    ):
        raise ValueError(
            "Require the original E492 training-only fit and its input arrays"
        )
    member = "predictions.private.npz"
    scores_sha = manifest["artifacts"][member]
    with np.load(sealed(directory / member, scores_sha), allow_pickle=False) as archive:
        if (
            sorted(archive.files) != sorted(("ids", "folds", *e492.ARMS))
            or not np.array_equal(archive["ids"], data.ids)
            or not np.array_equal(archive["folds"], data.folds)
        ):
            raise ValueError("E492 scores disagree with the original training order")
        reference = {arm: archive[arm] for arm in (INCUMBENT, BASE, DENSITY)}
    return reference, {
        "e492_training_source_lock_sha256": LOCK_SHA,
        "e492_fit_sha256": E492_FIT_SHA,
        "e492_training_receipt_sha256": receipt_sha,
        "e492_predictions_sha256": scores_sha,
    }


def verify_parity(predictions, reference, ids):
    differences = {}
    for arm, old in reference.items():
        new = predictions[arm]
        if (
            old.shape != new.shape
            or not np.isfinite(old).all()
            or not np.allclose(old, new, rtol=0, atol=PARITY_ATOL)
            or not np.array_equal(old >= 0, new >= 0)
            or not np.array_equal(
                fixed_coverage_mask(old, ids), fixed_coverage_mask(new, ids)
            )
        ):
            raise ValueError(f"Replayed E492 scores or calls differ for {arm}")
        differences[arm] = float(np.max(np.abs(old - new)))
    return {"atol": PARITY_ATOL, "max_absolute_difference": differences}


def evaluate(data, predictions, *, draws_count=e492.DRAWS):
    target = data.target
    draws = e492.stratified_record_draws(
        target >= 0, data.families, draws_count, e492.SEED
    )
    points = {arm: point_estimates(target, score) for arm, score in predictions.items()}
    boot = {
        arm: bootstrap_metrics(target, score, draws)
        for arm, score in predictions.items()
    }
    keeps = {
        arm: fixed_coverage_mask(score, data.ids) for arm, score in predictions.items()
    }
    answers = {
        arm: answer_summary(target, score, keeps[arm])
        for arm, score in predictions.items()
    }
    misses = {
        arm: keeps[arm] & (target <= -0.30) & (score >= 0)
        for arm, score in predictions.items()
    }
    contrasts = {}
    for candidate, baseline in (PRIMARY, *SECONDARY):
        key = f"{candidate}_vs_{baseline}"
        contrasts[key] = e492.contrast_row(
            "primary" if (candidate, baseline) == PRIMARY else "secondary",
            "difference",
            candidate,
            baseline,
            {candidate: 1, baseline: -1},
            points,
            boot,
            None,
        ) | {
            "zero_cutoff": directional_misses(
                target, predictions[baseline], predictions[candidate], draws
            ),
            "matched_coverage": {
                "introduced_strong_high_risk_misses": int(
                    (misses[candidate] & ~misses[baseline]).sum()
                ),
                "removed_strong_high_risk_misses": int(
                    (misses[baseline] & ~misses[candidate]).sum()
                ),
                "common_answered": int((keeps[candidate] & keeps[baseline]).sum()),
            },
        }
    interaction = e492.contrast_row(
        "secondary",
        "l2_score_by_density_interaction",
        FUSION_DENSITY,
        DENSITY,
        {FUSION_DENSITY: 1, FUSION: -1, DENSITY: -1, BASE: 1},
        points,
        boot,
        None,
    )
    primary = contrasts[f"{FUSION_DENSITY}_vs_{DENSITY}"]
    against_base = contrasts[f"{FUSION_DENSITY}_vs_{BASE}"]
    zero = primary["zero_cutoff"]["strong_high_risk"]
    candidate_answers = answers[FUSION_DENSITY]
    gates = {
        "primary_auroc_gain_and_positive_ci": primary["delta_auroc"] >= MIN_AUROC_GAIN
        and primary["delta_auroc_ci_low"] > 0,
        "lower_mae_vs_density": primary["delta_index_mae"] < 0,
        "zero_no_introduced_strong_high_risk_misses_vs_base": against_base[
            "zero_cutoff"
        ]["strong_high_risk"]["introduced"]
        == 0,
        "zero_fewer_strong_high_risk_misses_vs_density": zero["candidate_misses"]
        < zero["baseline_misses"],
        "coverage_no_introduced_strong_high_risk_misses_vs_base": against_base[
            "matched_coverage"
        ]["introduced_strong_high_risk_misses"]
        == 0,
        "coverage_no_more_strong_high_risk_misses_vs_density": candidate_answers[
            "missed_strong_high_risk"
        ]
        <= answers[DENSITY]["missed_strong_high_risk"],
        "coverage_agreement_at_least_both_references": candidate_answers["agreement"]
        >= max(answers[arm]["agreement"] for arm in (BASE, DENSITY)),
    }
    return {
        "arm_metrics": points,
        "contrasts": contrasts,
        "l2_score_by_density_interaction": interaction,
        "matched_coverage": answers,
        "promotion_gates": gates,
        "passes_promotion": all(gates.values()),
    }


def run(config, output, scratch):
    if os.path.lexists(output) or not output.parent.is_dir():
        raise FitStageError("use_new_output_under_existing_parent")
    with TemporaryDirectory(prefix="e516-inputs-", dir=scratch) as work:
        inputs = build_fit_inputs(config, Path(work))
        data, lock_sha = e492.load_inputs(inputs)
        if lock_sha != LOCK_SHA:
            raise ValueError("Unexpected E492 source lock")
        reference, provenance = verify_reference(Path(config["e492_fit"]), inputs, data)
        with threadpool_limits(limits=4, user_api="blas"):
            predictions = fit(data)
            parity = verify_parity(predictions, reference, data.ids)
            metrics = evaluate(data, predictions)
    report = {
        "experiment": "E516",
        "scope": "original_training_grouped_oof",
        "training_slides": len(data.ids),
        "normalized_families": len(set(data.families)),
        "archive_inputs": [],
        "test_inputs": [],
        "paired_family_bootstrap_draws": e492.DRAWS,
        "paired_family_bootstrap_seed": e492.SEED,
        "input_provenance": provenance,
        "e492_rowwise_parity": parity,
    } | metrics
    encoded = json.dumps(report, allow_nan=False, sort_keys=True)
    with TemporaryDirectory(prefix=".e516-", dir=output.parent) as temp:
        staged = Path(temp) / "aggregate.json"
        staged.write_text(encoded + "\n", encoding="utf-8")
        os.link(staged, output)
    print(encoded, flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "output", "scratch"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(json.loads(args.config.read_bytes()), args.output, args.scratch)
    except FitStageError as exc:
        parser.exit(1, f"E516 stage failed: {exc}\n")
    except OSError as exc:
        parser.exit(1, f"E516 storage access failed with errno {exc.errno}\n")
    except (ValueError, KeyError, TypeError, AttributeError):
        parser.exit(1, "E516 invalid input, score parity or fit receipt schema\n")


if __name__ == "__main__":
    main()
