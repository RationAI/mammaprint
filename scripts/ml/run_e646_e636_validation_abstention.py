"""Select E636 abstention margins on validation and apply them to E642 test scores."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest, load_membership, write_json
from scripts.ml.e595_ridge_core import (
    DRAWS,
    SEED,
    arm_metrics,
    open_archives,
    purged_indices,
    refuse_unpublished,
)
from scripts.ml.fit_magnification_mask_screen import write_rows
from scripts.ml.panther_core import load_dev_cohort
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e628_h1_panther_epithelial_fcos import fetch_fcos_densities
from scripts.ml.run_e636_h1_panther_multiscale_epi_fcos import (
    fit_multiscale_prototypes,
    gram_ridge_with_fcos_modes,
)
from scripts.ml.run_e642_e636_test_inference import (
    ARM,
    TEST,
    TEST_SLIDES,
    C,
    ReplayMismatchError,
    check_beta,
    check_replay,
    design_gram,
    dev_samples,
    encode_cohort,
    mark,
)
from scripts.ml.run_e643_e636_abstention import (
    assess,
    lock_operating_points,
    read_scores,
    require_finite_scores,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file


EXPERIMENT = "E646"
PRIMARY = "val_90%"


def replay_validation(config, cohort, scratch):
    """Recover validation scores from the same training-only fit used for E642 test."""
    train, val = cohort.train_idx, cohort.val_idx
    refuse_unpublished({"h1": config["archive"]})
    archives, receipts = open_archives(config["archive"], cohort.roster)
    if receipts != config["archive"]["inventory"]:
        raise ValueError("E636 development H1 archive inventory changed")
    train_density, val_density = fetch_fcos_densities(
        cohort.ids[train], cohort.ids[val], config["fcos"]
    )
    log_density = np.empty(len(cohort.ids), dtype=np.float64)
    log_density[train] = np.log1p(train_density)
    log_density[val] = np.log1p(val_density)
    means, samples = dev_samples(cohort, archives, scratch)

    mark(scratch, "validation-fit-prototypes")
    fit = purged_indices(cohort.families, train, val)
    if len(fit) != config["expected_fit_slides"]:
        raise ValueError("Training fit size differs from E642 inference")
    model = fit_multiscale_prototypes(np.concatenate([samples[i] for i in fit]), (C,))[
        C
    ]
    idx = np.r_[fit, val]
    mark(scratch, "validation-encode")
    _, blocks, _, _ = encode_cohort(
        cohort.ids[idx], cohort.splits[idx], archives, scratch, model
    )
    mark(scratch, "validation-fit-interaction")
    _, _, scores, beta = gram_ridge_with_fcos_modes(
        design_gram(means[idx], blocks),
        None,
        cohort.target[idx],
        log_density[idx],
        cohort.families[idx],
        cohort.folds[idx],
        np.arange(len(fit)),
        np.arange(len(fit), len(idx)),
    )
    mark(scratch, "validation-replay-check")
    require_finite_scores("Validation predictions", scores, len(val))
    check_beta(beta, config["witness"]["validation_beta"])
    deltas = check_replay(
        arm_metrics(cohort.target[val], scores), config["witness"]["validation_metrics"]
    )
    return scores, deltas


def load_test_scores(config):
    directory = Path(config["inference_directory"])
    manifest_path = directory / "manifest.json"
    manifest_sha = config["inference_manifest_sha256"]
    receipt = json.loads(
        check_file({"path": manifest_path, "sha256": manifest_sha}).read_bytes()
    )
    if (
        receipt["experiment"] != "E642"
        or receipt["arm"] != ARM
        or receipt["test_labels_opened"] is not False
        or receipt["test_family_disjoint_slides"] != TEST_SLIDES
        or receipt["test_family_overlap_families"] != 0
    ):
        raise ValueError("Expected the pinned family-disjoint E642 test bundle")
    mapping = load_membership(check_file(config["data_mapping"]), labels="test")
    ids = sorted(slide for slide, row in mapping.items() if row.split == "test")
    test = read_scores(directory, receipt, TEST, ids)
    target = np.array([mapping[slide].target for slide in ids], dtype=np.float64)
    families = np.array([canonical_family(mapping[slide].record_num) for slide in ids])
    require_finite_scores("Test predictions", test["scores"], TEST_SLIDES)
    require_finite_scores("Test labels", target, TEST_SLIDES)
    disjoint = test["family_disjoint"]
    if (
        disjoint.shape != (TEST_SLIDES,)
        or disjoint.dtype != np.bool_
        or not disjoint.all()
    ):
        raise ValueError("Invalid E642 test family flags")
    return target, test["scores"], families


def run(config: dict, output: Path, scratch: Path) -> dict:
    if output.exists():
        raise FileExistsError("E646 output already exists")
    scratch.mkdir(parents=True, exist_ok=True)
    mark(scratch, "development-inputs")
    cohort = load_dev_cohort(config)
    scores, replay = replay_validation(config, cohort, scratch)
    val = cohort.val_idx
    val_target, val_families = cohort.target[val], cohort.families[val]
    mark(scratch, "freeze-validation-thresholds")
    margins = {
        label.replace("oof_", "val_"): value
        for label, value in lock_operating_points(val_target, scores).items()
    }
    thresholds = {
        "arm": ARM,
        "source_cohort": "archived_val_304",
        "primary_operating_point": PRIMARY,
        "margins": margins,
    }
    write_json(scratch / "thresholds.json", thresholds)
    val_result, val_curve = assess(val_target, scores, val_families, margins)

    mark(scratch, "evaluate-frozen-test-thresholds")
    test_result, test_curve = assess(*load_test_scores(config), margins)
    mark(scratch, "publish")
    result = {
        "experiment": EXPERIMENT,
        "arm": ARM,
        "primary_test_cohort": "test",
        "validation_fit_slides": config["expected_fit_slides"],
        "validation_replay_deltas": replay,
        "inference_manifest_sha256": config["inference_manifest_sha256"],
        "family_bootstrap_draws": DRAWS,
        "family_bootstrap_seed": SEED,
        "thresholds": thresholds,
        "cohorts": {"validation": val_result, "test": test_result},
    }
    with TemporaryDirectory(prefix=".e646-", dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir(mode=0o700)
        write_json(stage / "thresholds.json", thresholds)
        write_rows(
            stage / "risk-coverage.csv",
            [
                {"cohort": cohort, **row}
                for cohort, curve in (("validation", val_curve), ("test", test_curve))
                for row in curve
            ],
        )
        result["artifacts"] = {p.name: file_digest(p) for p in sorted(stage.iterdir())}
        write_json(stage / "aggregate.json", result)
        stage.rename(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        with threadpool_limits(limits=int(os.environ.get("OMP_NUM_THREADS", "4"))):
            result = run(
                json.loads(args.config.read_bytes()), args.output, args.scratch
            )
    except Exception as exc:
        path = args.scratch / "stage"
        stage = path.read_text(encoding="utf-8") if path.is_file() else "startup"
        diagnostic = {
            "experiment": EXPERIMENT,
            "stage": stage,
            "error_type": type(exc).__name__,
        }
        if isinstance(exc, ReplayMismatchError):
            diagnostic.update(component=exc.component, max_abs_delta=exc.max_abs_delta)
        print(json.dumps(diagnostic, sort_keys=True), flush=True)
        raise
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
