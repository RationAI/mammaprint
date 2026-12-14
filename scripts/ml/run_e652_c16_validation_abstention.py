"""Select abstention cutoffs with the frozen C16 model on validation."""

import argparse
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.e595_ridge_core import POOL_WORKERS, arm_metrics, open_archives
from scripts.ml.panther_core import load_dev_cohort
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e628_h1_panther_epithelial_fcos import _mlflow_get
from scripts.ml.run_e636_h1_panther_multiscale_epi_fcos import (
    apply_ols_fcos_interaction,
)
from scripts.ml.run_e642_e636_test_inference import (
    PARENT_TILES,
    RESIDUAL_TILES,
    encode,
    mark,
)
from scripts.ml.run_e643_e636_abstention import (
    assess,
    lock_operating_points,
    require_finite_scores,
)
from scripts.ml.run_e650_e636_c16_test_inference import ARM, load_frozen_model
from scripts.ml.run_e651_c16_abstention import coverage_counts, load_test_predictions
from scripts.ml.run_l1_mask_pool_ridge import check_file


EXPERIMENT = "E652"
PRIMARY = "val_90%"


def load_validation_density(ids, spec):
    body = _mlflow_get(spec["run_id"], spec["bytes"])
    if hashlib.sha256(body).hexdigest() != spec["sha256"]:
        raise ValueError("The validation FCOS summary failed its checksum")
    rows = pq.read_table(
        io.BytesIO(body), columns=["slide_id", "split", "density_per_mm2"]
    ).to_pylist()
    densities = {row["slide_id"]: row["density_per_mm2"] for row in rows}
    if (
        len(densities) != len(rows)
        or densities.keys() != set(ids)
        or any(row["split"] != "val" for row in rows)
    ):
        raise ValueError("The FCOS summary does not match the validation roster")
    aligned = np.asarray([densities[slide] for slide in ids], dtype=np.float64)
    if not np.isfinite(aligned).all() or (aligned < 0).any():
        raise ValueError("Invalid validation FCOS densities")
    return aligned


def score_validation(config, cohort, scratch):
    model, head = load_frozen_model(check_file(config["frozen_model"]))
    archives, actual_inventory = open_archives(config["archive"], cohort.roster)
    if actual_inventory != config["archive"]["inventory"]:
        raise ValueError("The H-optimus-1 archive inventory differs from E636")
    ids = cohort.ids[cohort.val_idx]
    density = load_validation_density(ids, config["val_fcos"])

    def score_bag(slide):
        mean, block, kept, total = encode(archives["val"], slide, scratch, model)
        h1 = mean @ head["mean_weights"] + block @ head["prototype_weights"]
        return h1 + head["ridge_offset"], kept, total

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        h1, kept, total = zip(*pool.map(score_bag, ids), strict=True)
    if (sum(kept), sum(total)) != (RESIDUAL_TILES["val"], PARENT_TILES["val"]):
        raise ValueError("The validation tile counts differ from E636")
    return apply_ols_fcos_interaction(
        head["fcos_beta"], np.asarray(h1), np.log1p(density)
    ), head["fcos_beta"]


def measure_cutoffs(target, scores, families, margins):
    summary, _ = assess(target, scores, families, margins)
    for point in summary["operating_points"].values():
        if point is not None:
            point["high_risk_misses"] = int(
                ((target < 0) & (scores >= point["threshold"])).sum()
            )
    return summary


def run(config, scratch):
    mark(scratch, "validation-inputs")
    cohort = load_dev_cohort(config)
    val = cohort.val_idx
    target, families = cohort.target[val], cohort.families[val]
    mark(scratch, "validation-scoring")
    scores, beta = score_validation(config, cohort, scratch)
    require_finite_scores("Validation predictions", scores, len(val))
    tolerances = config["replay_tolerances"]
    witness = config["witness"]
    replay = {
        key: abs(value - witness["validation_metrics"][key])
        for key, value in arm_metrics(target, scores).items()
    }
    if not np.allclose(
        beta, witness["validation_beta"], atol=tolerances["beta"], rtol=0
    ):
        raise ValueError("The frozen fusion coefficients differ from E636")
    for metric, delta in replay.items():
        tolerance = tolerances[
            "index_mae" if metric == "index_mae" else "other_metrics"
        ]
        if not np.isfinite(delta) or delta > tolerance:
            raise ValueError(f"The validation replay differs from E636 for {metric}")

    mark(scratch, "freeze-validation-cutoffs")
    margins = {
        label.replace("oof_", "val_"): value
        for label, value in lock_operating_points(target, scores).items()
    }
    write_json(scratch / "validation-cutoffs.json", margins)
    val_summary = measure_cutoffs(target, scores, families, margins)

    mark(scratch, "evaluate-fixed-cutoffs-on-test")
    ids, test_target, test_scores, mapping = load_test_predictions(config["test"])
    test_families = np.asarray([canonical_family(mapping[s].record_num) for s in ids])
    if set(test_families) & set(cohort.families):
        raise ValueError("Test families overlap development")
    test_summary = measure_cutoffs(test_target, test_scores, test_families, margins)
    if (
        test_summary["families"] != config["test"]["families"]
        or test_summary["all_scores"]["wrong_signs"] != config["test"]["wrong_signs"]
    ):
        raise ValueError("The answer-all test metrics differ from E650")
    return {
        "experiment": EXPERIMENT,
        "arm": ARM,
        "frozen_model_sha256": config["frozen_model"]["sha256"],
        "test_predictions_sha256": config["test"]["predictions"]["sha256"],
        "validation_cutoffs_sha256": file_digest(scratch / "validation-cutoffs.json"),
        "validation_replay": replay,
        "primary_operating_point": PRIMARY,
        "margins": margins,
        "validation_points": coverage_counts(target, scores),
        "cohorts": {"validation": val_summary, "test": test_summary},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4):
        result = run(json.loads(args.config.read_bytes()), args.scratch)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
