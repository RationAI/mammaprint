"""Assess fixed H1 and L4 stackers on the original training family folds."""

import argparse
import json
import os
from hashlib import sha256
from math import prod
from pathlib import Path
from zipfile import ZIP_STORED, BadZipFile, ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from ml.ridge_screening import ridge_path
from scripts.ml import run_e527_h1_mask_corroboration as h1_source
from scripts.ml.e147_cluster_feature_contract import TRAIN, sealed
from scripts.ml.evaluate_e511_three_arm_endpoints import fixed_coverage_mask
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.fit_optimus_l1_benchmark import cross_validation, dual_predictions
from scripts.ml.fit_tiling_values_mask_pools import bootstrap_metrics, point_estimates
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.run_l1_mask_pool_ridge import solve_dual


SCOPE = "original_training_family_oof_only"
H1 = "e503_raw_h1"
CONTROL = "h1_stacker"
CANDIDATE = "h1_plus_e40_l4_stacker"
CONTRASTS = ((CANDIDATE, CONTROL), (CANDIDATE, H1), (CONTROL, H1))
DRAWS, SEED = 2000, 20261206
ANSWERS = 662
E503_MATCHED_COUNTS = {
    "total_correct": 602,
    "strong_high_misses": 1,
    "strong_high_correct": 175,
    "strong_low_flags": 2,
    "strong_low_correct": 128,
}
PARITY_ATOL = 1e-10
MAX_AUROC_LOSS = 0.003
L4_TILES = 741554
L4_POLICIES = ("tissue", "cm5", "random_20261205", "random_20261206", "random_20261207")
L4_MEMBERS = {"slide_ids.npy", "policy_ids.npy", "features.npy", "counts.npy"}
BINDS = {
    **{
        name: h1_source.BINDS[name]
        for name in ("roster", "e508_lock", "e503_training", "cm5_manifest", "cm5_pool")
    },
    "e492_receipt": "4b6dfbe171eadf86f1527ab4cedbe8d0f283f197a5c6853805264dfb33714eae",
    "l4_manifest": "2b05f77cf7d8cf2a03062e53776f76bead63fc8d84df5d267fa95dc69213c210",
    "l4_pool": "25a0a7d28eccdf89df5e855a3d4cbf492a4a66dbdb8a4751b02b3d5deb0d7b17",
}
L4_RECEIPT_FIELDS = {
    "schema_version": 1,
    "scope": "training_only_label_free_pooling",
    "config_sha256": "01d4847ad4085506d4c215168a646949fa089937460d95af2a424cf1e40bc485",
    "level": 4,
    "stride_px": 112,
    "tile_extent_px": 224,
    "embedding_width": 2560,
    "reference_roster_sha256": BINDS["roster"],
    "embedding_inventory_sha256": "50ba3a9dce64586c157f90a8f87fd707889d8088c49229e2cda14b9e2745d350",
    "training_slides": TRAIN,
    "excluded_slides": 0,
    "native_geometry_equal": True,
    "stored_tissue_coordinates_reconciled": True,
    "all_original_counts_reproduced": True,
    "pooled_sha256": BINDS["l4_pool"],
    "geometry_sha256": {
        "cm5": {
            "slides.parquet": "3346a82545cae8e793ad062d36ffb07294d1c874589eccacc5bb635a5582f3d3",
            "tiles.parquet": "fbb77735d4a0470b2008832778fcf3cabdafd06b53a014ff25b5621aa957ceb5",
        },
        "tissue": {
            "slides.parquet": "f237d4f424bacd492177a5e6a7eb322e798e95046e5d0c2adc54e54ce721316b",
            "tiles.parquet": "47b3a7ef6d65984c1b142a6836bf626d2c8f36e963a544b1fdc827376f299c06",
        },
    },
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify_l4_receipt(receipt, pool_size):
    require(
        all(receipt.get(key) == value for key, value in L4_RECEIPT_FIELDS.items())
        and receipt.get("cm5_reference_comparison", {}).get("mode")
        == "common_source_descriptive"
        and receipt.get("pooled_tile_counts", {}).get("cm5") == L4_TILES
        and receipt.get("pooled_bytes") == pool_size,
        "e40_receipt_scope_or_provenance_mismatch",
    )


def read_policy(archive, member, policy, tail, dtype):
    """Interpret a single slab of a stored C-order NumPy archive member."""
    info = archive.getinfo(f"{member}.npy")
    require(
        info.compress_type == ZIP_STORED and not info.flag_bits & 1, "e40_zip_layout"
    )
    with archive.open(info) as stream:
        require(np.lib.format.read_magic(stream) == (1, 0), "e40_npy_version")
        shape, fortran, stored = np.lib.format.read_array_header_1_0(stream)
        require(
            shape == (len(L4_POLICIES), *tail)
            and not fortran
            and stored == np.dtype(dtype),
            "e40_npy_layout",
        )
        start = stream.tell()
        nbytes = prod(tail) * stored.itemsize
        require(info.file_size == start + shape[0] * nbytes, "e40_npy_size")
        stream.seek(start + policy * nbytes)
        slab = stream.read(nbytes)
    require(len(slab) == nbytes, "e40_incomplete_cm5_slab")
    return np.frombuffer(slab, dtype=stored).reshape(tail)


def read_l4(path, ids, *, width=2560, tiles=L4_TILES):
    """Read E40 identifiers and CM5 counts/means, with no other numeric policy."""
    with ZipFile(path) as archive:
        names = archive.namelist()
        require(
            len(names) == len(L4_MEMBERS) and set(names) == L4_MEMBERS,
            "e40_zip_members",
        )
        with archive.open("slide_ids.npy") as stream:
            source_ids = np.lib.format.read_array(stream, allow_pickle=False)
        with archive.open("policy_ids.npy") as stream:
            policies = np.lib.format.read_array(stream, allow_pickle=False)
        require(
            policies.shape == (len(L4_POLICIES),) and tuple(policies) == L4_POLICIES,
            "e40_policy_order",
        )
        require(
            source_ids.shape == ids.shape
            and source_ids.dtype.kind == "U"
            and len(set(source_ids)) == len(ids)
            and set(source_ids) == set(ids),
            "e40_training_roster",
        )
        index = L4_POLICIES.index("cm5")
        counts = read_policy(archive, "counts", index, (len(ids),), "<i8")
        require(
            ((counts > 0) & (counts <= tiles)).all() and int(counts.sum()) == tiles,
            "e40_cm5_tile_counts",
        )
        means = read_policy(archive, "features", index, (len(ids), width), "<f4")
    require(np.isfinite(means).all(), "e40_cm5_nonfinite_means")
    row_by_id = {slide: row for row, slide in enumerate(source_ids)}
    return means[[row_by_id[slide] for slide in ids]]


def read_inputs(paths):
    require(
        paths == {name: f"/inputs/{name}" for name in BINDS}, "unexpected_mount_map"
    )
    files = {name: sealed(Path(paths[name]), digest) for name, digest in BINDS.items()}
    verify_l4_receipt(
        json.loads(files["l4_manifest"].read_bytes()), files["l4_pool"].stat().st_size
    )
    lock = h1_source.binder.load_lock(Path(h1_source.LOCK))
    roster = load_reference_roster(
        {"reference_roster": {"path": str(files["roster"]), "sha256": BINDS["roster"]}}
    )
    ids, families, folds, target, reference = h1_source.read_attestation(files, lock)
    h1 = h1_source.training_pool(
        files["cm5_pool"], files["cm5_manifest"], "cm5", roster, ids, families, folds
    ).astype("<f4")
    receipt = json.loads(files["e492_receipt"].read_bytes())
    require(
        receipt.get("experiment") == "E492"
        and receipt.get("scope") == "train_only"
        and receipt.get("source_lock_sha256") == h1_source.binder.LOCK_SHA
        and receipt.get("canonical_training_order_sha256")
        == lock["canonical_training_order_sha256"]
        and receipt.get("training_rows") == TRAIN
        and receipt["arrays"]["l1_optimus_1"]
        == {
            "shape": list(h1.shape),
            "dtype": h1.dtype.str,
            "sha256": h1_source.binder.array_digest(h1),
        },
        "e492_h1_training_witness_mismatch",
    )
    return ids, families, folds, target, reference, h1, read_l4(files["l4_pool"], ids)


def fit_nested(h1, l4, target, families, folds):
    xs = [features.astype(np.float64) for features in (h1, l4)]
    grams = [features @ features.T for features in xs]

    def base_scores(fit, held):
        h1_score, _, _, energy = dual_predictions(grams[0], target, fit, held, (1.0,))
        l4_fit = grams[1][np.ix_(fit, fit)]
        coefficients, intercept = solve_dual(l4_fit, target[fit], (100.0,))
        l4_scores = (grams[1][np.ix_(held, fit)] - l4_fit.mean(axis=0)) @ coefficients
        return np.column_stack((h1_score[:, 0], l4_scores[:, 0] + intercept)), energy

    scores = {name: np.full(len(target), np.nan) for name in (H1, CONTROL, CANDIDATE)}
    ledger = []
    outer = cross_validation(np.arange(len(target)), folds, families, target)
    require(len(outer) == 5, "expected_five_original_outer_folds")
    for fold, fit, held in outer:
        inner_scores = np.full((len(target), 2), np.nan)
        inner_hits = np.zeros(len(target), dtype=int)
        inner = cross_validation(fit, folds, families, target)
        require(len(inner) == 4, "expected_four_original_inner_folds")
        inner_ledger = []
        for inner_fold, inner_fit, inner_held in inner:
            inner_scores[inner_held], energy = base_scores(inner_fit, inner_held)
            inner_hits[inner_held] += 1
            inner_ledger.append(
                {
                    "fold": inner_fold,
                    "fit": len(inner_fit),
                    "held": len(inner_held),
                    "h1_energy": energy,
                }
            )
        require(
            (inner_hits[fit] == 1).all() and inner_hits.sum() == len(fit),
            "incomplete_or_repeated_inner_predictions",
        )
        assess, energy = base_scores(fit, held)
        scores[H1][held] = assess[:, 0]
        training = inner_scores[fit]
        center = training.mean(axis=0)
        scale = training.std(axis=0)
        require(
            np.isfinite(scale).all() and (scale > 1e-12).all(),
            "degenerate_stacker_predictor",
        )
        training = (training - center) / scale
        assess = (assess - center) / scale
        for arm, width in ((CONTROL, 1), (CANDIDATE, 2)):
            coeff, intercept = ridge_path(training[:, :width], target[fit], (10.0,))
            scores[arm][held] = assess[:, :width] @ coeff[:, 0] + intercept[0]
        ledger.append(
            {
                "fold": fold,
                "fit": len(fit),
                "held": len(held),
                "h1_energy": energy,
                "population_sd": scale.tolist(),
                "inner": inner_ledger,
            }
        )
    require(
        all(np.isfinite(values).all() for values in scores.values()),
        "invalid_outer_scores",
    )
    return scores, ledger


def interval(values):
    return np.quantile(values, (0.025, 0.975)).tolist()


def endpoints(target, before, after, before_keep, after_keep, draws):
    before_wrong = (before >= 0) != (target >= 0)
    after_wrong = (after >= 0) != (target >= 0)
    result = {
        "before_answers": int(before_keep.sum()),
        "after_answers": int(after_keep.sum()),
        "common_answers": int((before_keep & after_keep).sum()),
        "before_correct": int((before_keep & ~before_wrong).sum()),
        "after_correct": int((after_keep & ~after_wrong).sum()),
    }
    for name, strong in (
        ("strong_high_risk", target <= -0.30),
        ("strong_low_risk", target >= 0.30),
    ):
        prior = strong & before_keep & before_wrong
        current = strong & after_keep & after_wrong
        introduced, removed = current & ~prior, prior & ~current
        moved = {
            "introduced": introduced,
            "introduced_after_deferral": introduced & ~before_keep,
            "removed": removed,
            "removed_by_deferral": removed & ~after_keep,
            "corrected_on_common_answers": removed & after_keep,
        }
        intervals = {"miss_rate_delta": current.astype(int) - prior, **moved}
        strong_draws = [draw[strong[draw]] for draw in draws if strong[draw].any()]
        result[name] = {
            "total": int(strong.sum()),
            "before_misses": int(prior.sum()),
            "after_misses": int(current.sum()),
            "before_correct": int((strong & before_keep & ~before_wrong).sum()),
            "after_correct": int((strong & after_keep & ~after_wrong).sum()),
            "before_deferrals": int((strong & ~before_keep).sum()),
            "after_deferrals": int((strong & ~after_keep).sum()),
            **{transition: int(rows.sum()) for transition, rows in moved.items()},
            "rate_ci_95": {
                transition: interval([rows[draw].mean() for draw in strong_draws])
                for transition, rows in intervals.items()
            },
        }
    return result


def gates(contrast):
    zero = contrast["zero"]
    top = contrast["fixed_coverage"]
    return {
        "auroc_95_lower_within_003": contrast["auroc"]["ci_95"][0] >= -MAX_AUROC_LOSS,
        "mae_95_upper_below_zero": contrast["index_mae"]["ci_95"][1] < 0,
        "fewer_strong_high_risk_misses_both_policies": all(
            row["strong_high_risk"]["after_misses"]
            < row["strong_high_risk"]["before_misses"]
            for row in (zero, top)
        ),
        "zero_introduced_strong_misses_both_policies": all(
            row[group]["introduced"] == 0
            for row in (zero, top)
            for group in ("strong_high_risk", "strong_low_risk")
        ),
        "common_662_corrects_a_strong_high_risk_miss": top["strong_high_risk"][
            "corrected_on_common_answers"
        ]
        > 0,
        "fixed_coverage_at_least_as_many_correct_strong_answers": all(
            top[group]["after_correct"] >= top[group]["before_correct"]
            for group in ("strong_high_risk", "strong_low_risk")
        ),
        "fixed_coverage_at_least_as_many_correct_answers": top["after_correct"]
        >= top["before_correct"],
    }


def evaluate(target, ids, families, scores, *, draws_count=DRAWS):
    masks = {name: fixed_coverage_mask(values, ids) for name, values in scores.items()}
    original_masks = np.ones(len(target), dtype=bool)
    draws = stratified_record_draws(target >= 0, families, draws_count, SEED)
    digest = sha256()
    for draw in draws:
        digest.update(np.asarray((len(draw),), dtype="<i8").tobytes())
        digest.update(np.asarray(draw, dtype="<i8").tobytes())
    points = {name: point_estimates(target, values) for name, values in scores.items()}
    boot = {
        name: bootstrap_metrics(target, values, draws)
        for name, values in scores.items()
    }
    comparisons, checks = {}, {}
    for candidate, control in CONTRASTS:
        key = f"{candidate}_vs_{control}"
        report = {
            metric: {
                "delta": float(points[candidate][metric] - points[control][metric]),
                "ci_95": interval(boot[candidate][i] - boot[control][i]),
            }
            for i, metric in enumerate(("auroc", "index_mae"))
        }
        report["zero"] = endpoints(
            target,
            scores[control],
            scores[candidate],
            original_masks,
            original_masks,
            draws,
        )
        report["fixed_coverage"] = endpoints(
            target,
            scores[control],
            scores[candidate],
            masks[control],
            masks[candidate],
            draws,
        )
        comparisons[key] = report
        if candidate == CANDIDATE:
            checks[key] = gates(report)
    summaries = {}
    for arm, mask in masks.items():
        margin = np.abs(scores[arm])
        boundary = margin[mask].min()
        tied = margin == boundary
        summaries[arm] = {
            "answers": int(mask.sum()),
            "cutoff_ties": int(tied.sum()),
            "cutoff_ties_answered": int((tied & mask).sum()),
            "score_sha256": h1_source.binder.array_digest(scores[arm].astype("<f8")),
            "answer_mask_sha256": h1_source.binder.array_digest(mask),
        }
    return {
        "arm_metrics": points,
        "contrasts": comparisons,
        "gates": checks,
        "passes": all(all(arm.values()) for arm in checks.values()),
        "masks": summaries,
        "bootstrap": {
            "draws": draws_count,
            "seed": SEED,
            "ordered_draw_sha256": digest.hexdigest(),
        },
    }


def anchor_counts(target, score, keep):
    correct = (score >= 0) == (target >= 0)
    strong_high = keep & (target <= -0.30)
    strong_low = keep & (target >= 0.30)
    return {
        "total_correct": int((keep & correct).sum()),
        "strong_high_misses": int((strong_high & ~correct).sum()),
        "strong_high_correct": int((strong_high & correct).sum()),
        "strong_low_flags": int((strong_low & ~correct).sum()),
        "strong_low_correct": int((strong_low & correct).sum()),
    }


def run(paths):
    ids, families, folds, target, anchor, h1, l4 = read_inputs(paths)
    with threadpool_limits(limits=4, user_api="blas"):
        scores, ledger = fit_nested(h1, l4, target, families, folds)
        replay = scores[H1]
        error = float(np.max(np.abs(replay - anchor)))
        anchor_keep = fixed_coverage_mask(anchor, ids)
        require(
            error <= PARITY_ATOL
            and np.array_equal(replay >= 0, anchor >= 0)
            and np.array_equal(fixed_coverage_mask(replay, ids), anchor_keep)
            and int(anchor_keep.sum()) == ANSWERS,
            "e503_score_sign_or_662_parity_failed",
        )
        counts = anchor_counts(target, anchor, anchor_keep)
        require(counts == E503_MATCHED_COUNTS, "e503_top_662_e527_aggregate_mismatch")
        scores[H1] = anchor
        report = evaluate(target, ids, families, scores)
    return {
        "experiment": "E535",
        "scope": SCOPE,
        "lineage": BINDS,
        "archived_validation_values_decoded": [],
        "test_inputs": [],
        "detector_inputs": [],
        "raw_bag_inputs": [],
        "training_slides": len(ids),
        "training_families": len(set(families)),
        "e40_cm5_tile_count": L4_TILES,
        "e503_parity_max_abs_delta": error,
        "e503_top_662_counts": counts,
        "original_training_folds": ledger,
        **report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    require(not os.path.lexists(args.output), "output_already_exists")
    try:
        aggregate = run(json.loads(args.config.read_bytes()))
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        ArithmeticError,
        EOFError,
        BadZipFile,
    ) as err:
        raise SystemExit(f"E535 blocked ({type(err).__name__})") from None
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(aggregate, output, sort_keys=True, allow_nan=False, indent=2)
        output.write("\n")
    print(json.dumps(aggregate, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
