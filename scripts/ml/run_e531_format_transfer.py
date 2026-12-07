"""Compare matched L1 encoders after fitting only on family-purged MRXS slides."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import run_e528_accession_attribution as e528
from scripts.ml.e147_cluster_feature_contract import sealed
from scripts.ml.evaluate_e511_three_arm_endpoints import (
    answer_summary,
    fixed_coverage_mask,
)
from scripts.ml.fit_optimus_l1_benchmark import dual_predictions
from scripts.ml.fit_tiling_values_mask_pools import bootstrap_metrics, point_estimates
from scripts.ml.run_e520_h1_directional_loss import paired_index


E526 = e528.e526
BINDER = E526.binder
H1, V2 = e528.H1, e528.V2_L1
FEATURES = {H1: "l1_optimus_1", V2: "l1_virchow2"}
FORMAT_SHA = "baa15ae845c9d20b6891d317655100330a974c605a447522e71fee57ac52aea3"
FIT_SHA = "3ee8b39c0ce7e8b9aeec4a48ffb6b1a99d5ed8649f2d3190aaac5d06c0c39fe0"
HELD_SHA = "dee71dd73fa942d76f3c9fa0485e5db401b80ee6d1a6a5109161a8a64b7e20a9"
SCOPE = "original_training_mrxs_family_purged_fit_to_all_tiff"
COVERAGE = 106
HISTORICAL = {
    H1: {
        "auroc": 0.8579548472775564,
        "index_mae": 0.16015360937128872,
        "wrong_signs": 333,
        "strong_false_highs": 24,
        "strong_false_lows": 13,
    },
    V2: {
        "auroc": 0.8417687275589002,
        "index_mae": 0.16824353798128938,
        "wrong_signs": 348,
    },
}
EXCLUSIVE = {
    "high_risk": {"h1_only": 29, "virchow2_only": 31},
    "low_risk": {"h1_only": 44, "virchow2_only": 27},
}


def training_formats(mapping, lock, ids):
    known = set(ids)
    observed = {}
    with sealed(mapping, lock["original_mapping_sha256"]).open(
        newline="", encoding="utf-8-sig"
    ) as file:
        for row in csv.DictReader(file):
            if row["split"] != "train":
                continue
            path = Path(row["path"])
            if path.stem not in known:
                continue
            if path.stem in observed:
                raise ValueError("Duplicate training format record")
            observed[path.stem] = path.suffix.casefold()[1:]
    if set(observed) != known:
        raise ValueError("Missing training format record")
    formats = np.asarray([observed[i] for i in ids], dtype="<U4")
    if (
        BINDER.array_digest(formats) != lock["format_array_sha256"]
        or lock["format_array_sha256"] != FORMAT_SHA
    ):
        raise ValueError("Format order differs from exact E492 mapping")
    return formats


def support(data, rows):
    y = data.target[rows]
    families = data.families[rows]
    bits = {
        "high": y < 0,
        "low": y >= 0,
        "strong_high": y <= -0.30,
        "strong_low": y >= 0.30,
        "zero": y == 0,
    }
    return {
        "rows": len(rows),
        "families": len(set(families)),
        "row_counts": {key: int(bit.sum()) for key, bit in bits.items()},
        "family_counts": {key: len(set(families[bit])) for key, bit in bits.items()},
    }


def partition(data, formats, *, production=True):
    held = np.flatnonzero(formats == "tiff")
    mrxs = np.flatnonzero(formats == "mrxs")
    fit = mrxs[~np.isin(data.families[mrxs], data.families[held])]
    if not len(fit) or not len(held) or len(mrxs) + len(held) != len(formats):
        raise ValueError("Incomplete format partition")
    held_by_year = {
        str(year): support(data, held[data.years[held] == year])
        for year in np.unique(data.years[held])
    }
    row_hashes = {
        part: BINDER.array_digest(rows.astype("<i8"))
        for part, rows in (("fit", fit), ("held", held))
    }
    receipt = {
        "scope": SCOPE,
        "format_sha256": BINDER.array_digest(formats),
        "ordered_training_rows_sha256": E526.canonical_sha(data.ids.tolist()),
        "ordered_partition_indices_sha256": row_hashes,
        "purged_rows": len(mrxs) - len(fit),
        "fit": support(data, fit),
        "held": support(data, held),
        "held_by_accession_year": held_by_year,
        "fit_rows_by_accession_year": {
            str(year): int((data.years[fit] == year).sum())
            for year in np.unique(data.years[fit])
        },
        "fixed_answers": len(held)
        * E526.COVERAGE_NUMERATOR
        // E526.COVERAGE_DENOMINATOR,
    }
    if production:
        require_locked_split(receipt)
    return fit, held, receipt


def require_locked_split(report):
    if (
        report["ordered_partition_indices_sha256"] != {"fit": FIT_SHA, "held": HELD_SHA}
        or report["format_sha256"] != FORMAT_SHA
        or report["purged_rows"] != 0
        or report["fixed_answers"] != COVERAGE
        or report["fit_rows_by_accession_year"]
        != {"2023": 266, "2024": 485, "2025": 447}
    ):
        raise ValueError("Locked MRXS/TIFF partition changed")
    locked = {
        "fit": (1198, 1183, (569, 629, 203, 152, 0), (564, 620, 200, 150, 0)),
        "held": (230, 230, (106, 124, 43, 35, 0), (106, 124, 43, 35, 0)),
        "2025": (134, 134, (63, 71, 26, 22, 0), (63, 71, 26, 22, 0)),
        "2026": (96, 96, (43, 53, 17, 13, 0), (43, 53, 17, 13, 0)),
    }
    if set(report["held_by_accession_year"]) != {"2025", "2026"}:
        raise ValueError("Locked TIFF accession years changed")
    for key, value in locked.items():
        row = (
            report.get(key)
            if key in ("fit", "held")
            else report["held_by_accession_year"][key]
        )
        support_keys = ("high", "low", "strong_high", "strong_low", "zero")
        actual = (
            row["rows"],
            row["families"],
            tuple(row["row_counts"][x] for x in support_keys),
            tuple(row["family_counts"][x] for x in support_keys),
        )
        if actual != value:
            raise ValueError("Locked class and family support changed")


def grouped_replay(data, refs):
    grouped = {}
    for name, key in (FEATURES | {e528.V2_L2_RAW: "l2"}).items():
        matrix = data.features[key].astype(np.float64)
        gram = matrix @ matrix.T
        predictions = np.full(len(data.ids), np.nan)
        for _, fit, held in E526.e492.cross_validation(
            np.arange(len(data.ids)), data.folds, data.families, data.target
        ):
            predictions[held] = E526.e492.base_scores(
                key, matrix, gram, data.target, fit, held
            )
        grouped[name] = predictions
    parity = E526.verify_parity(grouped, refs, data.ids)
    del grouped[e528.V2_L2_RAW]
    deltas = {}
    for arm, expected in HISTORICAL.items():
        if not np.isfinite(grouped[arm]).all():
            raise ValueError("Incomplete E90 grouped replay")
        points = point_estimates(data.target, grouped[arm])
        e528.check_replay({metric: points[metric] for metric in expected}, expected)
        deltas[arm] = max(
            abs(points[metric] - value) for metric, value in expected.items()
        )
    y = data.target
    correct = {arm: (score >= 0) == (y >= 0) for arm, score in grouped.items()}
    exclusive = {
        risk: {
            "h1_only": int((mask & correct[H1] & ~correct[V2]).sum()),
            "virchow2_only": int((mask & ~correct[H1] & correct[V2]).sum()),
        }
        for risk, mask in (("high_risk", y < 0), ("low_risk", y >= 0))
    }
    if exclusive != EXCLUSIVE:
        raise ValueError("Original E499 encoder direction parity failed")
    return grouped, {
        "e492_e503_grouped_rowwise": parity,
        "e90_grouped_expected_metrics": HISTORICAL,
        "e90_grouped_max_absolute_delta": deltas,
        "e499_original_exclusive_correct": exclusive,
    }


def fit_mrxs(data, fit, held):
    selected = np.r_[fit, held]
    nfit = len(fit)
    y = np.r_[data.target[fit], np.full(len(held), np.nan)]
    scores, energy = {}, {}
    for arm, key in FEATURES.items():
        matrix = data.features[key][selected].astype(np.float64)
        pred, _, _, variance = dual_predictions(
            matrix @ matrix.T,
            y,
            np.arange(nfit),
            np.arange(nfit, len(selected)),
            (1.0,),
        )
        scores[arm] = pred[:, 0]
        energy[arm] = variance
    return scores, energy


def evaluate(target, ids, draws, scores):
    if any(not np.isfinite(score).all() for score in scores.values()):
        raise ValueError("Incomplete format scores")
    points = {arm: point_estimates(target, score) for arm, score in scores.items()}
    masks = {arm: fixed_coverage_mask(score, ids) for arm, score in scores.items()}
    boot = {
        arm: bootstrap_metrics(target, score, draws) for arm, score in scores.items()
    }
    return {
        "arm_metrics": points,
        "paired": paired_index({H1: 1, V2: -1}, points, boot),
        "matched_coverage_arms": {
            arm: answer_summary(target, scores[arm], keep)
            for arm, keep in masks.items()
        },
        "ties": {
            arm: E526.tie_counts(scores[arm], keep) for arm, keep in masks.items()
        },
        **e528.directional_report(target, ids, scores[V2], scores[H1]),
    }, masks


def gate(primary):
    paired = primary["paired"]
    result = {
        "auroc_gain_and_positive_paired_lower": paired["auroc"]["delta"]
        >= E526.MIN_AUROC_GAIN
        and paired["auroc"]["quantiles_025_500_975"][0] > 0,
        "nonworse_mae_paired_upper": paired["index_mae"]["quantiles_025_500_975"][2]
        <= 0,
    }
    for key in ("zero_cutoff", "matched_coverage"):
        counts = primary[key]["strong_high_risk"]
        result[f"{key}_no_net_strong_high_risk_increase"] = (
            counts["after_misses"] <= counts["before_misses"]
        )
    return result


def year_report(target, years, scores, masks):
    result = {}
    for year in np.unique(years):
        keep = years == year
        y = target[keep]
        result[str(year)] = {}
        for arm, score in scores.items():
            prediction = score[keep]
            coverage = masks[arm][keep]
            wrong = (y >= 0) != (prediction >= 0)
            result[str(year)][arm] = {
                "zero_cutoff": point_estimates(y, prediction),
                "pooled_106_answers_in_year": int(coverage.sum()),
                "correct_in_year_under_pooled_106": int((coverage & ~wrong).sum()),
                "strong_high_misses_under_pooled_106": int(
                    (coverage & wrong & (y <= -0.30)).sum()
                ),
                "strong_low_misses_under_pooled_106": int(
                    (coverage & wrong & (y >= 0.30)).sum()
                ),
                "strong_correct_high_under_pooled_106": int(
                    (coverage & ~wrong & (y <= -0.30)).sum()
                ),
                "strong_correct_low_under_pooled_106": int(
                    (coverage & ~wrong & (y >= 0.30)).sum()
                ),
            }
    return result


def run(config):
    with threadpool_limits(limits=4, user_api="blas"):
        data, references = e528.bind_inputs(config)
        formats = training_formats(
            Path(config["sources"]["mapping"]),
            BINDER.load_lock(Path(config["lock"])),
            data.ids,
        )
        fit, held, report = partition(data, formats)
        grouped, replay = grouped_replay(data, references)
        transfer, energy = fit_mrxs(data, fit, held)
        target, ids, families = data.target[held], data.ids[held], data.families[held]
        draws = E526.e492.stratified_record_draws(
            target >= 0, families, E526.e492.DRAWS, E526.e492.SEED
        )
        digest = hashlib.sha256()
        for draw in draws:
            digest.update(np.asarray((len(draw),), dtype="<i8").tobytes())
            digest.update(draw.astype("<i8").tobytes())
        primary, masks = evaluate(target, ids, draws, transfer)
        mixed, _ = evaluate(
            target, ids, draws, {arm: pred[held] for arm, pred in grouped.items()}
        )
        if any(
            arm["answered"] != COVERAGE
            for result in (primary, mixed)
            for arm in result["matched_coverage_arms"].values()
        ):
            raise ValueError("Fixed TIFF answer count changed")
        gates = gate(primary)
    return {
        "experiment": "E531",
        "scope": SCOPE,
        "partition": report,
        "reference_parity": replay,
        "source_witness_sha256": {
            "e492_lock": BINDER.LOCK_SHA,
            "e492_fit": e528.E492_FIT_SHA,
            "e492_receipt": e528.E492_RECEIPT_SHA,
            "e492_raw_l2": e528.E492_PREDICTIONS_SHA,
            "e508_lock": E526.E508_LOCK_SHA,
            "e503_witness": E526.E503_TRAINING_SHA,
        },
        "fit_feature_energy": energy,
        "paired_family_bootstrap_draws": E526.e492.DRAWS,
        "paired_family_bootstrap_seed": E526.e492.SEED,
        "paired_family_bootstrap_draw_sha256": digest.hexdigest(),
        "mrxs_fit_tiff_holdout_primary": primary,
        "original_mixed_format_fold_tiff_descriptive": mixed,
        "tiff_accession_year_descriptive": year_report(
            target, data.years[held], transfer, masks
        ),
        "internal_transport_gates": gates,
        "passes_internal_transport_gates": all(gates.values()),
        "archive_feature_values_decoded": [],
        "test_inputs": [],
        "detector_inputs": [],
        "raw_bag_inputs": [],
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
        BINDER.BindingError,
    ):
        parser.exit(1, "E531 provenance, historical replay or format transfer failed\n")
    print(encoded)


if __name__ == "__main__":
    main()
