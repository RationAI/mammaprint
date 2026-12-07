"""Compare equal-size earlier TIFF and MRXS additions with the fixed H1 ridge."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import run_e531_format_transfer as e531
from scripts.ml.e147_cluster_feature_contract import sealed
from scripts.ml.evaluate_e511_three_arm_endpoints import (
    answer_summary,
    fixed_coverage_mask,
)
from scripts.ml.fit_optimus_l1_benchmark import dual_predictions
from scripts.ml.fit_tiling_values_mask_pools import bootstrap_metrics, point_estimates
from scripts.ml.run_e520_h1_directional_loss import paired_index


E528, E526, BINDER = e531.e528, e531.E526, e531.BINDER
E531_AGGREGATE = (
    "outputs/experiment-overview/evidence/e531-format-transfer-aggregate-20261207.json"
)
E531_SHA = "2c47f76769c664b8707c763ee2cd4c5958c02798d3622759f1d4b7140ef0ff3b"
SCOPE = "original_training_equal_2025_source_additions_to_held_2026_tiff"
CANDIDATE, CONTROL = "h1_2025_tiff_addition", "h1_2025_mrxs_addition"
COVERAGE = 44
MIN_MAE_GAIN = 0.005
AUROC_RETENTION = -0.02
PARTITION_SHA = {
    "common_core": "bfa26b79ef85cafa94eadcfe6c176fa19ecbb58d802a501386ad96e858a78a66",
    "tiff_additions": "6683ea2b841c7b1b267e36c04bb972758fd4bb21b23fdc8c5117f6e56570d70b",
    "eligible_mrxs_pool": "313792ff78124b4a7b0b13b1709d52a2779acb033953c5445db705bfa69ebfea",
    "mrxs_additions": "73333e9a85c251423145d0bb3e5cc4e9fbecbe194bfce648ef17981452978dc1",
    "held_2026_tiff": "68ac9f8d15a432c86143fb08de3e81dae5a49dfe522a68b970b896043cb84fb7",
    CANDIDATE: "452ecff387c7d78caee971d09d8c63348b9ea58b4f4b3b14359071e7da00776c",
    CONTROL: "23bd8dc38265c213c8e7317c954e466f8dcd1ed46274ff17737b025b2f7661c7",
}
SUPPORT = {
    "common_core": (751, 740, (365, 386, 123, 86)),
    "tiff_additions": (134, 134, (63, 71, 26, 22)),
    "mrxs_additions": (134, 134, (64, 70, 27, 21)),
    "held_2026_tiff": (96, 96, (43, 53, 17, 13)),
    CANDIDATE: (885, 874, (428, 457, 149, 108)),
    CONTROL: (885, 874, (429, 456, 150, 107)),
}


def metadata(config):
    lock = BINDER.load_lock(Path(config["lock"]))
    sources = config["sources"]
    roster = BINDER.load_reference_roster(
        {
            "reference_roster": {
                "path": sources["roster"],
                "sha256": lock["original_roster_sha256"],
            }
        }
    )
    ids = np.asarray(
        sorted(slide for slide, row in roster.items() if row["split"] == "train")
    )
    families = np.asarray(
        [BINDER.canonical_family(roster[slide]["record_num"]) for slide in ids]
    )
    years = np.asarray(
        [int(family.partition("/")[0]) for family in families], dtype="<i8"
    )
    if (
        E526.canonical_sha(ids.tolist()) != lock["canonical_training_order_sha256"]
        or E526.canonical_sha(families.tolist())
        != lock["canonical_family_order_sha256"]
        or BINDER.array_digest(years) != E526.YEAR_SHA
        or lock["accession_year_array_sha256"] != E526.YEAR_SHA
    ):
        raise ValueError("Original metadata order differs")
    formats = e531.training_formats(Path(sources["mapping"]), lock, ids)
    return ids, families, formats, years


def hash_order(kind, token):
    return hashlib.sha256(f"E532:20261207:{kind}:{token}".encode()).digest(), token


def select(ids, families, formats, years):
    held = np.flatnonzero((years == 2026) & (formats == "tiff"))
    core = np.flatnonzero(
        np.isin(years, (2023, 2024))
        & (formats == "mrxs")
        & ~np.isin(families, families[held])
    )
    blocked = families[np.r_[held, core]]
    tiff = np.flatnonzero(
        (years == 2025) & (formats == "tiff") & ~np.isin(families, blocked)
    )
    pool = np.flatnonzero(
        (years == 2025)
        & (formats == "mrxs")
        & ~np.isin(families, np.r_[blocked, families[tiff]])
    )
    distinct = sorted(
        set(families[pool]), key=lambda family: hash_order("family", family)
    )
    if (
        not len(held)
        or not len(core)
        or not len(tiff)
        or len(distinct) < len(tiff)
        or len(set(families[tiff])) != len(tiff)
    ):
        raise ValueError("Infeasible equal-size family partitions")
    mrxs = np.sort(
        [
            min(
                pool[families[pool] == family],
                key=lambda row: hash_order("row", ids[row]),
            )
            for family in distinct[: len(tiff)]
        ]
    )
    return {
        "common_core": core,
        "tiff_additions": tiff,
        "eligible_mrxs_pool": pool,
        "mrxs_additions": mrxs,
        "held_2026_tiff": held,
        CANDIDATE: np.sort(np.r_[core, tiff]),
        CONTROL: np.sort(np.r_[core, mrxs]),
    }


def verify_partition(partition):
    digests = {
        name: BINDER.array_digest(rows.astype("<i8"))
        for name, rows in partition.items()
    }
    if digests != PARTITION_SHA:
        raise ValueError("Exact preselected MRXS/TIFF partition changed")
    return digests


def verify_support(data, partition):
    reports = {name: e531.support(data, rows) for name, rows in partition.items()}
    for name, expected in SUPPORT.items():
        row = reports[name]
        keys = ("high", "low", "strong_high", "strong_low")
        actual = (
            row["rows"],
            row["families"],
            tuple(row["row_counts"][key] for key in keys),
        )
        if actual != expected or row["row_counts"]["zero"] != 0:
            raise ValueError("Locked class support changed")
    pool = reports["eligible_mrxs_pool"]
    if (pool["rows"], pool["families"]) != (447, 443):
        raise ValueError("Locked 2025 MRXS pool support changed")
    return reports


def compare_fits(data, partition):
    matrix = data.features["l1_optimus_1"]
    held = partition["held_2026_tiff"]
    scores, energy = {}, {}
    for arm in (CANDIDATE, CONTROL):
        fit = partition[arm]
        selected = np.r_[fit, held]
        train = np.arange(len(fit))
        assess = np.arange(len(fit), len(selected))
        features = matrix[selected].astype(np.float64)
        target = np.r_[data.target[fit], np.full(len(held), np.nan)]
        prediction, _, _, variance = dual_predictions(
            features @ features.T, target, train, assess, (1.0,)
        )
        scores[arm] = prediction[:, 0]
        energy[arm] = variance
    return scores, energy


def evidence_criteria(result):
    paired = result["paired"]
    result_gates = {
        "mae_gain_at_least_0_005_and_upper_below_zero": paired["index_mae"]["delta"]
        <= -MIN_MAE_GAIN
        and paired["index_mae"]["quantiles_025_500_975"][2] < 0,
        "auroc_retention_paired_lower_at_least_minus_0_02": paired["auroc"][
            "quantiles_025_500_975"
        ][0]
        >= AUROC_RETENTION,
    }
    for cutoff in ("zero_cutoff", "matched_coverage"):
        row = result[cutoff]["strong_high_risk"]
        result_gates[f"{cutoff}_no_net_strong_high_risk_increase"] = (
            row["after_misses"] <= row["before_misses"]
        )
    return result_gates


def evaluate(target, ids, families, scores, *, draw_count=E526.e492.DRAWS):
    if any(
        score.shape != target.shape or not np.isfinite(score).all()
        for score in scores.values()
    ):
        raise ValueError("Incomplete 2026 TIFF scores")
    draws = E526.e492.stratified_record_draws(
        target >= 0, families, draw_count, E526.e492.SEED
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
    if any(int(mask.sum()) != COVERAGE for mask in masks.values()):
        raise ValueError("Locked 44-answer cutoff differs")
    return {
        "arm_metrics": points,
        "paired": paired_index({CANDIDATE: 1, CONTROL: -1}, points, boot),
        "matched_coverage_arms": {
            arm: answer_summary(target, scores[arm], mask)
            for arm, mask in masks.items()
        },
        "ties": {
            arm: E526.tie_counts(scores[arm], mask) for arm, mask in masks.items()
        },
        "score_location_and_spread": {
            arm: {
                "mean_signed_index_error": float(np.mean(score - target)),
                "score_standard_deviation_ddof_0": float(np.std(score)),
            }
            for arm, score in scores.items()
        },
        **E528.directional_report(target, ids, scores[CONTROL], scores[CANDIDATE]),
        "paired_family_bootstrap_draws": draw_count,
        "paired_family_bootstrap_seed": E526.e492.SEED,
        "paired_family_bootstrap_draw_sha256": digest.hexdigest(),
    }


def run(config):
    ids, families, formats, years = metadata(config)
    partitions = select(ids, families, formats, years)
    hashes = verify_partition(partitions)
    published = json.loads(sealed(Path(E531_AGGREGATE), E531_SHA).read_bytes())
    with threadpool_limits(limits=4, user_api="blas"):
        data, references = E528.bind_inputs(config)
        if not (
            np.array_equal(ids, data.ids)
            and np.array_equal(families, data.families)
            and np.array_equal(years, data.years)
        ):
            raise ValueError("Bound arrays and selected metadata disagree")
        support = verify_support(data, partitions)
        _, _, parent_partition = e531.partition(data, formats)
        if parent_partition != published["partition"]:
            raise ValueError("E531 format cohort did not replay")
        parity = E526.replay(data, references)
        held = partitions["held_2026_tiff"]
        scores, energy = compare_fits(data, partitions)
        result = evaluate(
            data.target[held], data.ids[held], data.families[held], scores
        )
        criteria = evidence_criteria(result)
    return {
        "experiment": "E532",
        "scope": SCOPE,
        "fixed_answers": COVERAGE,
        "partition_sha256": hashes,
        "support": support,
        "original_grouped_oof_parity": parity,
        "e531_format_cohort_replay": "passed",
        "source_witness_sha256": {
            "e531_aggregate": E531_SHA,
            "e492_lock": BINDER.LOCK_SHA,
            "e492_fit": E528.E492_FIT_SHA,
            "e492_receipt": E528.E492_RECEIPT_SHA,
            "e492_raw_l2": E528.E492_PREDICTIONS_SHA,
            "e508_lock": E526.E508_LOCK_SHA,
            "e503_witness": E526.E503_TRAINING_SHA,
        },
        "fit_feature_energy": energy,
        "replication_direction_criteria": criteria,
        "supports_separate_replication": all(criteria.values()),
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
        BINDER.BindingError,
    ):
        parser.exit(
            1, "E532 input scope, historical replay or fixed comparison failed\n"
        )
    print(encoded)


if __name__ == "__main__":
    main()
