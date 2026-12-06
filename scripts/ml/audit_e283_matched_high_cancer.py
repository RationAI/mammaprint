"""Compare matched high-cancer epithelial states using frozen L2 heads."""

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

from scripts.ml import audit_e258_contiguous_adverse_layout as prior
from scripts.ml import audit_e265_mask_only_localization as fixed
from scripts.ml import audit_e269_matched_mask_evidence as spatial


LOCK = prior.REPORT / "e283-matched-high-cancer-lock.json"
CANCER_END = [0.925, 0.950, 0.975, 1.0]
PHASES = ("principal", "fixed_shifted_sensitivity")
PANELS = {
    "selected_grouped_OOF_high": 2,
    "selected_grouped_OOF_low": 4,
    "reused_archive_positive_misses": 3,
    "reused_archive_positive_correct": 3,
}
TOL = 1e-10


def match_one(low, high, tissue, cancer):
    cancer_delta = np.subtract.outer(
        cancer[low].astype("float64"), cancer[high].astype("float64")
    )
    tissue_delta = np.subtract.outer(tissue[low], tissue[high])
    cost = (cancer_delta / 0.025) ** 2 + (tissue_delta / 0.05) ** 2
    i, j = linear_sum_assignment(cost)
    assert len(i) == len(j) == min(len(low), len(high))
    return np.column_stack((low[i], high[j]))


def match_phase(tissue, masks, support, groups):
    assert masks.shape == (len(tissue), 2) and np.all((masks >= 0) & (masks <= 1))
    epi, cancer = masks.T
    high_cancer = cancer > 0.90
    target = high_cancer & (epi <= 0.50)
    comparator = high_cancer & (epi > 0.50)
    bins = np.searchsorted(
        np.asarray(CANCER_END, dtype=cancer.dtype), cancer, side="left"
    )
    assert np.all((bins >= 0) & (bins < len(CANCER_END)))
    rows_by_pair, blocks_by_pair = [], []
    counts = {
        "target_rows_in_eligible_strata": 0,
        "comparator_rows_in_eligible_strata": 0,
        "target_rows_in_strata_without_comparator": 0,
        "comparator_rows_in_strata_without_target": 0,
        "target_rows_unmatched_in_two_sided_strata": 0,
        "comparator_rows_unmatched_in_two_sided_strata": 0,
        "matched_joint_strata": 0,
    }
    for block, rows in groups:
        counts["target_rows_in_eligible_strata"] += int(target[rows].sum())
        counts["comparator_rows_in_eligible_strata"] += int(comparator[rows].sum())
        for tier in range(len(CANCER_END)):
            eligible = rows[bins[rows] == tier]
            low, high = eligible[target[eligible]], eligible[comparator[eligible]]
            if not len(low) or not len(high):
                counts["target_rows_in_strata_without_comparator"] += len(low)
                counts["comparator_rows_in_strata_without_target"] += len(high)
                continue
            matched = match_one(low, high, tissue, cancer)
            rows_by_pair.append(matched)
            blocks_by_pair.extend([block] * len(matched))
            counts["target_rows_unmatched_in_two_sided_strata"] += len(low) - len(
                matched
            )
            counts["comparator_rows_unmatched_in_two_sided_strata"] += len(high) - len(
                matched
            )
            counts["matched_joint_strata"] += 1
    pairs = (
        np.concatenate(rows_by_pair)
        if rows_by_pair
        else np.empty((0, 2), dtype="int64")
    )
    blocks = np.asarray(blocks_by_pair, dtype="int64")
    assert np.unique(pairs).size == pairs.size
    low, high = pairs.T
    assert np.all(target[low] & comparator[high] & (bins[low] == bins[high]))
    assert np.all(abs(tissue[low] - tissue[high]) <= 0.05 + 1e-7)
    assert np.all(abs(cancer[low] - cancer[high]) <= 0.025 + 1e-7)
    for role in ("target", "comparator"):
        other = "comparator" if role == "target" else "target"
        assert counts[f"{role}_rows_in_eligible_strata"] == (
            len(pairs)
            + counts[f"{role}_rows_in_strata_without_{other}"]
            + counts[f"{role}_rows_unmatched_in_two_sided_strata"]
        )
    return (
        pairs,
        blocks,
        {
            **support,
            **counts,
            "original_rows": len(tissue),
            "full_bag_target_rows": int(target.sum()),
            "full_bag_comparator_rows": int(comparator.sum()),
            "matched_pairs": len(pairs),
            "matched_blocks": len(np.unique(blocks)),
        },
    )


def prepare_masks(geometry, coverage, output, lock_sha):
    plan = {}
    summary = {}
    with np.load(geometry, allow_pickle=False) as scores:
        for ordinal, cover in enumerate(coverage):
            tag = f"p{ordinal}"
            xy, mpp, tissue, masks = (
                scores[f"{tag}_{k}"] for k in ("xy", "mpp", "tissue", "mask")
            )
            assert len(xy) == cover["original_tiles"] and cover["uncovered"] == 0
            summary[tag] = {}
            for name, key in zip(
                PHASES, spatial.spatial_plan(xy, mpp, tissue), strict=True
            ):
                info, groups = spatial.phase_groups(*key)
                pairs, blocks, summary[tag][name] = match_phase(
                    tissue.astype("float64"), masks, info, groups
                )
                plan[f"{tag}_{name}_pairs"] = pairs
                plan[f"{tag}_{name}_blocks"] = blocks
    plan["metadata"] = np.asarray(
        json.dumps(
            {
                "lock_sha256": lock_sha,
                "geometry_sha256": prior.sha(geometry),
                "worker_sha256": prior.sha(Path(__file__)),
                "pre_effect_support": summary,
                "used_head_or_outcome": False,
            },
            sort_keys=True,
        )
    )
    with output.open("xb") as stream:
        np.savez_compressed(stream, **plan)
    output.chmod(0o400)


def score_phase(bag, baseline, affine, centered, pairs, blocks, tissue, cancer, bound):
    if not len(pairs):
        return None
    x, w, b, sign = (bag[k] for k in ("x", "w", "b", "sign"))
    n, k = len(x), len(pairs)
    assert 0 < k < n and np.unique(pairs).size == 2 * k
    low, high = pairs.T
    diffs = centered[low] - centered[high]
    raw_contrast = float(np.mean(diffs))
    _, same_block = np.unique(blocks, return_inverse=True)
    block_means = np.bincount(same_block, weights=diffs) / np.bincount(same_block)
    changes = {}
    for label, rows in (("target", low), ("comparator", high)):
        removal = np.zeros(n, dtype=bool)
        removal[rows] = True
        pooled, affine_after = fixed.apply_direct(removal, x, w, b)
        raw_move = -math.fsum(centered[rows]) / (n - k)
        assert abs(affine_after - affine - raw_move) <= TOL
        assert abs(pooled - affine_after) <= bound
        changes[label] = {
            "raw_index_shift": pooled - baseline,
            "assay_signed_index_shift": sign * (pooled - baseline),
            "sign_changed": bool((baseline >= 0) != (pooled >= 0)),
        }
    raw_shift_diff = (
        changes["target"]["raw_index_shift"] - changes["comparator"]["raw_index_shift"]
    )
    expected_gap = -raw_contrast * k / (n - k)
    assert abs(raw_shift_diff - expected_gap) <= 2 * (bound + TOL)
    return {
        "raw_target_minus_comparator_evidence": raw_contrast,
        "raw_target_centered_evidence": float(centered[low].mean()),
        "raw_comparator_centered_evidence": float(centered[high].mean()),
        "assay_signed_target_minus_comparator_evidence": sign * raw_contrast,
        "equal_block_signed_evidence_contrast": sign * float(block_means.mean()),
        "fraction_blocks_with_adverse_target_contrast": float(
            np.mean(sign * block_means < 0)
        ),
        "raw_target_minus_comparator_removal_shift": raw_shift_diff,
        "assay_signed_target_minus_comparator_removal_shift": sign * raw_shift_diff,
        "mean_absolute_tissue_match_gap": float(
            np.mean(abs(tissue[low] - tissue[high]))
        ),
        "mean_absolute_cancer_match_gap": float(
            np.mean(abs(cancer[low] - cancer[high]))
        ),
        "match_dose_fraction_per_arm": k / n,
        "arms": changes,
    }


def direction(scores):
    if scores is None:
        return "unsupported"
    toward = scores["arms"]["target"]["assay_signed_index_shift"] > 0
    advantage = scores["assay_signed_target_minus_comparator_removal_shift"] > 0
    return {
        "target_removal_moved_toward_recorded_sign": toward,
        "target_removal_beats_equal_dose_comparator": advantage,
        "target_raw_evidence_below_comparator": scores[
            "raw_target_minus_comparator_evidence"
        ]
        < 0,
        "target_assay_signed_evidence_below_comparator": scores[
            "assay_signed_target_minus_comparator_evidence"
        ]
        < 0,
    }


def summarize(rows, original):
    summaries = [row["support"] for row in rows]
    support = {k: sum(row[k] for row in summaries) for k in summaries[0]}
    for key in (
        "original_rows",
        "complete_footprint_rows",
        "size_eligible_strata",
        "nonempty_physical_blocks",
        "rows_in_size_eligible_strata",
        "size_eligible_nonoverlapping_blocks",
    ):
        assert support[key] == original[key]
    supported = [row["scores"] for row in rows if row["scores"] is not None]
    result = {
        "support": {
            **support,
            "original_bags": len(rows),
            "supported_bags": len(supported),
            "matched_pairs_per_bag_range": [
                min(row["matched_pairs"] for row in summaries),
                max(row["matched_pairs"] for row in summaries),
            ],
        }
    }
    if not supported:
        return result
    medians = {
        key: float(np.median([row[key] for row in supported]))
        for key in supported[0]
        if key != "arms"
    }
    arms = {}
    for arm in ("target", "comparator"):
        values = [row["arms"][arm] for row in supported]
        arms[arm] = {
            "median_raw_index_shift": float(
                np.median([x["raw_index_shift"] for x in values])
            ),
            "median_assay_signed_index_shift": float(
                np.median([x["assay_signed_index_shift"] for x in values])
            ),
            "moves_toward_recorded_sign": sum(
                x["assay_signed_index_shift"] > 0 for x in values
            ),
            "sign_crossings": sum(x["sign_changed"] for x in values),
        }
    dirs = [direction(row) for row in supported]
    return {
        **result,
        "bag_medians": medians,
        "arm_medians_or_counts": arms,
        "direction_counts": {
            **{key: sum(row[key] for row in dirs) for key in dirs[0]},
            "target_removal_both_toward_and_better_than_comparator": sum(
                row["target_removal_moved_toward_recorded_sign"]
                and row["target_removal_beats_equal_dose_comparator"]
                for row in dirs
            ),
        },
    }


def score(geometry, plan, args, pins, expected):
    old = prior.read(
        prior.REPORT / "e258-contiguous-adverse-layout-lock.json", pins["e258_lock"]
    )
    roots = old["source_sha256"]
    e193 = prior.load_worker(prior.E193, roots["e193_complete_bag_reader"], "e283_read")
    e221 = prior.load_worker(
        prior.E221, roots["e221_float32_bound_worker"], "e283_bound"
    )
    inputs = prior.read(
        prior.REPORT / "e193-fixed-tissue-removal-bands-lock.json",
        roots["e193_input_lock"],
    )["inputs_sha256"]
    results = {phase: defaultdict(list) for phase in PHASES}
    high_oof = {}
    with (
        np.load(geometry, allow_pickle=False) as masks,
        np.load(plan, allow_pickle=False) as sealed,
        threadpool_limits(limits=2, user_api="blas"),
    ):
        meta = json.loads(str(sealed["metadata"].item()))
        assert (
            meta["lock_sha256"] == args.lock_sha256 and not meta["used_head_or_outcome"]
        )
        assert meta["worker_sha256"] == prior.sha(Path(__file__))
        assert meta["geometry_sha256"] == prior.sha(geometry)
        for phase, reader in enumerate((e193.training_inputs, e193.archived_inputs)):
            for i, bag in enumerate(reader(inputs)):
                ordinal = 6 * phase + i
                tag = f"p{ordinal}"
                for key, source in (("xy", "xy"), ("mpp", "mpp"), ("tissue", "score")):
                    assert np.array_equal(masks[f"{tag}_{key}"], bag[source])
                x, w, b, sign = (bag[k] for k in ("x", "w", "b", "sign"))
                baseline, affine = fixed.apply_direct(
                    np.zeros(len(x), dtype=bool), x, w, b
                )
                assert abs(baseline - bag["baseline"]) <= TOL
                raw = x @ w + b
                centered = raw - raw.mean()
                assert abs(raw.mean() - affine) <= TOL
                np.testing.assert_allclose(
                    centered, bag["z"] - bag["z"].mean(), atol=TOL, rtol=0
                )
                bound = e221.numeric_bound_fp32(x, w, b)
                assert abs(baseline - affine) <= bound
                tissue = masks[f"{tag}_tissue"].astype("float64")
                cancer = masks[f"{tag}_mask"][:, 1].astype("float64")
                computed = {}
                for name in PHASES:
                    pairs = sealed[f"{tag}_{name}_pairs"]
                    support = meta["pre_effect_support"][tag][name]
                    assert len(pairs) == support["matched_pairs"]
                    computed[name] = {
                        "support": support,
                        "scores": score_phase(
                            bag,
                            baseline,
                            affine,
                            centered,
                            pairs,
                            sealed[f"{tag}_{name}_blocks"],
                            tissue,
                            cancer,
                            bound,
                        ),
                    }
                correct = e221.same_sign(baseline, sign)
                if phase == 0:
                    assert not correct
                    panel = (
                        "selected_grouped_OOF_high"
                        if sign > 0
                        else "selected_grouped_OOF_low"
                    )
                    if sign > 0:
                        high_oof[ordinal] = {
                            name: direction(row["scores"])
                            for name, row in computed.items()
                        }
                else:
                    assert sign > 0
                    panel = (
                        "reused_archive_positive_correct"
                        if correct
                        else "reused_archive_positive_misses"
                    )
                for name, row in computed.items():
                    results[name][panel].append(row)
    anchor = prior.read(args.e280_selection, pins["e280_private_selection"])[
        "selected_case_ordinal"
    ]
    assert anchor in high_oof and len(high_oof) == 2
    (other,) = [rows for ordinal, rows in high_oof.items() if ordinal != anchor]
    summary = {}
    for name in PHASES:
        assert {k: len(v) for k, v in results[name].items()} == PANELS
        summary[name] = {
            "panels": {
                key: summarize(rows, expected[name]["panels"][key]["support"])
                for key, rows in results[name].items()
            },
            "high_oof_direction_only": {
                "E280_anchor": high_oof[anchor][name],
                "other_high_oof": other[name],
            },
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock-sha256", required=True)
    for key in ("e265-dir", "e280-selection", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    lock = prior.read(LOCK, args.lock_sha256)
    pins = lock["source_sha256"]
    for path, key in (
        (Path(fixed.__file__), "e265_worker"),
        (Path(spatial.__file__), "e269_worker"),
        (prior.REPORT / "e269-matched-mask-evidence-lock.json", "e269_lock"),
        (prior.REPORT / "e280-grouped-oof-matched-window-lock.json", "e280_lock"),
        (prior.REPORT / "e280-grouped-oof-matched-window-scores.json", "e280_results"),
        (prior.REPORT / "e277-gated-pair-ceiling-results.json", "e277_results"),
        (
            prior.REPORT / "mask-score-interaction-results/comparisons.csv",
            "e12_comparison",
        ),
    ):
        prior.pinned(path, pins[key])
    e265 = prior.read(
        prior.REPORT / "e265-mask-only-localization-lock.json", pins["e265_lock"]
    )["source_sha256"]
    assert e265["coordinate_only_geometry_and_mask_payload"] == pins["e265_geometry"]
    assert e265["coordinate_only_coverage_receipt"] == pins["e265_coverage"]
    assert e265["e258_candidate_geometry_and_input_lock"] == pins["e258_lock"]
    prior.pinned(Path(prior.__file__), e265["e258_physical_geometry_worker"])
    expected = prior.read(
        prior.REPORT / "e269-matched-mask-evidence-results.json", pins["e269_results"]
    )["phases"]
    geometry = prior.pinned(
        args.e265_dir / "exact_mask_geometry_no_outcomes.private.npz",
        pins["e265_geometry"],
    )
    coverage = prior.read(
        args.e265_dir / "coverage-receipt.private.json", pins["e265_coverage"]
    )["coverage"]
    assert (
        len(coverage) == 12
        and sum(row["original_tiles"] for row in coverage) == 102_989
    )
    args.output.mkdir(mode=0o700, exist_ok=False)
    plan = args.output / "prescoring-matches.private.npz"
    prepare_masks(geometry, coverage, plan, args.lock_sha256)
    result = {
        "experiment": "E283",
        "lock_sha256": args.lock_sha256,
        "worker_sha256": prior.sha(Path(__file__)),
        "prescoring_match_sha256": prior.sha(plan),
        "phases": score(geometry, plan, args, pins, expected),
        "new_tiles_or_weights_transferred": 0,
        "held_test_rows": 0,
        "cluster_jobs": 0,
        "new_fits": 0,
    }
    with (args.output / "aggregate.json").open("x") as stream:
        stream.write(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    print(
        json.dumps(
            {
                "bags": len(coverage),
                "phases": len(PHASES),
                "prescoring_match_sha256": result["prescoring_match_sha256"],
            }
        )
    )


if __name__ == "__main__":
    main()
