"""Replay nested E135 in-core mask deletion against block-conditional assignments."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np


LOCK_SHA = "2484f76c30ec101f5daa823e6f84a839d5c5f2cd93bab29ef3e0b37e46f3be45"
ARMS = {
    "strict_or": "or_e0.50_c0.90_r0.00um",
    "strict_and": "and_e0.50_c0.90_r0.00um",
}
DRAWS = 4096
TOL = 1e-12


def check(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if path.is_symlink() or actual != expected:
        raise ValueError(f"Unexpected hash for {path.name}")
    return path


def occupancy_boundary(positions):
    occupied = set(map(tuple, positions.tolist()))
    return np.array(
        [
            any(
                neighbor not in occupied
                for neighbor in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
            )
            for x, y in positions
        ]
    )


def describe_residual(blocks, rows, touched, boundary):
    positive = np.sort(blocks[blocks > 0])[::-1]
    mass = math.fsum(positive)
    return {
        "positive_residual_sum": mass,
        "negative_residual_sum": math.fsum(blocks[blocks < 0]),
        "top_one_block_share_of_positive_residual": positive[0] / mass
        if len(positive)
        else None,
        "top_five_blocks_share_of_positive_residual": math.fsum(positive[:5]) / mass
        if len(positive)
        else None,
        "prior_field_touch_residual": math.fsum(rows[touched]),
        "outside_prior_fields_residual": math.fsum(rows[~touched]),
        "occupied_support_boundary_residual": math.fsum(rows[boundary]),
        "occupied_support_interior_residual": math.fsum(rows[~boundary]),
    }


def conditional_null(
    positions, score, membership, boundary, touched, baseline, spec, seed
):
    inside = ~touched if spec["omit_prior_field_touches"] else np.ones(len(score), bool)
    grid = positions[inside]
    edge = boundary[inside]
    field = touched[inside]
    cat = membership[inside]
    subset_mean = float(score[inside].mean())
    centered = score[inside] - subset_mean
    anchored_baseline = baseline + subset_mean - float(score.mean())
    groups = (grid + spec["xy_phase"]) // spec["block_side"]
    if spec["stratify_boundary"]:
        groups = np.column_stack((groups, edge))
    _, assignments = np.unique(groups, axis=0, return_inverse=True)
    blocks = [np.flatnonzero(assignments == i) for i in np.unique(assignments)]
    null_totals = np.zeros((2, DRAWS))
    means = np.zeros(2)
    variances = np.zeros(2)
    mutable_keep = np.zeros(2, dtype=int)
    mutable_drop = np.zeros(2, dtype=int)
    fixed_blocks = np.zeros(2, dtype=int)
    residual_by_row = np.zeros((2, len(cat)))
    residual_by_block = np.zeros((2, len(blocks)))
    kept = np.array([np.count_nonzero(cat >= each) for each in (1, 2)])
    if np.any(kept <= 0) or np.any(kept >= len(centered)):
        raise ValueError("Both policy arms need positive retained and dropped support")
    rng = np.random.default_rng(seed)
    for i, block in enumerate(blocks):
        codes = cat[block]
        evidence = centered[block]
        k = np.array([np.count_nonzero(codes >= each) for each in (1, 2)])
        n = len(block)
        p = k / n
        means += evidence.sum() * p
        randomized = (k > 0) & (k < n)
        fixed_blocks += ~randomized
        mutable_keep += k * randomized
        mutable_drop += (n - k) * randomized
        if randomized.any():
            permuted = rng.permuted(np.broadcast_to(codes, (DRAWS, n)), axis=1)
            for arm, level in enumerate((1, 2)):
                rows = permuted >= level
                if not np.all(rows.sum(axis=1) == k[arm]):
                    raise ValueError("The exact conditional mask count changed")
                null_totals[arm] += rows @ evidence
            variances += k * (n - k) * evidence.var() / (n - 1)
        else:
            null_totals += (evidence.sum() * p)[:, None]
        for arm, level in enumerate((1, 2)):
            contribution = (np.asarray(codes >= level, float) - p[arm]) * evidence
            residual_by_row[arm, block] = contribution / kept[arm]
            residual_by_block[arm, i] = math.fsum(contribution) / kept[arm]

    effects = {}
    for arm, (name, level) in enumerate(zip(ARMS, (1, 2), strict=True)):
        drawn = null_totals[arm] / kept[arm]
        select = cat >= level
        observed = math.fsum(centered[select]) / kept[arm]
        removed = len(centered) - kept[arm]
        dropped_form = (math.fsum(centered) - math.fsum(centered[~select])) / kept[arm]
        expectation = means[arm] / kept[arm]
        sd = math.sqrt(variances[arm]) / kept[arm]
        residual = observed - expectation
        if (
            abs(dropped_form - observed) > TOL
            or abs(math.fsum(residual_by_row[arm]) - residual) > TOL
            or abs(math.fsum(residual_by_block[arm]) - residual) > TOL
        ):
            raise ValueError(
                "Independent shift and additive residual arithmetic disagreed"
            )
        n_upper = int(np.count_nonzero(drawn >= observed - TOL))
        n_cross = int(np.count_nonzero(drawn >= -anchored_baseline))
        effects[name] = {
            "retained": int(kept[arm]),
            "dropped": int(removed),
            "observed_delta": observed,
            "observed_index_after_deletion": anchored_baseline + observed,
            "conditional_expected_delta": expectation,
            "conditional_sd_analytic": sd,
            "conditional_delta_mc_mean": float(drawn.mean()),
            "conditional_delta_mc_sd": float(drawn.std()),
            "observed_excess_over_spatial_expectation": residual,
            "null_quantiles_025_50_975": np.quantile(
                drawn, (0.025, 0.5, 0.975)
            ).tolist(),
            "null_draws_at_least_observed": n_upper,
            "upper_tail_plus_one_over_draws_plus_one": (n_upper + 1) / (DRAWS + 1),
            "null_draws_crossing_zero": n_cross,
            "null_crossing_fraction": n_cross / DRAWS,
            "strata_where_arm_assignment_is_fixed": int(fixed_blocks[arm]),
            "fraction_of_observed_retained_positions_in_mixed_strata": float(
                mutable_keep[arm] / kept[arm]
            ),
            "fraction_of_observed_dropped_positions_in_mixed_strata": float(
                mutable_drop[arm] / removed
            ),
        }
        if spec["name"] == "block_16":
            effects[name]["residual_spatial_concentration"] = describe_residual(
                residual_by_block[arm], residual_by_row[arm], field, edge
            )
    return {
        "input_rows": len(cat),
        "context_touch_rows": int(field.sum()),
        "support_boundary_rows": int(edge.sum()),
        "occupied_strata": len(blocks),
        "original_or_rebased_frozen_index": anchored_baseline,
        "observed_nested_category_counts": np.bincount(cat, minlength=3).tolist(),
        "arms": effects,
    }


def run(args):
    lock = json.loads(check(args.lock, LOCK_SHA).read_bytes())
    e135 = json.loads(check(args.e135, lock["e135_replay_sha256"]).read_bytes())
    with np.load(check(args.input, args.input_sha256), allow_pickle=False) as data:
        xy, score, membership, touched = (
            data[k]
            for k in ("tile_xy", "centered_evidence", "categories", "prior_field_touch")
        )
        baseline = float(data["original_score"])
    expected_n = e135["verification"]["superset_inclusion_and_equal_cardinality_proof"][
        "cm5_original_parquet_rows"
    ]
    if (
        len(score) != expected_n
        or xy.shape != (expected_n, 2)
        or xy.dtype.kind not in "ui"
        or score.shape != membership.shape
        or score.shape != touched.shape
        or score.ndim != 1
        or touched.dtype != bool
        or membership.dtype.kind not in "ui"
        or set(membership) != {0, 1, 2}
        or not np.isfinite(score).all()
        or not touched.any()
        or not math.isclose(
            baseline, e135["original_cm5_frozen_head_index"], abs_tol=TOL, rel_tol=0
        )
        or abs(float(score.mean())) > TOL
    ):
        raise ValueError(
            "Input scope or coordinates differ from the original E135 support"
        )
    stride = lock["spatial_lattice"]["stride_px"]
    origin = xy.min(axis=0)
    positions = (xy - origin) // stride
    if not np.array_equal(origin + stride * positions, xy) or len(
        np.unique(xy, axis=0)
    ) != len(xy):
        raise ValueError("Full CM5 lattice coordinates failed the exact identity check")
    boundary = occupancy_boundary(positions)
    scenarios = {}
    for i, spec in enumerate([lock["primary"], *lock["sensitivities"]]):
        scenario = conditional_null(
            positions,
            score,
            membership,
            boundary,
            touched,
            baseline,
            spec,
            lock["base_seed"] + i,
        )
        scenarios[spec["name"]] = scenario
    for name, old in ARMS.items():
        got = scenarios[lock["primary"]["name"]]["arms"][name]
        then = e135["crossed_checks"][old]
        if (
            got["retained"] != then["cm5_retained"]
            or got["dropped"] != then["cm5_removed"]
            or abs(got["observed_delta"] - then["cm5_only_reweighted_index_delta"])
            > TOL
        ):
            raise ValueError(
                "Frozen in-core gate membership or score shift differs from E135"
            )
    report = {
        "experiment": "E139",
        "status": "verified_one_archived_case",
        "lock_sha256": LOCK_SHA,
        "e135_replay_sha256": lock["e135_replay_sha256"],
        "conditional_draws_per_scenario": DRAWS,
        "scope": lock["cohort"],
        "null_and_limits": lock["conditional_null"] + " " + lock["limits"],
        "results": scenarios,
    }
    with args.output.open("x") as handle:
        json.dump(report, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("lock", "e135", "input", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--input-sha256", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
