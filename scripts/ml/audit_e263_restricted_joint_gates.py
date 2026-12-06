"""Replay the original nested E135 gate memberships within the exact E262 pair."""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from scripts.ml import audit_e258_contiguous_adverse_layout as prior


ROOT = prior.REPORT
TMP = Path("/private/tmp")
E262 = TMP / "e262-disjoint-fields.6wgXzeO7"
E135 = TMP / "e135-stable-rescue-local"
E139 = TMP / "e139-mask-null-replay"
E37 = TMP / "mp-e37-l2-l4-mechanism.eEtbUyMY"
E81 = TMP / "e81-e37-l2-audit.AVPjTKPc"
MASK_SCORES = TMP / "e57-cm5-cutoff.s1SN6UaD/archive-preflight/l2-scores"
HEAD = TMP / "mammaprint-mask-followup-results.cVxDX3/report/ridge_heads.npz"
GATES = {"strict_OR": "or_e0.50_c0.90_r0.00um", "strict_AND": "and_e0.50_c0.90_r0.00um"}
TOL = 1e-10


def same_case_table(directory, wsi, columns, slide_pin, tile_pin):
    (obs,) = pq.read_table(
        prior.pinned((directory / "slides.parquet").resolve(strict=True), slide_pin),
        columns=[
            "id",
            "level",
            "mpp_x",
            "mpp_y",
            "stride_x",
            "stride_y",
            "tile_extent_x",
            "tile_extent_y",
        ],
        filters=[("path", "=", wsi)],
    ).to_pylist()
    assert (
        obs["level"],
        obs["stride_x"],
        obs["stride_y"],
        obs["tile_extent_x"],
        obs["tile_extent_y"],
    ) == (2, 112, 112, 224, 224)
    table = pq.read_table(
        prior.pinned((directory / "tiles.parquet").resolve(strict=True), tile_pin),
        columns=["x", "y", *columns],
        filters=[("slide_id", "=", obs["id"])],
    )
    assert not any(col.null_count for col in table.columns)
    xy = np.column_stack([table[dim].combine_chunks().to_numpy() for dim in ("x", "y")])
    assert len(np.unique(xy, axis=0)) == len(xy)
    return obs, xy, table


def exact_original_ledger(lock):
    pins = lock["source_sha256"]
    e262 = prior.read(
        ROOT / "e262-disjoint-fields-results.json", pins["e262_deidentified_result"]
    )
    handoff = prior.read(
        E262 / "registered-window-handoff.private.json",
        pins["e262_private_registered_geometry"],
    )
    provenance = prior.read(
        E262 / "registered-window-provenance.private.json",
        pins["e262_private_same_slide_provenance"],
    )
    e135 = prior.read(
        E135 / "verified-cross-source-outcome.json",
        pins["e135_exact_protected_receipt"],
    )
    assert (
        provenance["same_e135_e139_exact_slide_key"]
        and provenance["exact_original_affine_weights_and_intercept_equal"]
    )
    earlier = e135["receipt_metadata_sha256"]
    wsi = handoff["protected_source_wsi_path"]
    cases = prior.read(E37 / "case-set.private.json", earlier["e37_case_register"])
    (case,) = [r for r in cases if r["source_wsi_path"] == wsi]
    acquired = prior.read(E37 / "acquisition.private.json", earlier["e37_acquisition"])
    (bag,) = [
        r
        for r in acquired["records"]
        if r["tag"] == case["local_id"] and int(r["level"]) == 2
    ]
    assert (
        bag["sha256"]
        == earlier["original_cm5_embedding_parquet"]
        == provenance["same_original_bag_sha256"]
    )
    source = prior.load_worker(
        E81 / "audit.py",
        "c47c8a1673b3110207ad4a4514a3537530db2482add2c3556171eb5f3138abca",
        "e263_exact_archive_bag",
    )
    xy, matrix = source.load_bag(Path(bag["path"]), bag["sha256"])
    row_order = np.lexsort((xy[:, 1], xy[:, 0]))
    xy, matrix = xy[row_order], matrix[row_order].astype("float64")
    with np.load(
        prior.pinned(HEAD, provenance["original_affine_head_bank_sha256"]),
        allow_pickle=False,
    ) as heads:
        slot = np.flatnonzero(heads["model_ids"].astype(str) == "l2/cm5").item()
        w, b = heads["weights"][slot], float(heads["intercepts"][slot])

    old_verified = prior.read(
        ROOT / "e139-mask-deletion-spatial-null-verification.json",
        pins["e139_original_verification"],
    )
    old_receipt = prior.read(
        E139 / "prepared-input-receipt.private.json",
        old_verified["source_preparation_receipt_sha256"],
    )
    file_pin = pins["e139_exact_private_coordinates_categories_and_ledger"]
    assert (
        old_receipt["source_e135_private_receipt_sha256"]
        == pins["e135_exact_protected_receipt"]
    )
    assert (
        old_receipt["input_npz_sha256"]
        == file_pin
        == provenance["e139_membership_and_score_file_sha256"]
    )
    with np.load(
        prior.pinned(E139 / "locked-geometry-and-scores.private.npz", file_pin),
        allow_pickle=False,
    ) as old:
        zxy = old["tile_xy"]
        order = np.lexsort((zxy[:, 1], zxy[:, 0]))
        assert np.array_equal(zxy[order], xy)
        categories, ledger, touch = (
            old[k][order]
            for k in ("categories", "centered_evidence", "prior_field_touch")
        )
        baseline = float(old["original_score"])
    e139 = prior.read(
        ROOT / "e139-mask-deletion-spatial-null.json", pins["e139_original_result"]
    )
    assert old_verified["deidentified_result_sha256"] == pins["e139_original_result"]
    assert len(xy) == 12421 and int(touch.sum()) == 160

    original = prior.read(
        ROOT / "e173-l2-tissue-overlap-full-bag-lock.json",
        pins["e173_provenance_lock_for_original_tissue_overlap"],
    )["pins"]
    raw_tiling = (
        Path("outputs/qc-artifact-audit-20261102/source")
        / original["original_tiling_run_id"]
    )
    native, txy, raw = same_case_table(
        raw_tiling,
        wsi,
        ("tissue_overlap",),
        original["original_raw_slides_parquet_sha256"],
        original["original_raw_tiles_parquet_sha256"],
    )
    order = np.lexsort((txy[:, 1], txy[:, 0]))
    assert np.array_equal(txy[order], xy)
    tissue = raw["tissue_overlap"].combine_chunks().to_numpy()[order].astype("float64")
    assert np.all((tissue > 0.25) & (tissue <= 1.0))
    mpp = np.array([native["mpp_x"], native["mpp_y"]])
    np.testing.assert_allclose(mpp, handoff["native_l2_spacing_um"], atol=1e-10, rtol=0)
    _, sxy, historical = same_case_table(
        MASK_SCORES,
        wsi,
        ("epithelium_overlap", "cancer_overlap"),
        earlier["original_score_scan_slides.parquet"],
        earlier["original_score_scan_tiles.parquet"],
    )
    assert len(sxy) == 13944
    score_by_xy = {tuple(key): i for i, key in enumerate(sxy)}
    select = np.asarray([score_by_xy[tuple(key)] for key in xy])
    epi, cancer = (
        historical[k].combine_chunks().to_numpy()[select].astype("float64")
        for k in ("epithelium_overlap", "cancer_overlap")
    )
    keep_or, keep_and = (epi > 0.50) | (cancer > 0.90), (epi > 0.50) & (cancer > 0.90)
    assert np.array_equal(
        categories, keep_or.astype("uint8") + keep_and.astype("uint8")
    )
    assert (int(keep_or.sum()), int(keep_and.sum())) == (10177, 2329)

    windows = []
    for label in ("window-A", "window-B"):
        area = np.asarray(handoff["windows"][label]["physical_xyxy_um"]).reshape(2, 2)
        windows.append(
            ((xy * mpp >= area[0] - 1e-8) & ((xy + 224) * mpp <= area[1] + 1e-8)).all(
                axis=1
            )
        )
    assert not np.any(windows[0] & windows[1])
    witness = e262[
        "single_corrected_archived_witness_without_coordinates_or_case_values"
    ]
    assert [int(mask.sum()) for mask in windows] == witness["pair_removed_tiles"]
    e262_original = prior.read(
        E262 / "verified/panels.private.json", e262["private_panel_report_sha256"]
    )
    (supported,) = [
        r["two_window_favorable"]
        for r in e262_original["reused_archive_positive_misses"]
        if r["two_window_favorable"]["float32_sign_reachable"]
    ]
    grid = prior.Lattice(xy, mpp)
    anchors = grid.candidates(2000)[0]
    for mask, ordinal in zip(
        windows, supported["pair_candidate_ordinals"], strict=True
    ):
        assert np.array_equal(mask, grid.direct_membership(anchors[ordinal], 2000))
    assert (
        [int((mask & touch).sum()) for mask in windows]
        == provenance["prior_E81_context_tile_counts_in_each_two_window_removal"]
        == [0, 3]
    )
    old_bands = prior.read(
        ROOT / "e193-fixed-tissue-removal-bands-lock.json",
        pins["e193_original_tissue_band_and_source_lock"],
    )["method"]["bands"]
    assert old_bands == lock["matched_null"]["fixed_bands"][:-1]
    return (
        matrix,
        w,
        b,
        baseline,
        ledger,
        categories,
        tissue,
        touch,
        windows,
        e262,
        e139,
    )


def direct_fixed(removed, context):
    x, w, b, base, uncast, z, bound = context
    kept = ~removed
    n = int(kept.sum())
    assert n > 0
    mean = x[kept].mean(axis=0, dtype="float64")
    raw = float(mean @ w + b)
    cast = float(mean.astype("float32").astype("float64") @ w + b)
    score_delta = -math.fsum(z[removed]) / n
    assert abs(raw - uncast - score_delta) <= TOL and abs(cast - raw) <= bound
    return cast - base, bool(cast >= 0), abs(raw - uncast - score_delta)


def matched_joint(categories, strata, scores, n, draws, seed):
    counts = np.asarray([(categories < 1).sum(), (categories < 2).sum()], dtype="int64")
    retained = n - counts
    assert np.all(retained > 0)
    expected_mass = np.zeros(2, dtype="float64")
    for i in strata:
        before = categories[i]
        expected_mass += scores[i].mean() * np.array(
            [(before < 1).sum(), (before < 2).sum()]
        )
    rng = np.random.default_rng(seed)
    exact = np.empty((draws, 2), dtype="float64")
    assignments = np.empty((draws, len(categories)), dtype="uint8")
    for draw in range(draws):
        for i in strata:
            old = categories[i]
            new = rng.permutation(old)
            assert np.array_equal(
                np.bincount(old, minlength=3), np.bincount(new, minlength=3)
            )
            assignments[draw, i] = new
        nested = assignments[draw, :, None] < [1, 2]
        assert np.all(~nested[:, 0] | nested[:, 1]) and np.array_equal(
            nested.sum(axis=0), counts
        )
        exact[draw] = -scores @ nested / retained
    return exact, -expected_mass / retained, assignments


def describe(removed, windows, touched, context):
    delta, cross, parity = direct_fixed(removed, context)
    union = windows[0] | windows[1]
    return {
        "removed_tiles": int(removed.sum()),
        "removed_fraction_whole_original_bag": float(removed.mean()),
        "removed_in_each_frozen_window": [
            int((removed & slot).sum()) for slot in windows
        ],
        "fraction_of_frozen_524_tiles_removed": float(
            (removed & union).sum() / union.sum()
        ),
        "removed_old_E81_context_touch_tiles": int((removed & touched).sum()),
        "each_window_old_E81_context_touch_tiles_removed": [
            int((removed & touched & slot).sum()) for slot in windows
        ],
        "fixed_head_index_shift": delta,
        "crossed_from_negative_to_nonnegative": cross,
        "direct_raw_affine_parity_error": parity,
    }


def test_joint_support():
    scores = np.array([-2.0, 1.0, 0.3, -1.7, 1.2, 0.5])
    categories = np.array([0, 1, 2, 1, 2, 2], dtype="uint8")
    draws, mean, states = matched_joint(
        categories, [np.arange(3), np.arange(3, 6)], scores, 11, 30, 3
    )
    assert mean.shape == (2,) and states.shape == (30, 6)
    for i, row in enumerate(states):
        assert sorted(row[:3]) == [0, 1, 2] and sorted(row[3:]) == [1, 2, 2]
        for j in (0, 1):
            selected = row < (j + 1)
            assert (
                abs(draws[i, j] + math.fsum(scores[selected]) / (11 - selected.sum()))
                < TOL
            )


def run(lock):
    matrix, w, b, base, ledger, categories, tissue, touch, windows, e262, e139 = (
        exact_original_ledger(lock)
    )
    n = len(matrix)
    mean = matrix.mean(axis=0, dtype="float64")
    uncast = float(mean @ w + b)
    expected_base = float(mean.astype("float32").astype("float64") @ w + b)
    assert base < 0 and abs(expected_base - base) <= TOL
    projected = matrix @ w
    centered = projected - projected.mean()
    population_error = float(abs(centered - ledger).max())
    assert population_error <= TOL
    e221 = prior.load_worker(
        prior.E221,
        "efef8c8024b5b2d354520eb6d38ab42daf752b7a149d8a4cee065c839619beab",
        "e263_original_rounding_bound",
    )
    bound = e221.numeric_bound_fp32(matrix, w, b)
    context = (matrix, w, b, base, uncast, centered, bound)
    union = windows[0] | windows[1]
    oracle = describe(union, windows, touch, context)
    assert (
        oracle["removed_tiles"] == 524
        and oracle["crossed_from_negative_to_nonnegative"]
    )
    assert (
        abs(
            oracle["fixed_head_index_shift"]
            - e262[
                "single_corrected_archived_witness_without_coordinates_or_case_values"
            ]["direct_move_in_search_direction"]
        )
        <= TOL
    )

    historical = prior.read(
        ROOT / "e135-stable-rescue-mask-replay.json",
        lock["source_sha256"]["e135_original_result"],
    )
    full = {
        k: describe(categories < threshold, windows, touch, context)
        for threshold, k in enumerate(GATES, 1)
    }
    restricted = {
        k: describe(union & (categories < threshold), windows, touch, context)
        for threshold, k in enumerate(GATES, 1)
    }
    historical_context = {}
    for name, key in GATES.items():
        previous = historical["crossed_checks"][key]
        arm = full[name]
        assert arm["removed_tiles"] == previous["cm5_removed"]
        assert (
            abs(
                arm["fixed_head_index_shift"]
                + base
                - previous[
                    "cm5_only_reweighted_index_using_exact_float32_embedding_mean"
                ]
            )
            <= TOL
        )
        historical_context[name] = {
            "e135_full_gate_extra_outsiders": previous["outside_cm5_added"],
            "e135_complete_gate_pool_under_frozen_head_crosses_zero": previous[
                "exact_policy_mean_frozen_cm5_index"
            ]
            >= 0,
            "e135_historical_gate_pool_and_refit_crosses_zero": previous[
                "historical_policy_head_and_mean_index"
            ]
            >= 0,
        }
    assert e139["e135_replay_sha256"] == lock["source_sha256"]["e135_original_result"]

    selected = np.flatnonzero(union)
    bands = np.searchsorted(
        [pair[1] for pair in lock["matched_null"]["fixed_bands"]],
        tissue[selected],
        side="left",
    )
    assert np.all(bands < 4)
    window_ids = windows[1][selected].astype("int64")
    strata = []
    stratum_counts = []
    for extent in (0, 1):
        for band in range(4):
            ix = np.flatnonzero((window_ids == extent) & (bands == band))
            if len(ix):
                strata.append(ix)
                states = np.bincount(categories[selected[ix]], minlength=3)
                stratum_counts.append(
                    {
                        "window": extent + 1,
                        "band": band + 1,
                        "rows": len(ix),
                        "state_counts": states.tolist(),
                    }
                )
    assert sum(map(len, strata)) == 524
    draws = lock["matched_null"]["draws"]
    simulated, expected, members = matched_joint(
        categories[selected],
        strata,
        centered[selected],
        n,
        draws,
        lock["matched_null"]["seed"],
    )
    matches = {}
    exact_crosses = np.empty((draws, 2), dtype=bool)
    for j, key in enumerate(GATES):
        x = simulated[:, j]
        absolute = uncast + x
        crossing = absolute >= 0
        near = np.flatnonzero(abs(absolute) <= bound + TOL)
        for i in near:
            mask = np.zeros(n, dtype=bool)
            mask[selected] = members[i] < (j + 1)
            _, crossing[i], _ = direct_fixed(mask, context)
        exact_crosses[:, j] = crossing
        observed = restricted[key]["fixed_head_index_shift"]
        matches[key] = {
            "draws": draws,
            "exact_conditional_expected_affine_index_shift": float(expected[j]),
            "draw_affine_index_shift_p025_median_p975": np.quantile(
                x, [0.025, 0.50, 0.975]
            ).tolist(),
            "exact_original_pool_observed_minus_conditional_affine_expectation": float(
                observed - expected[j]
            ),
            "draws_affine_shift_at_or_above_original_pool_observed": int(
                (x >= observed).sum()
            ),
            "draws_crossing_negative_to_nonnegative": int(crossing.sum()),
            "near_zero_draws_recomputed_with_original_float32_head": len(near),
        }
    return {
        "original_cm5_rows": n,
        "frozen_two_window_rows": oracle["removed_tiles"],
        "e262_removal_oracle": oracle,
        "actual_two_window_restricted_gates": restricted,
        "historical_full_bag_original_CM5_in_core_gates": full,
        "historical_full_gate_outsiders_and_refits_context_only": historical_context,
        "same_windows_band_matched_joint_null": matches,
        "window_by_tissue_band_category_counts": stratum_counts,
        "joint_draws_both_gates_cross_zero": int(exact_crosses.all(axis=1).sum()),
        "joint_draws_either_gate_crosses_zero": int(exact_crosses.any(axis=1).sum()),
        "original_E81_context_touch_tiles": int(touch.sum()),
        "same_window_original_E81_context_touch_overlap": [
            int((slot & touch).sum()) for slot in windows
        ],
        "maximum_direct_centered_ledger_error": population_error,
        "uniform_original_float32_prediction_rounding_bound": bound,
        "new_models_fitted": 0,
        "new_image_access_or_transfers": 0,
        "held_test_rows": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lock = prior.read(ROOT / "e263-restricted-joint-gates-lock.json", args.lock_sha256)
    assert lock["matched_null"]["draws"] == 4096
    test_joint_support()
    with threadpool_limits(limits=2, user_api="blas"):
        data = run(lock)
    data.update(
        experiment="E263",
        analysis_lock_sha256=args.lock_sha256,
        worker_sha256=prior.sha(Path(__file__)),
        synthetic_joint_support_check_passed=True,
    )
    os.umask(0o077)
    with args.output.open("x") as out:
        out.write(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "source_bags": 1,
                "real_window_original_rows": 524,
                "paired_null_draws_per_gate": 4096,
            }
        )
    )


if __name__ == "__main__":
    main()
