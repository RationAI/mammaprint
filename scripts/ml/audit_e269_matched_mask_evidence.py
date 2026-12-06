"""Compare fixed mask scores with affine tile evidence within sealed spatial strata."""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, rankdata
from threadpoolctl import threadpool_limits

from scripts.ml import audit_e258_contiguous_adverse_layout as prior


REPORT = prior.REPORT
BLOCK = 2000
PHASES = ((0, 0), (1000, 1000))
TISSUE_END = np.arange(30, 101, 5) / 100.0
MIN_ROWS = 12
MIN_TAIL = 3
DRAW_COUNT = 4096
SEED = 26920261206
EPS = 1e-10
NAMES = (
    "epithelial",
    "cancer",
    "loose_AND",
    "loose_OR",
    "strict_AND",
    "strict_OR",
    "original_CM5_membership",
)


def spatial_plan(xy, mpp, tissue):
    lattice = prior.Lattice(xy, mpp)
    grid = lattice.grid
    support_lo = np.maximum(grid - 1, 0)
    support_hi = np.minimum(grid + 2, lattice.extent)
    nearby = lattice.sum_in(lattice.ones, support_lo, support_hi).astype("int64") - 1
    assert np.all((nearby >= 0) & (nearby <= 8)) and np.all(
        (tissue > 0.25) & (tissue <= 1.0)
    )
    tissue_band = np.searchsorted(TISSUE_END, tissue, side="left")
    assert np.all(tissue_band < len(TISSUE_END))
    lo, hi = xy * mpp, (xy + 224) * mpp
    parts = []
    for phase in PHASES:
        origin = np.asarray(phase)
        block = np.floor((lo - origin) / BLOCK).astype("int64")
        upper = origin + (block + 1) * BLOCK
        ready = (hi <= upper + prior.GEOMETRY_TOL).all(axis=1)
        eligible_rows = np.flatnonzero(ready)
        assert np.all(lo[ready] >= origin + block[ready] * BLOCK - prior.GEOMETRY_TOL)
        ids = np.column_stack((block[ready], tissue_band[ready], nearby[ready]))
        keys, assignment = np.unique(ids, axis=0, return_inverse=True)
        parts.append((eligible_rows, keys, assignment))
    return parts


def phase_groups(rows, keys, assignment):
    # A stable partition of eligible original rows by block, tissue interval and lattice density.
    counts = np.bincount(assignment, minlength=len(keys))
    order = np.argsort(assignment, kind="stable")
    bounds = np.r_[0, np.cumsum(counts)]
    lookup = np.unique(keys[:, :2], axis=0, return_inverse=True)[1]
    valid = np.flatnonzero(counts >= MIN_ROWS)
    block_ids, within = np.unique(lookup[valid], return_inverse=True)
    support = {
        "complete_footprint_rows": len(rows),
        "nonempty_physical_blocks": int(np.unique(lookup).size),
        "rows_in_size_eligible_strata": int(counts[valid].sum()),
        "size_eligible_strata": len(valid),
        "size_eligible_nonoverlapping_blocks": len(block_ids),
    }
    return support, [
        (int(block), rows[order[bounds[k] : bounds[k + 1]]])
        for block, k in zip(within, valid, strict=True)
    ]


def predictor_matrix(mask):
    epi, cancer = mask.T
    assert np.isfinite(mask).all() and np.all((mask >= 0) & (mask <= 1))
    ep_lo, ca_lo = epi > 0.25, cancer > 0.50
    ep_hi, ca_hi = epi > 0.50, cancer > 0.90
    return np.column_stack(
        (
            epi,
            cancer,
            ep_lo & ca_lo,
            ep_lo | ca_lo,
            ep_hi & ca_hi,
            ep_hi | ca_hi,
            np.ones(len(epi)),
        )
    )


def tails(z):
    k = len(z) // 4
    order = np.sort(z)
    low = np.flatnonzero(z < order[k] - EPS)
    high = np.flatnonzero(z > order[len(z) - 1 - k] + EPS)
    if len(low) < MIN_TAIL or len(high) < MIN_TAIL:
        return None
    assert len(set(low) & set(high)) == 0
    assert z[high].min() - z[low].max() > EPS
    return low, high


def auc_columns(low, high):
    joint = np.vstack((low, high))
    rank = rankdata(joint, axis=0, method="average")
    n, m = len(high), len(low)
    auc = (rank[m:].sum(axis=0) - n * (n + 1) / 2) / (n * m)
    assert np.all((auc >= 0) & (auc <= 1)) and auc[-1] == 0.5
    return auc, np.ptp(joint, axis=0) > 0


def phase_result(original_rows, plan, preds, z, tissue):
    support, groups = phase_groups(*plan)
    support.update(
        original_rows=original_rows,
        high_tail_rows=0,
        low_tail_rows=0,
        scored_matched_strata=0,
        tie_or_sparse_tail_excluded_strata=0,
    )
    by_block = defaultdict(list)
    gap = []
    occupancy_residual = []
    varying = np.zeros(len(NAMES), dtype="int64")
    for block, ix in groups:
        chosen = tails(z[ix])
        if chosen is None:
            support["tie_or_sparse_tail_excluded_strata"] += 1
            continue
        low, high = (ix[group] for group in chosen)
        auc, flags = auc_columns(preds[low], preds[high])
        varying += flags
        by_block[block].append(auc)
        gap.append(float(z[high].min() - z[low].max()))
        occupancy_residual.append(abs(float(tissue[high].mean() - tissue[low].mean())))
        support["high_tail_rows"] += len(high)
        support["low_tail_rows"] += len(low)
        support["scored_matched_strata"] += 1
    support["scored_nonoverlapping_blocks"] = len(by_block)
    auc = (
        None
        if not by_block
        else np.mean(
            [np.mean(block, axis=0) for block in by_block.values()], axis=0
        ).tolist()
    )
    return {
        "support": support,
        "slide_aucs": auc,
        "varying_strata_by_predictor": varying.tolist(),
        "minimum_observed_tie_separated_affine_gap": min(gap) if gap else None,
        "largest_absolute_within_band_tissue_mean_gap": max(occupancy_residual)
        if occupancy_residual
        else None,
    }


def prepare(lock_sha, geom, destination):
    arrays = {}
    with np.load(geom, allow_pickle=False) as inputs:
        for i in range(12):
            tag = f"p{i}"
            data = [inputs[f"{tag}_{k}"] for k in ("xy", "mpp", "tissue")]
            for j, phase in enumerate(spatial_plan(*data)):
                for suffix, array in zip(
                    ("rows", "keys", "assignment"), phase, strict=True
                ):
                    arrays[f"{tag}_phase{j}_{suffix}"] = array
    meta = {
        "lock_sha256": lock_sha,
        "coordinate_stage_sha256": prior.sha(geom),
        "no_evidence_or_outcomes_opened": True,
        "worker_sha256": prior.sha(Path(__file__)),
    }
    with destination.open("xb") as stream:
        np.savez_compressed(
            stream, **arrays, meta=np.asarray(json.dumps(meta, sort_keys=True))
        )
    print(
        json.dumps(
            {
                "plan_sha256": prior.sha(destination),
                "bags": 12,
                "physical_phases": len(PHASES),
            }
        )
    )


def panels_without_scores(groups):
    names = {
        "selected_grouped_OOF_low": ("selected_grouped_OOF_low",),
        "selected_grouped_OOF_high": ("selected_grouped_OOF_high",),
        "equal_side_grouped_OOF": (
            "selected_grouped_OOF_low",
            "selected_grouped_OOF_high",
        ),
        "reused_archive_positive_misses": ("reused_archive_positive_misses",),
        "reused_archive_positive_correct": ("reused_archive_positive_correct",),
        "equal_role_reused_archive_positive": (
            "reused_archive_positive_misses",
            "reused_archive_positive_correct",
        ),
    }
    return [(label, [groups[k] for k in keys]) for label, keys in names.items()]


def summarize_panel(parts, rng):
    entries = [r for group in parts for r in group]
    values = [
        np.asarray([r["slide_aucs"] for r in group if r["slide_aucs"] is not None])
        for group in parts
    ]
    support = {k: sum(r["support"][k] for r in entries) for k in entries[0]["support"]}
    support.update(
        total_bags=len(entries), bags_with_score=sum(len(group) for group in values)
    )
    support["admitted_strata_per_contributing_bag_range"] = (
        [min(n), max(n)]
        if (
            n := [
                r["support"]["scored_matched_strata"]
                for r in entries
                if r["slide_aucs"] is not None
            ]
        )
        else None
    )
    total_vary = np.sum([r["varying_strata_by_predictor"] for r in entries], axis=0)
    if not all(len(group) for group in values):
        return {
            "support": support,
            "stratum_with_variable_predictor": dict(
                zip(NAMES, total_vary.tolist(), strict=True)
            ),
            "summary_available": False,
        }
    observed = np.mean([v.mean(axis=0) for v in values], axis=0)
    sample = np.mean(
        [
            v[rng.integers(len(v), size=(DRAW_COUNT, len(v)))].mean(axis=1)
            for v in values
        ],
        axis=0,
    )
    gap = observed[0] - observed[1]
    sample_gap = sample[:, 0] - sample[:, 1]
    dropped = []
    for g, v in enumerate(values):
        for j in range(len(v)):
            if len(v) > 1:
                subset = np.delete(v, j, axis=0)
                vector = np.mean(
                    [
                        subset.mean(axis=0) if h == g else t.mean(axis=0)
                        for h, t in enumerate(values)
                    ],
                    axis=0,
                )
                dropped.append(float(vector[0] - vector[1]))
    summary = {
        name: {
            "high_vs_low_affine_tile_auc": float(observed[i]),
            "paired_whole_slide_bootstrap_95": np.quantile(
                sample[:, i], [0.025, 0.975]
            ).tolist(),
            "matched_strata_in_which_predictor_varies": int(total_vary[i]),
        }
        for i, name in enumerate(NAMES)
    }
    return {
        "support": support,
        "predictors": summary,
        "epithelial_minus_cancer_auc": float(gap),
        "paired_whole_slide_epithelial_minus_cancer_95": np.quantile(
            sample_gap, [0.025, 0.975]
        ).tolist(),
        "leave_one_slide_out_epithelial_minus_cancer_range": [
            min(dropped),
            max(dropped),
        ]
        if dropped
        else None,
        "fixed_signed_order": [
            NAMES[j] for j in np.argsort(-observed[:-1], kind="stable")
        ],
        "summary_available": True,
    }


def transfer_order(groups):
    train = groups["selected_grouped_OOF_high"]
    result = {}
    for key in ("reused_archive_positive_misses", "reused_archive_positive_correct"):
        test = groups[key]
        if not (train["summary_available"] and test["summary_available"]):
            result[key] = None
            continue
        a, b = (
            [
                item["predictors"][name]["high_vs_low_affine_tile_auc"]
                for name in NAMES[:-1]
            ]
            for item in (train, test)
        )
        tau = float(kendalltau(a, b, variant="b").statistic)
        result[key] = {
            "six_predictor_kendall_tau_b_of_fixed_signed_order": tau
            if np.isfinite(tau)
            else None,
            "OOF_high_epithelial_minus_cancer_auc": float(a[0] - a[1]),
            "archive_epithelial_minus_cancer_auc": float(b[0] - b[1]),
        }
    return result


def score(lock, pins, lock_sha, geom, plan, plan_sha, output):
    prior.pinned(plan, plan_sha)
    old = prior.read(
        REPORT / "e258-contiguous-adverse-layout-lock.json",
        pins["e258_complete_input_lock"],
    )
    roots = old["source_sha256"]
    e193 = prior.load_worker(
        prior.E193, roots["e193_complete_bag_reader"], "e269_original_cached_bags"
    )
    source = prior.read(
        REPORT / "e193-fixed-tissue-removal-bands-lock.json", roots["e193_input_lock"]
    )["inputs_sha256"]
    by_phase = [defaultdict(list) for _ in PHASES]
    parity = []
    direct = []
    with (
        np.load(plan, allow_pickle=False) as plans,
        np.load(geom, allow_pickle=False) as masks,
        threadpool_limits(limits=2, user_api="blas"),
    ):
        meta = json.loads(str(plans["meta"].item()))
        assert meta["lock_sha256"] == lock_sha and meta[
            "coordinate_stage_sha256"
        ] == prior.sha(geom)
        assert meta["no_evidence_or_outcomes_opened"] and meta[
            "worker_sha256"
        ] == prior.sha(Path(__file__))
        for partition, reader in enumerate(
            (e193.training_inputs, e193.archived_inputs)
        ):
            for i, bag in enumerate(reader(source)):
                tag = f"p{6 * partition + i}"
                for field, derived in (
                    ("xy", bag["xy"]),
                    ("mpp", bag["mpp"]),
                    ("tissue", bag["score"]),
                ):
                    assert np.array_equal(masks[f"{tag}_{field}"], np.asarray(derived))
                x, w, b = bag["x"], bag["w"], bag["b"]
                score = x @ w
                z = score - score.mean()
                parity.append(float(np.max(abs(z - (bag["z"] - bag["z"].mean())))))
                assert parity[-1] <= EPS
                baseline = float(
                    x.mean(axis=0, dtype="float64").astype("float32").astype("float64")
                    @ w
                    + b
                )
                direct.append(abs(baseline - bag["baseline"]))
                assert direct[-1] <= EPS
                features = predictor_matrix(masks[f"{tag}_mask"])
                tissue = masks[f"{tag}_tissue"]
                processed = []
                for j in range(len(PHASES)):
                    keys = tuple(
                        plans[f"{tag}_phase{j}_{k}"]
                        for k in ("rows", "keys", "assignment")
                    )
                    processed.append(phase_result(len(x), keys, features, z, tissue))
                # The clinical side and old score-correctness enter only after each fixed tail contrast.
                sign = bag["sign"]
                correct = (baseline >= 0) == (sign > 0)
                if partition == 0:
                    assert not correct
                    group = (
                        "selected_grouped_OOF_high"
                        if sign > 0
                        else "selected_grouped_OOF_low"
                    )
                else:
                    assert sign > 0
                    group = (
                        "reused_archive_positive_correct"
                        if correct
                        else "reused_archive_positive_misses"
                    )
                for j, result in enumerate(processed):
                    by_phase[j][group].append(result)
    assert len(parity) == 12
    former_lock = prior.read(
        REPORT / "e221-block-constrained-ceiling-lock.json", roots["e221_prior_lock"]
    )
    former_source = prior.read(
        REPORT / "e193-fixed-tissue-removal-bands.json",
        former_lock["inputs_sha256"]["E193_exact_existing_two_panel_archive"],
    )["outcomes"]
    half_training = former_source["training_OOF"]["strata"]
    half_archive = former_source["reused_archive_positive"]["strata"]
    expected_support = {
        "selected_grouped_OOF_high": half_training["recorded-positive misses"][
            "slides"
        ],
        "selected_grouped_OOF_low": half_training["recorded-negative misses"]["slides"],
        "reused_archive_positive_correct": half_archive["recorded-positive correct"][
            "slides"
        ],
        "reused_archive_positive_misses": half_archive["recorded-positive misses"][
            "slides"
        ],
    }
    result = {}
    for phase, groups in enumerate(by_phase):
        assert {k: len(v) for k, v in groups.items()} == expected_support
        reports = {
            label: summarize_panel(
                parts, np.random.default_rng(np.random.SeedSequence([SEED, phase, i]))
            )
            for i, (label, parts) in enumerate(panels_without_scores(groups))
        }
        result["principal" if phase == 0 else "fixed_shifted_sensitivity"] = {
            "phase_um": list(PHASES[phase]),
            "panels": reports,
            "same_side_OOF_to_archive_order_transfer": transfer_order(reports),
        }
    proof = {
        "experiment": "E269",
        "lock_sha256": lock_sha,
        "blind_geometric_plan_sha256": plan_sha,
        "worker_sha256": prior.sha(Path(__file__)),
        "cohort_scores_are_tile_evidence_not_slide_performance": True,
        "full_centered_affine_ledger_parity_max": max(parity),
        "original_intact_float32_score_parity_max": max(direct),
        "phases": result,
        "new_model_fits": 0,
        "new_tile_transfers": 0,
        "held_test_rows": 0,
    }
    output.mkdir(mode=0o700, exist_ok=False)
    for filename, value in (
        ("aggregate.json", proof),
        ("slide-support.private.json", by_phase),
    ):
        with (output / filename).open("x") as out:
            out.write(
                json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
    print(
        json.dumps({"bags": len(parity), "physical_phases": 2, "plan_sha256": plan_sha})
    )


def smoke():
    parts = tails(np.arange(12.0))
    assert (
        parts is not None
        and np.array_equal(parts[0], [0, 1, 2])
        and np.array_equal(parts[1], [9, 10, 11])
    )
    assert tails(np.r_[np.zeros(6), np.ones(6)]) is None
    low = np.array([[0, 0.2], [1, 0.2], [0, 0.2]])
    high = np.array([[1, 0.2], [0, 0.2], [1, 0.2]])
    tied = np.ones((3, 1))
    low = np.column_stack((low, tied))
    high = np.column_stack((high, tied))
    a, f = auc_columns(low, high)
    brute = (
        (high[:, None] > low[None, :]) + 0.5 * (high[:, None] == low[None, :])
    ).mean(axis=(0, 1))
    np.testing.assert_array_equal(a, brute)
    assert f.tolist() == [True, False, False]
    xy = np.array([(112 * x, 112 * y) for x in range(39) for y in range(25)])
    phases = spatial_plan(xy, np.array([0.96, 0.97]), np.ones(len(xy)))
    for phase in phases:
        support, groups = phase_groups(*phase)
        assert support["size_eligible_nonoverlapping_blocks"] > 1
        flat = np.concatenate([ix for _, ix in groups])
        assert len(flat) == len(np.unique(flat)) <= len(xy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "score"))
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--geometry-dir", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    lock = prior.read(REPORT / "e269-matched-mask-evidence-lock.json", args.lock_sha256)
    assert (
        lock["spatial_match"]["block_side_um"] == BLOCK
        and lock["spatial_match"]["minimum_original_tiles_per_stratum"] == MIN_ROWS
    )
    pins = lock["source_sha256"]
    prior.pinned(Path(prior.__file__), pins["e258_input_and_geometry_worker"])
    prior.pinned(
        REPORT / "e135-stable-rescue-mask-replay.json",
        pins["e135_original_gate_thresholds"],
    )
    prior.pinned(
        REPORT / "e265-mask-only-localization-lock.json", pins["e265_parent_lock"]
    )
    geom = prior.pinned(
        args.geometry_dir / "exact_mask_geometry_no_outcomes.private.npz",
        pins["e265_coordinate_only_mask_geometry"],
    )
    coverage = prior.read(
        args.geometry_dir / "coverage-receipt.private.json",
        pins["e265_coordinate_only_coverage_receipt"],
    )
    assert len(coverage["coverage"]) == 12 and all(
        row["uncovered"] == 0 for row in coverage["coverage"]
    )
    os.umask(0o077)
    smoke()
    if args.mode == "prepare":
        assert args.plan_sha256 is None and args.output is None
        prepare(args.lock_sha256, geom, args.plan)
    else:
        if args.plan_sha256 is None or args.output is None:
            parser.error(
                "score requires the already sealed plan digest and a fresh output directory"
            )
        score(
            lock, pins, args.lock_sha256, geom, args.plan, args.plan_sha256, args.output
        )


if __name__ == "__main__":
    main()
