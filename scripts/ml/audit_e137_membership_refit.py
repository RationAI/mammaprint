"""Cross frozen L2 mean representations and ridge heads on the E131 archive."""

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest
from scripts.ml import audit_e131_mask_policy_errors as prior


LOCK_SHA = "32c67750679a2c1f2a1a83171bd283cd70713469b961159f73bbee822f060757"
CORNERS = ("baseline", "membership_only", "refit_only", "combined")
COMPONENTS = ("membership", "refit", "interaction", "total")


@dataclass
class RidgeHead:
    weight: np.ndarray
    bias: float
    center: np.ndarray
    target_mean: float
    centered_training: np.ndarray
    dual: np.ndarray

    def direct(self, values):
        return (
            (values - self.center) @ self.centered_training.T
        ) @ self.dual + self.target_mean


def affine_ridge(features, target, alpha):
    center = features.mean(axis=0)
    centered = features - center
    y_mean = float(target.mean())
    gram = centered @ centered.T
    gram.flat[:: len(gram) + 1] += alpha
    dual = cho_solve(
        cho_factor(gram, lower=True, check_finite=False),
        target - y_mean,
        check_finite=False,
    )
    weight = centered.T @ dual
    return RidgeHead(weight, y_mean - center @ weight, center, y_mean, centered, dual)


def max_error(first, second, tolerance, *, check_sign=False):
    delta = float(np.max(np.abs(first - second)))
    if not np.isfinite(delta) or delta > tolerance:
        raise ValueError(
            f"Independent numeric replay did not reproduce (error {delta:.3g})"
        )
    if check_sign and not np.array_equal(first >= 0, second >= 0):
        raise ValueError("Exact zero-cutoff signs failed parity")
    return delta


def crossed(x0, xp, w0, b0, wp, bp, tolerance):
    corners = np.column_stack((x0 @ w0 + b0, xp @ w0 + b0, x0 @ wp + bp, xp @ wp + bp))
    dx, dw = xp - x0, wp - w0
    m, r, interaction = dx @ w0, x0 @ dw + (bp - b0), dx @ dw
    total = corners[:, 3] - corners[:, 0]
    effects = np.column_stack((m, r, interaction, total))
    via_scores = np.column_stack(
        (
            corners[:, 1] - corners[:, 0],
            corners[:, 2] - corners[:, 0],
            (corners[:, 3] - corners[:, 2]) - (corners[:, 1] - corners[:, 0]),
            total,
        )
    )
    error = max(
        max_error(effects, via_scores, tolerance),
        max_error(m + r + interaction, total, tolerance),
    )
    return corners, effects, error


def transition(baseline_wrong, next_wrong):
    return {
        "wrong": int(next_wrong.sum()),
        "corrected": int((baseline_wrong & ~next_wrong).sum()),
        "introduced": int((~baseline_wrong & next_wrong).sum()),
    }


def overlap(first, second, combined):
    return {
        "membership_and_refit": int((first & second).sum()),
        "membership_only": int((first & ~second).sum()),
        "refit_only": int((second & ~first).sum()),
        "combined_after_both": int((combined & first & second).sum()),
        "combined_after_membership_only": int((combined & first & ~second).sum()),
        "combined_after_refit_only": int((combined & ~first & second).sum()),
        "combined_after_neither_alone": int((combined & ~first & ~second).sum()),
        "membership_change_absent_in_combined": int((first & ~combined).sum()),
        "refit_change_absent_in_combined": int((second & ~combined).sum()),
    }


def per_policy(corners, effects, target, epsilon):
    wrong = (corners >= 0) != target[:, None]
    base = wrong[:, 0]
    fixed = base[:, None] & ~wrong[:, 1:]
    broken = ~base[:, None] & wrong[:, 1:]
    additive_wrong = ((corners[:, 1] + corners[:, 2] - corners[:, 0]) >= 0) != target
    directions = np.sign(np.where(np.abs(effects[:, :2]) > epsilon, effects[:, :2], 0))
    agreement = directions.prod(axis=1)
    return {
        "corners": {
            name: transition(base, wrong[:, i]) for i, name in enumerate(CORNERS)
        },
        "membership_and_refit_disagree_on_sign_rows": int(
            (wrong[:, 1] != wrong[:, 2]).sum()
        ),
        "correction_overlap": overlap(*fixed.T),
        "introduction_overlap": overlap(*broken.T),
        "additive_to_combined": transition(additive_wrong, wrong[:, 3]),
        "interaction_flips_relative_to_additive": int(
            (additive_wrong != wrong[:, 3]).sum()
        ),
        "membership_and_refit_numerical_direction": {
            "same_nonzero": int((agreement > 0).sum()),
            "opposite_nonzero": int((agreement < 0).sum()),
            "either_effect_near_zero": int((agreement == 0).sum()),
        },
        "absolute_index_drift": {
            name: {
                "median": float(np.median(np.abs(component))),
                "p95": float(np.quantile(np.abs(component), 0.95)),
            }
            for name, component in zip(COMPONENTS, effects.T, strict=True)
        },
    }


def group_report(corners, effects, target, epsilon):
    by_policy = {
        name: per_policy(data, effects[name], target, epsilon)
        for name, data in corners.items()
    }
    a = np.stack(list(corners.values()))
    wrong = (a >= 0) != target[None, :, None]
    baseline = wrong[0, :, 0]
    if not np.array_equal(wrong[:, :, 0], np.broadcast_to(baseline, wrong.shape[:2])):
        raise ValueError("CM5 baseline columns differ across arms")
    rescues = (baseline[None, :, None] & ~wrong[:, :, 1:]).any(axis=0)
    introductions = (~baseline[None, :, None] & wrong[:, :, 1:]).any(axis=0)
    summary = {
        "rows": len(target),
        "baseline_wrong": int(baseline.sum()),
        "distinct_any_policy_corrected": dict(
            zip(CORNERS[1:], rescues.sum(axis=0).tolist(), strict=True)
        ),
        "distinct_any_policy_introduced": dict(
            zip(CORNERS[1:], introductions.sum(axis=0).tolist(), strict=True)
        ),
        "correction_overlap_any_policy": overlap(*rescues.T),
        "introduction_overlap_any_policy": overlap(*introductions.T),
        "by_policy": by_policy,
    }
    return summary, rescues


def family_omission(rescues, families):
    groups = np.unique(families)
    counts = np.stack([rescues[families != f].sum(axis=0) for f in groups])
    return {
        "families": len(groups),
        "any_policy_rescues_range": {
            key: [int(values.min()), int(values.max())]
            for key, values in zip(CORNERS[1:], counts.T, strict=True)
        },
    }


def audit(args):
    lock = prior.json_lock(args.design, LOCK_SHA)
    prior.checked(Path(prior.__file__), lock["e131_worker_sha256"])
    plan = prior.json_lock(args.e131_lock, lock["e131_protocol_sha256"])
    aggregate = prior.json_lock(args.e131_public, lock["e131_aggregate_sha256"])
    if lock["cutoff"] != 0 or aggregate["fixed_arm_order"] != plan["policy_ids"]:
        raise ValueError("Policy universe or the archived zero-index rule differs")
    pins = plan["input_sha256"]
    config = prior.json_lock(args.original_config, pins["source_config"])
    manifest = prior.json_lock(args.fit / "manifest.json", pins["source_fit_manifest"])
    slides, records, splits, y, folds, ids, order, pool, counts = prior.load_cohort(
        args, plan, config, manifest
    )
    families = np.array([prior.canonical_family(s) for s in records])
    _, purged, removed = prior.contexts(splits, folds, families)
    fit, val = purged[0]
    if (
        removed != aggregate["fixed_alpha_family_side_purges"]
        or len(val) != lock["archive_rows"]
    ):
        raise ValueError("Frozen fold or normalized accession-family exclusion changed")
    if len(fit) + removed["archived_val"] != lock["training_roster_rows"]:
        raise ValueError("Unexpected fitted training scope")
    arms = plan["policy_ids"]
    with np.load(
        prior.checked(args.e131_private, lock["e131_private_archive_sha256"]),
        allow_pickle=False,
    ) as data:
        if not (
            np.array_equal(data["slide_ids"], slides[val])
            and np.array_equal(data["records"], records[val])
            and np.array_equal(data["labels"], y[val])
            and data["policy_ids"].tolist() == arms
        ):
            raise ValueError("Archived row roster, indices or mask order changed")
        sealed = {mode: data[mode] for mode in prior.COMPARISONS}
        persistent = data["prior_persistent"]
    baseline_e08 = np.zeros(len(slides))
    baseline_e08[val] = sealed["historical_groups"][:, 0]
    recovered, e08_error = prior.reproduce_e08(
        args, plan, slides, records, y, baseline_e08, val
    )
    if not np.array_equal(recovered, persistent):
        raise ValueError("E08 persistent tiers do not independently reproduce")
    with np.load(
        prior.checked(args.head_bank, lock["original_head_bank_sha256"]),
        allow_pickle=False,
    ) as data:
        heads = data["model_ids"].astype(str).tolist()
        selected = [heads.index(f"l2/{arm}") for arm in arms]
        old_weights, old_biases = (
            data["weights"][selected],
            data["intercepts"][selected],
        )
    tol, epsilon = lock["index_parity_tolerance"], lock["effect_zero_tolerance"]
    modes = {mode: {"corners": {}, "effects": {}} for mode in sealed}
    select_counts, numeric = {}, {}
    fixed = "fixed_alpha_family_safe"
    historical = "historical_groups"
    for j, arm in enumerate(arms):
        index = np.flatnonzero(ids == arm).item()
        mask_counts = counts[index, order]
        select_counts[arm] = {
            "purged_fit_fallback_rows": int((mask_counts[fit] == 0).sum()),
            "archive_fallback_rows": int((mask_counts[val] == 0).sum()),
        }
        raw = pool[index, order].astype(float)
        head = affine_ridge(raw[fit], y[fit], prior.FAMILY_ALPHA)
        x = raw[val]
        e131_direct = prior.ridge_predictions(
            raw @ raw.T, y, fit, val, prior.FAMILY_ALPHA
        )
        current_diag = x @ head.weight + head.bias
        old_diag = x @ old_weights[j] + old_biases[j]
        numeric[arm] = {
            "e131_worker_replay_max_abs": max_error(
                e131_direct, sealed[fixed][:, j], tol, check_sign=True
            ),
            "primary_diagonal_max_abs": max_error(
                current_diag, sealed[fixed][:, j], tol, check_sign=True
            ),
            "historical_diagonal_max_abs": max_error(
                old_diag, sealed[historical][:, j], tol, check_sign=True
            ),
        }
        if j == 0:
            x0, base_head = x, head
            continue
        primary, effects, error = crossed(
            x0, x, base_head.weight, base_head.bias, head.weight, head.bias, tol
        )
        dual_scores = np.column_stack(
            (base_head.direct(x0), base_head.direct(x), head.direct(x0), head.direct(x))
        )
        historical_panel, historical_effect, old_error = crossed(
            x0, x, old_weights[0], old_biases[0], old_weights[j], old_biases[j], tol
        )
        numeric[arm].update(
            primary_all_corners_dual_replay_max_abs=max_error(
                primary, dual_scores, tol, check_sign=True
            ),
            primary_affine_decomposition_max_abs=error,
            historical_affine_decomposition_max_abs=old_error,
        )
        for mode, panel, pieces in (
            (fixed, primary, effects),
            (historical, historical_panel, historical_effect),
        ):
            max_error(panel[:, [0, 3]], sealed[mode][:, [0, j]], tol, check_sign=True)
            modes[mode]["corners"][arm] = panel
            modes[mode]["effects"][arm] = pieces
    reference = y[val]
    active = (
        counts[[np.flatnonzero(ids == a).item() for a in arms]][:, order][:, val] > 0
    ).all(axis=0)
    subsets = {
        "all": np.ones(len(val), dtype=bool),
        "common_nonempty": active,
        "e08_persistent_all": persistent,
        "e08_persistent_strong_positive": persistent & (reference >= prior.STRONG),
        "e08_persistent_strong_negative": persistent & (reference <= -prior.STRONG),
    }
    report = {}
    for mode, arrays in modes.items():
        report[mode] = {}
        for name, subset in subsets.items():
            group_key = (
                "all_selected_masks_nonempty" if name == "common_nonempty" else name
            )
            expected = aggregate["comparisons"][mode]["val"][group_key]
            group, rescues = group_report(
                {arm: a[subset] for arm, a in arrays["corners"].items()},
                {arm: a[subset] for arm, a in arrays["effects"].items()},
                reference[subset] >= 0,
                epsilon,
            )
            if (
                group["rows"],
                group["baseline_wrong"],
                group["distinct_any_policy_corrected"]["combined"],
            ) != (
                expected["rows"],
                expected["cm5_wrong"],
                expected["oracle_rescued_cm5_misses"],
            ):
                raise ValueError(
                    "Combined transition denominators differ from sealed E131"
                )
            for arm, row in group["by_policy"].items():
                ref = expected["arms"][arm]
                if row["corners"]["combined"] != {
                    "wrong": ref["wrong"],
                    "corrected": ref["corrected_vs_cm5"],
                    "introduced": ref["introduced_vs_cm5"],
                }:
                    raise ValueError(
                        "Combined transitions do not exactly reproduce E131"
                    )
            if name in (
                "e08_persistent_strong_positive",
                "e08_persistent_strong_negative",
            ):
                group["leave_one_normalized_family_out"] = family_omission(
                    rescues, families[val][subset]
                )
            report[mode][name] = group
    result = {
        "experiment": "E137",
        "analysis_lock_sha256": LOCK_SHA,
        "analysis_worker_sha256": file_digest(Path(__file__)),
        "e131_protocol_sha256": prior.LOCK_SHA,
        "shared_arms_in_order": arms,
        "test_rows_opened": 0,
        "fixed_alpha": prior.FAMILY_ALPHA,
        "archive_purged_fit_rows": len(fit),
        "normalized_family_fit_rows_removed": removed["archived_val"],
        "e08_baseline_replay_max_abs": e08_error,
        "tile_selection_fallback_rows": select_counts,
        "numeric_parity": numeric,
        "comparisons": report,
    }
    with args.output.open("x") as output:
        json.dump(result, output, indent=2, sort_keys=True, allow_nan=False)
        output.write("\n")
    np.savez(
        args.private_result.open("xb"),
        labels=reference,
        slide_ids=slides[val],
        records=records[val],
        persistent=persistent,
        arm_order=np.asarray(arms[1:]),
        **{
            f"{m}_{kind}": np.stack([arrays[kind][arm] for arm in arms[1:]])
            for m, arrays in modes.items()
            for kind in ("corners", "effects")
        },
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for value in (
        "design",
        "e131-lock",
        "e131-public",
        "e131-private",
        "fit",
        "pooled",
        "original-config",
        "persistent-private",
        "persistent-public",
        "head-bank",
        "output",
        "private-result",
    ):
        parser.add_argument(f"--{value}", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.private_result.parent.stat().st_mode & 0o077
        or args.output.exists()
        or args.private_result.exists()
    ):
        parser.error(
            "Require new output paths and owner-only protected output directory"
        )
    with threadpool_limits(limits=2):
        audit(args)


if __name__ == "__main__":
    main()
