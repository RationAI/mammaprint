"""Replay exactly the four previously scored-mask-selected E301 H&E regions."""

import argparse
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import audit_e296_matched_oof_controls as source
from scripts.ml.audit_e258_contiguous_adverse_layout import Lattice
from scripts.ml.audit_e265_mask_only_localization import apply_direct


LOCK = source.REPORT / "e305-registered-control-field-effects-lock.json"
TISSUE_END = (0.35, 0.45, 0.50, 1.0)
CANCER_END = (0.925, 0.95, 0.975, 1.0)
ROLES = ("low_epithelial_target", "high_epithelial_comparator")
CONTROL_DRAWS = 4096


def band_index(values, endpoints):
    bands = np.searchsorted(
        np.asarray(endpoints, dtype=values.dtype), values, side="left"
    )
    source.require(
        np.all(bands < len(endpoints)), "Stored support lies outside score bins"
    )
    return bands


def reconstruct_fields(xy, pitch, tissue, masks, request, notes):
    epi, cancer = masks.T
    tissue_band = band_index(tissue, TISSUE_END)
    cancer_band = band_index(cancer, CANCER_END)
    high = cancer > 0.90
    low = high & (epi <= 0.50)
    matches = {}
    lattice = Lattice(xy, pitch)
    for field in request["fields"]:
        role = field["role"]
        private_center = field["protected_native_l2_center_xy"]
        index = np.flatnonzero(np.all(xy.astype(float) + 112 == private_center, axis=1))
        source.require(index.size == 1, "Fixed registered center not found")
        full = lattice.direct_membership(int(index[0]), 2000)
        comparison = next(row for row in notes if row["role"] == role)
        source.require(
            full.sum()
            == field["matched_tile_count"]
            == comparison["full_footprint_tiles"]
            and (full & high).sum()
            == field["high_cancer_count"]
            == comparison["high_cancer_tiles"]
            and (full & low).sum()
            == field["low_epithelial_high_cancer_count"]
            == comparison["low_epithelial_among_high_cancer"]
            and np.bincount(tissue_band[full], minlength=4).tolist()
            == field["tissue_band_counts"]
            and np.bincount(cancer_band[full & high], minlength=4).tolist()
            == field["high_cancer_bin_counts"],
            "Fixed registered footprint, mask support or prior H&E join changed",
        )
        matches[role] = {
            "all": full,
            "high_cancer": full & high,
            "joint_disagreement": full & low,
        }
    a, b = [matches[role] for role in ROLES]
    source.require(
        not np.any(a["all"] & b["all"])
        and a["all"].sum() == b["all"].sum()
        and a["high_cancer"].sum() == b["high_cancer"].sum(),
        "Registered fields overlap or lost their matched dose",
    )
    return matches, 4 * tissue_band + cancer_band


def measure(
    raw, weight, intercept, original, original_affine, centered, removed, bound
):
    retained = len(raw) - int(removed.sum())
    source.require(0 < retained < len(raw), "Removal dose is empty or complete")
    pooled, affine = apply_direct(removed, raw, weight, intercept)
    exact_delta = -float(centered[removed].sum()) / retained
    source.require(
        abs(affine - original_affine - exact_delta) <= source.TOL
        and abs(pooled - affine) <= bound,
        "Direct and affine retained-index shifts disagree",
    )
    return {
        "removed": int(removed.sum()),
        "retained": retained,
        "mean_removed_tile_evidence_minus_intact": float(centered[removed].mean()),
        "direct_index_shift": float(pooled - original),
        "affine_index_shift": exact_delta,
        "introduces_wrong_sign": bool(pooled < 0),
    }


def location_control(centered, support, low, strata, control_slot):
    rng = np.random.default_rng(30520261206 + control_slot)
    removed_mass = np.zeros(CONTROL_DRAWS)
    expected_mass = 0.0
    mass_variance = 0.0
    variable = 0
    for stratum in np.unique(strata[support]):
        available = np.flatnonzero(support & (strata == stratum))
        k = int(low[available].sum())
        values = centered[available]
        expected_mass += k * values.mean()
        if k == len(available):
            removed_mass += values.sum()
        elif k:
            variable += 1
            mass_variance += (
                k * (len(available) - k) * values.var() / (len(available) - 1)
            )
            for i in range(CONTROL_DRAWS):
                removed_mass[i] += centered[
                    rng.choice(available, k, replace=False)
                ].sum()
    retained = len(centered) - int(low.sum())
    null_shifts = -removed_mass / retained
    observed = -centered[low].sum() / retained
    expectation = -expected_mass / retained
    standard_error = float(np.sqrt(mass_variance / CONTROL_DRAWS) / retained)
    source.require(
        abs(null_shifts.mean() - expectation) <= 8 * standard_error + source.TOL,
        "Simulated conditional mean does not reproduce the exact finite-population expectation",
    )
    return {
        "draws": CONTROL_DRAWS,
        "variable_strata": variable,
        "mean_affine_index_shift": float(null_shifts.mean()),
        "exact_expected_affine_index_shift": float(expectation),
        "central_95pct_affine_index_shift": np.quantile(
            null_shifts, [0.025, 0.975]
        ).tolist(),
        "fraction_at_least_as_favorable_as_observed": float(
            np.mean(null_shifts >= observed)
        ),
        "observed_minus_null_mean": float(observed - null_shifts.mean()),
    }


def replay_control(paths, contract, row, request, notes, geometry, head_data, transfer):
    choice = row["control_private"]
    ordinal, fold = choice["ordinal"], choice["fold"]
    anchor, alias = contract["anchor"], contract["phase_key"]
    source.require(
        anchor == row["anchor"] == transfer["pair"]
        and choice["slide_id"] == head_data["slides"][ordinal]
        and choice["family"] == head_data["families"][ordinal]
        and fold == int(head_data["folds"][ordinal])
        and choice["strong_positive"]
        and choice["correct_positive"]
        and head_data["target"][ordinal] >= 0.30,
        "Protected source or frozen assessment row changed",
    )
    xy, pitch, tissue, masks = (
        geometry[f"{alias}_{name}"]
        for name in ("xy", "mpp", "original_tissue_overlap", "production_masks")
    )
    source.require(
        len(xy) == contract["expected_rows"] == head_data["counts"][ordinal]
        and pitch.tolist() == request["original_l2_mpp_xy"]
        and source.coordinate_digest(source.native_keys(xy))
        == request["original_tile_coordinate_digest"],
        "Protected source geometry differs from the original full tile bag",
    )
    membership, strata = reconstruct_fields(xy, pitch, tissue, masks, request, notes)
    raw_path = source.verify_pin(
        paths[f"control_{anchor.lower()}"],
        transfer["sha256"],
        "control embedding",
        True,
    )
    source.require(
        transfer["status"] == "verified_body"
        and transfer["bytes_read"] == contract["expected_bytes"],
        "Exact protected transfer does not bind this bag",
    )
    bag = source.original_bag(
        raw_path, contract["expected_bytes"], xy, head_data["means"][ordinal]
    )
    raw = bag.raw[bag.order]
    weight, intercept = (
        head_data["weights"][fold - 1],
        head_data["intercepts"][fold - 1],
    )
    original, affine = apply_direct(np.zeros(len(raw), bool), raw, weight, intercept)
    parity = abs(original - head_data["original"][ordinal])
    source.require(
        original >= 0 and parity <= source.TOL, "Intact held score parity failed"
    )
    evidence = raw @ weight + intercept
    centered = evidence - evidence.mean()
    bound = source.float32_projection_bound(raw, weight, intercept)
    source.require(
        abs(evidence.mean() - affine) <= source.TOL,
        "Original bag affine identity failed",
    )
    paired = {}
    for arm in ("all", "high_cancer"):
        values = {
            role: measure(
                raw,
                weight,
                intercept,
                original,
                affine,
                centered,
                membership[role][arm],
                bound,
            )
            for role in ROLES
        }
        paired[arm] = {
            "fields": values,
            "target_minus_comparator_index_shift": (
                values[ROLES[0]]["direct_index_shift"]
                - values[ROLES[1]]["direct_index_shift"]
            ),
        }
    support = membership[ROLES[0]]
    deletion = support["joint_disagreement"]
    return {
        "review_pair": anchor,
        "original_rows": len(raw),
        "raw_e14_max_abs_error": float(parity),
        "matched_field_removals": paired,
        "within_low_epithelial_field": measure(
            raw, weight, intercept, original, affine, centered, deletion, bound
        ),
        "within_field_location_control": location_control(
            centered, support["high_cancer"], deletion, strata, request["control_slot"]
        ),
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        *source.PRIVATE_INPUTS,
        "control_e280",
        "control_e285",
        "e296_transport",
        "e300_window_request",
        "output",
    ):
        parser.add_argument("--" + key.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--lock-sha256", required=True)
    args = parser.parse_args()
    lock = source.json_read(source.verify_pin(LOCK, args.lock_sha256, "E305 protocol"))
    inputs = lock["source_sha256"]
    prior = source.json_read(
        source.verify_pin(source.LOCK, inputs["e296_lock"], "E296 protocol")
    )
    pins = prior["inputs_sha256"]
    paths = {
        key: source.verify_pin(getattr(args, key), pins[key], key, True)
        for key in source.PRIVATE_INPUTS
    }
    paths.update(control_e280=args.control_e280, control_e285=args.control_e285)
    transfer = source.json_read(
        source.verify_pin(
            args.e296_transport, inputs["e296_transport"], "embedding transport", True
        )
    )["results"]
    requests = source.json_read(
        source.verify_pin(
            args.e300_window_request,
            inputs["e300_window_request"],
            "E300 windows",
            True,
        )
    )["matched_control_requests"]
    published = {}
    for key in ("results", "transport"):
        name = f"e301_{key}"
        published[key] = source.json_read(
            source.verify_pin(
                source.REPORT / f"e301-oof-control-blind-he-{key}.json",
                inputs[name],
                name,
            )
        )
    images = published["transport"]["verified_pixels"]
    source.require(
        images["registered_fields"] == images["registered_anchors"] == 4
        and images["request_sha256"] == inputs["e300_window_request"]
        and published["results"]["role_joined_after_both_seals"],
        "Registered H&E fixture changed",
    )
    rows = source.json_read(paths["selection"])["requests"]
    notes = published["results"]["fields"]
    with (
        threadpool_limits(limits=2, user_api="blas"),
        np.load(paths["geometry"], allow_pickle=False) as geometry,
    ):
        heads = source.verified_heads(paths, pins)
        results = [
            replay_control(
                paths,
                contract,
                row,
                request,
                [n for n in notes if n["control_slot"] == request["control_slot"]],
                geometry,
                heads,
                payload,
            )
            for contract, row, request, payload in zip(
                prior["controls"], rows, requests, transfer, strict=True
            )
        ]
    source.json_write(
        args.output,
        {
            "experiment": "E305",
            "protocol_sha256": args.lock_sha256,
            "worker_sha256": source.sha(Path(__file__)),
            "original_training_OOF_parity_max_abs": heads[
                "full_training_max_abs_e14_parity_error"
            ],
            "registered_fields_verified": 4,
            "controls": results,
        },
    )


if __name__ == "__main__":
    main()
