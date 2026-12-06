"""Replay the original held-fold head on two exact registered E331 fields."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import audit_e305_registered_control_field_effects as fields
from scripts.ml import audit_e324_negative_oof_replay as e324
from scripts.ml.audit_e258_contiguous_adverse_layout import (
    FOOTPRINT,
    GEOMETRY_TOL,
    Lattice,
)
from scripts.ml.audit_e265_mask_only_localization import apply_direct
from scripts.ml.e180_tissue_membership_contract import coordinate_digest, native_keys


LOCK_SHA = "eefe93fe289c2e4400168a4319a02e2a4870fd75e3558d7a5e1e1d25abdb8ac4"
ROLES = fields.ROLES
verify = e324.require
read = e324.read
pin = e324.pin


def bound_fields(args, pins, binder):
    geom = read(
        pin(
            args.geometry_request, pins["E331_geometry_request"], "E331 crop plan", True
        )
    )
    metadata = read(
        pin(args.metadata_plan, pins["E334_metadata_plan"], "E334 metadata", True)
    )
    pixels = read(
        pin(args.pixel_receipt, pins["E334_pixel_receipt"], "E334 pixel receipt", True)
    )
    joins = read(pin(args.role_join, pins["E334_role_join"], "E334 alias join", True))
    plans = {f["role"]: f for f in metadata["fixed_fields"]}
    receipt = {item["alias"]: item for item in pixels["fields"]}
    verify(
        geom["experiment"] == "E331"
        and len(geom["matched_control_requests"]) == 1
        and geom["matched_control_requests"][0]["original_tile_coordinate_digest"]
        and metadata["geometry_request_sha256"] == pins["E331_geometry_request"]
        and pixels["metadata_plan_sha256"] == pins["E334_metadata_plan"]
        and pixels["request_sha256"] == metadata["request_sha256"]
        and len(joins)
        == len(receipt)
        == len(plans)
        == pixels["registered_fields"]
        == pixels["registered_anchors"]
        == 2
        and set(plans) == {j["role"] for j in joins} == set(ROLES)
        and set(receipt) == {j["alias"] for j in joins}
        and {f["geometry_alias"].rsplit("-", 1)[1] for f in binder["blinded_fields"]}
        == {"miss", "control"},
        "Exact E331 and registered two-field E334 handoff changed",
    )
    (slide,) = geom["matched_control_requests"]
    for role, f in zip(ROLES, slide["fields"], strict=True):
        plan = plans[role]
        note = next(j for j in joins if j["role"] == role)
        reg = receipt[note["alias"]]
        box = np.asarray(f["protected_native_l2_outward_request_xyxy"])
        verify(
            role == f["role"]
            and plan["ordinal"] == note["frozen_ordinal"]
            and box[:2].tolist() == plan["crop_start_xy"]
            and (box[2:] - box[:2]).tolist()
            == plan["crop_size_xy"]
            == reg["l2_dims_px"]
            and reg["correlation"] >= 0.90
            and reg["max_abs_shift_level2_px"] <= 2,
            "Native region ordinal, crop or registration gate differs",
        )
    return slide


def region_membership(slide, xy, pitch, tissue, masks):
    lattice = Lattice(xy, pitch)
    tissue_bins = fields.band_index(tissue, fields.TISSUE_END)
    epi, cancer = masks.T
    cancer_bins = fields.band_index(cancer, fields.CANCER_END)
    high = cancer > 0.90
    target = high & (epi <= 0.50)
    memberships = {}
    for field in slide["fields"]:
        loc = np.flatnonzero(
            np.all(
                xy.astype(float) + FOOTPRINT / 2
                == field["protected_native_l2_center_xy"],
                axis=1,
            )
        )
        verify(len(loc) == 1, "Original crop center is not a unique tile")
        full = lattice.direct_membership(int(loc[0]), 2000)
        lo, hi = np.asarray(
            field["protected_native_l2_continuous_bounds_xyxy"]
        ).reshape(2, 2)
        direct = (
            (xy >= lo - GEOMETRY_TOL / pitch)
            & (xy + FOOTPRINT <= hi + GEOMETRY_TOL / pitch)
        ).all(axis=1)
        verify(
            np.array_equal(full, direct)
            and int(full.sum()) == field["matched_tile_count"] == 284
            and int((full & high).sum()) == field["high_cancer_count"]
            and int((full & target).sum()) == field["low_epithelial_high_cancer_count"]
            and np.bincount(tissue_bins[full], minlength=4).tolist()
            == field["tissue_band_counts"]
            and np.bincount(cancer_bins[full & high], minlength=4).tolist()
            == field["high_cancer_bin_counts"],
            "Exact original crop membership or published mask supports differ",
        )
        memberships[field["role"]] = full
    verify(
        not np.any(memberships[ROLES[0]] & memberships[ROLES[1]]),
        "Frozen full footprints overlap",
    )
    return memberships


def removal(raw, w, b, baseline, original_affine, centered, removed, bound):
    n = int(removed.sum())
    kept = len(raw) - n
    verify(0 < kept < len(raw), "Invalid exact removal dose")
    rounded, affine = apply_direct(removed, raw, w, b)
    centered_mass = math.fsum(centered[removed])
    identity = -centered_mass / kept
    err = abs(affine - original_affine - identity)
    verify(
        err <= e324.TOL and abs(rounded - affine) <= bound,
        "Direct and affine deletion ledger differ",
    )
    check = abs((rounded - baseline) - identity)
    verify(
        check <= 2 * bound + e324.TOL,
        "Rounded original convention exceeds mass-split bound",
    )
    return {
        "removed_original_tiles": n,
        "retained_original_tiles": kept,
        "mean_removed_raw_evidence_minus_intact": centered_mass / n,
        "raw_index_shift": rounded - baseline,
        "signed_shift_toward_recorded_negative": baseline - rounded,
        "direct_score_corrected_original_sign": rounded < 0,
        "affine_raw_index_shift": identity,
        "abs_full_precision_affine_parity_error": err,
        "abs_rounded_shift_vs_affine_identity": check,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "binder",
        "geometry-request",
        "metadata-plan",
        "pixel-receipt",
        "role-join",
        "selection",
        "assets",
        "transport",
        "head-dir",
        "e14",
        "roster",
        "e130-scores",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    pins = read(pin(args.lock, LOCK_SHA, "E335 scope"))["inputs_sha256"]
    pin(Path(e324.__file__), pins["E324_worker"], "E324 numerical worker")
    pin(Path(fields.__file__), pins["E305_worker"], "E305 field support worker")
    lock = read(pin(e324.LOCK, pins["E324_lock"], "E324 original scope"))
    binder = read(
        pin(
            args.binder,
            pins["E324_geometry_only_crossing_pair_binder"],
            "Protected crossing criterion",
            True,
        )
    )
    slide = bound_fields(args, pins, binder)
    rows, assets = e324.bind(lock, args)
    key = e324.alias(binder["source_nomination_ordinal"], "miss")
    verify(
        key in {f["geometry_alias"] for f in binder["blinded_fields"]},
        "Protected miss identity changed",
    )
    row, asset = rows[key], assets[key]
    received = e324.transport_files(
        pin(args.transport, pins["E325_transport"], "E325 exact transport", True),
        assets,
        lock["inputs"]["e322_assets"],
    )[key]
    geometry = pin(
        Path(binder["geometry_file"]),
        pins["E324_geometry"],
        "Original score-blind geometry",
        True,
    )
    ready = read(
        pin(
            geometry.parent / "readiness.json",
            pins["E324_readiness"],
            "Original E324 readiness",
            True,
        )
    )
    verify(
        ready["geometry_sha256"] == binder["geometry_sha256"] == pins["E324_geometry"]
        and ready["embedding_bodies_opened"] == 0,
        "Original geometry did not precede the embedding read",
    )
    with np.load(geometry, allow_pickle=False) as g:
        xy, pitch, tissue, masks = (
            g[f"{key}_{k}"] for k in ("xy", "mpp", "tissue", "masks")
        )
        d = coordinate_digest(native_keys(xy))
        verify(
            d
            == slide["original_tile_coordinate_digest"]
            == asset["expected_original_coordinate_sha256"]
            and pitch.tolist() == slide["original_l2_mpp_xy"]
            and len(xy) == row["count"],
            "Exact embedding coordinate seal changed",
        )
        region = region_membership(slide, xy, pitch, tissue, masks)
        phases = e324.matched(xy, pitch, tissue, masks)
        for phase, (pairs, blocks, metrics) in phases.items():
            verify(
                np.array_equal(pairs, g[f"{key}_{phase}_pairs"])
                and np.array_equal(blocks, g[f"{key}_{phase}_blocks"])
                and all(
                    metrics[k] == v
                    for k, v in ready["bags"][key]["support"][phase].items()
                ),
                "Frozen E324 pair or support ledger changed",
            )

    i, fold = row["ordinal"], row["fold"]
    with threadpool_limits(2, user_api="blas"):
        heads, original, max_ref_error = e324.load_heads(lock, args)
        verify(
            row["slide"] == heads["slides"][i]
            and row["family"] == heads["families"][i]
            and fold == int(heads["folds"][i])
            and row["count"] == int(heads["counts"][i])
            and heads["target"][i] <= -0.30
            and original[i] >= 0,
            "Recorded-negative held-fold miss lineage changed",
        )
        bag = e324.historical.original_bag(
            args.transport.parent / received["basename"],
            received["bytes_read"],
            xy,
            heads["means"][i],
        )
        verify(
            bag.source_sha256 == received["sha256"],
            "Local exact original embedding digest changed",
        )
        raw = bag.raw[bag.order]
        w, b = heads["weights"][fold - 1], heads["intercepts"][fold - 1]
        intact, affine = apply_direct(np.zeros(len(raw), dtype=bool), raw, w, b)
        bound = e324.historical.float32_projection_bound(raw, w, b)
        evidence = raw @ w + b
        e_error = abs(math.fsum(evidence) / len(raw) - affine)
        error = abs(intact - original[i])
        verify(
            intact >= 0
            and error <= e324.TOL
            and e_error <= e324.TOL
            and abs(intact - affine) <= bound,
            "Held E130 intact and exact affine geometry parity failed",
        )
        centered = evidence - affine

        def replay(removed):
            return removal(raw, w, b, intact, affine, centered, removed, bound)

        entire = {role: replay(region[role]) for role in ROLES}
        original_local = {}
        for role, inside in region.items():
            original_local[role] = {}
            for phase, (pairs, blocks, _) in phases.items():
                within = inside[pairs].all(axis=1)
                local = pairs[within]
                summary = {
                    "exact_pairs_wholly_in_region": len(local),
                    "occupied_original_blocks": len(np.unique(blocks[within])),
                    "status": "scored" if len(local) else "abstained_no_exact_pairs",
                }
                if len(local):
                    for j, arm in enumerate(
                        ("matched_target_endpoints", "matched_comparator_endpoints")
                    ):
                        removed = np.zeros(len(raw), dtype=bool)
                        removed[local[:, j]] = True
                        verify(
                            int(removed.sum()) == len(local),
                            "Within-field exact matched dose changed",
                        )
                        summary[arm] = replay(removed)
                    summary["signed_target_minus_comparator_deletion_shift"] = (
                        summary["matched_target_endpoints"][
                            "signed_shift_toward_recorded_negative"
                        ]
                        - summary["matched_comparator_endpoints"][
                            "signed_shift_toward_recorded_negative"
                        ]
                    )
                original_local[role][phase] = summary
    e324.write(
        args.output,
        {
            "experiment": "E335",
            "lock_sha256": LOCK_SHA,
            "worker_sha256": e324.sha(Path(__file__)),
            "original_slide_rows": len(raw),
            "whole_exact_field_arms": entire,
            "whole_field_signed_target_minus_comparator_deletion_shift": entire[
                ROLES[0]
            ]["signed_shift_toward_recorded_negative"]
            - entire[ROLES[1]]["signed_shift_toward_recorded_negative"],
            "exact_paired_subset_within_each_region": original_local,
            "maximum_held_head_vs_E130_abs_error": max_ref_error,
            "intact_bag_E130_abs_error": error,
            "original_evidence_mean_vs_affine_error": e_error,
            "single_mean_float32_projection_abs_bound": bound,
            "reconstructed_original_physical_tile_footprints": True,
            "registered_receipt_reconciled_without_views": True,
            "embedding_bodies_decoded": 1,
            "he_images_opened": 0,
            "network_requests": 0,
        },
    )


if __name__ == "__main__":
    main()
