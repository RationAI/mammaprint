"""Replay the original held-fold head on the two frozen E337 field pairs."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import audit_e305_registered_control_field_effects as fields
from scripts.ml import audit_e324_negative_oof_replay as e324
from scripts.ml import audit_e335_e331_frozen_field_replay as e335
from scripts.ml.audit_e258_contiguous_adverse_layout import (
    FOOTPRINT,
    GEOMETRY_TOL,
    Lattice,
)
from scripts.ml.audit_e265_mask_only_localization import apply_direct
from scripts.ml.e180_tissue_membership_contract import coordinate_digest, native_keys


LOCK_SHA = "901c1709589307dd28dbf079665257513327d8db7b13c793eb542b3930693922"
VERIFY = e324.require
PIN = e324.pin
READ = e324.read
DOSES = {"miss": 285, "control": 287}
SHIFT = "signed_shift_toward_recorded_negative"


def bound_slides(args, pins, rows, assets):
    request = READ(
        PIN(args.request, pins["E337_conditional_request"], "E337 plan", True)
    )
    selection = READ(
        PIN(args.field_selection, pins["E337_selection"], "E337 rank", True)
    )
    PIN(
        e324.ROOT / "e337-negative-panel-exact-field-lock.json",
        pins["E337_lock"],
        "E337 original scope",
    )
    slides = [group["original_geometry"] for group in request["slides"]]
    roles = tuple(slide["panel_role"] for slide in slides)
    VERIFY(
        request["experiment"] == selection["experiment"] == "E337"
        and request["lock_sha256"] == selection["lock_sha256"] == pins["E337_lock"]
        and request["selection_sha256"] == pins["E337_selection"]
        and request["eligible_pair_order"] == selection["selected_pair_order"]
        and selection["network_or_body_reads"] == 0
        and roles == e324.ROLES,
        "Original mask-only selection receipt changed",
    )
    bound = {}
    for role, slide in zip(roles, slides, strict=True):
        locator = Path(slide["private_original_wsi_locator"]).stem
        (alias,) = [key for key, row in rows.items() if row["slide"] == locator]
        row, asset = rows[alias], assets[alias]
        VERIFY(
            row["role"] == asset["arm"] == role
            and slide["original_tile_coordinate_digest"]
            == asset["expected_original_coordinate_sha256"]
            and tuple(f["role"] for f in slide["fields"]) == fields.ROLES
            and all(f["matched_tile_count"] == DOSES[role] for f in slide["fields"]),
            "Original E337 role, dose or asset geometry changed",
        )
        bound[role] = (alias, slide)
    VERIFY(
        len({assets[alias]["nomination"] for alias, _ in bound.values()}) == 1,
        "The two E337 slides do not share their original E322 pair",
    )
    return bound


def region_memberships(slide, xy, pitch, tissue, masks):
    lattice = Lattice(xy, pitch)
    tissue_bins = fields.band_index(tissue, fields.TISSUE_END)
    epi, cancer = masks.T
    cancer_bins = fields.band_index(cancer, fields.CANCER_END)
    high = cancer > 0.90
    target = high & (epi <= 0.50)
    regions = {}
    for field in slide["fields"]:
        center = np.asarray(field["protected_native_l2_center_xy"])
        lo, hi = np.asarray(
            field["protected_native_l2_continuous_bounds_xyxy"]
        ).reshape(2, 2)
        anchors = np.flatnonzero(
            np.all(xy.astype(float) + FOOTPRINT / 2 == center, axis=1)
        )
        VERIFY(len(anchors) == 1, "The frozen field center is not a unique tile")
        full = lattice.direct_membership(int(anchors[0]), 2000)
        direct = (
            (xy >= lo - GEOMETRY_TOL / pitch)
            & (xy + FOOTPRINT <= hi + GEOMETRY_TOL / pitch)
        ).all(axis=1)
        VERIFY(
            np.array_equal(full, direct)
            and np.allclose(lo, center - 1000 / pitch, atol=GEOMETRY_TOL, rtol=0)
            and np.allclose(hi, center + 1000 / pitch, atol=GEOMETRY_TOL, rtol=0)
            and np.r_[np.floor(lo), np.ceil(hi)].tolist()
            == field["protected_native_l2_outward_request_xyxy"]
            and int(full.sum()) == field["matched_tile_count"]
            and int((full & high).sum()) == field["high_cancer_count"]
            and int((full & target).sum()) == field["low_epithelial_high_cancer_count"]
            and np.bincount(tissue_bins[full], minlength=4).tolist()
            == field["tissue_band_counts"]
            and np.bincount(cancer_bins[full & high], minlength=4).tolist()
            == field["high_cancer_bin_counts"],
            "Frozen field membership, bounds or original mask supports differ",
        )
        regions[field["role"]] = full
    VERIFY(
        not np.any(regions[fields.ROLES[0]] & regions[fields.ROLES[1]]),
        "Frozen full footprints overlap",
    )
    return regions


def sealed_slide(archive, ready, alias, slide, asset):
    xy, pitch, tissue, masks = (
        archive[f"{alias}_{name}"] for name in ("xy", "mpp", "tissue", "masks")
    )
    VERIFY(
        coordinate_digest(native_keys(xy))
        == slide["original_tile_coordinate_digest"]
        == asset["expected_original_coordinate_sha256"]
        and pitch.tolist() == slide["original_l2_mpp_xy"]
        and len(xy)
        == ready["bags"][alias]["original_rows"]
        == ready["bags"][alias]["finite_production_score_rows"],
        "Original E324 coordinate seal changed",
    )
    regions = region_memberships(slide, xy, pitch, tissue, masks)
    phases = e324.matched(xy, pitch, tissue, masks)
    for phase, (pairs, blocks, metrics) in phases.items():
        VERIFY(
            np.array_equal(pairs, archive[f"{alias}_{phase}_pairs"])
            and np.array_equal(blocks, archive[f"{alias}_{phase}_blocks"])
            and all(
                metrics[k] == v
                for k, v in ready["bags"][alias]["support"][phase].items()
            ),
            "Frozen E324 pair or support ledger changed",
        )
    return xy, regions, phases


def sign_transition(intact, after_negative):
    before_negative = intact < 0
    if before_negative == after_negative:
        return "unchanged_correct" if before_negative else "unchanged_wrong"
    return "corrected" if after_negative else "introduced"


def local_phases(replay, regions, phases):
    results = {}
    for role, inside in regions.items():
        results[role] = {}
        for phase in e324.PHASES:
            pairs, blocks, _ = phases[phase]
            within = inside[pairs].all(axis=1)
            local = pairs[within]
            row = {
                "exact_pairs_wholly_in_region": len(local),
                "occupied_original_blocks": len(np.unique(blocks[within])),
                "status": "scored" if len(local) else "abstained_no_exact_pairs",
            }
            if len(local):
                arms = ("matched_target_endpoints", "matched_comparator_endpoints")
                for j, arm in enumerate(arms):
                    removed = np.zeros(len(inside), dtype=bool)
                    removed[local[:, j]] = True
                    VERIFY(
                        int(removed.sum()) == len(local), "Exact matched dose changed"
                    )
                    row[arm] = replay(removed)
                row["signed_target_minus_comparator_deletion_shift"] = (
                    row[arms[0]][SHIFT] - row[arms[1]][SHIFT]
                )
            results[role][phase] = row
    return results


def score_slide(args, role, row, received, heads, frozen, xy, regions, phases):
    i, fold = row["ordinal"], row["fold"]
    VERIFY(
        row["slide"] == heads["slides"][i]
        and row["family"] == heads["families"][i]
        and fold == int(heads["folds"][i])
        and row["count"] == int(heads["counts"][i]) == len(xy)
        and heads["target"][i] <= -0.30
        and bool(frozen[i] >= 0) == (role == "miss"),
        "Original grouped-OOF strong-negative held lineage changed",
    )
    bag = e324.historical.original_bag(
        args.transport.parent / received["basename"],
        received["bytes_read"],
        xy,
        heads["means"][i],
    )
    VERIFY(
        bag.source_sha256 == received["sha256"], "Exact original body digest changed"
    )
    raw = bag.raw[bag.order]
    w, b = heads["weights"][fold - 1], heads["intercepts"][fold - 1]
    intact, affine = apply_direct(np.zeros(len(raw), dtype=bool), raw, w, b)
    bound = e324.historical.float32_projection_bound(raw, w, b)
    evidence = raw @ w + b
    e_error = abs(math.fsum(evidence) / len(raw) - affine)
    error = abs(intact - frozen[i])
    VERIFY(
        bool(intact >= 0) == (role == "miss")
        and error <= e324.TOL
        and e_error <= e324.TOL
        and abs(intact - affine) <= bound,
        "Original E130 intact and exact affine geometry parity failed",
    )
    centered = evidence - affine

    def replay(removed):
        result = e335.removal(raw, w, b, intact, affine, centered, removed, bound)
        after_negative = result.pop("direct_score_corrected_original_sign")
        result["sign_transition_at_zero"] = sign_transition(intact, after_negative)
        return result

    entire = {key: replay(region) for key, region in regions.items()}
    return {
        "original_slide_rows": len(raw),
        "whole_exact_field_arms": entire,
        "whole_field_signed_target_minus_comparator_deletion_shift": (
            entire[fields.ROLES[0]][SHIFT] - entire[fields.ROLES[1]][SHIFT]
        ),
        "exact_paired_subset_within_each_region": local_phases(replay, regions, phases),
        "intact_bag_E130_abs_error": error,
        "original_evidence_mean_vs_affine_error": e_error,
        "single_mean_float32_projection_abs_bound": bound,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "request",
        "field-selection",
        "sealed",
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
    pins = READ(PIN(args.lock, LOCK_SHA, "E340 scope"))["inputs_sha256"]
    PIN(Path(e324.__file__), pins["E324_worker"], "E324 numerical worker")
    PIN(Path(e335.__file__), pins["E335_worker"], "E335 signed retained-mean worker")
    PIN(Path(fields.__file__), pins["E305_worker"], "E305 original mask-bin worker")
    source = READ(PIN(e324.LOCK, pins["E324_lock"], "E324 original scope"))
    for implementation, key in (
        (e324.match, "e283_worker"),
        (e324.historical, "e296_worker"),
    ):
        PIN(Path(implementation.__file__), source["inputs"][key], key)
    rows, assets = e324.bind(source, args)
    bound = bound_slides(args, pins, rows, assets)
    received = e324.transport_files(
        PIN(args.transport, pins["E325_transport"], "E325 exact transport", True),
        assets,
        source["inputs"]["e322_assets"],
    )
    ready = READ(
        PIN(
            args.sealed / "readiness.json",
            pins["E324_readiness"],
            "E324 readiness",
            True,
        )
    )
    geometry = PIN(
        args.sealed / "geometry.private.npz",
        pins["E324_geometry"],
        "E324 geometry",
        True,
    )
    VERIFY(
        ready["embedding_bodies_opened"] == 0
        and ready["stage"] == "pre_embedding_mask_only"
        and ready["lock_sha256"] == pins["E324_lock"]
        and ready["geometry_sha256"] == pins["E324_geometry"]
        and ready["selection_sha256"] == source["inputs"]["e322_selection"]
        and ready["assets_sha256"] == source["inputs"]["e322_assets"],
        "Original geometry did not precede the embedding read",
    )
    with np.load(geometry, allow_pickle=False) as archive:
        verified = {
            role: sealed_slide(archive, ready, alias, slide, assets[alias])
            for role, (alias, slide) in bound.items()
        }
    with threadpool_limits(2, user_api="blas"):
        heads, frozen, max_head_error = e324.load_heads(source, args)
        results = {
            role: score_slide(
                args, role, rows[alias], received[alias], heads, frozen, *verified[role]
            )
            for role, (alias, _) in bound.items()
        }
    e324.write(
        args.output,
        {
            "experiment": "E340",
            "lock_sha256": LOCK_SHA,
            "worker_sha256": e324.sha(Path(__file__)),
            "maximum_held_head_vs_E130_abs_error": max_head_error,
            "intact_score_parity_and_sign_orientation_verified": True,
            "original_physical_tile_footprints_reconstructed_twice": True,
            "geometry_status": "frozen_original_fields_no_image_or_registration_receipt_opened",
            "slides": results,
            "embedding_bodies_decoded": 2,
            "he_images_opened": 0,
            "network_requests": 0,
        },
    )


if __name__ == "__main__":
    main()
