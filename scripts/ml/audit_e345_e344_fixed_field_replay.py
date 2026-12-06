"""Replay original held-fold heads on the four frozen E344 reserve fields."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import audit_e340_e337_fixed_field_replay as e340


e324 = e340.e324
LOCK_SHA = "b26ad1d56dda6d9f9edba0e388555b2237df99b6f1367c3b9087f55a7f2bf6ec"


def bound_slides(args, lock, rows, assets):
    pins = lock["inputs_sha256"]
    request = e340.READ(
        e340.PIN(args.request, pins["E344_conditional_request"], "E344 request", True)
    )
    selection = e340.READ(
        e340.PIN(args.field_selection, pins["E344_selection"], "E344 selection", True)
    )
    receipt = e340.READ(
        e340.PIN(args.field_result, pins["E344_result"], "E344 geometry receipt")
    )
    e340.PIN(
        e324.ROOT / "e344-negative-reserve-lock.json",
        pins["E344_lock"],
        "E344 original scope",
    )
    slides = [group["original_geometry"] for group in request["slides"]]
    roles = tuple(slide["panel_role"] for slide in slides)
    e340.VERIFY(
        request["experiment"]
        == selection["experiment"]
        == receipt["experiment"]
        == "E344"
        and request["lock_sha256"]
        == selection["lock_sha256"]
        == receipt["lock_sha256"]
        == pins["E344_lock"]
        and request["selection_sha256"]
        == receipt["selection_sha256"]
        == pins["E344_selection"]
        and receipt["conditional_request_sha256"] == pins["E344_conditional_request"]
        and request["eligible_pair_order"]
        == selection["selected_e337_remaining_pair_order"]
        == receipt["selected_e337_remaining_pair_order"]
        == lock["frozen_reserve_pair_order"]
        and selection["original_selected_pair_excluded"]
        and selection["reproduced_original_e337_all_pair_support"]
        and selection["reproduced_original_e337_first_request"]
        and not selection["images_embeddings_outcomes_opened"]
        and selection["network_requests"] == 0
        and roles == e324.ROLES,
        "Frozen E344 selection or its role order changed",
    )
    bound = {}
    for role, slide in zip(roles, slides, strict=True):
        locator = Path(slide["private_original_wsi_locator"]).stem
        (alias,) = [key for key, row in rows.items() if row["slide"] == locator]
        asset = assets[alias]
        e340.VERIFY(
            rows[alias]["role"] == asset["arm"] == role
            and slide["original_tile_coordinate_digest"]
            == asset["expected_original_coordinate_sha256"]
            and tuple(field["role"] for field in slide["fields"]) == e340.fields.ROLES
            and all(
                field["matched_tile_count"] == lock["frozen_tiles_per_field"][role]
                for field in slide["fields"]
            ),
            "Frozen E344 role, original coordinates or field dose changed",
        )
        bound[role] = (alias, slide)
    e340.VERIFY(
        len({assets[alias]["nomination"] for alias, _ in bound.values()}) == 1,
        "Frozen E344 roles do not share their original E322 pair",
    )
    return bound


def verify_original_scope(args, pins):
    for worker, key in (
        (e340, "E340_worker"),
        (e324, "E324_worker"),
        (e340.e335, "E335_worker"),
        (e340.fields, "E305_worker"),
    ):
        e340.PIN(Path(worker.__file__), pins[key], key)
    source = e340.READ(e340.PIN(e324.LOCK, pins["E324_lock"], "E324 original scope"))
    for worker, key in (
        (e324.match, "e283_worker"),
        (e324.historical, "e296_worker"),
    ):
        e340.PIN(Path(worker.__file__), source["inputs"][key], key)
    ready = e340.READ(
        e340.PIN(
            args.sealed / "readiness.json",
            pins["E324_readiness"],
            "E324 readiness",
            True,
        )
    )
    geometry = e340.PIN(
        args.sealed / "geometry.private.npz",
        pins["E324_geometry"],
        "E324 geometry",
        True,
    )
    e340.VERIFY(
        ready["embedding_bodies_opened"] == 0
        and ready["stage"] == "pre_embedding_mask_only"
        and ready["lock_sha256"] == pins["E324_lock"]
        and ready["geometry_sha256"] == pins["E324_geometry"]
        and ready["selection_sha256"] == source["inputs"]["e322_selection"]
        and ready["assets_sha256"] == source["inputs"]["e322_assets"],
        "Original mask geometry did not precede the embedding read",
    )
    return source, ready, geometry


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "request",
        "field-selection",
        "field-result",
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
    lock = e340.READ(e340.PIN(args.lock, LOCK_SHA, "E345 scope"))
    pins = lock["inputs_sha256"]
    source, ready, geometry = verify_original_scope(args, pins)
    rows, assets = e324.bind(source, args)
    bound = bound_slides(args, lock, rows, assets)
    received = e324.transport_files(
        e340.PIN(args.transport, pins["E325_transport"], "E325 exact transport", True),
        assets,
        source["inputs"]["e322_assets"],
    )
    with np.load(geometry, allow_pickle=False) as archive:
        memberships = {
            role: e340.sealed_slide(archive, ready, alias, slide, assets[alias])
            for role, (alias, slide) in bound.items()
        }
    with threadpool_limits(2, user_api="blas"):
        heads, frozen, max_head_error = e324.load_heads(source, args)
        results = {
            role: e340.score_slide(
                args,
                role,
                rows[alias],
                received[alias],
                heads,
                frozen,
                *memberships[role],
            )
            for role, (alias, _) in bound.items()
        }
    e324.write(
        args.output,
        {
            "experiment": "E345",
            "lock_sha256": LOCK_SHA,
            "worker_sha256": e324.sha(Path(__file__)),
            "maximum_held_head_vs_E130_abs_error": max_head_error,
            "intact_score_parity_and_sign_orientation_verified": True,
            "original_physical_tile_footprints_reconstructed_twice": True,
            "geometry_status": "frozen_E344_scope_image_registration_not_opened",
            "slides": results,
            "embedding_bodies_decoded": 2,
            "he_images_opened": 0,
            "network_requests": 0,
        },
    )


if __name__ == "__main__":
    main()
