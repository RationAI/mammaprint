"""Fit the frozen P22 native registration, then run its disjoint holdouts."""

import argparse
import math
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.ml import audit_e371_p13_native_confirmation as original
from scripts.ml import audit_e386_p22_native_scout as scout_worker
from scripts.ml.audit_e341_lyon_m2_native_structure import (
    hash_file,
    read,
    require,
    write,
)


LOCK_SHA = "c2e0d55566afaa72e88490d37a872b5c95c33ef152024edf719e62e5d15df007"
FITS = original.FITS
HELD = original.HELD


def load(args, lock):
    pins = lock["pins"]
    require(
        hash_file(Path(original.__file__)) == pins["e371_matching_worker"]
        and hash_file(Path(scout_worker.__file__)) == pins["e386_scout_worker"],
        "Pinned native matching or transport worker changed",
    )
    scout_lock = read(
        scout_worker.RECEIPTS / "e386-p22-native-scout-lock.json",
        pins["e386_scout_lock"],
    )
    scout = read(
        scout_worker.RECEIPTS / "e386-p22-native-scout.json", pins["e386_scout"]
    )
    inputs = scout_worker.load_inputs(scout_lock, args.preview)
    native, preview_receipt, policy, binding, preview = inputs
    require(
        all(scout_lock[k] == lock[k] for k in ("source", "size", "etag"))
        and scout["status"] == "qualified_scout_planned_confirmation"
        and scout["passes_scout_gate"]
        and scout["confirmation_native_body_bytes_read"] == 0,
        "A qualifying unchanged P22 scout is required",
    )
    replay = scout_worker.score(
        scout_lock,
        args.scout_raw,
        *inputs,
        original.load_matcher(scout_lock["pins"]["e346_matcher_worker"]),
    )
    require(
        replay == {key: scout[key] for key in replay},
        "Cached scout hashes, response receipts or measurements changed",
    )
    plan = scout["confirmation_plan"]
    by_role = plan["exact_landmark_plans"]
    scout_rows = {row["tile_id"]: row for row in scout["accepted_tiles"]}
    fit_ids = {row["tile_id"] for role in FITS for row in by_role[role]["ranges"]}
    held_ids = {row["tile_id"] for role in HELD for row in by_role[role]["ranges"]}
    require(
        sorted(fit_ids & scout_rows.keys()) == lock["shared_scout_tile_ids"]
        and not ((fit_ids | scout_rows.keys()) & held_ids)
        and fit_ids - scout_rows.keys()
        == {r["tile_id"] for r in plan["new_fit_ranges"]}
        and held_ids == {r["tile_id"] for r in plan["new_holdout_only_ranges"]},
        "Fit or holdout scopes overlap or changed",
    )
    for role, intervals, count in (
        ("new_fit_ranges", "fit_intervals", "exact_new_fit_bytes"),
        (
            "new_holdout_only_ranges",
            "holdout_only_intervals",
            "exact_new_holdout_bytes",
        ),
    ):
        rows = plan[role]
        require(
            [[r["tile_id"], r["start"], r["end_inclusive"]] for r in rows]
            == lock[intervals]
            and sum(r["bytes"] for r in rows) == lock[count],
            "Exact new confirmation range changed",
        )
    limits = policy["transport"]
    require(
        plan["passes_original_cap"]
        and lock["exact_new_fit_bytes"] + lock["exact_new_holdout_bytes"]
        == lock["exact_new_total_bytes"]
        and lock["exact_new_total_bytes"] + scout["accepted_native_body_bytes"]
        == lock["exact_combined_with_e386_bytes"]
        == plan["combined_bytes_including_scout"]
        <= limits["max_combined_native_bytes"]
        and len(scout_rows.keys() | fit_ids | held_ids)
        == lock["exact_combined_with_e386_ranges"]
        == plan["combined_ranges_including_scout"]
        <= limits["max_combined_native_ranges"],
        "Original combined native range or byte limit exceeded",
    )
    # E371's matching helper expects the original preview scale alongside the landmarks.
    receipt = preview_receipt | {
        "loupe_geometry": {"geo_hires_scalef": binding["source"]["geo_hires_scalef"]}
    }
    return (
        lock
        | {
            "pins": pins
            | {"e346_matcher_worker": scout_lock["pins"]["e346_matcher_worker"]}
        },
        receipt,
        scout,
        policy,
        plan,
        native,
        preview,
    )


def exact_cache(lock, raw, ids):
    require(
        raw.is_dir() and not raw.is_symlink(),
        "Use a regular protected scratch directory",
    )
    expected = {f"tile-{i}.{suffix}" for i in ids for suffix in ("deflate", "headers")}
    require({p.name for p in raw.iterdir()} == expected, "Unexpected stage tile file")
    for i in ids:
        body = raw / f"tile-{i}.deflate"
        headers = raw / f"tile-{i}.headers"
        require(
            body.is_file()
            and not body.is_symlink()
            and headers.is_file()
            and not headers.is_symlink()
            and f"ETag: {lock['etag']}" in headers.read_text().splitlines(),
            "Stage scratch contains a nonregular file or a different ETag",
        )


def fit_stage(args, payload):
    lock, receipt, scout, policy, plan, native, _ = payload
    new_ids = {row["tile_id"] for row in plan["new_fit_ranges"]}
    shared_ids = set(lock["shared_scout_tile_ids"])
    exact_cache(lock, args.fit_raw, new_ids | shared_ids)
    fits, tiles, pixels = original.match_roles(
        SimpleNamespace(raw=args.fit_raw), payload, FITS
    )
    scout_tiles = {row["tile_id"]: row for row in scout["accepted_tiles"]}
    require(
        tiles.keys() == new_ids | shared_ids
        and all(tiles[i] == scout_tiles[i] for i in shared_ids),
        "Reused fit input differs from exact E386 scout body",
    )
    matches = {
        "scout_fit": scout["scores_by_matrix_index"][scout["best_matrix_index"]]
    } | fits
    t = np.median(
        [row["translation_xy_preview_equivalent"] for row in matches.values()], axis=0
    )
    residuals = {
        key: math.dist(row["translation_xy_preview_equivalent"], t)
        for key, row in matches.items()
    }
    thresholds = policy["registration"]
    passed = max(residuals.values()) <= thresholds[
        "maximum_fit_residual_euclidean_preview_equivalent_px"
    ] and all(
        row["interior_peak"]
        and row["correlation"] >= thresholds["minimum_other_landmark_correlation"]
        for row in fits.values()
    )
    matrix = np.asarray(scout["best_matrix"])
    scale = receipt["loupe_geometry"]["geo_hires_scalef"]
    offset = (np.asarray(native["ome_dimensions_xy"]) - 1) / 2 + (
        t - matrix @ ((np.asarray(receipt["author_preview_dimensions_xy"]) - 1) / 2)
    ) / scale
    return {
        "experiment": "E387",
        "protocol_sha256": LOCK_SHA,
        "e386_scout_sha256": lock["pins"]["e386_scout"],
        "stage": "frozen_fit_before_holdout_access",
        "fit_passed": bool(passed),
        "fit_scores_by_landmark": matches,
        "fit_residuals_preview_equivalent_px": residuals,
        "fitted_translation_preview_equivalent_xy": t.tolist(),
        "fit_only_candidate_geo_fullres_to_native_xy": {
            "matrix": matrix.tolist(),
            "offset_xy": offset.tolist(),
        },
        "fit_accepted_tile_receipts": [tiles[i] for i in sorted(new_ids)],
        "fit_shared_scout_tile_receipts": [tiles[i] for i in sorted(shared_ids)],
        "fit_accepted_native_bytes": sum(tiles[i]["bytes"] for i in new_ids),
        "fit_ncc_pixel_coverage": pixels,
        "holdout_image_bytes_read": 0,
        "native_axis_and_origin_verified": False,
    }


def open_holdout_gate(args, payload):
    fit = read(args.fit_seal, args.fit_seal_sha256)
    require(
        fit["experiment"] == "E387"
        and fit["protocol_sha256"] == LOCK_SHA
        and fit["stage"] == "frozen_fit_before_holdout_access"
        and fit["fit_passed"]
        and set(fit["fit_scores_by_landmark"]) == {"scout_fit", *FITS}
        and fit["holdout_image_bytes_read"] == 0,
        "Require the exact positive fit-only seal before holdout access",
    )
    require(fit == fit_stage(args, payload), "The fit-only seal did not replay exactly")
    return fit


def holdout_stage(args, payload, fit):
    lock, preview, scout, policy, plan, _, _ = payload
    expected_ids = {row["tile_id"] for row in plan["new_holdout_only_ranges"]}
    exact_cache(lock, args.holdout_raw, expected_ids)
    matches, tiles, pixels = original.match_roles(
        SimpleNamespace(raw=args.holdout_raw), payload, HELD
    )
    require(
        tiles.keys() == expected_ids, "Holdout cache does not match the fixed ranges"
    )
    t = fit["fitted_translation_preview_equivalent_xy"]
    residuals = {
        key: math.dist(row["translation_xy_preview_equivalent"], t)
        for key, row in matches.items()
    }
    thresholds = policy["registration"]
    passed = all(
        row["interior_peak"]
        and row["correlation"] >= thresholds["minimum_other_landmark_correlation"]
        and residuals[key]
        <= thresholds["maximum_each_holdout_residual_euclidean_preview_equivalent_px"]
        for key, row in matches.items()
    )
    scale = preview["loupe_geometry"]["geo_hires_scalef"]
    return {
        "experiment": "E387",
        "protocol_sha256": LOCK_SHA,
        "e386_scout_sha256": lock["pins"]["e386_scout"],
        "e384_original_abstention_sha256": scout["e384_original_abstention_sha256"],
        "e385_landmark_plan_sha256": scout["e385_scope_sha256"],
        "stage": "verified_native_orientation_and_translation"
        if passed
        else "abstained_after_native_holdout",
        "native_axis_and_origin_verified": passed,
        "absolute_scanner_calibration_independently_verified": False,
        "fit_only_seal_sha256": args.fit_seal_sha256,
        "fit_only_common_transform": fit["fit_only_candidate_geo_fullres_to_native_xy"],
        "fit_scores": fit["fit_scores_by_landmark"],
        "holdout_scores": matches,
        "fit_residuals_preview_equivalent_px": fit[
            "fit_residuals_preview_equivalent_px"
        ],
        "holdout_residuals_preview_equivalent_px": residuals,
        "holdout_residuals_native_px": {k: v / scale for k, v in residuals.items()},
        "maximum_heldout_residual_native_px": max(residuals.values()) / scale,
        "accepted_scout_native_bytes": scout["accepted_native_body_bytes"],
        "fit_accepted_native_bytes": fit["fit_accepted_native_bytes"],
        "heldout_only_native_bytes": sum(row["bytes"] for row in tiles.values()),
        "combined_native_bytes": lock["exact_combined_with_e386_bytes"],
        "fit_only_tile_receipts": fit["fit_accepted_tile_receipts"],
        "fit_shared_scout_tile_receipts": fit["fit_shared_scout_tile_receipts"],
        "new_holdout_only_tile_receipts": [tiles[i] for i in sorted(tiles)],
        "holdout_ncc_pixel_coverage": pixels,
        "independent_tiff_deflate_decode_matches_all_tiles": True,
        "model_inference_performed": False,
        "witness": "Observed residuals at two separate preselected landmarks in the fixed region.",
    }


def run_stage(args, payload):
    lock, _, scout, _, plan, _, _ = payload
    if args.stage == "verify":
        require(not args.acquire, "Verification never opens the network")
        return {
            "experiment": "E387",
            "protocol_sha256": LOCK_SHA,
            "stage": "sealed_exact_staged_scope_awaiting_fit_bytes",
            "cached_e386_scout_tile_sha256": {
                row["tile_id"]: row["body_sha256"] for row in scout["accepted_tiles"]
            },
            "confirmed_fit_range_count": len(lock["fit_intervals"]),
            "confirmed_holdout_range_count": len(lock["holdout_only_intervals"]),
            "exact_new_fit_bytes": lock["exact_new_fit_bytes"],
            "exact_new_holdout_bytes": lock["exact_new_holdout_bytes"],
            "combined_ranges_including_scout": lock["exact_combined_with_e386_ranges"],
            "combined_bytes_including_scout": lock["exact_combined_with_e386_bytes"],
            "original_combined_cap_passed": True,
            "accepted_new_native_bytes": 0,
        }
    fit_sealed = args.stage == "holdout"
    if fit_sealed:
        require(
            args.fit_seal is not None
            and args.fit_seal_sha256 is not None
            and args.holdout_raw is not None,
            "Holdout requires exact fit seal, its SHA-256, and distinct scratch",
        )
        fit = open_holdout_gate(args, payload)
        raw, rows = args.holdout_raw, plan["new_holdout_only_ranges"]
    else:
        raw, rows = args.fit_raw, plan["new_fit_ranges"]
    if args.acquire:
        failure = scout_worker.acquire(lock, raw, rows)
        if failure is not None:
            return failure | {
                "experiment": "E387",
                "protocol_sha256": LOCK_SHA,
                "stage": args.stage,
                "status": "abstained_after_native_confirmation_transport_failure",
                "native_axis_and_origin_verified": False,
            }
        if not fit_sealed:
            for tile in lock["shared_scout_tile_ids"]:
                for suffix in ("deflate", "headers"):
                    name = f"tile-{tile}.{suffix}"
                    shutil.copyfile(args.scout_raw / name, raw / name)
    return holdout_stage(args, payload, fit) if fit_sealed else fit_stage(args, payload)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("verify", "fit", "holdout"))
    for name in ("lock", "scout-raw", "preview", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("fit-raw", "holdout-raw", "fit-seal"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--fit-seal-sha256")
    parser.add_argument("--acquire", action="store_true")
    args = parser.parse_args()
    require(
        not args.output.exists()
        and not args.output.is_symlink()
        and args.output.parent.is_dir(),
        "Use an unused output path in an existing directory",
    )
    require(
        args.stage == "verify" or args.fit_raw is not None,
        "A fit scratch directory is required",
    )
    lock = read(args.lock, LOCK_SHA)
    write(args.output, run_stage(args, load(args, lock)))


if __name__ == "__main__":
    main()
