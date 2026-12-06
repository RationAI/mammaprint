"""Seal the P22 context geometry and exact compressed tile ranges using cached receipts."""

import argparse
import gzip
import json
import os
from pathlib import Path

import numpy as np

from scripts.ml import audit_e348_lyon_m2_spot_scores as scoring
from scripts.ml import audit_e372_p13_full_context_plan as context
from scripts.ml.audit_e341_lyon_m2_native_structure import (
    hash_file,
    read,
    require,
    write,
)


FILES = {
    "thresholds": "e343-lyon-m2-registration-lock.json",
    "spots": "e377-p22-held-spot-selection.json",
    "structure": "e382-p22-structure-continuation.json",
    "preview": "e384-p22-preview-landmarks.json",
    "witnesses": "e385-p22-landmark-separation.json",
    "scout": "e386-p22-native-scout.json",
    "confirmation_lock": "e387-p22-native-confirmation-lock.json",
    "fit_seal": "e387-p22-fit-before-holdout.json",
    "confirmation": "e387-p22-native-confirmation.json",
}


def verify_transform(docs, pins, source, scale):
    preview, witnesses, scout, fit_seal, confirmation = (
        docs[key]
        for key in ("preview", "witnesses", "scout", "fit_seal", "confirmation")
    )
    require(
        confirmation["experiment"] == "E387"
        and confirmation["stage"] == "verified_native_orientation_and_translation"
        and confirmation["native_axis_and_origin_verified"] is True
        and confirmation["independent_tiff_deflate_decode_matches_all_tiles"] is True
        and confirmation["model_inference_performed"] is False
        and confirmation["fit_only_seal_sha256"] == pins["fit_seal"]
        and confirmation["protocol_sha256"] == pins["confirmation_lock"]
        and confirmation["e386_scout_sha256"] == pins["scout"]
        and confirmation["e385_landmark_plan_sha256"] == pins["witnesses"]
        and fit_seal["stage"] == "frozen_fit_before_holdout_access"
        and fit_seal["fit_passed"] is True
        and fit_seal["holdout_image_bytes_read"] == 0
        and scout["passes_scout_gate"] is True
        and witnesses["lattice_roles_changed"] is False
        and preview["author_preview_dimensions_xy"]
        == witnesses["author_preview_dimensions_xy"]
        and preview["author_preview_png_sha256"]
        == witnesses["author_preview_png_sha256"],
        "Expected the exact P22 author preview and independent E387 qualification",
    )
    transform = confirmation["fit_only_common_transform"]
    matrix = np.asarray(transform["matrix"], dtype=float)
    offset = scoring.vector(transform["offset_xy"], 2)
    fit_scores, holdout_scores = (
        confirmation["fit_scores"],
        confirmation["holdout_scores"],
    )
    fit, holdout = (
        confirmation[key]
        for key in (
            "fit_residuals_preview_equivalent_px",
            "holdout_residuals_native_px",
        )
    )
    marks = witnesses["landmark_plan"]["landmarks"]
    require(
        transform == fit_seal["fit_only_candidate_geo_fullres_to_native_xy"]
        and fit_scores == fit_seal["fit_scores_by_landmark"]
        and fit == fit_seal["fit_residuals_preview_equivalent_px"]
        and np.array_equal(matrix, np.eye(2))
        and np.array_equal(matrix, scout["best_matrix"])
        and fit.keys() == fit_scores.keys() == context.FIT
        and holdout.keys() == holdout_scores.keys() == context.HOLD
        and marks.keys() == context.FIT | context.HOLD,
        "P22 fit, holdout, orientation, or exact frozen transform changed",
    )
    shifts = {
        role: scoring.vector(score["translation_xy_preview_equivalent"], 2)
        for role, score in (fit_scores | holdout_scores).items()
    }
    shift = np.median([shifts[role] for role in sorted(context.FIT)], axis=0)
    preview_center = (np.array(preview["author_preview_dimensions_xy"]) - 1) / 2
    native_center = (np.array(source["native_shape_xy"]) - 1) / 2
    independent_offset = native_center + (shift - matrix @ preview_center) / scale
    thresholds = docs["thresholds"]["registration"]
    require(
        np.allclose(independent_offset, offset, rtol=0, atol=scoring.TOL)
        and all(
            row["interior_peak"]
            and row["correlation"] >= thresholds["minimum_other_landmark_correlation"]
            for row in (fit_scores | holdout_scores).values()
        )
        and all(
            abs(fit[k] - np.linalg.norm(shifts[k] - shift)) <= scoring.TOL for k in fit
        )
        and all(
            abs(holdout[k] - np.linalg.norm(shifts[k] - shift) / scale) <= scoring.TOL
            for k in holdout
        )
        and max(fit.values())
        <= thresholds["maximum_fit_residual_euclidean_preview_equivalent_px"]
        and max(holdout.values()) * scale
        <= thresholds["maximum_each_holdout_residual_euclidean_preview_equivalent_px"]
        and max(holdout.values()) == confirmation["maximum_heldout_residual_native_px"],
        "P22 fit or holdout checks differ from the frozen registration rules",
    )
    native_marks = np.array([marks[role]["xy"] for role in sorted(marks)]) @ matrix.T
    native_marks = native_marks / scale + offset + 0.5
    require(
        np.all(native_marks >= 0) and np.all(native_marks <= source["native_shape_xy"]),
        "A required registration landmark lies outside the native source",
    )
    return (
        matrix,
        offset,
        native_marks,
        max(max(fit.values()) / scale, max(holdout.values())),
    )


def plan(args, lock):
    pins = lock["pins"]
    docs = {key: read(context.RESULTS / path, pins[key]) for key, path in FILES.items()}
    require(
        hash_file(Path(context.__file__)) == pins["e372_worker"]
        and hash_file(Path(scoring.__file__)) == pins["e348_geometry"],
        "Pinned P13 or E348 geometry method changed",
    )
    selected, structure, preview, witnesses, scout, confirmation, confirmation_lock = (
        docs[key]
        for key in (
            "spots",
            "structure",
            "preview",
            "witnesses",
            "scout",
            "confirmation",
            "confirmation_lock",
        )
    )
    saved_scales = selected["transport"]["exact_geo_metadata_bodies"][
        "spatial_scalefactors_json.json.gz"
    ]
    require(
        args.geo_scales.stat().st_size == saved_scales["bytes"]
        and hash_file(args.geo_scales) == saved_scales["sha256"] == pins["geo_scales"],
        "P22 GEO author scale sidecar changed",
    )
    with gzip.open(args.geo_scales, "rb") as stream:
        scales = json.loads(stream.read(2049))
    native = structure["native_structure"]
    root = native["levels"][0]
    scale = scales["tissue_hires_scalef"]
    mpp = lock["author_ome_spacing_um_xy"]
    url, etag, size = (confirmation_lock[key] for key in ("source", "etag", "size"))
    require(
        selected["selection_audit"]["chosen_section"] == "P22_Vis"
        and selected["selection_audit"]["chosen_geo_sample"] == "GSM10145008"
        and native["ome_spacing_um_xy"] == mpp
        and mpp[0] == mpp[1]
        and structure["independent_root_verification"][
            "tile_offsets_and_counts_independently_reproduced"
        ]
        == len(root["tile_offsets"])
        and url == structure["exact_source_url"] == scout["exact_source_url"]
        and etag == structure["exact_source_etag"] == scout["exact_source_etag"]
        and lock["context_side_nominal_um"] == scoring.CONTEXT_UM
        and scales == selected["official_geo_scales"]
        and scales["spot_diameter_fullres"] == lock["secondary_diameter_native_px"]
        and scale == preview["loupe_geometry"]["geo_hires_scalef"],
        "P22 source, root TIFF index, context size, or exact author scales changed",
    )
    source = {
        "native_shape_xy": native["ome_dimensions_xy"],
        "native_url": url,
        "native_etag": etag,
        "native_bytes": size,
        "author_ome_spacing_um_xy": mpp,
        "native_tile_size_xy": root["tile_size_xy"],
        "native_tile_grid_xy": root["tile_grid_xy"],
        "native_compression_code": root["compression_code"],
        "predictor_code": root["predictor_code"],
        "geo_hires_scalef": scale,
    }
    fixed = selected["coordinate_only_eligibility"]
    geo = (
        fixed["chosen_interface_geo_fullres_xy"]
        + fixed["chosen_controls_geo_fullres_xy"]
    )
    require(
        geo == lock["fixed_geo_fullres_xy"]
        and witnesses["landmark_plan"]["exact_preview_centers_xy"]
        == preview["landmark_plan"]["exact_preview_centers_xy"],
        "The original E377 four spot roles or their context centers changed",
    )
    scout_ranges = witnesses["landmark_plan"]["candidate_scout"]["ranges"]
    scout_receipts = {r["tile_id"]: r for r in scout["accepted_tiles"]}
    require(
        {r["tile_id"] for r in confirmation["fit_shared_scout_tile_receipts"]}
        == set(confirmation_lock["shared_scout_tile_ids"])
        and all(
            scout_receipts[r["tile_id"]] == r
            for r in confirmation["fit_shared_scout_tile_receipts"]
        ),
        "An original shared scout body differs from its confirmation receipt",
    )
    acquisition = scout["confirmation_plan"]
    cache_groups = [
        ("E386_scout", args.scout_cache, scout["accepted_tiles"], scout_ranges),
        (
            "E387_fit_only",
            args.fit_cache,
            confirmation["fit_only_tile_receipts"],
            acquisition["new_fit_ranges"],
        ),
        (
            "E387_holdout_only",
            args.holdout_cache,
            confirmation["new_holdout_only_tile_receipts"],
            acquisition["new_holdout_only_ranges"],
        ),
    ]
    groups = [
        (name, directory, accepted, {r["tile_id"] for r in ranges})
        for name, directory, accepted, ranges in cache_groups
    ]
    nominal = lock | {"nominal_mpp": [mpp[0] * x for x in lock["multipliers"]]}
    geometry = context.geometry(
        pins,
        groups,
        np.array(geo, dtype=float),
        preview,
        source,
        root,
        verify_transform(docs, pins, source, scale),
        nominal,
    )
    geometry.update(
        experiment="E388",
        lock_sha256=args.lock_sha256,
        stage="transport_plan_only",
        context_transport_approved=False,
        independent_blinded_he_quality_release=False,
        author_display_disk_diameter_native_px=lock["secondary_diameter_native_px"],
        minimum_primary_disk_hull_margin_native_px=min(
            v["disk_margin_with_guard_native_px"]
            for s in geometry["spots"].values()
            for v in s["variants"]
        ),
        minimum_primary_disk_core_margin_nominal_um=min(
            v["core_margin_nominal_um"]
            for s in geometry["spots"].values()
            for v in s["variants"]
        ),
        max_new_body_bytes=max(
            (r["bytes"] for r in geometry["additional_ranges"]), default=0
        ),
        transport=lock["future_exact_transport"],
    )
    scoring.validate_geometry(
        geometry, nominal, experiment="E388", geometry_lock_sha256=args.lock_sha256
    )
    return geometry


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "geo-scales",
        "scout-cache",
        "fit-cache",
        "holdout-cache",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--lock-sha256", required=True)
    args = parser.parse_args()
    lock = read(args.lock, args.lock_sha256)
    require(lock["experiment"] == "E388", "Expected E388 lock")
    require(
        hash_file(Path(__file__)) == lock["worker_sha256"], "Pinned E388 worker changed"
    )
    try:
        result = plan(args, lock)
    except ValueError as exc:
        write(
            args.output,
            {
                "experiment": "E388",
                "stage": "abstained",
                "lock_sha256": args.lock_sha256,
                "reason": str(exc),
                "native_bytes_read": 0,
                "context_transport_approved": False,
            },
        )
        raise SystemExit(2) from exc
    write(args.output, result)


if __name__ == "__main__":
    main()
