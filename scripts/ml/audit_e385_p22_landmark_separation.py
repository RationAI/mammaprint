"""Apply the unchanged geometry gates to each pre-existing P22 fit-2 candidate."""

import argparse
import hashlib
import io
import os
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull

from scripts.ml import audit_e368_p13_preview_landmarks as baseline
from scripts.ml import audit_e384_p22_preview_landmarks as prior_worker
from scripts.ml.audit_e341_lyon_m2_native_structure import (
    hash_file,
    read,
    require,
    write,
)
from scripts.ml.audit_e343_lyon_m2_registration import darkness, landmark_score, offsets


LOCK_SHA = "513416806da2433161d696f3c8b3c9adae535de9bf1e351c6108d30cb63efa8a"
RESULT_DIR = Path("outputs/mask-error-driven-loop-20261205")


def metrics(selected, centers):
    raw = np.asarray([record["xy"] for record in selected.values()])
    margin = None
    if len(np.unique(raw, axis=0)) >= 3 and np.linalg.matrix_rank(raw - raw[0]) == 2:
        hull = ConvexHull(raw).equations
        margin = float(np.min(-(centers @ hull[:, :2].T + hull[:, 2])))
    vertices = np.asarray([selected[k]["xy"] for k in ("scout_fit", "fit_1", "fit_2")])
    a, b = vertices[1:] - vertices[0]
    return {
        "minimum_pairwise_landmark_separation": min(
            float(np.linalg.norm(t - s)) for t, s in combinations(raw, 2)
        ),
        "fit_doubled_area": int(abs(a[0] * b[1] - a[1] * b[0])),
        "minimum_center_hull_margin": margin,
    }


def failing(metrics_result, policy, roi):
    texture = policy["landmarks"]
    clearance = metrics_result["minimum_center_hull_margin"]
    return [
        label
        for label, bad in (
            (
                "minimum_pairwise_separation",
                metrics_result["minimum_pairwise_landmark_separation"]
                < texture["minimum_pairwise_center_distance_preview_px"],
            ),
            (
                "minimum_fit_triangle_area",
                metrics_result["fit_doubled_area"]
                < texture["minimum_fit_triangle_doubled_area_preview_px_squared"],
            ),
            (
                "minimum_frozen_center_hull_margin",
                clearance is None
                or clearance
                < roi["coverage"][
                    "min_analysis_center_distance_inside_five_landmark_convex_hull_preview_px"
                ],
            ),
        )
        if bad
    ]


def plan_for(rgb, original, author, structure, policy, roi, held_roles):
    replay = baseline.landmark_plan(rgb, author, structure, policy, roi)
    require(
        replay == original,
        "E384 must reproduce completely before considering fit-2 alternatives",
    )
    require(
        replay["status"] == "abstained_before_native_reads"
        and not replay.get("unsupported_roles"),
        "Expected the original all-texture-qualified geometry abstention",
    )
    centers = np.asarray(replay["exact_preview_centers_xy"])
    source = structure["native_structure"]
    scale = author["official_geo_scales"]["tissue_hires_scalef"]
    shape = rgb.shape[1], rgb.shape[0]
    matrices = np.asarray(policy["geometry"]["candidate_matrices_xy_order"])
    texture = policy["landmarks"]
    old = replay["landmarks"]
    require(
        set(old) - set(held_roles) == {"fit_2"},
        "Original fit and holdout identities changed",
    )
    xy = baseline.strata_centers(shape, centers, roi["strata"], texture)["fit_2"]
    require(
        len(xy) == 184 and len(xy) == replay["landmark_support"]["fit_2"]["total"],
        "Finite candidate grid changed",
    )
    grid = darkness(rgb)
    scored = [landmark_score(grid, x, y, matrices, texture) for x, y in xy]
    candidates = sorted(
        (value for reason, value in scored if reason == "eligible"),
        key=lambda r: (-r["rank"], r["xy"][1], r["xy"][0]),
    )
    require(
        len(candidates) == replay["landmark_support"]["fit_2"]["eligible"]
        and old["fit_2"] == candidates[0],
        "Inherited rank changed",
    )
    bind = {
        "source": {
            "native_shape_xy": source["ome_dimensions_xy"],
            "geo_hires_scalef": scale,
        }
    }
    candidate_centers = offsets(
        bind, shape, [np.asarray(old["scout_fit"]["xy"])], matrices, np.zeros(2)
    )
    radius = (
        texture["patch_side_preview_px"] // 2
        + policy["geometry"]["scout_max_translation_preview_equivalent_px_per_axis"]
        + 3
    ) / scale
    scout = baseline.scout_plan(source, candidate_centers, radius)
    codec_gate = scout["bytes"] <= policy["transport"]["max_scout_bytes"]
    reports = []
    base = {
        "number_fixed_stratum_coordinates_evaluated": len(xy),
        "number_texture_eligible": len(candidates),
        "landmark_support": replay["landmark_support"],
        "original_e384_abstention_reproduced": True,
        "exact_preview_centers_xy": replay["exact_preview_centers_xy"],
        "preserved_original_landmark_roles": held_roles,
    }
    for rank, candidate in enumerate(candidates, 1):
        selected = old | {"fit_2": candidate}
        measured = metrics(selected, centers)
        rejection = failing(measured, policy, roi)
        if not codec_gate:
            rejection.append("original_compressed_scout_cap")
        if rejection:
            reports.append({"rank": rank, "failed_gates": rejection})
            continue
        return (
            base
            | measured
            | {
                "status": "qualified_bounded_compressed_tile_scout",
                "selected_fit_2_original_rank_one_based": rank,
                "original_fit_2": old["fit_2"],
                "landmarks": selected,
                "candidate_scout": scout,
                "preceding_rejected_candidate_gates": reports,
                "independent_codec_union_check": prior_worker.verify_codec_union(
                    scout, structure
                ),
            }
        )
    return base | {
        "status": "abstained_no_geometry_qualified_existing_fit_2",
        "preceding_rejected_candidate_gates": reports,
        "candidate_scout": scout,
    }


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("lock", "preview", "output"):
        p.add_argument(f"--{option}", type=Path, required=True)
    args = p.parse_args()
    lock = read(args.lock, LOCK_SHA)
    pins = lock["pins"]
    require(
        hash_file(Path(baseline.__file__)) == pins["e368_preview_worker"],
        "Original E368 worker changed",
    )
    original = read(
        RESULT_DIR / "e384-p22-preview-landmarks.json",
        pins["e384_result_and_original_abstention"],
    )
    author = read(
        RESULT_DIR / "e377-p22-held-spot-selection.json", pins["e377_frozen_spots"]
    )
    structure = read(
        RESULT_DIR / "e382-p22-structure-continuation.json",
        pins["e382_native_structure"],
    )
    policy = read(
        RESULT_DIR / "e343-lyon-m2-registration-lock.json", pins["e343_template_policy"]
    )
    roi = read(
        RESULT_DIR / "e346-lyon-m2-roi-registration-lock.json", pins["e346_roi_policy"]
    )
    preview = original["accepted_exact_author_payloads"]["preview"]
    require(
        hash_file(args.preview) == preview["sha256"]
        and args.preview.stat().st_size == preview["bytes"],
        "Original P22 author preview body changed",
    )
    png, size = baseline.decode_preview(
        args.preview.read_bytes(), preview["bytes"], policy["source"]
    )
    require(
        hashlib.sha256(png).hexdigest() == original["author_preview_png_sha256"]
        and list(size) == original["author_preview_dimensions_xy"],
        "Original exact PNG pixels changed",
    )
    with Image.open(io.BytesIO(png)) as image:
        plan = plan_for(
            np.asarray(image),
            original["landmark_plan"],
            author,
            structure,
            policy,
            roi,
            lock["preserve_coordinates_for_landmark_roles"],
        )
    write(
        args.output,
        {
            "experiment": "E385",
            "protocol_sha256": LOCK_SHA,
            "e384_immutable_abstention_sha256": pins[
                "e384_result_and_original_abstention"
            ],
            "author_preview_dimensions_xy": original["author_preview_dimensions_xy"],
            "author_preview_png_sha256": original["author_preview_png_sha256"],
            "lattice_roles_changed": False,
            "landmark_plan": plan,
            "new_network_bytes": 0,
            "native_tiff_image_payload_bytes_read": 0,
            "native_image_transform_verified": False,
        },
    )


if __name__ == "__main__":
    main()
