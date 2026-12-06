"""Plan the fixed P13 quality contexts from a qualified E371 native transform."""

import argparse
import gzip
import json
import os
from itertools import pairwise, product
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from scripts.ml import audit_e348_lyon_m2_spot_scores as scoring
from scripts.ml.audit_e341_lyon_m2_native_structure import hash_file, require, write
from scripts.ml.audit_e368_p13_preview_landmarks import get_json


LOCK_SHA = "44d7d46e00012f6a7d9798dffad250df35abdf291c85d5260d974adb933ed44c"
RESULTS = Path("outputs/mask-error-driven-loop-20261205")
FILES = {
    "e363": "e363-swarbrick-visium-replication.json",
    "e367": "e367-p13-native-structure.json",
    "e368": "e368-p13-preview-landmarks.json",
    "e370": "e370-p13-native-scout.json",
    "e371_lock": "e371-p13-native-confirmation-lock.json",
    "e343_thresholds": "e343-lyon-m2-registration-lock.json",
}
FIT = {"scout_fit", "fit_1", "fit_2"}
HOLD = {"holdout_1", "holdout_2"}


def qualify(confirmation, lineage, preview, scout, source, thresholds):
    require(
        confirmation["experiment"] == "E371"
        and confirmation["stage"] == "verified_native_orientation_and_translation"
        and confirmation["native_axis_and_origin_verified"] is True
        and confirmation["protocol_sha256"] == lineage["e371_lock"]
        and confirmation["e370_scout_sha256"] == lineage["e370"]
        and confirmation["e368_preview_sha256"] == lineage["e368"]
        and confirmation["independent_tiff_deflate_decode_matches_all_tiles"] is True
        and scout["passes_scout_gate"] is True,
        "Exact E371 held-out qualification is required before context planning",
    )
    transform = confirmation["fit_only_common_transform"]
    matrix = np.asarray(transform["matrix"], dtype=float)
    offset = scoring.vector(transform["offset_xy"], 2)
    require(
        np.array_equal(matrix, scout["best_matrix"])
        and np.array_equal(matrix @ matrix.T, np.eye(2)),
        "E371 transform must use the exact scout unit-slope isometry",
    )
    fit = confirmation["fit_residuals_preview_equivalent_px"]
    hold = confirmation["holdout_residuals_native_px"]
    scale = preview["loupe_geometry"]["geo_hires_scalef"]
    fit_scores, holdout_scores = (
        confirmation["fit_scores"],
        confirmation["holdout_scores"],
    )
    require(
        set(fit_scores) == FIT and set(holdout_scores) == HOLD,
        "Original fit or holdout role set changed",
    )
    shifts = {
        role: scoring.vector(score["translation_xy_preview_equivalent"], 2)
        for role, score in (fit_scores | holdout_scores).items()
    }
    median = np.median([shifts[role] for role in sorted(FIT)], axis=0)
    preview_center = (np.asarray(preview["author_preview_dimensions_xy"]) - 1) / 2
    native_center = (np.asarray(source["native_shape_xy"]) - 1) / 2
    independent_offset = native_center + (median - matrix @ preview_center) / scale
    require(
        set(fit) == FIT
        and set(hold) == HOLD
        and np.allclose(independent_offset, offset, rtol=0, atol=scoring.TOL)
        and all(
            row["interior_peak"]
            and row["correlation"] >= thresholds["minimum_other_landmark_correlation"]
            for row in (fit_scores | holdout_scores).values()
        )
        and all(
            abs(fit[k] - np.linalg.norm(shifts[k] - median)) <= scoring.TOL for k in FIT
        )
        and all(
            abs(hold[k] - np.linalg.norm(shifts[k] - median) / scale) <= scoring.TOL
            for k in HOLD
        )
        and all(np.isfinite(v) and v >= 0 for v in [*fit.values(), *hold.values()])
        and max(fit.values())
        <= thresholds["maximum_fit_residual_euclidean_preview_equivalent_px"]
        and max(hold.values()) * scale
        <= thresholds["maximum_each_holdout_residual_euclidean_preview_equivalent_px"]
        and abs(max(hold.values()) - confirmation["maximum_heldout_residual_native_px"])
        <= scoring.TOL,
        "E371 fit and holdout residuals exceed fixed registration limits",
    )
    marks = preview["landmark_plan"]["landmarks"]
    require(set(marks) == FIT | HOLD, "Exact E368 five landmark roles changed")
    preview_points = np.array([marks[role]["xy"] for role in sorted(marks)])
    native_markers = preview_points @ matrix.T / scale + offset + 0.5
    require(
        np.all(native_markers >= 0)
        and np.all(native_markers <= source["native_shape_xy"]),
        "Native registration landmarks escape the delivered TIFF",
    )
    return (
        matrix,
        offset,
        native_markers,
        max(max(fit.values()) / scale, max(hold.values())),
    )


def exact_tile_index(root, source):
    width, height = root["tile_size_xy"]
    columns, rows = root["tile_grid_xy"]
    dims = source["native_shape_xy"]
    require(
        width == height == 1024
        and root["compression_code"] == 8
        and root["predictor_code"] == 1
        and root["dimensions_xy"] == dims
        and [columns, rows] == [(n + width - 1) // width for n in dims]
        and len(root["tile_offsets"]) == len(root["tile_bytecounts"]) == columns * rows,
        "Expected the exact E367 level-zero Deflate tile layout",
    )
    index = {}
    for i, (start, count) in enumerate(
        zip(root["tile_offsets"], root["tile_bytecounts"], strict=True)
    ):
        end = start + count - 1
        require(
            0 < start <= end < source["native_bytes"],
            "Indexed interval escapes the TIFF",
        )
        index[i] = {
            "tile_id": i,
            "tile_xy": [i % columns, i // columns],
            "file": f"tile-{i}.deflate",
            "start": start,
            "end_inclusive": end,
            "bytes": count,
        }
    ordered = sorted(index.values(), key=lambda row: row["start"])
    require(
        all(a["end_inclusive"] < b["start"] for a, b in pairwise(ordered)),
        "Delivered level-zero indexed tile intervals overlap",
    )
    return index


def touched(box, root, index):
    x0, y0, x1, y1 = box
    w, h = root["tile_size_xy"]
    cols = root["tile_grid_xy"][0]
    ids = {
        y * cols + x
        for y in range(y0 // h, (y1 - 1) // h + 1)
        for x in range(x0 // w, (x1 - 1) // w + 1)
    }
    overlap = set()
    area = 0
    for idx, row in index.items():
        x, y = row["tile_xy"]
        horizontal = min(x1, (x + 1) * w) - max(x0, x * w)
        vertical = min(y1, (y + 1) * h) - max(y0, y * h)
        if horizontal > 0 and vertical > 0:
            overlap.add(idx)
            area += horizontal * vertical
    require(
        ids == overlap and area == (x1 - x0) * (y1 - y0),
        "Whole indexed TIFF tile coverage differs",
    )
    return sorted(ids)


def variants(center, hypotheses, source, hull):
    normals, intercept = hull.equations[:, :2], hull.equations[:, 2]
    result = []
    for hypothesis in hypotheses:
        mpp = hypothesis["mpp_nominal"]
        lo, hi = scoring.edges(center, mpp)
        box = scoring.outward(lo, hi)
        require(
            np.all(box[:2] >= 0) and np.all(box[2:] <= source["native_shape_xy"]),
            "A whole frozen context falls outside the delivered level-zero TIFF",
        )
        corners = np.array(list(product(*zip(box[:2], box[2:], strict=True))))
        result.append(
            {
                "hypothesis_id": hypothesis["id"],
                "mpp_nominal": mpp,
                "continuous_bounds_xyxy": np.r_[lo, hi].tolist(),
                "outward_bounds_xyxy": box.tolist(),
                "shape_xy": (box[2:] - box[:2]).tolist(),
                "minimum_hull_signed_native_px": float(
                    np.min(-(corners @ normals.T + intercept))
                ),
                "within_tiff": True,
            }
        )
    return result


def spot_support(spot, name, contexts, hull, guard, hypotheses, lock):
    parent = scoring.SPOT_CONTEXT[name]
    axis = float(np.max(np.abs(spot - contexts[parent]["center_tiff_edge_xy"])))
    margin = float(np.min(-(spot @ hull.equations[:, :2].T + hull.equations[:, 2])))
    primary = lock["primary_diameter_um"] / 2
    author = lock["secondary_diameter_native_px"] / 2
    return {
        "context_id": parent,
        "center_tiff_edge_xy": spot.tolist(),
        "disk_center_hull_margin_native_px": margin,
        "variants": [
            {
                "hypothesis_id": h["id"],
                "radius_native_px": primary / h["mpp_nominal"],
                "disk_margin_with_guard_native_px": margin
                - primary / h["mpp_nominal"]
                - guard,
                "core_margin_nominal_um": scoring.CORE_HALF_UM
                - axis * h["mpp_nominal"]
                - primary,
            }
            for h in hypotheses
        ],
        "author_pixel_disk_margin_with_guard_native_px": margin - author - guard,
        "author_pixel_disk_min_core_margin_nominal_um": (
            scoring.CORE_HALF_UM - (axis + author) * hypotheses[-1]["mpp_nominal"]
        ),
    }


def geometry(fixed, cache_groups, geo_spots, preview, source, root, transform, lock):
    matrix, offset, landmarks, guard = transform
    spots = geo_spots @ matrix.T + offset + 0.5
    geo_centers = np.vstack(((geo_spots[0] + geo_spots[1]) / 2, geo_spots[2:]))
    require(
        np.allclose(
            geo_centers * preview["loupe_geometry"]["geo_hires_scalef"],
            preview["landmark_plan"]["exact_preview_centers_xy"],
            rtol=0,
            atol=scoring.TOL,
        ),
        "Exact selected GEO centers changed since E368",
    )
    centers = np.vstack(((spots[0] + spots[1]) / 2, spots[2:]))
    hull = ConvexHull(landmarks)
    require(
        np.max(centers @ hull.equations[:, :2].T + hull.equations[:, 2]) < 0,
        "A frozen P13 analysis center is outside the registered landmark hull",
    )
    hypotheses = [
        {"id": name, "multiplier": factor, "mpp_nominal": mpp}
        for name, factor, mpp in zip(
            scoring.SCALES, lock["multipliers"], lock["nominal_mpp"], strict=True
        )
    ]
    index = exact_tile_index(root, source)
    contexts = {}
    union = set()
    for name, center in zip(scoring.CONTEXT_IDS, centers, strict=True):
        all_variants = variants(center, hypotheses, source, hull)
        maximum = all_variants[0]["outward_bounds_xyxy"]
        ids = touched(maximum, root, index)
        for row in all_variants:
            require(
                set(touched(row["outward_bounds_xyxy"], root, index)) <= set(ids),
                "Nominal bounds exceed fixed full RGB tile union",
            )
        union.update(ids)
        contexts[name] = {
            "center_tiff_edge_xy": center.tolist(),
            "maximum_bounds_xyxy": maximum,
            "variants": all_variants,
            "compressed_tile_ids": ids,
        }
    support = {
        name: spot_support(point, name, contexts, hull, guard, hypotheses, lock)
        for name, point in zip(scoring.SPOT_CONTEXT, spots, strict=True)
    }
    require(
        all(
            min(v["disk_margin_with_guard_native_px"], v["core_margin_nominal_um"]) >= 0
            for item in support.values()
            for v in item["variants"]
        ),
        "A primary P13 disk fails the registered hull or fixed central analysis core",
    )
    author_fits = all(
        min(
            item["author_pixel_disk_margin_with_guard_native_px"],
            item["author_pixel_disk_min_core_margin_nominal_um"],
        )
        >= 0
        for item in support.values()
    )
    cache = cache_manifest(cache_groups, source, index)
    spans = sorted((index[i] for i in union), key=lambda row: row["start"])
    reused = [row | cache[row["tile_id"]] for row in spans if row["tile_id"] in cache]
    new = [row for row in spans if row["tile_id"] not in cache]
    out = {
        "experiment": "E372",
        "lock_sha256": LOCK_SHA,
        "source": source,
        "native_reads_qualified": True,
        "optional_author_px_disk_qualified": author_fits,
        "native_fit_residual_guard_px": guard,
        "mpp_hypotheses": hypotheses,
        "contexts": contexts,
        "spots": support,
        "ranges": spans,
        "verified_reusable_tiles": reused,
        "additional_ranges": new,
        "native_range_count": len(spans),
        "native_bytes": sum(x["bytes"] for x in spans),
        "reusable_range_count": len(reused),
        "reusable_bytes": sum(x["bytes"] for x in reused),
        "additional_range_count": len(new),
        "additional_bytes": sum(x["bytes"] for x in new),
        "native_bytes_read": 0,
        "pinned_predecessors_sha256": fixed,
    }
    scoring.validate_geometry(
        out, lock, experiment="E372", geometry_lock_sha256=LOCK_SHA
    )
    return out


def cache_manifest(expected_groups, source, index):
    reused = {}
    for group, directory, accepted, expected_ids in expected_groups:
        require(
            len(accepted) == len(expected_ids)
            and {r["tile_id"] for r in accepted} == expected_ids,
            "Original qualification bytes do not match the fixed scout, fit or holdout scope",
        )
        for r in accepted:
            i = r["tile_id"]
            entry = index[i]
            body = directory / entry["file"]
            expected_range = f"bytes {entry['start']}-{entry['end_inclusive']}/{source['native_bytes']}"
            require(
                i not in reused
                and all(
                    r[k] == entry[k]
                    for k in ("tile_id", "tile_xy", "start", "end_inclusive", "bytes")
                )
                and r["status"] == 206
                and r["content_range"] == expected_range
                and body.is_file()
                and not body.is_symlink()
                and not body.stat().st_mode & 0o077
                and body.stat().st_size == entry["bytes"]
                and hash_file(body) == r["body_sha256"],
                "Original admitted Deflate cache body is missing or differs from its exact receipt",
            )
            reused[i] = {"cache_group": group, "body_sha256": r["body_sha256"]}
    return reused


def run(args):
    lock = get_json(args.lock, LOCK_SHA)
    pins = lock["pins"]
    docs = {key: get_json(RESULTS / name, pins[key]) for key, name in FILES.items()}
    require(
        hash_file(Path(scoring.__file__)) == pins["e348_scoring_geometry"],
        "Fixed geometry verifier changed",
    )
    confirmation = get_json(args.confirmation, pins["e371"])
    selected, structure, preview, scout = (
        docs[name] for name in ("e363", "e367", "e368", "e370")
    )
    mpp = lock["author_ome_spacing_um_xy"]
    native = structure["native_structure"]
    author = structure["exact_publisher_head"]["native_canonical"]
    scale_record = selected["selected"]["files"]["spatial_scalefactors_json.json.gz"]
    require(
        hash_file(args.geo_scales)
        == pins["p13_geo_scale_sidecar"]
        == scale_record["sha256"]
        and args.geo_scales.stat().st_size == scale_record["bytes"]
        and selected["selected"]["section"] == "P13_Vis"
        and native["ome_spacing_um_xy"] == mpp
        and mpp[0] == mpp[1]
        and lock["context_side_nominal_um"] == scoring.CONTEXT_UM
        and author["url"] == docs["e371_lock"]["source"]
        and author["content_length"] == docs["e371_lock"]["size"],
        "P13 exact author scale, geometry or source lineage changed",
    )
    with gzip.open(args.geo_scales, "rb") as stream:
        scales = json.loads(stream.read(2049))
    require(
        scales == selected["official_geo_scales"]
        and scales["spot_diameter_fullres"] == lock["secondary_diameter_native_px"]
        and scales["tissue_hires_scalef"]
        == preview["loupe_geometry"]["geo_hires_scalef"],
        "E363 exact GEO display diameter and E368 author preview scale no longer agree",
    )
    root = native["levels"][0]
    source = {
        "native_shape_xy": native["ome_dimensions_xy"],
        "native_url": author["url"],
        "native_bytes": author["content_length"],
        "author_ome_spacing_um_xy": mpp,
        "native_tile_size_xy": root["tile_size_xy"],
        "native_tile_grid_xy": root["tile_grid_xy"],
        "native_compression_code": root["compression_code"],
        "predictor_code": root["predictor_code"],
        "geo_hires_scalef": scales["tissue_hires_scalef"],
    }
    fixed_spots = selected["coordinate_only_eligibility"]
    geo = np.asarray(
        fixed_spots["chosen_interface_geo_fullres_xy"]
        + fixed_spots["chosen_controls_geo_fullres_xy"],
        dtype=float,
    )
    require(
        geo.shape == (4, 2) and len({tuple(row) for row in geo}) == 4,
        "Original four E363 roles changed",
    )
    transform = qualify(
        confirmation,
        pins,
        preview,
        scout,
        source,
        docs["e343_thresholds"]["registration"],
    )
    scout_tile_ids = {
        row["tile_id"] for row in preview["landmark_plan"]["candidate_scout"]["ranges"]
    }
    c = scout["confirmation_plan"]
    groups = (
        ("E370_scout", args.scout_cache, scout["accepted_tiles"], scout_tile_ids),
        (
            "E371_fit_only",
            args.confirmation_cache,
            confirmation["fit_only_tile_receipts"],
            {r["tile_id"] for r in c["new_fit_ranges"]},
        ),
        (
            "E371_holdout_only",
            args.confirmation_cache,
            confirmation["new_holdout_only_tile_receipts"],
            {r["tile_id"] for r in c["new_holdout_only_ranges"]},
        ),
    )

    lock = lock | {"nominal_mpp": [mpp[0] * x for x in lock["multipliers"]]}
    result = geometry(
        pins,
        groups,
        geo,
        preview,
        source,
        root,
        transform,
        lock,
    )
    write(args.output, result)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "confirmation",
        "geo-scales",
        "scout-cache",
        "confirmation-cache",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
