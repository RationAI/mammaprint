"""Count E101 256 µm spot-neighborhood proxies, optionally auditing an existing map."""

from __future__ import annotations

import argparse
import csv
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

from preprocessing.slide_statistics import file_digest, write_json
from scripts.preprocessing.prepare_e99_ilc_native import checked_json, png_geometry
from scripts.preprocessing.screen_e100_ilc_donor import (
    FOOTPRINT,
    nominal_mpp,
    sample_areas,
    score_geometry,
    spot_centers,
)


def load_annotation(path, sha256):
    if file_digest(path) != sha256:
        raise ValueError("Published annotation CSV does not match the pinned digest")
    with path.open(newline="") as handle:
        rows = list(csv.reader(handle))
    if (
        not rows
        or any(len(row) != 23 or row[1] not in {"0", "1"} for row in rows)
        or len({row[0] for row in rows}) != len(rows)
    ):
        raise ValueError(
            "Unexpected authors' spot positions, class columns or barcode roster"
        )
    fractions = np.asarray([row[6:] for row in rows], dtype=float)
    if (
        not np.isfinite(fractions).all()
        or np.any(fractions < 0)
        or not np.allclose(fractions.sum(axis=1), 1, atol=1e-10, rtol=0)
    ):
        raise ValueError("Invalid authors' spot class fractions")
    return [row[:6] for row in rows], fractions


def count_neighbors(spots, fractions, probes, mpp):
    tumor_positive = [
        (int(spot[5]) + 0.5, int(spot[4]) + 0.5)
        for spot, fraction in zip(spots, fractions, strict=True)
        if spot[1] == "1" and fraction[0] > 0
    ]
    probe_centers = np.asarray(list(probes.values())).reshape(-1, 2)
    tumor_centers = np.asarray(tumor_positive).reshape(-1, 2)
    radius = FOOTPRINT / (2 * mpp)
    counts = cKDTree(tumor_centers).query_ball_point(
        probe_centers,
        radius,
        p=np.inf,
        return_length=True,
    )
    return dict(zip(probes, map(int, counts), strict=True)), len(tumor_positive)


def audit_map(args, anchors, neighbors, mpp):
    summary = checked_json(args.audit_coverage, args.audit_coverage_sha256)
    annotation_name = "tissue_positions_list_annotation.csv"
    if (
        summary["donor"] != args.donor
        or summary["source_asset_sha256"][annotation_name] != args.annotation_sha256
        or summary["sampler_sha256"] != file_digest(args.sampler)
        or mpp != summary["nominal_fullres_mpp_from_100um_adjacent_visium_spacing"]
    ):
        raise ValueError(
            "The E100 map audit must match this donor, CSV, sampler and MPP"
        )
    map_path = args.annotation.parent / f"{args.donor}.png"
    if summary["source_asset_sha256"][map_path.name] != file_digest(map_path):
        raise ValueError("The original labeled map does not match its E100 digest")
    map_size = np.asarray(png_geometry(map_path))
    map_step = summary["presumed_map_pixel_edge_step_fullres"][0]
    if summary["presumed_map_pixel_edge_step_fullres"] != [map_step, map_step]:
        raise ValueError("The E100 audit requires the verified isotropic map grid")
    with TemporaryDirectory(prefix=".e101-map-", dir=args.output.parent) as temp:
        areas = sample_areas(
            anchors,
            mpp,
            map_size,
            map_step,
            map_path.resolve(),
            args.sampler.resolve(),
            Path(temp),
        )
    actual, rows, _ = score_geometry(anchors, mpp, map_size * map_step, areas)
    recorded = summary["mpp_multiplier_scenarios"]["1.0"]
    for key in (
        "eligible_counts",
        "ineligible_counts",
        "e99_greedy_pair_count",
        "maximum_nonoverlap_pairs_capped_at_six",
    ):
        if actual[key] != recorded[key]:
            raise ValueError(f"Reconstructed nominal E100 result differs: {key}")
    controls = {
        alias for alias, row in rows.items() if row["group"] == "map_stroma_only"
    }
    pred = {alias for alias, count in neighbors.items() if count == 0}
    return {
        "pinned_e100_coverage_sha256": args.audit_coverage_sha256,
        "exact_controls_all_stroma_positive_anchors": len(controls),
        "exact_controls_in_small_spot_stroma_only_anchors": len(
            controls & neighbors.keys()
        ),
        "proxy_clear_and_exact_control": len(pred & controls),
        "proxy_clear_mapped_tumor_present": sum(
            alias in areas and areas[alias]["tumor"] > 1e-10 for alias in pred
        ),
        "exact_greedy_pairs": actual["e99_greedy_pair_count"],
        "exact_maximum_pairs_capped_at_six": actual[
            "maximum_nonoverlap_pairs_capped_at_six"
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor", required=True)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--annotation-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-coverage", type=Path)
    parser.add_argument("--audit-coverage-sha256")
    parser.add_argument("--sampler", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if re.fullmatch(r"ST[0-9]+", args.donor) is None:
        raise ValueError("Expected the published ST donor ID")
    audit_settings = (args.audit_coverage, args.audit_coverage_sha256, args.sampler)
    if any(audit_settings) and not all(audit_settings):
        raise ValueError("Supply all three optional E100 audit arguments together")
    spots, fractions = load_annotation(args.annotation, args.annotation_sha256)
    mpp, pitch = nominal_mpp(spots)
    anchors = spot_centers(spots, fractions)
    probes = {
        alias: anchor["center_fullres_xy"]
        for alias, anchor in anchors.items()
        if anchor["small_spot_group"] == "stroma_without_tumor"
    }
    counts, positive = count_neighbors(spots, fractions, probes, mpp)
    summary = {
        "donor": args.donor,
        "annotation_sha256": args.annotation_sha256,
        "nominal_mpp": mpp,
        "lattice_pitch": pitch,
        "footprint_um": FOOTPRINT,
        "in_tissue_tumor_positive_spot_centers": positive,
        "small_spot_stroma_only_anchors": len(probes),
        "proxy_clear_anchors": sum(count == 0 for count in counts.values()),
        "positive_centers_in_neighborhood_distribution": {
            str(count): sum(value == count for value in counts.values())
            for count in sorted(set(counts.values()))
        },
        "map_audit": audit_map(args, anchors, counts, mpp)
        if all(audit_settings)
        else None,
    }
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json(args.output, summary)


if __name__ == "__main__":
    main()
