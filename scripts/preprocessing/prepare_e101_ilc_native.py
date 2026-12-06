"""Verify native replication registration and export five locked ILC pairs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from preprocessing.slide_statistics import file_digest, write_json
from scripts.preprocessing.prepare_e99_ilc_native import (
    SEMANTIC,
    checked_json,
    native_registration,
    palette_and_fractions,
    png_geometry,
    prepare_contexts,
    read_spots,
)
from scripts.preprocessing.screen_e99_ilc_controls import encode_outputs
from scripts.preprocessing.screen_e100_ilc_donor import (
    AUX_NAMES,
    FOOTPRINT,
    nominal_mpp,
    predicted_map_step,
    sample_areas,
    score_geometry,
    spot_centers,
)


DONORS = ("ST55", "ST43")
PRIMARY_PAIRS = 5


def checked_asset(assets, member, path, digest):
    transfer = checked_json(path, digest)
    if transfer["archive_member"] != member:
        raise ValueError(f"Transfer receipt is for the wrong archive member: {member}")
    asset = assets / Path(member).name
    if (
        asset.stat().st_size != transfer["uncompressed_member_bytes"]
        or file_digest(asset) != transfer["sha256"]
    ):
        raise ValueError(
            f"Local archive member differs from the verified receipt: {member}"
        )
    return asset


def candidate_manifest(args, slide_path, preview_path, coverage):
    args.output.mkdir(mode=0o700)
    folder = args.assets
    map_name = f"{args.donor}.png"
    for name in (map_name, *AUX_NAMES):
        if file_digest(folder / name) != coverage["source_asset_sha256"][name]:
            raise ValueError(f"A verified native-stage input changed: {name}")
    map_path = folder / map_name
    map_size = np.asarray(png_geometry(map_path))
    scales = json.loads((folder / AUX_NAMES[0]).read_bytes())
    map_step = predicted_map_step(map_size, scales)
    spots, published = read_spots(folder)
    grid_mpp, _ = nominal_mpp(spots)
    with Image.open(preview_path) as preview:
        target = np.asarray(preview.convert("RGB"))
    native_size, mpp, proof = native_registration(
        slide_path, map_size, map_step, scales, target, grid_mpp
    )
    if (
        native_size.tolist() != coverage["presumed_fullres_size_xy"]
        or [map_step, map_step] != coverage["presumed_map_pixel_edge_step_fullres"]
        or grid_mpp
        != coverage["nominal_fullres_mpp_from_100um_adjacent_visium_spacing"]
    ):
        raise ValueError(
            "Native geometry differs from the pinned original-map preflight"
        )
    anchors = spot_centers(spots, published)
    with TemporaryDirectory(prefix=".e101-labels-", dir=args.output) as directory:
        scratch = Path(directory)
        sampler = args.sampler.resolve()
        if file_digest(sampler) != coverage["sampler_sha256"]:
            raise ValueError(
                "Exact label sampler differs from the pre-native coverage worker"
            )
        _, spot_proof = palette_and_fractions(
            map_path,
            sampler,
            scratch,
            (spots, published),
            map_size,
            native_size,
            scales,
            [],
        )
        if spot_proof != coverage["working_geometry"]:
            raise ValueError("The archived author spot reconstruction differs")
        areas = sample_areas(
            anchors, mpp, map_size, map_step, map_path, sampler, scratch
        )
        summary, audit, pairs = score_geometry(anchors, mpp, native_size, areas)
        if len(pairs) < PRIMARY_PAIRS:
            raise ValueError(
                f"The verified native map supports only {len(pairs)} of five registered pairs"
            )
        primary = pairs[:PRIMARY_PAIRS]
        selected = {}
        for pair in primary:
            for group in ("mixed", "map_stroma_only"):
                alias = pair[group]
                center = anchors[alias]["center_fullres_xy"]
                half = FOOTPRINT / (2 * mpp * map_step)
                bbox = (
                    np.r_[
                        np.floor(center / map_step - half),
                        np.ceil(center / map_step + half),
                    ]
                    .astype(int)
                    .tolist()
                )
                selected[alias] = {
                    "alias": alias,
                    "center_native_xy": center.tolist(),
                    "label_bbox_map_xyxy": bbox,
                }
        palette = scratch / "palette.rgb"
        command = [
            str(sampler),
            str(map_path),
            str(palette),
            str(scratch / "unused.index"),
            "1",
            "1",
        ]
        encode_outputs(command, palette, scratch, args.output, list(selected.values()))
    common = {
        "schema_version": 1,
        "donor": args.donor,
        "native_mpp_xy": mpp.tolist(),
        "native_size_xy": native_size.tolist(),
        "annotation_size_xy": map_size.tolist(),
        "map_origin_native_xy": [0, 0],
        "map_step_native_xy": [map_step, map_step],
    }
    registration = args.output / "registration.json"
    write_json(
        registration,
        common
        | proof
        | {
            "spot_reconstruction": spot_proof,
            "source_ndpi_acquisition_receipt_sha256": args.native_receipt_sha256,
            "source_preview_acquisition_receipt_sha256": args.preview_receipt_sha256,
            "label_screen_receipt_sha256": args.coverage_sha256,
            "source_ndpi_digest_repeated": True,
        },
    )
    candidate_path = args.output / "candidate.json"
    write_json(
        candidate_path,
        common
        | {
            "annotation_kind": "pathologist_led_ML_propagated",
            "label_codes": SEMANTIC,
            "registration_receipt": {
                "basename": registration.name,
                "sha256": file_digest(registration),
            },
            "candidates": list(selected.values()),
        },
    )
    write_json(
        args.output / "native-pairs.json",
        {
            "donor": args.donor,
            "scope": "geometry_only_at_verified_scanner_mpp",
            "label_screen_receipt_sha256": args.coverage_sha256,
            "registration_receipt_sha256": file_digest(registration),
            "annotation_manifest_sha256": file_digest(candidate_path),
            "summary": summary,
            "e99_greedy_pairs": pairs,
            "expected_primary_pairs": [
                {group: pair[group] for group in ("mixed", "map_stroma_only")}
                for pair in primary
            ],
            "all_anchors": audit,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    candidates = modes.add_parser("candidates")
    candidates.add_argument("--sampler", type=Path, required=True)
    contexts = modes.add_parser("contexts")
    contexts.add_argument("--selection", type=Path, required=True)
    contexts.add_argument("--selection-sha256", required=True)
    contexts.add_argument("--candidates", type=Path, required=True)
    contexts.add_argument("--native-pairs", type=Path, required=True)
    contexts.add_argument("--native-pairs-sha256", required=True)
    for mode in (candidates, contexts):
        mode.add_argument("--donor", choices=DONORS, default="ST55")
        for name in (
            "assets",
            "native-receipt",
            "preview-receipt",
            "coverage",
            "output",
        ):
            mode.add_argument(f"--{name}", type=Path, required=True)
        for name in (
            "native-receipt-sha256",
            "preview-receipt-sha256",
            "coverage-sha256",
        ):
            mode.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    coverage = checked_json(args.coverage, args.coverage_sha256)
    if (
        coverage["donor"] != args.donor
        or coverage["status"] != "prospective_label_coverage_only"
        or not coverage[
            "preferred_target_met_by_e99_greedy_pairs_at_every_probed_scale"
        ]
    ):
        raise ValueError(
            "The donor must pass its pinned prospective coverage preference"
        )
    slide = checked_asset(
        args.assets,
        f"NDPI_H&E_IMAGES/{args.donor}.ndpi",
        args.native_receipt,
        args.native_receipt_sha256,
    )
    preview = checked_asset(
        args.assets,
        f"spaceRanger_output/{args.donor}/outs/spatial/tissue_lowres_image.png",
        args.preview_receipt,
        args.preview_receipt_sha256,
    )
    if args.mode == "contexts":
        native_pairs = checked_json(args.native_pairs, args.native_pairs_sha256)
        selection = checked_json(args.selection, args.selection_sha256)
        groups = ("mixed", "map_stroma_only")
        pairs = [{group: row[group] for group in groups} for row in selection["pairs"]]
        if (
            native_pairs["donor"] != args.donor
            or native_pairs["label_screen_receipt_sha256"] != args.coverage_sha256
            or native_pairs["registration_receipt_sha256"]
            != selection["registration_receipt_sha256"]
            or native_pairs["annotation_manifest_sha256"]
            != selection["annotation_manifest_sha256"]
            or len(pairs) != PRIMARY_PAIRS
            or pairs != native_pairs["expected_primary_pairs"]
            or len(selection["selected"]) != 2 * PRIMARY_PAIRS
            or {row["alias"] for row in selection["selected"]}
            != {value for row in pairs for value in row.values()}
        ):
            raise ValueError(
                "Source context export requires the exact locked five primary pairs"
            )
    final = args.output
    if final.exists() or not final.parent.is_dir():
        raise ValueError(
            "Use a new owner-private output under an existing parent directory"
        )
    with TemporaryDirectory(prefix=".ilc-replication-", dir=final.parent) as temp:
        args.output = Path(temp) / "result"
        if args.mode == "candidates":
            candidate_manifest(args, slide, preview, coverage)
        else:
            prepare_contexts(
                args, slide, donor=args.donor, blind_packet=args.donor == "ST55"
            )
        if final.exists():
            raise FileExistsError(final)
        os.rename(args.output, final)


if __name__ == "__main__":
    main()
