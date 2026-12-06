"""Assemble the two published E109 MIDOG++ ROIs from sealed native JPEG tiles."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.audit_e107_mitosis_points import FRAME, load_points, load_regions
from scripts.preprocessing.prepare_e99_ilc_native import checked_json


SCOPE_SHA256 = "045f0d46450f2e6a0514a372d08cc9360ec0dbe1dbf47b4e448bb1438d355580"
E107_CROP_MANIFEST_SHA256 = (
    "a0822914b1cf9a33f61d6fd5d33d0cb0a20917c96fe15d2e11d00531e5129fad"
)
CASE_IDS = ("006", "100")
TILE_SIZE = 512
ASSET_FRAME = "native_roi_pixel_edge_xy"


def input_tiles(args, scope):
    transfer = checked_json(args.transport, args.transport_sha256)
    e107_cache = checked_json(
        args.cache / "verified-tile-transfer.json",
        scope["cached_e107_transfer_receipt_sha256"],
    )
    if (
        transfer["state"] != "verified"
        or transfer["scope_sha256"] != SCOPE_SHA256
        or transfer["verified_objects"] != scope["new_jpeg_objects"]
        or transfer["response_body_bytes"] != scope["max_total_new_jpeg_body_bytes"]
        or e107_cache["state"] != "verified"
    ):
        raise ValueError(
            "Require the verified scoped transfer and immutable E107 cache"
        )
    new = {row["repo_path"]: row for row in transfer["objects"]}
    cached = {row["repo_path"]: row for row in e107_cache["verified_objects"]}
    all_tiles = [tile for case in scope["cases"].values() for tile in case["tiles"]]
    if (
        len(cached) != scope["cached_jpeg_objects"]
        or len(new) != len(transfer["objects"])
        or len(new) != scope["new_jpeg_objects"]
        or new.keys() & cached.keys()
        or {tile["repo_path"] for tile in all_tiles} != (new.keys() | cached.keys())
    ):
        raise ValueError(
            "Verified object roster differs from the native-level ROI scope"
        )
    sealed = {}
    for tile in all_tiles:
        key = tile["repo_path"]
        if tile["source"] == "E107_CACHE":
            record = cached[key]
            directory = args.cache / "verified-native-jpeg"
            size = record["bytes"]
        else:
            record = new[key]
            directory = args.jpegs
            size = record["response_body_bytes"]
            if record["status"] != "verified":
                raise ValueError(
                    "The scoped transfer contains an unverified native tile"
                )
        path = directory / f"{tile['git_blob_sha1']}.jpg"
        payload = path.read_bytes()
        git_sha = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
        if (
            len(payload) != size
            or size != tile["bytes"]
            or git_sha != tile["git_blob_sha1"]
            or git_sha != record["git_blob_sha1"]
            or hashlib.sha256(payload).hexdigest() != record["payload_sha256"]
        ):
            raise ValueError("A source tile differs from the pinned bytes")
        sealed[key] = path
    return sealed


def render_native(case, files, output):
    width, height = case["native_size_xy"]
    expected = [
        (x, y, min(TILE_SIZE, width - x), min(TILE_SIZE, height - y))
        for y in range(0, height, TILE_SIZE)
        for x in range(0, width, TILE_SIZE)
    ]
    entries = [tuple(tile["native_region_xywh"]) for tile in case["tiles"]]
    if entries != expected:
        raise ValueError("Require a complete exact native grid including clipped edges")
    replay = []
    with Image.new("RGB", (width, height)) as canvas:
        for tile, (x, y, w, h) in zip(case["tiles"], entries, strict=True):
            path = files[tile["repo_path"]]
            with Image.open(path) as source:
                if (
                    source.format != "JPEG"
                    or source.mode != "RGB"
                    or source.size != (w, h)
                    or source.getexif().get(274, 1) != 1
                ):
                    raise ValueError(
                        "A published native tile has changed size, colorspace or orientation"
                    )
                canvas.paste(source, (x, y))
                replay.append(
                    ((x, y, x + w, y + h), hashlib.sha256(source.tobytes()).hexdigest())
                )
        canvas.save(output, compress_level=1)
    with Image.open(output) as native:
        if native.size != (width, height) or native.mode != "RGB" or native.info:
            raise ValueError(
                "Exported canvas is not an unadorned native-sized RGB raster"
            )
        for box, digest in replay:
            with native.crop(box) as part:
                if hashlib.sha256(part.tobytes()).hexdigest() != digest:
                    raise ValueError(
                        "A native tile failed its exact RGB post-export shift or edge check"
                    )
    right, bottom = entries[-1][2:]
    return {
        "verified_native_tiles": len(entries),
        "verified_clipped_native_tiles": sum(
            w != TILE_SIZE or h != TILE_SIZE for _, _, w, h in entries
        ),
        "clipped_right_bottom_corner_size_xy_px": [right, bottom],
        "reproduced_decoded_rgb_pixels": width * height,
    }


def export(args, root):
    scope = checked_json(args.scope, SCOPE_SHA256)
    calibration = checked_json(
        args.cache / "original-tiff-resolution-preflight.json",
        scope["cached_e107_tiff_calibration_sha256"],
    )
    files = input_tiles(args, scope)
    if len(files) != scope["full_level0_objects"]:
        raise ValueError("Unexpected full native file count")
    regions, assets, points, measurements = [], [], [], {}
    for case_id in CASE_IDS:
        row = scope["cases"][case_id]
        tag = calibration["objects"][case_id]
        reference = checked_json(
            args.cache / f"{case_id}.json", row["sha256_annotation"]
        )
        width, height = row["native_size_xy"]
        if (
            row["native_mpp_xy"] != tag["native_mpp_xy"]
            or row["native_size_xy"] != tag["native_size_xy"]
            or [reference["width"], reference["height"]] != [width, height]
            or reference["split"] != "test"
        ):
            raise ValueError(
                "Independently verified native pixel scale or held-case geometry changed"
            )
        path = root / f"{case_id}.png"
        measurements[case_id] = render_native(row, files, path)
        choice = {
            "roi_id": case_id,
            "size_xy_px": [width, height],
            "mpp_xy": row["native_mpp_xy"],
        }
        assets.append(
            choice
            | {
                "rgb_basename": path.name,
                "rgb_sha256": file_digest(path),
                "native_origin_xy": [0, 0],
            }
        )
        regions.append(
            choice
            | {
                "case_id": case_id,
                "pair_id": None,
                "role": "unpaired",
                "reviewed_boxes_xyxy_px": [[0, 0, width, height]],
                "ignored_boxes_xyxy_px": [],
            }
        )
        splits = {0: "mitosis", 1: "hard_negative"}
        points.extend(
            (case_id, p["x"], p["y"], splits[p["cls"]]) for p in reference["truth"]
        )
        measurements[case_id].update(
            {
                "reviewed_mitoses": sum(p["cls"] == 0 for p in reference["truth"]),
                "reviewed_hard_negative_points": sum(
                    p["cls"] == 1 for p in reference["truth"]
                ),
                "native_size_xy": row["native_size_xy"],
                "native_mpp_xy": row["native_mpp_xy"],
            }
        )
    original_model_crops = args.cache / "fixture"
    prior = checked_json(
        original_model_crops / "asset-manifest.json", E107_CROP_MANIFEST_SHA256
    )
    replayed = 0
    for case_id in CASE_IDS:
        with Image.open(root / f"{case_id}.png") as native:
            for record in (r for r in prior["rois"] if r["case_id"] == case_id):
                source_path = original_model_crops / "rgb" / record["rgb_basename"]
                if file_digest(source_path) != record["rgb_sha256"]:
                    raise ValueError("Prior independently verified E107 crop changed")
                x, y = record["native_crop_origin_xy"]
                w, h = record["size_xy_px"]
                with (
                    native.crop((x, y, x + w, y + h)) as crop,
                    Image.open(source_path) as source,
                ):
                    if crop.tobytes() != source.tobytes():
                        raise ValueError(
                            "Published ROI disagrees with a prior E107 crop's exact RGB"
                        )
                replayed += 1
    if replayed != 8:
        raise ValueError("Require all original eight independent cropped RGB checks")
    geometry = {"schema_version": 1, "coordinate_frame": FRAME, "rois": regions}
    geometry_path = root / "geometry.json"
    annotation_path = root / "annotations.csv"
    asset_path = root / "asset-manifest.json"
    write_json(geometry_path, geometry)
    write_json(
        asset_path,
        {"schema_version": 1, "coordinate_frame": ASSET_FRAME, "rois": assets},
    )
    with annotation_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("roi_id", "x_px", "y_px", "label"))
        writer.writerows(points)
    valid_geometry = load_regions(geometry)
    labels = load_points(annotation_path, valid_geometry, annotations=True)
    if (
        len(points) != 120
        or len(labels) != 2
        or sum(map(len, labels.values())) != len(points)
    ):
        raise ValueError("Native geometry and original complete point records disagree")
    write_json(
        root / "verification.json",
        {
            "status": "complete_original_published_roi_replay_inputs",
            "source_scope_sha256": SCOPE_SHA256,
            "source_transfer_sha256": args.transport_sha256,
            "cached_e107_transfer_receipt_sha256": scope[
                "cached_e107_transfer_receipt_sha256"
            ],
            "cached_e107_tiff_calibration_sha256": scope[
                "cached_e107_tiff_calibration_sha256"
            ],
            "asset_manifest_sha256": file_digest(asset_path),
            "geometry_sha256": file_digest(geometry_path),
            "annotations_sha256": file_digest(annotation_path),
            "native_rgb_sha256_by_case": {
                row["roi_id"]: row["rgb_sha256"] for row in assets
            },
            "e107_rgb_contexts_independently_reproduced": replayed,
            "full_native_source_tiles": len(files),
            "reviewed_physical_area_mm2": sum(
                row.area_mm2 for row in valid_geometry.values()
            ),
            "new_native_source_bytes": scope["max_total_new_jpeg_body_bytes"],
            "full_native_source_bytes": scope["full_level0_bytes"],
            "native_geometry_and_point_counts": measurements,
            "model_inference_performed": False,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scope", "transport", "cache", "jpegs", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--transport-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.output.exists() or not args.output.parent.is_dir():
        raise ValueError("Use a new owner-private output under an existing directory")
    with TemporaryDirectory(prefix=".e109-midog-", dir=args.output.parent) as temp:
        directory = Path(temp) / "published-rois"
        directory.mkdir(mode=0o700)
        export(args, directory)
        if args.output.exists():
            raise FileExistsError(args.output)
        os.rename(directory, args.output)


if __name__ == "__main__":
    main()
