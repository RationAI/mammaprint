"""Assemble the E107 local MIDOG++ fixture from exact verified JPEG tiles."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.audit_e107_mitosis_points import (
    FRAME,
    RADIUS_UM,
    load_points,
    load_regions,
)
from scripts.preprocessing.prepare_e99_ilc_native import checked_json


SCOPE_SHA256 = "919f0df50f59df685b95b8a32e8741b9dcbf002314270fe0392d537c4ce9fc28"
CONTEXT = 640
CORE = (64, 64, 576, 576)
CASE_IDS = ("006", "100")


def build_rgb(tiles, row, admitted, directory):
    x0, y0 = row["native_crop_origin_xy"]
    covered = np.zeros((CONTEXT, CONTEXT), dtype=np.uint8)
    replay = []
    with Image.new("RGB", (CONTEXT, CONTEXT)) as image:
        for tile in row["candidate_native_jpeg_tiles"]:
            record = tiles[tile["repo_path"]]
            if (
                tile["bytes"] != record["bytes"]
                or tile["git_blob_sha1"] != record["git_blob_sha1"]
            ):
                raise ValueError(
                    "Transport receipt differs from an immutable source tile"
                )
            tx, ty, width, height = tile["load_reg_xywh"]
            path = directory / f"{tile['git_blob_sha1']}.jpg"
            payload = path.read_bytes()
            blob = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
            if (
                len(payload) != tile["bytes"]
                or blob != tile["git_blob_sha1"]
                or file_digest(path) != record["payload_sha256"]
            ):
                raise ValueError("Local source tile bytes changed")
            left, top = max(x0, tx), max(y0, ty)
            right, bottom = (
                min(x0 + CONTEXT, tx + width),
                min(y0 + CONTEXT, ty + height),
            )
            if left >= right or top >= bottom:
                raise ValueError(
                    "Source tile does not intersect its locked native crop"
                )
            with Image.open(path) as source:
                if (
                    source.format != "JPEG"
                    or source.mode != "RGB"
                    or source.size != (width, height)
                ):
                    raise ValueError("Native-scale tile metadata differs from its JPEG")
                with source.crop(
                    (left - tx, top - ty, right - tx, bottom - ty)
                ) as part:
                    box = (left - x0, top - y0, right - x0, bottom - y0)
                    image.paste(part, box[:2])
                    replay.append((box, part.tobytes()))
            covered[top - y0 : bottom - y0, left - x0 : right - x0] += 1
        if not np.all(covered == 1) or len(replay) != 4:
            raise ValueError("Four exact source tiles must cover each crop once")
        image.save(admitted)
    with Image.open(admitted) as rgb:
        if any(rgb.crop(box).tobytes() != expected for box, expected in replay):
            raise ValueError("RGB mosaic changed a decoded source pixel")


def local_labels(case, roi):
    x0, y0 = roi["native_crop_origin_xy"]
    selected, guarded = [], []
    rx, ry = (RADIUS_UM / mpp for mpp in roi["mpp_xy"])
    left, top, right, bottom = CORE
    for point in case["truth"]:
        x, y = point["x"] - x0, point["y"] - y0
        inside = left <= x < right and top <= y < bottom
        if inside:
            selected.append(
                (roi["roi_id"], x, y, {0: "mitosis", 1: "hard_negative"}[point["cls"]])
            )
        if (
            left - rx <= x < right + rx
            and top - ry <= y < bottom + ry
            and not (left + rx <= x < right - rx and top + ry <= y < bottom - ry)
        ):
            guarded.append(point)
    if guarded:
        raise ValueError("A source point sits within the 7.5 µm core-edge guard")
    if (
        sum(p[3] == "mitosis" for p in selected),
        sum(p[3] == "hard_negative" for p in selected),
    ) != (roi["expert_mitosis_count"], roi["expert_hard_negative_count"]):
        raise ValueError(
            "Point localization or locked reference count changed after crop"
        )
    return selected


def export(args, out):
    scope = checked_json(args.scope, SCOPE_SHA256)
    transport = checked_json(args.transport, args.transport_sha256)
    records = {row["repo_path"]: row for row in transport["verified_objects"]}
    if (
        transport["state"] != "verified"
        or transport["scope_sha256"] != SCOPE_SHA256
        or len(records) != scope["scope_jpeg_objects"]
        or transport["response_bytes_read"] != scope["scope_max_jpeg_body_bytes"]
        or sum(row["bytes"] for row in records.values())
        != scope["scope_max_jpeg_body_bytes"]
        or set(scope["cases"]) != set(CASE_IDS)
    ):
        raise ValueError("Require the complete authorized native JPEG transfer")
    rgb_dir = out / "rgb"
    rgb_dir.mkdir(mode=0o700)
    blind = out / "blind"
    blind.mkdir(mode=0o700)
    geometry, annotations, assets = [], [], []
    for case_id in CASE_IDS:
        row = scope["cases"][case_id]
        case = checked_json(args.source / f"{case_id}.json", row["reference_sha256"])
        for pair in row["pairs"]:
            for record in pair:
                roi = {
                    k: record[k]
                    for k in (
                        "roi_id",
                        "case_id",
                        "pair_id",
                        "role",
                        "size_xy_px",
                        "reviewed_boxes_xyxy_px",
                        "ignored_boxes_xyxy_px",
                    )
                }
                roi["mpp_xy"] = row["native_mpp_xy"]
                roi["native_crop_origin_xy"] = record["native_crop_origin_xy"]
                if roi["size_xy_px"] != [CONTEXT, CONTEXT] or roi[
                    "reviewed_boxes_xyxy_px"
                ] != [list(CORE)]:
                    raise ValueError("Unexpected scoring geometry")
                annotations.extend(local_labels(case, record | roi))
                path = rgb_dir / f"{roi['roi_id']}.png"
                build_rgb(records, record, path, args.jpeg_dir)
                geometry.append(roi)
                assets.append(
                    roi | {"rgb_basename": path.name, "rgb_sha256": file_digest(path)}
                )
    manifest = {"schema_version": 1, "coordinate_frame": FRAME, "rois": geometry}
    geometry_file = out / "geometry.json"
    labels_file = out / "annotations.csv"
    write_json(geometry_file, manifest)
    with labels_file.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("roi_id", "x_px", "y_px", "label"))
        writer.writerows(annotations)
    regions = load_regions(manifest)
    if len(load_points(labels_file, regions, annotations=True)) != 8:
        raise ValueError(
            "All eight approved regions require valid explicit reference rows"
        )
    rng = np.random.default_rng(int(SCOPE_SHA256[:16], 16))
    aliases = {}
    for number, index in enumerate(rng.permutation(len(assets)), start=1):
        asset = assets[index]
        alias = f"R{number:02d}"
        aliases[alias] = asset["roi_id"]
        with (
            Image.open(rgb_dir / asset["rgb_basename"]) as image,
            Image.new("RGB", (512, 556), "white") as panel,
        ):
            with image.crop(CORE) as core:
                panel.paste(core)
            draw = ImageDraw.Draw(panel)
            draw.text((10, 527), alias, fill="black")
            start = 498 - round(50 / asset["mpp_xy"][0])
            draw.text((start, 520), "50 µm", fill="black")
            draw.line((start, 542, 498, 542), fill="black", width=3)
            panel.save(blind / f"{alias}.png")
    write_json(out / "private-alias-key.json", aliases)
    asset_path = out / "asset-manifest.json"
    write_json(
        asset_path,
        {
            "schema_version": 1,
            "coordinate_frame": FRAME,
            "rois": assets,
            "geometry_sha256": file_digest(geometry_file),
            "annotations_sha256": file_digest(labels_file),
        },
    )
    write_json(
        out / "fixture-verification.json",
        {
            "scope_sha256": SCOPE_SHA256,
            "transport_sha256": args.transport_sha256,
            "geometry_sha256": file_digest(geometry_file),
            "annotations_sha256": file_digest(labels_file),
            "model_input_asset_manifest_sha256": file_digest(asset_path),
            "private_alias_key_sha256": file_digest(out / "private-alias-key.json"),
            "private_blind_display_sha256": {
                path.name: file_digest(path) for path in sorted(blind.iterdir())
            },
            "source_jpegs_verified": len(records),
            "source_jpeg_bytes": transport["response_bytes_read"],
            "native_rgb_contexts_self_checked": len(assets),
            "reference_centroids_in_cores": len(annotations),
            "reference_mitoses_in_cores": sum(p[3] == "mitosis" for p in annotations),
            "reference_hard_negatives_in_cores": sum(
                p[3] == "hard_negative" for p in annotations
            ),
            "selected_cases": len(CASE_IDS),
            "reviewed_physical_area_mm2": sum(row.area_mm2 for row in regions.values()),
            "no_resize_or_rotation": True,
            "model_inference_performed": False,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "scope", "transport", "jpeg-dir", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--transport-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.output.exists() or not args.output.parent.is_dir():
        raise ValueError("Use a new owner-private output under an existing directory")
    with TemporaryDirectory(prefix=".e107-midog-", dir=args.output.parent) as temp:
        out = Path(temp) / "fixture"
        out.mkdir(mode=0o700)
        export(args, out)
        if args.output.exists():
            raise FileExistsError(args.output)
        os.rename(out, args.output)


if __name__ == "__main__":
    main()
