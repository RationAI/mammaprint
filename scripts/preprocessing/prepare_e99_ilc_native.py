"""Verify native ST64 registration and export selected E99 context fields."""

from __future__ import annotations

import argparse
import csv
import json
import os
import struct
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw

from preprocessing.slide_statistics import file_digest, write_json


DONOR = "ST64"
NATIVE_RECEIPT_SHA = "dc8a53532e933502fc96a098385bbe296a9df083bc3fbeca24f6c6bf929fc011"
AUX_RECEIPT_SHA = "dfe886bc70dbfc355561b07502cf3a58e3710db9c2e0cf54a018d722426d5d3f"
FOOTPRINT = 256
CONTEXT = 1344
MAX_PER_GROUP = 24
SEMANTIC = {"tumor": 1, "cellular_stroma": 2, "acellular_stroma": 3, "in_situ": 4}
AUTHOR_RGB = (
    (1, 120, 1),
    (0, 0, 0),
    (0, 0, 128),
    (233, 233, 0),
    (255, 153, 128),
    (232, 209, 187),
    (220, 0, 0),
    (110, 36, 0),
    (153, 128, 230),
    (128, 128, 26),
    (204, 255, 204),
    (77, 128, 128),
    (196, 65, 127),
    (64, 229, 246),
    (65, 52, 76),
    (255, 255, 255),
    (255, 0, 255),
)


def checked_json(path, sha):
    if file_digest(path) != sha:
        raise ValueError(f"Pinned input changed: {path.name}")
    return json.loads(path.read_bytes())


def verified_assets(folder, native_receipt, auxiliary_receipt):
    native = checked_json(native_receipt, NATIVE_RECEIPT_SHA)
    auxiliary = checked_json(auxiliary_receipt, AUX_RECEIPT_SHA)
    slide = folder / Path(native["archive_member"]).name
    if slide.stat().st_size != native["uncompressed_member_bytes"]:
        raise ValueError("Local native file differs from the verified acquisition size")
    for row in auxiliary["members"]:
        path = folder / Path(row["member"]).name
        if (
            path.stat().st_size != row["uncompressed_member_bytes"]
            or file_digest(path) != row["sha256"]
        ):
            raise ValueError(f"Original ST64 sidecar differs: {path.name}")
    return slide


def png_geometry(path):
    with path.open("rb") as stream:
        header = stream.read(24)
    if (
        len(header) != 24
        or header[:8] != b"\x89PNG\r\n\x1a\n"
        or header[12:16] != b"IHDR"
    ):
        raise ValueError("Expected the frozen indexed class PNG")
    return struct.unpack(">II", header[16:24])


def opaque_rgb(image):
    if image.getchannel("A").getextrema() == (255, 255):
        return image.convert("RGB")
    background = Image.new("RGBA", image.size, "white")
    background.alpha_composite(image)
    return background.convert("RGB")


def bidirectional_landmarks(native_rgb, target_rgb):
    cv2.setNumThreads(1)
    sift = cv2.SIFT_create(nfeatures=1800, contrastThreshold=0.015)
    matcher = cv2.BFMatcher()

    def features(image):
        return sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), None)

    def matches(source, target):
        return {
            pair[0].queryIdx: pair[0].trainIdx
            for pair in matcher.knnMatch(source, target, k=2)
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
        }

    target_points, target_desc = features(target_rgb)
    support = np.ptp(target_rgb, axis=-1) >= 18
    ys, xs = np.where(support)
    mid = [np.median(xs), np.median(ys)]
    rows = []
    for quarter in range(4):
        for mirror in (False, True):
            aligned = np.rot90(native_rgb, quarter)
            if mirror:
                aligned = aligned[:, ::-1]
            image = cv2.resize(
                aligned, target_rgb.shape[1::-1], interpolation=cv2.INTER_AREA
            )
            points, desc = features(image)
            reverse = matches(target_desc, desc)
            mutual = [
                (i, j)
                for i, j in matches(desc, target_desc).items()
                if reverse.get(j) == i
            ]
            a = np.array([points[i].pt for i, _ in mutual]).reshape(-1, 2)
            b = np.array([target_points[j].pt for _, j in mutual]).reshape(-1, 2)
            residual = np.linalg.norm(a - b, axis=1)
            near = residual <= 2
            quadrants = len({tuple(point) for point in (b[near] >= mid)})
            colored = np.ptp(image, axis=-1) >= 18
            rows.append(
                {
                    "quarter_turns": quarter,
                    "horizontal_mirror_after_rotation": mirror,
                    "mutual_landmarks": len(mutual),
                    "near_landmarks": int(near.sum()),
                    "median_near_residual_px": float(np.median(residual[near]))
                    if near.any()
                    else None,
                    "near_residual_p95_px": float(np.quantile(residual[near], 0.95))
                    if near.any()
                    else None,
                    "near_foreground_quadrants": quadrants,
                    "he_tissue_dice": float(
                        2
                        * np.count_nonzero(support & colored)
                        / (support.sum() + colored.sum())
                    ),
                }
            )
    return rows


def read_spots(folder):
    with (folder / "tissue_positions_list.csv").open(newline="") as handle:
        coords = list(csv.reader(handle))
    with (folder / "tissue_positions_list_annotation.csv").open(newline="") as handle:
        fractions = list(csv.reader(handle))
    if (
        len(coords) != len(fractions)
        or not all(
            len(a) == 6 and len(b) == 23 and a == b[:6]
            for a, b in zip(coords, fractions, strict=True)
        )
        or len({row[0] for row in coords}) != len(coords)
    ):
        raise ValueError(
            "Space Ranger coordinates, classes or unique spot barcodes disagree"
        )
    values = np.array([row[6:] for row in fractions], dtype=float)
    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or not np.allclose(values.sum(axis=1), 1, rtol=0, atol=1e-10)
    ):
        raise ValueError("Invalid author class fractions")
    return coords, values


def box_for_um(center, mpp, side):
    return np.r_[
        np.floor((center * mpp - side / 2) / mpp),
        np.ceil((center * mpp + side / 2) / mpp),
    ].astype(int)


def shortlist(coords, values, mpp, native_size, map_size):
    tumor, stroma = values[:, 0], values[:, 4] + values[:, 5]
    excluded = values[:, [7, 13, 15]].sum(axis=1)
    eligible = (excluded <= 0.10) & np.array([row[1] == "1" for row in coords])
    groups = {
        "spot_mixed": (
            eligible & (tumor >= 0.02) & (tumor <= 0.30) & (stroma >= 0.40),
            abs(tumor - 0.15),
        ),
        "spot_stroma_only": (eligible & (tumor == 0) & (stroma >= 0.65), -stroma),
    }
    records = []
    for group, (allowed, priority) in groups.items():
        centers = []
        for index in sorted(
            np.flatnonzero(allowed), key=lambda i: (priority[i], coords[i][0])
        ):
            y, x = [int(value) for value in coords[index][4:6]]
            center = np.array([x + 0.5, y + 0.5])
            support = box_for_um(center, mpp, CONTEXT)
            label_box = box_for_um(center / 2, mpp * 2, FOOTPRINT)
            if (
                (support[:2] < 0).any()
                or (support[2:] > native_size).any()
                or (label_box[:2] < 0).any()
                or (label_box[2:] > map_size).any()
                or any(
                    np.max(abs((center - present) * mpp)) < FOOTPRINT
                    for present in centers
                )
            ):
                continue
            centers.append(center)
            records.append(
                {
                    "spot_barcode": coords[index][0],
                    "spot_group": group,
                    "center_native_xy": center.tolist(),
                    "label_bbox_map_xyxy": label_box.tolist(),
                }
            )
            if len(centers) == MAX_PER_GROUP:
                break
    order = np.random.default_rng(992064).permutation(len(records))
    return [{"alias": f"F{n + 1:02d}", **records[i]} for n, i in enumerate(order)]


def palette_and_fractions(
    map_path, sampler, temporary, spots, map_size, native_size, scales, candidates
):
    palette = temporary / "palette.rgb"
    reduced = temporary / "hires.index"
    hi_w, hi_h = np.rint(native_size * scales["tissue_hires_scalef"]).astype(int)
    command = [
        str(sampler),
        str(map_path),
        str(palette),
        str(reduced),
        str(hi_w),
        str(hi_h),
    ]
    for row in candidates:
        left, top, right, bottom = row["label_bbox_map_xyxy"]
        command.extend(
            (
                str(temporary / f"{row['alias']}.index"),
                str(left),
                str(top),
                str(right - left),
                str(bottom - top),
            )
        )
    subprocess.run(command, check=True)
    colors = np.fromfile(palette, dtype=np.uint8).reshape(-1, 3)
    lookup = np.full(256, 255, dtype=np.uint8)
    for index, rgb in enumerate(map(tuple, colors.tolist())):
        if rgb in AUTHOR_RGB:
            lookup[index] = AUTHOR_RGB.index(rgb)
    working = lookup[np.fromfile(reduced, dtype=np.uint8).reshape(hi_h, hi_w)]
    coords, published = spots
    radius = round(scales["spot_diameter_fullres"] * scales["tissue_hires_scalef"]) // 2
    checked = 0
    for row, expected in zip(coords, published, strict=True):
        if row[1] != "1":
            continue
        y, x = (round(int(value) * scales["tissue_hires_scalef"]) for value in row[4:6])
        cells = working[y - radius : y + radius, x - radius : x + radius]
        if cells.shape != (2 * radius, 2 * radius) or (cells == 255).any():
            raise ValueError("In-tissue spot is outside the verified known-color map")
        reconstructed = (
            np.bincount(cells.ravel(), minlength=len(AUTHOR_RGB)) / cells.size
        )
        if not np.allclose(reconstructed, expected, rtol=0, atol=1e-10):
            raise ValueError(
                "Original class-map pixel counts do not reproduce the archived in-tissue fractions"
            )
        checked += 1
    return lookup, {
        "map_size_xy": np.asarray(map_size).tolist(),
        "working_hires_size_xy": [int(hi_w), int(hi_h)],
        "author_pixel_rule": "nearest-neighbor floor source index",
        "exact_in_tissue_spot_rows": checked,
    }


def native_frames(slide):
    if slide.properties["openslide.vendor"] != "hamamatsu":
        raise ValueError("Unexpected scanner vendor")
    return np.asarray(slide.dimensions), np.array(
        [float(slide.properties[f"openslide.mpp-{axis}"]) for axis in ("x", "y")]
    )


def native_registration(slide_path, map_size, map_step, scales, target, grid_mpp):
    import openslide

    with openslide.OpenSlide(slide_path) as slide:
        native_size, mpp = native_frames(slide)
        pyramid_matches = any(
            np.array_equal(map_size, level_size) and downsample == map_step
            for level_size, downsample in zip(
                slide.level_dimensions, slide.level_downsamples, strict=True
            )
        )
        if (
            not pyramid_matches
            or not np.array_equal(map_size * map_step, native_size)
            or not (np.isfinite(mpp) & (mpp > 0)).all()
            or not np.array_equal(
                np.rint(native_size * scales["tissue_lowres_scalef"]),
                target.shape[1::-1],
            )
        ):
            raise ValueError(
                "Published class map and Space Ranger scales do not match exact native pyramid geometry"
            )
        level = slide.get_best_level_for_downsample(
            max(native_size) / max(target.shape[:2])
        )
        native_preview = np.asarray(
            opaque_rgb(slide.read_region((0, 0), level, slide.level_dimensions[level]))
        )
        rotations = bidirectional_landmarks(native_preview, target)
        levels = slide.level_dimensions
    identity, others = rotations[0], rotations[1:]
    if not (
        identity["near_landmarks"] >= 20
        and identity["median_near_residual_px"] <= 1
        and identity["near_foreground_quadrants"] >= 3
        and identity["he_tissue_dice"] >= 0.80
        and identity["near_landmarks"] >= max(s["near_landmarks"] for s in others) + 10
    ):
        raise ValueError(
            "The unfitted exact native-to-Space Ranger orientation hypothesis did not pass"
        )
    if max(abs(grid_mpp / mpp - 1)) > 0.075:
        raise ValueError("Visium pitch is incompatible with native physical calibration")
    return native_size, mpp, {
        "status": "verified_native_registration",
        "native_to_sr_pixel_edge_affine": [[1, 0, 0], [0, 1, 0]],
        "open_slide_pyramid_dimensions": levels,
        "native_preview_level": level,
        "sr_lowres_size_xy": list(target.shape[1::-1]),
        "landmarks_and_dice": rotations,
        "landmark_p95_um_coarse_bound": identity["near_residual_p95_px"]
        * float(mpp.max())
        / scales["tissue_lowres_scalef"],
        "grid_estimated_mpp": grid_mpp,
        "label_crops_resampled": False,
    }


def make_candidates(args, slide_path):
    args.output.mkdir(mode=0o700)
    folder = args.assets
    coords, fractions = read_spots(folder)
    scales = json.loads((folder / "scalefactors_json.json").read_bytes())
    map_size = np.asarray(png_geometry(folder / f"{DONOR}.png"))
    target = np.asarray(Image.open(folder / "tissue_lowres_image.png").convert("RGB"))
    by_site = {(int(r[2]), int(r[3])): np.array([int(r[5]), int(r[4])]) for r in coords}
    pitches = [
        np.linalg.norm(by_site[y, x + 2] - point)
        for (y, x), point in by_site.items()
        if (y, x + 2) in by_site
    ]
    pitch_mpp = 100.0 / float(np.median(pitches))
    native_size, mpp, native_proof = native_registration(
        slide_path, map_size, 2, scales, target, pitch_mpp
    )
    candidates = shortlist(coords, fractions, mpp, native_size, map_size)
    if not candidates or {row["spot_group"] for row in candidates} != {
        "spot_mixed",
        "spot_stroma_only",
    }:
        raise ValueError("The pre-score shortlist cannot support both spot strata")
    resize_proof = {}
    rows = []
    with TemporaryDirectory(prefix=".ilc-index-", dir=args.output) as raw:
        scratch = Path(raw)
        lookup, resize_proof = palette_and_fractions(
            folder / f"{DONOR}.png",
            args.sampler.resolve(),
            scratch,
            (coords, fractions),
            map_size,
            native_size,
            scales,
            candidates,
        )
        label_lut = np.zeros(256, dtype=np.uint8)
        label_lut[[0, 4, 5, 10]] = list(SEMANTIC.values())
        for row in candidates:
            alias = row["alias"]
            left, top, right, bottom = row["label_bbox_map_xyxy"]
            source = lookup[
                np.fromfile(scratch / f"{alias}.index", dtype=np.uint8).reshape(
                    bottom - top, right - left
                )
            ]
            if (source == 255).any():
                raise ValueError(
                    "Unsupported palette entries occur in a shortlisted field"
                )
            file = args.output / f"{alias}-classes.png"
            Image.fromarray(label_lut[source]).save(file)
            rows.append(
                {
                    k: row[k]
                    for k in ("alias", "center_native_xy", "label_bbox_map_xyxy")
                }
                | {"label_file": file.name, "label_sha256": file_digest(file)}
            )
    registration = args.output / "registration.json"
    common = {
        "schema_version": 1,
        "donor": DONOR,
        "native_mpp_xy": mpp.tolist(),
        "native_size_xy": native_size.tolist(),
        "annotation_size_xy": map_size.tolist(),
        "map_origin_native_xy": [0, 0],
        "map_step_native_xy": [2, 2],
    }
    write_json(
        registration,
        common
        | native_proof
        | {
            "spot_reconstruction": resize_proof,
            "source_ndpi_acquisition_receipt_sha256": NATIVE_RECEIPT_SHA,
            "source_sidecars_receipt_sha256": AUX_RECEIPT_SHA,
            "source_ndpi_digest_repeated": False,
        },
    )
    write_json(
        args.output / "candidate.json",
        common
        | {
            "annotation_kind": "pathologist_led_ML_propagated",
            "label_codes": SEMANTIC,
            "registration_receipt": {
                "basename": registration.name,
                "sha256": file_digest(registration),
            },
            "candidates": rows,
        },
    )
    write_json(
        args.output / "private-spot-key.json",
        {
            "candidates": candidates,
            "counts_by_small_spot_stratum": dict(
                Counter(row["spot_group"] for row in candidates)
            ),
        },
    )
    print(
        f"Verified registration and wrote {len(rows)} exact map candidates.", flush=True
    )


def prepare_contexts(args, slide_path, *, donor=DONOR, blind_packet=True):
    import openslide

    selection = checked_json(args.selection, args.selection_sha256)
    candidates = checked_json(args.candidates, selection["annotation_manifest_sha256"])
    if (
        selection["donor"] != donor
        or candidates["donor"] != donor
        or not selection["geometry_only"]
        or not 1 <= len(selection["selected"]) <= 12
        or candidates["registration_receipt"]["sha256"]
        != selection["registration_receipt_sha256"]
    ):
        raise ValueError(
            "Expected a geometry-only E99 selection pinned to this donor and registration"
        )
    aliases = {row["alias"]: row for row in candidates["candidates"]}
    selected = selection["selected"]
    if len({row["alias"] for row in selected}) != len(selected):
        raise ValueError("Selected fields contain duplicate native aliases")
    args.output.mkdir(mode=0o700)
    blind = args.output / "blind"
    if blind_packet:
        blind.mkdir(mode=0o700)
    order = np.random.default_rng(994216).permutation(len(selected))
    keys, fields = {}, []
    with openslide.OpenSlide(slide_path) as slide:
        native_size, mpp = native_frames(slide)
        if (
            native_size.tolist() != selection["native_size_xy"]
            or mpp.tolist() != selection["native_mpp_xy"]
        ):
            raise ValueError("Native geometry changed after candidate registration")
        for i, spec in enumerate(selected):
            alias = spec["alias"]
            center = np.asarray(spec["center_native_xy"])
            bounds = box_for_um(center, mpp, CONTEXT)
            if (
                aliases[alias]["center_native_xy"] != spec["center_native_xy"]
                or bounds.tolist() != spec["native_context_bounds_xyxy"]
                or (bounds[:2] < 0).any()
                or (bounds[2:] > native_size).any()
            ):
                raise ValueError("Native context differs from the frozen selection")
            origin, stop = bounds.reshape(2, 2)
            width, height = (int(v) for v in stop - origin)
            with slide.read_region(
                tuple(int(v) for v in origin), 0, (width, height)
            ) as rgba:
                if rgba.getchannel("A").getextrema() != (255, 255):
                    raise ValueError(
                        "Requested native context contains missing or out-of-bounds pixels"
                    )
                image = rgba.convert("RGB")
            path = args.output / f"{alias}.png"
            image.save(path, compress_level=1)
            if blind_packet:
                blind_id = f"R{int(order[i]) + 1:02d}"
                thumb = image.resize((640, 640), Image.Resampling.LANCZOS)
                panel = Image.new("RGB", (640, 680), "white")
                panel.paste(thumb, (0, 0))
                d = ImageDraw.Draw(panel)
                d.text((16, 651), blind_id, fill="black")
                length = round(200 * 640 / (width * mpp[0]))
                d.line((500, 662, 500 + length, 662), width=3, fill="black")
                d.text((500, 642), "200 μm", fill="black")
                panel.save(blind / f"{blind_id}.png")
                keys[blind_id] = alias
            image.close()
            fields.append(
                {
                    "alias": alias,
                    "center_native_xy": center.tolist(),
                    "native_context_bounds_xyxy": bounds.tolist(),
                    "native_context_png": path.name,
                    "native_context_sha256": file_digest(path),
                }
            )
            print(
                f"Exported {i + 1}/{len(selected)} native source contexts.", flush=True
            )
    write_json(
        args.output / "manifest.json",
        {
            "schema_version": 1,
            "donor": donor,
            "registration_receipt_sha256": selection["registration_receipt_sha256"],
            "fields": fields,
        },
    )
    if blind_packet:
        write_json(args.output / "private-blind-key.json", keys)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    candidates = modes.add_parser("candidates")
    candidates.add_argument("--sampler", type=Path, required=True)
    contexts = modes.add_parser("contexts")
    contexts.add_argument("--selection", type=Path, required=True)
    contexts.add_argument("--selection-sha256", required=True)
    contexts.add_argument("--candidates", type=Path, required=True)
    for mode in (candidates, contexts):
        for flag in ("assets", "native-receipt", "auxiliary-receipt", "output"):
            mode.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    slide = verified_assets(args.assets, args.native_receipt, args.auxiliary_receipt)
    final = args.output
    if final.exists() or not final.parent.is_dir():
        raise ValueError("Use a new private output under an existing parent directory")
    with TemporaryDirectory(prefix=".e99-ilc-", dir=final.parent) as temp:
        args.output = Path(temp) / "result"
        if args.mode == "candidates":
            make_candidates(args, slide)
        else:
            prepare_contexts(args, slide)
        if final.exists():
            raise FileExistsError(final)
        os.rename(args.output, final)


if __name__ == "__main__":
    main()
