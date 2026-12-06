"""Plan bounded Lyon M2 contexts and assemble exact native TIFF RGB fragments."""

import argparse
import csv
import gzip
import hashlib
import json
import secrets
import shutil
import struct
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull


if __package__:
    from scripts.ml.audit_e343_lyon_m2_registration import sha, write_json
else:
    from audit_e343_lyon_m2_registration import sha, write_json


CONTEXT_IDS = ("interface", "tumor_control", "fibrous_control")
SPOT_IDS = ("adjacent_tumor", "adjacent_fibrous", "tumor_control", "fibrous_control")


def spot_positions(selection, geo_positions, affine):
    plan = json.loads(selection.read_text())
    spots = plan["exact_near_interface_spots"] + plan["separated_named_controls"]
    with gzip.open(geo_positions, "rt", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    geo = {row[0]: tuple(map(int, row[1:])) for row in rows}
    if (
        len(geo) != len(rows)
        or len(geo) != 4992
        or len({s["barcode"] for s in spots}) != 4
    ):
        raise ValueError("Frozen endpoint positions or original lattice changed")
    labels = [spot["exact_author_name"].casefold() for spot in spots]
    if (
        labels[0] != "tumor cells"
        or labels[2] != "tumor cells"
        or any("fibrous" not in label for label in (labels[1], labels[3]))
    ):
        raise ValueError("Unexpected order of locked tumor/fibrous spot labels")
    native = []
    geo_xy = []
    matrix = np.array(affine["matrix"])
    offset = np.array(affine["offset_xy"])
    if not np.array_equal(matrix, -np.eye(2)):
        raise ValueError("Unexpected E346 verified orientation")
    for spot in spots:
        tissue, _, _, row_px, col_px = geo[spot["barcode"]]
        if tissue != 1:
            raise ValueError(
                "Sealed spot no longer links to an original tissue position"
            )
        xy = np.array([col_px, row_px])
        geo_xy.append(xy)
        native.append(matrix @ xy + offset + 0.5)
    return np.array(native), np.array(geo_xy)


def raw_tile_layout(checked_arrays):
    values = checked_arrays.read_bytes()
    if len(values) != 1174:
        raise ValueError("Exact TIFF offset/count vector length changed")
    return struct.unpack_from("<144I", values, 22), struct.unpack_from(
        "<144I", values, 598
    )


def context_fragments(bounds, source, tile_offsets, tile_counts):
    """For one RGB box, describe enclosing complete rows in source tiles."""
    x0, y0, x1, y1 = bounds
    side = source["native_tile_side"]
    stride = source["native_bytes_per_stored_row"]
    for ty in range(y0 // side, (y1 - 1) // side + 1):
        for tx in range(x0 // side, (x1 - 1) // side + 1):
            tile = ty * source["native_tile_columns"] + tx
            src_left = tx * side
            src_top = max(ty * side, y0)
            src_bottom = min((ty + 1) * side, y1)
            start = tile_offsets[tile] + (src_top - ty * side) * stride
            stop = start + (src_bottom - src_top) * stride
            if (
                start < tile_offsets[tile]
                or stop > tile_offsets[tile] + tile_counts[tile]
                or stop > source["native_last_payload_byte_inclusive"] + 1
            ):
                raise ValueError("Fragment escapes exact assigned RGB storage")
            yield {
                "tile": tile,
                "start": start,
                "stop": stop,
                "source_tile_left": src_left,
                "y0": src_top,
                "y1": src_bottom,
                "x0": max(x0, src_left),
                "x1": min(x1, src_left + side),
            }


def merge_fragments(fragments):
    merged = []
    for lo, hi in sorted((p["start"], p["stop"]) for p in fragments):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return [
        {
            "file": f"m2-r{i:02d}.rgb",
            "start": lo,
            "end_inclusive": hi - 1,
            "bytes": hi - lo,
        }
        for i, (lo, hi) in enumerate(merged, 1)
    ]


def plan(args):
    lock = json.loads(args.lock.read_text())
    checked = {
        "e341_exact_private_selection_sha256": args.selection,
        "e336_m2_geo_positions_sha256": args.positions,
        "e346_private_preview_landmarks_sha256": args.landmarks,
        "e346_confirmed_tiff_affine_sha256": args.affine,
        "e341_stored_tiff_arrays_sha256": args.arrays,
        "e343_exact_tiff_tile_structure_sha256": args.protocol,
    }
    if any(sha(p) != lock["inputs"][key] for key, p in checked.items()):
        raise ValueError("A frozen geometry dependency changed")
    marks = json.loads(args.landmarks.read_text())
    final = json.loads(args.affine.read_text())
    structure = json.loads(args.tiff_structure.read_text())
    source = json.loads(args.protocol.read_text())["source"]
    if (
        marks["phase"] != "planned_scout"
        or not marks["analysis_center_hull_qualified"]
        or not final["native_axis_and_origin_verified"]
        or final["physical_scanner_calibration_verified"]
    ):
        raise ValueError(
            "Expected the verified E346 native registration without an exact scanner MPP"
        )
    affine = final["native_xy_from_geo_fullres_col_row"]
    spots, geo_fullres = spot_positions(args.selection, args.positions, affine)
    centers = np.vstack(((spots[0] + spots[1]) / 2, spots[2], spots[3]))
    geo_centers = np.vstack(
        ((geo_fullres[0] + geo_fullres[1]) / 2, geo_fullres[2], geo_fullres[3])
    )
    scale = source["geo_hires_scalef"]
    if not np.allclose(
        geo_centers * scale,
        marks["exact_analysis_center_preview_xy"],
        rtol=0,
        atol=1e-10,
    ):
        raise ValueError("Sealed E341 analyzed centers disagree with E346")
    landmarks = np.array([r["xy"] for r in marks["landmarks"].values()])
    landmarks = (
        landmarks @ np.array(affine["matrix"]).T / scale + affine["offset_xy"] + 0.5
    )
    hull = ConvexHull(landmarks)
    guard = max(final["residuals_preview_equivalent_px"].values()) / scale
    policy = lock["geometry"]
    pitch = policy["visium_v1_nominal_pitch_um"]
    edge_lengths = [
        r["median_native_pixel_distance"]
        for r in structure["coordinate_only_native_scale_estimate"]
    ]
    median_mpp = float(pitch / np.median(edge_lengths))
    ctx_half_um = policy["native_context_side_nominal_um"] / 2
    hypotheses = [
        {"id": name, "multiplier": fact, "mpp_nominal": median_mpp * fact}
        for name, fact in zip(
            ("minus2", "base", "plus2"), policy["mpp_multipliers"], strict=True
        )
    ]
    native_shape = np.array(source["native_shape_xy"])
    offsets, counts = raw_tile_layout(args.arrays)
    contexts = {}
    all_parts = []
    for name, center in zip(CONTEXT_IDS, centers, strict=True):
        variants = []
        for hypothesis in hypotheses:
            mpp = hypothesis["mpp_nominal"]
            half = ctx_half_um / mpp
            low, high = center - half, center + half
            a, b = np.floor(low).astype(int), np.ceil(high).astype(int)
            corners = np.array(list(product(*zip(a, b, strict=True))))
            margin = float(
                np.min(-(corners @ hull.equations[:, :2].T + hull.equations[:, 2]))
            )
            variants.append(
                {
                    "hypothesis_id": hypothesis["id"],
                    "mpp_nominal": mpp,
                    "continuous_bounds_xyxy": np.r_[low, high].tolist(),
                    "outward_bounds_xyxy": np.r_[a, b].tolist(),
                    "shape_xy": (b - a).tolist(),
                    "minimum_hull_signed_native_px": margin,
                    "within_tiff": bool(np.all(a >= 0) and np.all(b <= native_shape)),
                }
            )
        large = variants[0]["outward_bounds_xyxy"]
        if not all(v["within_tiff"] for v in variants):
            raise ValueError(
                f"A complete frozen context is outside the native plane: {name}"
            )
        parts = list(context_fragments(large, source, offsets, counts))
        contexts[name] = {
            "center_tiff_edge_xy": center.tolist(),
            "maximum_bounds_xyxy": large,
            "variants": variants,
            "fragments": parts,
        }
        all_parts.extend(parts)
    support = {}
    for name, parent, spot in zip(
        SPOT_IDS,
        ("interface", "interface", "tumor_control", "fibrous_control"),
        spots,
        strict=True,
    ):
        margin = float(np.min(-(spot @ hull.equations[:, :2].T + hull.equations[:, 2])))
        dx_max = float(np.max(np.abs(spot - contexts[parent]["center_tiff_edge_xy"])))
        radius_um = policy["visium_v1_nominal_spot_diameter_um"] / 2
        variants = [
            {
                "hypothesis_id": h["id"],
                "radius_native_px": radius_um / h["mpp_nominal"],
                "disk_margin_with_guard_native_px": margin
                - radius_um / h["mpp_nominal"]
                - guard,
                "core_margin_nominal_um": 217.5 / 2
                - dx_max * h["mpp_nominal"]
                - radius_um,
            }
            for h in hypotheses
        ]
        optional = policy["optional_spot_diameter_native_px"] / 2
        support[name] = {
            "context_id": parent,
            "center_tiff_edge_xy": spot.tolist(),
            "disk_center_hull_margin_native_px": margin,
            "variants": variants,
            "author_pixel_disk_margin_with_guard_native_px": margin - optional - guard,
            "author_pixel_disk_min_core_margin_nominal_um": 217.5 / 2
            - (dx_max + optional) * max(h["mpp_nominal"] for h in hypotheses),
        }
    safe = all(
        point[v] >= 0
        for spot in support.values()
        for point in spot["variants"]
        for v in ("disk_margin_with_guard_native_px", "core_margin_nominal_um")
    )
    optional_safe = all(
        spot[v] >= 0
        for spot in support.values()
        for v in (
            "author_pixel_disk_margin_with_guard_native_px",
            "author_pixel_disk_min_core_margin_nominal_um",
        )
    )
    merged = merge_fragments(all_parts) if safe else []
    output = {
        "experiment": "E347",
        "lock_sha256": sha(args.lock),
        "source": source,
        "native_reads_qualified": safe,
        "optional_author_px_disk_qualified": optional_safe,
        "native_fit_residual_guard_px": guard,
        "mpp_hypotheses": hypotheses,
        "contexts": contexts,
        "spots": support,
        "ranges": merged,
        "native_range_count": len(merged),
        "native_bytes": sum(r["bytes"] for r in merged),
        "unmerged_bytes": sum(r["stop"] - r["start"] for r in all_parts),
        "native_bytes_read": 0,
    }
    write_json(args.output, output)


def streamed_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_ranges(plan, receipt, raw_dir):
    records = {r["file"]: r for r in receipt["ranges"]}
    expected = {r["file"]: r for r in plan["ranges"]}
    if len(records) != len(receipt["ranges"]) or set(records) != set(expected):
        raise ValueError("Transport receipt must cover just the admitted byte ranges")
    archive_len = plan["source"]["native_bytes"]
    previous_end = -1
    result = []
    for row in plan["ranges"]:
        name, start, end = row["file"], row["start"], row["end_inclusive"]
        if (
            Path(name).name != name
            or start <= previous_end
            or end - start + 1 != row["bytes"]
        ):
            raise ValueError("Invalid, unsorted or overlapping plan range")
        rec = records[name]
        path = raw_dir / name
        content_range = f"bytes {start}-{end}/{archive_len}"
        if (
            rec["status"] != 206
            or rec["content_range"] != content_range
            or any(rec[key] != row[key] for key in ("start", "end_inclusive", "bytes"))
            or path.stat().st_size != row["bytes"]
            or streamed_sha(path) != rec["sha256"]
        ):
            raise ValueError(f"Native byte receipt failed for {name}")
        result.append((start, end + 1, path))
        previous_end = end
    return result


def assemble_rgb(context, ranges, source):
    """Place uniquely covered native RGB pixels from the verified tile-row bytes."""
    x0, y0, x1, y1 = context["maximum_bounds_xyxy"]
    shape = (y1 - y0, x1 - x0)
    view = np.empty((*shape, 3), dtype=np.uint8)
    occupied = np.zeros(shape, dtype=bool)
    side, stride = source["native_tile_side"], source["native_bytes_per_stored_row"]
    for part in context["fragments"]:
        start, stop = part["start"], part["stop"]
        matches = [(lo, path) for lo, hi, path in ranges if lo <= start < stop <= hi]
        if len(matches) != 1:
            raise ValueError(
                "Native context fragment missing from the exact merged ranges"
            )
        base, path = matches[0]
        with path.open("rb") as stream:
            stream.seek(start - base)
            raw = stream.read(stop - start)
        top, bottom, left, right = (part[key] for key in ("y0", "y1", "x0", "x1"))
        if len(raw) != (bottom - top) * stride or stride != side * 3:
            raise ValueError("Raw exact stored-row layout changed")
        image = np.frombuffer(raw, dtype=np.uint8).reshape(bottom - top, side, 3)
        tile_left = part["source_tile_left"]
        dst = np.s_[top - y0 : bottom - y0, left - x0 : right - x0]
        if np.any(occupied[dst]):
            raise ValueError("Unexpected overlapping placement of context RGB pixels")
        view[dst] = image[:, left - tile_left : right - tile_left]
        occupied[dst] = True
    if not np.all(occupied):
        raise ValueError("Output rectangle would contain uncovered RGB pixels")
    return view


def assemble(args, *, experiment="E347"):
    if sha(args.plan) != args.plan_sha:
        raise ValueError("E347 exact geometry seal changed")
    geometry = json.loads(args.plan.read_text())
    if (
        geometry["experiment"] != experiment
        or not geometry["native_reads_qualified"]
        or list(geometry["contexts"]) != list(CONTEXT_IDS)
    ):
        raise ValueError("E347 geometry did not qualify the exact context set")
    receipt = json.loads(args.receipt.read_text())
    ranges = checked_ranges(geometry, receipt, args.receipt.parent)
    args.output_dir.mkdir(mode=0o700)
    analysis_dir, blind_dir = args.output_dir / "analysis", args.output_dir / "blind"
    for directory in (analysis_dir, blind_dir):
        directory.mkdir(mode=0o700)
    opaque = []
    mapping = {}
    analysis = {}
    for name, context in geometry["contexts"].items():
        pixels = assemble_rgb(context, ranges, geometry["source"])
        png = analysis_dir / f"{name}.png"
        Image.fromarray(pixels).save(png, compress_level=3)
        png.chmod(0o600)
        with Image.open(png, formats=["PNG"]) as decoded:
            if decoded.mode != "RGB" or not np.array_equal(np.asarray(decoded), pixels):
                raise ValueError("Lossless RGB PNG decode verification failed")
        digest = streamed_sha(png)
        height, width = pixels.shape[:2]
        analysis[name] = {
            "native_context_png": png.name,
            "native_context_sha256": digest,
            "maximum_bounds_xyxy": context["maximum_bounds_xyxy"],
            "rgb_dimensions_xy": [width, height],
            "native_tile_row_registration_verified": True,
        }
        alias = f"F{secrets.token_hex(5)}"
        blind = blind_dir / f"{alias}.png"
        shutil.copyfile(png, blind)
        blind.chmod(0o600)
        mapping[alias] = name
        opaque.append(
            {
                "alias": alias,
                "file": blind.name,
                "png_sha256": digest,
                "rgb_dimensions_xy": [width, height],
            }
        )
    secrets.SystemRandom().shuffle(opaque)
    write_json(blind_dir / "fields.json", {"fields": opaque})
    write_json(analysis_dir / "blind-map.private.json", {"aliases": mapping})
    write_json(
        analysis_dir / "crop-manifest.private.json",
        {
            "experiment": experiment,
            "geometry_sha256": args.plan_sha,
            "transport_receipt_sha256": sha(args.receipt),
            "contexts": analysis,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommand = parser.add_subparsers(dest="command", required=True)
    planner = subcommand.add_parser("plan")
    for name in (
        "lock",
        "selection",
        "positions",
        "landmarks",
        "affine",
        "arrays",
        "protocol",
        "tiff-structure",
        "output",
    ):
        planner.add_argument(f"--{name}", type=Path, required=True)
    assembler = subcommand.add_parser("assemble")
    assembler.add_argument("--plan-sha", required=True)
    for name in ("plan", "receipt", "output-dir"):
        assembler.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    actions = {"plan": plan, "assemble": assemble}
    actions[args.command](args)


if __name__ == "__main__":
    main()
