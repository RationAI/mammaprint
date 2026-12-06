"""Verify the sealed Serra ZIP ranges and run the frozen E100 label geometry."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from preprocessing.slide_statistics import file_digest, write_json
from scripts.preprocessing.prepare_e99_ilc_native import (
    AUTHOR_RGB,
    png_geometry,
    read_spots,
)
from scripts.preprocessing.screen_e100_ilc_donor import predicted_map_step
from scripts.preprocessing.screen_e100_ilc_donor import run as screen_geometry


NOMINATION = "af956ede08f24888cb5ca00cbbe2080a4ade28b3265da0f1c72825b2a123e10a"
NOMINATION_PATH = (
    Path(__file__).resolve().parents[2]
    / "outputs/mask-error-driven-loop-20261205/e321-serra-held-nomination.json"
)
ANNOTATION_SIZE = 544222
ANNOTATION_SHA256 = "b3a7116a7ebe69fb494e5887cfe38428befc42129232e8f4e84756539316a5a4"
ANNOTATION_CRC32 = 0x98106266
RESERVE_DONOR = "ST65"
RESERVE_NOMINATION = "949533f315b0c11cff2628564d8951fcc2b099cea986409723cb9388b950d20f"
RESERVE_PATH = NOMINATION_PATH.with_name("e326-serra-st65-reserve-lock.json")
E323_RESULT_PATH = NOMINATION_PATH.with_name("e323-serra-st46-registration-check.json")
SAMPLER_SHA256 = "698604ebf41c0957d68c8d6b745ed5e37f495de14c8952670cb9d31e3d10ccee"
ARCHIVES = {
    "map": (326608787, 326598213, 10552, 90),
    "space": (533284603, 533163175, 121406, 879),
}
INDEX_SHA256 = {
    "map": {
        "eocd_sha256": "faa5207b24f4e6cc09da6904223912fd74c0f5d234c4361d04adc742b31c9ec5",
        "directory_sha256": "1e22988b3d10d706560aae9e2692e2ae6373566755242d702e40827aded5359c",
    },
    "space": {
        "eocd_sha256": "9becc0d3bfca60fb4313c295a7629dbda4aa07e03d93760a038e33095a82c0df",
        "directory_sha256": "8529af7bc4dad13bc3400f59c88480fa42c38ef36a85e1bb09aeceda90b1b2fe",
    },
}
AUXILIARY = ("map", "positions", "scale")
EOCD = struct.Struct("<4s4H2IH")
CENTRAL = struct.Struct("<4s6H3I5H2I")
LOCAL = struct.Struct("<4s5H3I2H")
DESCRIPTOR = struct.Struct("<4s3I")
FRACTION_MISMATCH = (
    "Original class-map pixel counts do not reproduce the archived in-tissue fractions"
)
CLASSES = (
    "tumor", "necrosis", "fat_tissue", "high_tils_stroma", "cellular_stroma",
    "acellular_stroma", "vessels", "artefact", "canal_galactophore", "nodule_lymphoid",
    "in_situ", "nerve", "lymphocyte", "hole", "microcalcification", "out",
    "apocrine_metaplasia",
)


def exact_bytes(path, expected):
    with path.open("rb") as handle:
        data = handle.read(expected + 1)
    if len(data) != expected:
        raise ValueError(f"{path.name} must contain exactly {expected} bytes")
    return data


def digest(data):
    return hashlib.sha256(data).hexdigest()


def locked_nomination():
    data = NOMINATION_PATH.read_bytes()
    if digest(data) != NOMINATION:
        raise ValueError("E321 nomination receipt checksum changed")
    return json.loads(data)


def locked_members():
    selected = locked_nomination()["selected"]
    if selected["sample"]["donor"] != "ST46":
        raise ValueError("E323 only accepts the E321 ST46 nomination")
    return {key: selected["ranges"][key] for key in AUXILIARY}


def locked_reserve():
    data = RESERVE_PATH.read_bytes()
    if digest(data) != RESERVE_NOMINATION:
        raise ValueError("E326 reserve seal checksum changed")
    reserve = json.loads(data)
    eligible = [row for row in locked_nomination()["scout_by_map_native_bytes"]
                if row["passes_frozen_gate"]]
    prior = E323_RESULT_PATH.read_bytes()
    if (
        reserve["donor"] != RESERVE_DONOR
        or reserve["e321_nomination_sha256"] != NOMINATION
        or reserve["eligible_rank_in_e321"] != 2
        or eligible[0]["donor"] != "ST46"
        or reserve["selected"] != eligible[1]
        or reserve["e323_failure_sha256"] != digest(prior)
        or json.loads(prior)["summary"]["result"]["status"]
        != "strict_e100_reconstruction_failed"
    ):
        raise ValueError("E326 requires the exact next eligible E321 donor after the E323 stop")
    return reserve


def verified_directory(eocd_path, directory_path, archive, members):
    total, start, size, entries = ARCHIVES[archive]
    end = exact_bytes(eocd_path, EOCD.size)
    if (
        EOCD.unpack(end) != (b"PK\x05\x06", 0, 0, entries, entries, size, start, 0)
        or start + size + len(end) != total
    ):
        raise ValueError(f"{archive} EOCD differs from the exact published range")
    directory = exact_bytes(directory_path, size)
    hashes = {"eocd_sha256": digest(end), "directory_sha256": digest(directory)}
    if hashes != INDEX_SHA256[archive]:
        raise ValueError(f"{archive} index checksums differ from the frozen source")
    by_name = {row["member"].encode("ascii"): key for key, row in members.items()}
    bindings = {}
    cursor = 0
    for _ in range(entries):
        if cursor + CENTRAL.size > len(directory):
            raise ValueError(f"Truncated {archive} central directory header")
        fields = CENTRAL.unpack_from(directory, cursor)
        signature, flags, method = fields[0], fields[3], fields[4]
        crc, compressed, expanded = fields[7:10]
        name_size, extra_size, comment_size, disk = fields[10:14]
        offset = fields[16]
        name_start = cursor + CENTRAL.size
        cursor = name_start + name_size + extra_size + comment_size
        if signature != b"PK\x01\x02" or disk != 0 or cursor > len(directory):
            raise ValueError(f"Invalid {archive} central directory entry")
        name = directory[name_start : name_start + name_size]
        if name not in by_name:
            continue
        key = by_name[name]
        wanted = members[key]
        if (
            key in bindings
            or flags != 8
            or method != 8
            or total != wanted["archive_bytes"]
            or offset != wanted["body_range_inclusive"][0]
            or compressed != wanted["compressed_bytes"]
            or expanded != wanted["expanded_bytes"]
        ):
            raise ValueError(f"{key} directory entry differs from the E321 range")
        crc_offset = start + name_start - CENTRAL.size + 16
        bindings[key] = {
            **wanted,
            "crc32": f"{crc:08x}",
            "crc32_archive_range_inclusive": [crc_offset, crc_offset + 3],
        }
    if cursor != len(directory) or bindings.keys() != members.keys():
        raise ValueError(f"{archive} directory ends early or misses a pinned member")
    return bindings, hashes


def verified_member(path, member):
    body = exact_bytes(path, member["body_bytes"])
    signature, _, flags, method, _, _, crc, packed, raw, name_size, extra = (
        LOCAL.unpack_from(body)
    )
    name_end = LOCAL.size + name_size
    payload_start = name_end + extra
    compressed = member["compressed_bytes"]
    expanded = member["expanded_bytes"]
    expected_crc = int(member["crc32"], 16)
    if (
        signature != b"PK\x03\x04"
        or flags != 8
        or method != 8
        or body[LOCAL.size:name_end] != member["member"].encode("ascii")
        or payload_start != member["header_bytes_observed_profile"]
        or extra != 32
        or crc not in (0, expected_crc)
        or packed not in (0, compressed)
        or raw not in (0, expanded)
        or payload_start + compressed + DESCRIPTOR.size != len(body)
        or DESCRIPTOR.unpack_from(body, payload_start + compressed)
        != (b"PK\x07\x08", expected_crc, compressed, expanded)
    ):
        raise ValueError(f"{path.name} local header or descriptor failed validation")
    inflater = zlib.decompressobj(-15)
    payload = inflater.decompress(body[payload_start : payload_start + compressed], expanded + 1)
    if (
        len(payload) != expanded
        or not inflater.eof
        or inflater.unused_data
        or inflater.unconsumed_tail
        or zlib.crc32(payload) != expected_crc
    ):
        raise ValueError(f"{path.name} expanded bytes or CRC failed validation")
    return payload, digest(body)


def inspect_indices(args):
    reserve = locked_reserve() if getattr(args, "reserve_st65", False) else None
    members = locked_members() if reserve is None else reserve["members"]
    map_bindings, map_index_hashes = verified_directory(
        args.map_eocd, args.map_directory, "map", {"map": members["map"]}
    )
    space_bindings, space_index_hashes = verified_directory(
        args.space_eocd, args.space_directory, "space",
        {key: members[key] for key in ("positions", "scale")},
    )
    index = {
        "donor": "ST46" if reserve is None else reserve["donor"],
        "e321_nomination_sha256": NOMINATION,
        "archive_index_hashes": {"map": map_index_hashes, "space": space_index_hashes},
        "members": map_bindings | space_bindings,
    }
    if reserve is not None:
        if (index["members"] != reserve["members"] or
            index["archive_index_hashes"] != reserve["archive_index_hashes"]):
            raise ValueError("E326 archive CRCs or index hashes differ from the reserve seal")
        index.update(e326_reserve_sha256=RESERVE_NOMINATION, reserve_annotation=reserve["annotation"])
    return index


def compare_spot_fractions(working, centers, fractions, radius):
    errors = []
    incomplete = 0
    unknown = 0
    for (y, x), expected in zip(centers, fractions, strict=True):
        patch = working[y - radius:y + radius, x - radius:x + radius]
        if patch.shape != (2 * radius, 2 * radius):
            incomplete += 1
        elif np.any(patch == 255):
            unknown += 1
        else:
            measured = np.bincount(patch.ravel(), minlength=len(CLASSES)) / patch.size
            errors.append(measured - expected)
    result = {"compared": len(errors), "incomplete": incomplete, "unknown_color": unknown}
    if not errors:
        return result
    signed = np.asarray(errors)
    absolute = np.abs(signed)
    total_variation = absolute.sum(axis=1) / 2
    result.update({
        "exact_vectors": int(np.count_nonzero(absolute.max(axis=1) <= 1e-10)),
        "total_variation_p50_p95_max": np.quantile(total_variation, [0.5, 0.95, 1]).tolist(),
        "by_class": {
            name: {
                "mismatched_rows": int(np.count_nonzero(absolute[:, i] > 1e-10)),
                "mean_signed_fraction": float(signed[:, i].mean()),
                "mean_absolute_fraction": float(absolute[:, i].mean()),
                "maximum_absolute_fraction": float(absolute[:, i].max()),
            }
            for i, name in enumerate(CLASSES)
        },
    })
    return result


def diagnose_fraction_mismatch(assets, sampler, temporary, donor):
    spots, fractions = read_spots(assets)
    scales = json.loads((assets / "scalefactors_json.json").read_bytes())
    label_map = assets / f"{donor}.png"
    size = np.asarray(png_geometry(label_map))
    step = predicted_map_step(size, scales)
    hires = scales["tissue_hires_scalef"]
    width, height = np.rint(size * step * hires).astype(int)
    radius = round(scales["spot_diameter_fullres"] * hires) // 2
    palette, reduced = temporary / "palette.rgb", temporary / "hires.index"
    subprocess.run([sampler.resolve(), label_map, palette, reduced, str(width), str(height)], check=True)
    colors = np.fromfile(palette, dtype=np.uint8).reshape(-1, 3)
    lookup = np.full(256, 255, dtype=np.uint8)
    for i, color in enumerate(map(tuple, colors.tolist())):
        if color in AUTHOR_RGB:
            lookup[i] = AUTHOR_RGB.index(color)
    working = lookup[np.fromfile(reduced, dtype=np.uint8).reshape(height, width)]
    in_tissue = np.array([row[1] == "1" for row in spots])
    original = np.array([[int(v) for v in row[4:6]] for row in spots])[in_tissue]
    exact_centers = original * hires
    rounded = np.array([[round(y), round(x)] for y, x in exact_centers])
    residual = (rounded - exact_centers)[:, ::-1]
    return {
        "strict_e100_failure": FRACTION_MISMATCH,
        "coordinate_and_annotation_rows_joined": len(spots),
        "in_tissue_rows": int(in_tissue.sum()),
        "presumed_map_pixel_step_fullres": step,
        "map_size_xy": size.tolist(),
        "inferred_hires_size_xy": [int(width), int(height)],
        "hires_extent_rounding_px_xy": ([width, height] - size * step * hires).tolist(),
        "window_side_hires_px": 2 * radius,
        "scale_json": scales,
        "signed_standard_center_rounding_hires_px_xy": {
            "min": residual.min(axis=0).tolist(), "median": np.median(residual, axis=0).tolist(),
            "max": residual.max(axis=0).tolist(),
        },
        "e100_row_y_column_x": compare_spot_fractions(working, rounded, fractions[in_tissue], radius),
        "literal_author_script_reversed_axes": compare_spot_fractions(
            working, rounded[:, ::-1], fractions[in_tissue], radius
        ),
        "origin_or_hires_shape_independently_known": False,
        "shift_search_or_adjustment_performed": False,
    }


def geometry_run(args, index):
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    donor = index["donor"]
    seal = index.get("reserve_annotation", {
        "expanded_bytes": ANNOTATION_SIZE,
        "sha256": ANNOTATION_SHA256,
        "crc32": f"{ANNOTATION_CRC32:08x}",
    })
    annotation = exact_bytes(args.annotation, seal["expanded_bytes"])
    if digest(annotation) != seal["sha256"] or f"{zlib.crc32(annotation):08x}" != seal["crc32"]:
        raise ValueError("Cached E101 annotation identity mismatch")
    if file_digest(args.sampler) != SAMPLER_SHA256:
        raise ValueError("Requires the exact E100/E101 palette sampler")
    with TemporaryDirectory(prefix=f".serra-{donor.lower()}-", dir=args.output_dir.parent) as temp:
        bundle = Path(temp) / "bundle"
        assets = bundle / "assets"
        assets.mkdir(parents=True)
        rows = []
        for key in AUXILIARY:
            member = index["members"][key]
            payload, range_sha = verified_member(getattr(args, f"{key}_range"), member)
            (assets / Path(member["member"]).name).write_bytes(payload)
            rows.append({**member, "sha256": digest(payload), "range_sha256": range_sha,
                         "uncompressed_member_bytes": len(payload)})
        name = "tissue_positions_list_annotation.csv"
        (assets / name).write_bytes(annotation)
        rows.append({
            "member": f"spaceRanger_output/{donor}/outs/spatial/{name}",
            "sha256": seal["sha256"], "crc32": seal["crc32"],
            "uncompressed_member_bytes": len(annotation), "reused_e101_annotation": True,
        })
        intake = bundle / "verified-intake.json"
        write_json(intake, {**index, "members": rows})
        coverage = bundle / "label-coverage.json"
        try:
            screen_geometry(argparse.Namespace(
                donor=donor, assets=assets, sampler=args.sampler, output=coverage,
                transfer_receipt=[intake], receipt_sha256=[file_digest(intake)],
            ))
        except ValueError as exc:
            if str(exc) != FRACTION_MISMATCH:
                raise
            failure = bundle / "spot-reconstruction-failure.json"
            write_json(failure, diagnose_fraction_mismatch(assets, args.sampler, Path(temp), donor))
            geometry = {"status": "strict_e100_reconstruction_failed", "diagnostic_sha256": file_digest(failure)}
        else:
            result = json.loads(coverage.read_bytes())
            interval = result["guaranteed_across_entire_mpp_multiplier_interval"]
            passes = (
                result["preferred_target_met_by_e99_greedy_pairs_at_every_probed_scale"]
                and interval["e99_greedy_pair_count"] >= result["preferred_minimum_pairs"]
            )
            geometry = {"status": "label_geometry_complete", "label_coverage_sha256": file_digest(coverage),
                        "passes_frozen_nominal_geometry_gate": passes}
        write_json(bundle / "summary.json", {
            "donor": donor, "e321_nomination_sha256": NOMINATION,
            "intake_sha256": file_digest(intake), **geometry,
            "uses_native_h_and_e_or_model_scores": False,
        })
        args.output_dir.mkdir(mode=0o700)
        try:
            os.replace(bundle, args.output_dir)
        except OSError:
            args.output_dir.rmdir()
            raise
    return geometry["status"] == "label_geometry_complete"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-only", action="store_true")
    parser.add_argument("--reserve-st65", action="store_true", help="Use the sole E326 reserve seal")
    for key in ("map-eocd", "map-directory", "space-eocd", "space-directory"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    body_keys = ("map-range", "positions-range", "scale-range", "annotation", "sampler", "output-dir")
    for key in body_keys:
        parser.add_argument(f"--{key}", type=Path)
    args = parser.parse_args()
    body_args = [getattr(args, key.replace("-", "_")) for key in body_keys]
    if args.index_only and any(body_args):
        parser.error("--index-only accepts only the two EOCD and directory files")
    if not args.index_only and not all(body_args):
        parser.error("geometry requires the three range files, annotation, sampler and new output directory")
    os.umask(0o077)
    index = inspect_indices(args)
    if args.index_only:
        print(json.dumps(index, indent=2, sort_keys=True))
    elif not geometry_run(args, index):
        parser.exit(2, f"{FRACTION_MISMATCH}. Verified failure receipt saved.\n")


if __name__ == "__main__":
    main()
