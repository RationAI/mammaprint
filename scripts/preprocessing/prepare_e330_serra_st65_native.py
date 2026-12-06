"""Freeze ST65's E328 pair order and verify local native registration without exporting RGB."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.evaluate_e99_ilc_masks import assign_group, read_candidate
from scripts.preprocessing import screen_e100_ilc_donor as e100
from scripts.preprocessing.export_ilc_blind_score_squares import PROBE_SIDE
from scripts.preprocessing.prepare_e99_ilc_native import (
    box_for_um,
    checked_json,
    native_frames,
    native_registration,
    png_geometry,
    read_spots,
)
from scripts.preprocessing.prepare_e323_serra_st46 import (
    CENTRAL,
    DESCRIPTOR,
    EOCD,
    LOCAL,
    exact_bytes,
    verified_directory,
)
from scripts.preprocessing.screen_e99_ilc_controls import encode_outputs


REPO = Path(__file__).resolve().parents[2] / "outputs/mask-error-driven-loop-20261205"
E328 = "bb848a64f38c1911a7c5ba72824110bec1761c3ac613c03db59b8ce1b82ca37c"
E327 = "a0166044ef67f18e69a26c93949186b859601f13b498af5fad856766f307863a"
INTAKE = "3353d89c23ee23995b4df4357b3775995cf99eb2b8f13bd9eb95ddff00463789"
E100 = "37cd3a94e7d057a913bb8f2f05027b44fa84eb398504b24dd1bc4557c7966e0a"
E99 = "6919c3869f62522c309cc5359bcd52eebfd810065aaca02c69208210e6f61df4"
FIELD_LOCK = "56f9bca3bbd65d9bd3abb889bdab77b0a630fcaecd8223aa786c8bdf62ecbb08"
NATIVE_INDEX_HASHES = {
    "eocd": "44d32dcd7eeabacd7a0cb697ba54c6d862ffd34bb15f6aca9d1331330b2ab103",
    "zip64_locator": "4d7d1d9ccfd48ae6096a10cc71803d54fbbe35b11afd9fe167de1b9f6165cd70",
    "zip64_eocd": "c5046454713a1afe05eeebcfcb9ce99954031f76b251b1d32d89cfc836e4d47b",
    "central_directory": "f99736467b0d3bda335523b2fedf0a53387690d6a6dd827fb46c63a7a256e492",
}
PRIMARY_PAIRS = 5
ASSESSMENT_UM = 217.5
NATIVE = {
    "archive_bytes": 6_403_244_634,
    "member": "NDPI_H&E_IMAGES/ST65.ndpi",
    "body_range_inclusive": [4_846_690_965, 4_981_318_598],
    "body_bytes": 134_627_634,
    "compressed_bytes": 134_627_531,
    "expanded_bytes": 142_877_238,
    "header_bytes_observed_profile": 87,
}
PREVIEW = {
    "archive_bytes": 533_284_603,
    "member": "spaceRanger_output/ST65/outs/spatial/tissue_lowres_image.png",
    "body_range_inclusive": [475_814_535, 476_183_209],
    "body_bytes": 368_675,
    "compressed_bytes": 368_537,
    "expanded_bytes": 368_422,
    "header_bytes_observed_profile": 122,
}
ZIP64_LOCATOR = struct.Struct("<4sIQI")
ZIP64_END = struct.Struct("<4sQ2H2I4Q")


def label_inputs(args):
    geometry = checked_json(REPO / "e328-serra-st65-geometry.json", E328)
    parity = checked_json(REPO / "e327-serra-st65-resize-diagnosis.json", E327)
    if (
        not geometry["passes_frozen_nominal_geometry_gate"]
        or geometry["author_resize_equivalence_receipt_sha256"] != E327
        or parity["diagnosis"]["e326_intake_sha256"] != INTAKE
        or file_digest(Path(e100.__file__)) != E100
        or file_digest(Path(native_registration.__code__.co_filename)) != E99
        or file_digest(args.sampler) != geometry["sampler_sha256"]
    ):
        raise ValueError("An E328 geometry or author reconstruction input changed")
    asset_hashes = e100.verified_label_assets(args.assets, "ST65", [(args.intake, INTAKE)])
    if asset_hashes != geometry["source_asset_sha256"]:
        raise ValueError("Original label assets differ from E328")
    map_path = args.assets / "ST65.png"
    map_size = np.asarray(png_geometry(map_path))
    spots, fractions = read_spots(args.assets)
    scales = json.loads((args.assets / "scalefactors_json.json").read_bytes())
    mpp, _ = e100.nominal_mpp(spots)
    step = e100.predicted_map_step(map_size, scales)
    if (
        mpp != geometry["nominal_mpp_from_100um_adjacent_visium_spacing"]
        or step != geometry["nominal_map_pixel_step_fullres"]
        or (map_size * step).tolist() != geometry["presumed_fullres_size_xy"]
    ):
        raise ValueError("Original label scale differs from E328")
    return geometry, map_path, map_size, scales, mpp, step, e100.spot_centers(spots, fractions)


def freeze(args):
    geometry, map_path, map_size, _, mpp, step, anchors = label_inputs(args)
    low, _, high = e100.SCALE_PROBES
    with TemporaryDirectory(prefix=".e330-labels-", dir=args.output.parent) as temp:
        inner = e100.sample_areas(anchors, mpp * high, map_size, step, map_path, args.sampler, Path(temp))
        outer = e100.sample_areas(anchors, mpp * low, map_size, step, map_path, args.sampler, Path(temp))
    certified, _, pairs = e100.score_geometry(anchors, mpp * low, map_size * step, inner, interval_outer=outer)
    if certified != geometry["certified_full_interval"] or len(pairs) < PRIMARY_PAIRS:
        raise ValueError("Could not reproduce the entire E328 interval-certified pair order")
    rows = [
        {"pair": i, "group": group, "alias": pair[group],
         "center_native_xy": anchors[pair[group]]["center_fullres_xy"].tolist()}
        for i, pair in enumerate(pairs[:PRIMARY_PAIRS], 1)
        for group in e100.GROUPS
    ]
    if len({row["alias"] for row in rows}) != 2 * PRIMARY_PAIRS:
        raise ValueError("E328 primary pairs contain duplicate fields")
    with args.output.open("x", encoding="utf-8") as out:
        json.dump({
            "experiment": "E330", "donor": "ST65", "e328_geometry_sha256": E328,
            "selection": "First five E328 greedy pairs certified across the full interval",
            "assessment_core_um": ASSESSMENT_UM, "fields": rows,
        }, out, indent=2, sort_keys=True)
        out.write("\n")


def zip64_member_offset(extra, packed, expanded, offset, disk):
    if offset != 0xFFFFFFFF:
        return offset
    cursor = 0
    while cursor + 4 <= len(extra):
        tag, size = struct.unpack_from("<HH", extra, cursor)
        cursor += 4
        if cursor + size > len(extra):
            break
        if tag == 1:
            skip = 8 * (int(expanded == 0xFFFFFFFF) + int(packed == 0xFFFFFFFF))
            if size < skip + 8 or disk != 0:
                break
            return struct.unpack_from("<Q", extra, cursor + skip)[0]
        cursor += size
    raise ValueError("Native member is missing its ZIP64 local-header offset")


def native_index(args):
    end = exact_bytes(args.native_eocd, EOCD.size)
    loc = exact_bytes(args.native_zip64_locator, ZIP64_LOCATOR.size)
    record = exact_bytes(args.native_zip64_eocd, ZIP64_END.size)
    sign, disk, absolute, disks = ZIP64_LOCATOR.unpack(loc)
    signature, length, _, _, disk_id, central_disk, local_count, count, size, offset = ZIP64_END.unpack(record)
    eof, ordinary_disk, ordinary_central, ordinary_local, ordinary_count, ordinary_size, ordinary_offset, comment = EOCD.unpack(end)
    if (
        (sign, disk, disks) != (b"PK\x06\x07", 0, 1)
        or (signature, length, disk_id, central_disk) != (b"PK\x06\x06", 44, 0, 0)
        or (eof, ordinary_disk, ordinary_central, comment) != (b"PK\x05\x06", 0, 0, 0)
        or local_count != count or not 1 <= count <= 1000 or not 1 <= size <= 131072
        or ordinary_local not in (count, 0xFFFF) or ordinary_count not in (count, 0xFFFF)
        or ordinary_size not in (size, 0xFFFFFFFF) or ordinary_offset != 0xFFFFFFFF
        or offset + size != absolute
        or absolute + len(record) + len(loc) + len(end) != NATIVE["archive_bytes"]
    ):
        raise ValueError("Native archive end records do not describe the exact expected ZIP64 object")
    directory = exact_bytes(args.native_directory, size)
    target = NATIVE["member"].encode("ascii")
    cursor = 0
    binding = None
    for _ in range(count):
        entry = cursor
        fields = CENTRAL.unpack_from(directory, cursor)
        if fields[0] != b"PK\x01\x02":
            raise ValueError("Malformed native central directory signature")
        nname, nextra, ncomment, disk = fields[10:14]
        start = cursor + CENTRAL.size
        extra_start = start + nname
        cursor = extra_start + nextra + ncomment
        if cursor > len(directory):
            raise ValueError("Truncated native central directory entry")
        if directory[start:extra_start] != target:
            continue
        packed, expanded = fields[8:10]
        member_offset = zip64_member_offset(directory[extra_start:extra_start + nextra], packed, expanded, fields[16], disk)
        if (
            binding is not None or disk != 0 or fields[3:5] != (8, 8)
            or (packed, expanded) != (NATIVE["compressed_bytes"], NATIVE["expanded_bytes"])
            or member_offset != NATIVE["body_range_inclusive"][0]
            or member_offset + NATIVE["body_bytes"] - 1 != NATIVE["body_range_inclusive"][1]
        ):
            raise ValueError("Native central-directory member differs from the E328 range")
        binding = {
            **NATIVE, "crc32": f"{fields[7]:08x}",
            "crc32_archive_range_inclusive": [offset + entry + 16, offset + entry + 19],
            "central_directory_range_inclusive": [offset, offset + size - 1],
            "index_sha256": {str(key): hashlib.sha256(value).hexdigest() for key, value in
                             (("eocd", end), ("zip64_locator", loc), ("zip64_eocd", record), ("central_directory", directory))},
        }
    if cursor != len(directory) or binding is None:
        raise ValueError("Native central directory did not end exactly or lack of ST65 member")
    return binding


def stage_member(source, binding, destination):
    if source.stat().st_size != binding["body_bytes"]:
        raise ValueError(f"{source.name} has the wrong exact range size")
    packed = binding["compressed_bytes"]
    expanded = binding["expanded_bytes"]
    expected_crc = int(binding["crc32"], 16)
    name = binding["member"].encode("ascii")
    wire = hashlib.sha256()
    decoded = hashlib.sha256()
    inflater = zlib.decompressobj(-15)
    crc = position = 0
    with source.open("rb") as stream:
        header = stream.read(binding["header_bytes_observed_profile"])
        signature, _, flags, method, _, _, local_crc, local_packed, local_raw, nname, nextra = LOCAL.unpack_from(header)
        if (
            (signature, flags, method, nname, nextra) != (b"PK\x03\x04", 8, 8, len(name), 32)
            or len(header) != LOCAL.size + nname + nextra
            or header[LOCAL.size:LOCAL.size + nname] != name
            or local_crc not in (0, expected_crc)
            or local_packed not in (0, packed) or local_raw not in (0, expanded)
        ):
            raise ValueError(f"{source.name} local member header differs from the central index")
        wire.update(header)
        with destination.open("xb") as output:
            left = packed
            while left:
                chunk = stream.read(min(left, 1 << 20))
                if not chunk:
                    raise ValueError("Compressed member range truncated")
                left -= len(chunk)
                wire.update(chunk)
                segment = inflater.decompress(chunk, expanded - position + 1)
                position += len(segment)
                if position > expanded or inflater.unconsumed_tail or inflater.unused_data:
                    raise ValueError("Raw deflate stream exceeded its exact member extent")
                crc = zlib.crc32(segment, crc)
                decoded.update(segment)
                output.write(segment)
        descriptor = stream.read(DESCRIPTOR.size)
        if (
            position != expanded or not inflater.eof or crc != expected_crc
            or len(descriptor) != DESCRIPTOR.size
            or DESCRIPTOR.unpack(descriptor) != (b"PK\x07\x08", crc, packed, expanded)
            or stream.read(1)
        ):
            raise ValueError(f"{source.name} deflate, descriptor or CRC verification failed")
        wire.update(descriptor)
    return {
        **binding, "range_sha256": wire.hexdigest(), "sha256": decoded.hexdigest(),
        "uncompressed_member_bytes": position, "archive_member": binding["member"],
    }


def verify_fields(args, slide_path, map_path, map_size, size, mpp, step, anchors, fields, temp):
    import openslide

    aliases = [row["alias"] for row in fields]
    selected = {alias: anchors[alias] for alias in aliases}
    if len(selected) != 2 * PRIMARY_PAIRS or any(
        selected[row["alias"]]["center_fullres_xy"].tolist() != row["center_native_xy"]
        for row in fields
    ):
        raise ValueError("The sealed field centers changed")
    areas = e100.sample_areas(selected, float(mpp[0]), map_size, step, map_path, args.sampler, temp)
    center_um = np.asarray([row["center_native_xy"] for row in fields]) * mpp
    deltas = np.max(np.abs(center_um[:, None, :] - center_um[None, :, :]), axis=2)
    minimum_separation = float(deltas[np.triu_indices(len(fields), k=1)].min())
    if minimum_separation < e100.FOOTPRINT - e100.COUNT_TOL:
        raise ValueError("Prospectively fixed field pair overlaps at the measured native scale")
    entries = []
    for row in fields:
        center = np.asarray(row["center_native_xy"])
        half = e100.FOOTPRINT / (2 * mpp * step)
        entries.append({
            **row, "label_bbox_map_xyxy": (
                np.r_[np.floor(center / step - half), np.ceil(center / step + half)]
                .astype(int).tolist()
            ),
        })
    palette = temp / "palette.rgb"
    command = [str(args.sampler), str(map_path), str(palette), str(temp / "unused.index"), "1", "1"]
    encode_outputs(command, palette, temp, temp, entries)
    verified = []
    max_fraction_error = 0.0
    with openslide.OpenSlide(slide_path) as slide:
        native_size, native_mpp = native_frames(slide)
        if not np.array_equal(native_size, size) or not np.array_equal(native_mpp, mpp):
            raise ValueError("Scanner geometry changed on independent patch reads")
        for row in entries:
            center = np.asarray(row["center_native_xy"])
            context = box_for_um(center, mpp, e100.CONTEXT)
            readback, _ = read_candidate(temp / "scope.json", row, mpp, size, map_size, np.zeros(2), np.repeat(step, 2))
            expected = areas[row["alias"]]
            if (
                assign_group(expected)[0] != row["group"] or readback["group"] != row["group"]
                or (context[:2] < 0).any() or (context[2:] > size).any()
                or readback["native_context_bounds_xyxy"] != context.tolist()
            ):
                raise ValueError("A prospectively fixed field failed the measured native geometry")
            error = max(abs(expected[k] - readback["fractions"][k]) for k in expected)
            if error > e100.COUNT_TOL:
                raise ValueError("The independently cropped class raster differs from streamed areas")
            max_fraction_error = max(max_fraction_error, error)
            origin = np.floor(center - PROBE_SIDE / 2).astype(int)
            pad = PROBE_SIDE // 2
            surrounding = origin - pad
            side = PROBE_SIDE + 2 * pad
            with (
                slide.read_region(tuple(map(int, origin)), 0, (PROBE_SIDE, PROBE_SIDE)) as probe,
                slide.read_region(tuple(map(int, surrounding)), 0, (side, side)) as patch,
                patch.crop((pad, pad, pad + PROBE_SIDE, pad + PROBE_SIDE)) as nested,
            ):
                if probe.getchannel("A").getextrema() != (255, 255) or probe.tobytes() != nested.tobytes():
                    raise ValueError("Independent 64-pixel native reference probe disagrees")
            half_core = ASSESSMENT_UM / (2 * mpp)
            verified.append({
                "alias": row["alias"], "pair": row["pair"], "group": row["group"],
                "center_native_xy": center.tolist(), "native_context_bounds_xyxy": context.tolist(),
                "native_assessment_core_edges_xyxy": np.r_[center - half_core, center + half_core].tolist(),
                "label_bbox_map_xyxy": row["label_bbox_map_xyxy"],
            })
    return verified, {
        "locked_primary_pairs": PRIMARY_PAIRS, "verified_fields": len(verified),
        "minimum_between_fields_chebyshev_um": minimum_separation,
        "independent_label_crop_max_fraction_error": max_fraction_error,
        "independent_native_crop_side_px": PROBE_SIDE,
        "identical_opaque_native_probe_reads": len(verified),
    }


def verify(args):
    if args.output.exists() or args.field_lock_sha256 != FIELD_LOCK:
        raise ValueError("Use a new private output and the original prospective field seal")
    seal = checked_json(args.field_lock, FIELD_LOCK)
    if seal["e328_geometry_sha256"] != E328 or seal["donor"] != "ST65":
        raise ValueError("Private field seal is not bound to E328 ST65")
    fields = seal["fields"]
    geometry, map_path, map_size, scales, grid_mpp, step, anchors = label_inputs(args)
    native = native_index(args)
    if native["index_sha256"] != NATIVE_INDEX_HASHES or native["crc32"] != "41081560":
        raise ValueError("Raw native central-directory provenance changed")
    preview, _ = verified_directory(
        args.space_eocd, args.space_directory, "space", {"preview": PREVIEW}
    )
    if preview["preview"]["crc32"] != "5c498555":
        raise ValueError("Cached Space Ranger master preview CRC has changed")
    with TemporaryDirectory(prefix=".e330-verify-", dir=args.output.parent) as temp:
        temp = Path(temp)
        bundle = temp / "verified"
        bundle.mkdir()
        slide_path = bundle / "ST65.ndpi"
        preview_path = bundle / "tissue_lowres_image.png"
        native_receipt = stage_member(args.native_range, native, slide_path)
        preview_receipt = stage_member(args.preview_range, preview["preview"], preview_path)
        with Image.open(preview_path) as preview_image:
            target = np.asarray(preview_image.convert("RGB"))
        size, mpp, proof = native_registration(slide_path, map_size, step, scales, target, grid_mpp)
        scaled = mpp / grid_mpp
        if (
            size.tolist() != geometry["presumed_fullres_size_xy"] or mpp[0] != mpp[1]
            or (scaled < e100.SCALE_PROBES[0]).any() or (scaled > e100.SCALE_PROBES[-1]).any()
        ):
            raise ValueError("Native pitch or dimensions leave the E328 certified geometry")
        selected, eligibility = verify_fields(
            args, slide_path, map_path, map_size, size, mpp, step, anchors, fields, temp
        )
        write_json(bundle / "private-fields.json", {"donor": "ST65", "field_lock_sha256": FIELD_LOCK, "fields": selected})
        write_json(bundle / "native-member.json", native_receipt)
        write_json(bundle / "preview-member.json", preview_receipt)
        write_json(bundle / "verification.json", {
            "experiment": "E330", "donor": "ST65", "status": "native_geometry_and_first_five_interval_pairs_verified",
            "e328_geometry_sha256": E328, "e327_spot_reproduction_sha256": E327,
            "private_field_lock_sha256": FIELD_LOCK, "native_mpp_xy": mpp.tolist(),
            "native_size_xy": size.tolist(), "map_size_xy": map_size.tolist(),
            "map_origin_native_xy": [0, 0], "map_step_native_xy": [step, step],
            "native_registration": proof, "eligibility": eligibility,
            "context_images_exported": False, "model_scoring_performed": False,
            "native_receipt_sha256": file_digest(bundle / "native-member.json"),
            "preview_receipt_sha256": file_digest(bundle / "preview-member.json"),
        })
        args.output.mkdir(mode=0o700)
        try:
            os.replace(bundle, args.output)
        except OSError:
            args.output.rmdir()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    freeze_parser = modes.add_parser("freeze")
    verify_parser = modes.add_parser("verify")
    for mode in (freeze_parser, verify_parser):
        for arg in ("assets", "intake", "sampler", "output"):
            mode.add_argument(f"--{arg}", type=Path, required=True)
    for arg in (
        "field-lock", "native-eocd", "native-zip64-locator", "native-zip64-eocd", "native-directory",
        "space-eocd", "space-directory", "native-range", "preview-range",
    ):
        verify_parser.add_argument(f"--{arg}", type=Path, required=True)
    verify_parser.add_argument("--field-lock-sha256", required=True)
    args = parser.parse_args()
    if args.output.parent.stat().st_mode & 0o077:
        parser.error("The output parent must be owner-only")
    os.umask(0o077)
    if args.mode == "freeze":
        freeze(args)
    else:
        verify(args)


if __name__ == "__main__":
    main()
