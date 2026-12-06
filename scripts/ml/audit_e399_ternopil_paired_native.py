"""Prepare, acquire and verify only the eight E399 pinned Ternopil archive members."""

import argparse
import hashlib
import io
import json
import math
import os
import secrets
import struct
import subprocess
import zlib
from collections import Counter
from email.parser import BytesParser
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.ml.audit_e397_ternopil_metadata import central_projection


LOCK_SHA = "4df8251e5850efd0d4c3078c276ef63a84474727d7287ef9796a3819149429ac"
REPORTS = Path("outputs/mask-error-driven-loop-20261205")
LOCK_PATH = REPORTS / "e399-ternopil-paired-native-lock.json"
LOCAL = struct.Struct("<4s5H3I2H")
EOCD = struct.Struct("<4s4H2LH")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
ROLES = (("he", "he_image_inventory"), ("tumor_mask", "he_mask_inventory"))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pinned(path, digest):
    raw = path.read_bytes()
    require(sha(raw) == digest, f"Input changed for {path.name}")
    return raw


def write_json(path, data):
    with path.open("x") as output:
        output.write(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")


def lock():
    return json.loads(pinned(LOCK_PATH, LOCK_SHA))


def local_scope(cache):
    rules = lock()
    roster = json.loads(
        pinned(
            REPORTS / "e397-ternopil-candidate-roster.json",
            rules["candidate_roster_sha256"],
        )
    )
    metadata = json.loads(
        pinned(
            REPORTS / "e397-ternopil-metadata-result.json",
            rules["metadata_result_sha256"],
        )
    )
    source = json.loads(
        pinned(cache / "file-metadata.json", rules["file_metadata_sha256"])
    )
    directory = pinned(cache / "directory.bin", rules["central_directory_sha256"])
    footer = pinned(cache / "eocd.bin", rules["eocd_sha256"])
    sig, disk, disk_cd, n_local, n_total, size, offset, comment = EOCD.unpack(footer)
    require(
        sig == b"PK\x05\x06"
        and disk == disk_cd == comment == 0
        and n_local == n_total == 146
        and size == len(directory)
        and offset + size + EOCD.size == rules["archive_length"],
        "Central directory no longer matches EOCD",
    )
    require(
        source["links"]["content"]
        == roster["archive_url"]
        == metadata["zip_content_url"]
        == rules["archive_url"]
        and source["version_id"]
        == roster["archive_file_version_id"]
        == rules["archive_file_version_id"]
        and source["checksum"]
        == roster["archive_md5_from_publisher"]
        == rules["archive_md5_from_publisher"]
        and source["size"] == roster["archive_length"] == rules["archive_length"],
        "Frozen publisher source differs",
    )
    indexed = central_projection(directory, footer, offset)
    positions = sorted(row[0] for row in indexed.values())
    next_start = dict(zip(positions, [*positions[1:], offset], strict=True))
    cases = roster["candidates_in_order"]
    require(
        [r["public_case_alias"] for r in cases]
        == metadata["provisional_candidate_order"]
        == rules["cases"],
        "Frozen case order differs",
    )
    members = []
    for record in cases:
        case = record["public_case_alias"]
        require(
            record["author_he_magnification"] == "x10"
            and record["author_invasion_status"] == "invasive",
            "Case is not eligible",
        )
        for role, key in ROLES:
            item = record[key]
            name = item["archive_member"]
            start, flags, method, crc, compressed, expanded = indexed[name]
            end = next_start[start] - 1
            envelope = end - start + 1
            require(
                flags == 0
                and method == item["compression"] == 8
                and f"{crc:08x}" == item["crc32"]
                and compressed == item["compressed_bytes"]
                and expanded == item["expanded_bytes"]
                and [start, end] == item["archive_envelope_range_inclusive"]
                and envelope
                == item["archive_envelope_bytes"]
                == LOCAL.size + len(name.encode()) + compressed
                and item["exact_case_sensitive_match_to_json"] == (role == "he")
                and (
                    (role == "he" and name.endswith(".jpg"))
                    or (role == "tumor_mask" and name.endswith("_MASK.png"))
                ),
                "Candidate member differs from the original directory",
            )
            members.append({"case": case, "role": role, **item})
    check_exact(members, rules)
    self_test()
    return {
        "experiment": "E399",
        "lock_sha256": LOCK_SHA,
        "worker_sha256": sha(Path(__file__).read_bytes()),
        "source": {
            key: rules[key]
            for key in (
                "archive_url",
                "archive_file_version_id",
                "archive_length",
                "head_last_modified",
                "archive_md5_from_publisher",
            )
        },
        "scope_matches_e397_two_directory_parsers": True,
        "synthetic_member_and_geometry_validation_passed": True,
        "total_exact_envelope_bytes": rules["maximum_archive_bytes"],
        "members_in_order": members,
        "geometry": rules["geometry"],
    }


def check_exact(members, rules):
    intervals = [
        m["archive_envelope_range_inclusive"]
        + [m["archive_envelope_bytes"], m["crc32"]]
        for m in members
    ]
    require(
        len(members) == 8
        and intervals == rules["exact_envelopes_inclusive"]
        and sum(v[2] for v in intervals) == rules["maximum_archive_bytes"]
        and [(r["case"], r["role"]) for r in members]
        == [(case, role) for case in rules["cases"] for role, _ in ROLES],
        "Scope exceeds or differs from the eight allowed exact requests",
    )


def scope_for(args):
    scope = json.loads(pinned(args.scope, args.scope_sha256))
    rules = lock()
    require(
        scope["lock_sha256"] == LOCK_SHA
        and scope["worker_sha256"] == sha(Path(__file__).read_bytes())
        and all(scope["source"][k] == rules[k] for k in scope["source"])
        and scope["source"]["archive_url"] == rules["archive_url"]
        and scope["source"]["archive_length"] == rules["archive_length"]
        and scope["source"]["head_last_modified"] == rules["head_last_modified"]
        and scope["geometry"] == rules["geometry"],
        "Scope is not bound to the exact reviewed worker and source",
    )
    check_exact(scope["members_in_order"], rules)
    return scope


def expand_member(raw, item):
    require(len(raw) == item["archive_envelope_bytes"], "Wrong member body size")
    fields = LOCAL.unpack_from(raw)
    name_size, extra_size = fields[-2:]
    start = LOCAL.size + name_size + extra_size
    name = raw[LOCAL.size : LOCAL.size + name_size].decode("utf-8")
    crc, nc, ne = fields[6:9]
    require(
        fields[0] == b"PK\x03\x04"
        and fields[2:4] == (0, 8)
        and extra_size == 0
        and name == item["archive_member"]
        and start + nc == len(raw)
        and (f"{crc:08x}", nc, ne)
        == (item["crc32"], item["compressed_bytes"], item["expanded_bytes"]),
        "Local name, protocol, length or CRC differs from the central directory",
    )
    decoder = zlib.decompressobj(-15)
    payload = decoder.decompress(raw[start:], ne + 1)
    require(
        decoder.eof
        and not decoder.unconsumed_tail
        and not decoder.unused_data
        and len(payload) == ne
        and zlib.crc32(payload) == crc,
        "Expanded deflate member did not pass complete CRC verification",
    )
    return payload


def get_range(source, item, folder, index):
    lo, hi = item["archive_envelope_range_inclusive"]
    cap = item["archive_envelope_bytes"]
    require(hi - lo + 1 == cap, "Incorrect response cap")
    headers, blob = folder / f"{index}.headers", folder / f"{index}.blob"
    subprocess.run(
        [
            "curl",
            "--silent",
            "--show-error",
            "--fail",
            "--proto",
            "=https",
            "--max-redirs",
            "0",
            "--max-filesize",
            str(cap),
            "--connect-timeout",
            "10",
            "--max-time",
            "90",
            "--header",
            "Accept-Encoding: identity",
            "--header",
            "If-Unmodified-Since: " + source["head_last_modified"],
            "--range",
            f"{lo}-{hi}",
            "--dump-header",
            str(headers),
            "--output",
            str(blob),
            source["archive_url"],
        ],
        check=True,
    )
    status, _, values = headers.read_bytes().partition(b"\r\n")
    h = BytesParser().parsebytes(values)
    require(
        status.split()[1] == b"206"
        and h.get_all("Content-Range")
        == [f"bytes {lo}-{hi}/{source['archive_length']}"]
        and h.get_all("Content-Length") == [str(cap)]
        and h.get("Content-Encoding", "identity") == "identity"
        and h.get("Last-Modified") in (None, source["head_last_modified"])
        and h.get("Location") is None,
        f"Transport receipt does not match exact member {index}",
    )
    raw = blob.read_bytes()
    payload = expand_member(raw, item)
    filename = f"{index}." + ("jpg" if item["role"] == "he" else "png")
    with (folder / filename).open("xb") as output:
        output.write(payload)
    return {
        "scope_index": index,
        "encoded_asset": filename,
        "body_sha256": sha(raw),
        "asset_sha256": sha(payload),
        "bytes": len(raw),
        "http_status": 206,
        "etag": h.get("ETag"),
    }


def acquire(args):
    scope = scope_for(args)
    require(
        not args.destination.exists(), "Use a fresh destination before any transfer"
    )
    args.destination.mkdir(mode=0o700)
    rows = [
        get_range(scope["source"], item, args.destination, index)
        for index, item in enumerate(scope["members_in_order"], start=1)
    ]
    require(
        sum(row["bytes"] for row in rows) == scope["total_exact_envelope_bytes"],
        "Total accepted bytes differ",
    )
    write_json(
        args.destination / "receipt.json",
        {
            "experiment": "E399",
            "scope_sha256": args.scope_sha256,
            "members": rows,
            "total_bytes": scope["total_exact_envelope_bytes"],
        },
    )


def jpeg_header(raw):
    require(raw[:2] == b"\xff\xd8", "JPEG start marker missing")
    position = 2
    while position + 4 <= len(raw):
        require(raw[position] == 255, "JPEG marker prefix missing")
        while raw[position] == 255:
            position += 1
        marker = raw[position]
        length = int.from_bytes(raw[position + 1 : position + 3], "big")
        if marker in (0xC0, 0xC1, 0xC2):
            precision, height, width, n_components = struct.unpack_from(
                ">BHHB", raw, position + 3
            )
            return (width, height), precision, n_components
        require(
            marker != 0xDA and length >= 2,
            "JPEG reached scan before supported frame header",
        )
        position += length + 1
    raise ValueError("Missing JPEG frame dimensions")


def png_header(raw):
    require(
        raw.startswith(PNG_SIGNATURE) and raw[8:16] == b"\x00\x00\x00\rIHDR",
        "PNG IHDR missing",
    )
    width, height, depth, color_type, compression, filtering, interlace = (
        struct.unpack_from(">IIBBBBB", raw, 16)
    )
    require(
        zlib.crc32(raw[12:29]) == int.from_bytes(raw[29:33], "big")
        and compression == filtering == 0,
        "PNG IHDR integrity check failed",
    )
    return (width, height), depth, color_type, interlace


def inspect_image(raw, dims):
    frame, bits, components = jpeg_header(raw)
    with Image.open(io.BytesIO(raw)) as im:
        require(
            im.format == "JPEG"
            and im.mode == "RGB"
            and im.size == frame == dims
            and bits == 8
            and components == 3
            and im.getexif().get(274, 1) == 1,
            "Expected a native, unrotated RGB JPEG",
        )
        rgb = np.asarray(im).copy()
    return rgb, {
        "native_xy": list(dims),
        "precision_bits": bits,
        "components": components,
        "orientation": 1,
    }


def inspect_mask(raw, dims):
    frame, depth, color_type, interlace = png_header(raw)
    with Image.open(io.BytesIO(raw)) as im:
        require(
            im.format == "PNG"
            and im.size == frame == dims
            and im.getexif().get(274, 1) == 1
            and getattr(im, "n_frames", 1) == 1,
            "Expected a single, native-grid PNG",
        )
        mode = im.mode
        rgba = np.asarray(im.convert("RGBA"))
    opaque = bool(np.all(rgba[:, :, 3] == 255))
    black = np.all(rgba[:, :, :3] == 0, axis=2)
    white = np.all(rgba[:, :, :3] == 255, axis=2)
    colors = Counter(
        {
            "black": int(black.sum()),
            "white": int(white.sum()),
            "other": int((~(black | white)).sum()),
        }
    )
    eligible = (
        opaque and colors["other"] == 0 and colors["black"] > 0 and colors["white"] > 0
    )
    return (white if eligible else None), {
        "native_xy": list(dims),
        "source_mode": mode,
        "bit_depth": depth,
        "png_color_type": color_type,
        "interlace": interlace,
        "opaque": opaque,
        "exact_black_white_pixel_counts": dict(colors),
        "binary_black_background_white_tumor_verified": eligible,
    }


def geometric_support(dims, pitch, target, tumor):
    width, height = dims
    fractional_side = target / pitch
    support = math.ceil(fractional_side)
    nx, ny = width - support + 1, height - support + 1
    require(nx > 0 and ny > 0, "No complete unpadded window")
    shift = (support - fractional_side) / 2
    result = {
        "nominal_micrometers_per_px": pitch,
        "exact_square_side_um": target,
        "fractional_square_side_native_px": fractional_side,
        "integer_support_side_px": support,
        "fractional_footprint_inset_each_side_px": shift,
        "admissible_integer_top_left_xy_inclusive": [[0, nx - 1], [0, ny - 1]],
        "intact_integer_support_placements": nx * ny,
    }
    if tumor is None:
        return result
    total = np.zeros((height + 1, width + 1), dtype=np.int32)
    total[1:, 1:] = tumor
    np.cumsum(total, axis=0, dtype=np.int32, out=total)
    np.cumsum(total, axis=1, dtype=np.int32, out=total)
    summed = (
        total[support:, support:]
        - total[:-support, support:]
        - total[support:, :-support]
        + total[:-support, :-support]
    )
    mixed = (summed > 0) & (summed < support**2)
    result["placements_with_both_tumor_label_and_unclassified_pixels"] = int(
        mixed.sum()
    )
    y, x = np.nonzero(mixed)
    if len(x):
        midpoint = np.argmin((2 * y - (ny - 1)) ** 2 + (2 * x - (nx - 1)) ** 2)
        bx, by = int(x[midpoint]), int(y[midpoint])
        result["nearest_center_mixed_geometry_only"] = {
            "integer_support_xyxy": [bx, by, bx + support, by + support],
            "exact_512um_nominal_edges_xyxy": [
                bx + shift,
                by + shift,
                bx + support - shift,
                by + support - shift,
            ],
            "tumor_labeled_support_pixel_count": int(summed[by, bx]),
            "unclassified_support_pixel_count": int(support**2 - summed[by, bx]),
        }
    return result


def private_asset(folder, source_receipt, scope, index):
    item = scope["members_in_order"][index - 1]
    row = source_receipt["members"][index - 1]
    expected_suffix = "jpg" if item["role"] == "he" else "png"
    require(
        row["scope_index"] == index
        and row["encoded_asset"] == f"{index}.{expected_suffix}"
        and row["http_status"] == 206
        and row["bytes"] == item["archive_envelope_bytes"],
        "Transport inventory order differs",
    )
    raw = pinned(folder / f"{index}.blob", row["body_sha256"])
    asset = pinned(folder / row["encoded_asset"], row["asset_sha256"])
    require(
        expand_member(raw, item) == asset, "Independent archive expansion disagrees"
    )
    return asset


def packet(args):
    scope = scope_for(args)
    receipt_raw = (args.source / "receipt.json").read_bytes()
    receipt = json.loads(receipt_raw)
    require(
        receipt["scope_sha256"] == args.scope_sha256
        and len(receipt["members"]) == 8
        and receipt["total_bytes"] == scope["total_exact_envelope_bytes"],
        "Unbound member receipt",
    )
    args.destination.mkdir(mode=0o700)
    he_dir, mask_dir = args.destination / "he-first", args.destination / "mask-stage"
    he_dir.mkdir(mode=0o700)
    mask_dir.mkdir(mode=0o700)
    initial = scope["geometry"]
    dims = tuple(initial["expected_native_dimensions_xy"])
    groups = list(range(4))
    secrets.SystemRandom().shuffle(groups)
    he_manifest, masks, operator = [], [], []
    for index in groups:
        token = secrets.token_hex(8)
        pair = index * 2 + 1
        rgb, info = inspect_image(
            private_asset(args.source, receipt, scope, pair), dims
        )
        tumor, mask_info = inspect_mask(
            private_asset(args.source, receipt, scope, pair + 1), dims
        )
        geom = geometric_support(
            dims,
            initial["author_nominal_micrometers_per_pixel"],
            initial["target_square_side_micrometers"],
            tumor,
        )
        png = he_dir / f"{token}.png"
        Image.fromarray(rgb).save(png)
        with Image.open(png) as decoded:
            require(
                np.array_equal(rgb, np.asarray(decoded)),
                "H&E review PNG does not preserve original decoded RGB",
            )
        he_manifest.append(
            {
                "alias": token,
                "image": png.name,
                "sha256": sha(png.read_bytes()),
                "dimensions_xy": list(dims),
                "nominal_micrometers_per_pixel": initial[
                    "author_nominal_micrometers_per_pixel"
                ],
            }
        )
        sidecar = {
            "alias": token,
            "geometry": geom,
            "mask_encoding": mask_info,
            "annotation_kind": "author tumor-group contour raster",
            "outside_mask": "unclassified",
        }
        if tumor is not None:
            mask_png = mask_dir / f"{token}.png"
            Image.fromarray(tumor.astype(np.uint8) * 255).save(mask_png)
            with Image.open(mask_png) as decoded_mask:
                require(
                    np.array_equal(tumor, np.asarray(decoded_mask) == 255),
                    "Mask review PNG does not preserve verified labels",
                )
            sidecar.update(mask=mask_png.name, mask_sha256=sha(mask_png.read_bytes()))
        write_json(mask_dir / f"{token}.json", sidecar)
        masks.append(
            {
                "alias": token,
                "context_sidecar": f"{token}.json",
                "sidecar_sha256": sha((mask_dir / f"{token}.json").read_bytes()),
            }
        )
        operator.append(
            {
                "alias": token,
                "case": scope["members_in_order"][pair - 1]["case"],
                "he_decoder": info,
                "mask_decoder": mask_info,
                "geometry": geom,
            }
        )
    write_json(
        he_dir / "manifest.json",
        {
            "stage": "H&E only",
            "coordinate_frame": initial["pixel_coordinate_frame"],
            "fields": he_manifest,
        },
    )
    write_json(
        mask_dir / "manifest.json",
        {
            "stage": "mask-backed context, separate from H&E-first review",
            "fields": masks,
        },
    )
    write_json(
        args.destination / "operator-binding.json",
        {
            "experiment": "E399",
            "scope_sha256": args.scope_sha256,
            "source_receipt_sha256": sha(receipt_raw),
            "he_manifest_sha256": sha((he_dir / "manifest.json").read_bytes()),
            "mask_manifest_sha256": sha((mask_dir / "manifest.json").read_bytes()),
            "pairs": operator,
        },
    )


def self_test():
    mask = np.array([[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=np.uint8)
    fixture = io.BytesIO()
    Image.fromarray(mask * 255).save(fixture, format="PNG")
    check, info = inspect_mask(fixture.getvalue(), (4, 3))
    require(
        info["binary_black_background_white_tumor_verified"]
        and np.array_equal(mask, check),
        "Binary-mask fixture did not round trip",
    )
    geometry = geometric_support((4, 3), 1.0, 2.0, check)
    require(
        geometry["intact_integer_support_placements"] == 6
        and geometry["placements_with_both_tumor_label_and_unclassified_pixels"] == 4,
        "Independent fixture geometry differs",
    )
    raster = io.BytesIO()
    Image.new("RGB", (4, 3)).save(raster, format="JPEG")
    require(
        inspect_image(raster.getvalue(), (4, 3))[0].shape == (3, 4, 3),
        "JPEG frame validation failed",
    )
    data = raster.getvalue()
    codec = zlib.compressobj(wbits=-15)
    deflated = codec.compress(data) + codec.flush()
    name = b"fixture.jpg"
    crc = zlib.crc32(data)
    envelope = (
        LOCAL.pack(
            b"PK\x03\x04", 20, 0, 8, 0, 0, crc, len(deflated), len(data), len(name), 0
        )
        + name
        + deflated
    )
    item = {
        "archive_envelope_bytes": len(envelope),
        "archive_member": name.decode(),
        "crc32": f"{crc:08x}",
        "compressed_bytes": len(deflated),
        "expanded_bytes": len(data),
    }
    require(
        expand_member(envelope, item) == data,
        "Synthetic archive member validation failed",
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    preflight = stages.add_parser("preflight")
    preflight.add_argument("--cache", type=Path, required=True)
    preflight.add_argument("--output", type=Path, required=True)
    pulling = stages.add_parser("acquire")
    packets = stages.add_parser("packet")
    for phase in (pulling, packets):
        phase.add_argument("--scope", type=Path, required=True)
        phase.add_argument("--scope-sha256", required=True)
        phase.add_argument("--destination", type=Path, required=True)
    packets.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "preflight":
        write_json(args.output, local_scope(args.cache))
    elif args.stage == "acquire":
        acquire(args)
    else:
        packet(args)


if __name__ == "__main__":
    main()
