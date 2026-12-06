"""Plan and acquire only the twelve sealed E418 native project H&E fields."""

import argparse
import hashlib
import http.client
import json
import os
import shutil
import stat
import struct
from io import BytesIO
from itertools import pairwise
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
from PIL import Image

from scripts.ml.acquire_e301_registered_control_overviews import (
    registration as anchor_registration,
)


E418_SHA = "b58cb7d06dc9d6d048b214154e45ad079ca2c99448226ba97b73c38a7608fe07"
HOST = "xopat.rationai.cloud.trusted.e-infra.cz"
PREFIX = "/wsi-service/v3"
GRID = 50
DIVISIONS = 7
MAX_NATIVE_AXIS = 1_344
PNG_ALLOWANCE = 65_536
FIRST = ("E305-control-for-E280", "low_epithelial_target")
SLOTS = {
    "E280": ("original-A", "original-B", "control-A", "control-B"),
    "E285": ("original-A", "original-B", "control-A", "control-B"),
    "E305-control-for-E280": ("low_epithelial_target", "high_epithelial_comparator"),
    "E305-control-for-E285": ("low_epithelial_target", "high_epithelial_comparator"),
}


class GateError(ValueError):
    """Report a transport or provenance gate without emitting protected identifiers."""


def require(condition, reason):
    if not condition:
        raise GateError(reason)


def encoded(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def read_private(path, expected=None, *, limit=None, digest_only=False):
    with os.fdopen(
        os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
    ) as stream:
        info = os.fstat(stream.fileno())
        require(
            stat.S_ISREG(info.st_mode)
            and info.st_uid == os.getuid()
            and stat.S_IMODE(info.st_mode) == 0o600,
            "Expected an owner-only regular artifact",
        )
        require(
            limit is None or info.st_size <= limit, "Private input exceeds its byte cap"
        )
        data = (
            hashlib.file_digest(stream, "sha256").hexdigest()
            if digest_only
            else stream.read()
        )
    require(
        expected is None or (data if digest_only else digest(data)) == expected,
        "Owner-private input digest changed",
    )
    return data


def write_private(path, data):
    with open(
        path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)
    ) as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def private_directory(path):
    info = path.stat(follow_symlinks=False)
    require(
        stat.S_ISDIR(info.st_mode)
        and info.st_uid == os.getuid()
        and stat.S_IMODE(info.st_mode) == 0o700,
        "Expected an owner-only staging directory",
    )


def split_grid(box):
    left, top, right, bottom = map(int, box)
    require(
        [left, top, right, bottom] == list(box)
        and min(left, top) >= 0
        and right > left
        and bottom > top
        and not any(value % GRID for value in (left, top, right, bottom)),
        "Native field bounds do not lie on the source 50 px lattice",
    )
    xs = [
        left + GRID * ((right - left) // GRID * i // DIVISIONS)
        for i in range(DIVISIONS + 1)
    ]
    ys = [
        top + GRID * ((bottom - top) // GRID * i // DIVISIONS)
        for i in range(DIVISIONS + 1)
    ]
    pieces = []
    for y0, y1 in pairwise(ys):
        for x0, x1 in pairwise(xs):
            width, height = x1 - x0, y1 - y0
            require(
                0 < width <= MAX_NATIVE_AXIS and 0 < height <= MAX_NATIVE_AXIS,
                "Subcrop exceeds the demonstrated native service envelope",
            )
            rgb = 3 * width * height
            pieces.append(
                {
                    "start_xy": [x0, y0],
                    "size_xy": [width, height],
                    "rgb_bytes": rgb,
                    "body_cap_bytes": rgb + PNG_ALLOWANCE,
                }
            )
    require(
        sum(piece["rgb_bytes"] for piece in pieces)
        == 3 * (right - left) * (bottom - top),
        "Native partition does not exactly cover the full field once",
    )
    return pieces


def budget(fields):
    return {
        "fields": len(fields),
        "requests": sum(len(field["pieces"]) for field in fields),
        "compressed_body_cap_bytes": sum(
            piece["body_cap_bytes"] for field in fields for piece in field["pieces"]
        ),
        "decoded_rgb_bytes": sum(
            piece["rgb_bytes"] for field in fields for piece in field["pieces"]
        ),
    }


def plan_from_e418(manifest):
    source = json.loads(read_private(manifest, E418_SHA, limit=1_000_000))
    require(
        source["experiment"] == "E418" and set(source["cases"]) == set(SLOTS),
        "Original E418 scope changed",
    )
    order = [
        FIRST,
        *(
            (case, field)
            for case, fields in SLOTS.items()
            for field in fields
            if (case, field) != FIRST
        ),
    ]
    fields = []
    for index, (case, role) in enumerate(order, 1):
        parent = source["cases"][case]
        (row,) = [data for data in parent["fields"] if data["field"] == role]
        box = row["required_grid_aligned_l0_xyxy"]
        extent = parent["source_extent_l0_xy"]
        locator = parent["source_locator"].removeprefix("/mnt/")
        historical_path = Path(row["l2_crop_path"])
        if "original_case_slot" in parent:
            slot = parent["original_case_slot"]
            metadata = historical_path.parents[2] / "metadata" / f"metadata-{slot}.json"
        else:
            metadata = historical_path.parents[1] / "metadata.private.json"
        require(
            all(a <= b for a, b in zip(box[2:], extent, strict=True))
            and all(part not in ("", ".", "..") for part in locator.split("/"))
            and not any(c in locator for c in ("\r", "\n", "\x00", "?", "#")),
            "Original native request is out of source bounds or has an invalid locator",
        )
        fields.append(
            {
                **row,
                "field_id": f"F{index:02}",
                "case": case,
                "source_locator": locator,
                "source_metadata_path": str(metadata),
                "source_metadata_sha256": parent["source_metadata_sha256"],
                "source_extent_l0_xy": extent,
                "original_mask_geometry_sha256": parent[
                    "original_mask_geometry_sha256"
                ],
                "pieces": split_grid(box),
            }
        )
    require(
        bool(fields[0]["l0_anchor_path"]),
        "Prospective first field lacks a local native anchor",
    )
    whole = budget(fields)
    require(
        whole
        == {
            "fields": 12,
            "requests": 588,
            "compressed_body_cap_bytes": 2_513_595_168,
            "decoded_rgb_bytes": 2_475_060_000,
        },
        "Full E418 experiment budget changed",
    )
    return {
        "experiment": "E420",
        "e418_plan_sha256": E418_SHA,
        "fields": fields,
        "stages": {
            "first": budget(fields[:1]),
            "remaining": budget(fields[1:]),
            "whole": whole,
        },
    }


def inspect_png(payload, extent):
    width, height = extent
    require(
        len(payload) >= 45
        and payload[:8] == b"\x89PNG\r\n\x1a\n"
        and payload[8:16] == b"\x00\x00\x00\rIHDR",
        "Response is missing a valid PNG header",
    )
    w, h, depth, kind, compression, filter_method, interlace = struct.unpack(
        ">IIBBBBB", payload[16:29]
    )
    require(
        (w, h) == (width, height)
        and depth == 8
        and kind in (2, 6)
        and (compression, filter_method, interlace) == (0, 0, 0),
        "PNG extent, bit depth or color encoding changed",
    )
    require(
        payload[-12:] == b"\x00\x00\x00\x00IEND\xaeB\x60\x82",
        "PNG is incomplete or has unexpected trailing bytes",
    )


def decode_png(payload, extent):
    inspect_png(payload, extent)
    with Image.open(BytesIO(payload), formats=["PNG"]) as image:
        image.verify()
    with Image.open(BytesIO(payload), formats=["PNG"]) as image:
        require(image.mode in ("RGB", "RGBA"), "Unexpected native optical image mode")
        if image.mode == "RGBA":
            require(
                image.getchannel("A").getextrema() == (255, 255),
                "Native PNG contains nonopaque source pixels",
            )
        rgb = np.asarray(image.convert("RGB"))
    require(
        rgb.dtype == np.uint8 and rgb.nbytes == 3 * extent[0] * extent[1],
        "Decoded native RGB budget changed",
    )
    return rgb


def single_header(response, name):
    values = [
        value.strip() for key, value in response.getheaders() if key.lower() == name
    ]
    require(len(values) <= 1, "Response repeated a protected HTTP header")
    return values[0] if values else None


def gate_headers(response, cap):
    require(response.status == 200, "The exact endpoint returned a non-200 response")
    require(
        single_header(response, "content-encoding") in (None, "identity")
        and single_header(response, "transfer-encoding") is None
        and single_header(response, "content-range") is None
        and single_header(response, "location") is None,
        "Unexpected response transport framing or redirect metadata",
    )
    mime = single_header(response, "content-type")
    length = single_header(response, "content-length")
    require(
        mime is not None
        and mime.split(";", 1)[0].lower() == "image/png"
        and length is not None
        and length.isascii()
        and length.isdecimal()
        and 0 < int(length) <= cap,
        "The exact endpoint did not return a bounded PNG body declaration",
    )
    return int(length)


def fetch(piece, locator, connect=http.client.HTTPSConnection):
    x, y = piece["start_xy"]
    width, height = piece["size_xy"]
    route = f"{PREFIX}/slides/region/level/0/start/{x}/{y}/size/{width}/{height}"
    query = urlencode({"slide_id": locator, "image_format": "png"})
    connection = connect(HOST, 443, timeout=24)
    try:
        connection.request(
            "GET",
            f"{route}?{query}",
            headers={
                "Accept": "image/png",
                "Accept-Encoding": "identity",
                "Connection": "close",
            },
        )
        response = connection.getresponse()
        size = gate_headers(response, piece["body_cap_bytes"])
        payload = response.read(size)
        require(len(payload) == size, "Bounded PNG response was truncated")
    except (OSError, http.client.HTTPException):
        raise GateError(
            "Exact source transport closed before the response validated"
        ) from None
    finally:
        connection.close()
    return payload


def read_registered_source(field, name, size):
    raw = read_private(
        Path(field[f"{name}_path"]), field[f"{name}_sha256"], limit=15_000_000
    )
    return decode_png(raw, size)


def paste_piece(raster, field, piece, pixels):
    field_x, field_y, _, _ = field["required_grid_aligned_l0_xyxy"]
    x, y = piece["start_xy"]
    width, height = piece["size_xy"]
    raster[y - field_y : y - field_y + height, x - field_x : x - field_x + width] = (
        pixels
    )


def l2_projection(raster, box, field_start):
    left, top, right, bottom = box
    field_x, field_y = field_start
    width, height = right - left, bottom - top
    projected = np.empty((height, width), dtype=np.uint8)
    for first in range(0, height, 128):
        stop = min(first + 128, height)
        chunk = raster[
            4 * (top + first) - field_y : 4 * (top + stop) - field_y,
            4 * left - field_x : 4 * right - field_x,
        ]
        projected[first:stop] = np.asarray(
            Image.fromarray(chunk)
            .resize((width, stop - first), Image.Resampling.BOX)
            .convert("L")
        )
    return projected


def best_l2_registration(projected, registered):
    require(
        projected.shape == registered.shape,
        "Projected and historical raster extents differ",
    )
    height, width = projected.shape
    margin, step = 4, 4
    reference = projected[
        margin : height - margin : step, margin : width - margin : step
    ]
    reference = reference.astype(float).ravel()
    require(reference.std() >= 5, "Full field has insufficient registration texture")
    reference -= reference.mean()
    norm = float(np.sqrt(np.sum(reference**2)))
    candidates = []
    for dy in range(-margin, margin + 1):
        for dx in range(-margin, margin + 1):
            view = registered[
                margin + dy : height - margin + dy : step,
                margin + dx : width - margin + dx : step,
            ]
            compare = view.astype(float).ravel()
            compare -= compare.mean()
            denominator = norm * float(np.sqrt(np.sum(compare**2)))
            if denominator:
                score = float(np.sum(reference * compare) / denominator)
                candidates.append((score, -max(abs(dx), abs(dy))))
    require(bool(candidates), "Historical whole field has no registration texture")
    correlation, neg_shift = max(candidates)
    shift = -neg_shift
    require(
        correlation >= 0.90 and shift <= 2, "Full field L0-to-L2 registration failed"
    )
    return correlation, shift


def verify_registration(raster, field):
    box = field["historical_outward_rounded_l2_xyxy"]
    left, top, right, bottom = box
    x, y = field["required_grid_aligned_l0_xyxy"][:2]
    historic = read_registered_source(field, "l2_crop", (right - left, bottom - top))
    downsampled = l2_projection(raster, box, (x, y))
    correlation, shift = best_l2_registration(
        downsampled, np.asarray(Image.fromarray(historic).convert("L"))
    )
    x0, y0, x1, y1 = field["historical_l0_anchor_xyxy"]
    recovered = raster[y0 - y : y1 - y, x0 - x : x1 - x]
    require(
        recovered.shape == (512, 512, 3),
        "Original anchor exceeds recovered native field",
    )
    fitted_anchor = anchor_registration(
        Image.fromarray(historic),
        Image.fromarray(recovered),
        {
            "factor": 4,
            "anchor_expected_crop_xy": [round(x0 / 4 - left), round(y0 / 4 - top)],
        },
    )
    anchor_verified = field["l0_anchor_path"] is not None
    if anchor_verified:
        independent = read_registered_source(field, "l0_anchor", (512, 512))
        require(
            np.array_equal(independent, recovered),
            "Recovered pixels differ from the independently retained historical native anchor",
        )
    return {
        "correlation": correlation,
        "max_abs_shift_l2_pixels": shift,
        "local_anchor_correlation": fitted_anchor["correlation"],
        "local_anchor_max_abs_shift_l2_pixels": fitted_anchor[
            "max_abs_shift_level2_px"
        ],
        "retained_l0_anchor_verified": anchor_verified,
    }


def preflight_fields(fields):
    for field in fields:
        (metadata,) = json.loads(
            read_private(
                Path(field["source_metadata_path"]),
                field["source_metadata_sha256"],
                limit=16_000,
            )
        )
        require(
            metadata["id"].removeprefix("/mnt/") == field["source_locator"]
            and [metadata["extent"][axis] for axis in "xy"]
            == field["source_extent_l0_xy"]
            and metadata["levels"][0]["downsample_factor"] == 1
            and metadata["levels"][2]["downsample_factor"] == 4
            and all(
                abs(metadata["pixel_size_nm"][axis] / 1000 - pitch) <= 1e-10
                for axis, pitch in zip("xy", field["native_pitch_um_xy"], strict=True)
            ),
            "Original provider metadata, identity, extent or pitch differs",
        )
        left, top, right, bottom = field["historical_outward_rounded_l2_xyxy"]
        read_registered_source(field, "l2_crop", (right - left, bottom - top))
        if field["l0_anchor_path"] is not None:
            read_registered_source(field, "l0_anchor", (512, 512))


def acquire_field(field, stage_dir, counters):
    ident = field["field_id"]
    left, top, right, bottom = field["required_grid_aligned_l0_xyxy"]
    shape = (bottom - top, right - left, 3)
    path = stage_dir / f"{ident}.rgb.partial.npy"
    raster = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=shape)
    pieces = []
    for piece in field["pieces"]:
        counters["attempted_requests"] += 1
        raw = fetch(piece, field["source_locator"])
        counters["declared_body_bytes_read"] += len(raw)
        pixels = decode_png(raw, piece["size_xy"])
        paste_piece(raster, field, piece, pixels)
        counters["verified_responses"] += 1
        pieces.append({"bytes": len(raw), "sha256": digest(raw)})
    raster.flush()
    registration = verify_registration(raster, field)
    del raster
    canonical = stage_dir / f"{ident}.rgb.npy"
    path.rename(canonical)
    record = {
        "field_id": ident,
        "case": field["case"],
        "field": field["field"],
        "source_locator": field["source_locator"],
        "source_metadata_sha256": field["source_metadata_sha256"],
        "original_mask_geometry_sha256": field["original_mask_geometry_sha256"],
        "canonical_l0_xyxy": field["required_grid_aligned_l0_xyxy"],
        "canonical_rgb_npy_path": str(canonical),
        "canonical_rgb_sha256": read_private(canonical, digest_only=True),
        "canonical_rgb_shape_yx3": list(shape),
        "registration": registration,
        "piece_responses_in_locked_row_order": pieces,
    }
    write_private(stage_dir / f"{ident}.receipt.private.json", encoded(record))
    return record


def verified_first(root, sha, plan_sha, first):
    prior = json.loads(
        read_private(root / "first/receipt.private.json", sha, limit=100_000)
    )
    require(
        prior["status"] == "verified"
        and prior["experiment"] == "E420"
        and prior["e418_plan_sha256"] == E418_SHA
        and prior["e420_request_plan_sha256"] == plan_sha
        and len(prior["fields"]) == 1
        and prior["counters"]["verified_responses"] == DIVISIONS**2,
        "Continuation requires the verified prospective first field",
    )
    record = prior["fields"][0]
    require(
        record["field_id"] == first["field_id"]
        and record["source_locator"] == first["source_locator"]
        and record["source_metadata_sha256"] == first["source_metadata_sha256"]
        and record["canonical_l0_xyxy"] == first["required_grid_aligned_l0_xyxy"]
        and record["registration"]["retained_l0_anchor_verified"]
        and record["registration"]["correlation"] >= 0.90
        and record["registration"]["max_abs_shift_l2_pixels"] <= 2,
        "Previously sealed first field did not prove native geometry",
    )
    canonical = root / "first" / f"{first['field_id']}.rgb.npy"
    require(
        str(canonical) == record["canonical_rgb_npy_path"],
        "First scoped output path changed",
    )
    read_private(canonical, record["canonical_rgb_sha256"], digest_only=True)
    return record


def run(stage, root, plan, plan_sha, first_sha):
    private_directory(root)
    if stage == "first":
        require(first_sha is None, "First pass takes no prior first receipt")
        prior, fields = [], plan["fields"][:1]
    else:
        require(
            first_sha is not None and len(first_sha) == 64,
            "Remaining pass must pin the first registered field receipt",
        )
        prior = [verified_first(root, first_sha, plan_sha, plan["fields"][0])]
        fields = plan["fields"][1:]
    preflight_fields(fields)
    limits = plan["stages"][stage]
    require(
        shutil.disk_usage(root).free >= limits["decoded_rgb_bytes"] + 256_000_000,
        "Scoped owner-private staging has insufficient free space",
    )
    stage_dir = root / stage
    stage_dir.mkdir(mode=0o700, exist_ok=False)
    counters = {
        "attempted_requests": 0,
        "verified_responses": 0,
        "declared_body_bytes_read": 0,
    }
    records = []
    receipt = {
        "experiment": "E420",
        "e418_plan_sha256": E418_SHA,
        "e420_request_plan_sha256": plan_sha,
        "stage": stage,
        "scope": limits,
    }
    try:
        for field in fields:
            records.append(acquire_field(field, stage_dir, counters))
        require(
            counters["attempted_requests"]
            == counters["verified_responses"]
            == limits["requests"]
            and counters["declared_body_bytes_read"]
            <= limits["compressed_body_cap_bytes"],
            "Completed transport ledger exceeds the scope",
        )
    except (OSError, ValueError, SyntaxError, KeyboardInterrupt):
        write_private(
            stage_dir / "terminal.private.json",
            encoded(
                {
                    **receipt,
                    "status": "stopped",
                    "counters": counters,
                    "verified_fields_before_stop": len(records),
                }
            ),
        )
        for partial in stage_dir.glob("*.partial.npy"):
            partial.unlink()
        raise GateError(
            "Acquisition stopped at the first failed bound or registration gate"
        ) from None
    complete = {
        **receipt,
        "status": "verified",
        "fields": records,
        "counters": counters,
    }
    write_private(stage_dir / "receipt.private.json", encoded(complete))
    if stage == "remaining":
        write_private(
            root / "handoff.private.json",
            encoded(
                {
                    "experiment": "E420",
                    "e418_plan_sha256": E418_SHA,
                    "e420_request_plan_sha256": plan_sha,
                    "fields": prior + records,
                }
            ),
        )
    print(
        json.dumps(
            {
                **receipt,
                "status": "verified",
                "counters": counters,
                "stage_receipt_sha256": digest(encoded(complete)),
            },
            sort_keys=True,
        )
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "first", "remaining"))
    parser.add_argument("--e418-manifest", type=Path, required=True)
    parser.add_argument("--private-plan", type=Path, required=True)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--first-sha256")
    parser.add_argument("--stage-root", type=Path)
    args = parser.parse_args()
    try:
        plan = plan_from_e418(args.e418_manifest)
        body = encoded(plan)
        plan_sha = digest(body)
        if args.stage == "plan":
            private_directory(args.private_plan.parent)
            preflight_fields(plan["fields"])
            write_private(args.private_plan, body)
            print(
                json.dumps(
                    {"plan_sha256": plan_sha, "stages": plan["stages"]}, sort_keys=True
                )
            )
        else:
            require(
                args.stage_root is not None and args.plan_sha256 == plan_sha,
                "Acquisition requires the exact reviewed owner-private plan digest and stage root",
            )
            require(
                read_private(args.private_plan, plan_sha, limit=1_000_000) == body,
                "The stored scope differs from the E418-derived frozen scope",
            )
            run(
                args.stage,
                args.stage_root.resolve(strict=True),
                plan,
                plan_sha,
                args.first_sha256,
            )
    except GateError as error:
        parser.exit(1, f"{error}\n")
    except (OSError, ValueError, KeyError):
        parser.exit(
            1, "Protected input, staging or bounded acquisition could not be verified\n"
        )


if __name__ == "__main__":
    main()
