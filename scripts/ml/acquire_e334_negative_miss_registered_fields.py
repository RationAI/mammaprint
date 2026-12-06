"""Capture the two fixed E331 miss windows after exact metadata verification."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import stat
import tempfile
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.ml import acquire_e301_registered_control_overviews as prior


PLAN_SHA = "f46e50905d3846cf1716e3137d1c030eca31f211d12421cd784a8338b8a200e0"
GEOMETRY_SHA = "921c27ad480c6184737f4a7d1976ae46d626282fe116f7180988cd0d22bc4ea9"
E301_WORKER_SHA = "0dbfa6abf1113c6b2f10e4d401d2213e93c22ec7db3661e11a370ab463bcb2ef"
AUTHORIZED = {"metadata": (1, 16_000), "pixels": (4, 30_000_000)}
check = prior.check
encode = prior.encoded
digest = prior.digest


def private_json(path, expected):
    raw = prior.read_private(path)
    check(digest(raw) == expected, "Protected request digest differs")
    return json.loads(raw)


def scope(plan_path, geometry_path):
    check(
        digest(Path(prior.__file__).read_bytes()) == E301_WORKER_SHA,
        "Expected the exact E301 implementation",
    )
    plan = private_json(plan_path, PLAN_SHA)
    geometry = private_json(geometry_path, GEOMETRY_SHA)
    check(
        plan["experiment"] == geometry["experiment"] == "E331"
        and plan["prior_geometry_request_sha256"] == GEOMETRY_SHA
        and plan["secure_origin"] == prior.BASE
        and plan["registration_gate"]
        == {"minimum_correlation": 0.90, "maximum_shift_l2_pixels": 2}
        and len(geometry["matched_control_requests"]) == 1,
        "Expected the single exact E331 registered-slide plan",
    )
    (slide,) = geometry["matched_control_requests"]
    locator = slide["private_original_wsi_locator"]
    check(
        locator.startswith("/mnt/") and len(slide["fields"]) == 2,
        "Expected exactly two original fields",
    )
    check(
        plan["metadata"]
        == {
            "route": "/files/info",
            "query": {"paths": locator.removeprefix("/mnt/")},
            "body_cap": prior.METADATA_CAP,
        },
        "Metadata endpoint differs from the original locator",
    )
    return plan, slide


def qualified_metadata(plan, slide, metadata):
    source = slide["private_original_wsi_locator"].removeprefix("/mnt/")
    pitch = slide["original_l2_mpp_xy"]
    l0, l2, factor = prior.metadata_geometry(metadata, source, pitch)
    check(
        factor
        == slide["stored_native_l2_downsample"]
        == plan["local_expected_l2_factor"]
        and l2.tolist() == slide["stored_l2_extent_xy"],
        "Delivered native factor or archive L2 extent differs",
    )
    derived_operations = []
    internal_fields = []
    for i, f in enumerate(slide["fields"], 1):
        boxes = prior.field_boxes(f, pitch, l0, l2, factor)
        internal_fields.append(
            {"ordinal": i, "role": f["role"], "factor": factor, **boxes}
        )
        kinds = (
            (
                "L2_crop",
                2,
                boxes["crop_start_xy"],
                boxes["crop_size_xy"],
                prior.CROP_CAP,
            ),
            (
                "L0_anchor",
                0,
                boxes["anchor_l0_start_xy"],
                [prior.ANCHOR_SIZE, prior.ANCHOR_SIZE],
                prior.ANCHOR_CAP,
            ),
        )
        for kind, level, origin, size, cap in kinds:
            x, y = origin
            width, height = size
            derived_operations.append(
                {
                    "within_slide_ordinal": i,
                    "role_for_operator_only": f["role"],
                    "kind": kind,
                    "route": f"/slides/region/level/{level}/start/{x}/{y}/size/{width}/{height}",
                    "query": {"slide_id": source, "image_format": "png"},
                    "expected_png_dimensions": size,
                    "body_cap": cap,
                }
            )
    check(
        derived_operations == plan["conditional_pixel_routes"],
        "Live metadata changed a fixed region request",
    )
    check(
        sum(r["body_cap"] for r in derived_operations) == AUTHORIZED["pixels"][1],
        "Pixel response cap changed",
    )
    (box_a, box_b) = internal_fields
    origins = np.asarray([f["crop_start_xy"] for f in (box_a, box_b)])
    ends = origins + np.asarray([f["crop_size_xy"] for f in (box_a, box_b)])
    check(
        np.any(ends[0] <= origins[1]) or np.any(ends[1] <= origins[0]),
        "Rounded native fields are no longer disjoint",
    )
    return {
        "experiment": "E334",
        "request_sha256": PLAN_SHA,
        "geometry_request_sha256": GEOMETRY_SHA,
        "verified_source_metadata_sha256": digest(metadata),
        "factor": factor,
        "native_l0_extent_xy": l0.tolist(),
        "native_l2_extent_xy": l2.tolist(),
        "fixed_fields": internal_fields,
        "pixel_operations": derived_operations,
    }


def verify_stage_dir(path):
    info = path.lstat()
    check(
        stat.S_ISDIR(info.st_mode)
        and info.st_uid == os.getuid()
        and stat.S_IMODE(info.st_mode) == 0o700,
        "Expected a mode-0700 owner-private staging directory",
    )


def metadata_only(plan, slide, budget, directory):
    request = plan["metadata"]
    body = budget.get(request["route"], request["query"], request["body_cap"])
    qualified = encode(qualified_metadata(plan, slide, body))
    prior.private_write(directory / "metadata-1.private.json", body)
    prior.private_write(directory / "crop-plan.private.json", qualified)
    return {
        "stage": "metadata",
        "request_sha256": PLAN_SHA,
        "metadata_plan_sha256": digest(qualified),
        "source_identity_l2_pitch_both_extents_and_exact_routes_verified": True,
        "exact_archive_l2_extent_and_factor_match": True,
        "locked_fields": 2,
        "locked_anchor_count": 2,
        **budget.receipt(),
    }


def reader_png(rgb):
    native = np.asarray(rgb)
    out = BytesIO()
    Image.fromarray(native).save(out, format="PNG")
    body = out.getvalue()
    with Image.open(BytesIO(body), formats=["PNG"]) as copied:
        check(
            copied.mode == "RGB"
            and np.array_equal(np.asarray(copied), native)
            and not copied.info,
            "Reader image was not a lossless clean RGB view",
        )
    return body


def pixels(plan, slide, budget, directory, metadata_dir, expected_sha):
    verify_stage_dir(metadata_dir)
    prepared = prior.read_private(metadata_dir / "crop-plan.private.json")
    metadata = prior.read_private(metadata_dir / "metadata-1.private.json")
    computed = qualified_metadata(plan, slide, metadata)
    check(
        digest(prepared) == expected_sha and prepared == encode(computed),
        "Verified exact metadata plan did not replay",
    )
    reader = directory / "blind-reader"
    reader.mkdir(mode=0o700)
    cache = directory / "registered-cache.private"
    cache.mkdir(mode=0o700)
    order = computed["fixed_fields"].copy()
    secrets.SystemRandom().shuffle(order)
    records, operator = [], []
    source = slide["private_original_wsi_locator"].removeprefix("/mnt/")
    for alias, field in zip(("field-P", "field-W"), order, strict=True):
        crop, rgb = prior.region(
            budget,
            source,
            2,
            field["crop_start_xy"],
            field["crop_size_xy"],
            prior.CROP_CAP,
        )
        anchor, rgb0 = prior.region(
            budget,
            source,
            0,
            field["anchor_l0_start_xy"],
            [prior.ANCHOR_SIZE, prior.ANCHOR_SIZE],
            prior.ANCHOR_CAP,
        )
        match = prior.registration(rgb, rgb0, field)
        clean = reader_png(rgb)
        prior.private_write(cache / f"{alias}-crop.png", crop)
        prior.private_write(cache / f"{alias}-anchor.png", anchor)
        prior.private_write(reader / f"{alias}.png", clean)
        operator.append(
            {"alias": alias, "role": field["role"], "frozen_ordinal": field["ordinal"]}
        )
        records.append(
            {
                "alias": alias,
                "l2_dims_px": field["crop_size_xy"],
                "crop_bytes": len(crop),
                "native_crop_sha256": digest(crop),
                "anchor_bytes": len(anchor),
                "anchor_sha256": digest(anchor),
                "reader_rgb_copy_sha256": digest(clean),
                **match,
            }
        )
    prior.private_write(directory / "role-join.private.json", encode(operator))
    return {
        "stage": "pixels",
        "request_sha256": PLAN_SHA,
        "metadata_plan_sha256": expected_sha,
        "registered_fields": len(records),
        "registered_anchors": len(records),
        "fields": records,
        "whole_slide_transferred": False,
        **budget.receipt(),
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=tuple(AUTHORIZED), required=True)
    for name in ("request", "geometry", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--metadata-dir", type=Path)
    parser.add_argument("--metadata-plan-sha256")
    parser.add_argument("--authorized-count", type=int, required=True)
    parser.add_argument("--authorized-bytes", type=int, required=True)
    args = parser.parse_args()
    caps = AUTHORIZED[args.stage]
    budget = prior.TransferBudget(*caps)
    try:
        check(
            (args.authorized_count, args.authorized_bytes) == caps,
            "Exact authorized stage caps are required",
        )
        verify_stage_dir(args.output.parent)
        check(
            not args.output.exists() and not args.output.is_symlink(),
            "Choose a new private stage destination",
        )
        has_metadata = (
            args.metadata_dir is not None and args.metadata_plan_sha256 is not None
        )
        check(
            (args.stage == "pixels" and has_metadata)
            or (
                args.stage == "metadata"
                and args.metadata_dir is None
                and args.metadata_plan_sha256 is None
            ),
            "Pixels require the exact verified metadata plan",
        )
        plan, slide = scope(args.request, args.geometry)
        with tempfile.TemporaryDirectory(
            dir=args.output.parent, prefix=".e334-pending-"
        ) as stage:
            directory = Path(stage) / "complete"
            directory.mkdir(mode=0o700)
            if args.stage == "metadata":
                receipt = metadata_only(plan, slide, budget, directory)
            else:
                receipt = pixels(
                    plan,
                    slide,
                    budget,
                    directory,
                    args.metadata_dir,
                    args.metadata_plan_sha256,
                )
            check(
                budget.accepted == caps[0],
                "Not every exact scoped request was accepted",
            )
            prior.private_write(directory / "receipt.json", encode(receipt))
            directory.rename(args.output)
    except (Exception, KeyboardInterrupt) as error:
        # Exceptions can contain protected identifiers, so report only safe status.
        print(
            json.dumps(
                {
                    "stage": args.stage,
                    "error_type": type(error).__name__,
                    **budget.receipt(),
                }
            )
        )
        return 1
    print(json.dumps(receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
