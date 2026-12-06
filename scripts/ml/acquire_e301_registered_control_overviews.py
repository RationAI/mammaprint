"""Verify E300 source metadata or acquire its four exact registered H&E crops."""

import argparse
import json
import os
import secrets
import stat
import subprocess
import tempfile
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
from PIL import Image


BASE = "https://xopat.rationai.cloud.trusted.e-infra.cz/wsi-service/v3"
REQUEST_SHA = "1df26d8c22cdf050266a4e1f68ee9029f35cc2c59ed8017cc983509b1ad5ca33"
METADATA_CAP = 16_000
CROP_CAP = 14_000_000
ANCHOR_CAP = 1_000_000
ANCHOR_SIZE = 512


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(payload):
    return sha256(payload).hexdigest()


def encoded(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def read_private(path):
    with os.fdopen(
        os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
    ) as f:
        info = os.fstat(f.fileno())
        check(
            stat.S_ISREG(info.st_mode)
            and info.st_uid == os.getuid()
            and stat.S_IMODE(info.st_mode) == 0o600,
            "Input file must be regular and owner-only",
        )
        return f.read()


def private_write(path, data):
    with open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def frozen_request(path):
    body = read_private(path)
    check(digest(body) == REQUEST_SHA, "E300 owner-private request digest differs")
    data = json.loads(body)
    controls = data["matched_control_requests"]
    check(
        data["experiment"] == "E300"
        and len(controls) == 2
        and [row["control_slot"] for row in controls] == [1, 2]
        and len({row["private_original_wsi_locator"] for row in controls}) == 2,
        "Expected the two exact E300 control locators",
    )
    for row in controls:
        check(
            row["private_original_wsi_locator"].startswith("/mnt/")
            and {field["role"] for field in row["fields"]}
            == {"low_epithelial_target", "high_epithelial_comparator"}
            and len(row["fields"]) == 2,
            "Invalid protected field binding",
        )
    return controls


class TransferBudget:
    def __init__(self, count, size):
        self.count_cap = count
        self.byte_cap = size
        self.attempted = self.reserved = self.accepted = self.bytes = 0

    def get(self, route, query, limit):
        check(
            self.attempted < self.count_cap and self.reserved + limit <= self.byte_cap,
            "Requested operation exceeds its locked byte or request scope",
        )
        self.attempted += 1
        self.reserved += limit
        response = subprocess.run(
            [
                "/usr/bin/curl",
                "--disable",
                "--fail",
                "--silent",
                "--proto",
                "=https",
                "--connect-timeout",
                "6",
                "--max-time",
                "24",
                "--max-filesize",
                str(limit),
                "--write-out",
                "%{http_code}",
                f"{BASE}{route}?{urlencode(query)}",
            ],
            capture_output=True,
            check=False,
        )
        check(
            response.returncode == 0 and response.stdout[-3:] == b"200",
            f"Bounded xOpat request failed (curl {response.returncode})",
        )
        payload = response.stdout[:-3]
        check(
            0 < len(payload) <= limit,
            "Bounded xOpat response has unexpected byte count",
        )
        self.accepted += 1
        self.bytes += len(payload)
        return payload

    def receipt(self):
        return {
            "request_cap": self.count_cap,
            "byte_cap": self.byte_cap,
            "attempted_requests": self.attempted,
            "accepted_responses": self.accepted,
            "accepted_bytes": self.bytes,
        }


def dimensions(row):
    result = np.asarray([row[a] for a in ("x", "y")])
    check(
        np.issubdtype(result.dtype, np.integer) and np.all(result > 0),
        "Unexpected native image dimensions",
    )
    return result


def metadata_geometry(response, asset, expected_pitch):
    (metadata,) = json.loads(response)
    check(
        metadata["id"] == asset,
        "Source image identifier did not match the exact request",
    )
    levels = metadata["levels"]
    check(
        len(levels) == metadata["num_levels"] and len(levels) > 2,
        "Source pyramid does not expose its original level 2",
    )
    l0 = dimensions(metadata["extent"])
    l2 = dimensions(levels[2]["extent"])
    factor = float(levels[2]["downsample_factor"])
    check(
        factor > 1
        and np.isfinite(factor)
        and np.array_equal(l0, dimensions(levels[0]["extent"]))
        and float(levels[0]["downsample_factor"]) == 1
        and np.all(np.abs(l0 / factor - l2) < 1),
        "Source level extents do not support the delivered L0-to-L2 scale",
    )
    mpp0 = (
        np.asarray([metadata["pixel_size_nm"][axis] for axis in ("x", "y")], float)
        / 1000
    )
    mpp2 = mpp0 * factor
    check(
        np.all(np.isfinite(mpp0) & (mpp0 > 0))
        and np.allclose(mpp2, expected_pitch, rtol=0, atol=1e-8),
        "Source physical spacing differs from the original E300 baseline",
    )
    return l0, l2, factor


def field_boxes(field, pitch, l0, l2, factor):
    center = np.asarray(field["protected_native_l2_center_xy"])
    original_bounds = np.asarray(field["protected_native_l2_continuous_bounds_xyxy"])
    half = 1_000 / np.asarray(pitch)
    check(
        np.allclose(
            original_bounds, np.r_[center - half, center + half], rtol=0, atol=1e-8
        ),
        "Frozen field is not the exact center and 2 mm extent",
    )
    cropped = np.r_[np.floor(original_bounds[:2]), np.ceil(original_bounds[2:])].astype(
        int
    )
    check(
        np.array_equal(cropped, field["protected_native_l2_outward_request_xyxy"])
        and np.all(cropped[:2] >= 0)
        and np.all(cropped[2:] <= l2)
        and np.all(cropped[2:] > cropped[:2]),
        "Frozen L2 crop does not fit the delivered source extent",
    )
    spec = field["registered_companion_anchor"]
    check(
        spec["pyramid_level"] == 0
        and spec["size_xy"] == [ANCHOR_SIZE, ANCHOR_SIZE]
        and spec["minimum_correlation"] == 0.90
        and spec["maximum_shift_l2_px"] == 2,
        "Unexpected anchor verification contract",
    )
    anchor = np.rint(center * factor).astype(int) - ANCHOR_SIZE // 2
    expected = np.rint(anchor / factor - cropped[:2]).astype(int)
    footprint = round(ANCHOR_SIZE / factor)
    check(
        np.all(anchor >= 0)
        and np.all(anchor + ANCHOR_SIZE <= l0)
        and footprint > 0
        and np.all(expected >= 4)
        and np.all(expected + footprint + 4 <= cropped[2:] - cropped[:2]),
        "Centered anchor or registration search exceeds the matched crop extent",
    )
    return {
        "crop_start_xy": cropped[:2].tolist(),
        "crop_size_xy": (cropped[2:] - cropped[:2]).tolist(),
        "anchor_l0_start_xy": anchor.tolist(),
        "anchor_expected_crop_xy": expected.tolist(),
    }


def plan_fields(controls, bodies):
    plan = []
    geometry = []
    for row, body in zip(controls, bodies, strict=True):
        asset = row["private_original_wsi_locator"].removeprefix("/mnt/")
        pitch = row["original_l2_mpp_xy"]
        l0, l2, factor = metadata_geometry(body, asset, pitch)
        geometry.append(
            {
                "original_l2_pitch_match": True,
                "source_extent_verified": True,
                "l0_to_l2_reported_factor": factor,
                "metadata_sha256": digest(body),
            }
        )
        for field in row["fields"]:
            plan.append(
                {
                    "control_slot": row["control_slot"],
                    "role": field["role"],
                    "source": asset,
                    "factor": factor,
                    "mpp_xy": pitch,
                    **field_boxes(field, pitch, l0, l2, factor),
                }
            )
    check(len(plan) == 4, "Expected four unchanged fields")
    return plan, geometry


def metadata_stage(controls, budget, directory):
    bodies = [
        budget.get(
            "/files/info",
            {"paths": row["private_original_wsi_locator"].removeprefix("/mnt/")},
            METADATA_CAP,
        )
        for row in controls
    ]
    plan, geometry = plan_fields(controls, bodies)
    for i, body in enumerate(bodies, start=1):
        private_write(directory / f"metadata-{i}.json", body)
    prepared = encoded(
        {"request_sha256": REQUEST_SHA, "geometry": geometry, "fields": plan}
    )
    private_write(directory / "crop-plan.private.json", prepared)
    return {
        "stage": "metadata",
        "request_sha256": REQUEST_SHA,
        "sources_verified": len(geometry),
        "frozen_fields_verified": len(plan),
        "exact_source_identifier_and_l2_pitch_verified": True,
        "exact_delivered_l0_and_l2_extents_verified": True,
        "metadata_bundle_sha256": digest(prepared),
        **budget.receipt(),
    }


def region(budget, asset, level, origin, size, limit):
    left, top = origin
    width, height = size
    raw = budget.get(
        f"/slides/region/level/{level}/start/{left}/{top}/size/{width}/{height}",
        {"slide_id": asset, "image_format": "png"},
        limit,
    )
    with Image.open(BytesIO(raw), formats=["PNG"]) as image:
        check(
            image.format == "PNG" and image.size == (width, height),
            "Service returned an unexpected pixel extent or format",
        )
        return raw, image.convert("RGB")


def registration(crop, anchor, field):
    width = round(ANCHOR_SIZE / field["factor"])
    texture = np.asarray(
        anchor.resize((width, width), Image.Resampling.BOX), dtype=float
    ).mean(axis=-1)
    check(texture.std() >= 5, "Level-zero anchor has insufficient registration texture")
    texture -= texture.mean()
    level_array = np.asarray(crop, dtype=float).mean(axis=-1)
    ex, ey = field["anchor_expected_crop_xy"]
    observations = []
    for dy in range(-4, 5):
        for dx in range(-4, 5):
            x, y = ex + dx, ey + dy
            candidate = level_array[y : y + width, x : x + width].copy()
            candidate -= candidate.mean()
            denominator = np.linalg.norm(texture) * np.linalg.norm(candidate)
            if denominator > 0:
                observations.append(
                    (float(np.sum(texture * candidate) / denominator), dx, dy)
                )
    check(bool(observations), "No nonconstant registration candidate")
    correlation, dx, dy = max(observations)
    shift = max(abs(dx), abs(dy))
    check(
        correlation >= 0.90 and shift <= 2,
        "Centered level-zero registration gate failed",
    )
    return {"correlation": correlation, "max_abs_shift_level2_px": shift}


def pixel_stage(controls, budget, directory, metadata_dir, expected_digest):
    prepared = read_private(metadata_dir / "crop-plan.private.json")
    check(digest(prepared) == expected_digest, "Private metadata plan digest differs")
    bodies = [read_private(metadata_dir / f"metadata-{i}.json") for i in (1, 2)]
    plan, geometry = plan_fields(controls, bodies)
    check(
        prepared
        == encoded(
            {"request_sha256": REQUEST_SHA, "geometry": geometry, "fields": plan}
        ),
        "Verified metadata did not reproduce the exact sealed crop plan",
    )
    order = list(plan)
    secret = secrets.SystemRandom()
    secret.shuffle(order)
    reader = directory / "blind-reader"
    reader.mkdir(mode=0o700)
    cache = directory / "registered-cache.private"
    cache.mkdir(mode=0o700)
    join = []
    records = []
    for letter, field in zip("JKLM", order, strict=True):
        alias = f"field-{letter}"
        background, image = region(
            budget,
            field["source"],
            2,
            field["crop_start_xy"],
            field["crop_size_xy"],
            CROP_CAP,
        )
        raw, companion = region(
            budget,
            field["source"],
            0,
            field["anchor_l0_start_xy"],
            [ANCHOR_SIZE, ANCHOR_SIZE],
            ANCHOR_CAP,
        )
        match = registration(image, companion, field)
        private_write(cache / f"{alias}-anchor.png", raw)
        private_write(reader / f"{alias}.png", background)
        join.append(
            {
                "alias": alias,
                "control_slot": field["control_slot"],
                "role": field["role"],
            }
        )
        records.append(
            {
                "alias": alias,
                "l2_extent_px": field["crop_size_xy"],
                "crop_bytes": len(background),
                "crop_sha256": digest(background),
                "anchor_bytes": len(raw),
                "anchor_sha256": digest(raw),
                **match,
            }
        )
    private_write(directory / "role-join.private.json", encoded(join))
    return {
        "stage": "pixels",
        "request_sha256": REQUEST_SHA,
        "metadata_bundle_sha256": expected_digest,
        "registered_fields": len(records),
        "registered_anchors": len(records),
        "fields": records,
        "whole_slide_transferred": False,
        **budget.receipt(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("metadata", "pixels"), required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata-dir", type=Path)
    parser.add_argument("--metadata-plan-sha256")
    parser.add_argument("--authorized-count", type=int, required=True)
    parser.add_argument("--authorized-bytes", type=int, required=True)
    args = parser.parse_args()
    expected = (
        (2, 2 * METADATA_CAP)
        if args.stage == "metadata"
        else (8, 4 * (CROP_CAP + ANCHOR_CAP))
    )
    budget = TransferBudget(*expected)
    try:
        check(
            (args.authorized_count, args.authorized_bytes) == expected,
            "Exact stage caps required",
        )
        check(
            not args.output.exists() and not args.output.is_symlink(),
            "Choose a new private stage destination",
        )
        info = args.output.parent.stat()
        check(
            info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o700,
            "Stage output parent must be an owner-only directory",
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
            "Pixels require the exact verified metadata plan and its checksum",
        )
        controls = frozen_request(args.request)
        with tempfile.TemporaryDirectory(
            dir=args.output.parent, prefix=".e301-pending-"
        ) as staging:
            directory = Path(staging) / "complete"
            directory.mkdir(mode=0o700)
            if args.stage == "metadata":
                receipt = metadata_stage(controls, budget, directory)
            else:
                receipt = pixel_stage(
                    controls,
                    budget,
                    directory,
                    args.metadata_dir,
                    args.metadata_plan_sha256,
                )
            check(
                budget.accepted == expected[0],
                "Not every exact scoped response was accepted",
            )
            private_write(directory / "receipt.json", encoded(receipt))
            directory.rename(args.output)
    except (Exception, KeyboardInterrupt) as exc:
        print(
            json.dumps(
                {
                    "stage": args.stage,
                    "status": "stopped",
                    "failure_type": type(exc).__name__,
                    **budget.receipt(),
                }
            )
        )
        return 1
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
