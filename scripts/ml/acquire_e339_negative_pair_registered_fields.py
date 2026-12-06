"""Bound and register the two exact E337 slides under separate managed stages."""

import argparse
import json
import os
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.ml import acquire_e301_registered_control_overviews as prior
from scripts.ml import acquire_e334_negative_miss_registered_fields as e334


REQUEST_SHA = "d8bb1fcc0abcd19205e34f48f40a7d97f59f7e5a0e604ab0d7f18f9646b101d5"
E337_SELECTION_SHA = "a3233a63fe9163a27adbcf1a2e74e160e6d12ec8b64f46a456ee7ebe329e0088"
E337_LOCK_SHA = "3b85f94719dccc9b33149bc0437e4f5396168720c5c8e1714f9e8719bff49979"
E334_WORKER_SHA = "76ff3ed0ca665d94c8cb60dd4297eb5b2f9ae1858ba0ef28f4fd3a3f98921f89"
AUTHORIZED = {"metadata": (2, 32_000), "pixels": (8, 60_000_000)}
check = prior.check
encode = prior.encoded
digest = prior.digest


def scope(path):
    check(
        digest(Path(prior.__file__).read_bytes()) == e334.E301_WORKER_SHA
        and digest(Path(e334.__file__).read_bytes()) == E334_WORKER_SHA,
        "Original transport or registration implementation changed",
    )
    plan = e334.private_json(path, REQUEST_SHA)
    slides = plan["slides"]
    check(
        plan["experiment"] == "E337"
        and plan["lock_sha256"] == E337_LOCK_SHA
        and plan["selection_sha256"] == E337_SELECTION_SHA
        and plan["secure_origin"] == prior.BASE
        and plan["registration_gate"]
        == {"minimum_correlation": 0.90, "maximum_shift_l2_pixels": 2}
        and len(slides) == 2
        and [row["original_geometry"]["panel_role"] for row in slides]
        == ["miss", "control"]
        and len(
            {row["original_geometry"]["private_original_wsi_locator"] for row in slides}
        )
        == 2,
        "Expected the exact two-slide E337 stage",
    )
    for row in slides:
        geom = row["original_geometry"]
        path = geom["private_original_wsi_locator"]
        check(
            path.startswith("/mnt/")
            and len(geom["fields"]) == 2
            and row["metadata"]
            == {
                "route": "/files/info",
                "query": {"paths": path.removeprefix("/mnt/")},
                "body_cap": prior.METADATA_CAP,
            }
            and [op["kind"] for op in row["conditional_pixel_routes"]]
            == ["L2_crop", "L0_anchor"] * 2
            and [op["body_cap"] for op in row["conditional_pixel_routes"]]
            == [prior.CROP_CAP, prior.ANCHOR_CAP] * 2
            and [
                op["expected_png_dimensions"] for op in row["conditional_pixel_routes"]
            ]
            == [[2060, 2060], [512, 512]] * 2,
            "Original source or exact route shape differs",
        )
    return slides


def qualify(slides, original_metadata):
    result = []
    for row, body in zip(slides, original_metadata, strict=True):
        qualified = e334.qualified_metadata(row, row["original_geometry"], body)
        result.append(
            {
                key: value
                for key, value in qualified.items()
                if key
                not in ("experiment", "request_sha256", "geometry_request_sha256")
            }
        )
    return {"experiment": "E339", "request_sha256": REQUEST_SHA, "slides": result}


def metadata_only(slides, budget, directory):
    raw = []
    for row in slides:
        meta = row["metadata"]
        raw.append(budget.get(meta["route"], meta["query"], meta["body_cap"]))
    qualified = encode(qualify(slides, raw))
    for i, body in enumerate(raw, 1):
        prior.private_write(directory / f"metadata-{i}.private.json", body)
    prior.private_write(directory / "crop-plan.private.json", qualified)
    return {
        "stage": "metadata",
        "request_sha256": REQUEST_SHA,
        "metadata_plan_sha256": digest(qualified),
        "verified_slides": 2,
        "source_identity_l2_pitch_both_extents_and_exact_routes_verified": True,
        "exact_archive_l2_extent_and_factor_match": True,
        "locked_fields": 4,
        "locked_anchor_count": 4,
        **budget.receipt(),
    }


class RouteGuard:
    """Require every pixel operation to equal the next metadata-verified route."""

    def __init__(self, budget, operations):
        self.budget = budget
        self.operations = operations
        self.consumed = 0

    def get(self, route, query, cap):
        check(self.consumed < len(self.operations), "Unexpected extra pixel route")
        planned = self.operations[self.consumed]
        check(
            (route, query, cap)
            == (planned["route"], planned["query"], planned["body_cap"]),
            "Pixel route differs from the exact bound plan",
        )
        self.consumed += 1
        return self.budget.get(route, query, cap)


def pixels(slides, budget, directory, metadata_dir, expected_sha):
    e334.verify_stage_dir(metadata_dir)
    prepared = prior.read_private(metadata_dir / "crop-plan.private.json")
    exact_metadata = [
        prior.read_private(metadata_dir / f"metadata-{i}.private.json") for i in (1, 2)
    ]
    computed = qualify(slides, exact_metadata)
    check(
        digest(prepared) == expected_sha and prepared == encode(computed),
        "Verified exact metadata plan did not replay",
    )
    cache = directory / "registered-cache.private"
    cache.mkdir(mode=0o700)
    joins, records = [], []
    packets = {}
    for row, calibrated in zip(slides, computed["slides"], strict=True):
        geom = row["original_geometry"]
        source = geom["private_original_wsi_locator"].removeprefix("/mnt/")
        guard = RouteGuard(budget, calibrated["pixel_operations"])
        packet = f"packet-{secrets.token_hex(8)}"
        packets[packet] = []
        for field in calibrated["fixed_fields"]:
            crop, rgb = prior.region(
                guard,
                source,
                2,
                field["crop_start_xy"],
                field["crop_size_xy"],
                prior.CROP_CAP,
            )
            anchor, rgb0 = prior.region(
                guard,
                source,
                0,
                field["anchor_l0_start_xy"],
                [prior.ANCHOR_SIZE] * 2,
                prior.ANCHOR_CAP,
            )
            match = prior.registration(rgb, rgb0, field)
            clean = e334.reader_png(rgb)
            alias = f"field-{secrets.token_hex(8)}"
            prior.private_write(cache / f"{alias}-crop.png", crop)
            prior.private_write(cache / f"{alias}-anchor.png", anchor)
            packets[packet].append((alias, clean))
            joins.append(
                {
                    "packet": packet,
                    "alias": alias,
                    "panel_role": geom["panel_role"],
                    "role": field["role"],
                    "frozen_ordinal": field["ordinal"],
                    "reader_rgb_copy_sha256": digest(clean),
                }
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
        check(guard.consumed == len(guard.operations), "Not all exact routes were used")
    # Reader file creation order must be independent of source/field request order.
    rng = secrets.SystemRandom()
    for packet in rng.sample(list(packets), k=len(packets)):
        reader = directory / packet
        reader.mkdir(mode=0o700)
        for alias, clean in rng.sample(packets[packet], k=len(packets[packet])):
            prior.private_write(reader / f"{alias}.png", clean)
    role_join = encode(
        {
            "request_sha256": REQUEST_SHA,
            "metadata_plan_sha256": expected_sha,
            "fields": joins,
        }
    )
    prior.private_write(directory / "role-join.private.json", role_join)
    prior.private_write(directory / "registration.private.json", encode(records))
    return {
        "stage": "pixels",
        "request_sha256": REQUEST_SHA,
        "metadata_plan_sha256": expected_sha,
        "role_join_sha256": digest(role_join),
        "registered_fields": len(records),
        "registered_anchors": len(records),
        "reader_packets": 2,
        "reader_images_per_packet": 2,
        "minimum_anchor_correlation": min(r["correlation"] for r in records),
        "maximum_anchor_shift_level2_px": max(
            r["max_abs_shift_level2_px"] for r in records
        ),
        "whole_slide_transferred": False,
        **budget.receipt(),
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=tuple(AUTHORIZED), required=True)
    for name in ("request", "output"):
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
        e334.verify_stage_dir(args.output.parent)
        check(
            not args.output.exists() and not args.output.is_symlink(),
            "Choose a new private stage destination",
        )
        check(
            (
                args.stage == "pixels"
                and args.metadata_dir is not None
                and args.metadata_plan_sha256 is not None
            )
            or (
                args.stage == "metadata"
                and args.metadata_dir is None
                and args.metadata_plan_sha256 is None
            ),
            "Pixels require the exact verified metadata plan",
        )
        slides = scope(args.request)
        with TemporaryDirectory(
            dir=args.output.parent, prefix=".e339-pending-"
        ) as stage:
            directory = Path(stage) / "complete"
            directory.mkdir(mode=0o700)
            if args.stage == "metadata":
                result = metadata_only(slides, budget, directory)
            else:
                result = pixels(
                    slides,
                    budget,
                    directory,
                    args.metadata_dir,
                    args.metadata_plan_sha256,
                )
            check(
                budget.accepted == caps[0],
                "Not every exact scoped request was accepted",
            )
            prior.private_write(directory / "receipt.json", encode(result))
            directory.rename(args.output)
    except (Exception, KeyboardInterrupt) as error:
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
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
