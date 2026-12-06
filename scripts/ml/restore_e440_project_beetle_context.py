"""Verify and, only under separate review, restore six sealed E440 native contexts."""

import argparse
import hashlib
import io
import json
import os
import shutil
import stat
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.ml import acquire_e420_project_native_he as e420


PLAN_SHA = "36f99d0b0eabc5681a78a6076a7ec5909fcbd5fa4f564e83fe3ba7a783b3f3c1"
E439_SHA = "2820fbd496ec76856217c4b4e9f1e628c04be5a50af605f843cc4a235e3e7c27"
E420_HANDOFF_SHA = "428802cb1325db9ea9512f7a98537c380179ff592ca9152a3ead8f9ef9e4992b"
E420_REQUEST_SHA = "ae74b7363b7150d84e05b830b932d420ac9a8bb55b4ab191c7b21fd0e1a34506"
E420_WORKER_SHA = "c8645ccab38b7115eedf472b762a479b9d79e3089ae098bd64c373797bed9787"
COMPRESSED_CAP = 16_223_302
RGB_CAP = 15_371_334
MISSING_PIXELS = 4_507_191
OVERLAP_PIXELS = 616_587
PITCH = Fraction("0.242797397769517")
AUTHORIZED = "exact-E440-13-sealed-project-native-margins"
require = e420.require


def private_json(path, sha, limit):
    return json.loads(e420.read_private(path, sha, limit=limit))


def box_area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def intersection(first, second):
    return (
        max(first[0], second[0]),
        max(first[1], second[1]),
        min(first[2], second[2]),
        min(first[3], second[3]),
    )


def image_shape(box):
    return (box[3] - box[1], box[2] - box[0])


def relative_slice(inner, outer):
    return (
        slice(inner[1] - outer[1], inner[3] - outer[1]),
        slice(inner[0] - outer[0], inner[2] - outer[0]),
    )


def sha_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_identity(path):
    info = path.stat(follow_symlinks=False)
    require(
        stat.S_ISREG(info.st_mode)
        and info.st_uid == os.getuid()
        and stat.S_IMODE(info.st_mode) == 0o600,
        "Expected an exact owner-only registered source array",
    )
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def verify_metadata(args):
    require(
        sha_file(e420.__file__) == E420_WORKER_SHA,
        "Pinned E420 source transport gates changed",
    )
    plan = private_json(args.plan, PLAN_SHA, 100_000)
    handoff = private_json(args.e420_handoff, E420_HANDOFF_SHA, 150_000)
    request = private_json(args.e420_request_plan, E420_REQUEST_SHA, 300_000)
    old = private_json(args.e439_plan, E439_SHA, 80_000)
    require(
        plan["experiment"] == "E440"
        and plan["pins"]
        == {
            "e439_private_plan": E439_SHA,
            "e420_handoff": E420_HANDOFF_SHA,
            "e420_request_plan": E420_REQUEST_SHA,
            "frozen_acquire_e420_worker": E420_WORKER_SHA,
        }
        and handoff["e420_request_plan_sha256"] == E420_REQUEST_SHA,
        "The immutable E440 recovery scope or original source lineage changed",
    )
    hand = {row["field_id"]: row for row in handoff["fields"]}
    original = {row["field_id"]: row for row in request["fields"]}
    old_missing = {
        (row["source_field_id"], role): member
        for row in old["rows"]
        for role, member in row["members"].items()
        if not member["full_context_eligible"]
    }
    sources = plan["sources_owner_only"]
    members = plan["exact_members_owner_only"]
    require(
        len(hand) == len(original) == 12
        and len(sources) == 5
        and len(old_missing) == len(members) == 6
        and set(old_missing) == {(m["source_field_id"], m["role"]) for m in members}
        and set(sources) == {m["source_field_id"] for m in members},
        "The original six missing members or five registered fields changed",
    )
    for source_id, source in sources.items():
        cached = hand[source_id]
        archived = original[source_id]
        metadata_path = Path(source["owner_only_source_metadata_path"])
        (metadata,) = private_json(
            metadata_path,
            source["exact_historical_source_metadata_sha256"],
            16_000,
        )
        locator = source["owner_only_source_locator"]
        bounds = source["cached_field_l0_xyxy"]
        require(
            source["exact_historical_source_metadata_sha256"]
            == cached["source_metadata_sha256"]
            == archived["source_metadata_sha256"]
            and str(metadata_path) == archived["source_metadata_path"]
            and locator
            == cached["source_locator"]
            == archived["source_locator"]
            == metadata["id"].removeprefix("/mnt/")
            and source["native_source_extent_xy"]
            == archived["source_extent_l0_xy"]
            == [metadata["extent"][axis] for axis in "xy"]
            and bounds
            == cached["canonical_l0_xyxy"]
            == archived["required_grid_aligned_l0_xyxy"]
            and source["cached_rgb_owner_only_path"] == cached["canonical_rgb_npy_path"]
            and source["cached_rgb_sha256"] == cached["canonical_rgb_sha256"]
            and cached["canonical_rgb_shape_yx3"] == [*image_shape(bounds), 3]
            and cached["registration"]["max_abs_shift_l2_pixels"] == 0
            and metadata["levels"][0]["downsample_factor"] == 1
            and metadata["levels"][2]["downsample_factor"] == 4
            and all(Fraction(str(v)) == PITCH for v in archived["native_pitch_um_xy"])
            and all(
                abs(metadata["pixel_size_nm"][axis] / 1000 - float(PITCH)) <= 1e-10
                for axis in "xy"
            ),
            "Verified source identity, original physical scale or cached frame changed",
        )
        source_identity(Path(source["cached_rgb_owner_only_path"]))
    chunk_ids = set()
    pixels = missing = overlap = compressed = 0
    for member in members:
        source_id = member["source_field_id"]
        old_member = old_missing[source_id, member["role"]]
        source = sources[source_id]
        have = source["cached_field_l0_xyxy"]
        need = member["verified_source_request_coverage_xyxy"]
        original_box = member["original_896_footprint_native_xyxy"]
        center = [Fraction(original_box[i] + original_box[i + 2], 2) for i in range(2)]
        lower = list(map(Fraction, member["unchanged_448_input_lower_um_fraction"]))
        require(
            need == old_member["input_outward_l0_xyxy"]
            and original_box == old_member["footprint_l0_xyxy"]
            and member["exact_existing_alias_private"] == old_member["alias_private"]
            and member["unchanged_448_input_lower_um_fraction"]
            == old_member["input_lower_xy_um_fraction"]
            and all(
                value == cx * PITCH - 224
                for value, cx in zip(lower, center, strict=True)
            )
            and image_shape(need) == (1846, 1846)
            and image_shape(original_box) == (896, 896)
            and all(
                0 <= need[i] < need[i + 2] <= source["native_source_extent_xy"][i]
                for i in range(2)
            ),
            "A member, original footprint, nominal center or genuine native support changed",
        )
        holes = np.ones(image_shape(need), dtype=bool)
        known = intersection(need, have)
        require(
            box_area(known) > 0, "Original registered context has no cached support"
        )
        holes[relative_slice(known, need)] = False
        for piece in member["chunks"]:
            region = piece["native_xyxy"]
            inside = intersection(region, have)
            height, width = image_shape(region)
            rgb = 3 * width * height
            require(
                piece["chunk_id"] not in chunk_ids
                and 0 < height <= e420.MAX_NATIVE_AXIS
                and 0 < width <= e420.MAX_NATIVE_AXIS
                and box_area(intersection(region, need)) == width * height
                and piece["size_xy"] == [width, height]
                and tuple(piece["register_to_cached_rgb_l0_xyxy"]) == inside
                and min(image_shape(inside)) >= 50
                and piece["independent_exact_overlap_px2"] == box_area(inside)
                and piece["decoded_rgb_byte_cap"] == rgb
                and piece["compressed_png_body_byte_cap"] == rgb + e420.PNG_ALLOWANCE,
                "Chunk identity, registration overlap, dimensions or byte cap changed",
            )
            chunk_ids.add(piece["chunk_id"])
            view = holes[relative_slice(region, need)]
            require(
                int(view.sum()) == width * height - box_area(inside),
                "Chunk overlaps already staged missing pixels",
            )
            view[:] = False
            pixels += width * height
            overlap += box_area(inside)
            missing += width * height - box_area(inside)
            compressed += rgb + e420.PNG_ALLOWANCE
        require(not holes.any(), "The frozen scope leaves missing native pixels")
    require(
        len(chunk_ids) == 13
        and 3 * pixels == RGB_CAP
        and overlap == OVERLAP_PIXELS
        and missing == MISSING_PIXELS
        and compressed == COMPRESSED_CAP,
        "Exact 13-envelope aggregate or missing-area accounting changed",
    )
    return plan


def read_source(source):
    path = Path(source["cached_rgb_owner_only_path"])
    identity = source_identity(path)
    e420.read_private(path, source["cached_rgb_sha256"], digest_only=True)
    raster = np.load(path, mmap_mode="r", allow_pickle=False)
    require(
        identity == source_identity(path)
        and raster.dtype == np.uint8
        and raster.flags.c_contiguous
        and raster.shape == (*image_shape(source["cached_field_l0_xyxy"]), 3)
        and not raster.flags.writeable,
        "Original cached uint8 RGB bytes or exact layout changed",
    )
    return raster, identity


def verify_overlap(response, region, canonical, cached, common):
    observed = response[relative_slice(common, region)]
    current = cached[relative_slice(common, canonical)]
    require(
        observed.shape == current.shape
        and min(observed.shape[:2]) >= 5
        and np.array_equal(observed, current),
        "Native response did not reproduce exact cached overlap pixels",
    )
    x0, y0, x1, y1 = common
    interior = (x0 + 2, y0 + 2, x1 - 2, y1 - 2)
    witness = current[2:-2, 2:-2]
    require(
        np.any(witness != witness[0, 0]),
        "Exact overlap is blank or spatially constant and cannot verify placement",
    )
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            if (dx, dy) == (0, 0):
                continue
            shifted = (
                interior[0] + dx,
                interior[1] + dy,
                interior[2] + dx,
                interior[3] + dy,
            )
            require(
                not np.array_equal(witness, cached[relative_slice(shifted, canonical)]),
                "A neighboring displacement also matches the registration witness",
            )


def workspace(need, canonical, cached):
    known = intersection(need, canonical)
    require(box_area(known) > 0, "There is no original registered cached support")
    restored = np.empty((*image_shape(need), 3), dtype=np.uint8)
    filled = np.zeros(image_shape(need), dtype=bool)
    restored[relative_slice(known, need)] = cached[relative_slice(known, canonical)]
    filled[relative_slice(known, need)] = True
    return restored, filled


def apply_region(restored, filled, need, canonical, cached, region, rgb, common):
    require(
        box_area(region) == box_area(intersection(region, need))
        and tuple(common) == intersection(region, canonical)
        and rgb.shape == (*image_shape(region), 3)
        and rgb.dtype == np.uint8,
        "Decoded source rectangle or overlap changed",
    )
    verify_overlap(rgb, region, canonical, cached, common)
    sl = relative_slice(region, need)
    hit = filled[sl]
    expected = np.zeros(hit.shape, dtype=bool)
    expected[relative_slice(common, region)] = True
    require(
        np.array_equal(hit, expected),
        "New RGB region would overwrite outside its verified cached overlap",
    )
    np.copyto(restored[sl], rgb, where=~expected[..., None])
    hit[:] = True
    return int(expected.sum())


def fetch_shape(piece):
    return {
        "start_xy": piece["native_xyxy"][:2],
        "size_xy": piece["size_xy"],
        "body_cap_bytes": piece["compressed_png_body_byte_cap"],
    }


def restore(plan, out, *, actual_fetch=e420.fetch):
    e420.private_directory(out.parent)
    require(
        not out.exists() and not out.is_symlink(),
        "Use a fresh private E440 destination",
    )
    out.mkdir(mode=0o700)
    partial = out / "partial"
    partial.mkdir(mode=0o700)
    sources = plan["sources_owner_only"]
    counts = {
        "attempted_requests": 0,
        "verified_responses": 0,
        "verified_body_bytes": 0,
        "reserved_body_cap_bytes": 0,
        "registered_cached_overlap_pixels": 0,
    }
    members_done = []
    try:
        # All original cached RGB files are rehashed before the first body request.
        cached = {key: read_source(row) for key, row in sources.items()}
        for member in plan["exact_members_owner_only"]:
            source_id = member["source_field_id"]
            source = sources[source_id]
            raster, _ = cached[source_id]
            canonical = source["cached_field_l0_xyxy"]
            need = member["verified_source_request_coverage_xyxy"]
            restored, filled = workspace(need, canonical, raster)
            receipts = []
            for piece in member["chunks"]:
                request = fetch_shape(piece)
                counts["attempted_requests"] += 1
                counts["reserved_body_cap_bytes"] += request["body_cap_bytes"]
                require(
                    counts["attempted_requests"] <= 13
                    and counts["reserved_body_cap_bytes"] <= COMPRESSED_CAP,
                    "Exact sequential response or body reservations exceeded",
                )
                payload = actual_fetch(request, source["owner_only_source_locator"])
                require(
                    0 < len(payload) <= request["body_cap_bytes"]
                    and counts["verified_body_bytes"] + len(payload) <= COMPRESSED_CAP,
                    "An actual body exceeded the object or cumulative cap",
                )
                counts["verified_body_bytes"] += len(payload)
                rgb = e420.decode_png(payload, piece["size_xy"])
                require(
                    rgb.nbytes == piece["decoded_rgb_byte_cap"],
                    "Decoded RGB body cap changed",
                )
                shared_area = apply_region(
                    restored,
                    filled,
                    need,
                    canonical,
                    raster,
                    piece["native_xyxy"],
                    rgb,
                    piece["register_to_cached_rgb_l0_xyxy"],
                )
                require(
                    shared_area == piece["independent_exact_overlap_px2"],
                    "Overlap count changed",
                )
                counts["registered_cached_overlap_pixels"] += shared_area
                counts["verified_responses"] += 1
                receipts.append(
                    {
                        "chunk_id": piece["chunk_id"],
                        "response_sha256": e420.digest(payload),
                        "body_bytes": len(payload),
                        "compared_exact_cached_pixels": shared_area,
                        "nominal_placement_unique_in_native_radius_2": True,
                    }
                )
            known = intersection(need, canonical)
            require(
                bool(filled.all())
                and np.array_equal(
                    restored[relative_slice(known, need)],
                    raster[relative_slice(known, canonical)],
                ),
                "Restored frame is incomplete or alters original cached RGB pixels",
            )
            filename = f"{member['member_id']}.rgb.npy"
            with (partial / filename).open("xb") as stream:
                np.save(stream, restored, allow_pickle=False)
                stream.flush()
                os.fsync(stream.fileno())
            array_sha = e420.read_private(partial / filename, digest_only=True)
            members_done.append(
                {
                    "member_id": member["member_id"],
                    "original_member_alias_private": member[
                        "exact_existing_alias_private"
                    ],
                    "source_field_id": source_id,
                    "cached_e420_rgb_sha256": source["cached_rgb_sha256"],
                    "complete_rgb_filename": filename,
                    "complete_rgb_sha256": array_sha,
                    "source_l0_xyxy": need,
                    "source_rgb_shape_yx3": list(restored.shape),
                    "exact_1um_patch_lower_xy_um_fraction": member[
                        "unchanged_448_input_lower_um_fraction"
                    ],
                    "original_cm5_native_xyxy": member[
                        "original_896_footprint_native_xyxy"
                    ],
                    "verified_cached_context_pixel_parity": True,
                    "verified_regions": receipts,
                }
            )
        require(
            counts["attempted_requests"] == counts["verified_responses"] == 13
            and counts["reserved_body_cap_bytes"] == COMPRESSED_CAP
            and counts["registered_cached_overlap_pixels"] == OVERLAP_PIXELS
            and len(members_done) == 6,
            "Exact recovered member or response inventory did not close",
        )
        for source_id, (_, identity) in cached.items():
            source_path = Path(sources[source_id]["cached_rgb_owner_only_path"])
            require(
                source_identity(source_path) == identity,
                "An original E420 array changed during restoration",
            )
        e420.write_private(
            partial / "receipt.private.json",
            e420.encoded(
                {
                    "experiment": "E440",
                    "exact_scope_sha256": PLAN_SHA,
                    "worker_sha256": sha_file(__file__),
                    "source_e420_handoff_sha256": E420_HANDOFF_SHA,
                    "counts": counts,
                    "members": members_done,
                }
            ),
        )
        partial.rename(out / "verified")
    except (OSError, ValueError, RuntimeError) as error:
        shutil.rmtree(partial)
        e420.write_private(
            out / "terminal.private.json",
            e420.encoded(
                {
                    "experiment": "E440",
                    "exact_scope_sha256": PLAN_SHA,
                    "counts": counts,
                    "terminal": "recovery_stopped_before_verified_assembly",
                    "reason": str(error)
                    if isinstance(error, e420.GateError)
                    else "Local image or staging failure",
                }
            ),
        )
        raise e420.GateError("E440 stopped before verified assembly") from None
    return counts


def expect_failure(function, label):
    try:
        function()
    except e420.GateError:
        return
    raise AssertionError(f"Fixture accepted {label}")


def synthetic():
    canonical = (5, 5, 42, 42)
    need = (1, 1, 36, 36)
    y, x = np.indices((44, 44), dtype=np.int16)
    source = np.stack(
        ((7 * x + 23 * y) % 256, (11 * x + 19 * y) % 256, (21 * x + 17 * y) % 256), -1
    ).astype(np.uint8)
    cached = source[relative_slice(canonical, (0, 0, 44, 44))]
    restored, filled = workspace(need, canonical, cached)
    rectangles = [(1, 1, 36, 12), (1, 12, 12, 36)]
    overlaps = [intersection(rectangle, canonical) for rectangle in rectangles]
    decoded = [source[relative_slice(region, (0, 0, 44, 44))] for region in rectangles]
    wrong = source[2:13, 1:36]
    expect_failure(
        lambda: apply_region(
            restored, filled, need, canonical, cached, rectangles[0], wrong, overlaps[0]
        ),
        "shifted response",
    )
    changed = decoded[0].copy()
    changed[5, 5, 0] ^= 1
    expect_failure(
        lambda: apply_region(
            restored,
            filled,
            need,
            canonical,
            cached,
            rectangles[0],
            changed,
            overlaps[0],
        ),
        "one changed cached pixel",
    )
    blank = np.zeros_like(cached)
    expect_failure(
        lambda: verify_overlap(
            np.zeros_like(decoded[0]), rectangles[0], canonical, blank, overlaps[0]
        ),
        "constant cached overlap",
    )
    scan = np.broadcast_to(
        np.arange(44, dtype=np.uint8)[None, :, None], source.shape
    ).copy()
    repeat_cached = scan[relative_slice(canonical, (0, 0, 44, 44))]
    require(
        np.any(repeat_cached != repeat_cached[0, 0]),
        "Synthetic nonconstant fixture changed",
    )
    expect_failure(
        lambda: verify_overlap(
            scan[relative_slice(rectangles[0], (0, 0, 44, 44))],
            rectangles[0],
            canonical,
            repeat_cached,
            overlaps[0],
        ),
        "nonconstant but registration-ambiguous overlap",
    )
    actual_counts = [
        apply_region(restored, filled, need, canonical, cached, region, rgb, common)
        for region, rgb, common in zip(rectangles, decoded, overlaps, strict=True)
    ]
    require(
        actual_counts == [217, 168]
        and filled.all()
        and np.array_equal(restored, source[relative_slice(need, (0, 0, 44, 44))]),
        "Synthetic RGB restoration or independently known overlap counts differ",
    )
    expect_failure(
        lambda: apply_region(
            restored,
            filled,
            need,
            canonical,
            cached,
            rectangles[1],
            decoded[1],
            overlaps[1],
        ),
        "repeated missing writes",
    )
    expect_failure(
        lambda: apply_region(
            restored,
            filled,
            need,
            canonical,
            cached,
            rectangles[1],
            decoded[1],
            (0, 0, 1, 1),
        ),
        "changed overlap rectangle",
    )
    png = io.BytesIO()
    Image.fromarray(decoded[0]).save(png, format="PNG")
    payload = png.getvalue()

    class MockResponse:
        status = 200

        def __init__(self, length, body):
            self.length = length
            self.body = body

        def getheaders(self):
            return [("Content-Type", "image/png"), ("Content-Length", str(self.length))]

        def read(self, size):
            return self.body[:size]

    class MockConnection:
        def __init__(self, response):
            self.response = response

        def request(self, method, route, headers):
            require(
                method == "GET" and "/level/0/start/1/1/size/35/11" in route,
                "Mock route changed",
            )

        def getresponse(self):
            return self.response

        def close(self):
            pass

    request = {"start_xy": [1, 1], "size_xy": [35, 11], "body_cap_bytes": len(payload)}

    def mock_fetch(length, body):
        return e420.fetch(
            request,
            "synthetic",
            connect=lambda *_a, **_kw: MockConnection(MockResponse(length, body)),
        )

    require(
        np.array_equal(
            e420.decode_png(mock_fetch(len(payload), payload), request["size_xy"]),
            decoded[0],
        ),
        "Valid inherited PNG gates failed",
    )
    expect_failure(
        lambda: mock_fetch(len(payload) + 1, payload), "declared body cap violation"
    )
    expect_failure(
        lambda: mock_fetch(len(payload), payload[:-1]), "truncated bounded response"
    )
    expect_failure(
        lambda: e420.decode_png(payload[:-1], request["size_xy"]),
        "complete PNG framing",
    )
    return {
        "exact_rgb_input_and_restored_context": True,
        "exact_independent_overlap_counts": True,
        "wrong_coordinate_and_wrong_overlap_rejected": True,
        "constant_and_nonconstant_ambiguous_overlap_rejected": True,
        "repeated_writes_and_wrong_overlap_extent_rejected": True,
        "length_cap_and_truncation_rejected_in_original_transport_gates": True,
        "real_pixels_and_network_opened": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "authorized-local"])
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--e439-plan", type=Path, required=True)
    parser.add_argument("--e420-handoff", type=Path, required=True)
    parser.add_argument("--e420-request-plan", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--authorization", choices=[AUTHORIZED])
    args = parser.parse_args()
    os.umask(0o077)
    try:
        plan = verify_metadata(args)
    except (OSError, KeyError, TypeError, ValueError):
        raise e420.GateError("E440 exact private metadata preflight failed") from None
    fixtures = synthetic()
    if args.mode == "prepare":
        print(
            json.dumps(
                {
                    "experiment": "E440",
                    "exact_scope_sha256": PLAN_SHA,
                    "worker_sha256": sha_file(__file__),
                    "inherited_e420_transport_sha256": E420_WORKER_SHA,
                    "synthetic_fixtures": fixtures,
                    "verified_metadata_budget": plan["budget"],
                },
                sort_keys=True,
                indent=2,
            )
        )
    else:
        require(
            args.out is not None and args.authorization == AUTHORIZED,
            "Exact managed E440 scope is required",
        )
        counts = restore(plan, args.out)
        print(
            json.dumps(
                {
                    "experiment": "E440",
                    "status": "verified_six_complete_private_contexts",
                    "counts": counts,
                },
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
