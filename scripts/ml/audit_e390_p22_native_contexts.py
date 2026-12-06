"""Acquire only frozen P22 ranges, verify native RGB locally, and prepare a blinded packet."""

import argparse
import os
import secrets
import shutil
import zlib
from pathlib import Path

import imagecodecs
import numpy as np
from PIL import Image

from scripts.ml import audit_e373_p13_native_contexts as reference
from scripts.ml import audit_e386_p22_native_scout as transport
from scripts.ml.audit_e341_lyon_m2_native_structure import (
    hash_file,
    read,
    require,
    write,
)


REPORT = Path("outputs/mask-error-driven-loop-20261205")
FILES = {
    "geometry": "e388-p22-full-context-plan.json",
    "structure": "e382-p22-structure-continuation.json",
    "scout": "e386-p22-native-scout.json",
    "confirmation": "e387-p22-native-confirmation.json",
    "confirmation_lock": "e387-p22-native-confirmation-lock.json",
}


def load_scope(args, lock):
    pins = lock["pins"]
    docs = {key: read(REPORT / name, pins[key]) for key, name in FILES.items()}
    plan, structure, scout, confirmation, confirmation_lock = (
        docs[key]
        for key in (
            "geometry",
            "structure",
            "scout",
            "confirmation",
            "confirmation_lock",
        )
    )
    root = structure["native_structure"]["levels"][0]
    source = plan["source"]
    asset = {
        "source": source["native_url"],
        "size": source["native_bytes"],
        "etag": source["native_etag"],
    }
    require(
        plan["experiment"] == "E388"
        and plan["stage"] == "transport_plan_only"
        and plan["native_reads_qualified"] is True
        and plan["native_bytes_read"] == 0
        and confirmation["native_axis_and_origin_verified"] is True
        and confirmation["independent_tiff_deflate_decode_matches_all_tiles"] is True
        and plan["pinned_predecessors_sha256"]["confirmation"] == pins["confirmation"]
        and asset == {k: confirmation_lock[k] for k in asset} == lock["asset"]
        and source["native_shape_xy"] == root["dimensions_xy"]
        and source["native_tile_size_xy"] == root["tile_size_xy"] == [1024, 1024]
        and source["native_tile_grid_xy"] == root["tile_grid_xy"]
        and source["native_compression_code"] == root["compression_code"] == 8
        and source["predictor_code"] == root["predictor_code"] == 1
        and set(plan["contexts"]) == set(reference.CONTEXTS),
        "Expected the exact P22 source, qualified frozen geometry and RGB codec",
    )
    ledger = {}
    for group, records in (
        ("E386_scout", scout["accepted_tiles"]),
        ("E387_fit_only", confirmation["fit_only_tile_receipts"]),
        ("E387_holdout_only", confirmation["new_holdout_only_tile_receipts"]),
    ):
        for row in records:
            i = row["tile_id"]
            require(i not in ledger, "A previously accepted range is duplicated")
            ledger[i] = row | {"cache_group": group}
    union = set()
    tw, th = root["tile_size_xy"]
    w, h = root["dimensions_xy"]
    cols, _ = root["tile_grid_xy"]
    for context in plan["contexts"].values():
        x0, y0, x1, y1 = context["maximum_bounds_xyxy"]
        require(
            (x1 - x0, y1 - y0) == (3100, 3100)
            and 0 <= x0 < x1 <= w
            and 0 <= y0 < y1 <= h,
            "A context changed from its exact native shape or source extent",
        )
        ids = [
            j * cols + i
            for j in range(y0 // th, (y1 - 1) // th + 1)
            for i in range(x0 // tw, (x1 - 1) // tw + 1)
        ]
        require(
            ids == context["compressed_tile_ids"],
            "Independent context tile coverage differs",
        )
        union.update(ids)
    roots = sorted(
        (reference.tile_span(root, i) for i in union), key=lambda r: r["start"]
    )
    reused, new, paths = [], [], {}
    directories = {"E386_scout": args.scout_cache, "E387_fit_only": args.fit_cache}
    for directory in directories.values():
        require(
            directory.is_dir() and not directory.is_symlink(),
            "Original cache directory changed",
        )
    for row in roots:
        i = row["tile_id"]
        old = ledger.get(i)
        if old is None:
            new.append(row)
            continue
        require(
            all(row[k] == old[k] for k in reference.RANGE_FIELDS if k != "file")
            and old["status"] == 206
            and old["content_range"] == content_range(row, asset),
            "Receipt for a reusable body differs from the native TIFF index",
        )
        group = old["cache_group"]
        path = directories[group] / row["file"]
        require(path.stat().st_size == row["bytes"], "Cached tile byte count changed")
        reference.private_file(path, old["body_sha256"])
        paths[i] = path
        reused.append(row | {"cache_group": group, "body_sha256": old["body_sha256"]})
    for kind, rows in (("native", roots), ("reusable", reused), ("additional", new)):
        frozen = lock["budget"][kind]
        require(
            len(rows) == plan[f"{kind}_range_count"] == frozen["ranges"]
            and sum(r["bytes"] for r in rows)
            == plan[f"{kind}_bytes"]
            == frozen["bytes"],
            "Exact body count or byte budget differs",
        )
    require(
        roots == plan["ranges"]
        and reused == plan["verified_reusable_tiles"]
        and new == plan["additional_ranges"]
        and sorted(paths) == lock["reusable_tile_ids"],
        "Independent TIFF or reuse enumeration differs from the frozen range order",
    )
    scope = {
        "experiment": "E390",
        "stage": "exact_bounded_transport_scope",
        "lock_sha256": args.lock_sha256,
        "pins": pins,
        "asset": asset,
        "budget": lock["budget"],
        "expected_native_output_pixels": 3 * 3100 * 3100,
        "cached_tiles_no_network": reused,
        "exact_new_ranges": new,
        "transport_policy": lock["transport_policy"],
    }
    return plan, root, scope, paths


def content_range(row, asset):
    return f"bytes {row['start']}-{row['end_inclusive']}/{asset['size']}"


def checked_ranges(scope, directory, recorded=None):
    asset = scope["asset"]
    require(
        directory.is_dir() and not directory.is_symlink(),
        "Fresh exact acquisition directory required",
    )
    rows = []
    for row in scope["exact_new_ranges"]:
        expected = content_range(row, asset)
        header = directory / f"tile-{row['tile_id']}.headers"
        path = directory / row["file"]
        reference.private_file(header)
        require(
            header.read_text().splitlines()
            == [
                "HTTP/1.1 206 Partial Content",
                f"Content-Range: {expected}",
                f"Content-Length: {row['bytes']}",
                "Content-Encoding: identity",
                f"ETag: {asset['etag']}",
            ]
            and path.stat().st_size == row["bytes"],
            "Saved same-origin conditional response is not the exact bounded 206",
        )
        rows.append(
            row
            | {
                "status": 206,
                "content_range": expected,
                "content_encoding": "identity",
                "etag": asset["etag"],
                "body_sha256": reference.private_file(path),
            }
        )
    require(
        recorded is None or rows == recorded,
        "Stored native transfer bodies or pinned response bounds changed",
    )
    return rows


def acquire(scope, args):
    args.destination.mkdir(mode=0o700)
    failure = transport.acquire(
        scope["asset"], args.destination, scope["exact_new_ranges"]
    )
    if failure:
        write(
            args.destination / "abstention.json",
            {"experiment": "E390", "review_sha256": args.review_sha256} | failure,
        )
        raise SystemExit(2)
    rows = checked_ranges(scope, args.destination)
    write(
        args.destination / "transport.json",
        {
            "experiment": "E390",
            "stage": "exact_native_context_additional_bodies",
            "geometry_sha256": scope["pins"]["geometry"],
            "review_sha256": args.review_sha256,
            "asset": scope["asset"],
            "new_body_bytes": sum(r["bytes"] for r in rows),
            "reused_bodies_fetched": 0,
            "ranges": rows,
        },
    )


def test_rgb_codecs():
    root = {
        "tile_grid_xy": [2, 1],
        "tile_size_xy": [4, 4],
        "tile_offsets": [1, 2],
        "tile_bytecounts": [1, 1],
    }
    pixels = np.arange(4 * 8 * 3, dtype=np.uint8).reshape((4, 8, 3))
    cached = {}
    for i, tile in enumerate((pixels[:, :4], pixels[:, 4:])):
        body = zlib.compress(tile.tobytes())
        cached[i] = np.frombuffer(
            reference.decode(body, 4 * 4 * 3), dtype=np.uint8
        ).reshape((4, 4, 3))
    bounds = {"maximum_bounds_xyxy": [1, 1, 7, 3], "compressed_tile_ids": [0, 1]}
    require(
        np.array_equal(reference.stitch(bounds, root, cached), pixels[1:3, 1:7]),
        "Local synthetic dual-codec RGB stitching failed",
    )
    for ids in ([0], [0, 0, 1]):
        try:
            reference.stitch(bounds | {"compressed_tile_ids": ids}, root, cached)
        except ValueError:
            continue
        raise ValueError("Synthetic RGB stitch accepted missing or duplicate coverage")


def verify(plan, root, scope, paths, args):
    receipt = read(args.receipt, args.receipt_sha256)
    require(
        receipt["experiment"] == "E390"
        and receipt["stage"] == "exact_native_context_additional_bodies"
        and receipt["geometry_sha256"] == scope["pins"]["geometry"]
        and receipt["review_sha256"] == args.review_sha256
        and receipt["asset"] == scope["asset"]
        and receipt["reused_bodies_fetched"] == 0
        and receipt["new_body_bytes"] == scope["budget"]["additional"]["bytes"],
        "Exact successful E390 transport receipt changed",
    )
    rows = checked_ranges(scope, args.receipt.parent, receipt["ranges"])
    new = {r["tile_id"]: args.receipt.parent / r["file"] for r in rows}
    require(not paths.keys() & new.keys(), "Cached E388 body was fetched again")
    tw, th = root["tile_size_xy"]
    inputs = {
        i: np.frombuffer(
            reference.decode(p.read_bytes(), tw * th * 3), dtype=np.uint8
        ).reshape((th, tw, 3))
        for i, p in (paths | new).items()
    }
    args.destination.mkdir(mode=0o700)
    crops = {}
    for role, context in plan["contexts"].items():
        pixels = reference.stitch(context, root, inputs)
        png = args.destination / f"{role}.png"
        Image.fromarray(pixels).save(png, compress_level=3)
        with Image.open(png, formats=["PNG"]) as loaded:
            require(
                loaded.mode == "RGB" and np.array_equal(np.asarray(loaded), pixels),
                "Native PNG roundtrip differs",
            )
        require(
            np.array_equal(imagecodecs.png_decode(png.read_bytes()), pixels),
            "Independent PNG decoding differs",
        )
        h, w = pixels.shape[:2]
        crops[role] = {
            "file": png.name,
            "png_sha256": reference.private_file(png),
            "rgb_dimensions_xy": [w, h],
            "maximum_bounds_xyxy": context["maximum_bounds_xyxy"],
            "native_tile_row_registration_verified": True,
        }
    write(
        args.destination / "crop-manifest.private.json",
        {
            "experiment": "E390",
            "transport_receipt_sha256": args.receipt_sha256,
            "review_sha256": args.review_sha256,
            "geometry_sha256": scope["pins"]["geometry"],
            "contexts": crops,
        },
    )
    count = sum(
        r["rgb_dimensions_xy"][0] * r["rgb_dimensions_xy"][1] for r in crops.values()
    )
    require(
        count == scope["expected_native_output_pixels"],
        "Three exact full context pixel counts changed",
    )
    write(
        args.destination / "verification.json",
        {
            "experiment": "E390",
            "stage": "native_rgb_verified",
            "transport_receipt_sha256": args.receipt_sha256,
            "review_sha256": args.review_sha256,
            "geometry_sha256": scope["pins"]["geometry"],
            "context_count": len(crops),
            "exact_union_tile_count": len(inputs),
            "checked_rgb_pixels": count,
            "rgb_dimensions_xy": [3100, 3100],
            "independent_deflate_decode_matches_every_tile": True,
            "independent_stitch_matches_every_context_pixel": True,
            "independent_png_decode_matches_every_context_pixel": True,
            "role_free_native_png_sha256": sorted(
                row["png_sha256"] for row in crops.values()
            ),
        },
    )


def blind(scope, args):
    first, second = args.first, args.second
    require(
        first.resolve() != second.resolve(),
        "Use two independent native verification outputs",
    )
    first_verification = first / "verification.json"
    first_manifest = first / "crop-manifest.private.json"
    verification_sha = reference.private_file(first_verification)
    reference.private_file(second / "verification.json", verification_sha)
    manifest_sha = reference.private_file(first_manifest)
    reference.private_file(second / "crop-manifest.private.json", manifest_sha)
    verified = read(first_verification, verification_sha)
    manifest = read(first_manifest, manifest_sha)
    require(
        verified["stage"] == "native_rgb_verified"
        and all(
            source["experiment"] == "E390"
            and source["review_sha256"] == args.review_sha256
            and source["geometry_sha256"] == scope["pins"]["geometry"]
            for source in (verified, manifest)
        )
        and manifest["transport_receipt_sha256"] == verified["transport_receipt_sha256"]
        and set(manifest["contexts"]) == set(reference.CONTEXTS)
        and verified["role_free_native_png_sha256"]
        == sorted(row["png_sha256"] for row in manifest["contexts"].values()),
        "Two local RGB replays do not bind the same exact E390 crop scope",
    )
    for row in manifest["contexts"].values():
        for directory in (first, second):
            reference.private_file(directory / row["file"], row["png_sha256"])
    args.destination.mkdir(mode=0o700)
    view = args.destination / "blind"
    view.mkdir(mode=0o700)
    mapping, fields = {}, []
    for role, row in manifest["contexts"].items():
        alias = f"F{secrets.token_hex(8)}"
        path = view / f"{alias}.png"
        require(alias not in mapping, "Duplicate blind alias")
        shutil.copyfile(first / row["file"], path)
        reference.private_file(path, row["png_sha256"])
        mapping[alias] = role
        fields.append(
            {
                "alias": alias,
                "file": path.name,
                "png_sha256": row["png_sha256"],
                "rgb_dimensions_xy": row["rgb_dimensions_xy"],
            }
        )
    secrets.SystemRandom().shuffle(fields)
    write(view / "fields.json", {"fields": fields})
    write(args.destination / "blind-map.private.json", {"aliases": mapping})
    write(
        args.destination / "packet-verification.json",
        verified
        | {
            "stage": "role_blind_packet_ready",
            "local_replays_exact": True,
            "native_verification_sha256": verification_sha,
            "view_manifest_sha256": hash_file(view / "fields.json"),
            "aliases_byte_equal_to_verified_native_pngs": True,
            "roles_or_overlay_in_blinded_views": False,
            "independent_blinded_he_quality_release": False,
            "model_inference_performed": False,
        },
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "acquire", "verify", "blind"))
    for key in ("lock", "scout-cache", "fit-cache"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--lock-sha256", required=True)
    for key in ("out", "destination", "review", "receipt", "first", "second"):
        parser.add_argument(f"--{key}", type=Path)
    for key in ("review-sha256", "receipt-sha256"):
        parser.add_argument(f"--{key}")
    args = parser.parse_args()
    lock = read(args.lock, args.lock_sha256)
    require(lock["experiment"] == "E390", "Expected E390 lock")
    for path, digest in lock["code_sha256"].items():
        require(hash_file(Path(path)) == digest, "Pinned E390 worker or method changed")
    plan, root, scope, paths = load_scope(args, lock)
    if args.stage == "preflight":
        require(args.out is not None, "Preflight requires a fresh exact output path")
        test_rgb_codecs()
        write(args.out, scope)
        return
    require(
        args.review
        and args.review_sha256
        and args.destination
        and read(args.review, args.review_sha256) == scope,
        "Exact bounded E390 scope and fresh destination required",
    )
    if args.stage == "acquire":
        acquire(scope, args)
    elif args.stage == "verify":
        require(
            args.receipt and args.receipt_sha256,
            "Exact successful transport receipt required",
        )
        verify(plan, root, scope, paths, args)
    else:
        require(
            args.first and args.second,
            "Two local RGB verifications required to create blinded packet",
        )
        blind(scope, args)


if __name__ == "__main__":
    main()
