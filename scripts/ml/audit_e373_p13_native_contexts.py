"""Review, acquire, and assemble only the exact P13 native H&E context tiles."""

import argparse
import json
import os
import secrets
import shutil
import subprocess
from pathlib import Path

import imagecodecs
import numpy as np
from PIL import Image

from scripts.ml.audit_e341_lyon_m2_native_structure import hash_file, require, write
from scripts.ml.audit_e368_p13_preview_landmarks import get_json
from scripts.ml.audit_e370_p13_native_scout import decode


REPORT = Path("outputs/mask-error-driven-loop-20261205")
E367 = "8f52b6ecdeb14302d8f72cd423792865010c4035d9215c07e02d607ff7a03ce8"
E370 = "10c159406982ce1123fd761480ed6b669f62f414c252747d8587a3b1c7589eb1"
E371 = "a63f8301c8ee6043717ecfb12bfd83e8280668035aa68559dd1baa590108554c"
E372 = "5567169bebf13541fd12ecde0b99c023c9eb4635dac64dd1282987682ddd3987"
CONTEXTS = ("interface", "tumor_control", "fibrous_control")
RANGE_FIELDS = ("tile_id", "tile_xy", "file", "start", "end_inclusive", "bytes")


def private_file(path, expected=None):
    require(
        path.is_file() and not path.is_symlink() and not path.stat().st_mode & 0o077,
        "Expected a protected regular tile or receipt",
    )
    digest = hash_file(path)
    require(expected is None or digest == expected, "Protected file hash changed")
    return digest


def tile_span(root, tile_id):
    cols, rows = root["tile_grid_xy"]
    require(type(tile_id) is int and 0 <= tile_id < cols * rows, "Invalid root tile id")
    start = root["tile_offsets"][tile_id]
    size = root["tile_bytecounts"][tile_id]
    return {
        "tile_id": tile_id,
        "tile_xy": [tile_id % cols, tile_id // cols],
        "file": f"tile-{tile_id}.deflate",
        "start": start,
        "end_inclusive": start + size - 1,
        "bytes": size,
    }


def validate_scope(plan, structure, originals):
    root = structure["native_structure"]["levels"][0]
    asset = structure["exact_publisher_head"]["native_canonical"]
    source = plan["source"]
    require(
        plan["experiment"] == "E372"
        and plan["native_reads_qualified"] is True
        and plan["native_bytes_read"] == 0
        and set(plan["contexts"]) == set(CONTEXTS)
        and all(
            plan["pinned_predecessors_sha256"][k] == v
            for k, v in (("e367", E367), ("e370", E370), ("e371", E371))
        )
        and source["native_url"] == asset["url"]
        and source["native_bytes"] == asset["content_length"]
        and source["native_shape_xy"] == root["dimensions_xy"]
        and source["native_tile_size_xy"] == root["tile_size_xy"] == [1024, 1024]
        and source["native_tile_grid_xy"] == root["tile_grid_xy"]
        and source["native_compression_code"] == root["compression_code"] == 8
        and source["predictor_code"] == root["predictor_code"] == 1,
        "Expected the exact qualified E372 P13 source, contexts and codec",
    )
    tw, th = root["tile_size_xy"]
    cols, _ = root["tile_grid_xy"]
    width, height = root["dimensions_xy"]
    union = set()
    for role in CONTEXTS:
        context = plan["contexts"][role]
        x0, y0, x1, y1 = context["maximum_bounds_xyxy"]
        require(
            all(type(v) is int for v in (x0, y0, x1, y1))
            and 0 <= x0 < x1 <= width
            and 0 <= y0 < y1 <= height,
            "Exact full H&E context escapes the root TIFF",
        )
        tiles = [
            ty * cols + tx
            for ty in range(y0 // th, (y1 - 1) // th + 1)
            for tx in range(x0 // tw, (x1 - 1) // tw + 1)
        ]
        require(
            context["compressed_tile_ids"] == tiles,
            "Context tile ids differ from independently enumerated bounds",
        )
        union.update(tiles)
    ranges = sorted((tile_span(root, i) for i in union), key=lambda r: r["start"])
    require(
        ranges == plan["ranges"],
        "Independent TIFF union does not match the frozen E372 plan",
    )
    reused, new = [], []
    for row in ranges:
        old = originals.get(row["tile_id"])
        if old is None:
            new.append(row)
            continue
        expected = (
            f"bytes {row['start']}-{row['end_inclusive']}/{source['native_bytes']}"
        )
        require(
            all(row[k] == old[k] for k in RANGE_FIELDS if k != "file")
            and old["status"] == 206
            and old["content_range"] == expected,
            "Original E370/E371 cache range differs from E367",
        )
        reused.append(
            row | {"cache_group": old["cache_group"], "body_sha256": old["body_sha256"]}
        )
    require(
        reused == plan["verified_reusable_tiles"] and new == plan["additional_ranges"],
        "Frozen reused/new tile classification differs from original receipts",
    )
    for kind, group in (("native", ranges), ("reusable", reused), ("additional", new)):
        require(
            plan[f"{kind}_range_count"] == len(group)
            and plan[f"{kind}_bytes"] == sum(row["bytes"] for row in group),
            "Frozen E372 tile counts or byte caps differ",
        )
    return root, reused, new


def load_scope(args):
    require(
        args.plan_sha256 == E372,
        "Expected the exact qualified P13 E372 context plan SHA",
    )
    plan = get_json(args.plan, args.plan_sha256)
    structure = get_json(REPORT / "e367-p13-native-structure.json", E367)
    scout = get_json(REPORT / "e370-p13-native-scout.json", E370)
    confirmation = get_json(REPORT / "e371-p13-native-confirmation.json", E371)
    require(
        confirmation["native_axis_and_origin_verified"] is True,
        "P13 held-out registration did not qualify",
    )
    ledger = {}
    for name, tiles in (
        ("E370_scout", scout["accepted_tiles"]),
        ("E371_fit_only", confirmation["fit_only_tile_receipts"]),
        ("E371_holdout_only", confirmation["new_holdout_only_tile_receipts"]),
    ):
        for tile in tiles:
            require(
                tile["tile_id"] not in ledger,
                "Duplicate previously accepted cache tile",
            )
            ledger[tile["tile_id"]] = tile | {"cache_group": name}
    root, reused, new = validate_scope(plan, structure, ledger)
    dirs = {
        "E370_scout": args.scout_cache,
        "E371_fit_only": args.confirmation_cache,
        "E371_holdout_only": args.confirmation_cache,
    }
    for directory in set(dirs.values()):
        require(
            directory.is_dir() and not directory.is_symlink(),
            "Original native cache directory changed",
        )
    paths = {}
    for row in reused:
        path = dirs[row["cache_group"]] / row["file"]
        private_file(path, row["body_sha256"])
        require(path.stat().st_size == row["bytes"], "Cached tile byte count changed")
        paths[row["tile_id"]] = path
    scope = {
        "experiment": "E373",
        "stage": "exact_context_transfer_receipt_for_review",
        "geometry_sha256": args.plan_sha256,
        "e367_structure_sha256": E367,
        "e370_scout_sha256": E370,
        "e371_confirmation_sha256": E371,
        "asset": {
            "url": plan["source"]["native_url"],
            "compressed_bytes": plan["source"]["native_bytes"],
        },
        "total_context_tile_bytes": plan["native_bytes"],
        "fixed_cached_body_bytes": plan["reusable_bytes"],
        "maximum_new_body_bytes": plan["additional_bytes"],
        "cached_tiles_no_network": reused,
        "exact_new_ranges": new,
    }
    return plan, root, scope, paths


def acquire(scope, review_sha, destination):
    destination.mkdir(mode=0o700)
    results = []
    for row in scope["exact_new_ranges"]:
        path = destination / row["file"]
        header = destination / f"tile-{row['tile_id']}.headers"
        expected = f"bytes {row['start']}-{row['end_inclusive']}/{scope['asset']['compressed_bytes']}"
        subprocess.run(
            [
                "curl",
                "--ipv4",
                "--proto",
                "=https",
                "--fail",
                "--silent",
                "--show-error",
                "--max-time",
                "60",
                "--max-filesize",
                str(row["bytes"]),
                "--header",
                "Accept-Encoding: identity",
                "--range",
                f"{row['start']}-{row['end_inclusive']}",
                "--dump-header",
                str(header),
                "--output",
                str(path),
                scope["asset"]["url"],
            ],
            check=True,
        )
        response = header.read_text().splitlines()
        fields = dict(line.lower().split(": ", 1) for line in response if ": " in line)
        require(
            response[0].split()[1] == "206"
            and fields.get("content-length") == str(row["bytes"])
            and fields.get("content-range") == expected
            and fields.get("content-encoding", "identity") == "identity"
            and path.stat().st_size == row["bytes"],
            f"Tile {row['tile_id']} did not return its exact admitted HTTP 206 interval",
        )
        record = row | {
            "status": 206,
            "content_range": expected,
            "body_sha256": private_file(path),
        }
        write(destination / f"tile-{row['tile_id']}.receipt.json", record)
        results.append(record)
    write(
        destination / "transport.json",
        {
            "experiment": "E373",
            "stage": "exact_native_context_additional_bodies",
            "geometry_sha256": scope["geometry_sha256"],
            "review_sha256": review_sha,
            "asset": scope["asset"],
            "reused_bodies_fetched": 0,
            "new_body_bytes": sum(r["bytes"] for r in results),
            "ranges": results,
        },
    )


def transport_tiles(scope, review_sha, receipt):
    private_file(receipt)
    data = json.loads(receipt.read_bytes())
    require(
        data["experiment"] == "E373"
        and data["stage"] == "exact_native_context_additional_bodies"
        and data["geometry_sha256"] == scope["geometry_sha256"]
        and data["review_sha256"] == review_sha
        and data["asset"] == scope["asset"]
        and data["reused_bodies_fetched"] == 0
        and data["new_body_bytes"] == scope["maximum_new_body_bytes"]
        and [{k: r[k] for k in RANGE_FIELDS} for r in data["ranges"]]
        == scope["exact_new_ranges"],
        "Exact E373 transfer receipt does not match the reviewed cap and tile set",
    )
    paths = {}
    for row in data["ranges"]:
        expected = f"bytes {row['start']}-{row['end_inclusive']}/{scope['asset']['compressed_bytes']}"
        path = receipt.parent / row["file"]
        require(
            row["status"] == 206 and row["content_range"] == expected,
            "Exact new tile response was not a 206",
        )
        private_file(path, row["body_sha256"])
        require(
            path.stat().st_size == row["bytes"], "New tile length differs from review"
        )
        paths[row["tile_id"]] = path
    return paths


def stitch(context, root, input_tiles):
    x0, y0, x1, y1 = context["maximum_bounds_xyxy"]
    tw, th = root["tile_size_xy"]
    rgb = np.empty((y1 - y0, x1 - x0, 3), dtype=np.uint8)
    coverage = np.zeros(rgb.shape[:2], dtype=bool)
    left, top = (x0 // tw) * tw, (y0 // th) * th
    mosaic = np.empty(
        (((y1 - 1) // th + 1) * th - top, ((x1 - 1) // tw + 1) * tw - left, 3),
        dtype=np.uint8,
    )
    for idx in context["compressed_tile_ids"]:
        tile = tile_span(root, idx)
        x, y = tile["tile_xy"]
        sx, sy = x * tw, y * th
        a, b, c, d = max(x0, sx), max(y0, sy), min(x1, sx + tw), min(y1, sy + th)
        dst = np.s_[b - y0 : d - y0, a - x0 : c - x0]
        require(
            a < c and b < d and not np.any(coverage[dst]),
            "A native RGB pixel is uncovered or duplicated",
        )
        rgb[dst] = input_tiles[idx][b - sy : d - sy, a - sx : c - sx]
        coverage[dst] = True
        mosaic[sy - top : sy - top + th, sx - left : sx - left + tw] = input_tiles[idx]
    require(
        np.all(coverage)
        and np.array_equal(rgb, mosaic[y0 - top : y1 - top, x0 - left : x1 - left]),
        "Independent whole-tile and intersected RGB stitches differ",
    )
    return rgb


def assemble(plan, root, scope, paths, args):
    new = transport_tiles(scope, args.review_sha256, args.receipt)
    require(
        not set(paths).intersection(new),
        "A cached native tile appears in new acquisition",
    )
    inputs = {}
    tw, th = root["tile_size_xy"]
    for idx, path in (paths | new).items():
        inputs[idx] = np.frombuffer(
            decode(path.read_bytes(), tw * th * 3), dtype=np.uint8
        ).reshape((th, tw, 3))
    args.destination.mkdir(mode=0o700)
    analysis = args.destination / "analysis"
    blind = args.destination / "blind"
    for directory in (analysis, blind):
        directory.mkdir(mode=0o700)
    aliases, records, unblinded, count = {}, [], {}, 0
    for role in CONTEXTS:
        context = plan["contexts"][role]
        pixels = stitch(context, root, inputs)
        png = analysis / f"{role}.png"
        Image.fromarray(pixels).save(png, compress_level=3)
        with Image.open(png, formats=["PNG"]) as reloaded:
            require(
                reloaded.mode == "RGB" and np.array_equal(np.asarray(reloaded), pixels),
                "Native PNG roundtrip differs",
            )
        require(
            np.array_equal(imagecodecs.png_decode(png.read_bytes()), pixels),
            "Independent native PNG decoder disagrees with assembled pixels",
        )
        identifier = f"F{secrets.token_hex(8)}"
        anonymous = blind / f"{identifier}.png"
        shutil.copyfile(png, anonymous)
        digest = private_file(png)
        private_file(anonymous, digest)
        h, w = pixels.shape[:2]
        count += h * w
        unblinded[role] = {
            "native_context_png": png.name,
            "native_context_sha256": digest,
            "maximum_bounds_xyxy": context["maximum_bounds_xyxy"],
            "rgb_dimensions_xy": [w, h],
            "native_tile_row_registration_verified": True,
        }
        aliases[identifier] = role
        records.append(
            {
                "alias": identifier,
                "file": anonymous.name,
                "png_sha256": digest,
                "rgb_dimensions_xy": [w, h],
            }
        )
    secrets.SystemRandom().shuffle(records)
    blind_manifest = blind / "fields.json"
    write(blind_manifest, {"fields": records})
    write(analysis / "blind-map.private.json", {"aliases": aliases})
    manifest = analysis / "crop-manifest.private.json"
    write(
        manifest,
        {
            "experiment": "E372",
            "assembly_experiment": "E373",
            "geometry_sha256": scope["geometry_sha256"],
            "review_sha256": args.review_sha256,
            "transport_receipt_sha256": hash_file(args.receipt),
            "independent_stitch_matches_every_context_pixel": True,
            "contexts": unblinded,
        },
    )
    write(
        analysis / "independent-rgb-readback.json",
        {
            "experiment": "E373",
            "geometry_sha256": scope["geometry_sha256"],
            "review_sha256": args.review_sha256,
            "crop_manifest_sha256": hash_file(manifest),
            "blind_view_manifest_sha256": hash_file(blind_manifest),
            "transport_receipt_sha256": hash_file(args.receipt),
            "checked_context_count": len(unblinded),
            "checked_rgb_pixels": count,
            "native_context_sha256": {
                role: row["native_context_sha256"] for role, row in unblinded.items()
            },
            "independent_stitch_matches_every_context_pixel": True,
            "independent_png_decode_matches_every_context_pixel": True,
            "opaque_copies_byte_equal_to_analysis_pngs": True,
        },
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("review", "acquire", "assemble"))
    for key in ("plan", "scout-cache", "confirmation-cache"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("out", "destination", "review", "receipt"):
        parser.add_argument(f"--{key}", type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--review-sha256")
    args = parser.parse_args()
    plan, root, scope, paths = load_scope(args)
    if args.stage == "review":
        require(args.out is not None, "Review requires a fresh exact output path")
        write(args.out, scope)
        return
    require(
        args.review and args.review_sha256 and args.destination,
        "An independently reviewed exact receipt and fresh destination are required",
    )
    require(
        get_json(args.review, args.review_sha256) == scope,
        "Reviewed P13 context bytes or cache plan differ",
    )
    if args.stage == "acquire":
        acquire(scope, args.review_sha256, args.destination)
        return
    require(
        args.receipt is not None,
        "Assembly requires an exact separate successful transfer receipt",
    )
    assemble(plan, root, scope, paths, args)


if __name__ == "__main__":
    main()
