"""Prepare owner-private calibrated appearance-only reader packets from E420."""

import argparse
import hashlib
import json
import os
import secrets
import shutil
import stat
from collections import Counter, defaultdict
from pathlib import Path
from random import SystemRandom

import numpy as np
from PIL import Image


LOCK_SHA = "8bc77c188ad433c8a9116109b9b3b277e351d9b7f91d4bdf68db6a53b2ea5e67"
DETAIL_SIDE = 1024
OVERVIEW_FACTOR = 5
SOURCE_CHUNK = 500
PNG_PAD = 65536
PROMPT = """# Blinded H&E appearance review

Review only this packet. Treat every numbered field as a view of one slide. The
overview covers the complete supplied field. Its corresponding detail is
displayed at original pixel sampling. Read view_geometry.json for physical
pitch, exact local boundaries and any unavailable view.

Return a completed copy of review_form.json. Keep fields and view aliases as
provided. Give a disposition for each exact view and for its field as a whole
using gradable, limited, ungradable, or unavailable. Include the reason for
each view disposition and describe the approximate field-local location where
possible.

Give each of the seven field features a fixed state of present, absent, or
uncertain. Use absent when the relevant appearance was assessable and you
did not see it. Use uncertain when gradability or appearance impedes a reliable
call. In each observation give the supporting overview or detail alias and
approximate location, including the distribution of small dark cells and
the type and severity of focus or technical artifacts when visible.

Use the observations and uncertainty fields for any important overview/detail
differences and limits. Describe what you can see on H&E without assigning
unverified cell identity, diagnosis, invasiveness or assay interpretation.
Give a short slide-level synthesis grounded in exact view aliases.
"""


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def owner(path, *, directory=False):
    info = path.stat(follow_symlinks=False)
    type_check = stat.S_ISDIR if directory else stat.S_ISREG
    require(type_check(info.st_mode) and info.st_uid == os.getuid() and info.st_mode & 0o077 == 0,
            "Expected an owner-only regular artifact or directory")


def pinned(path, expected, *, private=False):
    if private:
        owner(path)
    require(not path.is_symlink() and sha(path) == expected, "Pinned artifact digest changed")
    return path


def write(path, value):
    with path.open("xb") as stream:
        stream.write(encoded(value))


def source_geometry(source, complete):
    hashes = complete["hashes"]
    docs = {
        key: json.loads(pinned(source / name, hashes[key], private=True).read_bytes())
        for key, name in (
            ("plan", "request-plan.private.json"), ("handoff", "handoff.private.json"),
            ("first", "first/receipt.private.json"), ("remaining", "remaining/receipt.private.json"),
        )
    }
    plan, handoff = docs["plan"], docs["handoff"]
    require(
        complete["status"] == "verified_12_fields" and len(plan["fields"]) == len(handoff["fields"]) == 12
        and all(doc["experiment"] == "E420" and doc["e418_plan_sha256"] == plan["e418_plan_sha256"]
                for doc in docs.values())
        and all(docs[key]["e420_request_plan_sha256"] == hashes["plan"]
                for key in ("first", "remaining", "handoff"))
        and all(docs[key]["stage"] == key and docs[key]["status"] == "verified"
                for key in ("first", "remaining"))
        and len(docs["first"]["fields"]) == 1 and len(docs["remaining"]["fields"]) == 11
        and docs["first"]["fields"] + docs["remaining"]["fields"] == handoff["fields"],
        "Expected the exact twelve official E420 native field handoffs",
    )
    pairs = list(zip(plan["fields"], handoff["fields"], strict=True))
    require(len({record["field_id"] for _, record in pairs}) == 12, "Duplicate official native field ID")
    for spec, record in pairs:
        reg = record["registration"]
        left, top, right, bottom = spec["required_grid_aligned_l0_xyxy"]
        require(
            all(spec[key] == record[key] for key in ("field_id", "case", "field", "source_locator",
                                                   "source_metadata_sha256", "original_mask_geometry_sha256"))
            and spec["required_grid_aligned_l0_xyxy"] == record["canonical_l0_xyxy"]
            and record["canonical_rgb_shape_yx3"] == [bottom - top, right - left, 3]
            and reg["correlation"] >= 0.90 and reg["max_abs_shift_l2_pixels"] <= 2
            and reg["local_anchor_correlation"] >= 0.90 and reg["local_anchor_max_abs_shift_l2_pixels"] <= 2
            and (spec["l0_anchor_path"] is None or reg["retained_l0_anchor_verified"]),
            "A source field differs from its official geometry or registration proof",
        )
    return pairs


def detail_box(width, height, anchor):
    left, top, right, bottom = anchor
    if width < DETAIL_SIDE or height < DETAIL_SIDE:
        return None, "canonical field axis is shorter than 1,024 native pixels"
    if not (0 <= left < right <= width and 0 <= top < bottom <= height
            and right - left == bottom - top == 512):
        return None, "frozen 512 × 512 registration anchor is outside the canonical field or has invalid extent"
    centered = ((left + right) // 2 - DETAIL_SIDE // 2, (top + bottom) // 2 - DETAIL_SIDE // 2)
    x, y = (max(0, min(p, cap - DETAIL_SIDE)) for p, cap in zip(centered, (width, height), strict=True))
    return [x, y, x + DETAIL_SIDE, y + DETAIL_SIDE], (
        "centered" if (x, y) == centered else "translated_to_fit"
    )


def geometry(pair, pitch):
    spec, record = pair
    height, width, _ = record["canonical_rgb_shape_yx3"]
    require(all(abs(p - pitch) <= 1e-12 for p in spec["native_pitch_um_xy"]),
            "Frozen native pitch differs")
    require(width > 0 and height > 0 and width % OVERVIEW_FACTOR == height % OVERVIEW_FACTOR == 0,
            "Canonical field does not support full exact fivefold BOX display")
    x, y = record["canonical_l0_xyxy"][:2]
    anchor = [coord - off for coord, off in zip(spec["historical_l0_anchor_xyxy"], (x, y, x, y), strict=True)]
    detail, disposition = detail_box(width, height, anchor)
    views = [{
        "view": "overview", "availability": "available",
        "native_field_local_xyxy_half_open": [0, 0, width, height],
        "display_wh_px": [width // OVERVIEW_FACTOR, height // OVERVIEW_FACTOR],
        "display_pitch_um_per_px": pitch * OVERVIEW_FACTOR,
    }, {
        "view": "detail", "availability": "available" if detail is not None else "unavailable",
        "native_field_local_xyxy_half_open": detail,
        "display_wh_px": [DETAIL_SIDE, DETAIL_SIDE] if detail is not None else None,
        "display_pitch_um_per_px": pitch if detail is not None else None,
    }]
    if detail is None:
        views[1]["reason"] = disposition
    return views, disposition


def png_cap(size):
    width, height = size
    return 3 * width * height + height + PNG_PAD


def bounds(pairs, pitch):
    cases = defaultdict(list)
    stats = Counter()
    overview = Counter()
    for pair in pairs:
        views, disposition = geometry(pair, pitch)
        cases[pair[1]["case"]].append((pair, views, disposition))
        stats.update({"fields": 1})
        if disposition == "translated_to_fit":
            stats.update({"detail_clamped": 1})
        if views[1]["availability"] == "unavailable":
            stats.update({"unavailable_details": 1})
        for view in views:
            if view["availability"] == "unavailable":
                continue
            width, height = view["display_wh_px"]
            stats.update({"views": 1, "display_rgb_bytes": 3 * width * height,
                          "display_png_cap_bytes": png_cap((width, height))})
            if view["view"] == "overview":
                overview[width, height] += 1
    return cases, {
        **stats, "packets": len(cases), "detail_clamped": stats["detail_clamped"],
        "unavailable_details": stats["unavailable_details"],
        "fields_per_packet_sorted": sorted(map(len, cases.values())),
        "overview_dimensions_wh": [{"wh": list(wh), "count": n} for wh, n in sorted(overview.items())],
    }


def exact_overview(pixels):
    height, width = pixels.shape[:2]
    factor = OVERVIEW_FACTOR
    result = np.empty((height // factor, width // factor, 3), dtype=np.uint8)
    for lo in range(0, height, SOURCE_CHUNK):
        hi = min(height, lo + SOURCE_CHUNK)
        block = pixels[lo:hi].reshape((hi - lo) // factor, factor, width // factor, factor, 3)
        channel_sums = block.sum(axis=(1, 3), dtype=np.uint16)
        result[lo // factor:hi // factor] = (channel_sums + factor**2 // 2) // factor**2
    return result


def synthetic_proof():
    yy, xx = np.indices((1050, 70), dtype=np.uint16)
    rgb = np.stack(((yy + 7 * xx) % 256, (2 * yy + xx) % 256, (9 * yy + 11 * xx) % 256), axis=-1).astype(np.uint8)
    offsets = [(dy, dx) for dy in range(OVERVIEW_FACTOR) for dx in range(OVERVIEW_FACTOR)]
    expected = sum(rgb[dy::5, dx::5].astype(np.uint16) for dy, dx in offsets)
    require(np.array_equal(exact_overview(rgb), (expected + 12) // 25),
            "Chunked overview differs from independent literal 25-pixel BOX sums")
    require(detail_box(1800, 1800, (200, 200, 712, 712)) == ([0, 0, 1024, 1024], "translated_to_fit"),
            "Fixed same-size near-edge translation failed")
    require(detail_box(1800, 1900, (1200, 1300, 1712, 1812)) == ([776, 876, 1800, 1900], "translated_to_fit"),
            "Fixed same-size opposite-edge translation failed")
    require(detail_box(1600, 1600, (544, 544, 1056, 1056)) == ([288, 288, 1312, 1312], "centered"),
            "Fixed centered detail failed")
    require(detail_box(1000, 1500, (0, 0, 512, 512))[0] is None
            and detail_box(1500, 1500, (1200, 1200, 1712, 1712))[0] is None,
            "Ineligible detail did not remain unavailable")


def alias_plan(cases, readers):
    randomized = SystemRandom()
    routes = []
    for case, fields in cases.items():
        names = list(fields)
        randomized.shuffle(names)
        code = "R" + secrets.token_hex(5).upper()
        for number, (pair, views, disposition) in enumerate(names, 1):
            route = pair[1]
            display = []
            for view in views:
                # The renderer consumes this plan unchanged when it opens canonical RGB.
                name = f"V{number:02d}-{view['view']}"
                display.append({
                    **view, "view_alias": name,
                    "filename": name + ".png" if view["availability"] == "available" else None,
                })
            routes.append({
                "packet_alias": code, "field_alias": f"V{number:02d}", "case_private": case,
                "original_field_private": route["field"], "original_field_id_private": route["field_id"],
                "source_rgb_npy_private": route["canonical_rgb_npy_path"],
                "source_rgb_sha256_private": route["canonical_rgb_sha256"],
                "source_rgb_shape_private": route["canonical_rgb_shape_yx3"],
                "canonical_native_xyxy_private": route["canonical_l0_xyxy"],
                "historical_anchor_native_xyxy_private": pair[0]["historical_l0_anchor_xyxy"],
                "detail_geometry_disposition_private": disposition, "views": display,
                "reader_directory_private": str(readers / code),
            })
    require(len({entry["packet_alias"] for entry in routes}) == len(cases), "Neutral alias collision")
    return routes


def save_png(path, pixels, size):
    image = Image.fromarray(pixels)
    require(image.mode == "RGB" and image.size == tuple(size), "Exact view shape changed")
    with path.open("xb") as stream:
        image.save(stream, format="PNG", compress_level=6)
    require(path.stat().st_size <= png_cap(size), "PNG exceeded the locked display cap")
    with Image.open(path, formats=("PNG",)) as reopened:
        require(reopened.size == tuple(size) and reopened.mode == "RGB" and not reopened.info,
                "Display image was rewritten or carries unexpected metadata")
        reopened.verify()
    owner(path)
    return {"bytes": path.stat().st_size, "sha256": sha(path)}


def render(route, source_root):
    source = Path(route["source_rgb_npy_private"])
    require(source.resolve().is_relative_to(source_root.resolve()), "Canonical image source escaped verified owner root")
    path = pinned(source, route["source_rgb_sha256_private"], private=True)
    pixels = np.load(path, allow_pickle=False, mmap_mode="r")
    require(pixels.dtype == np.uint8 and list(pixels.shape) == route["source_rgb_shape_private"]
            and pixels.flags.c_contiguous, "Canonical uint8 RGB storage changed")
    output = Path(route["reader_directory_private"])
    files = {}
    for view in route["views"]:
        if view["availability"] == "unavailable":
            continue
        x0, y0, x1, y1 = view["native_field_local_xyxy_half_open"]
        sample = pixels[y0:y1, x0:x1, :]
        if view["view"] == "overview":
            sample = exact_overview(sample)
        receipt = save_png(output / view["filename"], sample, view["display_wh_px"])
        receipt["view_geometry_sha256"] = digest(view)
        files[view["filename"]] = receipt
    return files


def review_form(code, fields, structured):
    features = structured["features"]
    return {
        "packet_alias": code,
        "allowed_field_and_view_gradability": structured["gradability"],
        "allowed_feature_states": structured["feature_states"],
        "fields": [{
            "field_alias": row["field_alias"], "field_gradability": None,
            "view_dispositions": [{
                "view_alias": view["view_alias"], "gradability": None, "reason": None,
            } for view in row["views"]],
            "features": {feature: {"state": None, "observation": None} for feature in features},
            "observations": None, "uncertainty": None,
        } for row in fields],
        "slide_synthesis": None,
    }


def prepare(args, sealed, cases, stat_totals, complete, structured):
    require(shutil.disk_usage(args.destination.parent).free >= stat_totals["display_png_cap_bytes"] + 2_000_000,
            "Insufficient free space for bounded owner-only packets")
    args.destination.mkdir(mode=0o700)
    readers = args.destination / "readers"
    custody = args.destination / "custody"
    for directory in (readers, custody):
        directory.mkdir(mode=0o700)
        owner(directory, directory=True)
    routes = alias_plan(cases, readers)
    plan_path = custody / "routes-and-geometry.private.json"
    write(plan_path, {"source_receipts_sha256": complete["hashes"], "records": routes})
    route_digest = sha(plan_path)
    public = defaultdict(list)
    for route in routes:
        public[route["packet_alias"]].append({"field_alias": route["field_alias"], "views": route["views"]})
    receipts = {}
    for code, fields in public.items():
        path = readers / code
        path.mkdir(mode=0o700)
        owner(path, directory=True)
        write(path / "view_geometry.json", {"packet_alias": code, "fields": fields})
        write(path / "review_form.json", review_form(code, fields, structured))
        with (path / "reader_prompt.md").open("x", encoding="utf-8") as stream:
            stream.write(PROMPT)
        receipts[code] = {"files": {}, "supporting_files_sha256": {
            name: sha(path / name) for name in ("view_geometry.json", "review_form.json", "reader_prompt.md")
        }}
    for route in routes:
        receipts[route["packet_alias"]]["files"].update(render(route, args.source))
    total = sum(file["bytes"] for packet in receipts.values() for file in packet["files"].values())
    count = sum(len(packet["files"]) for packet in receipts.values())
    require(count == stat_totals["views"] and total <= stat_totals["display_png_cap_bytes"]
            and sha(plan_path) == route_digest, "Rendered packet count, size or frozen route digest changed")
    for code, packet in receipts.items():
        path = readers / code
        require({entry.name for entry in path.iterdir()} == set(packet["files"]) | set(packet["supporting_files_sha256"]),
                "An unexpected file entered a blinded reader directory")
        for name in (*packet["files"], *packet["supporting_files_sha256"]):
            owner(path / name)
    seal = custody / "packet-seal.private.json"
    write(seal, {
        "experiment": "E426", "lock_sha256": sealed, "worker_sha256": sha(Path(__file__)),
        "route_plan_sha256": route_digest, "packets": receipts,
    })
    write(args.output, {
        "experiment": "E426", "status": "sealed_owner_only_blinded_reader_packets",
        "lock_sha256": sealed, "worker_sha256": sha(Path(__file__)), "owner_packet_seal_sha256": sha(seal),
        "registered_source_handoff_sha256": complete["hashes"]["handoff"],
        **stat_totals, "display_png_bytes": total,
        "native_pitch_um_per_px": 0.242797397769517,
        "overview_downsample": OVERVIEW_FACTOR, "native_detail_side_px": DETAIL_SIDE,
        "synthetic_exact_box_and_edge_geometry_fixture_passed": True,
        "all_source_array_hashes_verified_before_display_render": True,
        "blank_predeclared_field_forms": stat_totals["fields"],
        "fixed_reader_features_per_field": len(structured["features"]),
        "reader_interpretations_completed": 0,
    })


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--e420-complete", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    owner(args.source, directory=True)
    lock = json.loads(pinned(args.lock, LOCK_SHA).read_bytes())
    complete = json.loads(pinned(args.e420_complete, lock["e420_complete_sha256"]).read_bytes())
    frozen = lock["frozen_view_geometry"]
    cases, totals = bounds(source_geometry(args.source, complete), frozen["native_pitch_um_per_pixel"])
    require(all(totals[key] == expected for key, expected in frozen["geometry_only_expectation"].items()),
            "Fixed reader view count or budget changed")
    synthetic_proof()
    if args.destination is None:
        write(args.output, {"experiment": "E426", "status": "locked_geometry_only", **totals})
        return
    require(args.destination.is_absolute(), "Use a bounded owner-private destination")
    prepare(args, LOCK_SHA, cases, totals, complete, lock["review_form"])


if __name__ == "__main__":
    main()
