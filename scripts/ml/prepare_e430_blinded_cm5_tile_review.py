"""Seal neutral owner-only reader packets for the exact E429 primary tiles."""

import argparse
import json
import os
import secrets
import shutil
from collections import defaultdict
from pathlib import Path
from random import SystemRandom

import numpy as np
import prepare_e426_blinded_he_reader_packets as native
from PIL import Image


LOCK_SHA = "2786e0aeb6b1309c16c32fef9934a44823d9e5a2e26b84e852c39dac3f9fa3b6"
SIDE = 896
PROMPT = """# Blinded native H&E tile review

Review only this packet. Each named PNG is one 896 by 896 native RGB tile.
Its exact scale is given in tile_geometry.json. Inspect every image in the
provided order. Return a completed copy of review_form.json and preserve
the exact aliases. Do not edit the packet.

For each tile record gradability as gradable, limited, or ungradable, and
give a short uncertainty note explaining any limits. Score each appearance
with one prevalence code from the form. Use the fraction of gradable tissue
for apparent cohesive epithelial groups, fibrous-appearing stroma,
cellular-appearing stroma, lumina or clefts, and small dark cells. Estimate
focus problems and technical artifacts over the full tile. Score each feature
separately. The estimates need not sum across features.

Use absent only when the feature can be assessed and occupies 0%. Otherwise
estimate above 0% through 10%, above 10% through 30%, above 30% through 60%,
or above 60%. Use uncertain when the feature or bin cannot be judged.
Describe H&E appearance without assigning unverified cell identity,
diagnosis, invasiveness or clinical interpretation.
"""


def field_key(case, field):
    return case, field


def source_plan(args, lock):
    pins = lock["input_sha256"]
    display = lock["display"]
    require = native.require
    native.pinned(Path(native.__file__), pins["e426_source_verification_worker"])
    release = json.loads(native.pinned(args.e420_complete, pins["e420_complete"]).read_bytes())
    source = {
        field_key(delivery["case"], delivery["field"]): (plan, delivery)
        for plan, delivery in native.source_geometry(args.source, release)
    }
    results = json.loads(native.pinned(args.e429_result, pins["e429_aggregate"]).read_bytes())
    require(
        results["experiment"] == "E429" and results["protocol_sha256"] == pins["e429_protocol"]
        and results["owner_primary_pair_plan_sha256"] == pins["e429_primary_route"]
        and results["overall_support"]["primary_adverse_pair"] == {"fields": 12, "distinct_cases": 4}
        and len(results["fields"]) == 12 and all(row["selected_primary_pair"] for row in results["fields"])
        and results["view_or_learned_model_output_opened"] is False,
        "Expected the original frozen E429 primary phase-zero pair plan",
    )
    exact = json.loads(native.pinned(args.primary_route, pins["e429_primary_route"], private=True).read_bytes())
    cases = defaultdict(list)
    used = set()
    for row in exact:
        key = field_key(row["case_private"], row["field_private"])
        require(
            set(row) == {"case_private", "field_private", "field_row_indices_private",
                         "target_native_xyxy_private", "comparator_native_xyxy_private"}
            and key not in used
            and len(row["field_row_indices_private"]) == len(set(row["field_row_indices_private"])) == 2,
            "The sealed primary route contains an unexpected pair or phase",
        )
        used.add(key)
        plan, delivered = source[key]
        x0, y0, x1, y1 = field = delivered["canonical_l0_xyxy"]
        require(
            all(abs(pitch - display["native_pitch_um_per_px"]) <= 1e-12
                for pitch in plan["native_pitch_um_xy"]),
            "Original exact native sampling differs",
        )
        clips = []
        for member in ("target", "comparator"):
            box = row[f"{member}_native_xyxy_private"]
            lft, top, rgt, btm = box
            require(
                all(type(p) is int and p % 4 == 0 for p in box)
                and rgt - lft == btm - top == SIDE
                and x0 <= lft < rgt <= x1 and y0 <= top < btm <= y1,
                "A frozen primary 896-pixel footprint leaves its verified native field",
            )
            clips.append(box)
            cases[key[0]].append({
                "case_private": key[0], "field_private": key[1],
                "member_private": member, "original_field_id_private": delivered["field_id"],
                "canonical_native_bounds_private": field, "native_tile_bounds_private": box,
                "array_path_private": delivered["canonical_rgb_npy_path"],
                "array_sha256_private": delivered["canonical_rgb_sha256"],
                "array_shape_private": delivered["canonical_rgb_shape_yx3"],
                "local_xyxy_private": [lft - x0, top - y0, rgt - x0, btm - y0],
            })
        a, b = clips
        overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
        require(overlap == 0, "Primary matched images overlap at the original native coordinates")
    require(used == set(source) and len(used) == display["expected_fields"]
            and len(cases) == display["expected_packets"]
            and sum(map(len, cases.values())) == display["expected_views"]
            and sorted(map(len, cases.values())) == [4, 4, 8, 8],
            "Exactly twelve original primary pairs must remain in the four fixed case packets")
    require(all(len({tuple(row["native_tile_bounds_private"]) for row in rows}) == len(rows)
                for rows in cases.values()), "Duplicate native crop inside a case")
    budget = 24 * native.png_cap((SIDE, SIDE))
    require(
        display["decoded_rgb_bytes"] == 24 * SIDE**2 * 3 and budget == display["display_png_cap_bytes"],
        "Exact native RGB and PNG geometry budget changed",
    )
    return release, cases


def blinded_plan(cases):
    output = {}
    seen = set()
    shuffle = SystemRandom().shuffle
    for rows in cases.values():
        alias = "R" + secrets.token_hex(5).upper()
        require = native.require
        require(alias not in output, "Neutral packet alias collision")
        copy = list(rows)
        shuffle(copy)
        visits = []
        for row in copy:
            tile = "T" + secrets.token_hex(5).upper()
            require(tile not in seen, "Neutral tile alias collision")
            seen.add(tile)
            visits.append({**row, "tile_alias": tile, "png_name": tile + ".png"})
        output[alias] = visits
    return output


def verify_and_render(source, rows, packet_root):
    by_field = defaultdict(list)
    for alias, visits in rows.items():
        for tile in visits:
            by_field[tile["original_field_id_private"]].append((alias, tile))
    receipts = defaultdict(dict)
    for pair in by_field.values():
        first = pair[0][1]
        source_path = Path(first["array_path_private"])
        require = native.require
        require(source_path.resolve().is_relative_to(source.resolve()) and len(pair) == 2
                and all(tile["array_path_private"] == first["array_path_private"]
                        and tile["array_sha256_private"] == first["array_sha256_private"] for _, tile in pair),
                "Pinned native source is outside the verified owner-only E420 root")
        pixels = np.load(
            native.pinned(source_path, first["array_sha256_private"], private=True),
            allow_pickle=False, mmap_mode="r",
        )
        require(pixels.dtype == np.uint8 and list(pixels.shape) == first["array_shape_private"]
                and pixels.flags.c_contiguous, "Official canonical RGB array shape or dtype changed")
        for alias, tile in pair:
            x0, y0, x1, y1 = tile["local_xyxy_private"]
            crop = pixels[y0:y1, x0:x1, :]
            require(crop.shape == (SIDE, SIDE, 3), "Original native crop lost part of its footprint")
            output = packet_root / alias / tile["png_name"]
            image = native.save_png(output, crop, (SIDE, SIDE))
            with Image.open(output, formats=("PNG",)) as reopened:
                require(np.array_equal(np.asarray(reopened), crop), "Lossless PNG pixels differ from E420")
            receipts[alias][tile["png_name"]] = image
    return receipts


def packet_docs(alias, visits, spec):
    return {
        "tile_geometry.json": {
            "packet_alias": alias,
            "view_wh_px": spec["display"]["native_tile_width_height_px"],
            "display_pitch_um_per_px": spec["display"]["native_pitch_um_per_px"],
            "tile_order": [tile["png_name"] for tile in visits],
        },
        "review_form.json": {
            "packet_alias": alias,
            "allowed_gradability": spec["review_form"]["gradability"],
            "prevalence_codes": spec["review_form"]["prevalence_states"],
            "feature_order": spec["review_form"]["feature_order"],
            "tiles": [{
                "tile_alias": tile["tile_alias"], "gradability": None, "uncertainty_note": None,
                "prevalence": dict.fromkeys(spec["review_form"]["feature_order"]),
            } for tile in visits],
        },
    }


def write_artifacts(args, lock, release, cases):
    require = native.require
    display = lock["display"]
    require(shutil.disk_usage(args.destination.parent).free >= display["display_png_cap_bytes"] + 2_000_000,
            "Insufficient free space for bounded exact tile PNGs")
    args.destination.mkdir(mode=0o700)
    readers, custody, blind = (args.destination / name for name in ("readers", "custody", "blind"))
    for path in (readers, custody, blind):
        path.mkdir(mode=0o700)
        native.owner(path, directory=True)
    rows = blinded_plan(cases)
    routing = custody / "exact-primary-pair-routing.private.json"
    native.write(routing, {
        "experiment": "E430", "protocol_sha256": LOCK_SHA,
        "original_e429_primary_routes_sha256": lock["input_sha256"]["e429_primary_route"],
        "verified_e420_native_handoff_sha256": release["hashes"]["handoff"],
        "routes_by_packet_alias": rows,
    })
    route_digest = native.sha(routing)
    packet_seals = {}
    for alias, visits in rows.items():
        folder = readers / alias
        folder.mkdir(mode=0o700)
        for name, value in packet_docs(alias, visits, lock).items():
            native.write(folder / name, value)
        with (folder / "reader_prompt.md").open("x", encoding="utf-8") as stream:
            stream.write(PROMPT)
        packet_seals[alias] = {
            "tile_aliases_in_reader_order": [tile["tile_alias"] for tile in visits],
            "supporting_files_sha256": {
                name: native.sha(folder / name) for name in ("review_form.json", "reader_prompt.md", "tile_geometry.json")
            },
        }
    pc = verify_and_render(args.source, rows, readers)
    size = 0
    count = 0
    for alias, receipt in packet_seals.items():
        receipt["png_files"] = pc[alias]
        allowed = set(receipt["supporting_files_sha256"]) | set(receipt["png_files"])
        folder = readers / alias
        require({entry.name for entry in folder.iterdir()} == allowed, "Unexpected file in a blind reader packet")
        for name in sorted(allowed):
            native.owner(folder / name)
        size += sum(f["bytes"] for f in receipt["png_files"].values())
        count += len(receipt["png_files"])
    require(count == display["expected_views"] and size <= display["display_png_cap_bytes"]
            and native.sha(routing) == route_digest, "Frozen route or blinded tile scope changed during render")
    seal = blind / "packet-lock.private.json"
    native.write(seal, {
        "experiment": "E430", "protocol_sha256": LOCK_SHA,
        "packets": packet_seals, "review_form": lock["review_form"],
    })
    blind_digest = native.sha(seal)
    manifest = custody / "preparation-receipt.private.json"
    native.write(manifest, {
        "experiment": "E430", "protocol_sha256": LOCK_SHA,
        "routing_sha256": route_digest, "blind_lock_sha256": blind_digest,
        "worker_sha256": native.sha(Path(__file__)),
    })
    native.write(args.output, {
        "experiment": "E430", "status": "sealed_owner_only_blinded_native_tiles",
        "protocol_sha256": LOCK_SHA,
        "worker_sha256": native.sha(Path(__file__)),
        "owner_only_preparation_receipt_sha256": native.sha(manifest),
        "owner_only_blind_lock_sha256": blind_digest,
        "owner_only_private_route_sha256": route_digest,
        "e429_primary_phase_zero_pairs": display["expected_fields"], "owner_only_packets": len(rows),
        "tiles": count, "tiles_per_packet_sorted": sorted(map(len, rows.values())),
        "native_tile_wh_px": display["native_tile_width_height_px"],
        "native_pitch_um_per_px": display["native_pitch_um_per_px"],
        "decoded_rgb_bytes": display["decoded_rgb_bytes"],
        "display_png_bytes": size, "display_png_cap_bytes": display["display_png_cap_bytes"],
        "all_encoded_tiles_pixel_exact_to_source_crops": True,
        "all_12_verified_native_array_hashes_reproduced": True,
        "target_comparator_pairing_visible_to_readers": False,
        "reader_interpretations_completed": 0,
    })


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("lock", "e420_complete", "source", "e429_result", "primary_route", "output"):
        parser.add_argument("--" + arg.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    native.owner(args.source, directory=True)
    lock = json.loads(native.pinned(args.lock, LOCK_SHA).read_bytes())
    release, cases = source_plan(args, lock)
    if args.destination is None:
        native.write(args.output, {
            "experiment": "E430", "status": "exact_primary_geometry_verified_without_image_reads",
            "registered_case_count": len(cases), "registered_pair_count": sum(map(len, cases.values())) // 2,
            "native_tile_views": sum(map(len, cases.values())),
            "native_tile_wh_px": lock["display"]["native_tile_width_height_px"],
            "native_pitch_um_per_px": lock["display"]["native_pitch_um_per_px"],
            "display_png_cap_bytes": lock["display"]["display_png_cap_bytes"],
        })
        return
    native.owner(args.destination.parent, directory=True)
    write_artifacts(args, lock, release, cases)


if __name__ == "__main__":
    main()
