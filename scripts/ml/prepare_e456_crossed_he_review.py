"""Re-alias exact, sealed E453 PNGs for two independent linked reader repeats."""

import argparse
import json
import os
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from random import SystemRandom

from PIL import Image

from scripts.ml import prepare_e426_blinded_he_reader_packets as native
from scripts.ml.prepare_e453_blinded_negative_review import (
    GRADES,
    PREVALENCE,
    VIEWS,
    alias,
)


SOURCE_SEAL_SHA = "bfa883939b1aef93d5e4986809268ff0ece45587409b513c431eb079a5edec62"
FEATURES = ("cohesive_epithelial_appearing_groups", "focus_or_artifact")
PROMPT = """# Blinded H&E appearance review

Review only this directory. Read `view_geometry.json` and inspect all ten members in the listed order. Every member has unmarked RGB views with a common center. Use the context and inset to help interpret the full footprint. Local context is available. Whole-slide RGB is unavailable.

Return a completed copy of `review_form.json` separately and retain its exact aliases. Grade the full footprint as `gradable`, `limited` or `ungradable`. Use `limited` when you can assess only part of the footprint or the interpretability of a feature is reduced. Use `ungradable` when appearance cannot be assessed. Give the supporting view alias, approximate location and concrete visible evidence for your grade. Record the uncertainty or `none observed` if the footprint has no meaningful visibility limit.

Use the provided prevalence bins for both features. Estimate cohesive epithelial-appearing groups over gradable tissue in the footprint. Estimate focus or artifact over the full footprint. Use `absent` only when the feature can be assessed and is visually absent. Use `uncertain` when you cannot support a bin, and for both features if the footprint is ungradable.

For each bin cite its supporting view alias and approximate location. Describe the visible shapes or arrangements that support the cohesive-group estimate. For focus or artifact, name the visible issue and local extent. For an absent call describe where you looked. For an uncertain call describe the specific ambiguity or visibility limit. Describe H&E appearance without inferring diagnosis, lineage, or why a footprint was selected.
"""
require = native.require


def load_pinned_json(path, checksum):
    return json.loads(native.pinned(path, checksum, private=True).read_bytes())


def source_members(reader_root, source_seal, source_seal_sha):
    native.owner(reader_root, directory=True)
    seal = load_pinned_json(source_seal, source_seal_sha)
    require(
        len(seal["packets"]) == 4
        and seal["allowed_gradability"] == list(GRADES)
        and seal["prevalence_codes"] == PREVALENCE,
        "Unexpected source blinding schema",
    )
    members, seen = [], set()
    package_sizes = []
    for package, record in seal["packets"].items():
        require(re.fullmatch(r"R[A-F0-9]{10}", package), "Invalid source packet alias")
        seen.add(package)
        folder = reader_root / package
        native.owner(folder, directory=True)
        geom = load_pinned_json(
            folder / "view_geometry.json",
            record["metadata_sha256"]["view_geometry.json"],
        )
        visits = geom["members_in_review_order"]
        require(
            geom["packet_alias"] == package
            and geom["whole_slide_rgb_available"] is False
            and [row["member_alias"] for row in visits]
            == record["members_in_review_order"],
            "Exact source geometry does not reconcile with the neutral seal",
        )
        package_sizes.append(len(visits))
        consumed = set()
        for row in visits:
            member = row["member_alias"]
            require(
                re.fullmatch(r"M[A-F0-9]{10}", member)
                and member not in seen
                and len(row["views"]) == 3,
                "Invalid source member or view count",
            )
            seen.add(member)
            sources = {}
            for view, (kind, side, pitch) in zip(row["views"], VIEWS, strict=True):
                name = view["png"]
                require(
                    re.fullmatch(r"V[A-F0-9]{10}\.png", name)
                    and name == view["view_alias"] + ".png"
                    and name not in seen
                    and view["view"] == kind
                    and view["width_height_px"] == [side, side]
                    and view["pitch_um_per_px"] == pitch,
                    "Sealed image geometry or alias changed",
                )
                pinned = record["pngs"][name]
                path = native.pinned(folder / name, pinned["sha256"], private=True)
                require(
                    path.stat().st_size == pinned["bytes"], "Sealed image size changed"
                )
                with Image.open(path, formats=("PNG",)) as png:
                    require(
                        png.mode == "RGB" and png.size == (side, side) and not png.info,
                        "Sealed image geometry or metadata changed",
                    )
                    png.verify()
                sources[kind] = {"source_png_private": name, **pinned}
                seen.add(name)
                consumed.add(name)
            members.append(
                {
                    "source_packet_private": package,
                    "source_member_private": member,
                    "sources": sources,
                }
            )
        require(
            consumed == set(record["pngs"]),
            "Neutral source seal includes additional raster entries",
        )
    require(
        len(members) == 10 and sorted(package_sizes) == [2, 2, 2, 4],
        "Exact ten E453 members required",
    )
    return members, seen


def plan_readers(members, source_aliases):
    rng = SystemRandom()
    seen = {key.removesuffix(".png") for key in source_aliases}
    result = {}
    orders = set()
    for _ in range(2):
        rows = members.copy()
        rng.shuffle(rows)
        order = tuple(r["source_member_private"] for r in rows)
        while order in orders:
            rng.shuffle(rows)
            order = tuple(r["source_member_private"] for r in rows)
        orders.add(order)
        packet = alias("R", seen)
        result[packet] = [
            row
            | {
                "member_alias": alias("M", seen),
                "views": {kind: alias("V", seen) for kind, _, _ in VIEWS},
            }
            for row in rows
        ]
    return result


def neutral_documents(packet, rows):
    def evidence():
        return {"view_alias": None, "approximate_location": None, "observation": None}

    geometry = {
        "packet_alias": packet,
        "whole_slide_rgb_available": False,
        "members_in_review_order": [
            {
                "member_alias": row["member_alias"],
                "views": [
                    {
                        "view": kind,
                        "view_alias": row["views"][kind],
                        "png": row["views"][kind] + ".png",
                        "width_height_px": [side, side],
                        "pitch_um_per_px": pitch,
                    }
                    for kind, side, pitch in VIEWS
                ],
            }
            for row in rows
        ],
    }
    form = {
        "packet_alias": packet,
        "allowed_gradability": GRADES,
        "prevalence_codes": PREVALENCE,
        "members": [
            {
                "member_alias": row["member_alias"],
                "gradability": None,
                "gradation_evidence": evidence(),
                "uncertainty_note": None,
                "evidence": {
                    key: {"prevalence": None, **evidence()} for key in FEATURES
                },
            }
            for row in rows
        ],
    }
    return geometry, form


def copy_views(rows, folder, reader_root):
    records = {}
    for row in rows:
        for kind, _, _ in VIEWS:
            original = row["sources"][kind]
            path = (
                reader_root
                / row["source_packet_private"]
                / original["source_png_private"]
            )
            data = native.pinned(path, original["sha256"], private=True).read_bytes()
            output = folder / (row["views"][kind] + ".png")
            with output.open("xb") as stream:
                stream.write(data)
            native.owner(output)
            require(
                output.read_bytes() == data
                and len(data) == original["bytes"]
                and native.sha(output) == original["sha256"],
                "Copied reader pixels differ from E453 source bytes",
            )
            records[output.name] = {"bytes": len(data), "sha256": original["sha256"]}
    return records


def build(reader_root, source_seal, source_seal_sha, output):
    native.owner(output.parent, directory=True)
    require(not output.exists() and not output.is_symlink(), "Use a fresh destination")
    members, aliases = source_members(reader_root, source_seal, source_seal_sha)
    source_inventory = Counter(
        view["sha256"] for row in members for view in row["sources"].values()
    )
    packets = plan_readers(members, aliases)
    staging = Path(tempfile.mkdtemp(prefix=".e456-", dir=output.parent))
    try:
        for name in ("readers", "blind", "custody"):
            (staging / name).mkdir(mode=0o700)
        receipts = {}
        for packet, rows in packets.items():
            folder = staging / "readers" / packet
            folder.mkdir(mode=0o700)
            geometry, form = neutral_documents(packet, rows)
            native.write(folder / "view_geometry.json", geometry)
            native.write(folder / "review_form.json", form)
            (folder / "reader_prompt.md").write_text(PROMPT, encoding="utf-8")
            metadata = {p.name: native.sha(p) for p in folder.iterdir()}
            images = copy_views(rows, folder, reader_root)
            require(
                Counter(i["sha256"] for i in images.values()) == source_inventory
                and set(metadata) | set(images)
                == {path.name for path in folder.iterdir()},
                "Expected one byte-identical copy of all sealed views per viewer",
            )
            for path in folder.iterdir():
                native.owner(path)
            receipts[packet] = {
                "metadata_sha256": metadata,
                "pngs": images,
                "members_in_review_order": [row["member_alias"] for row in rows],
            }
        neutral = staging / "blind/packet-seal.private.json"
        crosswalk = staging / "custody/source-member-crosswalk.private.json"
        native.write(
            neutral,
            {
                "packets": receipts,
                "feature_names": FEATURES,
                "allowed_gradability": GRADES,
                "prevalence_codes": PREVALENCE,
            },
        )
        native.write(
            crosswalk,
            {
                "source_neutral_seal_sha256": source_seal_sha,
                "routes_by_packet_alias": packets,
            },
        )
        completed = {
            "experiment": "E456",
            "status": "verified_crossed_reader_packets",
            "packets": len(receipts),
            "members_per_reader": len(members),
            "views_per_reader": sum(source_inventory.values()),
            "verified_png_copies": sum(len(v["pngs"]) for v in receipts.values()),
            "verified_copy_bytes": sum(
                x["bytes"] for v in receipts.values() for x in v["pngs"].values()
            ),
            "all_output_png_bytes_equal_sealed_sources": True,
            "source_neutral_seal_sha256": source_seal_sha,
            "neutral_packet_seal_sha256": native.sha(neutral),
            "source_crosswalk_sha256": native.sha(crosswalk),
            "worker_sha256": native.sha(Path(__file__)),
        }
        native.write(staging / "blind/preparation-receipt.private.json", completed)
        os.rename(staging, output)
        return completed
    except (OSError, ValueError, TypeError, KeyError, KeyboardInterrupt):
        shutil.rmtree(staging)
        raise


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sealed-reader-root", type=Path, required=True)
    parser.add_argument("--neutral-source-seal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(
        args.sealed_reader_root, args.neutral_source_seal, SOURCE_SEAL_SHA, args.output
    )
    print(native.encoded(result).decode(), end="")


if __name__ == "__main__":
    main()
