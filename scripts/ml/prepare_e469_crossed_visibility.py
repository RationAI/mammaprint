"""Prepare two role-neutral packets after complete E468 native verification."""

import argparse
import os
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.ml import acquire_e468_fresh_visibility_native as restored
from scripts.ml import close_e456_crossed_he_review as closure
from scripts.ml import prepare_e426_blinded_he_reader_packets as native
from scripts.ml import prepare_e456_crossed_he_review as crossed
from scripts.ml.prepare_e453_blinded_negative_review import CONTEXT, VIEWS, views_for


REPORT = Path("outputs/mask-error-driven-loop-20261205")
PROTOCOL = REPORT / "e469-crossed-outcome-neutral-visibility-protocol.md"
PROTOCOL_SHA = "e2127beab3911845b91186f6bcafef5c3ce0d9d26d6e82014f98561e97d7d100"
MEMBERS = 16
PROMPT = crossed.PROMPT.replace("all ten members", "all sixteen members")
require = native.require
HEX = re.compile(r"[a-f0-9]{64}")


def pinned_document(path, sha, limit=200_000):
    require(HEX.fullmatch(sha), "Expected an exact receipt digest")
    return closure.parse(restored.transport.read_private(path, sha, limit=limit))


def visible_geometry(row, slot, field):
    frame = f"S{slot:02d}-F{field:02d}"
    x, y = row["native_l2_origin"]
    footprint = [4 * x, 4 * y, 4 * x + restored.FOOTPRINT, 4 * y + restored.FOOTPRINT]
    margin = restored.MARGIN
    bounds = [
        footprint[0] - margin,
        footprint[1] - margin,
        footprint[2] + margin,
        footprint[3] + margin,
    ]
    require(
        row["frame_id"] == frame
        and row["source_slot"] == slot
        and row["field_slot"] == field
        and row["footprint_native_xyxy"] == footprint
        and row["context_native_xyxy"] == bounds
        and min(bounds[:2]) >= 0,
        "A protected source slot, frame or exact centered footprint changed",
    )
    return frame


def gate_completion(scope, scope_sha, complete, protected):
    counts = complete["counts"]
    exact_limits = scope["limits"]
    require(
        scope["experiment"]
        == complete["experiment"]
        == protected["experiment"]
        == "E468"
        and complete["status"] == "verified_exact_native_contexts"
        and complete["scope_was_synthetic_fixture"] is False
        and complete["scope_sha256"] == protected["scope_sha256"] == scope_sha
        and scope["e467_geometry_sha256"]
        == protected["metadata_geometry_sha256"]
        == restored.E467_GEOMETRY_SHA
        and scope["e467_receipt_sha256"] == restored.E467_RECEIPT_SHA
        and scope["e465_nomination_sha256"] == restored.E465_NOMINATION_SHA
        and complete["worker_sha256"] == native.sha(Path(restored.__file__))
        and complete["registered_exact_native_frames"]
        == len(protected["frames"])
        == len(scope["frames"])
        == MEMBERS
        and complete["verified_zero_phase_checks"] == 80
        and counts == protected["counts"]
        and counts["attempted_requests"]
        == counts["transported_responses"]
        == counts["verified_responses"]
        == exact_limits["requests"]
        == restored.MAX_REQUESTS,
        "E468 real native acquisition identity or expected all-frame restore status changed",
    )
    require(
        counts["pairwise_seam_comparison_px"]
        == exact_limits["native_overlap_comparison_px"]
        == 1_955_840
        and counts["reserved_body_bytes"]
        == exact_limits["max_body_bytes"]
        == restored.MAX_BODY_BYTES
        and counts["decoded_rgb_bytes"]
        == exact_limits["max_decoded_response_rgb_bytes"]
        == restored.MAX_DECODED_BYTES
        and 0 < counts["compressed_body_bytes"] <= counts["reserved_body_bytes"],
        "E468 request budget, exact seam support or verified image accounting changed",
    )


def checked_frames(scope, complete, protected):
    source_slots = {}
    frames = []
    correlations, gaps = [], []
    for n, (plan, proof) in enumerate(
        zip(scope["frames"], protected["frames"], strict=True)
    ):
        slot, field = n // 2 + 1, n % 2 + 1
        frame_id = visible_geometry(proof, slot, field)
        require(
            visible_geometry(plan, slot, field) == frame_id
            and all(proof[k] == v for k, v in plan.items() if k != "ops")
            and proof["native_rgb_filename"] == f"{frame_id}.native.rgb.npy"
            and proof["registered_l2_rgb_filename"] == f"{frame_id}.l2.rgb.npy"
            and all(
                HEX.fullmatch(proof[k])
                for k in ("native_rgb_sha256", "registered_l2_rgb_sha256")
            )
            and proof["registered_l2_xyxy"] == plan["ops"][-1]["xyxy"]
            and len(proof["verified_regions"]) == 5,
            "Captured frame properties differ from the original E468 plan",
        )
        for observed, op in zip(proof["verified_regions"], plan["ops"], strict=True):
            require(
                all(observed[k] == v for k, v in op.items())
                and 0 < observed["compressed_body_bytes"] <= op["body_cap_bytes"],
                "Observed frame region does not reconcile with the original operation",
            )
        locator = proof["source_locator"]
        if field == 1:
            require(locator not in source_slots, "An original source was counted twice")
            source_slots[locator] = slot
        require(
            source_slots.get(locator) == slot,
            "A field changed its original source slot",
        )
        proofs = proof["registration_complete_and_four_chunks"]
        require(
            len(proofs) == 5 and all(p["native_phase_xy"] == [0, 0] for p in proofs),
            "An original native placement lost its independent zero-phase witness",
        )
        correlations.extend(p["archived_l2_correlation"] for p in proofs)
        gaps.extend(p["unique_phase_gap"] for p in proofs)
        frames.append(
            {
                "frame_id": frame_id,
                "source_slot": slot,
                "field_slot": field,
                "native_rgb_filename": proof["native_rgb_filename"],
                "native_rgb_sha256": proof["native_rgb_sha256"],
                "witness": proof["registered_l2_rgb_filename"],
            }
        )
    require(
        len(source_slots) == 8
        and min(correlations)
        == complete["minimum_l2_correlation"]
        >= restored.registration.MIN_L2_NCC
        and min(gaps)
        == complete["minimum_l2_peak_gap"]
        >= restored.registration.MIN_UNIQUE_GAP,
        "Native phase witness minimum or exact source count changed",
    )
    return frames


def accepted_native(args):
    native.owner(args.native, directory=True)
    scope = pinned_document(args.scope, args.scope_sha)
    complete = pinned_document(
        args.native / "receipt.deidentified.json", args.receipt_sha, limit=20_000
    )
    protected = pinned_document(
        args.native / "receipt.private.json", complete["protected_receipt_sha256"]
    )
    gate_completion(scope, args.scope_sha, complete, protected)
    rows = checked_frames(scope, complete, protected)
    names = {r[k] for r in rows for k in ("native_rgb_filename", "witness")}
    require(
        names | {"receipt.deidentified.json", "receipt.private.json"}
        == {p.name for p in args.native.iterdir()},
        "Native source inventory contains missing or unexpected artifacts",
    )
    for name in names:
        native.owner(args.native / name)
    return rows, complete


def render_views(pixels, folder):
    require(
        pixels.shape == (CONTEXT, CONTEXT, 3)
        and pixels.dtype == np.uint8
        and pixels.flags.c_contiguous,
        "Expected an exact restored 1846-square native uint8 RGB context",
    )
    folder.mkdir(mode=0o700)
    rendered = views_for(pixels)
    records = {}
    for kind, side, _ in VIEWS:
        path = folder / f"{kind}.png"
        proof = native.save_png(path, rendered[kind], (side, side))
        with Image.open(path, formats=("PNG",)) as image:
            require(
                image.mode == "RGB"
                and not image.info
                and np.array_equal(np.asarray(image), rendered[kind]),
                "A reviewer view differs from exact crop or contains metadata",
            )
        records[kind] = (path, proof)
    return records


def write_packet(folder, packet, rows, rendered):
    folder.mkdir(mode=0o700)
    geometry, form = crossed.neutral_documents(packet, rows)
    native.write(folder / "view_geometry.json", geometry)
    native.write(folder / "review_form.json", form)
    (folder / "reader_prompt.md").write_text(PROMPT, encoding="utf-8")
    metadata = {p.name: native.sha(p) for p in folder.iterdir()}
    images = {}
    for row in rows:
        for kind, (source, proof) in rendered[row["source_member_private"]].items():
            path = folder / (row["views"][kind] + ".png")
            shutil.copyfile(source, path)
            native.owner(path)
            require(
                native.sha(path) == proof["sha256"]
                and path.stat().st_size == proof["bytes"],
                "Crossed reviewer view differs from the exact declared source",
            )
            images[path.name] = proof
    require(
        len(images) == len(rows) * len(VIEWS)
        and set(metadata) | set(images) == {p.name for p in folder.iterdir()},
        "Expected exactly one neutral copy of all declared views",
    )
    return {
        "metadata_sha256": metadata,
        "pngs": images,
        "members_in_review_order": [row["member_alias"] for row in rows],
    }


def assemble(row_metadata, rendered, stage, scope_sha, receipt_sha, protected_sha):
    for name in ("blind", "custody", "readers"):
        (stage / name).mkdir(mode=0o700)
    by_id = {r["frame_id"]: r for r in row_metadata}
    require(
        len(by_id) == MEMBERS and by_id.keys() == rendered.keys(),
        "Source view roster changed",
    )
    packets = crossed.plan_readers(
        [{"source_member_private": frame} for frame in by_id], by_id
    )
    inventories = {
        packet: write_packet(stage / "readers" / packet, packet, rows, rendered)
        for packet, rows in packets.items()
    }
    image_inventory = Counter(
        view["sha256"] for entry in rendered.values() for _, view in entry.values()
    )
    require(
        len(inventories) == 2
        and [
            Counter(r["sha256"] for r in p["pngs"].values())
            for p in inventories.values()
        ]
        == [image_inventory, image_inventory],
        "Each reviewer needs the identical cropped image inventory, independently permuted",
    )
    blind = stage / "blind" / "packet-seal.private.json"
    native.write(
        blind,
        {
            "packets": inventories,
            "feature_names": crossed.FEATURES,
            "allowed_gradability": crossed.GRADES,
            "prevalence_codes": crossed.PREVALENCE,
        },
    )
    custody = stage / "custody" / "role-map.private.json"
    native.write(
        custody,
        {
            "experiment": "E469",
            "e468_scope_sha256": scope_sha,
            "e468_complete_receipt_sha256": receipt_sha,
            "e468_protected_receipt_sha256": protected_sha,
            "e465_route_sha256": restored.E465_ROUTE_SHA,
            "e465_nomination_sha256": restored.E465_NOMINATION_SHA,
            "e467_geometry_sha256": restored.E467_GEOMETRY_SHA,
            "neutral_packet_seal_sha256": native.sha(blind),
            "routes_by_packet_alias": {
                packet: [
                    row
                    | {
                        k: by_id[row["source_member_private"]][k]
                        for k in ("source_slot", "field_slot", "native_rgb_sha256")
                    }
                    for row in rows
                ]
                for packet, rows in packets.items()
            },
        },
    )
    report = {
        "experiment": "E469",
        "status": "verified_crossed_reader_packets",
        "reader_packets": 2,
        "members_per_reader": MEMBERS,
        "views_per_reader": MEMBERS * len(VIEWS),
        "verified_png_copies": 2 * MEMBERS * len(VIEWS),
        "verified_png_bytes_total": sum(
            r["bytes"] for data in inventories.values() for r in data["pngs"].values()
        ),
        "original_native_sources_rehashed": len(rendered),
        "verified_png_metadata_free": True,
        "independent_alias_orders_same_source_views": True,
        "outcome_nomination_maps_opened": False,
        "protocol_sha256": PROTOCOL_SHA,
        "e468_scope_sha256": scope_sha,
        "e468_complete_receipt_sha256": receipt_sha,
        "e468_protected_receipt_sha256": protected_sha,
        "neutral_packet_seal_sha256": native.sha(blind),
        "owner_role_map_sha256": native.sha(custody),
        "worker_sha256": native.sha(Path(__file__)),
    }
    native.write(stage / "blind" / "preparation-receipt.private.json", report)
    return report


def stage_packets(args):
    native.pinned(PROTOCOL, PROTOCOL_SHA)
    native.owner(args.output.parent, directory=True)
    require(
        not args.output.exists() and not args.output.is_symlink(),
        "Use a fresh private destination",
    )
    rows, complete = accepted_native(args)
    with tempfile.TemporaryDirectory(prefix=".e469-", dir=args.output.parent) as temp:
        tmp = Path(temp)
        intact = tmp / "complete"
        intact.mkdir(mode=0o700)
        rendered = {}
        for row in rows:
            source = native.pinned(
                args.native / row["native_rgb_filename"],
                row["native_rgb_sha256"],
                private=True,
            )
            array = np.load(source, mmap_mode="r", allow_pickle=False)
            rendered[row["frame_id"]] = render_views(array, tmp / row["frame_id"])
        receipt = assemble(
            rows,
            rendered,
            intact,
            args.scope_sha,
            args.receipt_sha,
            complete["protected_receipt_sha256"],
        )
        os.rename(intact, args.output)
    return receipt


def assert_rejected(action):
    try:
        action()
    except ValueError:
        return
    raise ValueError("A synthetic integrity fault passed")


def synthetic():
    counts = {
        "attempted_requests": 80,
        "transported_responses": 80,
        "verified_responses": 80,
        "pairwise_seam_comparison_px": 1_955_840,
        "reserved_body_bytes": restored.MAX_BODY_BYTES,
        "decoded_rgb_bytes": restored.MAX_DECODED_BYTES,
        "compressed_body_bytes": 100,
    }
    scope = {
        "experiment": "E468",
        "e467_geometry_sha256": restored.E467_GEOMETRY_SHA,
        "e467_receipt_sha256": restored.E467_RECEIPT_SHA,
        "e465_nomination_sha256": restored.E465_NOMINATION_SHA,
        "frames": [None] * MEMBERS,
        "limits": {
            "requests": 80,
            "native_overlap_comparison_px": 1_955_840,
            "max_body_bytes": restored.MAX_BODY_BYTES,
            "max_decoded_response_rgb_bytes": restored.MAX_DECODED_BYTES,
        },
    }
    scope_sha = "1" * 64
    finished = {
        "experiment": "E468",
        "status": "verified_exact_native_contexts",
        "scope_was_synthetic_fixture": False,
        "scope_sha256": scope_sha,
        "worker_sha256": native.sha(Path(restored.__file__)),
        "registered_exact_native_frames": MEMBERS,
        "verified_zero_phase_checks": 80,
        "counts": counts,
    }
    protected = {
        "experiment": "E468",
        "scope_sha256": scope_sha,
        "metadata_geometry_sha256": restored.E467_GEOMETRY_SHA,
        "frames": [None] * MEMBERS,
        "counts": counts,
    }
    gate_completion(scope, scope_sha, finished, protected)
    for fault in (
        {"scope_was_synthetic_fixture": True},
        {"verified_zero_phase_checks": 79},
        {"status": "terminal_restore_failure_no_partial_images_published"},
        {"scope_sha256": "9" * 64},
    ):
        assert_rejected(
            lambda f=fault: gate_completion(scope, scope_sha, finished | f, protected)
        )
    require(
        len(PROMPT) != len(crossed.PROMPT) and "sixteen members" in PROMPT,
        "Unexpected reader roster prompt",
    )
    geometry = {
        "frame_id": "S01-F01",
        "source_slot": 1,
        "field_slot": 1,
        "native_l2_origin": [200, 190],
        "footprint_native_xyxy": [800, 760, 1696, 1656],
        "context_native_xyxy": [325, 285, 2171, 2131],
    }
    visible_geometry(geometry, 1, 1)
    assert_rejected(
        lambda: visible_geometry(
            geometry | {"footprint_native_xyxy": [801, 760, 1697, 1656]}, 1, 1
        )
    )
    pixels = np.zeros((CONTEXT, CONTEXT, 3), dtype=np.uint8)
    pixels[0, 0] = [1, 2, 3]
    pixels[1, 1] = [3, 4, 5]
    pixels[475, 475] = [2, 185, 241]
    pixels[699, 699] = [82, 25, 16]
    with tempfile.TemporaryDirectory(prefix="e469-synthetic-") as directory:
        root = Path(directory)
        views = render_views(pixels, root / "views")
        for kind, expected in {
            "context": (1, 2, 2),
            "footprint": (2, 185, 241),
            "inset": (82, 25, 16),
        }.items():
            with Image.open(views[kind][0]) as actual:
                require(
                    actual.getpixel((0, 0)) == expected,
                    "Exact BOX or centered synthetic view changed",
                )
        assert_rejected(lambda: render_views(pixels[1:], root / "wrong-view"))
        fixture_rows = [
            {
                "frame_id": f"S{s:02d}-F{f:02d}",
                "source_slot": s,
                "field_slot": f,
                "native_rgb_sha256": "0" * 64,
            }
            for s in range(1, 9)
            for f in (1, 2)
        ]
        packet_root = root / "packets"
        packet_root.mkdir(mode=0o700)
        proof = assemble(
            fixture_rows,
            {r["frame_id"]: views for r in fixture_rows},
            packet_root,
            "1" * 64,
            "2" * 64,
            "3" * 64,
        )
        require(
            proof["verified_png_copies"] == 96, "Incomplete synthetic packet inventory"
        )
        inventory = pinned_document(
            packet_root / "blind" / "packet-seal.private.json",
            proof["neutral_packet_seal_sha256"],
        )["packets"]
        known_members = set()
        for packet, expected in inventory.items():
            folder = packet_root / "readers" / packet
            template = closure.parse((folder / "review_form.json").read_bytes())
            view_geometry = closure.parse((folder / "view_geometry.json").read_bytes())
            for member, position in zip(
                template["members"],
                view_geometry["members_in_review_order"],
                strict=True,
            ):
                alias = position["views"][1]["view_alias"]
                local = {
                    "view_alias": alias,
                    "approximate_location": "center",
                    "observation": "Synthetic pixel fixture",
                }
                member["gradability"] = "gradable"
                member["gradation_evidence"] = local
                member["uncertainty_note"] = "none observed"
                for feature in crossed.FEATURES:
                    member["evidence"][feature] = {**local, "prevalence": "absent"}
            validated = closure.verify_packet(
                folder,
                packet,
                expected,
                native.encoded(template),
                expected_members=MEMBERS,
            )
            member_names = {r["member_alias"] for r in validated}
            require(not (known_members & member_names), "Crossed aliases were reused")
            known_members.update(member_names)
            template["members"][0]["gradability"] = "ungradable"
            assert_rejected(
                lambda d=folder, p=packet, e=expected, f=template: (
                    closure.verify_packet(
                        d, p, e, native.encoded(f), expected_members=MEMBERS
                    )
                )
            )
        require(len(known_members) == 32, "Synthetic reviewer roster differs")
    return {
        "experiment": "E469",
        "exact_box_and_centered_native_crops": True,
        "terminal_synthetic_and_incomplete_capture_status_rejected": True,
        "independent_sixteen_member_packet_inventory_and_reader_status_validation": True,
        "protected_source_files_opened": False,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true")
    for name in ("native", "scope", "output"):
        parser.add_argument(f"--{name}", type=Path)
    for name in ("scope-sha", "receipt-sha"):
        parser.add_argument(f"--{name}")
    args = parser.parse_args()
    if args.synthetic:
        receipt = synthetic()
    else:
        require(
            all(
                (args.native, args.scope, args.output, args.scope_sha, args.receipt_sha)
            ),
            "Real staging requires the reviewed receipt and scope before any pixel reads",
        )
        receipt = stage_packets(args)
    print(native.encoded(receipt).decode(), end="")


if __name__ == "__main__":
    main()
