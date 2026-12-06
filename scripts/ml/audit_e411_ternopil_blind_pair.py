"""Freeze an outcome-blind E411 component pairing, then export isolated H&E views."""

import argparse
import json
import math
import os
import secrets
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.ml.audit_e409_ternopil_private_target_ledger import separated_pair
from scripts.ml.audit_e409_ternopil_tumor_opening import OPENINGS, pinned, require, sha


LOCK_SHA = "62d743e7949b81c2b5cd31081039aac383c77493ec9e0c78e3b7790c9d05d5a1"
CASES = ("ID0002", "ID0004", "ID0005", "ID0006")
HALF_CONTEXT_UM = 80


def write(path, data):
    with path.open("x") as output:
        output.write(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")


def context(component, dims, native_pitch):
    centroid = [
        Fraction(n, 2 * component["native_positive_cells"])
        for n in component["twice_centroid_numerator_xy"]
    ]
    radius = Fraction(HALF_CONTEXT_UM * 1000, native_pitch)
    edges = [c - radius for c in centroid] + [c + radius for c in centroid]
    lower, upper = edges[:2], edges[2:]
    box = component["native_bounds_xyxy_half_open"]
    if not all(
        0 <= lo <= b0 < b1 <= hi <= size
        for lo, hi, b0, b1, size in zip(
            lower, upper, box[:2], box[2:], dims, strict=True
        )
    ):
        return None
    native_bounds = [math.floor(v) for v in lower] + [math.ceil(v) for v in upper]
    return {
        "component_native_label": component["native_label"],
        "centroid_native_xy_rational": [str(v) for v in centroid],
        "native_component_bbox_xyxy": box,
        "exact_nominal_160um_bounds_xyxy_rational": [str(v) for v in edges],
        "outward_native_export_bounds_xyxy": native_bounds,
        "exact_component_native_area_quanta2": component["native_area_quanta2"],
    }


def is_erased(row, unit_area):
    return row["native_area_quanta2"] >= 100 * unit_area and all(
        row["retained_area_quanta2"]["any_overlap"][k] == 0 for k in OPENINGS
    )


def is_retained(row):
    return all(
        4 * row["retained_area_quanta2"]["full_support"][k]
        >= row["native_area_quanta2"]
        for k in OPENINGS
    )


def select(args, lock):
    result = json.loads(
        pinned(args.e409_result, lock["e409_aggregate_sha256"]).read_bytes()
    )
    ledger = json.loads(
        pinned(
            args.ledger, lock["e409_private_ledger_sha256"], private=True
        ).read_bytes()
    )
    require(
        ledger["opening_aggregate_sha256"] == lock["e409_aggregate_sha256"]
        and tuple(sorted(ledger["cases"])) == CASES,
        "Unexpected source component ledger",
    )
    cases, pairs = {}, {}
    for case in CASES:
        rows = ledger["cases"][case]["components"]
        require(
            len(rows) == result["cases"][case]["components"]["all"]["components"],
            "Complete component ledger is incomplete",
        )
        geometry = {
            r["native_label"]: context(
                r, lock["native_dimensions_xy"], lock["nominal_native_pitch_quanta"]
            )
            for r in rows
        }
        erased = [r for r in rows if is_erased(r, lock["unit_area_quanta2"])]
        retained = [r for r in rows if is_retained(r)]
        eligible_erased = [r for r in erased if geometry[r["native_label"]] is not None]
        eligible_retained = [
            r for r in retained if geometry[r["native_label"]] is not None
        ]
        eligible_pairs = [
            (t, c)
            for t, c in product(eligible_erased, eligible_retained)
            if separated_pair(t, c)
        ]
        cases[case] = {
            "target_condition_qualified": len(erased),
            "control_condition_qualified": len(retained),
            "target_with_exact_contained_context": len(eligible_erased),
            "control_with_exact_contained_context": len(eligible_retained),
            "pairs_eligible_before_images": len(eligible_pairs),
            "pair_selected": bool(eligible_pairs),
        }
        if eligible_pairs:

            def sort_key(pair):
                t, c = pair
                a, b = t["native_positive_cells"], c["native_positive_cells"]
                return (
                    Fraction(max(a, b), min(a, b)),
                    t["native_label"],
                    c["native_label"],
                )

            target, control = min(eligible_pairs, key=sort_key)
            pairs[case] = {
                "target": geometry[target["native_label"]],
                "control": geometry[control["native_label"]],
                "native_size_ratio_exact": str(sort_key((target, control))[0]),
            }
    return {
        "experiment": "E411",
        "lock_sha256": LOCK_SHA,
        "worker_sha256": sha(Path(__file__)),
        "selection_used_no_rgb_or_reviewer_outcome": True,
        "cases": cases,
        "private_selected_pairs": pairs,
    }


def verify_sources(case, row, scope, receipt, source_dir):
    paired = [
        r
        for m, r in zip(scope["members_in_order"], receipt["members"], strict=True)
        if m["case"] == case and m["role"] == "he"
    ]
    require(len(paired) == 1, "Expected one E399 image asset")
    asset = paired[0]
    path = source_dir / asset["encoded_asset"]
    require(
        path == Path(row["source_he"])
        and row["source_he_sha256"] == asset["asset_sha256"],
        "E399 image receipt or opaque binding changed",
    )
    native = pinned(path, asset["asset_sha256"], private=True)
    checked = pinned(
        Path(row["blind_directory"]) / "field.png", row["he_blind_sha256"], private=True
    )
    return native, checked


def export_field(native, checked, dummy, output):
    bounds = dummy["outward_native_export_bounds_xyxy"]
    x0, y0, x1, y1 = bounds
    rgb = np.asarray(native.crop(bounds))
    proof = np.asarray(checked.crop(bounds))
    require(
        np.array_equal(rgb, proof) and rgb.shape == (y1 - y0, x1 - x0, 3),
        "Exported crop fails exact native RGB parity",
    )
    Image.fromarray(rgb).save(output, format="PNG")
    with Image.open(output) as exported:
        require(
            exported.mode == "RGB"
            and not exported.info
            and not exported.getexif()
            and np.array_equal(np.asarray(exported), rgb),
            "PNG exports metadata or changed RGB",
        )
    intended = [Fraction(v) for v in dummy["exact_nominal_160um_bounds_xyxy_rational"]]
    offset = (x0, y0, x0, y0)
    return {
        "native_dimensions_xy": [x1 - x0, y1 - y0],
        "exact_nominal_160um_box_xyxy_local_pixel_edges": [
            float(a - b) for a, b in zip(intended, offset, strict=True)
        ],
        "sha256": sha(output),
    }


def pack(args, lock):
    plan = json.loads(
        pinned(args.selection, args.selection_sha256, private=True).read_bytes()
    )
    require(
        plan["lock_sha256"] == LOCK_SHA
        and plan["worker_sha256"] == sha(Path(__file__))
        and plan["selection_used_no_rgb_or_reviewer_outcome"],
        "Selection or worker is not the frozen pre-RGB plan",
    )
    rows = json.loads(
        pinned(
            args.operator_join, lock["e399_operator_join_sha256"], private=True
        ).read_bytes()
    )
    by_case = {r["case"]: r for r in rows}
    scope = json.loads(pinned(args.e399_scope, lock["e399_scope_sha256"]).read_bytes())
    receipt = json.loads(
        pinned(
            args.e399_source / "receipt.json",
            lock["e399_transfer_receipt_sha256"],
            private=True,
        ).read_bytes()
    )
    require(
        receipt["scope_sha256"] == lock["e399_scope_sha256"]
        and set(plan["private_selected_pairs"]) <= set(CASES),
        "Unexpected source transfer or pair roster",
    )
    args.destination.mkdir(mode=0o700)
    reader_root = args.destination / "reader-packets"
    reader_root.mkdir(mode=0o700)
    private = {}
    case_order = list(plan["private_selected_pairs"])
    secrets.SystemRandom().shuffle(case_order)
    for case in case_order:
        pair = plan["private_selected_pairs"][case]
        original, verified = verify_sources(
            case, by_case[case], scope, receipt, args.e399_source
        )
        token = secrets.token_hex(8)
        packet = reader_root / token
        packet.mkdir(mode=0o700)
        roles = ["target", "control"]
        secrets.SystemRandom().shuffle(roles)
        anonymous, correspondence = [], {}
        with Image.open(original) as native, Image.open(verified) as checked:
            require(
                native.format == "JPEG"
                and checked.format == "PNG"
                and native.mode == checked.mode == "RGB"
                and native.size == checked.size == tuple(lock["native_dimensions_xy"])
                and native.getexif().get(274, 1) == 1,
                "Cached H&E native orientation or size differs",
            )
            for role in roles:
                alias = secrets.token_hex(8)
                output = packet / f"{alias}.png"
                field = export_field(native, checked, pair[role], output)
                anonymous.append({"alias": alias, "filename": output.name, **field})
                correspondence[role] = {
                    "view_alias": alias,
                    "rgb_sha256": field["sha256"],
                    **pair[role],
                }
        manifest = {
            "packet_alias": token,
            "stage": "H&E only",
            "nominal_micrometers_per_native_pixel": 0.254,
            "nominal_view_side_micrometers": 160,
            "coordinate_frame": "Local pixel-edge coordinates with pixel centers at half-integers.",
            "views": anonymous,
        }
        write(packet / "manifest.json", manifest)
        require(
            {p.name for p in packet.iterdir()}
            == {"manifest.json", *(r["filename"] for r in anonymous)}
            and all(p.stat().st_mode & 0o077 == 0 for p in [packet, *packet.iterdir()]),
            "Unexpected or nonprivate file in reader packet",
        )
        private[case] = {
            "packet_alias": token,
            "packet_manifest_sha256": sha(packet / "manifest.json"),
            "cached_source_jpeg_sha256": sha(original),
            "verified_e399_full_rgb_sha256": sha(verified),
            "role_mapping": correspondence,
        }
    write(
        args.destination / "operator-packet-binding.json",
        {
            "experiment": "E411",
            "selection_sha256": args.selection_sha256,
            "owner_only_role_and_source_mapping": private,
        },
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    stages = parser.add_subparsers(dest="stage", required=True)
    selecting = stages.add_parser("select")
    for name in ("ledger", "e409-result", "output"):
        selecting.add_argument(f"--{name}", type=Path, required=True)
    packaging = stages.add_parser("pack")
    for name in (
        "selection",
        "operator-join",
        "e399-scope",
        "e399-source",
        "destination",
    ):
        packaging.add_argument(f"--{name}", type=Path, required=True)
    packaging.add_argument("--selection-sha256", required=True)
    args = parser.parse_args()
    lock = json.loads(pinned(args.lock, LOCK_SHA).read_bytes())
    if args.stage == "select":
        write(args.output, select(args, lock))
    else:
        pack(args, lock)


if __name__ == "__main__":
    main()
