"""Audit cached OOF registrations and plan full 50-pixel native TILseg grids."""

import argparse
import hashlib
import json
import os
import stat
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.ml.audit_e258_contiguous_adverse_layout import FOOTPRINT, GEOMETRY_TOL
from scripts.ml.audit_e305_registered_control_field_effects import reconstruct_fields
from scripts.ml.audit_e364_positive_location_disagreement import footprints
from scripts.ml.e180_tissue_membership_contract import coordinate_digest, native_keys


LOCK_SHA = "a699cc97a0add084461cc9074f15338b62743443136d1f6ee21fc88d8d957e7c"
REPORT = Path("outputs/mask-error-driven-loop-20261205")
CELL = 50
ANCHOR = 512
CASES = {
    "E280": "e280-grouped-oof-matched-window",
    "E285": "e285-second-high-oof-matched-window",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def owner_only(path):
    info = path.stat(follow_symlinks=False)
    require(
        stat.S_ISREG(info.st_mode)
        and info.st_uid == os.getuid()
        and info.st_mode & 0o077 == 0,
        "Expected an owner-private regular asset",
    )
    return info


def read(path, digest, private=False):
    if private:
        owner_only(path)
    require(
        not path.is_symlink() and sha(path) == digest, f"Source changed: {path.name}"
    )
    return json.loads(path.read_bytes())


def check_png(path, digest, size, extent):
    info = owner_only(path)
    require(
        info.st_size == size and sha(path) == digest, "Registered PNG bytes changed"
    )
    with Image.open(path, formats=["PNG"]) as image:
        require(image.size == tuple(extent), "Registered PNG extent changed")


def find_miss_anchor(root, receipt):
    for candidate in root.rglob("*.png"):
        if (
            candidate.is_file()
            and not candidate.is_symlink()
            and candidate.stat().st_size == receipt["anchor_bytes"]
            and sha(candidate) == receipt["anchor_sha256"]
        ):
            check_png(
                candidate,
                receipt["anchor_sha256"],
                receipt["anchor_bytes"],
                (ANCHOR, ANCHOR),
            )
            return candidate
    return None


def geometry(path, digest, locator, expected_pitch):
    (metadata,) = read(path, digest, private=True)
    require(
        locator.removeprefix("/mnt/") == metadata["id"].removeprefix("/mnt/"),
        "Delivered metadata source locator changed",
    )
    levels = metadata["levels"]
    l0 = np.asarray([levels[0]["extent"][axis] for axis in "xy"])
    l2 = np.asarray([levels[2]["extent"][axis] for axis in "xy"])
    pitch = np.asarray([metadata["pixel_size_nm"][axis] / 1000 for axis in "xy"])
    require(
        levels[0]["downsample_factor"] == 1
        and levels[2]["downsample_factor"] == 4
        and np.allclose(l0, 4 * l2, atol=3, rtol=0)
        and np.allclose(pitch * 4, expected_pitch, atol=GEOMETRY_TOL, rtol=0)
        and np.all((pitch >= 0.24) & (pitch <= 0.26)),
        "Native pitch, pyramid phase or extent changed",
    )
    return l0, l2, pitch


def field(
    name, bounds, anchor, l0, l2, pitch, xy, membership, scores, receipts, retained
):
    """Expand the exact original extent to the phase-zero slide lattice."""
    bounds = np.asarray(bounds, dtype=float).reshape(2, 2)
    lo, hi = np.floor(bounds[0]).astype(int), np.ceil(bounds[1]).astype(int)
    pixels = hi - lo
    require(
        np.all(lo >= 0) and np.all(hi <= l2) and np.all(pixels > 0),
        "Historical crop exceeds the L2 extent",
    )
    native_lo, native_hi = 4 * lo, 4 * hi
    grid_lo = (native_lo // CELL) * CELL
    grid_hi = ((native_hi + CELL - 1) // CELL) * CELL
    cells_xy = (grid_hi - grid_lo) // CELL
    anchor = np.asarray(anchor)
    anchor_hi = anchor + ANCHOR
    anchor_cells = (anchor_hi // CELL - (anchor + CELL - 1) // CELL).prod()
    locations = xy[membership]
    require(
        np.all(grid_lo >= 0)
        and np.all(grid_hi <= l0)
        and np.all(anchor >= native_lo)
        and np.all(anchor_hi <= native_hi)
        and np.all(4 * locations >= grid_lo)
        and np.all(4 * (locations + FOOTPRINT) <= grid_hi)
        and FOOTPRINT * 4 > ANCHOR,
        "A required exact footprint or reference anchor is outside the proposed native grid",
    )
    epi, cancer = scores[membership].T
    fractions = {
        "complete_original_tiles": len(locations),
        "cancer_gt_0p90": int((cancer > 0.90).sum()),
        "cancer_gt_0p90_epithelial_le_0p50": int(
            ((cancer > 0.90) & (epi <= 0.50)).sum()
        ),
    }
    cells = int(cells_xy.prod())
    public = {
        "field": name,
        **fractions,
        "l2_extent_px": pixels.tolist(),
        "native_grid_extent_px": (grid_hi - grid_lo).tolist(),
        "native_grid_cells_xy": cells_xy.tolist(),
        "complete_native_grid_cells_required": cells,
        "historical_anchor_full_grid_cells": int(anchor_cells),
        "historical_anchor_bytes_retained": retained,
        "local_reusable_native_grid_cells": int(anchor_cells) if retained else 0,
        "native_grid_pitch_um_xy": (pitch * CELL).tolist(),
        "registration_cross_level_correlation": receipts["correlation"],
        "registration_max_abs_shift_l2_px": receipts["max_shift"],
    }
    private = {
        "field": name,
        "original_continuous_l2_xyxy": bounds.ravel().tolist(),
        "historical_outward_rounded_l2_xyxy": [*lo.tolist(), *hi.tolist()],
        "required_grid_aligned_l0_xyxy": [*grid_lo.tolist(), *grid_hi.tolist()],
        "proposed_xopat_request_l0_start_xy": grid_lo.tolist(),
        "proposed_xopat_request_l0_size_xy": (grid_hi - grid_lo).tolist(),
        "historical_l0_anchor_xyxy": [*anchor.tolist(), *anchor_hi.tolist()],
        "complete_original_tile_rows": np.flatnonzero(membership).tolist(),
        "native_pitch_um_xy": pitch.tolist(),
        **receipts,
    }
    return public, private


def audit_miss(case, root, inputs, arrays, pin):
    stem = CASES[case]
    prior_lock = inputs[f"{stem}-lock.json"]
    selection = inputs[f"{stem}-selection.json"]
    history = inputs[f"{stem}-scores.json"]
    registered = selection["fields"]
    protected = read(
        root / "protected.json", selection["protected_geometry_sha256"], private=True
    )
    metadata_sha = selection["wsi_metadata_sha256"]
    native = root / "metadata.private.json"
    locator = protected["source_path"]
    l0, l2, pitch = geometry(
        native, metadata_sha, locator, protected["native_l2_pitch"]
    )
    require(
        pin == prior_lock["pins"]["E265_native_coordinate_and_tissue_values_sha256"]
        and l2.tolist() == protected["native_l2_extent"]
        and np.allclose(pitch, protected["native_l0_pitch"], atol=GEOMETRY_TOL, rtol=0)
        and history["source_selection_sha256"] == sha(REPORT / f"{stem}-selection.json")
        and history["all_four_disjoint_complete_footprints"],
        "The original misses' frozen H&E, scoring or mask-coordinate join changed",
    )
    ordinal = protected["selected_case_ordinal"]
    xy, mpp, masks = (arrays[f"p{ordinal}_{key}"] for key in ("xy", "mpp", "mask"))
    width = prior_lock["control_selection"]["field_width_um"]
    windows = protected["protected_windows"]
    require(
        np.allclose(mpp, pitch * 4, atol=GEOMETRY_TOL, rtol=0)
        and len(registered) == len(protected["blind_roles"]) == 4,
        "Stored masks lack the original physical scale or field count",
    )
    by_role = footprints(windows, xy, mpp, history["fields"], width)
    public, private = [], []
    for reg in registered:
        alias = reg["alias"]
        role = protected["blind_roles"][alias]
        crop = root / "blind-he" / f"{alias}.png"
        extent = (reg["width_px"], reg["height_px"])
        check_png(crop, reg["sha256"], reg["image_bytes"], extent)
        bounds = np.asarray(windows[role]["native_l2_xyxy"]).reshape(2, 2)
        require(
            np.allclose(
                (bounds * mpp).ravel(),
                windows[role]["physical_xyxy_um"],
                atol=GEOMETRY_TOL,
                rtol=0,
            )
            and reg["correlation"] >= 0.90
            and reg["max_abs_shift_level2_pixels"] <= 2,
            "The original field phase or registered cross-level anchor changed",
        )
        lo, hi = np.floor(bounds[0]), np.ceil(bounds[1])
        require((hi - lo).tolist() == list(extent), "Historical crop size changed")
        anchor = np.rint((lo + (hi - lo) * 0.46) * 4).astype(int)
        anchor_path = find_miss_anchor(root, reg)
        evidence = {
            "l2_crop_sha256": reg["sha256"],
            "l0_anchor_sha256": reg["anchor_sha256"],
            "l0_anchor_path": str(anchor_path) if anchor_path else None,
            "l2_crop_path": str(crop),
            "correlation": reg["correlation"],
            "max_shift": reg["max_abs_shift_level2_pixels"],
        }
        summary, plan = field(
            role,
            bounds,
            anchor,
            l0,
            l2,
            pitch,
            xy,
            by_role[role],
            masks,
            evidence,
            anchor_path is not None,
        )
        expected = history["fields"][role]["threshold_state_rows"]
        require(
            summary["cancer_gt_0p90"] == expected["cancer_only"] + expected["both"]
            and summary["cancer_gt_0p90_epithelial_le_0p50"] == expected["cancer_only"],
            "Historical frozen threshold-state counts changed",
        )
        public.append(summary)
        private.append(plan)
    return public, {
        "source_locator": locator,
        "source_metadata_sha256": metadata_sha,
        "source_extent_l0_xy": l0.tolist(),
        "original_case_ordinal": ordinal,
        "original_mask_geometry_sha256": pin,
        "fields": private,
    }


def audit_controls(args, inputs):
    root = args.e301
    transport = inputs["e301-oof-control-blind-he-transport.json"]
    request_pin = transport["verified_metadata"]["request_sha256"]
    request = read(args.e300_request, request_pin, private=True)
    bundle = read(
        root / "metadata/crop-plan.private.json",
        transport["verified_metadata"]["metadata_bundle_sha256"],
        private=True,
    )
    note_rows = inputs["e301-oof-control-blind-he-results.json"]["fields"]
    control_lock = inputs["e296-matched-oof-control-replay-lock.json"]
    prior_pins = inputs["e305-registered-control-field-effects-lock.json"][
        "source_sha256"
    ]
    pin = control_lock["inputs_sha256"]["geometry"]
    owner_only(args.e295_geometry)
    require(
        sha(args.e295_geometry) == pin
        and bundle["request_sha256"]
        == request_pin
        == prior_pins["e300_window_request"],
        "Original correct-control seals changed",
    )
    registered = {row["alias"]: row for row in transport["verified_pixels"]["fields"]}
    geoms, controls = bundle["geometry"], request["matched_control_requests"]
    public, private = {}, {}
    with np.load(args.e295_geometry, allow_pickle=False) as arrays:
        for i, (geo, control) in enumerate(zip(geoms, controls, strict=True)):
            slot = control["control_slot"]
            comparator = f"E305-control-for-{control_lock['controls'][i]['anchor']}"
            locator = control["private_original_wsi_locator"]
            source = root / "metadata" / f"metadata-{slot}.json"
            l0, l2, pitch = geometry(
                source, geo["metadata_sha256"], locator, control["original_l2_mpp_xy"]
            )
            alias = control_lock["controls"][i]["phase_key"]
            xy, mpp, tissue, masks = (
                arrays[f"{alias}_{key}"]
                for key in ("xy", "mpp", "original_tissue_overlap", "production_masks")
            )
            require(
                mpp.tolist() == control["original_l2_mpp_xy"]
                and len(xy) == control_lock["controls"][i]["expected_rows"]
                and coordinate_digest(native_keys(xy))
                == control["original_tile_coordinate_digest"],
                "Correct-control coordinates drifted from their fixed original bag",
            )
            prior_notes = [row for row in note_rows if row["control_slot"] == slot]
            memberships, _ = reconstruct_fields(
                xy, mpp, tissue, masks, control, prior_notes
            )
            public[comparator], planned = [], []
            for item in control["fields"]:
                role = item["role"]
                reg_alias = next(
                    row["alias"] for row in prior_notes if row["role"] == role
                )
                reg = registered[reg_alias]
                entry = next(
                    row
                    for row in bundle["fields"]
                    if row["role"] == role and row["control_slot"] == slot
                )
                bounds = np.asarray(item["protected_native_l2_continuous_bounds_xyxy"])
                lo, hi = np.asarray(
                    item["protected_native_l2_outward_request_xyxy"]
                ).reshape(2, 2)
                anchor = np.asarray(entry["anchor_l0_start_xy"])
                require(
                    entry["source"] == locator.removeprefix("/mnt/")
                    and entry["factor"] == 4
                    and lo.tolist() == entry["crop_start_xy"]
                    and (hi - lo).tolist()
                    == entry["crop_size_xy"]
                    == reg["l2_extent_px"]
                    and (
                        np.rint(
                            np.asarray(item["protected_native_l2_center_xy"]) * 4
                        ).astype(int)
                        - ANCHOR // 2
                    ).tolist()
                    == anchor.tolist()
                    and reg["correlation"] >= 0.90
                    and reg["max_abs_shift_level2_px"] <= 2,
                    "Correct-control delivered source geometry or registration changed",
                )
                crop = root / "acquired/blind-reader" / f"{reg_alias}.png"
                companion = (
                    root
                    / "acquired/registered-cache.private"
                    / f"{reg_alias}-anchor.png"
                )
                check_png(
                    crop, reg["crop_sha256"], reg["crop_bytes"], reg["l2_extent_px"]
                )
                check_png(
                    companion,
                    reg["anchor_sha256"],
                    reg["anchor_bytes"],
                    (ANCHOR, ANCHOR),
                )
                evidence = {
                    "l2_crop_sha256": reg["crop_sha256"],
                    "l2_crop_path": str(crop),
                    "l0_anchor_sha256": reg["anchor_sha256"],
                    "l0_anchor_path": str(companion),
                    "correlation": reg["correlation"],
                    "max_shift": reg["max_abs_shift_level2_px"],
                }
                summary, plan = field(
                    role,
                    bounds,
                    anchor,
                    l0,
                    l2,
                    pitch,
                    xy,
                    memberships[role]["all"],
                    masks,
                    evidence,
                    True,
                )
                public[comparator].append(summary)
                planned.append(plan)
            private[comparator] = {
                "source_locator": locator,
                "source_metadata_sha256": geo["metadata_sha256"],
                "source_extent_l0_xy": l0.tolist(),
                "original_mask_geometry_sha256": pin,
                "original_case_slot": slot,
                "fields": planned,
            }
    return public, private


def encode(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "e280",
        "e285",
        "e301",
        "e265-geometry",
        "e295-geometry",
        "e300-request",
        "output-dir",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    lock = read(args.lock, LOCK_SHA)
    inputs = {
        name: read(REPORT / name, digest)
        for name, digest in lock["source_sha256"].items()
    }
    pin = inputs["e280-grouped-oof-matched-window-lock.json"]["pins"][
        "E265_native_coordinate_and_tissue_values_sha256"
    ]
    owner_only(args.e265_geometry)
    require(sha(args.e265_geometry) == pin, "Original miss geometry seal changed")
    public, private = audit_controls(args, inputs)
    with np.load(args.e265_geometry, allow_pickle=False) as arrays:
        for case in CASES:
            public[case], private[case] = audit_miss(
                case, getattr(args, case.lower()), inputs, arrays, pin
            )
    normalized = {
        entry["source_locator"].removeprefix("/mnt/") for entry in private.values()
    }
    require(len(normalized) == 4, "Expected four distinct registered sources")
    all_fields = [row for rows in public.values() for row in rows]
    required_cells = sum(
        row["complete_native_grid_cells_required"] for row in all_fields
    )
    retained = sum(row["historical_anchor_bytes_retained"] for row in all_fields)
    result = {
        "experiment": "E418",
        "source_lock_sha256": LOCK_SHA,
        "worker_sha256": sha(Path(__file__)),
        "complete_native_fields_available_locally": 0,
        "verified_original_l2_fields": len(all_fields),
        "verified_retained_native_anchors": retained,
        "historical_native_anchor_receipts_without_retained_png": len(all_fields)
        - retained,
        "complete_original_L2_tile_footprints_inside_each_512px_anchor": 0,
        "whole_native_grid_cells_required": required_cells,
        "local_reusable_native_grid_cells": sum(
            row["local_reusable_native_grid_cells"] for row in all_fields
        ),
        "whole_native_grid_rgb_u8_decoded_bytes": 3 * CELL**2 * required_cells,
        "fields": public,
        "decision": "No native project-case TILseg inference is possible from the original full-field assets presently verified. Preserve CM5 and the frozen fields. A separate exact registered full-native acquisition would be needed before comparator measurement.",
    }
    args.output_dir.mkdir(mode=0o700, exist_ok=False)
    envelope = encode(
        {"experiment": "E418", "source_lock_sha256": LOCK_SHA, "cases": private}
    )
    result["owner_private_exact_plan_sha256"] = hashlib.sha256(envelope).hexdigest()
    (args.output_dir / "input-manifest.private.json").write_bytes(envelope)
    (args.output_dir / "feasibility.json").write_bytes(encode(result))


if __name__ == "__main__":
    main()
