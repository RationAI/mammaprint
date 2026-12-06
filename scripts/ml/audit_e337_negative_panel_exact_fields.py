"""Replay E331's exact mask-only window rule on the three unreviewed E322 pairs."""

import argparse
import os
import stat
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq

from scripts.ml import acquire_e334_negative_miss_registered_fields as e334
from scripts.ml import audit_e331_negative_pair_mask_fields as e331
from scripts.ml.e180_tissue_membership_contract import coordinate_digest, native_keys


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "outputs/mask-error-driven-loop-20261205"
LOCK_SHA = "3b85f94719dccc9b33149bc0437e4f5396168720c5c8e1714f9e8719bff49979"
ROLES = ("miss", "control")
registration = e331.registration
historic = e331.historic
check = historic.check


def input_scope(args, pins):
    implementations = {
        "e331_worker": e331.__file__,
        "e300_worker": historic.__file__,
        "e301_worker": registration.__file__,
        "e334_worker": e334.__file__,
        "e331_lock": REPORT / "e331-negative-pair-mask-fields-lock.json",
    }
    for label, path in implementations.items():
        e331.pin(Path(path), pins[label])
    binder = e331.read(args.binder, pins["e324_crossing_geometry_binder"], True)
    ready = e331.read(args.readiness, pins["e324_pre_embedding_receipt"], True)
    bound = {
        "e322_nomination": "e322_selection",
        "e322_asset_receipt": "e322_assets",
        "e322_protected_path_map": "e322_paths",
        "geometry": "e324_pre_embedding_geometry",
    }
    check(
        all(binder[f"{k}_sha256"] == pins[v] for k, v in bound.items())
        and ready["stage"] == "pre_embedding_mask_only"
        and ready["embedding_bodies_opened"] == 0
        and ready["selection_sha256"] == pins["e322_selection"]
        and ready["assets_sha256"] == pins["e322_assets"]
        and ready["geometry_sha256"] == pins["e324_pre_embedding_geometry"],
        "The sealed roster or pre-embedding lineage changed",
    )
    selection = e331.read(Path(binder["e322_nomination"]), pins["e322_selection"], True)
    inventory = e331.read(Path(binder["e322_asset_receipt"]), pins["e322_assets"], True)
    pairs = selection["private_pairs"]["nominated"]
    folds = [row["fold"] for row in pairs]
    excluded = binder["source_nomination_ordinal"]
    check(
        len(folds) == len(set(folds)) == 4
        and sorted(folds) == folds
        and 1 <= excluded <= 4
        and inventory["selection_sha256"] == pins["e322_selection"],
        "Original pair order or prior-review exclusion changed",
    )
    remaining = [(i, p["rows"]) for i, p in enumerate(pairs, 1) if i != excluded]
    assets = {
        (a["nomination"], a["arm"]): a
        for a in inventory["assets"]
        if a["nomination"] != excluded
    }
    check(
        len(remaining) == 3 and len(assets) == 6,
        "Expected the six remaining original slides",
    )
    return binder, remaining, assets, ready


def evaluate(binder, remaining, assets, ready, geometry_pin):
    geometry = e331.pin(Path(binder["geometry_file"]), geometry_pin, True)
    status, field_options = [], []
    with (
        np.load(geometry, allow_pickle=False) as g,
        patch.object(historic, "choose_pair", e331.choose_pair),
    ):
        for slot, (ordinal, rows) in enumerate(remaining, 1):
            pair = {"remaining_pair_order": slot, "slides": {}}
            options = []
            for role in ROLES:
                tag = f"pair-{ordinal:02d}-{role}"
                xy, pitch, tissue, masks = (
                    g[f"{tag}_{key}"] for key in ("xy", "mpp", "tissue", "masks")
                )
                coord_sha = coordinate_digest(native_keys(xy))
                asset = assets[ordinal, role]
                check(
                    coord_sha == asset["expected_original_coordinate_sha256"]
                    and len(xy)
                    == rows[role]["count"]
                    == asset["expected_original_coordinate_rows"]
                    == asset["original_coordinates_present_in_production_mask_table"]
                    == ready["bags"][tag]["original_rows"]
                    == ready["bags"][tag]["finite_production_score_rows"]
                    and pitch.shape == (2,)
                    and np.all(np.isfinite(pitch) & (pitch > 0))
                    and tissue.shape == (len(xy),)
                    and masks.shape == (len(xy), 2)
                    and np.all(np.isfinite(tissue) & (tissue >= 0) & (tissue <= 1))
                    and np.all(np.isfinite(masks) & (masks >= 0) & (masks <= 1)),
                    "Original coordinates, native pitch or original mask coverage changed",
                )
                counters, quality, selected = historic.select_fields(
                    xy, pitch, tissue, masks
                )
                if quality is not None:
                    quality["low_epithelial_fraction_contrast"] = (
                        quality["target_low_epithelial_fraction_of_high_cancer"]
                        + quality["comparator_high_epithelial_fraction_of_high_cancer"]
                        - 1
                    )
                pair["slides"][role] = {
                    "original_tile_rows": len(xy),
                    "candidate_support": counters,
                    "exact_match": selected is not None,
                    "match_quality": quality,
                }
                options.append(
                    (role, rows[role]["slide"], coord_sha, pitch.tolist(), selected)
                )
            pair["jointly_eligible"] = all(
                r["exact_match"] for r in pair["slides"].values()
            )
            status.append(pair)
            field_options.append(options)
    return status, field_options


def pixel_operation(i, field, kind, level, origin, size, cap, locator):
    x, y = origin
    width, height = size
    return {
        "within_slide_ordinal": i,
        "role_for_operator_only": field["role"],
        "kind": kind,
        "route": f"/slides/region/level/{level}/start/{x}/{y}/size/{width}/{height}",
        "query": {"slide_id": locator, "image_format": "png"},
        "expected_png_dimensions": size,
        "body_cap": cap,
    }


def staged_request(binder, pins, options, slot):
    paths = e331.read(Path(binder["e322_protected_path_map"]), pins["e322_paths"], True)
    source = e331.read(
        Path(paths["e291_receipt"]), pins["e291_source_metadata_receipt"]
    )["source_sha256"]
    original = e331.pin(
        Path(paths["original_tiling"]) / "slides.parquet",
        source["original_tiling_slides"],
    )
    stems = {o[1] for o in options}
    names = [
        p
        for p in pq.read_table(original, columns=["path"])["path"].to_pylist()
        if Path(p).stem in stems
    ]
    columns = ["path", "level", "extent_x", "extent_y", "downsample", "mpp_x", "mpp_y"]
    native = {
        Path(row["path"]).stem: row
        for row in pq.read_table(
            original, columns=columns, filters=[("path", "in", names)]
        ).to_pylist()
    }
    check(
        len(names) == len(native) == 2 and set(native) == stems,
        "Exact original native locator missing",
    )
    requests = []
    for role, name, coord_sha, pitch, fields in options:
        row = native[name]
        path = row["path"]
        l2 = np.array([row["extent_x"], row["extent_y"]], dtype=int)
        factor = float(row["downsample"])
        check(
            row["level"] == 2
            and path.startswith("/mnt/")
            and np.array_equal(pitch, [row["mpp_x"], row["mpp_y"]])
            and np.isfinite(factor)
            and factor > 1
            and np.all(l2 > 0),
            "Original archived locator or native scanner geometry changed",
        )
        locator = path.removeprefix("/mnt/")
        slide = {
            "panel_role": role,
            "private_original_wsi_locator": path,
            "original_tile_coordinate_digest": coord_sha,
            "original_l2_mpp_xy": pitch,
            "stored_native_l2_downsample": factor,
            "stored_l2_extent_xy": l2.tolist(),
            "fields": fields,
        }
        # Lowest integer L0 extent compatible with E301's exact extent check.
        l0_min = (np.floor((l2 - 1) * factor) + 1).astype(int)
        operations = []
        for i, field in enumerate(fields, 1):
            box = registration.field_boxes(field, pitch, l0_min, l2, factor)
            operations.extend(
                (
                    pixel_operation(
                        i,
                        field,
                        "L2_crop",
                        2,
                        box["crop_start_xy"],
                        box["crop_size_xy"],
                        registration.CROP_CAP,
                        locator,
                    ),
                    pixel_operation(
                        i,
                        field,
                        "L0_anchor",
                        0,
                        box["anchor_l0_start_xy"],
                        [registration.ANCHOR_SIZE] * 2,
                        registration.ANCHOR_CAP,
                        locator,
                    ),
                )
            )
        plan = {
            "local_expected_l2_factor": factor,
            "metadata": {
                "route": "/files/info",
                "query": {"paths": locator},
                "body_cap": registration.METADATA_CAP,
            },
            "conditional_pixel_routes": operations,
        }
        simulated_metadata = [
            {
                "id": locator,
                "num_levels": 3,
                "extent": dict(zip("xy", l0_min.tolist(), strict=True)),
                "levels": [
                    {
                        "extent": dict(zip("xy", l0_min.tolist(), strict=True)),
                        "downsample_factor": 1,
                    },
                    {},
                    {
                        "extent": dict(zip("xy", l2.tolist(), strict=True)),
                        "downsample_factor": factor,
                    },
                ],
                "pixel_size_nm": dict(
                    zip("xy", (np.array(pitch) * 1000 / factor).tolist(), strict=True)
                ),
            }
        ]
        e334.qualified_metadata(plan, slide, registration.encoded(simulated_metadata))
        requests.append({"original_geometry": slide, **plan})
    return {
        "experiment": "E337",
        "lock_sha256": LOCK_SHA,
        "selection_stage": "local_only_conditional_on_live_metadata_and_authorization",
        "eligible_pair_order": slot,
        "secure_origin": registration.BASE,
        "registration_gate": {"minimum_correlation": 0.9, "maximum_shift_l2_pixels": 2},
        "reader_inputs_exclude": binder["reader_inputs_exclude"],
        "slides": requests,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binder", "readiness", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    priv = args.output.lstat()
    check(
        stat.S_ISDIR(priv.st_mode)
        and stat.S_IMODE(priv.st_mode) == 0o700
        and priv.st_uid == os.getuid(),
        "Use a fresh owner-private output directory",
    )
    check(not any(args.output.iterdir()), "Use a fresh owner-private output directory")
    pins = e331.read(REPORT / "e337-negative-panel-exact-field-lock.json", LOCK_SHA)[
        "pins"
    ]
    binder, remaining, assets, ready = input_scope(args, pins)
    support, choices = evaluate(
        binder, remaining, assets, ready, pins["e324_pre_embedding_geometry"]
    )
    selected = next(
        (p["remaining_pair_order"] for p in support if p["jointly_eligible"]), None
    )
    selector = args.output / "selection.json"
    result = {
        "experiment": "E337",
        "lock_sha256": LOCK_SHA,
        "input_pairs": 3,
        "input_slides": 6,
        "prior_pair_excluded": True,
        "selected_pair_order": selected,
        "pair_support": support,
        "exact_paired_support": sum(p["jointly_eligible"] for p in support),
        "original_mask_only_scope": True,
        "network_or_body_reads": 0,
    }
    e331.write(selector, result)
    if selected is not None:
        route = args.output / "conditional-request.private.json"
        request = staged_request(binder, pins, choices[selected - 1], selected)
        e331.write(route, {**request, "selection_sha256": e331.sha(selector)})
    e331.write(
        args.output / "result.json",
        {
            **result,
            "conditional_request_sha256": e331.sha(route) if selected else None,
            "metadata_request_count": 2 if selected else 0,
            "metadata_cap_bytes": 2 * registration.METADATA_CAP if selected else 0,
            "l2_region_request_count": 4 if selected else 0,
            "l0_anchor_request_count": 4 if selected else 0,
            "pixel_cap_bytes": 4 * (registration.CROP_CAP + registration.ANCHOR_CAP)
            if selected
            else 0,
        },
    )


if __name__ == "__main__":
    main()
