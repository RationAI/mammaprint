#!/usr/bin/env python3
"""Qualify metadata for five frozen, original production QC/tissue mask pairs."""

import argparse
import hashlib
import http.client
import json
import math
import os
import re
import stat
import struct
import sys
from collections import Counter
from pathlib import Path, PurePosixPath
from urllib.parse import urlencode

from scripts.ml import audit_e482_production_qc_provenance as e482
from scripts.ml.audit_e479_production_qc_report import AuditError


MANIFEST = Path("/private/tmp/e486-qc-roster.IBH28WQG/first/exact-sources.private.json")
MANIFEST_BYTES = 11_145
MANIFEST_SHA = "fddd8e3062a92f7027fed6ea2b5b1d54726305c556e2d294935c9b820f84fa4b"
PROTOCOL_SHA = "58586720fe11a169b9780887197abbceec3a3696f7ddd80595a5ab547de1dda7"
ROLES = ("wsi", "qc", "tissue")
ROLES_PER_FORMAT = {"mrxs": 2, "tiff": 3}
SOURCE_DIRS = {
    "mrxs": "data/MOU/breast/mammaprint",
    "tiff": "projects/quality_control/resampled_mammaprint",
}
INFO_BODY_CAP = 131_072
REQUEST_TARGET_CAP = 4096


def frozen_cases():
    for path, predicate in (
        (MANIFEST, stat.S_ISREG),
        (MANIFEST.parent, stat.S_ISDIR),
        (MANIFEST.parent.parent, stat.S_ISDIR),
    ):
        attrs = path.lstat()
        if (
            not predicate(attrs.st_mode)
            or attrs.st_uid != os.getuid()
            or attrs.st_mode & 0o077
        ):
            raise AuditError("source_manifest_not_owner_only")
    if MANIFEST.stat().st_size != MANIFEST_BYTES:
        raise AuditError("source_manifest_size_mismatch")
    body = MANIFEST.read_bytes()
    if hashlib.sha256(body).hexdigest() != MANIFEST_SHA:
        raise AuditError("source_manifest_digest_mismatch")
    inventory = json.loads(body)
    if (
        inventory["experiment"] != "E486"
        or inventory["protocol_sha256"] != PROTOCOL_SHA
        or len(inventory["members"]) != 6
    ):
        raise AuditError("source_manifest_scope_mismatch")
    anchor, *cases = inventory["members"]
    if (
        anchor["process_control"] is not True
        or anchor["original_training_ordinal"] != 0
        or any(case["process_control"] is not False for case in cases)
        or len({case["accession_family"] for case in inventory["members"]}) != 6
        or Counter(case["source_format"] for case in cases) != ROLES_PER_FORMAT
    ):
        raise AuditError("source_selection_outside_reviewed_scope")
    e482.case_receipt(anchor["original_production_raster_locators"])
    for case in cases:
        source_role = case["original_production_raster_locators"]
        path = PurePosixPath(source_role["wsi"])
        fmt = case["source_format"]
        filename = path.with_suffix(".tiff").name
        if (
            set(source_role) != set(ROLES)
            or path.parent.as_posix() != SOURCE_DIRS[fmt]
            or path.suffix.casefold() != "." + fmt
            or re.fullmatch(r"[A-Za-z0-9_-]{1,48}", path.stem) is None
            or source_role["qc"]
            != f"projects/mammaprint/qc_masks/Piqe_piqe_median_activity_mask_{filename}"
            or source_role["tissue"]
            != f"secure_mlflow/3/{e482.TISSUE_RUN}/artifacts/tissue_masks/{filename}"
        ):
            raise AuditError("source_locator_outside_reviewed_patterns")
    all_paths = locators(cases)
    anchor_paths = set(anchor["original_production_raster_locators"].values())
    if len(set(all_paths)) != 15 or set(all_paths) & anchor_paths:
        raise AuditError("source_scope_paths_overlap")
    return cases


def locators(cases):
    return [
        case["original_production_raster_locators"][role]
        for case in cases
        for role in ROLES
    ]


def metadata_path(cases):
    selected = locators(cases)
    path = "/wsi-service/v3/files/info?" + urlencode({"paths": ",".join(selected)})
    if len(selected) != 15 or len(path.encode("ascii")) > REQUEST_TARGET_CAP:
        raise AuditError("metadata_request_outside_exact_byte_scope")
    return path


def metadata_response(cases):
    path = metadata_path(cases)
    connection = http.client.HTTPSConnection(e482.XOPAT, timeout=15)
    try:
        connection.request(
            "GET",
            path,
            headers={"Accept-Encoding": "identity", "Accept": "application/json"},
        )
        with connection.getresponse() as response:
            if (
                response.status != 200
                or response.headers.get_content_type() != "application/json"
                or response.headers.get("Content-Encoding", "identity") != "identity"
            ):
                return response.status, 0, {}
            length = response.headers.get("Content-Length")
            if length is not None and (
                not length.isascii()
                or not length.isdecimal()
                or int(length) > INFO_BODY_CAP
            ):
                raise AuditError("invalid_or_oversized_advertised_metadata")
            body = response.read(INFO_BODY_CAP + 1)
            if len(body) > INFO_BODY_CAP:
                raise AuditError("oversized_metadata_body")
            raw = json.loads(body)
    finally:
        connection.close()

    if not isinstance(raw, list) or len(raw) > 15:
        raise AuditError("unexpected_metadata_response_shape")
    by_id = {item["id"]: item for item in raw}
    if len(by_id) != len(raw) or set(by_id) - set(locators(cases)):
        raise AuditError("metadata_response_contains_duplicate_or_unrequested_id")
    return 200, len(body), by_id


def positive(values):
    return all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in values)


def extents(record):
    values = [record["extent"][axis] for axis in ("x", "y")]
    if not all(type(value) is int and value > 0 for value in values):
        raise ValueError("Invalid raster extent")
    return values


def asset_geometry(item):
    pitch = [item["pixel_size_nm"][axis] / 1000 for axis in ("x", "y")]
    levels = item["levels"]
    if (
        not positive(pitch)
        or not isinstance(item["format"], str)
        or not isinstance(levels, list)
        or not 1 <= len(levels) == item["num_levels"] <= 32
    ):
        raise ValueError("Invalid raster metadata")
    downsamples = [level["downsample_factor"] for level in levels]
    sizes = [extents(level) for level in levels]
    base = extents(item)
    if (
        not positive(downsamples)
        or sorted(downsamples) != downsamples
        or not math.isclose(downsamples[0], 1, rel_tol=1e-8)
        or sizes[0] != base
    ):
        raise ValueError("Invalid raster level layout")
    return {
        "base": base,
        "pitch": pitch,
        "levels": sizes,
        "ds": downsamples,
        "format": item["format"],
    }


def same_pitch(a, b, tol=1e-6):
    return all(math.isclose(x, y, rel_tol=tol) for x, y in zip(a, b, strict=True))


def physical_field_compatible(wsi, overlay):
    return all(
        abs(ws * wp - ms * mp) <= max(wp, mp)
        for ws, wp, ms, mp in zip(
            wsi["base"], wsi["pitch"], overlay["base"], overlay["pitch"], strict=True
        )
    )


def float32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def projected_window(overlay, l2_pitch):
    """Mirror the historical closest-level choice and float32 half-even window sizing."""
    target = (
        sum(p / base for p, base in zip(l2_pitch, overlay["pitch"], strict=True)) / 2
    )
    level = min(range(len(overlay["ds"])), key=lambda k: abs(overlay["ds"][k] - target))
    overlay_pitch = [p * overlay["ds"][level] for p in overlay["pitch"]]
    ratios = [float32(p / q) for p, q in zip(l2_pitch, overlay_pitch, strict=True)]
    return (
        level,
        [round(float32(112 * r)) for r in ratios],
        [round(float32(224 * r)) for r in ratios],
    )


def qualify(case, index, available):
    assets = {}
    summary = {
        "case_slot": index,
        "source_format": case["source_format"],
        "raster_roles": {},
    }
    for role, name in case["original_production_raster_locators"].items():
        if name not in available:
            summary["raster_roles"][role] = {"status": "unavailable"}
            continue
        try:
            data = asset_geometry(available[name])
        except (ValueError, KeyError, TypeError, OverflowError):
            summary["raster_roles"][role] = {"status": "invalid_metadata"}
        else:
            assets[role] = data
            summary["raster_roles"][role] = {
                "status": "metadata_available",
                "base_extent_xy": data["base"],
                "base_pitch_um_xy": data["pitch"],
                "pyramid_level_count": len(data["levels"]),
            }
    if set(assets) != set(ROLES):
        return summary | {"disposition": "incomplete_or_invalid_geometry"}

    wsi, qc, tissue = (assets[role] for role in ROLES)
    evidence = case["geometry_evidence"]
    l2_extent = evidence["archived_l2_extent_xy"]
    l2_pitch = evidence["archived_l2_pitch_um_xy"]
    l2_factor = evidence["archived_l2_downsample"]
    source_format_matches = case["source_format"] in wsi["format"].casefold()
    archive_l2_matches = (
        len(wsi["levels"]) > 2
        and wsi["levels"][2] == l2_extent
        and math.isclose(wsi["ds"][2], l2_factor, rel_tol=1e-8)
        and same_pitch([p * wsi["ds"][2] for p in wsi["pitch"]], l2_pitch, 1e-8)
        and all(
            abs(x / l2_factor - y) < 1
            for x, y in zip(wsi["base"], l2_extent, strict=True)
        )
    )
    nominal_match = qc["base"] == tissue["base"] and same_pitch(
        qc["pitch"], tissue["pitch"]
    )
    spans = {}
    for role in ("qc", "tissue"):
        data = assets[role]
        spans[role] = physical_field_compatible(wsi, data)
        level, center, full = projected_window(data, l2_pitch)
        mask_format_is_tiff = "tiff" in data["format"].casefold()
        summary["raster_roles"][role].update(
            {
                "metadata_format_is_tiff": mask_format_is_tiff,
                "physical_span_within_one_coarser_pixel_of_wsi": spans[role],
                "closest_level_to_archive_l2": level,
                "projected_l2_center_112_xy": center,
                "projected_l2_full_224_xy": full,
                "mask_minus_wsi_physical_span_um_xy": [
                    ms * mp - ws * wp
                    for ws, wp, ms, mp in zip(
                        wsi["base"],
                        wsi["pitch"],
                        data["base"],
                        data["pitch"],
                        strict=True,
                    )
                ],
            }
        )
    summary["wsi_format_matches_original"] = source_format_matches
    summary["archived_l2_geometry_matches_original"] = archive_l2_matches
    summary["qc_and_tissue_share_base_shape_and_pitch"] = nominal_match
    if case["source_format"] == "mrxs":
        summary["matches_e484_mrxs_eightfold_floored_grid"] = all(
            assets[role]["base"] == [x // 8 for x in wsi["base"]]
            and same_pitch(assets[role]["pitch"], [8 * p for p in wsi["pitch"]])
            for role in ("qc", "tissue")
        )
    else:
        summary["tissue_center_projection_matches_e208_77_by_77"] = summary[
            "raster_roles"
        ]["tissue"]["projected_l2_center_112_xy"] == [77, 77]
    if not (source_format_matches and archive_l2_matches):
        disposition = "wsi_format_or_archived_l2_mismatch"
    elif not all(
        summary["raster_roles"][role]["metadata_format_is_tiff"]
        for role in ("qc", "tissue")
    ):
        disposition = "mask_metadata_format_mismatch"
    elif not all(spans.values()):
        disposition = "mask_extent_or_scale_mismatch"
    elif not nominal_match:
        disposition = "different_native_grids_require_registration"
    else:
        disposition = "same_base_grid_candidate_requires_tiff_and_overlap_proof"
    return summary | {"disposition": disposition}


def manifest_scope(cases):
    return {
        "experiment": "E487",
        "e486_inventory_sha256": MANIFEST_SHA,
        "new_case_count": len(cases),
        "cases_by_source_format": ROLES_PER_FORMAT,
        "exact_metadata_paths": len(locators(cases)),
        "metadata_query_bytes": len(metadata_path(cases).encode("ascii")),
        "metadata_response_limit_bytes": INFO_BODY_CAP,
    }


def metadata(cases):
    status, length, available = metadata_response(cases)
    rows = [qualify(case, i, available) for i, case in enumerate(cases, 1)]
    return manifest_scope(cases) | {
        "metadata_calls": 1,
        "metadata_http_status": status,
        "metadata_response_bytes": length,
        "exact_roles_returned": len(available),
        "raw_raster_body_bytes_read": 0,
        "dispositions": dict(Counter(row["disposition"] for row in rows)),
        "case_results": rows,
    }


def heads(cases):
    rows = []
    auth = e482.authorization()
    for i, case in enumerate(cases, 1):
        sources = case["original_production_raster_locators"]
        name = PurePosixPath(sources["tissue"]).name
        rows.append(
            {
                "case_slot": i,
                "source_format": case["source_format"],
                "qc": e482.head_only(
                    e482.XOPAT, "/api/raw?" + urlencode({"path": "/" + sources["qc"]})
                ),
                "tissue": e482.head_only(
                    e482.HOST,
                    f"/api/2.0/mlflow-artifacts/artifacts/3/{e482.TISSUE_RUN}/artifacts/tissue_masks/{name}",
                    auth,
                ),
            }
        )
    available_sizes = [
        row[role]["content_length"]
        for row in rows
        for role in ("qc", "tissue")
        if row[role]["status"] == 200
        and row[role]["image_or_binary_type"]
        and isinstance(row[role]["content_length"], int)
        and row[role]["content_length"] > 0
    ]
    return manifest_scope(cases) | {
        "head_calls": 10,
        "raw_raster_body_bytes_read": 0,
        "mask_tiffs_with_usable_head_lengths": len(available_sizes),
        "sum_of_usable_head_lengths_bytes": sum(available_sizes),
        "case_results": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("selection", "metadata", "heads"))
    stage = parser.parse_args().stage
    try:
        cases = frozen_cases()
        action = {"selection": manifest_scope, "metadata": metadata, "heads": heads}[
            stage
        ]
        result = action(cases)
    except AuditError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    except (
        OSError,
        http.client.HTTPException,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
    ):
        print(
            '{"error":"unavailable_or_invalid_private_input_or_response"}',
            file=sys.stderr,
        )
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
