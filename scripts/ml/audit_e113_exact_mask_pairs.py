"""Integrate frozen TMEseg posteriors over the exact E110 native footprints."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from time import perf_counter
from urllib.parse import parse_qs, urlsplit

import numpy as np


LOCK_SHA = "ac89f63fe97a7d66ab6a2e29fd25a9c595ba3f1c88c13a9a78ed1c01294613d3"
GROUPS = {
    "e81": ("e81_vessel_blood_inference", "-q7-q8.npz"),
    "e89": ("e89_stroma_tumor_inference", "-stroma-tumor.npz"),
    "e108": ("e108_inflammation_inference", "-inflam.npz"),
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def checked(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if path.is_symlink() or sha256(data) != expected:
        raise ValueError(f"Pinned E113 input differs: {path.name}")
    return data


def checked_json(path: Path, expected: str) -> dict:
    return json.loads(checked(path, expected))


def indexed(rows: list[dict], key: str) -> dict:
    by_id = {row[key]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Pinned E113 case or field roster contains duplicate IDs")
    return by_id


def ensure_bounds(bounds: np.ndarray, shape_xy: tuple[int, int]) -> None:
    low, high = bounds
    if not (
        np.isfinite(bounds).all()
        and (low >= 0).all()
        and (low < high).all()
        and (high <= shape_xy).all()
    ):
        raise ValueError("An exact E110 footprint leaves the saved posterior grid")


def overlap_weights(
    low: float, high: float, tolerance: float
) -> tuple[slice, np.ndarray]:
    start, stop = math.floor(low), math.ceil(high)
    edges = np.arange(start, stop, dtype=np.float64)
    weights = np.minimum(high, edges + 1) - np.maximum(low, edges)
    if (
        (weights <= 0).any()
        or (weights > 1).any()
        or abs(weights.sum() - (high - low)) > tolerance
    ):
        raise ValueError("Cell intersection weights do not cover the exact axis span")
    return slice(start, stop), weights


def overlap_sum(
    values: np.ndarray, bounds: np.ndarray, tolerance: float
) -> tuple[float, float]:
    ensure_bounds(bounds, values.shape[::-1])
    x_slice, x = overlap_weights(*bounds[:, 0], tolerance)
    y_slice, y = overlap_weights(*bounds[:, 1], tolerance)
    area_cells = x.sum() * y.sum()
    mass_cells = np.sum(
        values[y_slice, x_slice] * x[None, :] * y[:, None], dtype=np.float64
    )
    return float(mass_cells), float(area_cells)


def cumulative_sum(values: np.ndarray, bounds: np.ndarray) -> float:
    ensure_bounds(bounds, values.shape[::-1])
    height, width = values.shape
    prefix = np.zeros((height + 1, width + 1), dtype=np.float64)
    prefix[1:, 1:] = np.cumsum(np.cumsum(values, axis=0, dtype=np.float64), axis=1)

    def integral_at(x: float, y: float) -> float:
        # A boundary at the far edge is the upper corner of the final unit cell.
        i, j = min(math.floor(x), width - 1), min(math.floor(y), height - 1)
        u, v = x - i, y - j
        top = (1 - u) * prefix[j, i] + u * prefix[j, i + 1]
        bottom = (1 - u) * prefix[j + 1, i] + u * prefix[j + 1, i + 1]
        return (1 - v) * top + v * bottom

    (x0, y0), (x1, y1) = bounds
    return float(
        integral_at(x1, y1)
        - integral_at(x0, y1)
        - integral_at(x1, y0)
        + integral_at(x0, y0)
    )


def physical_bounds(
    target: dict, slot: str, old: dict, reg: dict, native: dict, lock: dict
) -> tuple[np.ndarray, float, float]:
    plan_sha = lock["pins"]["e110_request_plan"]
    mpp = np.array(target["native_mpp_xy"])
    pitch = np.array(lock["scoring_grid_mpp_xy"])
    model_size = np.array(lock["scoring_grid_shape_xy"])
    native_size = np.array(lock["native_roi_shape_xy"])
    if (
        target["existing_context_field"] != old["field"]
        or old["field"] != reg["field"]
        or slot != old["alias"]
        or slot != reg["alias"]
        or parse_qs(urlsplit(target["exact_future_url"]).query).get("slide_id")
        != [old["source_id"]]
        or native["input_request_plan_sha256"] != plan_sha
        or native["sealed_l1_native_reference_sha256"] != reg["source_sha256"]
        or native["status"] != "verified_native_registration"
        or not native["fixed_beats_shift_and_mirror"]
        or not native["native_mpp_verified_relative_to_L1"]
        or not np.array_equal(mpp, native["native_mpp_xy_from_source_metadata"])
        or not np.array_equal(2 * mpp, old["l1_mpp"])
        or native["native_capture_size_xy"] != lock["native_roi_shape_xy"]
        or not np.array_equal(pitch, [reg["model_spacing_um"]] * 2)
        or old["center_um"] != reg["center_um"]
    ):
        raise ValueError(
            "Native footprint and saved scoring map do not share the verified registration"
        )
    position = np.array(target["native_l0_box_xyxy"]).reshape(2, 2)
    if (
        position.dtype.kind not in "iu"
        or (position < 0).any()
        or not np.array_equal(position[1] - position[0], native_size)
    ):
        raise ValueError("E110 crop edges differ from the frozen native box")
    origin = np.array(reg["core_origin_um"])
    expected_origin = np.array(old["center_um"]) - model_size * pitch / 2
    if not np.array_equal(origin, expected_origin):
        raise ValueError("E81 registered core no longer has the frozen affine origin")
    bounds = (position * mpp - origin) / pitch
    ensure_bounds(bounds, tuple(model_size))
    registered_side = native_size * mpp
    if not np.array_equal(registered_side, native["physical_native_crop_side_um_xy"]):
        raise ValueError("E110 source receipt has a different physical crop extent")
    native_area = float(np.prod(registered_side))
    fractional_area = float(np.prod((bounds[1] - bounds[0]) * pitch))
    area_error = abs(native_area - fractional_area)
    if area_error > lock["numeric_checks"]["physical_area_absolute_tolerance_um2"]:
        raise ValueError(
            "The grid rectangle does not conserve the verified native physical area"
        )
    return bounds, native_area, area_error


def posterior_file(root: Path, group: str, field: str, entry: dict) -> Path:
    name = field + GROUPS[group][1]
    if group == "e108":
        if entry["posterior_file"] != name:
            raise ValueError("Pinned inflammation posterior basename changed")
    elif Path(entry["posterior_path"]).name != name:
        raise ValueError("Pinned vessel or stroma posterior basename changed")
    return root / "posteriors" / name


def integrate_field(
    bounds: np.ndarray,
    native_area: float,
    root: Path,
    group: str,
    field: str,
    entry: dict,
    lock: dict,
) -> tuple[dict, list, int]:
    path = posterior_file(root, group, field, entry)
    packed = checked(path, entry["posterior_sha256"])
    with np.load(io.BytesIO(packed), allow_pickle=False) as data:
        if data.files != ["probabilities"]:
            raise ValueError("Expected the frozen single posterior array")
        values = data["probabilities"]
    channels = lock["input_groups"][group]
    shape = (len(channels), *lock["scoring_grid_shape_xy"][::-1])
    if (
        values.shape != shape
        or values.dtype != np.float32
        or not np.isfinite(values).all()
        or values.min() < 0
        or values.max() > 1
    ):
        raise ValueError("Frozen posterior shape, dtype or probability range differs")
    stats, discrepancies = {}, []
    cell_area = math.prod(lock["scoring_grid_mpp_xy"])
    checks = lock["numeric_checks"]
    for channel, plane in zip(channels, values, strict=True):
        mass, area = overlap_sum(plane, bounds, checks["axis_overlap_tolerance_cells"])
        physical_area_error = abs(area * cell_area - native_area)
        if physical_area_error > checks["physical_area_absolute_tolerance_um2"]:
            raise ValueError("Fractional overlap does not conserve the exact support")
        independent_mass = cumulative_sum(plane, bounds)
        primary = mass * cell_area / native_area
        independent = independent_mass * cell_area / native_area
        error = abs(primary - independent)
        if error > checks["channel_mean_absolute_tolerance"] or not (0 <= primary <= 1):
            raise ValueError("Independent probability area integrations do not agree")
        stats[channel["name"]] = primary
        discrepancies.append((error, physical_area_error))
    return stats, discrepancies, len(packed)


def run(args) -> dict:
    lock = checked_json(args.lock, LOCK_SHA)
    pins = lock["pins"]
    roots = {group: getattr(args, group) for group in GROUPS}
    starts = perf_counter()
    plan = checked_json(
        args.e110 / "native-request-plan.private.json", pins["e110_request_plan"]
    )
    verified = checked_json(
        args.e110 / "locked-native-batch/verified-source-crops.private.json",
        pins["e110_verified_native_registrations"],
    )
    req = checked_json(args.e81 / "request-plan.private.json", pins["e81_request_plan"])
    reg = checked_json(
        args.e81 / "registered/ready-manifest.json", pins["e81_registered_fields"]
    )
    alias_lock = checked_json(
        args.pair_aliases, pins["randomized_private_pair_aliases"]
    )
    if not re.fullmatch(r"[a-f0-9]{64}", alias_lock["nonce"]):
        raise ValueError("An unsalted private alias fingerprint cannot be exported")
    aliases = alias_lock["aliases"]
    manifest = {
        group: checked_json(root / "posteriors/manifest.json", pins[GROUPS[group][0]])
        for group, root in roots.items()
    }
    if (
        reg["request_plan_sha256"] != pins["e81_request_plan"]
        or verified["input_request_plan_sha256"] != pins["e110_request_plan"]
        or verified["status"] != "verified_all_twelve"
    ):
        raise ValueError(
            "Source and registration chains do not bind the frozen crop plan"
        )
    if any(
        m["fields_sha256"] != pins["e81_registered_fields"] for m in manifest.values()
    ):
        raise ValueError(
            "Posterior manifests do not share the same scoring registration"
        )
    e108 = manifest["e108"]
    if (
        e108["channel"] != 3
        or e108["channel_name"] != "inflam"
        or [e108["posterior_spacing_um"]] * 2 != lock["scoring_grid_mpp_xy"]
        or not e108["e89_same_forward_first_field"]["bit_exact"]
        or e108["e89_same_forward_first_field"]["source_manifest_sha256"]
        != pins["e89_stroma_tumor_inference"]
    ):
        raise ValueError(
            "Cached inflammation channel/spacing or E89 forward parity differs"
        )
    cells = {group: indexed(m["fields"], "field") for group, m in manifest.items()}
    requested, registered = (indexed(obj["fields"], "field") for obj in (req, reg))
    requests = plan["case_packets"]
    verification = verified["ordered_verified_sources"]
    roi_rows = [(p["source_slot"], target) for p in requests for target in p["rois"]]
    parent_fields = {target["existing_context_field"] for _, target in roi_rows}
    if (
        len(requests) != lock["expected_pairs"]
        or len(roi_rows) != len(parent_fields)
        or len(roi_rows) != lock["expected_regions"]
        or len(verification) != len(roi_rows)
        or set(aliases) != {slot for slot, _ in roi_rows}
        or set(aliases.values())
        != {f"P{i:02}" for i in range(1, lock["expected_pairs"] + 1)}
        or any(
            parent_fields != set(fields)
            for fields in (requested, registered, *cells.values())
        )
    ):
        raise ValueError(
            "The protected plan does not bind exactly six pairs across all twelve source fields"
        )
    for pair in requests:
        if [r["direction"] for r in pair["rois"]] != ["high", "low"] or not pair[
            "rois"
        ][0]["mean_centered_evidence"] > pair["rois"][1]["mean_centered_evidence"]:
            raise ValueError("The original within-case evidence ordering changed")

    # Validate registration for every footprint before opening any array values.
    footprints = []
    for (slot, target), reference in zip(roi_rows, verification, strict=True):
        field = target["existing_context_field"]
        if cells["e108"][field]["source_sha256"] != registered[field]["raster_sha256"]:
            raise ValueError(
                "Inflammation posterior diverges from its frozen source raster"
            )
        bounds, area, error = physical_bounds(
            target, slot, requested[field], registered[field], reference, lock
        )
        footprints.append(
            (aliases[slot], target["direction"], field, bounds, area, error)
        )

    per_pair = {alias: {} for alias in aliases.values()}
    numeric_errors, area_errors, areas = [], [], []
    seam_axes = Counter()
    bytes_read = 0
    for alias, direction, field, bounds, area, geometry_error in footprints:
        scores = {}
        axes = [
            any(low < seam < high for seam in lock["scoring_grid_seams_xy"])
            for low, high in bounds.T
        ]
        seam_axes[str(sum(axes))] += 1
        areas.append(area)
        area_errors.append(geometry_error)
        for group, root in roots.items():
            stats, checks, read = integrate_field(
                bounds, area, root, group, field, cells[group][field], lock
            )
            scores.update(stats)
            numeric_errors.extend(check[0] for check in checks)
            area_errors.extend(check[1] for check in checks)
            bytes_read += read
        per_pair[alias][direction] = {
            "physical_area_mm2": area / 1e6,
            "soft_probability_area_mean": scores,
        }

    channels = [
        item["name"] for group in GROUPS for item in lock["input_groups"][group]
    ]
    for pair in per_pair.values():
        if pair["high"]["physical_area_mm2"] != pair["low"]["physical_area_mm2"]:
            raise ValueError(
                "The two same-slide footprints have different physical areas"
            )
        high, low = (pair[arm]["soft_probability_area_mean"] for arm in ("high", "low"))
        pair["higher_minus_lower_probability_points"] = {
            key: 100 * (high[key] - low[key]) for key in channels
        }
    summary = {}
    for key in channels:
        by_pair = np.array(
            [
                pair["higher_minus_lower_probability_points"][key]
                for pair in per_pair.values()
            ]
        )
        summary[key] = {
            "mean_probability_points": float(by_pair.mean()),
            "median_probability_points": float(np.median(by_pair)),
            "observed_range_probability_points": [
                float(by_pair.min()),
                float(by_pair.max()),
            ],
            "higher_positive_zero_negative_pairs": [
                int(np.count_nonzero(by_pair > 0)),
                int(np.count_nonzero(by_pair == 0)),
                int(np.count_nonzero(by_pair < 0)),
            ],
        }
    return {
        "experiment": "E113",
        "schema_version": 1,
        "preanalysis_sha256": LOCK_SHA,
        "worker_sha256": sha256(Path(__file__).read_bytes()),
        "input_manifest_sha256": pins,
        "pairs": dict(sorted(per_pair.items())),
        "summary": summary,
        "verification": {
            "full_native_footprints": len(footprints),
            "posterior_arrays": len(footprints) * len(roots),
            "soft_means_independently_verified": len(numeric_errors),
            "largest_independent_soft_mean_delta": max(numeric_errors),
            "largest_physical_area_delta_um2": max(area_errors),
            "individual_footprint_area_mm2_range": [min(areas) / 1e6, max(areas) / 1e6],
            "crop_count_by_internal_patch_seam_axes": dict(seam_axes),
            "local_npz_payload_bytes_read": bytes_read,
            "original_H_and_E_opened": False,
            "network_bytes": 0,
            "new_models_run": 0,
            "wall_seconds": perf_counter() - starts,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "e81", "e89", "e108", "e110", "pair-aliases", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.output.exists() or args.output.parent.stat().st_mode & 0o077:
        raise ValueError("Expected a new receipt in owner-only scratch")
    result = run(args)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False, sort_keys=True)
        file.write("\n")


if __name__ == "__main__":
    main()
