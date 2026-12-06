"""Score sealed E119 contours against the original E89 tumor and stroma grid."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapely
from shapely.affinity import affine_transform

from scripts.ml import audit_e113_exact_mask_pairs as frozen
from scripts.ml import validate_e119_contour_return as contour


PACKET_SHA = "9df39ffeb563a89d92f02651d3ea6148fd8f84856069cb200b54a18f92087107"
ROUTE_SHA = "3266bedcdd724409f7af92c053d3b2935369d3ccda7147803f6bb65842690ff1"
JOIN_SHA = "020d05d8dec9182506d92af7c4b64ff2a11c5164e88fb3108e3d8e2e42eb8468"
CHANNELS = ("stroma", "tumor")
AREA_ATOL = 1e-7
ANNOTATION_ATOL = 1e-8
ROWS_PER_BLOCK = 32


@dataclass(frozen=True)
class GridGeometry:
    native_size_xy: tuple[int, int]
    grid_shape_xy: tuple[int, int]
    native_mpp_xy: tuple[float, float]
    grid_pitch_um_xy: tuple[float, float]
    bounds_grid_xy: tuple[tuple[float, float], tuple[float, float]]

    def __post_init__(self):
        native = np.asarray(self.native_size_xy)
        grid = np.asarray(self.grid_shape_xy)
        mpp = np.asarray(self.native_mpp_xy)
        pitch = np.asarray(self.grid_pitch_um_xy)
        bounds = np.asarray(self.bounds_grid_xy)
        if (
            any(
                a.shape != (2,) or not np.isfinite(a).all() or (a <= 0).any()
                for a in (native, grid, mpp, pitch)
            )
            or native.dtype.kind not in "ui"
            or grid.dtype.kind not in "ui"
            or bounds.shape != (2, 2)
            or not np.isfinite(bounds).all()
            or not np.allclose(
                (bounds[1] - bounds[0]) * pitch, native * mpp, atol=1e-10, rtol=0
            )
        ):
            raise ValueError(
                "Native dimensions, pitch and verified grid bounds do not agree"
            )
        frozen.ensure_bounds(bounds, self.grid_shape_xy)

    def to_grid(self, region):
        sx, sy = np.divide(self.native_mpp_xy, self.grid_pitch_um_xy)
        ox, oy = self.bounds_grid_xy[0]
        return affine_transform(region, (sx, 0, 0, sy, ox, oy))


def integrate_region(region, planes, cell_area):
    """Integrate a grid-coordinate polygon over fractional unit raster cells."""
    if region.is_empty or region.area <= 0:
        return 0.0, np.zeros(len(CHANNELS))
    xlo, ylo, xhi, yhi = region.bounds
    x0, y0 = math.floor(xlo), math.floor(ylo)
    x1, y1 = math.ceil(xhi), math.ceil(yhi)
    if x0 < 0 or y0 < 0 or x1 > planes.shape[2] or y1 > planes.shape[1]:
        raise ValueError("A graded polygon leaves the verified mask grid")
    shapely.prepare(region)
    area = 0.0
    mass = np.zeros(len(CHANNELS))
    for start in range(y0, y1, ROWS_PER_BLOCK):
        stop = min(start + ROWS_PER_BLOCK, y1)
        xx, yy = np.meshgrid(np.arange(x0, x1), np.arange(start, stop))
        cells = shapely.box(xx, yy, xx + 1, yy + 1)
        whole = shapely.covers(region, cells)
        boundary = ~whole & shapely.intersects(region, cells)
        weights = whole.astype(float)
        weights[boundary] = shapely.area(shapely.intersection(region, cells[boundary]))
        area += weights.sum(dtype=float)
        mass += (planes[:, start:stop, x0:x1] * weights).sum(axis=(1, 2), dtype=float)
    area *= cell_area
    if not math.isclose(area, region.area * cell_area, abs_tol=AREA_ATOL, rel_tol=0):
        raise ValueError("Raster cell fractions do not conserve polygon area")
    return area, mass * cell_area


def summarize(region_stats, totals):
    area, mass = region_stats
    total_area, total_mass = totals
    return {
        "area_um2": area,
        "fraction_of_gradable_area": area / total_area if total_area else None,
        "channels": {
            name: {
                "probability_mass_um2": float(value),
                "mean_probability": float(value / area) if area else None,
                "fraction_of_gradable_probability_mass": float(value / whole)
                if whole
                else None,
            }
            for name, value, whole in zip(CHANNELS, mass, total_mass, strict=True)
        },
    }


def score_field(geometry, planes, readers):
    """Score one verified field while keeping independent reader contours separate."""
    if (
        planes.shape != (len(CHANNELS), *geometry.grid_shape_xy[::-1])
        or planes.dtype.kind != "f"
        or not np.isfinite(planes).all()
        or (planes < 0).any()
        or (planes > 1).any()
        or not readers
    ):
        raise ValueError(
            "Expected the two calibrated, finite probability planes and sealed readers"
        )
    native = shapely.box(0, 0, *geometry.native_size_xy)
    native_cell_area = math.prod(geometry.native_mpp_xy)
    grid_cell_area = math.prod(geometry.grid_pitch_um_xy)
    if any(status not in {"reviewed", "ungradable"} for status, _ in readers):
        raise ValueError("A reader has no explicit gradability status")
    excluded = shapely.union_all(
        [
            native if status == "ungradable" else polygons[contour.QUALITY]
            for status, polygons in readers
        ]
    )
    if not native.covers(excluded) and not excluded.is_empty:
        raise ValueError("An excluded polygon leaves the verified native crop")
    gradable = native.difference(excluded)
    totals = integrate_region(geometry.to_grid(gradable), planes, grid_cell_area)
    if not math.isclose(
        totals[0], gradable.area * native_cell_area, abs_tol=AREA_ATOL, rel_tol=0
    ):
        raise ValueError("Native area and exact shared grid support disagree")
    results = []
    for status, polygons in readers:
        clipped = {
            name: gradable.intersection(polygons[name]) for name in contour.PRIMARY
        }
        clipped["unannotated"] = gradable.difference(
            shapely.union_all(list(clipped.values()))
        )
        region_stats = {
            name: integrate_region(geometry.to_grid(region), planes, grid_cell_area)
            for name, region in clipped.items()
        }
        covered_area = sum(area for area, _ in region_stats.values())
        covered_mass = np.sum([mass for _, mass in region_stats.values()], axis=0)
        if not math.isclose(
            covered_area, totals[0], abs_tol=AREA_ATOL, rel_tol=0
        ) or not np.allclose(
            covered_mass,
            totals[1],
            atol=AREA_ATOL,
            rtol=0,
        ):
            raise ValueError(
                "Disjoint contours and unannotated area do not reconcile with the full gradable mask"
            )
        definite = region_stats["epithelial_looking_definite"]
        unresolved = region_stats["cohesive_unresolved"]
        results.append(
            {
                "review_status": status,
                "regions": {
                    name: summarize(stats, totals)
                    for name, stats in region_stats.items()
                },
                "sensitivity_epithelial_definite_plus_cohesive_unresolved": summarize(
                    (definite[0] + unresolved[0], definite[1] + unresolved[1]),
                    totals,
                ),
            }
        )
    return {
        "native_area_um2": native.area * native_cell_area,
        "quality_excluded_area_um2": excluded.area * native_cell_area,
        "all_gradable": summarize(totals, totals),
        "readers": results,
    }


def require_private(folder):
    if not folder.is_dir() or folder.is_symlink() or folder.stat().st_mode & 0o077:
        raise ValueError("Use an owner-only local directory")


def read_sealed_reader(seal_path, expected_sha):
    require_private(seal_path.parent)
    seal = frozen.checked_json(seal_path, expected_sha)
    fields = seal["fields"]
    if (
        seal["experiment"] != "E119"
        or seal["status"] != "blinded_contour_geometry_validated"
        or seal["packet_manifest_sha256"] != PACKET_SHA
        or set(fields) != set(contour.ALIASES)
    ):
        raise ValueError(
            "Sealed contour return does not match the fixed E119 blinded packet"
        )
    raw_status = frozen.checked(
        seal_path.parent / "review.csv", seal["review_csv_sha256"]
    )
    with io.StringIO(raw_status.decode("utf-8-sig"), newline="") as stream:
        rows = csv.DictReader(stream)
        read_status = list(rows)
    if tuple(rows.fieldnames or ()) != contour.STATUS_HEADER or len(read_status) != len(
        fields
    ):
        raise ValueError(
            "Sealed status CSV does not match the fixed E119 columns or roster"
        )
    if {r["field_id"]: r["review_status"] for r in read_status} != {
        name: row["review_status"] for name, row in fields.items()
    }:
        raise ValueError("Sealed status CSV and validation receipt disagree")
    results = {}
    for alias in contour.ALIASES:
        field = fields[alias]
        status = field["review_status"]
        if status not in {"reviewed", "ungradable"}:
            raise ValueError("Sealed contour return has no explicit gradability status")
        raw = frozen.checked(
            seal_path.parent / f"{alias}.geojson", field["geojson_sha256"]
        )
        polygons = contour.load_field(raw)
        excluded = contour.ROI if status == "ungradable" else polygons[contour.QUALITY]
        gradable = contour.ROI.difference(excluded)
        if status == "reviewed" and gradable.area <= 0:
            raise ValueError("A sealed reviewed field has no gradable support")
        areas = {
            name: gradable.intersection(polygons[name]).area for name in contour.PRIMARY
        }
        unannotated = gradable.difference(
            shapely.union_all([polygons[n] for n in contour.PRIMARY])
        ).area
        recorded = (
            field["excluded_px2"],
            field["gradable_px2"],
            field["unannotated_gradable_px2"],
            *(field["primary_class_gradable_px2"][name] for name in contour.PRIMARY),
        )
        if not np.allclose(
            recorded,
            (excluded.area, gradable.area, unannotated, *areas.values()),
            atol=ANNOTATION_ATOL,
            rtol=0,
        ):
            raise ValueError("Sealed annotation area accounting did not reproduce")
        results[alias] = (status, polygons)
    return results


def bind_geometry(args):
    """Resolve and verify all native/grid identities before any posteriors are opened."""
    require_private(args.route.parent)
    route = frozen.checked_json(args.route, ROUTE_SHA)
    lock = frozen.checked_json(args.e113_lock, frozen.LOCK_SHA)
    pins = lock["pins"]
    routed = route["protected_route"]
    if (
        route["blinded_packet_manifest_sha256"] != PACKET_SHA
        or route["source_e117_exact_join_sha256"] != JOIN_SHA
        or route["native_source_verified_sha256"]
        != pins["e110_verified_native_registrations"]
        or set(routed) != set(contour.ALIASES)
        or len({value["native_source_ordinal"] for value in routed.values()})
        != len(contour.ALIASES)
        or tuple(x["name"] for x in lock["input_groups"]["e89"]) != CHANNELS
    ):
        raise ValueError(
            "Frozen contour route, source checks or mask channel identities differ"
        )
    plan = frozen.checked_json(
        args.e110 / "native-request-plan.private.json", pins["e110_request_plan"]
    )
    capture = frozen.checked_json(
        args.e110 / "locked-native-batch/verified-source-crops.private.json",
        pins["e110_verified_native_registrations"],
    )
    old = frozen.checked_json(
        args.e81 / "request-plan.private.json", pins["e81_request_plan"]
    )
    registration = frozen.checked_json(
        args.e81 / "registered/ready-manifest.json", pins["e81_registered_fields"]
    )
    posterior = frozen.checked_json(
        args.e89 / "posteriors/manifest.json", pins["e89_stroma_tumor_inference"]
    )
    if (
        registration["request_plan_sha256"] != pins["e81_request_plan"]
        or capture["input_request_plan_sha256"] != pins["e110_request_plan"]
        or capture["status"] != "verified_all_twelve"
        or posterior["fields_sha256"] != pins["e81_registered_fields"]
    ):
        raise ValueError(
            "Native capture and E89 manifest do not share E81 registration"
        )
    requests = [
        (pair["source_slot"], target)
        for pair in plan["case_packets"]
        for target in pair["rois"]
    ]
    records = capture["ordered_verified_sources"]
    requested, registered, saved = (
        frozen.indexed(obj["fields"], "field") for obj in (old, registration, posterior)
    )
    if len(requests) != len(records) or len(requests) != lock["expected_regions"]:
        raise ValueError("Frozen native roster size differs")
    maps = {}
    pairs = defaultdict(dict)
    for alias in contour.ALIASES:
        row = routed[alias]
        ordinal = row["native_source_ordinal"]
        if not isinstance(ordinal, int) or ordinal not in range(1, len(records) + 1):
            raise ValueError("Contour route has an out-of-scope native ordinal")
        slot, target = requests[ordinal - 1]
        record = records[ordinal - 1]
        direction = target["direction"]
        if (
            slot != row["private_pair_slot"]
            or direction != row["protected_evidence_direction"]
            or direction not in {"high", "low"}
            or direction in pairs[slot]
            or target["native_mpp_xy"] != row["native_mpp_xy"]
            or record["sealed_native_png_sha256"] != row["original_png_sha256"]
        ):
            raise ValueError(
                "Sealed contour alias calibration, crop identity or split role differs"
            )
        name = target["existing_context_field"]
        bounds, _, _ = frozen.physical_bounds(
            target, slot, requested[name], registered[name], record, lock
        )
        geometry = GridGeometry(
            tuple(lock["native_roi_shape_xy"]),
            tuple(lock["scoring_grid_shape_xy"]),
            tuple(target["native_mpp_xy"]),
            tuple(lock["scoring_grid_mpp_xy"]),
            tuple(tuple(edge) for edge in bounds),
        )
        posterior_path = frozen.posterior_file(args.e89, "e89", name, saved[name])
        maps[alias] = (geometry, posterior_path, saved[name]["posterior_sha256"])
        pairs[slot][direction] = alias
    if len(pairs) != 2 or any(set(pair) != {"high", "low"} for pair in pairs.values()):
        raise ValueError("Expected exactly two original higher/lower same-slide pairs")
    return maps, list(pairs.values())


def run(args):
    require_private(args.output.parent)
    if args.output.exists():
        raise ValueError("Require a fresh owner-private result filename")
    paths = args.annotation_seal
    digests = args.annotation_sha256
    if (
        not 1 <= len(paths) <= 2
        or len(paths) != len(digests)
        or len({p.parent.resolve() for p in paths}) != len(paths)
    ):
        raise ValueError(
            "Supply one or two independently sealed return directories, with matching digests"
        )
    readers = [
        read_sealed_reader(path, digest)
        for path, digest in zip(paths, digests, strict=True)
    ]
    maps, pairs = bind_geometry(args)
    scores = {}
    for alias, (geometry, path, digest) in maps.items():
        raw = frozen.checked(path, digest)
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            if archive.files != ["probabilities"]:
                raise ValueError(
                    "Stored E89 grid must contain exactly the original float32 posterior"
                )
            values = archive["probabilities"]
            if values.dtype != np.float32:
                raise ValueError(
                    "Stored E89 posterior dtype differs from the original float32 grid"
                )
        scores[alias] = score_field(
            geometry, values, [reader[alias] for reader in readers]
        )
    with args.output.open("x") as output:
        json.dump(
            {
                "experiment": "E120",
                "status": "sealed_e119_contours_scored",
                "blinded_packet_manifest_sha256": PACKET_SHA,
                "annotation_seal_sha256s": digests,
                "frozen_e113_lock_sha256": frozen.LOCK_SHA,
                "frozen_e119_route_sha256": ROUTE_SHA,
                "fields": scores,
                "protected_evidence_order_for_pairs": pairs,
            },
            output,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        output.write("\n")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("e110", "e81", "e89", "e113-lock", "route", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--annotation-seal", action="append", type=Path, required=True)
    parser.add_argument("--annotation-sha256", action="append", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
