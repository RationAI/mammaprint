"""Validate E224 specialist GeoJSON returns using only their blinded native geometry."""

import argparse
import csv
import json
import re
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np
from shapely import GeometryCollection, box, union_all

from scripts.ml.validate_e119_contour_return import load_field


PHENOTYPES = (
    "compact_solid_group",
    "benign_gland_rim",
    "uncertain_or_in_situ_lumen",
    "small_dark_nuclei",
    "real_tissue_edge",
)
QUALITY = "artifact_ungradable"
BACKGROUND = "background"
CLASSES = (*PHENOTYPES, QUALITY)
STATUS = ("alias", "review_status", "notes")
FULL_ANCHOR = (40, 40, 984, 984)
FULL_SUPPORT_SOURCE_DIGESTS = (
    "e224_routing",
    "e33_native_geometry",
    "e229_input_lock",
    "e229_artifact_manifest",
    "e229_centroid_index",
)


def verified(path: Path, expected: str) -> bytes:
    raw = local_file(path)
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"{path.name} differs from its sealed digest")
    return raw


def local_file(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file() or path.stat().st_mode & 0o077:
        raise ValueError("An owner-only regular file is required")
    return path.read_bytes()


def owner_directory(path: Path):
    if path.is_symlink() or not path.is_dir() or path.stat().st_mode & 0o077:
        raise ValueError("An owner-only directory is required")


def native_geometry(row):
    dimensions = np.array([row["width_px"], row["height_px"]])
    pitch = np.asarray(row["pixel_pitch_um_xy"], dtype=float)
    if dimensions.dtype.kind not in "ui" or np.any(dimensions <= 0):
        raise ValueError("Invalid native raster dimensions")
    if pitch.shape != (2,) or not np.isfinite(pitch).all() or np.any(pitch <= 0):
        raise ValueError("Invalid scanner pixel pitch")
    scored = np.asarray(row["scored_xyxy_normalized"], dtype=float).reshape(2, 2)
    inner = np.asarray(row["anchor_xyxy_normalized"], dtype=float).reshape(2, 2)
    expected = scored + np.array([[20, 20], [-20, -20]]) / (dimensions * pitch)
    if (
        not np.isfinite(scored).all()
        or not np.isfinite(inner).all()
        or np.any(scored[0] < 0)
        or np.any(scored[1] > 1)
        or np.any(inner[0] >= inner[1])
        or np.max(np.abs(inner - expected)) > 1e-10
    ):
        raise ValueError("Invalid exact scored bounds or 20-µm eroded support")
    return (
        box(0, 0, *dimensions),
        box(*(inner * dimensions).ravel()),
        float(np.prod(pitch)),
    )


def area_only(geometry):
    # Clipping touching contours can return lines alongside polygons.
    if geometry.geom_type == "GeometryCollection":
        return union_all([part for part in geometry.geoms if part.area > 0])
    return geometry if geometry.area > 0 else GeometryCollection()


def measure_window(anchor, pixel_area, polygons, status, *, require_gradable=True):
    gradable = (
        anchor.difference(polygons[QUALITY])
        if status == "reviewed"
        else GeometryCollection()
    )
    if require_gradable and status == "reviewed" and gradable.area <= 0:
        raise ValueError("Mark a field with no gradable anchor support as ungradable")
    eligible = gradable
    if BACKGROUND in polygons:
        background = area_only(gradable.intersection(polygons[BACKGROUND]))
        eligible = gradable.difference(background)
    classes = {k: eligible.intersection(polygons[k]) for k in PHENOTYPES}
    if BACKGROUND in polygons:
        classes = {k: area_only(clipped) for k, clipped in classes.items()}
    overlap = {
        f"{first}|{second}": (
            classes[first].intersection(classes[second]).area * pixel_area
        )
        for first, second in combinations(PHENOTYPES, 2)
        if classes[first].intersection(classes[second]).area > 0
    }
    support = {
        "native_anchor_area_um2": anchor.area * pixel_area,
        "gradable_anchor_area_um2": gradable.area * pixel_area,
        "individually_nominated_anchor_area_um2": {
            name: geometry.area * pixel_area for name, geometry in classes.items()
        },
        "overlapping_appearance_pairs_area_um2": overlap,
        "unannotated_gradable_anchor_area_um2": (
            eligible.difference(union_all(list(classes.values()))).area * pixel_area
        ),
    }
    if BACKGROUND in polygons:
        support.update(
            eligible_anchor_area_um2=eligible.area * pixel_area,
            background_anchor_area_um2=background.area * pixel_area,
            quality_excluded_anchor_area_um2=(anchor.area - gradable.area) * pixel_area,
            background_appearance_overlap_area_um2=(
                background.intersection(
                    union_all([polygons[k] for k in PHENOTYPES])
                ).area
                * pixel_area
            ),
        )
    return support


def measure(raw: bytes, status: str, row: dict, full_anchor=None):
    frame, anchor, pixel_area = native_geometry(row)
    classes = CLASSES if full_anchor is None else (*CLASSES, BACKGROUND)
    polygons = load_field(raw, classes=classes, primary=(), roi=frame)
    if status == "ungradable" and any(not p.is_empty for p in polygons.values()):
        raise ValueError("Leave a wholly ungradable field's GeoJSON empty")
    receipt = {"status": status, "contours_sha256": sha256(raw).hexdigest()}
    if full_anchor is None:
        return {**receipt, **measure_window(anchor, pixel_area, polygons, status)}
    return {
        **receipt,
        "original_support": measure_window(
            anchor, pixel_area, polygons, status, require_gradable=False
        ),
        "full_support": measure_window(full_anchor, pixel_area, polygons, status),
    }


def read_roster(reader_dir, manifest_digest):
    owner_directory(reader_dir)
    manifest = json.loads(
        verified(reader_dir / "reader-manifest.json", manifest_digest)
    )
    fields = manifest["fields"]
    if (
        manifest["schema_version"] != 1
        or manifest["field_count"] != 24
        or manifest["verified_distinct_family_count"] != 24
        or len(fields) != 24
    ):
        raise ValueError("The exact 24-field blinded manifest is required")
    bindings = {}
    for row in fields:
        alias = row["alias"]
        if re.fullmatch(r"F[A-F0-9]{12}", alias) is None or alias in bindings:
            raise ValueError("Invalid or repeated alias")
        if (
            row["directory"] != alias
            or row["view_file"] != "native.png"
            or row["geometry_file"] != "coordinates.json"
        ):
            raise ValueError("A sealed neutral packet path changed")
        owner_directory(reader_dir / alias)
        geometry = json.loads(
            verified(reader_dir / alias / "coordinates.json", row["proof_sha256"])
        )
        if any(geometry[k] != row[k] for k in geometry):
            raise ValueError("A field's coordinates differ from the sealed index")
        bindings[alias] = row
    return bindings


def valid_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def unique_keys(items):
    values = {}
    for key, value in items:
        if key in values:
            raise ValueError("Repeated full-support manifest key or field alias")
        values[key] = value
    return values


def expanded_anchor(row, proof):
    if proof["reader_geometry_sha256"] != row["proof_sha256"] or not all(
        valid_sha256(proof[name])
        for name in ("e229_mask_sha256", "e229_centroid_csv_sha256")
    ):
        raise ValueError(
            "Expanded field differs from its reader proof or E229 hash contract"
        )
    dimensions = np.array([row["width_px"], row["height_px"]])
    pitch = np.asarray(row["pixel_pitch_um_xy"], dtype=float)
    scale = 0.5 / pitch
    origin = np.asarray(proof["author_origin_native_xy"], dtype=float)
    source_tile = np.asarray(
        proof["original_scored_xyxy_author_px"], dtype=float
    ).reshape(2, 2)
    expected_scored = (
        np.asarray(row["scored_xyxy_normalized"]).reshape(2, 2) * dimensions
    )
    full = origin + np.reshape(FULL_ANCHOR, (2, 2)) * scale
    sealed_full = np.asarray(proof["full_anchor_xyxy_native_px"], dtype=float).reshape(
        2, 2
    )
    if (
        origin.shape != (2,)
        or not np.isfinite(origin).all()
        or not np.isfinite(source_tile).all()
        or np.any(origin < -1e-8)
        or np.any(origin + 1024 * scale > dimensions + 1e-8)
        or np.any(source_tile[0] < 0)
        or np.any(source_tile[1] > 1024)
        or np.any(source_tile[0] >= source_tile[1])
        or not np.allclose(
            origin + source_tile * scale, expected_scored, rtol=0, atol=1e-8
        )
        or not np.allclose(full, sealed_full, rtol=0, atol=1e-8)
        or np.any(full[0] > expected_scored[0] + 20 / pitch + 1e-8)
        or np.any(full[1] < expected_scored[1] - 20 / pitch - 1e-8)
    ):
        raise ValueError(
            "Full support differs from the original native-to-author registration"
        )
    return box(*full.ravel())


def read_expanded_support(path, digest, manifest_digest, bindings):
    support = json.loads(verified(path, digest), object_pairs_hook=unique_keys)
    hashes = support["source_metadata_sha256"]
    if (
        support["schema_version"] != 2
        or support["experiment"] != "E232"
        or support["reader_manifest_sha256"] != manifest_digest
        or support["verified_distinct_family_count"] != 24
        or tuple(support["full_anchor_author_xyxy"]) != FULL_ANCHOR
        or set(hashes) != set(FULL_SUPPORT_SOURCE_DIGESTS)
        or not all(valid_sha256(value) for value in hashes.values())
        or set(support["fields"]) != set(bindings)
    ):
        raise ValueError(
            "Full-support metadata differs from the sealed reader and E229 scope"
        )
    windows = {}
    for alias, row in bindings.items():
        native_geometry(row)
        windows[alias] = expanded_anchor(row, support["fields"][alias])
    return windows


def validate(
    reader_dir, manifest_digest, returns, full_support=None, full_support_digest=None
):
    owner_directory(returns)
    bindings = read_roster(reader_dir, manifest_digest)
    if (full_support is None) != (full_support_digest is None):
        raise ValueError(
            "Full support requires its owner-only manifest and sealed digest"
        )
    windows = (
        {}
        if full_support is None
        else read_expanded_support(
            full_support, full_support_digest, manifest_digest, bindings
        )
    )
    state_raw = local_file(returns / "review.csv")
    reader = csv.DictReader(state_raw.decode("utf-8-sig").splitlines())
    if tuple(reader.fieldnames or ()) != STATUS:
        raise ValueError("The review.csv header differs from the template")
    statuses = {}
    for row in reader:
        alias, state = row["alias"], row["review_status"]
        if (
            alias not in bindings
            or alias in statuses
            or state not in {"reviewed", "ungradable"}
            or None in row
            or row["notes"] is None
        ):
            raise ValueError("Each alias requires exactly one valid review row")
        statuses[alias] = state
    if set(statuses) != set(bindings):
        raise ValueError("Supply all 24 review status rows")
    observed = {
        k: measure(local_file(returns / f"{k}.geojson"), statuses[k], v, windows.get(k))
        for k, v in bindings.items()
    }
    receipt = {
        "experiment": "E224",
        "scope": "blind specialist return geometry validation only",
        "reader_manifest_sha256": manifest_digest,
        "review_status_sha256": sha256(state_raw).hexdigest(),
        "validated_blinded_native_fields": observed,
    }
    if windows:
        receipt.update(
            experiment="E232", full_support_manifest_sha256=full_support_digest
        )
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", type=Path, required=True)
    parser.add_argument("--reader-manifest-sha256", required=True)
    parser.add_argument("--return-dir", type=Path, required=True)
    parser.add_argument("--full-support", type=Path)
    parser.add_argument("--full-support-sha256")
    args = parser.parse_args()
    out = validate(
        args.reader,
        args.reader_manifest_sha256,
        args.return_dir,
        args.full_support,
        args.full_support_sha256,
    )
    print(json.dumps(out, indent=2, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
