"""Freeze and area-integrate the exact cached BIFOCAL optical plane inputs."""

import argparse
import ctypes
import hashlib
import itertools
import math
import os
import secrets
import subprocess
from pathlib import Path

import numpy as np
import tifffile

from scripts.ml import acquire_e420_project_native_he as custody
from scripts.ml import audit_e126_bifocal_optics as optics
from scripts.ml import audit_e127_bifocal_registration as reg
from scripts.ml import audit_e129_bifocal_local_focus as polygons


ROOT = Path("outputs/mask-error-driven-loop-20261205")
PROTOCOL = ROOT / "e483-bifocal-tilseg-optical-protocol.md"
PROTOCOL_SHA = "b05756a0e3890cbb72f0161cb9bb7f92b46eb7a91009ccb25ed549589bfb1a34"
E126_SHA = "b55095bd869e52b39464bdafc3302012c1da229fc82da22542a076a2bf9301b6"
E127_SHA = "091d85c6e19955291b98763f1c54ff04fbd1f34efa991eba3917cc4207c6330b"
E129_SHA = "f4fd8ee556bb9edb8a39f6a21468088b758119e5fbc0bcc7421f1a444cb5fc4a"
KERNEL = Path(__file__).with_name("e483_fractional_native_rgb.c")
KERNEL_SHA = "e7f316f214aab38e8dad20dda70a7c13640998508d5583fba9acc93e8eb87b48"
PITCH_TEXT = "0.242797397769517"
PITCH, SIDE = float(PITCH_TEXT), 50
Z = (-5, -2, 0, 2, 5)
CELLS = 272
sha, require = optics.sha256, custody.require


def pinned(path, digest, *, private=False):
    import json

    if private:
        raw = custody.read_private(path, digest, limit=1_000_000)
    else:
        require(sha(path) == digest, "The original protocol or public evidence changed")
        raw = path.read_bytes()
    return json.loads(raw)


def write(path, value):
    blob = custody.encoded(value)
    custody.write_private(path, blob)
    return custody.digest(blob)


def evidence():
    require(
        sha(PROTOCOL) == PROTOCOL_SHA and sha(KERNEL) == KERNEL_SHA,
        "E483 protocol or exact RGB integration kernel changed",
    )
    e126 = pinned(ROOT / "e126-bifocal-first-field-profiles.json", E126_SHA)
    e127 = pinned(ROOT / "e127-bifocal-cross-scanner-registration.json", E127_SHA)
    e129 = pinned(ROOT / "e129-bifocal-local-focus-sensitivity.json", E129_SHA)
    require(
        e127["registration"]["passes_geometry_gate"]
        and e127["acquisition_manifest_sha256"] == reg.FIELD_MANIFEST_SHA
        and e129["geometry"]["e127_sha256"] == E127_SHA,
        "Earlier same-field native z0 geometry or E129 measured scope changed",
    )
    return e126, e127, e129


def output_cells(e129):
    stride = SIDE * PITCH
    expected = [f"r{row}c{col}" for row in range(1, 5) for col in range(1, 5)]
    require(
        e129["geometry"]["eligible_squares"] == expected,
        "The pre-existing sixteen E129 eligible squares changed",
    )
    primary = [
        {"index": label, "grid": "E129_anchors", "center_xy_um": [x, y]}
        for label, (y, x) in zip(
            expected, itertools.product(polygons.CENTERS, repeat=2), strict=True
        )
    ]
    require(stride < polygons.SIDE, "A TILseg cell leaves the original E129 square")
    secondary = [
        {
            "index": f"r{row + 1:02d}c{col + 1:02d}",
            "grid": "central_grid",
            "center_xy_um": [(col - 7.5) * stride, (row - 7.5) * stride],
        }
        for row, col in itertools.product(range(16), repeat=2)
    ]
    require(
        len(primary + secondary) == CELLS and 8 * stride < 105.0,
        "The central optical field leaves the original E127 spatial scope",
    )
    return primary + secondary


def verify_anchor_support(mpp, shape_xy, transform, e129, scanner):
    _, checked = polygons.image_support(shape_xy, mpp, transform)
    carried = e129["geometry"]["native_support_by_scanner"][scanner]
    for cell_id, (box, weights, measured) in checked.items():
        old = carried[cell_id]
        require(
            old["native_bounds_xyxy"] == box
            and old["native_fractional_weights_sha256"]
            == hashlib.sha256(weights.tobytes()).hexdigest()
            and abs(old["polygon_area_um2"] - measured) <= 1e-10,
            "The original E129 matched region failed exact native support verification",
        )


def geometry(manifest):
    _, e127, e129 = evidence()
    assets = reg.read_sources(manifest)
    cells = output_cells(e129)
    top_left = np.asarray([c["center_xy_um"] for c in cells], dtype=np.float64) - (
        SIDE * PITCH / 2
    )
    fit = e127["registration"]["full_field_similarity"]
    cross = (
        fit["scale"] * np.exp(1j * np.deg2rad(fit["angle_degrees"])),
        complex(*fit["translation_xy_um"]),
    )
    result = {}
    for source, (path, spec) in assets.items():
        with tifffile.TiffFile(path, _multifile=False, _useframes=False) as stack:
            mpp, positioned = optics.read_ome(stack, spec)
        mpp_xy = mpp[:2]
        require(
            positioned and list(mpp_xy) == e127["planes"][source]["mpp_xy"],
            "The pinned measured z and native scale changed",
        )
        transform = (1 + 0j, 0 + 0j) if source == "hamamatsu_s60" else cross
        verify_anchor_support(mpp_xy, spec.shape_xy, transform, e129, source)
        origin = (
            reg.forward(transform, top_left) / mpp_xy + np.asarray(spec.shape_xy) / 2
        )
        linear = (
            reg.forward(
                (transform[0], 0j), np.array([[PITCH, 0], [0, PITCH]], np.float64)
            )
            / mpp_xy
        )
        corners = (
            origin[:, None, :]
            + SIDE
            * np.array([[0, 0], linear[0], linear[1], linear.sum(axis=0)])[None, :, :]
        )
        require(
            np.all(corners >= 0.0) and np.all(corners <= np.asarray(spec.shape_xy)),
            "Some original optical probe would need extrapolated pixel support",
        )
        result[source] = {
            "native_shape_xy": list(spec.shape_xy),
            "native_mpp_xy": list(mpp_xy),
            "native_indices": [optics.Z_OFFSETS.index(z) for z in Z],
            "relative_optical_z_um": list(Z),
            "expected_exact_native_z0_rgb_sha256": e127["planes"][source][
                "native_z0_rgb_sha256"
            ],
            "centred_y_down_tilseg_pitch_um": PITCH_TEXT,
            "native_step_vectors_x_y": linear.tolist(),
            "native_tile_corner_origins_xy": origin.tolist(),
        }
    return assets, {"cells": cells, "physical_grid_by_scanner": result}


def prepare(args):
    custody.private_directory(args.out.parent)
    _, report = geometry(args.manifest)
    mapping = [
        {"alias": "V" + secrets.token_hex(7).upper(), "scanner": scanner, "z_um": z}
        for scanner, z in itertools.product(optics.SCANNERS, Z)
    ]
    require(len({m["alias"] for m in mapping}) == 10, "Opaque staging alias collision")
    stamp = {
        "experiment": "E483",
        "protocol_sha256": PROTOCOL_SHA,
        "worker_sha256": sha(Path(__file__)),
        "asset_manifest_sha256": reg.FIELD_MANIFEST_SHA,
        "geometry_locked_without_plane_decode_or_model_fit": True,
        "role_map_private": sorted(mapping, key=lambda a: a["alias"]),
        **report,
    }
    print(write(args.out, stamp))


def compiler(path):
    subprocess.run(
        [
            "/usr/bin/clang",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-dynamiclib",
            str(KERNEL),
            "-o",
            str(path),
        ],
        check=True,
    )
    library = ctypes.CDLL(str(path))
    run = library.e483_resample
    u8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    fp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    run.argtypes = [
        u8,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        fp,
        fp,
        ctypes.c_int,
        u8,
        ctypes.POINTER(ctypes.c_double),
    ]
    run.restype = ctypes.c_int
    return run


def render(run, rgb, origins, vectors):
    require(
        rgb.dtype == np.uint8 and rgb.ndim == 4 and rgb.shape[3] == 3,
        "Expected original native RGB stack",
    )
    planes, height, width, _ = rgb.shape
    buffer = np.empty((planes, len(origins), SIDE, SIDE, 3), dtype=np.uint8)
    error = ctypes.c_double()
    code = run(
        np.ascontiguousarray(rgb),
        width,
        height,
        planes,
        np.ascontiguousarray(origins, dtype=np.float64),
        np.ascontiguousarray(vectors, dtype=np.float64),
        len(origins),
        buffer,
        ctypes.byref(error),
    )
    require(
        code == 0,
        "Original native area, unclipped physical support, or area weighting failed",
    )
    return buffer, error.value


def oracle(rgb, origins, vectors, output, indices, points):
    vx, vy = np.asarray(vectors, dtype=np.float64)
    pos = np.asarray(origins, dtype=np.float64)
    checked = 0
    for tile in indices:
        for y, x in points:
            origin = pos[tile] + x * vx + y * vy
            polygon = np.asarray([origin, origin + vx, origin + vx + vy, origin + vy])
            (x0, y0, x1, y1), weights = polygons.fractional_pixel_weights(polygon)
            samples = rgb[:, y0:y1, x0:x1, :]
            reference = np.einsum("xy,zxyc->zc", weights, samples) / weights.sum()
            require(
                np.array_equal(
                    np.floor(reference + 0.5).astype(np.uint8), output[:, tile, y, x]
                ),
                "The independent E129 literal polygon clip changed exact rounded RGB",
            )
            checked += len(rgb)
    return checked


def synthetic(make):
    src = np.arange(93 * 93 * 3, dtype=np.uint8).reshape((1, 93, 93, 3))
    origin = np.array([[7.73011, 6.8111]])
    first = np.array([[1.1, 0.0], [0.0, 1.1]])
    tilt = np.array([[1.433, 0.091], [-0.091, 1.433]])
    count = 0
    for vectors in (first, tilt):
        test, error = render(make, src, origin, vectors)
        require(error <= 1e-8, "Unexpected synthetic coverage residual")
        count += oracle(
            src,
            origin,
            vectors,
            test,
            (0,),
            ((0, 0), (10, 7), (15, 23), (49, 49), (25, 30)),
        )
    shifted = np.array([[-0.3, 10.1]])
    try:
        render(make, src, shifted, first)
    except ValueError:
        return {
            "synthetic_rotated_and_axis_aligned_colors": count,
            "setup_rejects_out_of_frame_pixels": True,
        }
    raise ValueError("Synthetic outside-support probe passed the strict native gate")


def native_drift(rgb, scanner, mpp, receipt):
    p = receipt["profiles"][scanner]
    x0, y0, x1, y1 = p["native_roi_xyxy_px"]
    roi = rgb[:, y0:y1, x0:x1]
    h, w = roi.shape[1:3]
    window = np.outer(np.hanning(h), np.hanning(w))
    reference = optics.drift_spectrum(roi[Z.index(0)], window)
    old = {z["z_relative_um"]: z for z in p["optical_planes"]}
    deliver = {}
    for z, data in zip(Z, roi, strict=True):
        found = optics.drift_diagnostic(
            reference, optics.drift_spectrum(data, window), (h, w), mpp
        )
        target = old[z]["lateral_drift_diagnostic"]
        require(
            found is not None
            and found["integer_shift_xy_px"] == target["integer_shift_xy_px"]
            and found["integer_shift_xy_um"] == target["integer_shift_xy_um"]
            and not found["peak_at_search_limit"]
            and math.isclose(
                found["normalized_phase_peak"],
                target["normalized_phase_peak"],
                abs_tol=1e-13,
                rel_tol=0,
            ),
            "Earlier pinned E126 native crop phase diagnostic did not reproduce",
        )
        deliver[str(z)] = found
    return deliver


def stage(args):
    plan = pinned(args.plan, args.plan_sha, private=True)
    e126, _, _ = evidence()
    assets, geometry_plan = geometry(args.manifest)
    require(
        plan["experiment"] == "E483"
        and plan["protocol_sha256"] == PROTOCOL_SHA
        and plan["worker_sha256"] == sha(Path(__file__))
        and plan["asset_manifest_sha256"] == reg.FIELD_MANIFEST_SHA
        and plan["geometry_locked_without_plane_decode_or_model_fit"] is True
        and all(plan[k] == v for k, v in geometry_plan.items()),
        "Prepared exact optical plane grid differs from independently recreated metadata",
    )
    mapping = {(m["scanner"], m["z_um"]): m["alias"] for m in plan["role_map_private"]}
    require(
        set(mapping) == set(itertools.product(optics.SCANNERS, Z))
        and len(set(mapping.values())) == 10,
        "Original frozen measured optical treatment assignments changed",
    )
    custody.private_directory(args.out.parent)
    args.out.mkdir(mode=0o700)
    (args.out / "rgb").mkdir(mode=0o700)
    worker = compiler(args.out / "fractional-rgb.dylib")
    fixture = synthetic(worker)
    records, checks, literal_checks = {}, {}, 0
    for scanner, (path, spec) in assets.items():
        shape = spec.shape_xy
        geo = geometry_plan["physical_grid_by_scanner"][scanner]
        with tifffile.TiffFile(path, _multifile=False, _useframes=False) as stack:
            mpp, positioned = optics.read_ome(stack, spec)
            require(
                positioned and list(mpp[:2]) == geo["native_mpp_xy"],
                "Original optical stack is not verified",
            )
            native = np.stack(
                [
                    optics.read_roi(stack, plane, spec, (0, 0, *shape))
                    for plane in geo["native_indices"]
                ]
            )
        require(
            hashlib.sha256(native[Z.index(0)].tobytes()).hexdigest()
            == geo["expected_exact_native_z0_rgb_sha256"],
            "Original exact cross-scanner reference RGB changed",
        )
        drift = native_drift(native, scanner, mpp[:2], e126)
        origins, vectors = (
            geo["native_tile_corner_origins_xy"],
            geo["native_step_vectors_x_y"],
        )
        result, error = render(worker, native, origins, vectors)
        checks[scanner] = {
            "max_native_area_error_px2": error,
            "original_E126_drift": drift,
            "exact_decoded_native_rgb_shas_by_offset": {
                str(z): hashlib.sha256(data.tobytes()).hexdigest()
                for z, data in zip(Z, native, strict=True)
            },
        }
        literal_checks += oracle(
            native,
            origins,
            vectors,
            result,
            (*range(16), *range(16, CELLS, 17)),
            ((0, 0), (49, 49), (25, 25), (49, 0), (0, 49)),
        )
        for z, tiles in zip(Z, result, strict=True):
            alias = mapping[scanner, z]
            loc = args.out / "rgb" / (alias + ".npy")
            with loc.open("xb") as stream:
                np.save(stream, tiles, allow_pickle=False)
            records[alias] = sha(loc)
    require(
        len(records) == 10 and literal_checks == 1600,
        "Incomplete optical staging or independent literal sample",
    )
    neutral = {
        "experiment": "E483",
        "source_plan_sha256": args.plan_sha,
        "protocol_sha256": PROTOCOL_SHA,
        "cells_per_alias": CELLS,
        "staged_RGB_sha256": records,
        "scanner_z_or_source_labels_present": False,
    }
    proof = {
        "experiment": "E483",
        "protocol_sha256": PROTOCOL_SHA,
        "geometry_plan_sha256": args.plan_sha,
        "worker_sha256": sha(Path(__file__)),
        "neutral_manifest_sha256": write(args.out / "manifest.private.json", neutral),
        "pre_scoring_optical_and_original_z0_gate": checks,
        "literal_native_polygon_validation_color_vectors": literal_checks,
        "geometry_kernel_synthetic": fixture,
        "network_or_model_calls": 0,
    }
    print(write(args.out / "staging-proof.private.json", proof))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="phase", required=True)
    lock = subs.add_parser("prepare")
    input_stage = subs.add_parser("stage")
    for action in (lock, input_stage):
        action.add_argument("--out", type=Path, required=True)
        action.add_argument("--manifest", type=Path, required=True)
    input_stage.add_argument("--plan", type=Path, required=True)
    input_stage.add_argument("--plan-sha", required=True)
    args = parser.parse_args()
    (prepare if args.phase == "prepare" else stage)(args)


if __name__ == "__main__":
    main()
