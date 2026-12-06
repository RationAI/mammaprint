"""Score the exact BIFOCAL first field offline, within each scanner's own grid."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import tifffile
from scipy import ndimage

from scripts.ml.run_e115_public_focus_stress import luma


RELEASE = "d952cfbf93792fa18508bd047014df5dafd892c6"
FIELD = "CMT-HE-01_f1"
E122_SHA = "b9fe36e24d74d51156fe7d88b83afabf0e38205e8e377a40b382423b2cc47a5c"
E124_SHA = "2a533d17b7e952c6de48e6346508bb939026a5d6db95c911e67b04b6ef326f9d"
E125_SHA = "b68413b590415956ae8252fa75b945d4abfa45f04648f3014b4401249d7031b9"
Z_OFFSETS = tuple((index - 10) * 0.5 for index in range(21))
Z0 = 10
PRIMARY = {-2.0, -1.0, 0.0, 1.0, 2.0}
UNIT_TO_UM = {"µm": 1.0, "μm": 1.0, "nm": 1e-3, "mm": 1e3, "m": 1e6}
BLUR_UM = (0.5, 1.0)
MAX_DRIFT_UM = 5.0
Z_TOLERANCE_UM = 1e-6


@dataclass(frozen=True)
class Scanner:
    shape_xy: tuple[int, int]
    mpp_xy: tuple[float, float]
    roi_px: int
    bytes: int
    sha256: str
    metadata_focus_anchor_um: float


SCANNERS = {
    "hamamatsu_s60": Scanner(
        (1344, 1344),
        (0.2298, 0.2298),
        640,
        75_745_672,
        "cd656061e98bbc213bd9314b6854dab74bf0bff717b5baf45454480b4b797b12",
        -1.0,
    ),
    "olympus_vs200": Scanner(
        (2240, 2240),
        (0.1369, 0.1369),
        1074,
        110_241_592,
        "3f977c29ef4841c87a6483061abb5693678d77be425091d18791375b1fce89a9",
        -1.5,
    ),
}


def sha256(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def verify_asset(path, spec):
    if (
        not path.is_file()
        or path.stat().st_size != spec.bytes
        or sha256(path) != spec.sha256
    ):
        raise ValueError(
            "Only the exact checksum- and size-pinned local BIFOCAL assets may be opened"
        )


def length_um(value, unit):
    if unit not in UNIT_TO_UM:
        raise ValueError("OME lengths must use a supported physical unit")
    result = float(value) * UNIT_TO_UM[unit]
    if not math.isfinite(result):
        raise ValueError("OME calibration is not finite")
    return result


def read_ome(tif, spec):
    """Use metadata only and reject anything except a simple, ordered stack."""
    if not tif.is_ome or not tif.ome_metadata:
        raise ValueError("The source must expose embedded OME metadata")
    root = ElementTree.fromstring(tif.ome_metadata)
    images = root.findall("./{*}Image")
    if len(images) != 1:
        raise ValueError("Expected one OME image per pinned field")
    pixels = images[0].find("./{*}Pixels")
    if pixels is None or pixels.findall("./{*}TiffData/{*}UUID"):
        raise ValueError("Only a self-contained OME pixel layout is supported")
    expected_sizes = (*spec.shape_xy, len(Z_OFFSETS), 3, 1)
    if (
        tuple(int(pixels.get(f"Size{axis}", "0")) for axis in "XYZCT") != expected_sizes
        or pixels.get("Type") != "uint8"
    ):
        raise ValueError("OME size, channel, time or uint8 stack identity differs")
    mpp = tuple(
        length_um(
            pixels.get(f"PhysicalSize{a}", "nan"),
            pixels.get(f"PhysicalSize{a}Unit", "µm"),
        )
        for a in "XYZ"
    )
    # The published XY pitches have four decimal places; measurements use the full XML values.
    if tuple(round(value, 4) for value in mpp[:2]) != spec.mpp_xy or not math.isclose(
        mpp[2], 0.5, abs_tol=Z_TOLERANCE_UM, rel_tol=0
    ):
        raise ValueError(
            "OME x/y pitch or 0.5 um z spacing differs from the frozen source calibration"
        )

    plane_rows = pixels.findall("./{*}Plane")
    positions = [p for p in plane_rows if p.get("PositionZ") is not None]
    if positions:
        by_z = {int(p.get("TheZ", "-1")): p for p in positions}
        if (
            len(plane_rows) != len(Z_OFFSETS)
            or len(positions) != len(Z_OFFSETS)
            or set(by_z) != set(range(len(Z_OFFSETS)))
            or any(p.get("TheC") != "0" or p.get("TheT") != "0" for p in positions)
        ):
            raise ValueError(
                "Embedded axial positions do not enumerate one RGB plane per z index"
            )
        axial = np.array(
            [
                length_um(by_z[i].get("PositionZ"), by_z[i].get("PositionZUnit"))
                for i in range(len(Z_OFFSETS))
            ]
        )
        if not np.allclose(axial - axial[Z0], Z_OFFSETS, rtol=0, atol=Z_TOLERANCE_UM):
            raise ValueError(
                "Embedded axial positions disagree with the published relative z order"
            )
    series = tif.series
    expected_shape = (len(Z_OFFSETS), *spec.shape_xy[::-1], 3)
    if (
        len(series) != 1
        or series[0].axes != "ZYXS"
        or series[0].shape != expected_shape
        or series[0].dtype != np.dtype("uint8")
        or len(series[0].levels) != 1
        or len(tif.pages) != len(Z_OFFSETS)
        or [page.index if page is not None else -1 for page in series[0].pages]
        != list(range(len(Z_OFFSETS)))
    ):
        raise ValueError(
            "Expected ZYXS and one sequential, non-pyramidal IFD per axial plane"
        )
    for page in tif.pages:
        # Tifffile may cache series members as lightweight frames after resolving OME axes.
        if isinstance(page, tifffile.TiffFrame):
            page = page.aspage()
        orientation = page.tags.get("Orientation")
        if (
            page.axes != "YXS"
            or page.shape != expected_shape[1:]
            or page.dtype != np.dtype("uint8")
            or page.samplesperpixel != 3
            or page.photometric != 2
            or page.planarconfig != 1
            or page.compression not in (8, 32946)
            or page.subifds
            or (orientation is not None and orientation.value != 1)
        ):
            raise ValueError(
                "Only top-left, contiguous RGB deflate pages are supported"
            )
    return mpp, bool(positions)


def fixed_geometry(path, spec):
    verify_asset(path, spec)
    with tifffile.TiffFile(path, _multifile=False, _useframes=False) as tif:
        mpp, position_verified = read_ome(tif, spec)
    x, y = ((size - spec.roi_px) // 2 for size in spec.shape_xy)
    stop = (x + spec.roi_px, y + spec.roi_px)
    halo = tuple(math.ceil(max(BLUR_UM) * 4 / value) for value in mpp[:2])
    if spec.roi_px < 8 or any(
        a < pad or b + pad > n
        for a, b, pad, n in zip((x, y), stop, halo, spec.shape_xy, strict=True)
    ):
        raise ValueError(
            "The predeclared center or Gaussian halo is outside the native plane"
        )
    return {
        "source_size_bytes": spec.bytes,
        "source_sha256": spec.sha256,
        "axes": "ZYXS",
        "size_xy_px": list(spec.shape_xy),
        "dtype": "uint8",
        "mpp_xy": list(mpp[:2]),
        "z_step_um": mpp[2],
        "z_offsets_um": list(Z_OFFSETS),
        "z_offsets_reference": "OME_positions_confirmed"
        if position_verified
        else "published_order_and_verified_OME_spacing",
        "z0_plane_index": Z0,
        "metadata_focus_proxy_anchor_um": spec.metadata_focus_anchor_um,
        "native_roi_xyxy_px": [x, y, *stop],
        "roi_width_height_um": [spec.roi_px * p for p in mpp[:2]],
        "gaussian_halo_xy_px": list(halo),
    }


def geometry_lock(assets, scanners):
    return {
        "experiment": "E126",
        "schema_version": 1,
        "field": FIELD,
        "release_commit": RELEASE,
        "source_plan_e122_sha256": E122_SHA,
        "metadata_focus_proxy_e124_sha256": E124_SHA,
        "source_byte_scope_e125_sha256": E125_SHA,
        "comparison_scope": "within_scanner_only_shared_tissue_unverified",
        "roi_rule": "fixed geometry centered on the native field at published z=0; reused pixel edges for every plane and digital control",
        "fixed_tissue_rule": "from z=0 only, min RGB <220 and range >=12; exclude the outside pixel from normalized Sobel",
        "scanners": {
            name: fixed_geometry(assets[name], spec) for name, spec in scanners.items()
        },
    }


def read_roi(tif, plane, spec, bounds):
    x0, y0, x1, y1 = bounds
    data = tif.pages[plane].asarray(maxworkers=1)
    if data.shape != (*spec.shape_xy[::-1], 3) or data.dtype != np.uint8:
        raise ValueError("Decoded plane does not match the preflight native RGB layout")
    return data[y0:y1, x0:x1].copy()


def metrics(rgb, mpp, support, columns, line_rows):
    intensity = luma(rgb)
    dx = ndimage.sobel(intensity, axis=1)[1:-1, 1:-1] / (8 * mpp[0])
    dy = ndimage.sobel(intensity, axis=0)[1:-1, 1:-1] / (8 * mpp[1])
    core = support[1:-1, 1:-1]
    energy = float(np.mean((dx * dx + dy * dy)[core])) if core.any() else None
    first, second = columns
    selected = intensity[line_rows]
    boundary = (
        float(np.abs(selected[:, first] - selected[:, first - 1]).mean() * 255)
        if selected.size
        else None
    )
    parallel = (
        float(np.abs(selected[:, second] - selected[:, second - 1]).mean() * 255)
        if selected.size
        else None
    )
    return {
        "sobel_energy_per_um2": energy,
        "fixed_line_absolute_luma_step_dn": boundary,
        "parallel_line_absolute_luma_step_dn": parallel,
        "fixed_minus_parallel_line_dn": boundary - parallel
        if boundary is not None
        else None,
    }


def drift_spectrum(image, window):
    gray = luma(image)
    return np.fft.rfft2((gray - gray.mean()) * window)


def drift_diagnostic(reference, moving, shape, mpp):
    if not np.any(reference) or not np.any(moving):
        return None
    cross = moving * reference.conj()
    amp = np.abs(cross)
    peak_amplitude = amp.max()
    if peak_amplitude == 0:
        return None
    cross = np.divide(
        cross, amp, out=np.zeros_like(cross), where=amp > peak_amplitude * 1e-12
    )
    correlation = np.fft.irfft2(cross, s=shape, axes=(0, 1)).real
    bounds = [
        min((n - 1) // 2, math.ceil(MAX_DRIFT_UM / spacing))
        for n, spacing in zip(shape, mpp[::-1], strict=True)
    ]
    ys, xs = (np.arange(-n, n + 1) for n in bounds)
    local = correlation[np.ix_(ys, xs)]
    iy, ix = np.unravel_index(np.argmax(local), local.shape)
    x, y = int(xs[ix]), int(ys[iy])
    return {
        "integer_shift_xy_px": [x, y],
        "integer_shift_xy_um": [x * mpp[0], y * mpp[1]],
        "normalized_phase_peak": float(local[iy, ix]),
        "peak_at_search_limit": abs(x) == bounds[1] or abs(y) == bounds[0],
    }


def score_scanner(path, spec, fixed):
    x0, y0, x1, y1 = fixed["native_roi_xyxy_px"]
    hx, hy = fixed["gaussian_halo_xy_px"]
    mpp = fixed["mpp_xy"]
    height, width = y1 - y0, x1 - x0
    inner = (slice(hy, hy + height), slice(hx, hx + width))
    with tifffile.TiffFile(path, _multifile=False, _useframes=False) as tif:
        context = read_roi(tif, Z0, spec, (x0 - hx, y0 - hy, x1 + hx, y1 + hy))
        original = context[inner]
        support = (original.min(axis=-1) < 220) & (np.ptp(original, axis=-1) >= 12)
        columns = width // 2, width // 2 + width // 4
        first, second = columns
        line_rows = support[:, [first - 1, first, second - 1, second]].all(axis=1)
        window = np.outer(np.hanning(height), np.hanning(width))
        spectrum = drift_spectrum(original, window)
        baseline = metrics(original, mpp, support, columns, line_rows)[
            "sobel_energy_per_um2"
        ]

        def measure(image):
            result = metrics(image, mpp, support, columns, line_rows)
            value = result["sobel_energy_per_um2"]
            result["sobel_relative_to_z0"] = (
                value / baseline if value is not None and baseline else None
            )
            return result

        rows = []
        for i, z in enumerate(Z_OFFSETS):
            today = (
                original
                if i == Z0
                else read_roi(tif, i, spec, fixed["native_roi_xyxy_px"])
            )
            anchor_offset = z - fixed["metadata_focus_proxy_anchor_um"]
            rows.append(
                {
                    "plane_index": i,
                    "z_relative_um": z,
                    "primary_plane": z in PRIMARY,
                    "secondary_metadata_anchor_offset_um": anchor_offset
                    if abs(anchor_offset) <= 1
                    else None,
                    **measure(today),
                    "lateral_drift_diagnostic": drift_diagnostic(
                        spectrum, drift_spectrum(today, window), (height, width), mpp
                    ),
                }
            )
        native = context.astype(np.float64)
        blurred = [
            ndimage.gaussian_filter(
                native, (sigma / mpp[1], sigma / mpp[0], 0), mode="reflect", truncate=4
            )[inner]
            for sigma in BLUR_UM
        ]
        step = np.full((1, width, 1), -8.0)
        step[:, first:] = 8.0
        controls = {
            "native_z0": measure(original),
            **{
                f"gaussian_sigma_{sigma:.1f}_um": measure(image)
                for sigma, image in zip(BLUR_UM, blurred, strict=True)
            },
            "digital_brightness_step": measure(np.clip(original + step, 0, 255)),
            "gaussian_sigma_1.0_um_and_step": measure(
                np.clip(blurred[-1] + step, 0, 255)
            ),
        }
    return {
        "native_roi_xyxy_px": fixed["native_roi_xyxy_px"],
        "z0_tissue_support_sha256": hashlib.sha256(support.tobytes()).hexdigest(),
        "z0_sobel_support_pixels": int(support[1:-1, 1:-1].sum()),
        "z0_parallel_line_support_rows": int(line_rows.sum()),
        "line_local_x_px": list(columns),
        "optical_planes": rows,
        "digital_controls_on_z0": controls,
    }


def score(assets, scanners, locked):
    if geometry_lock(assets, scanners) != locked:
        raise ValueError(
            "The operator-recorded geometry does not match the original z=0 lock"
        )
    return {
        name: score_scanner(assets[name], spec, locked["scanners"][name])
        for name, spec in scanners.items()
    }


def write_json(path, value):
    with path.open("x") as output:
        json.dump(value, output, sort_keys=True, indent=2, allow_nan=False)
        output.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in ("lock", "score"):
        stage = stages.add_parser(name)
        for option in ("hamamatsu", "olympus", "output"):
            stage.add_argument(f"--{option}", type=Path, required=True)
        if name == "score":
            stage.add_argument("--geometry", type=Path, required=True)
            stage.add_argument("--geometry-sha256", required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Require a fresh output file")
    assets = dict(zip(SCANNERS, (args.hamamatsu, args.olympus), strict=True))
    if args.stage == "lock":
        write_json(args.output, geometry_lock(assets, SCANNERS))
        print(sha256(args.output))
    else:
        raw = args.geometry.read_bytes()
        if hashlib.sha256(raw).hexdigest() != args.geometry_sha256:
            raise ValueError("Geometry lock SHA-256 changed")
        locked = json.loads(raw)
        write_json(
            args.output,
            {
                "experiment": "E126",
                "schema_version": 1,
                "geometry_lock_sha256": args.geometry_sha256,
                "comparison_scope": locked["comparison_scope"],
                "cross_scanner_registration_verified": False,
                "profiles": score(assets, SCANNERS, locked),
            },
        )


if __name__ == "__main__":
    main()
