"""Score only the four frozen E347 spots after an independent RGB release gate."""

from __future__ import annotations

import argparse
import math
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image

from preprocessing.slide_statistics import file_digest
from scripts.ml.audit_e302_ilc_joint_gate import check, read, write
from scripts.ml.prepare_tcga_mask_reference_fields import resize_area_axis
from scripts.ml.run_e94_mask_inference import (
    canonical_context,
    loaded_model_pin,
    predictor,
)


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "outputs/mask-error-driven-loop-20261205"
LOCK = REPORT / "e348-lyon-m2-spot-scorer-lock.json"
LOCK_SHA = "60df01f3af32044c7399ea494125ef6e8bc92bfb2c5b8d8c25867d5ac51def12"
E347_LOCK = (
    "outputs/mask-error-driven-loop-20261205/e347-lyon-m2-nominal-scale-lock.json"
)
CONTEXT_IDS = ("interface", "tumor_control", "fibrous_control")
SPOT_CONTEXT = {
    "adjacent_tumor": "interface",
    "adjacent_fibrous": "interface",
    "tumor_control": "tumor_control",
    "fibrous_control": "fibrous_control",
}
PAIRS = {
    "adjacent": ("adjacent_tumor", "adjacent_fibrous"),
    "separated": ("tumor_control", "fibrous_control"),
}
SCALES = ("minus2", "base", "plus2")
CHANNEL = "beetle_total_epithelium"
CONTEXT_UM = 1344
CORE_HALF_UM = 217.5 / 2
GRID_SIDE = 512
GRID_PITCH = 0.5
GRID_HALF_UM = GRID_SIDE * GRID_PITCH / 2
TOL = 1e-10
HEX64 = re.compile(r"[0-9a-f]{64}")


def load_lock():
    lock = read(LOCK, LOCK_SHA)
    for path, digest in lock["pins"].items():
        check(file_digest(ROOT / path) == digest, "Pinned E348 source changed")
    return lock


def private_read(path, pin):
    check(
        path.is_file() and not path.is_symlink() and (path.stat().st_mode & 0o077) == 0,
        "Expected a protected owner-only frozen input",
    )
    return read(path, pin)


def vector(value, n):
    array = np.asarray(value, dtype=float)
    check(
        array.shape == (n,) and np.all(np.isfinite(array)), "Invalid coordinate vector"
    )
    return array


def edges(center, mpp):
    # Keep E94 operation order and E347's edge-coordinate convention.
    center_um = center * mpp
    return (center_um - CONTEXT_UM / 2) / mpp, (center_um + CONTEXT_UM / 2) / mpp


def outward(lo, hi):
    return np.r_[np.floor(lo), np.ceil(hi)].astype(int)


def validate_geometry(geometry, lock, *, experiment="E347", geometry_lock_sha256=None):
    scope_sha = (
        lock["pins"][E347_LOCK]
        if geometry_lock_sha256 is None
        else geometry_lock_sha256
    )
    check(
        geometry["experiment"] == experiment
        and geometry["lock_sha256"] == scope_sha
        and geometry["native_reads_qualified"] is True
        and geometry["native_bytes_read"] == 0
        and set(geometry["contexts"]) == set(CONTEXT_IDS)
        and set(geometry["spots"]) == set(SPOT_CONTEXT),
        "Expected exact qualified E347 pre-read scope",
    )
    hypotheses = geometry["mpp_hypotheses"]
    check(
        [v["id"] for v in hypotheses] == list(SCALES)
        and [v["multiplier"] for v in hypotheses] == [0.98, 1, 1.02]
        and [v["mpp_nominal"] for v in hypotheses] == lock["nominal_mpp"],
        "The three nominal scale hypotheses changed",
    )
    native_size = vector(geometry["source"]["native_shape_xy"], 2)
    guard = geometry["native_fit_residual_guard_px"]
    author_radius = lock["secondary_diameter_native_px"] / 2
    primary_radius = lock["primary_diameter_um"] / 2
    check(
        np.all(native_size == np.floor(native_size))
        and np.all(native_size > 0)
        and math.isfinite(guard)
        and guard >= 0,
        "Invalid E347 TIFF extent or native registration residual",
    )
    centers = {}
    for name in CONTEXT_IDS:
        field = geometry["contexts"][name]
        center = vector(field["center_tiff_edge_xy"], 2)
        maximum = vector(field["maximum_bounds_xyxy"], 4)
        check(
            np.array_equal(
                maximum, outward(*edges(center, hypotheses[0]["mpp_nominal"]))
            )
            and np.all(maximum[:2] >= 0)
            and np.all(maximum[2:] <= native_size)
            and [v["hypothesis_id"] for v in field["variants"]] == list(SCALES),
            "Frozen maximum context or its extent changed",
        )
        centers[name] = center
        for variant, hypothesis in zip(field["variants"], hypotheses, strict=True):
            mpp = hypothesis["mpp_nominal"]
            start, stop = edges(center, mpp)
            bounds = outward(start, stop)
            check(
                np.allclose(
                    variant["continuous_bounds_xyxy"],
                    np.r_[start, stop],
                    rtol=0,
                    atol=TOL,
                )
                and np.array_equal(bounds, variant["outward_bounds_xyxy"])
                and np.array_equal(bounds[2:] - bounds[:2], variant["shape_xy"])
                and mpp == variant["mpp_nominal"]
                and variant["within_tiff"] is True
                and np.all(bounds[:2] >= maximum[:2])
                and np.all(bounds[2:] <= maximum[2:]),
                "A frozen continuous nominal context differs from E347",
            )
    spots = {}
    author_qualified = True
    for name, context in SPOT_CONTEXT.items():
        field = geometry["spots"][name]
        point = vector(field["center_tiff_edge_xy"], 2)
        native_offset = point - centers[context]
        max_axis = float(max(abs(native_offset)))
        hull = field["disk_center_hull_margin_native_px"]
        check(
            field["context_id"] == context
            and math.isfinite(hull)
            and [v["hypothesis_id"] for v in field["variants"]] == list(SCALES),
            "Frozen spot roster, parent context or hull changed",
        )
        spots[name] = native_offset
        for variant, hypothesis in zip(field["variants"], hypotheses, strict=True):
            mpp = hypothesis["mpp_nominal"]
            radius = primary_radius / mpp
            native_margin = hull - radius - guard
            core_margin = CORE_HALF_UM - max_axis * mpp - primary_radius
            check(
                min(native_margin, core_margin) >= 0
                and abs(variant["radius_native_px"] - radius) <= TOL
                and abs(variant["disk_margin_with_guard_native_px"] - native_margin)
                <= TOL
                and abs(variant["core_margin_nominal_um"] - core_margin) <= TOL,
                "A nominal spot disk fails its registered hull or fixed central core",
            )
        native_margin = hull - author_radius - guard
        core_margin = (
            CORE_HALF_UM - (max_axis + author_radius) * hypotheses[-1]["mpp_nominal"]
        )
        check(
            abs(field["author_pixel_disk_margin_with_guard_native_px"] - native_margin)
            <= TOL
            and abs(field["author_pixel_disk_min_core_margin_nominal_um"] - core_margin)
            <= TOL,
            "Fixed-native disk support differs from E347",
        )
        author_qualified &= min(native_margin, core_margin) >= 0
    check(
        geometry["optional_author_px_disk_qualified"] is author_qualified
        and np.allclose(
            spots["adjacent_tumor"], -spots["adjacent_fibrous"], rtol=0, atol=TOL
        )
        and np.all(spots["tumor_control"] == 0)
        and np.all(spots["fibrous_control"] == 0),
        "The exact spot-to-context geometry changed",
    )
    return centers, spots, hypotheses, author_qualified


def quality_gate(seal, lineage, *, experiment="E348"):
    check(
        seal["schema_version"] == 1
        and seal["experiment"] == experiment
        and all(seal[key] == value for key, value in lineage.items())
        and HEX64.fullmatch(seal["independent_he_review_sha256"])
        and seal["independent_review_closed"] is True
        and seal["masked_roles"] is True
        and seal["masked_model_scores"] is True
        and seal["operator_release"] is True
        and set(seal["contexts"]) == set(CONTEXT_IDS),
        "Closed independent blinded H&E seal does not bind this exact crop scope",
    )
    decisions = seal["contexts"].values()
    keys = ("he_quality_pass", "native_registration_pass")
    check(
        all(type(row[key]) is bool for row in decisions for key in keys),
        "Expected explicit boolean pass decisions for each registered context",
    )
    return {key: sum(not row[key] for row in decisions) for key in keys}


def local_rgb(manifest_dir, record, maximum):
    name = Path(record["native_context_png"])
    path = manifest_dir / name
    check(
        name.name == str(name)
        and name.suffix == ".png"
        and not path.is_symlink()
        and path.is_file()
        and (path.stat().st_mode & 0o077) == 0
        and file_digest(path) == record["native_context_sha256"]
        and np.array_equal(record["maximum_bounds_xyxy"], maximum)
        and np.array_equal(record["rgb_dimensions_xy"], maximum[2:] - maximum[:2])
        and record["native_tile_row_registration_verified"] is True,
        "Exact private maximum native RGB bytes or bounds changed",
    )
    with Image.open(path) as image:
        check(
            image.mode == "RGB"
            and image.size == tuple((maximum[2:] - maximum[:2]).astype(int)),
            "Invalid expected RGB layout",
        )
        return np.asarray(image)


def resampled_context(rgb, maximum, center, mpp, spacing=GRID_PITCH):
    lo, hi = edges(center, mpp)
    exact = outward(lo, hi)
    x0, y0, x1, y1 = exact - np.tile(maximum[:2], 2)
    check(
        0 <= x0 < x1 <= rgb.shape[1] and 0 <= y0 < y1 <= rgb.shape[0],
        "An exact nominal context is outside its maximum source crop",
    )
    side = int(CONTEXT_UM / spacing)
    edges_x, edges_y = np.linspace(lo - exact[:2], hi - exact[:2], side + 1).T
    original = rgb[y0:y1, x0:x1]
    grid = resize_area_axis(
        resize_area_axis(original, edges_x, axis=1), edges_y, axis=0
    )
    return np.clip(np.rint(grid), 0, 255).astype(np.uint8)


def disk_weights(center, radius):
    """Integrate the analytic disk CDF over every touched posterior pixel."""
    check(
        radius > 0
        and np.all(center - radius >= 0)
        and np.all(center + radius <= 2 * GRID_HALF_UM),
        "A fixed analysis disk exceeds its exact posterior support",
    )
    x0, y0 = np.floor((center - radius) / GRID_PITCH).astype(int)
    x1, y1 = np.ceil((center + radius) / GRID_PITCH).astype(int)
    x = np.arange(x0, x1 + 1) * GRID_PITCH - center[0]
    y = np.arange(y0, y1 + 1) * GRID_PITCH - center[1]
    a = np.minimum(np.abs(x)[None, :], radius)
    b = np.minimum(np.abs(y)[:, None], radius)
    limit = np.minimum(a, np.sqrt(np.maximum(0, radius**2 - b**2)))

    def primitive(t):
        return (
            t * np.sqrt(np.maximum(0, radius**2 - t**2))
            + radius**2 * np.arcsin(t / radius)
        ) / 2

    quadrant = b * limit + primitive(a) - primitive(limit)
    signed = np.sign(y)[:, None] * np.sign(x)[None, :] * quadrant
    weights = np.diff(np.diff(signed, axis=1), axis=0)
    check(
        np.min(weights) >= -TOL and np.max(weights) <= GRID_PITCH**2 + TOL,
        "Analytic overlap is outside one posterior pixel's area",
    )
    weights = np.clip(weights, 0, GRID_PITCH**2)
    check(
        abs(weights.sum() - math.pi * radius**2) <= 1e-8,
        "Posterior disk area failed its independent analytic total check",
    )
    return (slice(y0, y1), slice(x0, x1)), weights


def disk_mean(raw, center, radius):
    region, weights = disk_weights(center, radius)
    values = raw[region].astype(float)
    reference = values[0, 0]
    return float(reference + np.sum((values - reference) * weights) / weights.sum())


def compared(means):
    return {
        "spot_means": means,
        "tumor_minus_fibrous": {
            pair: means[t] - means[f] for pair, (t, f) in PAIRS.items()
        },
    }


def summarize(per_scale, rule):
    overall = {}
    for pair in PAIRS:
        effects = {k: per_scale[k][rule]["tumor_minus_fibrous"][pair] for k in SCALES}
        overall[pair] = {
            "min": min(effects.values()),
            "max": max(effects.values()),
            "direction": {
                k: "positive" if v > 0 else "negative" if v < 0 else "tie"
                for k, v in effects.items()
            },
        }
    return overall


def score(args, lock):
    return score_frozen(
        args,
        lock,
        experiment="E348",
        geometry_experiment="E347",
        protocol_sha256=LOCK_SHA,
        geometry_lock_sha256=lock["pins"][E347_LOCK],
        exact_geometry_sha256=lock["e347_exact_geometry_sha256"],
        exact_crop_manifest_sha256=lock["e347_exact_crop_manifest_sha256"],
    )


def score_frozen(
    args,
    lock,
    *,
    experiment,
    geometry_experiment,
    protocol_sha256,
    geometry_lock_sha256,
    exact_geometry_sha256,
    exact_crop_manifest_sha256,
):
    """Score a capture with caller-verified fixed scope and a blinded release."""
    lineage = {
        "geometry_sha256": args.geometry_sha256,
        "crop_manifest_sha256": args.crop_manifest_sha256,
    }
    failures = quality_gate(
        private_read(args.quality_seal, args.quality_seal_sha256),
        lineage,
        experiment=experiment,
    )
    result = {"experiment": experiment, "protocol_sha256": protocol_sha256, **lineage}
    if any(failures.values()):
        return {
            **result,
            "status": "abstained_before_rgb_or_model_access",
            "failed_gate_counts": failures,
        }

    check(
        args.geometry_sha256 == exact_geometry_sha256
        and args.crop_manifest_sha256 == exact_crop_manifest_sha256,
        "Scope other than the exact frozen geometry and crop manifest",
    )
    geometry = private_read(args.geometry, args.geometry_sha256)
    centers, spots, hypotheses, author_qualified = validate_geometry(
        geometry,
        lock,
        experiment=geometry_experiment,
        geometry_lock_sha256=geometry_lock_sha256,
    )
    crops = private_read(args.crop_manifest, args.crop_manifest_sha256)
    check(
        crops["experiment"] == geometry_experiment
        and crops["geometry_sha256"] == args.geometry_sha256
        and HEX64.fullmatch(crops["transport_receipt_sha256"])
        and set(crops["contexts"]) == set(CONTEXT_IDS)
        and len({row["native_context_png"] for row in crops["contexts"].values()})
        == len(CONTEXT_IDS),
        "RGB assembly manifest has a different scope or duplicate contexts",
    )
    pin = loaded_model_pin("beetle")
    check(pin == lock["model"], "Fixed E106 exact model identity changed")
    model = predictor(
        SimpleNamespace(arm="beetle", assets=args.assets, threads=args.threads)
    )
    means = {k: {} for k in SCALES}
    author_means = {k: {} for k in SCALES}
    for name in CONTEXT_IDS:
        maximum = np.asarray(
            geometry["contexts"][name]["maximum_bounds_xyxy"], dtype=int
        )
        rgb = local_rgb(args.crop_manifest.parent, crops["contexts"][name], maximum)
        crop_spots = [spot for spot, context in SPOT_CONTEXT.items() if context == name]
        for hypothesis in hypotheses:
            ident, mpp = hypothesis["id"], hypothesis["mpp_nominal"]
            context_rgb = resampled_context(rgb, maximum, centers[name], mpp)
            raw = model(context_rgb)[CHANNEL]
            check(
                raw.shape == (GRID_SIDE, GRID_SIDE)
                and raw.dtype == np.float32
                and np.all(np.isfinite(raw) & (raw >= 0) & (raw <= 1)),
                "Frozen BEETLE posterior geometry or numeric values changed",
            )
            for spot in crop_spots:
                center = GRID_HALF_UM + mpp * spots[spot]
                means[ident][spot] = disk_mean(
                    raw, center, lock["primary_diameter_um"] / 2
                )
                if author_qualified:
                    author_means[ident][spot] = disk_mean(
                        raw, center, mpp * lock["secondary_diameter_native_px"] / 2
                    )
    per_scale = {}
    for hypothesis in hypotheses:
        ident = hypothesis["id"]
        per_scale[ident] = {
            "mpp_nominal": hypothesis["mpp_nominal"],
            "nominal_55um": compared(means[ident]),
        }
        if author_qualified:
            per_scale[ident]["author_native_px_disk"] = compared(author_means[ident])
    summary = {"nominal_55um": summarize(per_scale, "nominal_55um")}
    if author_qualified:
        summary["author_native_px_disk"] = summarize(per_scale, "author_native_px_disk")
    return {
        **result,
        "status": "scored_fixed_nominal_spots",
        "scales_are_nominal_scanner_mpp_unverified": True,
        "independent_blinded_gate_sha256": args.quality_seal_sha256,
        "model_pin": pin,
        "contexts": len(CONTEXT_IDS),
        "spot_count": len(SPOT_CONTEXT),
        "posterior_context_scale_calls": len(CONTEXT_IDS) * len(SCALES),
        "author_native_px_disk_eligible": author_qualified,
        "per_scale": per_scale,
        "contrast_ranges_and_directions": summary,
    }


def synthetic_checks(lock):
    # A disk to the left of the grid-aligned x=128 edge has a known circle cap.
    center = np.array([127.37, 136.20])
    radius = lock["primary_diameter_um"] / 2
    left = np.zeros((GRID_SIDE, GRID_SIDE), np.float32)
    left[:, : GRID_SIDE // 2] = 1
    d = (GRID_HALF_UM - center[0]) / radius
    expected = 0.5 + (math.asin(d) + d * math.sqrt(1 - d**2)) / math.pi
    overlap_error = abs(disk_mean(left, center, radius) - expected)
    check(
        overlap_error <= 1e-13,
        "Subpixel disk integration differs from independent analytic cap",
    )
    constant = np.full(left.shape, 0.625, np.float32)
    for mpp in lock["nominal_mpp"]:
        fixed_native_radius = mpp * lock["secondary_diameter_native_px"] / 2
        check(
            disk_mean(constant, center, fixed_native_radius) == 0.625,
            "Constant posterior is not invariant",
        )
    exact_tie = compared(dict.fromkeys(SPOT_CONTEXT, 0.625))
    check(
        all(
            summary["direction"] == dict.fromkeys(SCALES, "tie")
            for summary in summarize(
                {scale: {"test": exact_tie} for scale in SCALES}, "test"
            ).values()
        ),
        "Exactly equal means fail the fixed tie rule",
    )
    shifted = np.array([20.05, 24.26])
    spacing = 168
    rgb = np.arange(60 * 65 * 3, dtype=np.uint8).reshape((60, 65, 3))
    maximum = outward(*edges(shifted, 36))
    with TemporaryDirectory() as directory:
        scratch = Path(directory)
        for mpp in (36, 39, 44):
            exact = outward(*edges(shifted, mpp))
            x0, y0, x1, y1 = exact
            outer_x0, outer_y0, outer_x1, outer_y1 = maximum
            path = scratch / "synthetic.png"
            Image.fromarray(rgb[y0:y1, x0:x1]).save(path)
            legacy, center_um = canonical_context(
                scratch,
                {
                    "native_mpp_xy": [mpp, mpp],
                    "native_size_xy": [rgb.shape[1], rgb.shape[0]],
                    "center_native_xy": shifted.tolist(),
                    "native_context_bounds_xyxy": exact.tolist(),
                    "native_context_png": path.name,
                    "native_context_sha256": file_digest(path),
                },
                spacing,
            )
            current = resampled_context(
                rgb[outer_y0:outer_y1, outer_x0:outer_x1],
                maximum,
                shifted,
                mpp,
                spacing,
            )
            check(
                np.array_equal(legacy, current)
                and np.array_equal(center_um, shifted * mpp),
                "Exact E94 RGB grid differs",
            )
        missing = scratch / "must-not-open"
        lineage = {
            "geometry_sha256": lock["e347_exact_geometry_sha256"],
            "crop_manifest_sha256": "0" * 64,
        }
        seal = {
            "schema_version": 1,
            "experiment": "E348",
            **lineage,
            "independent_he_review_sha256": "1" * 64,
            "independent_review_closed": True,
            "masked_roles": True,
            "masked_model_scores": True,
            "operator_release": True,
            "contexts": {
                k: {"he_quality_pass": True, "native_registration_pass": True}
                for k in CONTEXT_IDS
            },
        }
        seal["contexts"]["interface"]["he_quality_pass"] = False
        seal_path = scratch / "sealed.json"
        write(seal_path, seal)
        abstained = score(
            SimpleNamespace(
                **lineage,
                quality_seal=seal_path,
                quality_seal_sha256=file_digest(seal_path),
                geometry=missing,
                crop_manifest=missing,
                assets=missing,
                threads=1,
            ),
            lock,
        )
        check(
            abstained["status"] == "abstained_before_rgb_or_model_access",
            "Declined H&E did not abstain",
        )
    return {
        "experiment": "E348",
        "protocol_sha256": LOCK_SHA,
        "status": "preflight_only",
        "exact_pinned_E94_resampling_matches_synthetic": True,
        "independent_analytic_circle_cap_mean_abs_error": overlap_error,
        "fixed_native_disk_and_exact_ties_checked": True,
        "failed_h_and_e_gate_prevents_any_rgb_or_model_asset_access": True,
        "source_rgb_opened": False,
        "model_assets_opened": False,
        "network_requests": 0,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    preflight = commands.add_parser("preflight")
    preflight.add_argument("--output", type=Path, required=True)
    live = commands.add_parser("score")
    for name in ("geometry", "crop-manifest", "quality-seal"):
        live.add_argument(f"--{name}", type=Path, required=True)
        live.add_argument(f"--{name}-sha256", required=True)
    live.add_argument("--assets", type=Path, required=True)
    live.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    live.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lock = load_lock()
    result = synthetic_checks(lock) if args.stage == "preflight" else score(args, lock)
    write(args.output, result)


if __name__ == "__main__":
    main()
