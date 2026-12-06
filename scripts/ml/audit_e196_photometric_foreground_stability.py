"""Audit fixed encoded optical-density stress on the two exact E192 RGB grids."""

import argparse
import io
import json
import os
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from hashlib import sha256
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from scripts.ml.audit_e192_atlas_double_pass import (
    ANNOTATION,
    DONORS,
    XY,
    author_bins,
    decode_author_seam,
    paired_states,
    sealed,
    ten_micrometre_grid,
    verify_morphology_boundary,
)
from scripts.ml.audit_e195_rationai_tissue_atlas_bridge import (
    indices,
    permit_installed_function,
    stages,
)


LOCK_SHA = "f21772eb2cdf3a566a9eaae6b96766c2becb5caaed981333c36b585386137d81"
IDENTITY = "identity_1_00"
METHODS = ("double_pass", "rationai_tissue", "opencv_saturation_otsu")


def make_lookup(exponent):
    values = np.arange(256, dtype=np.float64)
    actual = np.rint(256.0 * ((values + 1.0) / 256.0) ** float(exponent) - 1.0)
    actual = np.clip(actual, 0, 255).astype(np.uint8)
    with localcontext() as context:
        context.prec = 70
        s, unit = Decimal(exponent), Decimal(256)
        verified = [
            min(
                255,
                max(
                    0,
                    int(
                        (unit * (Decimal(i + 1) / unit) ** s - 1).to_integral_value(
                            rounding=ROUND_HALF_EVEN
                        )
                    ),
                ),
            )
            for i in range(256)
        ]
    if (
        actual.tolist() != verified
        or np.any(np.diff(actual.astype(np.int16)) < 0)
        or actual[-1] != 255
        or (s == 1 and not np.array_equal(actual, values))
        or (s < 1 and (np.any(actual < values) or not np.any(actual > values)))
        or (s > 1 and (np.any(actual > values) or not np.any(actual < values)))
    ):
        raise ValueError("The exact fixed encoded OD transform disagrees")
    return actual


def overlap(before, after):
    neither, gained, lost, both = paired_states(before, after)
    union = int(np.count_nonzero(before | after))
    changed = np.count_nonzero(before ^ after)
    if (
        union != gained + lost + both
        or changed != gained + lost
        or len(before) != union + neither
    ):
        raise ValueError("Independent mask-change arithmetic differs")
    complement = neither + gained + lost
    return {
        "total": len(before),
        "identity_retained": both + lost,
        "retained": both + gained,
        "both_retained": both,
        "newly_retained": gained,
        "newly_omitted": lost,
        "neither_retained": neither,
        "retained_fraction": (both + gained) / len(before) if len(before) else None,
        "changed_fraction": (gained + lost) / len(before) if len(before) else None,
        "selected_jaccard": both / union if union else None,
        "unselected_jaccard": neither / complement if complement else None,
    }


def predict(rgb, detector, seed, tissue_mask):
    cv2.setRNGSeed(seed)
    dp = detector().detect_tissue(rgb)
    if (
        dp.shape != rgb.shape[:2]
        or dp.dtype != np.uint8
        or not np.isin(dp, [0, 255]).all()
    ):
        raise ValueError("The authored Double-Pass mask differs")
    clean, diagnostic = stages(rgb, 10.0, 1, tissue_mask)
    data = {
        "double_pass": dp > 0,
        "rationai_tissue": clean["rationai_final"],
        "opencv_saturation_otsu": clean["opencv_otsu"],
    }
    receipt = {
        "rgb_sha256": diagnostic["grid_sha256"],
        "binary_mask_sha256": {
            "double_pass": sha256(dp.tobytes()).hexdigest(),
            "rationai_tissue": diagnostic["binary_stage_mask_sha256"]["rationai_final"],
            "opencv_saturation_otsu": diagnostic["binary_stage_mask_sha256"][
                "opencv_otsu"
            ],
        },
        "native_adaptive_saturation_thresholds": {
            "rationai_tissue": diagnostic["pinned_rationai_strict_threshold"],
            "opencv_saturation_otsu": diagnostic["opencv_plain_threshold"],
        },
    }
    return data, receipt


def verify_identity(receipt, masks, old192, old195, rows, x, y):
    if (
        receipt["rgb_sha256"] != old192["input_sha256"]
        or receipt["rgb_sha256"] != old195["grid_sha256"]
        or receipt["binary_mask_sha256"]
        != {
            "double_pass": old192["double_pass_mask_sha256"],
            "rationai_tissue": old195["binary_stage_mask_sha256"]["rationai_final"],
            "opencv_saturation_otsu": old192["saturation_otsu_mask_sha256"],
        }
    ):
        raise ValueError("The exact E192/E195 unshifted RGB or binary masks changed")
    for role, selection in rows.items():
        prior = old192["class_tissue_retention"][role]
        bridge = old195["common_positive_centers"][role]
        counts = {
            name: int(np.count_nonzero(mask[y[selection], x[selection]]))
            for name, mask in masks.items()
        }
        if (
            prior["evaluated"] != bridge["evaluated"]
            or np.count_nonzero(selection) != prior["evaluated"]
            or counts
            != {
                "double_pass": prior["double_pass_retained"],
                "rationai_tissue": bridge["retained_by_stage"]["rationai_final"],
                "opencv_saturation_otsu": prior["saturation_otsu_retained"],
            }
        ):
            raise ValueError(
                "E192/E195 unshifted tissue denominators or counts changed"
            )


def score(masks, original, rows, x, y):
    scores = {}
    for method in METHODS:
        a, b = original[method], masks[method]
        identity, shifted = a[y, x], b[y, x]
        scores[method] = {
            "full_delivered_grid": overlap(a.ravel(), b.ravel()),
            "named_tissue_reference": {
                role: overlap(identity[keep], shifted[keep])
                for role, keep in rows.items()
            },
        }
    return scores


def analyze_donor(
    donor, g, route, bins, methods, lookups, detector, tissue_mask, old192, old195
):
    item = next(item for item in route["display_routing"] if item["donor"] == donor)
    spec = item["display"]
    raw = sealed(Path(item["directory"]) / spec["image"], spec["png_sha256"])
    with Image.open(io.BytesIO(raw)) as img:
        if img.mode != "RGB" or img.format != "PNG" or list(img.size) != g["hires_xy"]:
            raise ValueError("The exact atlas author display changed")
        rgb = np.asarray(img)
    if sha256(rgb.tobytes()).hexdigest() != spec["decoded_rgb_sha256"]:
        raise ValueError("The original delivered RGB digest changed")
    grid, mpp, _, error = ten_micrometre_grid(rgb, g, methods["shape_xy"][donor])
    centers = (bins[XY].to_numpy(dtype=np.float64) + 0.5) * mpp
    if not np.isfinite(centers).all():
        raise ValueError("Author coordinates are nonfinite")
    xy, valid = indices(centers, np.asarray([10.0, 10.0]), grid.shape[:2])
    if not valid.all():
        raise ValueError(
            "Previously verified positive centers left the exact E192 support"
        )
    x, y = xy.T
    rows = {name: bins[ANNOTATION].eq(name).to_numpy() for name in methods["classes"]}
    rows["all_named"] = bins[ANNOTATION].notna().to_numpy()
    original_rgb = lookups[IDENTITY][grid]
    if not np.array_equal(original_rgb, grid):
        raise ValueError("Unshifted RGB differs after discrete mapping")
    original, receipt = predict(
        original_rgb, detector, methods["cv2_seed"], tissue_mask
    )
    verify_identity(receipt, original, old192, old195, rows, x, y)
    result = {
        "shape_xy": list(grid.shape[:2][::-1]),
        "source_area_probe_max_error": error,
        "common_positive_centers": len(bins),
        "positive_centers_without_expert_class": int(
            np.count_nonzero(~rows["all_named"])
        ),
        "identity_prior_mask_and_named_counts_reproduced": True,
        "stress": {},
    }
    for key, lookup in lookups.items():
        transformed = lookup[grid]
        if key == IDENTITY:
            masks, meta = original, receipt
        else:
            masks, meta = predict(
                transformed, detector, methods["cv2_seed"], tissue_mask
            )
        delta = transformed.astype(np.int16) - grid
        result["stress"][key] = {
            **meta,
            "changed_rgb_code_fraction": int(np.count_nonzero(delta)) / delta.size,
            "absolute_max_rgb_code_change": int(np.max(np.abs(delta))),
            "mean_signed_rgb_code_change": float(delta.mean()),
            "methods": score(masks, original, rows, x, y),
        }
    return result


def run(args):
    lock = json.loads(sealed(args.lock, LOCK_SHA))
    pins = lock["inputs"]
    l192 = json.loads(sealed(args.e192_lock, pins["e192_lock_sha256"]))
    sealed(args.e192_readout, pins["e192_readout_sha256"])
    a192 = json.loads(sealed(args.e192_aggregate, pins["e192_aggregate_sha256"]))
    l195 = json.loads(sealed(args.e195_lock, pins["e195_lock_sha256"]))
    a195 = json.loads(sealed(args.e195_aggregate, pins["e195_aggregate_sha256"]))
    old = l192["source_sha256"]
    source_meta = json.loads(
        sealed(args.e77 / "hd-metadata-receipt.json", old["e77_metadata"])
    )
    e77 = json.loads(
        sealed(args.e77 / "hd-join-preflight" / "viability.json", old["e77_viability"])
    )["donors"]
    geometry = json.loads(
        sealed(args.e175 / "cache_geometry.private.json", old["e175_geometry"])
    )
    routing = json.loads(
        sealed(args.e175 / "reader-routing.private.json", old["e175_routing"])
    )
    verify_morphology_boundary()
    authored = decode_author_seam(
        sealed(
            args.source / "combined_detector_algorithm.py", old["double_pass_source"]
        )
    )
    tissue_mask = permit_installed_function(l195["inputs"])
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    lookups = {
        key: make_lookup(value) for key, value in lock["method"]["exponents"].items()
    }
    output = {
        "experiment": "E196",
        "lock_sha256": LOCK_SHA,
        "lookup_table_sha256": {
            name: sha256(x.tobytes()).hexdigest() for name, x in lookups.items()
        },
        "runtime_versions": a195["native_and_10um_prediction_runtime"],
        "donors": {},
    }
    methods = l192["method"]
    for donor in DONORS:
        g = geometry[donor]
        files = {item["kind"]: item for item in source_meta if item["case"] == donor}
        bins = author_bins(files, g, e77[donor]["geometry"])
        output["donors"][donor] = analyze_donor(
            donor,
            g,
            routing,
            bins,
            methods,
            lookups,
            authored,
            tissue_mask,
            a192["donors"][donor],
            a195["donors"][donor]["e192_10um"],
        )
    output["equal_donor_point_means"] = {}
    for name in lookups:
        field = [d["stress"][name]["methods"] for d in output["donors"].values()]
        output["equal_donor_point_means"][name] = {
            method: {
                "full_grid_foreground_fraction": mean(
                    r[method]["full_delivered_grid"]["retained_fraction"] for r in field
                ),
                "full_grid_changed_fraction": mean(
                    r[method]["full_delivered_grid"]["changed_fraction"] for r in field
                ),
                "positive_retained_fraction": {
                    role: mean(
                        r[method]["named_tissue_reference"][role]["retained_fraction"]
                        for r in field
                    )
                    for role in [*methods["classes"], "all_named"]
                },
            }
            for method in METHODS
        }
    if (
        args.output.exists()
        or args.output.is_symlink()
        or args.output.parent.stat().st_mode & 0o077
    ):
        raise ValueError("Expected a new owner-only result destination")
    with TemporaryDirectory(prefix=".e196-", dir=args.output.parent) as temp:
        dest = Path(temp) / "aggregate.json"
        dest.write_text(
            json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        dest.rename(args.output)
    print(sha256(args.output.read_bytes()).hexdigest())


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "e192-lock",
        "e192-readout",
        "e192-aggregate",
        "e195-lock",
        "e195-aggregate",
        "e77",
        "e175",
        "source",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
