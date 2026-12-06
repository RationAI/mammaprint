"""Score a fixed H&E fibrillar texture on the original E134 author-map fields."""

import argparse
import hashlib
import platform
import resource
import time
from pathlib import Path

import numpy as np
import scipy
import skimage
from scipy import ndimage
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
from skimage.color import rgb2hed

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.audit_e134_ilc_hoibo_transfer import axis_area, physical_mass
from scripts.ml.evaluate_e99_ilc_masks import (
    FOOTPRINT,
    GROUPS,
    LABELS,
    annotation_scope,
    lock,
    read_candidate,
)


PITCH = 0.5
SIGMA = 3.0
RADIUS = 15
FLATNESS = 0.10
MIN_FERET = 30
COMPONENT_MARGIN = MIN_FERET + 1
HALO = RADIUS + COMPONENT_MARGIN
DONORS = ("ST43", "ST55", "ST64")
E136_FIELDS = {"S02636": "fibrous_appearance", "S02788": "mapped_tumor"}
LIGHT_LINE = 5
PARAMETERS = {
    "pixel_pitch_um": PITCH,
    "sigma_pixels": SIGMA,
    "filter_radius_pixels": RADIUS,
    "component_margin_pixels": COMPONENT_MARGIN,
    "minimum_feret_um": MIN_FERET * PITCH,
    "flatness": FLATNESS,
    "stain": "scikit-image 0.26.0 rgb2hed nonnegative eosin, then native area averaging",
    "classes": [
        "flat",
        "gradient",
        "dark_blob",
        "light_blob",
        "dark_line",
        "light_line",
        "saddle",
    ],
    "line_rule": "light-line response must strictly exceed every competing response",
    "feret": "8-connected union of closed pixel squares, equality retained",
    "bif_library": "10.6084/m9.figshare.3749217.v2",
    "bif_formulas": "O'Reilly 2014, table 5.1 (symmetric Hessian eigenvalues)",
}


def eosin(rgb):
    return rgb2hed(np.asarray(rgb, dtype=np.float64) / 255.0)[..., 1]


def classify_eosin(image):
    """Use actual image support on both sides of every returned pixel."""
    if image.ndim != 2 or min(image.shape) <= 2 * RADIUS:
        raise ValueError("Eosin image needs the full Gaussian support")

    def derivative(order_y, order_x):
        return ndimage.gaussian_filter(
            image, SIGMA, order=(order_y, order_x), radius=RADIUS
        )[RADIUS:-RADIUS, RADIUS:-RADIUS]

    best = FLATNESS * derivative(0, 0)
    classes = np.zeros(best.shape, dtype=np.uint8)
    gradient = SIGMA * np.hypot(derivative(1, 0), derivative(0, 1))
    yy = SIGMA**2 * derivative(2, 0)
    xx = SIGMA**2 * derivative(0, 2)
    xy = SIGMA**2 * derivative(1, 1)
    trace = xx + yy
    span = np.hypot(xx - yy, 2 * xy)
    root = np.sqrt(2.0)
    responses = (
        gradient,
        trace / 2,
        -trace / 2,
        (trace + span) / (2 * root),
        (span - trace) / (2 * root),
        span / 2,
    )
    for label, response in enumerate(responses, 1):
        wins = response > best
        classes[wins] = label
        best[wins] = response[wins]
        if label == 6:
            classes[(classes == LIGHT_LINE) & (response == best)] = label
    return classes


def feret_filter(positive):
    labels, count = ndimage.label(positive, structure=np.ones((3, 3), dtype=bool))
    keep = np.zeros(count + 1, dtype=bool)
    unit_square = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    for label, bounds in enumerate(ndimage.find_objects(labels), 1):
        height, width = (axis.stop - axis.start for axis in bounds)
        if max(height, width) >= MIN_FERET:
            keep[label] = True
        elif height**2 + width**2 >= MIN_FERET**2:
            pixels = np.argwhere(labels[bounds] == label)
            corners = (pixels[:, None, :] + unit_square).reshape(-1, 2)
            hull = corners[ConvexHull(corners).vertices]
            keep[label] = pdist(hull, metric="sqeuclidean").max() >= MIN_FERET**2
    return keep[labels]


def line_area(image):
    if min(image.shape) <= 2 * HALO:
        raise ValueError("Eosin image needs true filter and component margins")
    classes = classify_eosin(image)
    lines = feret_filter(classes == LIGHT_LINE)
    core = slice(COMPONENT_MARGIN, -COMPONENT_MARGIN)
    return lines[core, core], classes[core, core]


def resample(native, target_x, target_y, pixel_area):
    height, width = native.shape
    if not (
        0 <= target_x[0] < target_x[-1] <= width
        and 0 <= target_y[0] < target_y[-1] <= height
    ):
        raise ValueError("Target edges leave native source support")
    return (
        (axis_area(target_y, height) @ native)
        @ axis_area(target_x, width).T
        / pixel_area
    )


def digest_array(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def synthetic(scale, angle, kind):
    axis = (np.arange(round(160 / scale)) + 0.5) * scale - 80
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    across = np.cos(angle) * xx + np.sin(angle) * yy
    along = -np.sin(angle) * xx + np.cos(angle) * yy
    base = np.full_like(xx, 0.018)
    if kind == "ridge":
        base += 0.095 * np.exp(-0.5 * (across / 1.4) ** 2) * (np.abs(along) < 40)
    elif kind == "blob":
        base += 0.095 * np.exp(-0.5 * (xx**2 + yy**2) / 1.4**2)
    elif kind == "short":
        base += 0.095 * np.exp(-0.5 * (across / 1.4) ** 2) * (np.abs(along) < 3)
    elif kind == "glass":
        base.fill(0)
    rgb = np.rint(
        255.0 * np.exp(base[..., None] * np.array([0.07, 0.99, 0.11]) * np.log(1e-6))
    )
    size = round(160 / PITCH)
    edges = np.arange(size + 1) * PITCH / scale
    edges[-1] = axis.size
    return resample(eosin(rgb), edges, edges, (PITCH / scale) ** 2)


def synthetic_checks():
    trials = {}
    for kind, angle in (
        ("glass", 0),
        ("flat", 0),
        ("blob", 0),
        ("short", 0),
        ("ridge", 0),
        ("ridge", 45),
        ("ridge", 90),
    ):
        for scale in (0.25, 0.50):
            source = synthetic(scale, np.deg2rad(angle), kind)
            lines, classes = line_area(source)
            key = f"{kind}_{angle}deg_{scale:g}um"
            trials[key] = {
                "positive_pixels": int(lines.sum()),
                "lines_sha256": digest_array(lines),
                "class_counts": np.bincount(classes.ravel(), minlength=7).tolist(),
                "eosin_mean": float(source[HALO:-HALO, HALO:-HALO].mean()),
            }
            assert bool(lines.any()) == (kind == "ridge"), key
            if kind in {"glass", "flat"}:
                assert not classes.any(), key
    for angle in (0, 45, 90):
        first = trials[f"ridge_{angle}deg_0.25um"]["positive_pixels"]
        second = trials[f"ridge_{angle}deg_0.5um"]["positive_pixels"]
        assert abs(first - second) / max(first, second) < 0.15
    for scale in (0.25, 0.5):
        assert (
            trials[f"ridge_0deg_{scale:g}um"]["positive_pixels"]
            == trials[f"ridge_90deg_{scale:g}um"]["positive_pixels"]
        )
    source = synthetic(0.25, 0, "ridge")
    direct = classify_eosin(source)
    seam = 160
    stitched = np.concatenate(
        (
            classify_eosin(source[:, : seam + RADIUS]),
            classify_eosin(source[:, seam - RADIUS :]),
        ),
        axis=1,
    )
    np.testing.assert_array_equal(direct, stitched)
    split = feret_filter(stitched == LIGHT_LINE)
    assert split[:, seam - RADIUS - 1 : seam - RADIUS + 1].any(axis=0).all()
    exact = np.zeros((60, 60), dtype=bool)
    exact[:7, :29] = True
    exact[50, :30] = True
    assert feret_filter(exact).sum() == 30
    np.fill_diagonal(exact[15:37, 15:37], True)
    assert feret_filter(exact).sum() == 52
    return trials


def frozen_manifest(source, held, e136):
    pins = (
        lock(held, file_digest(held))["donors"]
        | lock(source, file_digest(source))["donors"]
    )
    if tuple(sorted(pins)) != DONORS:
        raise ValueError("Expected the original three E134 donors")
    original_examples = lock(
        e136, "b238983b238a33bb31e0962b4fd6335094049095ca93b5b04c5861a1cc80f22f"
    )
    if {
        row["geometry"]["alias"] for row in original_examples["renders"].values()
    } != set(E136_FIELDS):
        raise ValueError("E136 exemplar identities changed")
    manifest = {}
    for donor in DONORS:
        settings = pins[donor]
        files = {name: Path(row["path"]) for name, row in settings.items()}
        labels = lock(files["annotation"], settings["annotation"]["sha256"])
        selection = lock(files["selection"], settings["selection"]["sha256"])
        context = lock(files["context"], settings["context"]["sha256"])
        if (
            labels["donor"] != donor
            or selection["donor"] != donor
            or not selection["geometry_only"]
            or selection["annotation_manifest_sha256"]
            != settings["annotation"]["sha256"]
            or context["geometry_lock_sha256"] != settings["selection"]["sha256"]
        ):
            raise ValueError("E134 lineage mismatch")
        by_label = {row["alias"]: row for row in labels["candidates"]}
        by_context = {row["alias"]: row for row in context["fields"]}
        roles = {
            pair[group]: (pair["pair"], group)
            for pair in selection["pairs"]
            for group in GROUPS
        }
        fields = []
        for row in selection["selected"]:
            alias = row["alias"]
            ctx = by_context[alias]
            if any(
                ctx[key] != row[key]
                for key in ("center_native_xy", "native_context_bounds_xyxy")
            ):
                raise ValueError("E134 H&E geometry mismatch")
            fields.append({**row, "pair": roles[alias][0], "label": by_label[alias]})
        if (
            len(fields) != 10
            or {row["alias"] for row in fields} != set(roles)
            or not files["slide"].is_file()
        ):
            raise ValueError("Original ten fixed fields per donor unavailable")
        manifest[donor] = {
            "hashes": {name: row["sha256"] for name, row in settings.items()},
            "fields": fields,
        }
    return {
        "experiment": "E450",
        "parameters": PARAMETERS,
        "donors": manifest,
        "examples": E136_FIELDS,
    }, pins


def score_field(slide, row, labels, mpp):
    cells = round(FOOTPRINT / PITCH)
    low = np.asarray(row["center_um_xy"]) - FOOTPRINT / 2
    edge_grid = (low[:, None] + PITCH * np.arange(-HALO, cells + HALO + 1)) / mpp[
        :, None
    ]
    origin = np.floor(edge_grid[:, 0]).astype(int)
    end = np.ceil(edge_grid[:, -1]).astype(int)
    verified = np.reshape(row["native_context_bounds_xyxy"], (2, 2))
    if np.any(origin < verified[0]) or np.any(end > verified[1]):
        raise ValueError("Full true halo is outside the verified context")
    with slide.read_region(tuple(origin), 0, tuple(end - origin)) as region:
        rgba = np.asarray(region)
    if rgba.shape != (end[1] - origin[1], end[0] - origin[0], 4) or np.any(
        rgba[..., 3] != 255
    ):
        raise ValueError("Native H&E is missing opaque support")
    standardized = resample(
        eosin(rgba[..., :3]), *(edge_grid - origin[:, None]), np.prod(PITCH / mpp)
    )
    line, classes = line_area(standardized)
    stain = standardized[HALO:-HALO, HALO:-HALO]
    source, label_low, label_high = labels
    x_edges, y_edges = np.linspace(label_low, label_high, cells + 1).T
    mass, integration_error = physical_mass(source, x_edges, y_edges, np.prod(mpp * 2))
    np.testing.assert_allclose(sum(mass.values()), PITCH**2, atol=1e-8, rtol=0)
    scores = {}
    for name, weights in mass.items():
        area = float(weights.sum())
        if name in LABELS:
            np.testing.assert_allclose(
                area, row["fractions"][name] * FOOTPRINT**2, atol=1e-5, rtol=0
            )
        scores[name] = {
            "area_um2": area,
            "line_area_um2": float(weights[line].sum()),
            "eosin_area_weighted_sum": float((stain * weights).sum()),
        }
    return {
        "alias": row["alias"],
        "pair": row["pair"],
        "group": row["group"],
        "native_rgb_sha256": digest_array(rgba[..., :3]),
        "standardized_eosin_sha256": digest_array(standardized),
        "line_sha256": digest_array(line),
        "class_sha256": digest_array(classes),
        "area_crosscheck_max_error_um2": integration_error,
        "labels": scores,
        "line_fraction": float(line.mean()),
        "eosin_mean": float(stain.mean()),
    }


def score_donor(donor, donor_manifest, pins, timings):
    import openslide

    paths = {name: Path(row["path"]) for name, row in pins.items()}
    if file_digest(paths["slide"]) != donor_manifest["hashes"]["slide"]:
        raise ValueError("Cached native NDPI hash differs")
    variants, geometry, registration_sha = annotation_scope(
        paths["annotation"], donor_manifest["hashes"]["annotation"], donor
    )
    selection = lock(paths["selection"], donor_manifest["hashes"]["selection"])
    if selection["registration_receipt_sha256"] != registration_sha:
        raise ValueError("Registration receipt differs")
    mpp, size, _, origin, step = geometry
    if not (
        np.all(mpp <= PITCH)
        and np.array_equal(origin, [0, 0])
        and np.array_equal(step, [2, 2])
    ):
        raise ValueError("Calibrated source grid or exact label lattice differs")
    scores = []
    with openslide.OpenSlide(paths["slide"]) as slide:
        if not (
            np.array_equal(slide.dimensions, size)
            and np.array_equal(
                mpp, [float(slide.properties[f"openslide.mpp-{axis}"]) for axis in "xy"]
            )
        ):
            raise ValueError("Cached native NDPI geometry differs")
        for row in donor_manifest["fields"]:
            alias = row["alias"]
            verified, labels = read_candidate(
                paths["annotation"], variants[alias], *geometry
            )
            if labels is None or any(
                row[key] != value for key, value in verified.items()
            ):
                raise ValueError("Exact registered area or field geometry differs")
            start = time.perf_counter()
            scores.append(score_field(slide, row, labels, mpp))
            timings[f"{donor}/{alias}"] = time.perf_counter() - start
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "score"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--held", type=Path, required=True)
    parser.add_argument("--e136", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--timings", type=Path)
    args = parser.parse_args()
    if skimage.__version__ != "0.26.0":
        raise ValueError("Expected the preregistered stain implementation version")
    manifest, pins = frozen_manifest(args.source, args.held, args.e136)
    if args.stage == "prepare":
        if args.manifest.exists():
            raise ValueError("Use a fresh manifest path")
        write_json(args.manifest, manifest)
        return
    if not all((args.manifest_sha256, args.output, args.timings)):
        parser.error(
            "score requires the verified manifest hash, output and timing paths"
        )
    if lock(args.manifest, args.manifest_sha256) != manifest:
        raise ValueError("Frozen E450 comparison differs")
    start = time.perf_counter()
    timings = {}
    result = {
        "experiment": "E450",
        "manifest_sha256": args.manifest_sha256,
        "parameters": PARAMETERS,
        "synthetic": synthetic_checks(),
    }
    timings["synthetic"] = time.perf_counter() - start
    result["donors"] = {
        donor: score_donor(donor, manifest["donors"][donor], pins[donor], timings)
        for donor in DONORS
    }
    write_json(args.output, result)
    write_json(
        args.timings,
        {
            "wall_seconds": time.perf_counter() - start,
            "score_seconds": timings,
            "max_rss_platform_units": resource.getrusage(
                resource.RUSAGE_SELF
            ).ru_maxrss,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "skimage": skimage.__version__,
        },
    )


if __name__ == "__main__":
    main()
