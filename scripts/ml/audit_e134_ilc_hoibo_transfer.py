"""Transfer the official Høibø CPU epithelium channels to fixed public ILC fields."""

import argparse
import hashlib
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.sparse import csr_array

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.audit_e103_ilc_mask_calibration import (
    AREA_EPS,
    DONORS,
    STAGES,
    TARGETS,
    calibrated_cutoff,
    retention,
)
from scripts.ml.audit_e106_ilc_cutoff_transfer import (
    HELD,
    direct_retention,
    pooled_tumor_mass,
    retained_classes,
)
from scripts.ml.evaluate_e99_ilc_masks import (
    FOOTPRINT,
    GROUPS,
    LABELS,
    RECIPE,
    annotation_scope,
    boundary_cores,
    lock,
    point_integral,
    read_candidate,
)
from scripts.ml.run_breast_epithelium_field_pilot import (
    MODEL_SHA256,
    PATCH_SIZE,
    _session,
)


PROTOCOL_SHA = "cd17367ec92931ad78c02f6cca1a0027e0cc6017e74f0a6c1b7750d9838acfa7"
LEVEL, DOWNSAMPLE = 2, 4
ARMS = ("total_epithelium", "invasive_epithelium")


def bound_path(row):
    path = Path(row["path"])
    if file_digest(path) != row["sha256"]:
        raise ValueError(f"Input digest changed for {path.name}")
    return path


def axis_area(edges, count):
    rows, cols, weights = [], [], []
    for row, (lower, upper) in enumerate(pairwise(edges)):
        for col in range(max(0, int(np.floor(lower))), min(count, int(np.ceil(upper)))):
            value = min(col + 1, upper) - max(col, lower)
            if value > 0:
                rows.append(row)
                cols.append(col)
                weights.append(value)
    return csr_array((weights, (rows, cols)), shape=(len(edges) - 1, count))


def physical_mass(labels, x, y, physical_map_cell):
    x = x.clip(0, labels.shape[1])
    y = y.clip(0, labels.shape[0])
    x_sparse, y_sparse = axis_area(x, labels.shape[1]), axis_area(y, labels.shape[0])
    masses = {}
    maximum_error = 0.0
    for name, code in {**LABELS, "other_or_unmapped": 0}.items():
        inside = labels == code
        integral = point_integral(inside)(x[None, :], y[:, None])
        original_area = np.diff(np.diff(integral, axis=0), axis=1)
        independent = (y_sparse @ inside.astype(np.float64)) @ x_sparse.T
        error = float(np.max(np.abs(original_area - independent))) * physical_map_cell
        if error > 1e-8:
            raise ValueError("Two original-cell integrations disagree")
        maximum_error = max(maximum_error, error)
        masses[name] = original_area.clip(0) * physical_map_cell
    return masses, maximum_error


def native_read(slide, center, bounds):
    lower = DOWNSAMPLE * np.floor(center / DOWNSAMPLE - PATCH_SIZE / 2 + 0.5).astype(
        int
    )
    upper = lower + DOWNSAMPLE * PATCH_SIZE
    if np.any(lower < bounds[0]) or np.any(upper > bounds[1]):
        raise ValueError("Centered native input leaves the original qualified context")
    with slide.read_region(
        tuple(lower.tolist()), LEVEL, (PATCH_SIZE, PATCH_SIZE)
    ) as image:
        rgba = np.asarray(image)
    if rgba.shape != (PATCH_SIZE, PATCH_SIZE, 4) or np.any(rgba[..., 3] != 255):
        raise ValueError("Native input has missing pixels or unexpected channels")
    offset, probe = PATCH_SIZE // 2 - 32, 64
    probe_start = (lower + offset * DOWNSAMPLE).tolist()
    with slide.read_region(tuple(probe_start), LEVEL, (probe, probe)) as image:
        if not np.array_equal(
            np.asarray(image), rgba[offset : offset + probe, offset : offset + probe]
        ):
            raise ValueError("Nested native level-2 read does not agree")
    return lower, np.ascontiguousarray(rgba[..., :3])


def extract_scores(raw, input_origin, center, geometry, label_data):
    mpp, _, _, _, step = geometry
    labels, low, high = label_data
    source_lo, source_hi = (
        center - FOOTPRINT / (2 * mpp),
        center + FOOTPRINT / (2 * mpp),
    )
    lo = np.floor((source_lo - input_origin) / DOWNSAMPLE).astype(int)
    hi = np.ceil((source_hi - input_origin) / DOWNSAMPLE).astype(int)
    if np.any(lo < 0) or np.any(hi > PATCH_SIZE):
        raise ValueError("Score footprint leaves the exact posterior array")
    axes = []
    for axis in (0, 1):
        native = input_origin[axis] + DOWNSAMPLE * np.arange(lo[axis], hi[axis] + 1)
        native = native.clip(source_lo[axis], source_hi[axis])
        axes.append(low[axis] + (native - source_lo[axis]) / step[axis])
        np.testing.assert_allclose(
            axes[axis][[0, -1]], [low[axis], high[axis]], atol=1e-9, rtol=0
        )
    central = raw[lo[1] : hi[1], lo[0] : hi[0]]
    points = {
        ARMS[0]: np.sum(central[..., 1:], axis=-1, dtype=np.float32).clip(0, 1),
        ARMS[1]: central[..., 1].copy(),
    }
    winning = central.argmax(axis=-1)
    hard = {ARMS[0]: winning > 0, ARMS[1]: winning == 1}
    cell_area = float(np.prod(mpp * step))
    mass, max_error = {}, 0.0
    erosions = boundary_cores(labels, mpp * step)
    for stage, raster in zip(STAGES, (labels, *erosions.values()), strict=True):
        stage_mass, error = physical_mass(raster, *axes, cell_area)
        max_error = max(max_error, error)
        np.testing.assert_allclose(
            sum(a.sum() for a in stage_mass.values()), FOOTPRINT**2, atol=1e-6, rtol=0
        )
        mass[stage] = stage_mass
    return points, hard, mass, max_error


def infer_donor(donor, pins, session, input_name, output_name, directory):
    import openslide

    paths = {name: bound_path(row) for name, row in pins.items()}
    selection = lock(paths["selection"], pins["selection"]["sha256"])
    context = lock(paths["context"], pins["context"]["sha256"])
    annotations, geometry, registration = annotation_scope(
        paths["annotation"], pins["annotation"]["sha256"], donor
    )
    by_context = {item["alias"]: item for item in context["fields"]}
    pairs = {
        pair[group]: (pair["pair"], group)
        for pair in selection["pairs"]
        for group in GROUPS
    }
    if (
        selection["donor"] != donor
        or not selection["geometry_only"]
        or selection["mode"] != "paired_primary"
        or len(pairs) != 10
        or set(pairs) != set(by_context)
        or set(pairs) != {item["alias"] for item in selection["selected"]}
        or selection["annotation_manifest_sha256"] != pins["annotation"]["sha256"]
        or selection["registration_receipt_sha256"] != registration
        or context["geometry_lock_sha256"] != pins["selection"]["sha256"]
        or context["context_recipe"] != RECIPE
    ):
        raise ValueError("Frozen ILC source lineage changed")
    mpp, size = geometry[:2]
    group_fields = {group: [] for group in GROUPS}
    information = []
    with openslide.OpenSlide(paths["slide"]) as slide:
        slide_mpp = [
            float(slide.properties[k]) for k in ("openslide.mpp-x", "openslide.mpp-y")
        ]
        if (
            slide.properties["openslide.objective-power"] != "40"
            or list(slide.dimensions) != size.tolist()
            or slide.level_downsamples[LEVEL] != DOWNSAMPLE
            or list(slide.level_dimensions[LEVEL]) != (size // DOWNSAMPLE).tolist()
            or np.any(size % DOWNSAMPLE)
            or not np.array_equal(slide_mpp, mpp)
        ):
            raise ValueError("Native 10x geometry differs from the frozen source")
        for row in selection["selected"]:
            alias = row["alias"]
            pair, group = pairs[alias]
            ctx = by_context[alias]
            verified, label_data = read_candidate(
                paths["annotation"], annotations[alias], *geometry
            )
            if (
                row != verified
                or label_data is None
                or group != row["group"]
                or ctx["center_native_xy"] != row["center_native_xy"]
                or ctx["native_context_bounds_xyxy"]
                != row["native_context_bounds_xyxy"]
            ):
                raise ValueError("Original label or H&E geometry changed")
            center = np.array(row["center_native_xy"])
            origin, rgb = native_read(
                slide, center, np.array(row["native_context_bounds_xyxy"]).reshape(2, 2)
            )
            optical = rgb[None].astype(np.float32) * np.float32(1 / 255)
            started = time.perf_counter()
            (one,) = session.run([output_name], {input_name: optical})
            duration = time.perf_counter() - started
            raw = one[0]
            if (
                one.shape != (1, PATCH_SIZE, PATCH_SIZE, 4)
                or raw.dtype != np.float32
                or not np.isfinite(raw).all()
                or raw.min() < 0
                or raw.max() > 1
                or not np.allclose(raw.sum(axis=-1), 1.0, atol=1e-5, rtol=0)
            ):
                raise ValueError("Invalid Høibø posterior probabilities")
            points, hard, mass, error = extract_scores(
                raw, origin, center, geometry, label_data
            )
            for name in LABELS:
                np.testing.assert_allclose(
                    mass["primary"][name].sum(),
                    row["fractions"][name] * FOOTPRINT**2,
                    atol=1e-6,
                    rtol=0,
                )
            pixel_file = directory / f"{donor}-{pair}-{group}.npz"
            np.savez(
                pixel_file,
                **points,
                **{f"hard_{k}": v for k, v in hard.items()},
                **{f"{s}_{k}": a for s, m in mass.items() for k, a in m.items()},
            )
            group_fields[group].append((points, hard, mass))
            information.append(
                {
                    "pair": pair,
                    "group": group,
                    "input_rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                    "posterior_mass_sha256": file_digest(pixel_file),
                    "inference_seconds": duration,
                    "posterior_shape_yx": list(points[ARMS[0]].shape),
                    "maximum_integration_cell_error_um2": error,
                    "native_input_center_shift_um_xy": (
                        (origin + PATCH_SIZE * DOWNSAMPLE / 2 - center) * mpp
                    ).tolist(),
                }
            )
    return group_fields, information


def histogram(fields, arm, hard=False):
    scores = np.concatenate(
        [(binary if hard else points)[arm].ravel() for points, binary, _ in fields]
    )
    unique, inv = np.unique(scores, return_inverse=True)
    masses = {
        stage: {
            name: np.bincount(
                inv,
                weights=np.concatenate([f[2][stage][name].ravel() for f in fields]),
                minlength=len(unique),
            )
            for name in (*LABELS, "other_or_unmapped")
        }
        for stage in STAGES
    }
    return unique, masses, None


def choose_rules(fields):
    rules = {}
    for arm in ARMS:
        hist = {donor: histogram(fields[donor]["mixed"], arm) for donor in DONORS}
        values, weights, totals = pooled_tumor_mass(hist)
        points = {}
        for target in TARGETS:
            cutoff, tie = calibrated_cutoff(values, weights, target)
            by_donor = {}
            for donor in DONORS:
                source_fields = fields[donor]["mixed"]
                raw_values = np.concatenate(
                    [p[arm].ravel() for p, _, _ in source_fields]
                )
                raw_area = np.concatenate(
                    [m["primary"]["tumor"].ravel() for _, _, m in source_fields]
                )
                by_donor[donor] = direct_retention(raw_values, raw_area, cutoff, tie)
            np.testing.assert_allclose(
                np.mean(list(by_donor.values())), target, atol=1e-11, rtol=0
            )
            points[str(target)] = {
                "cutoff": cutoff,
                "tie_fraction": tie,
                "source_retention_by_donor": by_donor,
            }
        rules[arm] = {"source_mapped_tumor_area_um2": totals, "targets": points}
    return rules


def held_results(fields, rules, reference):
    results = {}
    for arm in ARMS:
        hist = {g: histogram(fields[g], arm) for g in GROUPS}
        by_field = {g: [histogram([f], arm) for f in fields[g]] for g in GROUPS}
        points = {}
        for name, target in rules[arm]["targets"].items():
            cutoff, tie = target["cutoff"], target["tie_fraction"]
            mapped, error = retained_classes(hist, cutoff, tie, by_field)
            for group in GROUPS:
                for stage in STAGES:
                    for label in LABELS:
                        for previous in reference[
                            "prospective_area_retention"
                        ].values():
                            arm_ref = previous[name]["mapped_retention"][group][stage][
                                label
                            ]
                            np.testing.assert_allclose(
                                mapped[group][stage][label]["map_area_um2"],
                                arm_ref["map_area_um2"],
                                atol=1e-6,
                                rtol=0,
                            )
            raw_errors = []
            for group in GROUPS:
                scores = np.concatenate([p[arm].ravel() for p, _, _ in fields[group]])
                for stage in STAGES:
                    for label in (*LABELS, "other_or_unmapped"):
                        weights = np.concatenate(
                            [m[stage][label].ravel() for _, _, m in fields[group]]
                        )
                        if weights.sum() >= AREA_EPS:
                            raw = direct_retention(scores, weights, cutoff, tie)
                            raw_errors.append(
                                abs(
                                    raw
                                    - mapped[group][stage][label]["retained_fraction"]
                                )
                            )
            if max(raw_errors) > 1e-11:
                raise ValueError("Raw and histogram holdout transfer differ")
            points[name] = {
                **target,
                "mapped_retention": mapped,
                "held_tumor_minus_target": mapped["mixed"]["primary"]["tumor"][
                    "retained_fraction"
                ]
                - float(name),
                "max_direct_replay_error": max(max(raw_errors), error),
            }
        field_means = {
            g: [
                float(np.average(p[arm], weights=sum(m["primary"].values())))
                for p, _, m in fields[g]
            ]
            for g in GROUPS
        }
        results[arm] = {
            "targets": points,
            "continuous_mean_by_field": field_means,
            "descriptive": {},
        }
        for name, hard in (("argmax", True), ("posterior_ge_0.5", False)):
            metrics = {}
            for group in GROUPS:
                values, mass, _ = histogram(fields[group], arm, hard=hard)
                metrics[group] = {
                    label: retention(values, weights, 0.5, 1.0)
                    for label, weights in mass["primary"].items()
                }
            results[arm]["descriptive"][name] = metrics
    return results


def run(args):
    import onnxruntime as ort

    start = time.perf_counter()
    state = lock(args.inputs, args.inputs_sha256)
    expected = DONORS if args.phase == "source" else (HELD,)
    if (
        state["phase"] != args.phase
        or state["protocol_sha256"] != PROTOCOL_SHA
        or set(state["donors"]) != set(expected)
    ):
        raise ValueError("Phase includes unexpected donor or unverified protocol")
    model = bound_path(state["model"])
    if state["model"]["sha256"] != MODEL_SHA256:
        raise ValueError("Frozen Høibø model identity differs")
    if args.phase == "held":
        cutoff_lock = lock(args.cutoffs, args.cutoffs_sha256)
        if (
            cutoff_lock["phase"] != "source"
            or cutoff_lock["protocol_sha256"] != PROTOCOL_SHA
            or cutoff_lock["source_donors"] != list(DONORS)
        ):
            raise ValueError("Held inference requires the two-donor source lock")
        ref = state["reference"]
        reference = lock(Path(ref["path"]), ref["sha256"])
    session, in_name, out_name = _session(ort, model, args.threads)
    args.output.mkdir(mode=0o700, exist_ok=False)
    fields, checks = {}, {}
    for donor in expected:
        fields[donor], checks[donor] = infer_donor(
            donor, state["donors"][donor], session, in_name, out_name, args.output
        )
        print(f"{donor}: ten sealed native fields scored", flush=True)
    base = {
        "experiment": "E134",
        "phase": args.phase,
        "protocol_sha256": PROTOCOL_SHA,
        "input_scope_sha256": args.inputs_sha256,
        "model_sha256": MODEL_SHA256,
        "runtime_version": ort.__version__,
        "checks_by_donor": checks,
    }
    if args.phase == "source":
        base.update(source_donors=list(DONORS), cutoffs=choose_rules(fields))
    else:
        base.update(
            held_donor=HELD,
            cutoff_lock_sha256=args.cutoffs_sha256,
            reference_report_sha256=ref["sha256"],
            held=held_results(fields[HELD], cutoff_lock["cutoffs"], reference),
        )
    base["elapsed_seconds"] = time.perf_counter() - start
    write_json(args.output / "result.json", base)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("source", "held"))
    for value in ("inputs", "output", "cutoffs"):
        parser.add_argument(f"--{value}", type=Path, required=value != "cutoffs")
    parser.add_argument("--inputs-sha256", required=True)
    parser.add_argument("--cutoffs-sha256")
    parser.add_argument("--threads", type=int, default=4)
    options = parser.parse_args()
    if options.threads < 1 or (
        options.phase == "held" and not (options.cutoffs and options.cutoffs_sha256)
    ):
        parser.error(
            "Require positive threads and an immutable source cutoff for held phase"
        )
    run(options)


if __name__ == "__main__":
    main()
