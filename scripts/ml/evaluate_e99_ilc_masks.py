"""Select and evaluate fixed, registered external ILC mask comparison fields."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.evaluate_e94_mask_retention import (
    ALIAS,
    CONTEXT,
    FOOTPRINT,
    RECIPE,
    SPACING,
    THRESHOLD_SHA,
    lock,
    vec,
    write_rows,
)


DONOR = "ST64"
REPLICATION_DONORS = ("ST50", "ST48", "ST71", "ST51")
E101_DONOR_ORDER = ("ST55", "ST43")
E101_APPROVED_DONOR = E101_DONOR_ORDER[0]
E106_APPROVED_DONOR = E101_DONOR_ORDER[1]
REPLICATION_MIN_PAIRS = 5
MAX_PAIRS = 6
COUNT_TOL = 1e-10
AREA_TOL = 2e-8
EDGE_UM = (5, 10)
GROUPS = ("mixed", "map_stroma_only")
LABELS = {"tumor": 1, "cellular_stroma": 2, "acellular_stroma": 3, "in_situ": 4}
MODEL_SHA = {
    "beetle": "6c26c7302eb126f89ef5dcf7a0c8228305457e9e014d6fc9b3f318c38197838e",
    "skrede": "9f6d55b237a87aadc4e60b159e4ea262176c95714754bf40021596cf78c6ace9",
}


def integer_bounds(raw, limit=None):
    bounds = vec(raw, 4).reshape(2, 2)
    if (
        not np.array_equal(bounds, np.floor(bounds))
        or np.any(bounds[0] < 0)
        or np.any(bounds[1] <= bounds[0])
    ):
        raise ValueError("Expected positive half-open integer raster bounds")
    if limit is not None and np.any(bounds[1] > limit):
        raise ValueError("A crop extends beyond its original raster")
    return bounds.astype(np.int64)


def replication(args):
    path = getattr(args, "replication_lock", None)
    checksum = getattr(args, "replication_sha256", None)
    if path is None and checksum is None:
        return None
    if not path or not checksum:
        raise ValueError("A replication lock requires both its path and hash")
    row = lock(path, checksum)
    experiment = row["experiment"]
    allowed = {
        "E100": (REPLICATION_DONORS, REPLICATION_DONORS),
        "E101": ((E101_APPROVED_DONOR,), E101_DONOR_ORDER),
        "E106": ((E106_APPROVED_DONOR,), E101_DONOR_ORDER),
    }.get(experiment)
    if (
        row["schema_version"] != 1
        or allowed is None
        or row["donor"] not in allowed[0]
        or row["donor_order"] != list(allowed[1])
        or row["minimum_registered_pairs"] != REPLICATION_MIN_PAIRS
        or row["threshold_sha256"] != THRESHOLD_SHA
        or row["selected_without_model_outputs"] is not True
        or not re.fullmatch(r"[0-9a-f]{64}", row["annotation_manifest_sha256"])
        or not re.fullmatch(r"[0-9a-f]{64}", row["label_screen_receipt_sha256"])
    ):
        raise ValueError("Invalid pre-outcome donor eligibility lock")
    if experiment in {"E101", "E106"}:
        pairs = row["expected_primary_pairs"]
        if (
            len(pairs) != REPLICATION_MIN_PAIRS
            or any(set(pair) != set(GROUPS) for pair in pairs)
            or len({alias for pair in pairs for alias in pair.values()})
            != 2 * REPLICATION_MIN_PAIRS
            or any(
                not ALIAS.fullmatch(alias) for pair in pairs for alias in pair.values()
            )
            or not re.fullmatch(r"[0-9a-f]{64}", row["native_pair_receipt_sha256"])
        ):
            raise ValueError(
                f"{experiment} requires five unique, prelocked native pairs"
            )
    if experiment == "E106" and not re.fullmatch(
        r"[0-9a-f]{64}", row["prospective_cutoff_lock_sha256"]
    ):
        raise ValueError(
            "E106 must bind its prospective cutoff receipt before inference"
        )
    return row


def annotation_scope(path, digest, donor=DONOR):
    scope = lock(path, digest)
    mpp = vec(scope["native_mpp_xy"], 2)
    size = vec(scope["native_size_xy"], 2)
    label_size = vec(scope["annotation_size_xy"], 2)
    origin = vec(scope["map_origin_native_xy"], 2)
    step = vec(scope["map_step_native_xy"], 2)
    proof = scope["registration_receipt"]
    proof_file = Path(proof["basename"])
    if proof_file.name != str(proof_file):
        raise ValueError("Expected a local registration receipt basename")
    registration = lock(path.parent / proof_file, proof["sha256"])
    if (
        scope["schema_version"] != 1
        or scope["donor"] != donor
        or scope["annotation_kind"] != "pathologist_led_ML_propagated"
        or scope["label_codes"] != LABELS
        or registration["status"] != "verified_native_registration"
        or registration["donor"] != donor
        or registration["native_mpp_xy"] != scope["native_mpp_xy"]
        or registration["map_origin_native_xy"] != scope["map_origin_native_xy"]
        or registration["map_step_native_xy"] != scope["map_step_native_xy"]
        or np.any(mpp <= 0)
        or np.any(step <= 0)
        or np.any(size <= 0)
        or np.any(label_size <= 0)
        or np.any(size != np.floor(size))
        or np.any(label_size != np.floor(label_size))
    ):
        raise ValueError(
            "An independently verified native scale and positive axis-aligned map are required"
        )
    rows = {r["alias"]: r for r in scope["candidates"]}
    if (
        not rows
        or len(rows) != len(scope["candidates"])
        or not all(ALIAS.fullmatch(a) for a in rows)
    ):
        raise ValueError("Unexpected candidate alias or roster")
    return rows, (mpp, size, label_size, origin, step), proof["sha256"]


def point_integral(binary):
    scan = np.pad(binary, ((1, 0), (1, 0))).cumsum(0, dtype=np.float64).cumsum(1)
    height, width = binary.shape

    def cumulative(x, y):
        ix = np.floor(x).astype(np.int64).clip(0, width - 1)
        iy = np.floor(y).astype(np.int64).clip(0, height - 1)
        fx, fy = x - ix, y - iy
        return (
            scan[iy, ix] * (1 - fx) * (1 - fy)
            + scan[iy + 1, ix] * (1 - fx) * fy
            + scan[iy, ix + 1] * fx * (1 - fy)
            + scan[iy + 1, ix + 1] * fx * fy
        )

    return cumulative


def integrated_classes(labels, low, high, side):
    if np.any(low < -COUNT_TOL) or np.any(
        high > np.array(labels.shape[::-1]) + COUNT_TOL
    ):
        raise ValueError(
            "The review square is not fully covered by the registered label crop"
        )
    x, y = np.linspace(low, high, side + 1).T
    x = x.clip(0, labels.shape[1])
    y = y.clip(0, labels.shape[0])
    denominator = np.diff(y)[:, None] * np.diff(x)[None, :]
    if (denominator <= 0).any():
        raise ValueError("Degenerate aligned posterior grid")
    areas = {}
    for label, code in LABELS.items():
        f = point_integral(labels == code)(x[None, :], y[:, None])
        overlap = np.diff(np.diff(f, axis=0), axis=1) / denominator
        if np.any(overlap < -AREA_TOL) or np.any(overlap > 1 + AREA_TOL):
            raise FloatingPointError(
                "Categorical area integration produced invalid mass"
            )
        areas[label] = overlap.clip(0, 1)
    if np.any(sum(areas.values()) > 1 + AREA_TOL):
        raise ValueError("Class fractions exceed the common physical footprint")
    return areas


def assign_group(fractions):
    tumor = fractions["tumor"]
    stroma = fractions["cellular_stroma"] + fractions["acellular_stroma"]
    if fractions["in_situ"] > COUNT_TOL:
        return None, "in_situ_map_overlap"
    if 0.05 - COUNT_TOL <= tumor <= 0.50 + COUNT_TOL and stroma >= 0.30 - COUNT_TOL:
        return "mixed", None
    if tumor <= COUNT_TOL and stroma >= 0.70 - COUNT_TOL:
        return "map_stroma_only", None
    return None, "outside_locked_mixture_bins"


def read_candidate(path, row, mpp, size, label_size, origin, step):
    center_native = vec(row["center_native_xy"], 2)
    center = center_native * mpp
    bounds = integer_bounds(row["label_bbox_map_xyxy"], label_size)
    file = Path(row["label_file"])
    if (
        file.name != str(file)
        or file.suffix != ".png"
        or file_digest(path.parent / file) != row["label_sha256"]
    ):
        raise ValueError("Registered label crop file differs")
    with Image.open(path.parent / file) as image:
        if image.mode != "L" or image.size != tuple(bounds[1] - bounds[0]):
            raise ValueError("Expected exact 8-bit class-map pixels")
        labels = np.asarray(image)
    if not np.isin(labels, range(1 + max(LABELS.values()))).all():
        raise ValueError("The crop includes unsupported or ambiguous class codes")
    context = np.r_[
        np.floor((center - CONTEXT / 2) / mpp), np.ceil((center + CONTEXT / 2) / mpp)
    ]
    if np.any(context[:2] < 0) or np.any(context[2:] > size):
        return {
            "alias": row["alias"],
            "reason": "native_wide_context_unavailable",
        }, None
    crop_origin = origin + step * bounds[0]
    low = ((center - FOOTPRINT / 2) / mpp - crop_origin) / step
    high = ((center + FOOTPRINT / 2) / mpp - crop_origin) / step
    if np.any(low < -COUNT_TOL) or np.any(
        high > np.array(labels.shape[::-1]) + COUNT_TOL
    ):
        return {"alias": row["alias"], "reason": "label_map_roi_incomplete"}, None
    fractions = {
        k: a.item() for k, a in integrated_classes(labels, low, high, 1).items()
    }
    group, reason = assign_group(fractions)
    return {
        "alias": row["alias"],
        "center_um_xy": center.tolist(),
        "center_native_xy": center_native.tolist(),
        "native_context_bounds_xyxy": context.astype(int).tolist(),
        "fractions": fractions,
        "group": group,
        "reason": reason,
    }, (labels, low, high)


def choose_pairs(rows):
    mixed, controls = (
        {a: r for a, r in rows.items() if r.get("group") == g} for g in GROUPS
    )
    options = []
    for left, a in mixed.items():
        for right, b in controls.items():
            distances = np.abs(
                np.array(a["center_um_xy"]) - np.array(b["center_um_xy"])
            )
            if distances.max() >= FOOTPRINT - COUNT_TOL:
                options.append((float(np.linalg.norm(distances)), left, right))
    pairs, used = [], []
    for distance, left, right in sorted(options):
        fresh = np.array([rows[key]["center_um_xy"] for key in (left, right)])
        if used and np.any(
            np.max(abs(fresh[:, None] - np.array(used)[None, :]), axis=2)
            < FOOTPRINT - COUNT_TOL
        ):
            continue
        pairs.append(
            {
                "pair": len(pairs) + 1,
                "mixed": left,
                "map_stroma_only": right,
                "center_distance_um": distance,
            }
        )
        used.extend(fresh)
        if len(pairs) == MAX_PAIRS:
            break
    return pairs


def choose_mixed(rows):
    """Use a deterministic farthest-first fallback over eligible mixed anchors."""
    candidate = sorted(a for a, row in rows.items() if row.get("group") == "mixed")
    selected, placements = [], []
    while candidate and len(selected) < MAX_PAIRS:
        if not placements:
            alias = candidate[0]
        else:
            eligible = []
            for alias in candidate:
                delta = np.asarray(rows[alias]["center_um_xy"]) - np.array(placements)
                if np.all(np.abs(delta).max(axis=1) >= FOOTPRINT - COUNT_TOL):
                    eligible.append(
                        (-float(np.linalg.norm(delta, axis=1).min()), alias)
                    )
            if not eligible:
                break
            _, alias = min(eligible)
        selected.append(alias)
        placements.append(rows[alias]["center_um_xy"])
        candidate.remove(alias)
    return selected


def select(args, out):
    ex = replication(args)
    donor = ex["donor"] if ex else DONOR
    if ex and (
        args.annotation_sha256 != ex["annotation_manifest_sha256"] or args.mixed_only
    ):
        raise ValueError(
            "Replication requires the pinned primary native annotation roster"
        )
    fields, geometry, registration_sha = annotation_scope(
        args.annotation_manifest, args.annotation_sha256, donor
    )
    rows = {
        alias: read_candidate(args.annotation_manifest, field, *geometry)[0]
        for alias, field in fields.items()
    }
    pairs = choose_pairs(rows)
    if ex and ex["experiment"] in {"E101", "E106"}:
        pairs = pairs[:REPLICATION_MIN_PAIRS]
        if [{g: p[g] for g in GROUPS} for p in pairs] != ex["expected_primary_pairs"]:
            raise ValueError(
                f"{ex['experiment']} native selection differs from the prelocked first five pairs"
            )
    if args.mixed_only and pairs:
        raise ValueError(
            "The exploratory fallback is reserved for unavailable primary pairs"
        )
    kept = (
        choose_mixed(rows) if args.mixed_only else {p[g] for p in pairs for g in GROUPS}
    )
    write_json(
        out / "selection.json",
        {
            "schema_version": 1,
            "donor": donor,
            "replication_lock_sha256": args.replication_sha256 if ex else None,
            "replication_experiment": ex["experiment"] if ex else None,
            **(
                {"prospective_cutoff_lock_sha256": ex["prospective_cutoff_lock_sha256"]}
                if ex and ex["experiment"] == "E106"
                else {}
            ),
            "annotation_manifest_sha256": args.annotation_sha256,
            "registration_receipt_sha256": registration_sha,
            "geometry_only": True,
            "mode": "mixed_only_exploratory" if args.mixed_only else "paired_primary",
            "native_mpp_xy": geometry[0].tolist(),
            "native_size_xy": geometry[1].tolist(),
            "pairs": pairs,
            "selected": [rows[key] for key in sorted(kept)],
            "candidate_audit": [rows[key] for key in sorted(rows)],
            "threshold_lock_sha256": THRESHOLD_SHA,
        },
    )


def read_selection(args):
    selection = lock(args.selection, args.selection_sha256)
    ex = replication(args)
    if (
        selection["donor"] != (ex["donor"] if ex else DONOR)
        or selection.get("replication_lock_sha256")
        != (args.replication_sha256 if ex else None)
        or not selection["geometry_only"]
        or selection["threshold_lock_sha256"] != THRESHOLD_SHA
    ):
        raise ValueError("The registered geometry-only selection changed")
    if ex and (
        selection["annotation_manifest_sha256"] != ex["annotation_manifest_sha256"]
        or selection["mode"] != "paired_primary"
        or len(selection["pairs"]) < REPLICATION_MIN_PAIRS
    ):
        raise ValueError(
            "Native selection did not meet the locked registered-pair gate"
        )
    if (
        ex
        and ex["experiment"] in {"E101", "E106"}
        and (
            selection.get("replication_experiment") != ex["experiment"]
            or [{g: p[g] for g in GROUPS} for p in selection["pairs"]]
            != ex["expected_primary_pairs"]
        )
    ):
        raise ValueError(
            f"{ex['experiment']} exact first-five native pair identity changed"
        )
    if (
        ex
        and ex["experiment"] == "E106"
        and (
            selection.get("prospective_cutoff_lock_sha256")
            != ex["prospective_cutoff_lock_sha256"]
        )
    ):
        raise ValueError("E106 selection does not bind the prospective cutoff receipt")
    return selection


def context_manifest(args, out):
    selection = read_selection(args)
    source_scope = lock(args.rgb_contexts, args.rgb_contexts_sha256)
    assets = {row["alias"]: row for row in source_scope["fields"]}
    if (
        source_scope["schema_version"] != 1
        or source_scope["donor"] != selection["donor"]
        or source_scope["registration_receipt_sha256"]
        != selection["registration_receipt_sha256"]
        or len(assets) != len(source_scope["fields"])
    ):
        raise ValueError(
            "Native context readback does not match the selected source registration"
        )
    fields = []
    for spec in selection["selected"]:
        alias = spec["alias"]
        asset = assets[alias]
        rel = Path(asset["native_context_png"])
        source = args.rgb_contexts.parent / rel
        if (
            rel.name != str(rel)
            or rel.suffix != ".png"
            or asset["center_native_xy"] != spec["center_native_xy"]
            or asset["native_context_bounds_xyxy"] != spec["native_context_bounds_xyxy"]
            or file_digest(source) != asset["native_context_sha256"]
        ):
            raise ValueError(
                "Native RGB center, half-open context or bytes differ from the source receipt"
            )
        bounds = np.array(spec["native_context_bounds_xyxy"]).reshape(2, 2)
        with Image.open(source) as image:
            if image.mode != "RGB" or image.size != tuple(bounds[1] - bounds[0]):
                raise ValueError(
                    "The native image does not cover the expected field context"
                )
        (out / source.name).symlink_to(source.resolve())
        fields.append(
            {
                "alias": alias,
                "challenge_split": "external",
                "native_mpp_xy": selection["native_mpp_xy"],
                "native_size_xy": selection["native_size_xy"],
                "center_native_xy": spec["center_native_xy"],
                "native_context_bounds_xyxy": spec["native_context_bounds_xyxy"],
                "native_context_png": source.name,
                "native_context_sha256": asset["native_context_sha256"],
            }
        )
    if not fields:
        raise ValueError("No valid paired fields in the geometry-only selection")
    write_json(
        out / "manifest.json",
        {
            "schema_version": 1,
            "context_recipe": RECIPE,
            "geometry_lock_sha256": args.selection_sha256,
            "fields": fields,
        },
    )


def overlap(probability, weights, spacing, threshold):
    retained = probability >= threshold
    area = np.square(spacing)
    result = {
        "footprint_mean_posterior": float(probability.mean(dtype=np.float64)),
        "footprint_retained_fraction": float(np.mean(retained)),
    }
    for label, fraction in weights.items():
        mass = fraction.sum(dtype=np.float64)
        result[f"{label}_map_area_um2"] = float(mass * area)
        result[f"{label}_retained_area_um2"] = float(
            np.sum(fraction[retained], dtype=np.float64) * area
        )
        result[f"{label}_retained_fraction"] = (
            float(np.sum(fraction[retained], dtype=np.float64) / mass) if mass else None
        )
        result[f"{label}_mean_posterior"] = (
            float(np.sum(fraction * probability, dtype=np.float64) / mass)
            if mass
            else None
        )
    return result


def boundary_cores(labels, step_um):
    """Approximate a fixed physical exclusion at class and observed crop edges."""
    safe = {margin: np.zeros_like(labels) for margin in EDGE_UM}
    for code in LABELS.values():
        distance = distance_transform_edt(
            np.pad(labels == code, 1, constant_values=False), sampling=step_um[::-1]
        )[1:-1, 1:-1]
        for margin, supported in safe.items():
            supported[(labels == code) & (distance > margin)] = code
    return safe


def evaluate(args, out):
    selection = read_selection(args)
    fields, geometry, registration_sha = annotation_scope(
        args.annotation_manifest,
        selection["annotation_manifest_sha256"],
        selection["donor"],
    )
    pred = lock(args.predictions, args.prediction_sha256)
    thresholds = lock(args.threshold_lock, THRESHOLD_SHA)["thresholds"]
    scored = {r["alias"]: r for r in pred["fields"]}
    ids = {x["alias"] for x in selection["selected"]}
    if (
        registration_sha != selection["registration_receipt_sha256"]
        or pred["geometry_lock_sha256"] != args.selection_sha256
        or pred["context_recipe"] != RECIPE
        or pred["context_um"] != CONTEXT
        or pred["footprint_um"] != FOOTPRINT
        or pred["posterior_spacing_um"] != SPACING
        or not ids
        or set(scored) != ids
        or len(scored) != len(pred["fields"])
        or any(
            (pred.get("model_pins", {}).get(arm) or {}).get("checkpoint_sha256") != sha
            for arm, sha in MODEL_SHA.items()
        )
    ):
        raise ValueError(
            "The paired outputs do not match exact locked 256 µm footprints"
        )
    result, eroded = [], {margin: [] for margin in EDGE_UM}
    for spec in selection["selected"]:
        alias = spec["alias"]
        spec_check, data = read_candidate(
            args.annotation_manifest, fields[alias], *geometry
        )
        if spec_check != spec or not np.allclose(
            spec["center_um_xy"], scored[alias]["center_um_xy"], rtol=0, atol=1e-8
        ):
            raise ValueError("Selected reference transform or score center changed")
        path = Path(scored[alias]["posterior_file"])
        file = args.predictions.parent / path
        if (
            path.name != str(path)
            or file_digest(file) != scored[alias]["posterior_sha256"]
        ):
            raise ValueError("Posterior identity changed")
        labels, low, high = data
        cores = boundary_cores(labels, geometry[0] * geometry[-1])
        with np.load(file, allow_pickle=False) as arrays:
            if set(arrays.files) != set(SPACING) or np.any(
                arrays["beetle_invasive"] > arrays["beetle_total_epithelium"] + 2e-7
            ):
                raise ValueError(
                    "Paired model posterior channels do not match the pinned definition"
                )
            for arm, spacing in SPACING.items():
                n = int(FOOTPRINT / spacing)
                probability = arrays[arm]
                if (
                    probability.dtype != np.float32
                    or probability.shape != (n, n)
                    or not np.isfinite(probability).all()
                    or probability.min() < 0
                    or probability.max() > 1
                ):
                    raise ValueError("Invalid, shifted or resized posterior grid")
                result.append(
                    {
                        "field": alias,
                        "group": spec["group"],
                        "arm": arm,
                        **overlap(
                            probability,
                            integrated_classes(*data, n),
                            spacing,
                            thresholds[arm],
                        ),
                    }
                )
                for margin, supported in cores.items():
                    eroded[margin].append(
                        {
                            "field": alias,
                            "group": spec["group"],
                            "arm": arm,
                            **overlap(
                                probability,
                                integrated_classes(supported, low, high, n),
                                spacing,
                                thresholds[arm],
                            ),
                        }
                    )
    index = {(r["field"], r["arm"]): r for r in result}
    paired = []
    for pair in selection["pairs"]:
        for arm in SPACING:
            a, b = [index[pair[g], arm] for g in GROUPS]
            paired.append(
                {
                    "pair": pair["pair"],
                    "arm": arm,
                    "mixed_minus_stroma_retention": a["footprint_retained_fraction"]
                    - b["footprint_retained_fraction"],
                    "mixed_minus_stroma_mean_posterior": a["footprint_mean_posterior"]
                    - b["footprint_mean_posterior"],
                }
            )
    write_rows(out / "fields.csv", result)
    write_rows(out / "paired.csv", paired)
    for margin, rows in eroded.items():
        write_rows(out / f"boundary-{margin}um.csv", rows)
    summary = {}
    for arm in SPACING:
        summary[arm] = {}
        for g in GROUPS:
            arm_rows = [r for r in result if (r["arm"], r["group"]) == (arm, g)]
            if not arm_rows:
                continue
            record = {
                key: float(np.mean([r[key] for r in arm_rows]))
                for key in ("footprint_mean_posterior", "footprint_retained_fraction")
            }
            for label in LABELS:
                area = sum(r[f"{label}_map_area_um2"] for r in arm_rows)
                retained = sum(r[f"{label}_retained_area_um2"] for r in arm_rows)
                record[f"{label}_map_area_um2"] = area
                record[f"{label}_retained_fraction_area_pooled"] = (
                    retained / area if area else None
                )
            summary[arm][g] = record
    write_json(
        out / "report.json",
        {
            "donor": selection["donor"],
            "replication_lock_sha256": selection.get("replication_lock_sha256"),
            "replication_experiment": selection.get("replication_experiment"),
            "independent_donors": 1,
            "selected_pairs": len(selection["pairs"]),
            "fields": len(ids),
            "footprint_um": FOOTPRINT,
            "selection_sha256": args.selection_sha256,
            "prediction_sha256": args.prediction_sha256,
            "threshold_sha256": THRESHOLD_SHA,
            "outcome_scope": "mapped_area_only",
            "mode": selection["mode"],
            "boundary_exclusion_sensitivity_um": EDGE_UM,
            "descriptive_summary": summary,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    select_mode, context_mode, eval_mode = (
        modes.add_parser(mode) for mode in ("select", "context", "evaluate")
    )
    for sub in (select_mode, context_mode, eval_mode):
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--replication-lock", type=Path)
        sub.add_argument("--replication-sha256")
    for sub in (select_mode, eval_mode):
        sub.add_argument("--annotation-manifest", type=Path, required=True)
    select_mode.add_argument("--annotation-sha256", required=True)
    select_mode.add_argument("--mixed-only", action="store_true")
    for sub in (context_mode, eval_mode):
        sub.add_argument("--selection", type=Path, required=True)
        sub.add_argument("--selection-sha256", required=True)
    context_mode.add_argument("--rgb-contexts", type=Path, required=True)
    context_mode.add_argument("--rgb-contexts-sha256", required=True)
    eval_mode.add_argument("--predictions", type=Path, required=True)
    eval_mode.add_argument("--prediction-sha256", required=True)
    eval_mode.add_argument("--threshold-lock", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Require new output under an existing private parent")
    with TemporaryDirectory(prefix=".e99-", dir=args.output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        {"select": select, "context": context_manifest, "evaluate": evaluate}[
            args.mode
        ](args, stage)
        stage.rename(args.output)
