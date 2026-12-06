"""Assess fixed BEETLE grid policies on the presealed Serra ST65 fields."""

import argparse
import hashlib
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image

from preprocessing.slide_statistics import file_digest
from scripts.ml.audit_e302_ilc_joint_gate import LABELS, SIDE, check, read, write
from scripts.ml.audit_e317_serra_grid_resolution import (
    CHANNEL,
    HIGH,
    LOW,
    score_integration_weights,
    weighted_classes,
)
from scripts.ml.evaluate_e99_ilc_masks import (
    CONTEXT,
    COUNT_TOL,
    FOOTPRINT,
    integrated_classes,
)
from scripts.ml.evaluate_e99_ilc_masks import (
    LABELS as MAP_CODES,
)
from scripts.ml.run_e94_mask_inference import (
    canonical_context,
    loaded_model_pin,
    predictor,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs/mask-error-driven-loop-20261205"
PLAN = OUTPUTS / "e332-serra-st65-plan.json"
PLAN_SHA = "ea41227821e8f3880e031e62e9341c4b11059caff270c871feef3e432f64694f"
FIELD_LOCK = "56f9bca3bbd65d9bd3abb889bdab77b0a630fcaecd8223aa786c8bdf62ecbb08"
E302_SHA = "85372b5bc0f3d3134c380b9713996e6bb828e104fa8bfce95a0f265bb2308640"
GROUPS = ("mixed", "map_stroma_only")
GRIDS = (1, 2)
CORE_UM = HIGH - LOW
GATE_KEYS = ("he_quality_pass", "native_registration_pass")


def load_plan():
    plan = read(PLAN, PLAN_SHA)
    for path, digest in plan["source_pins"].items():
        check(file_digest(ROOT / path) == digest, "Pinned implementation changed")
    prior = read(
        OUTPUTS / "e317-serra-grid-resolution.json", plan["source"]["e317_sha256"]
    )
    rules = {grid: plan["source"][str(grid)] for grid in GRIDS}
    for grid, rule in rules.items():
        fit = prior["source"]["source_grid_rules"][str(grid)]["0.99"]
        check(
            all(fit[k] == rule[k] for k in rule)
            and abs(fit["source_achieved_retention"] - 0.99) < 1e-12,
            "The fixed E317 operating point changed",
        )
    return plan, prior, rules


def image_path(directory, name):
    name = Path(name)
    check(name.name == str(name) and name.suffix == ".png", "Unsafe crop name")
    path = directory / name
    check(not path.is_symlink() and path.is_file(), "Missing protected crop")
    return path


def vector(value, n):
    result = np.asarray(value, dtype=float)
    check(result.shape == (n,) and np.all(np.isfinite(result)), "Invalid geometry")
    return result


def quality_gate(seal, lineage, aliases):
    check(
        seal["schema_version"] == 1
        and all(seal[name] == value for name, value in lineage.items())
        and re.fullmatch(r"[a-f0-9]{64}", seal["blinded_review_sha256"]),
        "Independent blinded receipt has a different lineage",
    )
    check([f["alias"] for f in seal["fields"]] == aliases, "Blinded roster changed")
    decisions = [[f[key] for key in GATE_KEYS] for f in seal["fields"]]
    check(
        all(type(value) is bool for row in decisions for value in row), "Invalid gate"
    )
    return {
        key: sum(not row[i] for row in decisions) for i, key in enumerate(GATE_KEYS)
    }


def native_geometry(verification, fields):
    elig = verification["eligibility"]
    check(
        verification["experiment"] == "E330"
        and verification["status"]
        == "native_geometry_and_first_five_interval_pairs_verified"
        and verification["donor"] == fields["donor"] == "ST65"
        and verification["private_field_lock_sha256"]
        == fields["field_lock_sha256"]
        == FIELD_LOCK
        and elig["locked_primary_pairs"] == 5
        and elig["verified_fields"] == elig["identical_opaque_native_probe_reads"] == 10
        and 0 <= elig["independent_label_crop_max_fraction_error"] <= COUNT_TOL
        and elig["minimum_between_fields_chebyshev_um"] >= FOOTPRINT - COUNT_TOL,
        "E330 native geometry did not pass",
    )
    mpp = vector(verification["native_mpp_xy"], 2)
    size = vector(verification["native_size_xy"], 2)
    map_size = vector(verification["map_size_xy"], 2)
    origin = vector(verification["map_origin_native_xy"], 2)
    step = vector(verification["map_step_native_xy"], 2)
    check(
        all(np.all(v > 0) for v in (mpp, step, size, map_size))
        and np.all(origin == 0)
        and np.array_equal(size, map_size * step),
        "Native-to-map lattice is inconsistent",
    )
    return mpp, size, map_size, origin, step


def field_geometry(field, frames):
    mpp, size, map_size, origin, step = frames
    center = vector(field["center_native_xy"], 2)
    bounds = vector(field["native_context_bounds_xyxy"], 4).reshape(2, 2)
    bbox = vector(field["label_bbox_map_xyxy"], 4).reshape(2, 2)
    core = vector(field["native_assessment_core_edges_xyxy"], 4).reshape(2, 2)
    expected_core = center + np.array([[-1], [1]]) * (CORE_UM / (2 * mpp))
    expected_bounds = [
        np.floor((center * mpp - CONTEXT / 2) / mpp),
        np.ceil((center * mpp + CONTEXT / 2) / mpp),
    ]
    check(
        np.array_equal(bounds, expected_bounds)
        and np.all(bounds[0] >= 0)
        and np.all(bounds[1] <= size)
        and np.allclose(core, expected_core, rtol=0, atol=1e-10)
        and np.array_equal(bbox, np.rint(bbox))
        and np.all(bbox[0] >= 0)
        and np.all(bbox[1] <= map_size),
        "An E330 field differs from its fixed physical footprint",
    )
    label_edges = (core - (origin + bbox[0] * step)) / step
    dims = (bbox[1] - bbox[0]).astype(int)
    check(
        np.all(label_edges[0] >= -COUNT_TOL)
        and np.all(label_edges[1] <= dims + COUNT_TOL),
        "Fixed footprint exceeds its registered source crop",
    )
    return label_edges, tuple(dims)


def posterior_means(raw, weights):
    check(
        raw.shape == (SIDE, SIDE)
        and raw.dtype == np.float32
        and np.all(np.isfinite(raw) & (raw >= 0) & (raw <= 1)),
        "BEETLE posterior geometry or values changed",
    )
    flat = raw.ravel()
    scores = {
        grid: np.array([np.dot(flat, w) / w.sum() for w in weights[grid]])
        for grid in GRIDS
    }
    check(
        abs(scores[2].mean() - scores[1][0]) < 1e-12, "Posterior means do not coarsen"
    )
    return scores


def class_areas(label, low, high):
    areas = {
        grid: {
            name: value.ravel() * (CORE_UM / grid) ** 2
            for name, value in integrated_classes(label, low, high, grid).items()
        }
        for grid in GRIDS
    }
    check(
        all(abs(areas[2][name].sum() - areas[1][name][0]) < 1e-6 for name in LABELS),
        "Fine mapped areas do not sum to the coarse footprint",
    )
    return areas


def retention_weights(scores, rule):
    cutoff = rule["cutoff"]
    return np.where(
        scores > cutoff, 1.0, np.where(scores == cutoff, rule["tie_weight"], 0.0)
    )


def summarize(rows, rules):
    result = {}
    for group, fields in rows.items():
        table = {}
        for grid, rule in rules.items():
            weights = [retention_weights(scores[grid], rule) for scores, _ in fields]
            table[str(grid)] = {
                **weighted_classes(fields, grid, weights),
                "cells_tied": sum(
                    int(np.sum(score[grid] == rule["cutoff"])) for score, _ in fields
                ),
            }
        before, after = table["1"], table["2"]
        comparisons = {
            name: (
                before["expected_class_fractions"][name],
                after["expected_class_fractions"][name],
            )
            for name in LABELS
        }
        comparisons["minimum_positive_field_tumor_retention"] = (
            before["minimum_positive_field_tumor_retention"],
            after["minimum_positive_field_tumor_retention"],
        )
        result[group] = {
            "fields": len(fields),
            "original_mapped_area_um2": {
                name: float(sum(a[1][name][0] for _, a in fields)) for name in LABELS
            },
            "grids": table,
            "delta_2x2_minus_1x1_percentage_points": {
                name: None if lhs is None or rhs is None else 100 * (rhs - lhs)
                for name, (lhs, rhs) in comparisons.items()
            },
        }
    return result


def score_donor(args, plan, rules):
    lineage = {
        "e330_fields_sha256": args.fields_sha256,
        "e330_verification_sha256": args.verification_sha256,
        "e333_manifest_sha256": args.crops_sha256,
    }
    fields = read(args.fields, args.fields_sha256)
    verification = read(args.verification, args.verification_sha256)
    seal = read(args.seal, args.seal_sha256)
    frames = native_geometry(verification, fields)
    roster = fields["fields"]
    aliases = [field["alias"] for field in roster]
    check(
        len(set(aliases)) == len(aliases) == 10
        and [(f["pair"], f["group"]) for f in roster]
        == [(pair, group) for pair in range(1, 6) for group in GROUPS],
        "Fixed E330 pairs or their order changed",
    )
    quality = quality_gate(seal, lineage, aliases)
    receipt = {"experiment": "E332", "plan_sha256": PLAN_SHA, "fields_locked": 10}
    if any(quality.values()):
        return {**receipt, "status": "abstained", "failed_gate_counts": quality}

    geometry = [field_geometry(field, frames) for field in roster]
    crops = read(args.crops, args.crops_sha256)
    check(
        crops["schema_version"] == 1
        and crops["e330_fields_sha256"] == args.fields_sha256
        and crops["e330_verification_sha256"] == args.verification_sha256
        and [row["alias"] for row in crops["fields"]] == aliases,
        "E333 crops have a different lineage or roster",
    )
    pin = loaded_model_pin("beetle")
    check(
        pin
        == {
            "checkpoint_sha256": plan["beetle_checkpoint_sha256"],
            "fold": 0,
            "backend_sha256": plan["source_pins"]["scripts/ml/beetle_roi_inference.py"],
        },
        "BEETLE differs from the E106 pinned model",
    )
    model = predictor(
        SimpleNamespace(arm="beetle", assets=args.assets, threads=args.threads)
    )
    mpp, size = frames[:2]
    weights = score_integration_weights()
    frozen = []
    score_seal = hashlib.sha256()
    for field, crop in zip(roster, crops["fields"], strict=True):
        image_path(args.crops.parent, crop["native_context_png"])
        spec = {
            **field,
            "native_mpp_xy": mpp.tolist(),
            "native_size_xy": size.astype(int).tolist(),
            "native_context_png": crop["native_context_png"],
            "native_context_sha256": crop["native_context_sha256"],
        }
        rgb, _ = canonical_context(args.crops.parent, spec, FOOTPRINT / SIDE)
        scores = posterior_means(model(rgb)[CHANNEL], weights)
        frozen.append(scores)
        for grid in GRIDS:
            score_seal.update(scores[grid].astype("<f8").tobytes())

    grouped = {group: [] for group in GROUPS}
    for field, crop, scores, (edges, dims) in zip(
        roster, crops["fields"], frozen, geometry, strict=True
    ):
        path = image_path(args.crops.parent, crop["label_file"])
        check(
            file_digest(path) == crop["label_sha256"],
            "Registered class crop bytes changed",
        )
        with Image.open(path) as image:
            check(
                image.mode == "L" and image.size == dims,
                "Registered class crop has wrong dimensions",
            )
            labels = np.asarray(image)
        check(
            np.isin(labels, [0, *MAP_CODES.values()]).all(), "Unknown class-map codes"
        )
        grouped[field["group"]].append((scores, class_areas(labels, *edges)))
    return {
        **receipt,
        "status": "assessed",
        "source_target": 0.99,
        "model_pin": pin,
        "frozen_posterior_means_sha256": score_seal.hexdigest(),
        "groups": summarize(grouped, rules),
    }


def synthetic_geometry_and_gate(plan, rules):
    verification = {
        "experiment": "E330",
        "status": "native_geometry_and_first_five_interval_pairs_verified",
        "donor": "ST65",
        "private_field_lock_sha256": FIELD_LOCK,
        "eligibility": {
            "locked_primary_pairs": 5,
            "verified_fields": 10,
            "identical_opaque_native_probe_reads": 10,
            "independent_label_crop_max_fraction_error": 0,
            "minimum_between_fields_chebyshev_um": 260,
        },
        "native_mpp_xy": [0.5, 0.75],
        "native_size_xy": [8000, 9000],
        "map_size_xy": [4000, 4500],
        "map_origin_native_xy": [0, 0],
        "map_step_native_xy": [2, 2],
    }
    field = {
        "center_native_xy": [2000, 2000],
        "native_context_bounds_xyxy": [656, 1104, 3344, 2896],
        "native_assessment_core_edges_xyxy": [1782.5, 1855.0, 2217.5, 2145.0],
        "label_bbox_map_xyxy": [850, 900, 1150, 1100],
    }
    roster = [
        {**field, "alias": f"synthetic-{pair}-{i}", "pair": pair, "group": group}
        for pair in range(1, 6)
        for i, group in enumerate(GROUPS)
    ]
    fields = {"donor": "ST65", "field_lock_sha256": FIELD_LOCK, "fields": roster}
    edges, dims = field_geometry(field, native_geometry(verification, fields))
    check(
        dims == (300, 200) and np.array_equal(edges, [[41.25, 27.5], [258.75, 172.5]]),
        "Synthetic native-to-map edge registration changed",
    )
    aliases = [entry["alias"] for entry in roster]
    with TemporaryDirectory(prefix="e332-synthetic-") as temp:
        temp = Path(temp)
        args = SimpleNamespace(
            fields=temp / "fields.json",
            verification=temp / "verification.json",
            seal=temp / "seal.json",
            crops=temp / "nonexistent-crops.json",
            crops_sha256="a" * 64,
        )
        write(args.fields, fields)
        write(args.verification, verification)
        args.fields_sha256 = file_digest(args.fields)
        args.verification_sha256 = file_digest(args.verification)
        lineage = {
            "e330_fields_sha256": args.fields_sha256,
            "e330_verification_sha256": args.verification_sha256,
            "e333_manifest_sha256": args.crops_sha256,
        }
        seal = {
            "schema_version": 1,
            **lineage,
            "blinded_review_sha256": "b" * 64,
            "fields": [{"alias": a, **dict.fromkeys(GATE_KEYS, True)} for a in aliases],
        }
        check(
            not any(quality_gate(seal, lineage, aliases).values()),
            "A passing synthetic seal failed",
        )
        seal["fields"][4]["he_quality_pass"] = False
        write(args.seal, seal)
        args.seal_sha256 = file_digest(args.seal)
        outcome = score_donor(args, plan, rules)
        check(
            outcome["status"] == "abstained"
            and outcome["failed_gate_counts"]
            == {"he_quality_pass": 1, "native_registration_pass": 0},
            "One declined field failed to abstain before loading the nonexistent model or crops",
        )


def synthetic_checks(plan, rules):
    raw = np.zeros((SIDE, SIDE), dtype=np.float32)
    raw[:, SIDE // 2 :] = 1
    scores = posterior_means(raw, score_integration_weights())
    check(
        np.array_equal(scores[1], [0.5]) and np.array_equal(scores[2], [0, 1, 0, 1]),
        "Synthetic posterior split is wrong",
    )
    labels = np.array([[1, 3], [1, 3]], dtype=np.uint8)
    areas = class_areas(labels, np.full(2, 0.25), np.full(2, 1.75))
    for label, expected in (
        ("tumor", [1, 0, 1, 0]),
        ("acellular_stroma", [0, 1, 0, 1]),
    ):
        check(
            np.array_equal(areas[2][label], np.array(expected) * (CORE_UM / 2) ** 2),
            "Synthetic exact edge split changed",
        )
    for rule in rules.values():
        c, tie = rule["cutoff"], rule["tie_weight"]
        check(
            np.array_equal(retention_weights(np.array([0, c, 1]), rule), [0, tie, 1]),
            "Tie rule changed",
        )
    synthetic_geometry_and_gate(plan, rules)


def prior_replay(args, expected, rules):
    from scripts.ml.audit_e103_ilc_mask_calibration import load_donor
    from scripts.ml.audit_e317_serra_grid_resolution import freeze_scores

    lock = read(OUTPUTS / "e302-ilc-joint-gate-lock.json", E302_SHA)
    pins = lock["held_source_receipts"]
    spec = {
        "annotation": str(args.prior_annotation),
        "selection": str(args.prior_selection),
        "predictions": str(args.prior_predictions),
        "selection_sha256": pins["selection_sha256"],
        "predictions_sha256": pins["prediction_manifest_sha256"],
    }
    weights = score_integration_weights()
    frozen, prior_seal = freeze_scores(spec, weights)
    check(prior_seal == expected["held_score_seal"], "Prior E317 score replay changed")
    groups, receipt = load_donor("ST43", spec)
    check(receipt == pins, "Prior E106 label or score lineage changed")
    grouped = {group: [] for group in GROUPS}
    for group, fields in groups.items():
        for (path, start, end, labels), (prior_path, reference) in zip(
            fields, frozen[group], strict=True
        ):
            check(path == prior_path, "Prior posterior order changed")
            with np.load(path, allow_pickle=False) as arrays:
                scores = posterior_means(arrays[CHANNEL], weights)
            check(
                all(np.array_equal(scores[grid], reference[grid]) for grid in GRIDS),
                "New posterior averaging differs from E317",
            )
            low = start + (end - start) * (LOW / FOOTPRINT)
            high = start + (end - start) * (HIGH / FOOTPRINT)
            grouped[group].append((scores, class_areas(labels[0], low, high)))
    result = summarize(grouped, rules)
    max_error = 0.0
    for group, fields in result.items():
        for grid, test in fields["grids"].items():
            prior = expected["held"][group]["0.99"][grid]
            check(
                test["cells_tied"] == prior["held_cells_tied"],
                "Prior score ties changed",
            )
            for name in (
                "minimum_positive_field_tumor_retention",
                "tumor_positive_fields",
            ):
                check(
                    test[name] == prior[name], "Prior field support or minimum changed"
                )
            for metric, tolerance in (
                ("expected_class_fractions", 1e-10),
                ("expected_mapped_area_um2", 1e-6),
            ):
                for name, old in prior[metric].items():
                    new = test[metric][name]
                    if old is None:
                        check(
                            new is None,
                            "A previously unsupported class gained retention",
                        )
                    else:
                        error = abs(new - old)
                        check(error < tolerance, "Prior class retention replay changed")
                        max_error = max(max_error, error)
    return {
        "prior_donor": "ST43",
        "prior_fields_replayed": 10,
        "max_prior_numeric_error": max_error,
        "groups": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    preflight = modes.add_parser("self-test")
    score = modes.add_parser("score")
    for mode in (preflight, score):
        mode.add_argument("--output", type=Path, required=True)
    for name in ("annotation", "selection", "predictions"):
        preflight.add_argument(f"--prior-{name}", type=Path, required=True)
    for name in ("fields", "verification", "crops", "seal"):
        score.add_argument(f"--{name}", type=Path, required=True)
        score.add_argument(f"--{name}-sha256", required=True)
    score.add_argument("--assets", type=Path, required=True)
    score.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    check(not args.output.exists(), "Output already exists")
    plan, prior, rules = load_plan()
    if args.mode == "score":
        result = score_donor(args, plan, rules)
    else:
        synthetic_checks(plan, rules)
        result = {
            "experiment": "E332",
            "status": "preflight_passed",
            "plan_sha256": PLAN_SHA,
            "synthetic_passed": True,
            "fresh_donor_assets_opened": False,
            "new_model_inference_performed": False,
            **prior_replay(args, prior, rules),
        }
    write(args.output, {**result, "scorer_sha256": file_digest(Path(__file__))})


if __name__ == "__main__":
    main()
