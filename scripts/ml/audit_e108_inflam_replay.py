"""Audit the frozen E108 broad-inflammation weights against E92 spatial controls."""

from __future__ import annotations

import argparse
import io
import json
import os
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.ml.audit_l2_spatial_mask_null import (
    CHECK_TOL,
    LOCKS,
    PHASES,
    REGISTERED,
    ROI,
    TAIL_TOL,
    adjacency_ratios,
    checked,
    load_case,
    load_experiment,
    spatial_assignments,
)


PROTOCOL_SHA = "7c042dc349ea844498048335b56a9cc20b7744c6c3092e82b3761a4496c98962"
PAIR_RECEIPT_SHA = "d0ad60f3a77d38f261541ee46b2422edb78c1a3c9c012814a52f19b72517bda5"
E92_RESULT_SHA = "0c9f28530b0180440057bfc5f0ca6a487d61645b2099f2bddf3661d7a7f3022a"
E92_WORKER_SHA = "9edcff2754a7193e294933acc0d2b705f84a5e7f1b27b4e830e3c9212814ab8e"
SEED = 0xE8100001
DRAWS = 2000


def direct_area(q, lo, hi):
    """Integrate half-open footprints by explicit overlap with unit cells."""
    output = []
    for (x0, y0), (x1, y1) in zip(lo, hi, strict=True):
        left, top = int(np.floor(x0)), int(np.floor(y0))
        right, bottom = int(np.ceil(x1)), int(np.ceil(y1))
        column, row = np.arange(left, right), np.arange(top, bottom)
        wx = np.minimum(column + 1, x1) - np.maximum(column, x0)
        wy = np.minimum(row + 1, y1) - np.maximum(row, y0)
        pixels = q[np.ix_(row % ROI, column % ROI)]
        output.append(
            np.sum(pixels * wy[:, None] * wx, dtype=np.float64) / (wx.sum() * wy.sum())
        )
    return np.array(output)


def verify_spatial(q, lo, hi, weights, shifts):
    """Replay a fixed subset of shifts and every no-wrap symmetry independently."""
    samples = (0, 1, 17, 127, 240, 255)
    coordinates = list(product(PHASES, repeat=2))
    periodic = [
        direct_area(q, lo + coordinates[index], hi + coordinates[index])
        for index in samples
    ]
    no_wrap = []
    for swap, flip_x, flip_y in product((False, True), repeat=3):
        transformed = q[::-1] if flip_y else q
        transformed = transformed[:, ::-1] if flip_x else transformed
        transformed = transformed.T if swap else transformed
        no_wrap.append(direct_area(transformed, lo, hi))
    differences = []
    for name, positions, means in (
        ("translations", samples, periodic),
        ("reflections", range(8), no_wrap),
    ):
        for pos, mean in zip(positions, means, strict=True):
            reconstructed = np.empty_like(weights)
            reconstructed[np.argsort(mean, kind="stable")] = np.sort(weights)
            differences.append(
                float(np.max(np.abs(reconstructed - shifts[name][pos, :, 0])))
            )
    if max(differences) > CHECK_TOL:
        raise ValueError(
            "Direct native overlap did not reproduce spatial weight placements"
        )
    return max(differences)


def field_stats(xy, centered, field, archived_rows, posterior, root, rng):
    field_id = field["field"]
    origin, mpp = map(np.array, (field["core_origin_um"], field["l2_mpp"]))
    lo, hi = (xy * mpp - origin) / 0.5, ((xy + 224) * mpp - origin) / 0.5
    inside = np.flatnonzero(((lo >= 0) & (hi <= ROI)).all(axis=1))
    indices = inside[np.lexsort((xy[inside, 1], xy[inside, 0]))]
    expected = sorted(
        (int(row["x"]), int(row["y"]))
        for row in archived_rows
        if row["field_id"] == field_id
    )
    np.testing.assert_array_equal(xy[indices], expected)
    filename = posterior["posterior_file"]
    if (
        Path(filename).name != filename
        or posterior["source_sha256"] != field["raster_sha256"]
    ):
        raise ValueError("E108 posterior does not bind the sealed native raster")
    with np.load(
        io.BytesIO(checked(root / filename, posterior["posterior_sha256"])),
        allow_pickle=False,
    ) as data:
        q = data["probabilities"]
    if (
        q.shape != (1, ROI, ROI)
        or q.dtype != np.float32
        or not np.isfinite(q).all()
        or q.min() < 0
        or q.max() > 1
    ):
        raise ValueError("Expected the single frozen inflammation posterior")
    probabilities = direct_area(q[0], lo[indices], hi[indices])
    weights = 0.5 * probabilities
    targets = centered[indices]
    spatial, identity_error = spatial_assignments(
        q, lo[indices], hi[indices], probabilities[:, None]
    )
    alternative_error = verify_spatial(q[0], lo[indices], hi[indices], weights, spatial)
    shuffled = np.array(
        [-targets @ weights[rng.permutation(len(indices))] for _ in range(DRAWS)]
    )
    return {
        "indices": indices,
        "weights": weights,
        "mass": float(weights.sum()),
        "iid_numerator": shuffled,
        "spatial_numerators": {
            k: -(matrix[:, :, 0] @ targets) for k, matrix in spatial.items()
        },
        "adjacency": {
            k: float(np.median(adjacency_ratios(matrix, xy[indices])[:, 0]))
            for k, matrix in spatial.items()
        },
        "identity_error": identity_error,
        "alternate_spatial_weight_error": alternative_error,
    }


def hard_bound(evidence, all_tiles):
    return max(
        0.0,
        float(
            np.max(
                -np.cumsum(np.sort(evidence))
                / (all_tiles - np.arange(1, len(evidence) + 1))
            )
        ),
    )


def run_slide(spec, fields, lookup, posterior_dir, rng, prior):
    xy, centered, baseline, label, rows = load_case(spec)
    if (
        label != 1
        or len(spec["field_ids"]) != 2
        or (baseline < 0) != (spec["role"] == "case")
    ):
        raise ValueError("Frozen E81 roles or baseline signs changed")
    result = [
        field_stats(xy, centered, fields[name], rows, lookup[name], posterior_dir, rng)
        for name in sorted(spec["field_ids"])
    ]
    ix = np.concatenate([r["indices"] for r in result])
    if len(ix) != len(np.unique(ix)) or len(ix) != len(rows):
        raise ValueError("Coverage changed or fields reuse the same tile")
    n = len(centered)
    mass = sum(r["mass"] for r in result)
    denominator = n - mass
    reductions, uniform, oracle = (np.zeros(n) for _ in range(3))
    for field in result:
        members, weights = field["indices"], field["weights"]
        reductions[members] = weights
        uniform[members] = weights.mean()
        oracle[members[np.argsort(centered[members])]] = np.sort(weights)[::-1]
    if np.ptp([r.sum() for r in (reductions, uniform, oracle)]) > CHECK_TOL:
        raise ValueError("Uniform or oracle lost exact weight mass")
    delta, uniform_delta, oracle_delta = [
        float(-centered @ d / denominator) for d in (reductions, uniform, oracle)
    ]
    errors = []
    for d, observed in zip(
        (reductions, uniform, oracle), (delta, uniform_delta, oracle_delta), strict=True
    ):
        real = (1 - d) @ (centered + baseline) / (1 - d).sum() - baseline
        errors.append(abs(float(real) - observed))
    bound = hard_bound(centered[ix], n)
    for expected in prior:
        if (
            len(ix) != expected["covered_tiles"]
            or abs(baseline - expected["baseline"]) > CHECK_TOL
            or abs(bound - expected["hard_deletion_upper_bound"]) > CHECK_TOL
            or bool(baseline < 0 <= baseline + bound)
            != expected["hard_deletion_can_cross"]
        ):
            raise ValueError("The archived E81/E92 deletion bound or coverage changed")
    if (
        max(errors) > CHECK_TOL
        or delta > oracle_delta + TAIL_TOL
        or oracle_delta > bound + TAIL_TOL
    ):
        raise ValueError("Full-bag score arithmetic or deletion bound failed")
    iid = sum(field["iid_numerator"] for field in result) / denominator
    nulls = {
        "iid": {
            "assignments": DRAWS,
            "upper_tail_plus_one": float(
                (1 + np.count_nonzero(iid >= delta - TAIL_TOL)) / (DRAWS + 1)
            ),
            "q025_q50_q975": np.quantile(iid, (0.025, 0.5, 0.975)).tolist(),
        },
    }
    for name in ("translations", "reflections"):
        first, second = [f["spatial_numerators"][name] for f in result]
        null = (first[:, None] + second[None, :]) / denominator
        if abs(null[0, 0] - delta) > CHECK_TOL or null.max() > bound + CHECK_TOL:
            raise ValueError("Spatial identity or exact hard bound disagree")
        nulls[name] = {
            "assignments": null.size,
            "upper_tail": float(np.mean(null >= delta - TAIL_TOL)),
            "q025_q50_q975": np.quantile(null, (0.025, 0.5, 0.975)).tolist(),
            "maximum": float(null.max()),
            "adjacent_weight_difference_relative_to_iid_medians": [
                f["adjacency"][name] for f in result
            ],
        }
    return {
        "role": spec["role"],
        "baseline": baseline,
        "bag_tiles": n,
        "covered_tiles": len(ix),
        "mean_posteriors_within_fields": [
            2 * f["mass"] / len(f["indices"]) for f in result
        ],
        "downweight_mass": mass,
        "delta": delta,
        "uniform_delta": uniform_delta,
        "location_excess_delta": delta - uniform_delta,
        "same_mass_oracle_delta": oracle_delta,
        "new_score": baseline + delta,
        "sign_crossed": bool((baseline < 0) != (baseline + delta < 0)),
        "hard_deletion_upper_bound": bound,
        "hard_deletion_can_cross": bool(baseline < 0 <= baseline + bound),
        "location_flag": bool(
            spec["role"] == "case"
            and delta > 0
            and delta > uniform_delta
            and max(
                nulls[name]["upper_tail"] for name in ("translations", "reflections")
            )
            <= 0.05
        ),
        "nulls": nulls,
        "numeric_verification": {
            "direct_full_bag_error": max(errors),
            "identity_integration_max_error": max(
                field["identity_error"] for field in result
            ),
            "six_selected_shifts_and_eight_no_wrap_max_weight_error": max(
                field["alternate_spatial_weight_error"] for field in result
            ),
        },
    }


def run(args):
    started = perf_counter()
    checked(args.protocol, PROTOCOL_SHA)
    checked(Path(__file__).with_name("audit_l2_spatial_mask_null.py"), E92_WORKER_SHA)
    e92 = json.loads(checked(args.e92_result, E92_RESULT_SHA))["e81"]["slide_results"]
    fields = {
        row["field"]: row
        for row in json.loads(
            checked(args.e81 / "registered/ready-manifest.json", REGISTERED)
        )["fields"]
    }
    packet, _ = load_experiment(args.e81, "e81")
    pairs = json.loads(
        checked(args.e81 / "joined/bags-receipt.private.json", PAIR_RECEIPT_SHA)
    )
    infer = json.loads(checked(args.inference, args.inference_sha256))
    lookup = {row["field"]: row for row in infer["fields"]}
    if (
        infer["experiment"] != "E108"
        or infer["fields_sha256"] != REGISTERED
        or infer["protocol_sha256"] != PROTOCOL_SHA
        or infer["channel"] != 3
        or infer["channel_name"] != "inflam"
        or infer["threads"] != 4
        or infer["inferences"] != 108
        or infer["posterior_spacing_um"] != 0.5
        or infer["tf_devices"] != ["CPU"]
        or not infer["e89_same_forward_first_field"]["bit_exact"]
        or len(lookup) != len(infer["fields"])
        or len(lookup) != 12
        or set(lookup) != set(fields)
    ):
        raise ValueError("Require the complete sealed E108 CPU inference")
    rng = np.random.default_rng(SEED)
    records, paired = [], {}
    for spec in packet:
        alias = spec["alias"]
        reference = [row for row in e92 if row["alias"] == alias]
        if len(reference) != 2 or spec["role"] != pairs[alias]["role"]:
            raise ValueError("Frozen E81/E92 slide roles or references changed")
        row = run_slide(spec, fields, lookup, args.inference.parent, rng, reference)
        pair = pairs[alias]["pair"]
        records.append({"pair": pair, **row})
        paired.setdefault(pair, {})[row["role"]] = row
    if (
        len(records) != 6
        or sum(row["bag_tiles"] for row in records) != 51_372
        or sum(row["covered_tiles"] for row in records) != 293
        or len(paired) != 3
        or any(set(p) != {"case", "control"} for p in paired.values())
    ):
        raise ValueError(
            "E108 did not reproduce exactly six original full bags and 293 footprints"
        )
    comparison = [
        {
            "pair": name,
            "miss_minus_control_delta": p["case"]["delta"] - p["control"]["delta"],
            "miss_minus_control_uniform_delta": p["case"]["uniform_delta"]
            - p["control"]["uniform_delta"],
            "miss_minus_control_location_excess": p["case"]["location_excess_delta"]
            - p["control"]["location_excess_delta"],
        }
        for name, p in sorted(paired.items())
    ]
    out = {
        "experiment": "E108",
        "scope": "descriptive_frozen_signed_replay_on_vascular_selected_fields",
        "geometry_sha256": REGISTERED,
        "e81_bag_packet_sha256": LOCKS["e81"]["packet"],
        "inference_sha256": args.inference_sha256,
        "protocol_sha256": PROTOCOL_SHA,
        "e92_result_sha256": E92_RESULT_SHA,
        "e92_analysis_worker_sha256": E92_WORKER_SHA,
        "analysis_worker_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_total_bag_tiles": 51_372,
        "exact_covered_tiles": 293,
        "selected_native_fields": 12,
        "matched_case_pairs": 3,
        "misses_with_location_flag": sum(row["location_flag"] for row in records),
        "sign_changes": sum(row["sign_crossed"] for row in records),
        "any_possible_hard_removal_sign_correction": any(
            row["hard_deletion_can_cross"] for row in records
        ),
        "replay_elapsed_seconds": perf_counter() - started,
        "inference": {
            key: infer[key]
            for key in (
                "channel",
                "channel_name",
                "threads",
                "inferences",
                "elapsed_seconds",
                "peak_rss_bytes",
                "tf_version",
                "posterior_spacing_um",
                "worker_sha256",
                "checkpoint_identifiers",
                "e89_same_forward_first_field",
            )
        },
        "case_results": records,
        "pair_contrasts": comparison,
    }
    with args.output.open("x") as stream:
        json.dump(out, stream, indent=2, sort_keys=True)
        stream.write("\n")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("e81", "e92-result", "inference", "protocol", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--inference-sha256", required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Require new output under an existing directory")
    run(args)


if __name__ == "__main__":
    main()
