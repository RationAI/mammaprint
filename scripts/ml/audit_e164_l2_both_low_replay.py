"""Replay a fixed same-cell TMEseg both-low weight on the exact E81 archived bags."""

import argparse
import os
from io import BytesIO
from pathlib import Path

import numpy as np

from scripts.ml.audit_e113_exact_mask_pairs import overlap_sum
from scripts.ml.audit_e161_tiger_held_regions import digest, write_json
from scripts.ml.audit_l2_spatial_mask_null import (
    CHECK_TOL,
    LOCKS,
    checked,
    integrator,
    load_case,
    load_experiment,
    spatial_assignments,
)
from scripts.preprocessing.acquire_e161_tiger_roi_pairs import load_pinned


LOCK_SHA = "e105ea5489ebf56fe379ef946fe97562934cbb4a601923b4611947e80354f0a5"


def field_geometry(xy, field, archived, compartment, plan):
    pitch = np.asarray(field["l2_mpp"])
    origin = np.asarray(field["core_origin_um"])
    spacing = plan["registered_model_spacing_um"]
    extent = plan["original_L2_tile_extent_px"]
    grid = plan["registered_field_grid_px"]
    if not (
        pitch.shape == (2,)
        and np.all(pitch > 0)
        and field["model_spacing_um"] == spacing
        and np.array_equal(origin, np.asarray(field["center_um"]) - grid * spacing / 2)
    ):
        raise ValueError("Frozen E81 field scale or core origin disagrees")
    low, high = (
        (xy * pitch - origin) / spacing,
        ((xy + extent) * pitch - origin) / spacing,
    )
    order = np.flatnonzero(((low >= 0) & (high <= grid)).all(axis=1))
    order = order[np.lexsort((xy[order, 1], xy[order, 0]))]
    archived_xy = [
        (int(r["x"]), int(r["y"])) for r in archived if r["field_id"] == field["field"]
    ]
    by_xy = {
        (int(r["x"]), int(r["y"])): r
        for r in compartment
        if r["field_id"] == field["field"]
    }
    if (
        not len(order)
        or list(map(tuple, xy[order])) != sorted(archived_xy)
        or sorted(archived_xy) != sorted(by_xy)
    ):
        raise ValueError("Original E81 and E89 eligible coordinates differ")
    return {
        "index": order,
        "low": low[order],
        "high": high[order],
        "original_e89_means": np.array(
            [
                [float(by_xy[tuple(pt)][c]) for c in ("stroma", "tumor")]
                for pt in xy[order]
            ]
        ),
        "tile_side_um_xy": (pitch * extent).tolist(),
    }


def preflight(args, lock):
    p = lock["inputs"]
    geo = lock["geometry"]
    if any(f.is_symlink() or f.stat().st_mode & 0o077 for f in (args.e81, args.e89)):
        raise ValueError("Both original roots must retain owner-only directories")
    if (
        LOCKS["e81"]["packet"] != p["e81_bag_geometry_packet_sha256"]
        or LOCKS["e89"]["packet"] != p["e89_same_bags_compartment_footprints_sha256"]
        or LOCKS["e89"]["posteriors"] != p["e89_tumor_stroma_manifest_sha256"]
    ):
        raise ValueError("Original geometry helper changed its source locks")
    repo = Path(__file__).resolve().parents[2]
    outputs = repo / "outputs/mask-error-driven-loop-20261205"
    for path, key in (
        (
            Path(__file__).with_name("audit_l2_spatial_mask_null.py"),
            "e92_spatial_geometry_worker_sha256",
        ),
        (
            Path(__file__).with_name("audit_e113_exact_mask_pairs.py"),
            "e113_exact_fractional_cell_worker_sha256",
        ),
        (
            outputs / "e162-tiger-blinded-region-join.json",
            "e162_hypothesis_source_sha256",
        ),
        (args.e89 / "infer.py", "e89_original_inference_worker_sha256"),
        (args.e89 / "independent-receipt.json", "e89_independent_results_sha256"),
    ):
        if digest(path) != p[key]:
            raise ValueError(f"Sealed prior analysis diverged: {path.name}")
    registered = load_pinned(
        args.e81 / "registered/ready-manifest.json", p["e81_native_registration_sha256"]
    )
    lookup = {field["field"]: field for field in registered["fields"]}
    recorded = load_pinned(
        args.e89 / "posteriors/manifest.json", p["e89_tumor_stroma_manifest_sha256"]
    )
    if (
        recorded["fields_sha256"] != p["e81_native_registration_sha256"]
        or recorded["worker_sha256"] != p["e89_original_inference_worker_sha256"]
        or recorded["inferences"] != 108
        or list(lookup) != [x["field"] for x in recorded["fields"]]
        or len(lookup) != len(recorded["fields"])
        or len(lookup) != geo["original_fields"]
    ):
        raise ValueError("Exact E89 native grid and worker do not reconcile with E81")
    maps = {}
    for row in recorded["fields"]:
        field = row["field"]
        path = args.e89 / "posteriors" / f"{field}-stroma-tumor.npz"
        if (
            path != Path(row["posterior_path"])
            or path.is_symlink()
            or not path.stat().st_size
        ):
            raise ValueError("Missing sealed E89 posterior")
        maps[field] = (path, row["posterior_sha256"])
    cases, saved_e81 = load_experiment(args.e81, "e81")
    previous, saved_e89 = load_experiment(args.e89, "e89")
    pairing = load_pinned(
        args.e81 / "joined/bags-receipt.private.json", p["e81_matched_pairs_sha256"]
    )
    prior = load_pinned(
        args.e81 / "replay/report.json", p["e81_reference_hard_bounds_sha256"]
    )
    before = {x["alias"]: x for x in prior["hard_bounds"]}
    cases_with_fields = []
    for cur, old in zip(cases, previous, strict=True):
        alias = cur["alias"]
        keys = ("alias", "bag_path", "bag_sha256", "field_ids", "role")
        if (
            any(cur[k] != old[k] for k in keys)
            or pairing[alias]["role"] != cur["role"]
            or pairing[alias]["bag_path"] != cur["bag_path"]
            or len(cur["field_ids"]) != 2
        ):
            raise ValueError("Archived bag or matched assignment differs")
        xy, z, baseline, label, rows = load_case(cur)
        _, _, _, _, compartments = load_case(old)
        summaries = [saved_e81[alias, arm] for arm in ("q7", "q8")] + [
            saved_e89[alias, arm] for arm in ("stroma", "tumor")
        ]
        if (
            label != 1
            or (baseline < 0) != (cur["role"] == "case")
            or xy.dtype.kind not in "iu"
            or xy.shape != (len(z), 2)
            or len(np.unique(xy, axis=0)) != len(z)
            or not np.isfinite(z).all()
            or abs(z.mean()) > CHECK_TOL
            or baseline != pairing[alias]["baseline_score_replay"]
            or baseline != before[alias]["baseline_score"]
            or any(
                float(s["baseline_score"]) != baseline
                or int(s["bag_tiles"]) != len(z)
                or int(s["covered_tiles"]) != len(rows)
                or s["role"] != cur["role"]
                for s in summaries
            )
        ):
            raise ValueError(
                "Whole-bag archived baseline, role or count failed E81/E89 parity"
            )
        fields = {}
        for field in sorted(cur["field_ids"]):
            if lookup[field]["alias"] != alias:
                raise ValueError("Native field changed slide")
            fields[field] = field_geometry(xy, lookup[field], rows, compartments, geo)
        merged = np.concatenate([g["index"] for g in fields.values()])
        if (
            len(merged) != len(rows)
            or len(np.unique(merged)) != len(rows)
            or len(rows) != len(compartments)
        ):
            raise ValueError("Original CM5 complete footprints are duplicated or lost")
        cases_with_fields.append(
            (
                alias,
                cur["role"],
                pairing[alias]["pair"],
                z,
                baseline,
                fields,
                before[alias],
            )
        )
    if (
        len(cases_with_fields) != geo["original_pooled_bags"]
        or sum(len(c[3]) for c in cases_with_fields) != geo["original_pooled_tiles"]
        or sum(len(f["index"]) for c in cases_with_fields for f in c[5].values())
        != geo["covered_tiles"]
        or sorted(field for c in cases_with_fields for field in c[5]) != sorted(maps)
        or {(c[1], c[2]) for c in cases_with_fields}
        != {(role, pair) for role in ("case", "control") for pair in (1, 2, 3)}
    ):
        raise ValueError("Original frozen six-bag coverage changed")
    return cases_with_fields, maps


def weights_on_field(geometry, archive, lock):
    path, pin = archive
    with np.load(BytesIO(checked(path, pin)), allow_pickle=False) as data:
        if set(data.files) != {"probabilities"}:
            raise ValueError("Unexpected E89 posterior member")
        q = data["probabilities"]
    grid = lock["geometry"]["registered_field_grid_px"]
    if (
        q.shape != (2, grid, grid)
        or q.dtype != np.float32
        or not np.isfinite(q).all()
        or q.min() < 0
        or q.max() > 1
        or np.any(q.sum(axis=0) > 1 + 1e-6)
    ):
        raise ValueError("Not the exact two-channel frozen E89 posterior")
    low, high = geometry["low"], geometry["high"]
    previous = integrator(q)(low, high)
    prior_error = float(np.max(np.abs(previous - geometry["original_e89_means"])))
    if prior_error > CHECK_TOL:
        raise ValueError("E89 class means or registered footprint do not reproduce")
    binary = (q[0] < 0.50) & (q[1] < 0.50)
    fractions = []
    for a, b in zip(low, high, strict=True):
        mass, area = overlap_sum(binary, np.stack((a, b)), tolerance=1e-10)
        fractions.append(mass / area)
    fractions = np.asarray(fractions)
    spatial, error = spatial_assignments(binary[None], low, high, fractions[:, None])
    if (
        np.any((fractions < 0) | (fractions > 1))
        or lock["intervention"]["maximum_weight_loss"] != 0.50
    ):
        raise ValueError("Invalid locked both-low weight")
    return fractions, {k: v[:, :, 0] for k, v in spatial.items()}, prior_error, error


def full_bag_delta(centered, d):
    return float((1 - d) @ centered / (1 - d).sum() - centered.mean())


def bound(centered, all_members, largest):
    direction = -1 if largest else 1
    order = all_members[np.argsort(direction * centered[all_members], kind="stable")][
        ::-1
    ]
    k = np.arange(1, len(order) + 1)
    analytical = -np.cumsum(centered[order]) / (centered.size - k)
    direct = []
    drop = np.zeros(centered.size)
    for idx in order:
        drop[idx] = 1
        direct.append(full_bag_delta(centered, drop))
    error = float(np.max(np.abs(analytical - direct)))
    if error > CHECK_TOL:
        raise ValueError("Exact covered hard-deletion prefix arithmetic disagrees")
    extreme = len(k) and int(np.argmax(analytical if largest else -analytical))
    value = float(analytical[extreme])
    return (value, int(k[extreme]), error) if direction * value < 0 else (0.0, 0, error)


def summaries(values, observed, tolerance, *, plus_one=False):
    tail = int(np.count_nonzero(values >= observed - tolerance))
    return {
        "assignments": values.size,
        "q025_q50_q975": np.quantile(values, (0.025, 0.5, 0.975)).tolist(),
        "upper_tail_fraction": (tail + int(plus_one)) / (values.size + int(plus_one)),
    }


def replay(case, maps, lock, rng):
    alias, role, pair, evidence, baseline, fields, before = case
    z = evidence - evidence.mean()
    d, uniform, oracle = (np.zeros(len(z)) for _ in range(3))
    records = []
    shuffles = []
    spatial_numerators = []
    by_field = []
    max_q_error = 0.0
    max_binary_error = 0.0
    iid = lock["comparisons"]["iid"]
    for field, geom in fields.items():
        ix = geom["index"]
        cover, spatial, q_error, binary_error = weights_on_field(
            geom, maps[field], lock
        )
        max_q_error = max(q_error, max_q_error)
        max_binary_error = max(binary_error, max_binary_error)
        losses = 0.5 * cover
        d[ix] = losses
        uniform[ix] = losses.mean()
        oracle[ix[np.argsort(z[ix], kind="stable")]] = np.sort(losses)[::-1]
        shuffles.append(
            np.array([losses[rng.permutation(len(ix))] for _ in range(iid["draws"])])
        )
        spatial_numerators.append(
            {name: -(values @ z[ix]) for name, values in spatial.items()}
        )
        by_field.append(ix)
        records.append(
            {
                "field": field,
                "complete_L2_tiles": len(ix),
                "tile_side_um_xy": geom["tile_side_um_xy"],
                "both_low_tile_area_fraction_mean": float(cover.mean()),
                "both_low_tile_area_fraction_range": [
                    float(cover.min()),
                    float(cover.max()),
                ],
                "tiles_with_nonzero_both_low_area": int(np.count_nonzero(cover)),
                "tile_equivalent_weight_removed": float(losses.sum()),
                "mean_centered_tile_evidence": float(z[ix].mean()),
                "loss_weighted_mean_centered_evidence": float(
                    losses @ z[ix] / losses.sum()
                )
                if losses.sum()
                else None,
            }
        )
    n = len(z)
    covered = np.concatenate(by_field)
    mass = d.sum()
    denom = n - mass
    observed, flat, best = [float(-z @ item / denom) for item in (d, uniform, oracle)]
    errors = [
        abs(actual - full_bag_delta(z, loss))
        for actual, loss in zip(
            (observed, flat, best), (d, uniform, oracle), strict=True
        )
    ]
    if np.ptp([r.sum() for r in (d, uniform, oracle)]) > CHECK_TOL:
        raise ValueError("Field-uniform or oracle lost matched mass")
    for ix, row in zip(by_field, records, strict=True):
        row["observed_delta_contribution"] = float(-z[ix] @ d[ix] / denom)
        row["field_uniform_delta_contribution"] = float(-z[ix] @ uniform[ix] / denom)
    num = sum(-(sh @ z[ix]) for ix, sh in zip(by_field, shuffles, strict=True))
    null = num / denom
    for k in (0, 1, 47, 1057, iid["draws"] - 1):
        value = np.zeros(n)
        for ix, sh in zip(by_field, shuffles, strict=True):
            value[ix] = sh[k]
            if abs(value[ix].sum() - d[ix].sum()) > CHECK_TOL:
                raise ValueError(
                    "Independent shuffling did not preserve each field mass"
                )
        errors.append(abs(full_bag_delta(z, value) - null[k]))
    spatial = {
        name: (
            spatial_numerators[0][name][:, None] + spatial_numerators[1][name][None, :]
        ).ravel()
        / denom
        for name in spatial_numerators[0]
    }
    up, up_n, e1 = bound(z, covered, True)
    down, down_n, e2 = bound(z, covered, False)
    tol = iid["tail_tolerance"]
    if (
        max(errors) > CHECK_TOL
        or observed > best + tol
        or best > up + tol
        or observed < down - tol
        or abs(up - before["hard_upper_bound_delta"]) > CHECK_TOL
        or before["covered_tiles"] != len(covered)
        or before["oracle_removed_tiles"] != up_n
        or any(
            abs(v[0] - observed) > CHECK_TOL
            or v.max() > best + tol
            or v.min() < down - tol
            for v in spatial.values()
        )
        or abs(sum(f["observed_delta_contribution"] for f in records) - observed)
        > CHECK_TOL
    ):
        raise ValueError(
            "The exact prior hard bounds, whole-bag normalization or controls failed"
        )
    new = baseline + observed
    return {
        "alias": alias,
        "pair": pair,
        "role": role,
        "original_CM5_tiles": n,
        "covered_tiles": len(covered),
        "covered_fraction_of_bag": len(covered) / n,
        "weight_loss_mass_in_tile_equivalents": float(mass),
        "weight_loss_fraction_of_bag": float(mass / n),
        "archived_affine_index": baseline,
        "both_low_index": new,
        "both_low_delta": observed,
        "field_uniform_index": baseline + flat,
        "field_uniform_delta": flat,
        "observed_minus_uniform": observed - flat,
        "same_field_mass_oracle_upward_delta": best,
        "absolute_covered_hard_removal_bounds": {
            "downward_delta": down,
            "upward_delta": up,
            "downward_removed_tiles": down_n,
            "upward_removed_tiles": up_n,
        },
        "can_cross_zero_for_corrected_case_under_upward_bound": bool(
            baseline < 0 <= baseline + up
        ),
        "can_cross_zero_for_introduced_error_under_downward_bound": bool(
            baseline + down < 0 <= baseline
        ),
        "incorrect_positive_label_sign_corrected": bool(baseline < 0 <= new),
        "correct_positive_label_sign_introduced_error": bool(new < 0 <= baseline),
        "uniform_corrected": bool(baseline < 0 <= baseline + flat),
        "uniform_introduced": bool(baseline + flat < 0 <= baseline),
        "field_contributions": records,
        "iid": summaries(null, observed, tol, plus_one=True),
        "spatial_sensitivity": {
            name: summaries(v, observed, tol) for name, v in spatial.items()
        },
        "verification": {
            "all_native_original_channel_means_max_error": max_q_error,
            "both_low_exact_overlap_vs_summed_area_max_error": max_binary_error,
            "weighted_or_hard_deletion_full_bag_max_error": max(max(errors), e1, e2),
        },
    }


def run(args):
    lock = load_pinned(args.lock, LOCK_SHA)
    cases, maps = preflight(args, lock)
    if args.check_only:
        print(
            "Verified 6 exact archived bags, 12 registered fields and 293 full footprints before opening maps."
        )
        return
    if args.output is None:
        raise ValueError("Output is required after the score-independent preflight")
    rng = np.random.default_rng(lock["comparisons"]["iid"]["seed"])
    rows = [replay(case, maps, lock, rng) for case in cases]
    by_pair = []
    for pair in (1, 2, 3):
        (case,) = (r for r in rows if r["pair"] == pair and r["role"] == "case")
        (control,) = (r for r in rows if r["pair"] == pair and r["role"] == "control")
        by_pair.append(
            {
                "pair": pair,
                **{
                    f"miss_minus_control_{metric}": case[metric] - control[metric]
                    for metric in (
                        "both_low_delta",
                        "field_uniform_delta",
                        "observed_minus_uniform",
                    )
                },
            }
        )
    out = {
        "experiment": "E164",
        "analysis_lock_sha256": LOCK_SHA,
        "scope": lock["scope"],
        "covered_original_CM5_tiles": sum(row["covered_tiles"] for row in rows),
        "original_CM5_tiles_in_full_bags": sum(
            row["original_CM5_tiles"] for row in rows
        ),
        "case_results": rows,
        "paired_contrasts": by_pair,
        "summary": {
            "incorrect_signs_corrected": sum(
                row["incorrect_positive_label_sign_corrected"] for row in rows
            ),
            "correct_signs_broken": sum(
                row["correct_positive_label_sign_introduced_error"] for row in rows
            ),
            "uniform_signs_corrected": sum(row["uniform_corrected"] for row in rows),
            "uniform_signs_broken": sum(row["uniform_introduced"] for row in rows),
            "covered_hard_removal_possible_miss_corrections": sum(
                row["can_cross_zero_for_corrected_case_under_upward_bound"]
                for row in rows
            ),
            "covered_hard_removal_could_break_correct_positive": sum(
                row["can_cross_zero_for_introduced_error_under_downward_bound"]
                for row in rows
            ),
        },
        "source_coordinates_PHI_or_probabilities_included": False,
    }
    write_json(args.output, out)
    print(digest(args.output))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "e81", "e89"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--output", type=Path)
    run(parser.parse_args())
