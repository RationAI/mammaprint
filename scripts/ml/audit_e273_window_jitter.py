"""Replay frozen E262 and E271 windows under prespecified boundary perturbations."""

import argparse
import json
from itertools import combinations, product
from pathlib import Path
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import audit_e263_restricted_joint_gates as prior_run


LOCK_SHA = "d809df0aac57f1701dbce6c909f66db877c46a91a2c21f95303da6bbed823c68"
ROUNDING_WORKER_SHA = "efef8c8024b5b2d354520eb6d38ab42daf752b7a149d8a4cee065c839619beab"
RULES = ("full_deletion", "strict_AND", "strict_OR")


def load_inputs(plan, e265_dir, e271_dir):
    root = prior_run.ROOT
    prior = prior_run.prior
    pins = plan["sources_sha256"]
    prior.pinned(Path(prior_run.__file__), pins["E263_frozen_worker"])
    prior.pinned(Path(prior.__file__), pins["E258_original_tile_geometry_worker"])
    lock = prior.read(
        root / "e263-restricted-joint-gates-lock.json", pins["E263_frozen_lock"]
    )
    prior.pinned(
        root / "e263-restricted-joint-gates-results.json",
        pins["E263_original_union_scores"],
    )
    prior.pinned(
        root / "e262-disjoint-fields-results.json",
        pins["E262_original_geometry_result"],
    )
    prior.pinned(
        root / "e267-native-review-quantitative-join.json",
        pins["E267_original_fields_scores"],
    )
    selected = prior.read(
        root / "e271-matched-window-selection.json",
        pins["E271_matched_window_selection"],
    )
    earlier = prior.read(
        root / "e271-matched-window-quantitative-join.json",
        pins["E271_matching_effects"],
    )
    match = prior.read(
        root / "e271-matched-window-review-lock.json", pins["E271_matched_window_lock"]
    )
    assert selected["byte_identical_selection_repeat"]
    assert not selected["mask_score_or_outcome_used_for_control_selection"]
    assert (
        selected["private_alias_mapping_sha256"]
        == pins["E271_private_acquisition_handoff"]
    )
    control = prior.read(
        e271_dir / "acquisition.private.json", pins["E271_private_acquisition_handoff"]
    )
    match_pins = match["locked_sources"]
    assert (
        match_pins["E262_protected_native_geometry_sha256"]
        == lock["source_sha256"]["e262_private_registered_geometry"]
    )
    geometry = prior.read(
        prior_run.E262 / "registered-window-handoff.private.json",
        match_pins["E262_protected_native_geometry_sha256"],
    )
    assert geometry["protected_source_wsi_path"] == control["protected_source_wsi_path"]
    assert geometry["native_l2_spacing_um"] == control["native_l2_spacing_um"]
    native = {}
    source_table = prior_run.same_case_table

    def capture_native(directory, wsi, columns, slide_pin, tile_pin):
        result = source_table(directory, wsi, columns, slide_pin, tile_pin)
        if tuple(columns) == ("tissue_overlap",):
            _, xy, _ = result
            native["xy"] = xy[np.lexsort((xy[:, 1], xy[:, 0]))]
        return result

    with patch.object(prior_run, "same_case_table", side_effect=capture_native):
        (
            matrix,
            weight,
            intercept,
            base,
            ledger,
            categories,
            original_tissue,
            _,
            original_masks,
            _,
            _,
        ) = prior_run.exact_original_ledger(lock)
    coverage = prior.read(
        e265_dir / "coverage-receipt.private.json",
        match_pins["E265_protected_geometry_receipt_sha256"],
    )
    provenance = prior.read(
        prior_run.E262 / "registered-window-provenance.private.json",
        lock["source_sha256"]["e262_private_same_slide_provenance"],
    )
    (ordinal,) = [
        i
        for i, bag_sha in enumerate(
            coverage["original_raw_bag_identity_pins_without_paths"]
        )
        if bag_sha == provenance["same_original_bag_sha256"]
    ]
    assert ordinal == control["selected_private_bag_ordinal"]
    canonical = prior.pinned(
        e265_dir / "exact_mask_geometry_no_outcomes.private.npz",
        match_pins["E265_protected_canonical_lattice_and_tissue_values_sha256"],
    )
    with np.load(canonical, allow_pickle=False) as arrays:
        xy, mpp, tissue, p = [
            arrays[f"p{ordinal}_{key}"] for key in ("xy", "mpp", "tissue", "mask")
        ]
    assert np.array_equal(xy, native["xy"]) and np.array_equal(tissue, original_tissue)
    np.testing.assert_allclose(
        mpp, geometry["native_l2_spacing_um"], rtol=0, atol=1e-10
    )
    epi, cancer = p.T
    or_keep = (epi > 0.50) | (cancer > 0.90)
    and_keep = (epi > 0.50) & (cancer > 0.90)
    assert np.array_equal(
        categories, or_keep.astype("uint8") + and_keep.astype("uint8")
    )
    failures = {
        "full_deletion": np.ones(len(xy), dtype=bool),
        "strict_AND": ~and_keep,
        "strict_OR": ~or_keep,
    }

    mean = matrix.mean(axis=0, dtype="float64")
    unrounded = float(mean @ weight + intercept)
    rebuilt = float(mean.astype("float32").astype("float64") @ weight + intercept)
    baseline_error = abs(base - rebuilt)
    projected = matrix @ weight
    centered = projected - projected.mean()
    ledger_error = float(np.max(np.abs(centered - ledger)))
    assert base < 0 and max(baseline_error, ledger_error) <= prior_run.TOL
    rounding = prior.load_worker(
        prior.E221, ROUNDING_WORKER_SHA, "e273_float32_bound"
    ).numeric_bound_fp32(matrix, weight, intercept)
    context = (matrix, weight, intercept, base, unrounded, centered, rounding)
    boxes = {
        f"original-{name}": np.asarray(
            geometry["windows"][f"window-{name}"]["physical_xyxy_um"]
        )
        for name in ("A", "B")
    } | {
        f"control-{name}": np.asarray(control["windows"][name]["physical_xyxy_um"])
        for name in ("A", "B")
    }
    return (
        xy,
        mpp,
        context,
        failures,
        boxes,
        original_masks,
        earlier,
        baseline_error,
        ledger_error,
    )


def contained(tile_lo, tile_hi, box):
    tolerance = prior_run.prior.GEOMETRY_TOL
    return ((tile_lo >= box[:2] - tolerance) & (tile_hi <= box[2:] + tolerance)).all(
        axis=1
    )


def no_overlap(a, b):
    overlap = np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
    return bool(np.any(overlap <= prior_run.prior.GEOMETRY_TOL))


def stored_effect_error(scored, previous):
    assert scored["rows_removed"] == previous["rows_removed"]
    assert (
        scored["crossed_from_negative_to_nonnegative"]
        == previous["crossed_from_negative_to_nonnegative"]
    )
    return abs(scored["fixed_head_index_shift"] - previous["fixed_head_index_shift"])


def examine(plan, inputs):
    (
        xy,
        mpp,
        context,
        failures,
        boxes,
        original_masks,
        earlier,
        baseline_error,
        ledger_error,
    ) = inputs
    prior = prior_run.prior
    translation = plan["common_translation"]
    width = translation["field_width_micrometers"]
    native_stride = np.asarray(translation["original_tile_lattice_step_pixels"])
    tile_width = np.asarray(translation["complete_footprint_native_level2_size_pixels"])
    assert (native_stride == prior.STRIDE).all() and (
        tile_width == prior.FOOTPRINT
    ).all()
    lattice = prior.Lattice(xy, mpp)
    tile_lo, tile_hi = xy * mpp, (xy + tile_width) * mpp
    canvas_lo, canvas_hi = tile_lo.min(axis=0), tile_hi.max(axis=0)
    anchors = lattice.candidates(width)[0]
    original_candidate_center_rows = {
        tuple(row): int(index)
        for row, index in zip(xy[anchors] + tile_width // 2, anchors, strict=True)
    }
    centers = {role: (box[:2] + box[2:]) * 0.5 for role, box in boxes.items()}
    center_native = {
        role: np.rint(center / mpp).astype("int64") for role, center in centers.items()
    }
    for role, box in boxes.items():
        np.testing.assert_allclose(box[2:] - box[:2], width, rtol=0, atol=1e-8)
        np.testing.assert_allclose(
            centers[role], center_native[role] * mpp, rtol=0, atol=1e-8
        )
        assert tuple(center_native[role]) in original_candidate_center_rows
    assert all(no_overlap(a, b) for a, b in combinations(boxes.values(), 2))
    zero = {role: contained(tile_lo, tile_hi, box) for role, box in boxes.items()}
    for name, old in zip(("original-A", "original-B"), original_masks, strict=True):
        assert np.array_equal(zero[name], old)
    pairs = translation["window_pairs"]
    score_cache = {}

    def score(mask):
        key = np.packbits(mask).tobytes()
        if key not in score_cache:
            if mask.any():
                delta, crossed, parity = prior_run.direct_fixed(mask, context)
            else:
                delta, crossed, parity = 0.0, False, 0.0
            score_cache[key] = {
                "rows_removed": int(mask.sum()),
                "fixed_head_index_shift": delta,
                "crossed_from_negative_to_nonnegative": crossed,
                "direct_affine_parity_error": parity,
            }
        return score_cache[key]

    def score_three(a, b):
        assert not np.any(a & b)
        subsets = {"A": a, "B": b, "union": a | b}
        return {
            part: {rule: score(mask & failures[rule]) for rule in RULES}
            for part, mask in subsets.items()
        }

    identity_error = 0.0
    for group, (left, right) in pairs.items():
        label = "original" if group == "original" else "control"
        scores = score_three(zero[left], zero[right])
        for part, values in scores.items():
            earlier_part = (
                earlier["within_arm_unions"][label]
                if part == "union"
                else earlier["fields"][f"{label}-{part}"]
            )
            for rule, effect in values.items():
                identity_error = max(
                    identity_error,
                    stored_effect_error(effect, earlier_part["interventions"][rule]),
                )
    assert identity_error <= prior_run.TOL

    grids = {}
    for unit, steps in (
        ("native_L2_pixels", np.asarray(translation["native_level2_pixel_units"])),
        ("original_tile_strides", native_stride),
    ):
        perturbed = []
        for dx, dy in product(translation["axis_offsets"], repeat=2):
            offset = np.asarray([dx, dy]) * steps
            delta_um = np.tile(offset * mpp, 2)
            windows = {}
            for role, box in boxes.items():
                moved = box + delta_um
                if np.any(moved[:2] < canvas_lo - prior.GEOMETRY_TOL) or np.any(
                    moved[2:] > canvas_hi + prior.GEOMETRY_TOL
                ):
                    windows[role] = (moved, None, "outside_original_tile_canvas")
                    continue
                mask = contained(tile_lo, tile_hi, moved)
                if unit == "original_tile_strides":
                    anchor = original_candidate_center_rows.get(
                        tuple(center_native[role] + offset)
                    )
                    if anchor is None:
                        windows[role] = (
                            moved,
                            None,
                            "missing_original_occupied_candidate_anchor",
                        )
                        continue
                    assert np.array_equal(
                        mask, lattice.direct_membership(anchor, width)
                    )
                if not mask.any():
                    windows[role] = (moved, None, "no_complete_footprints")
                else:
                    windows[role] = (moved, mask, None)

            outcomes = {}
            for group, (left, right) in pairs.items():
                a, b = windows[left], windows[right]
                exclusions = [reason for reason in (a[2], b[2]) if reason]
                if not no_overlap(a[0], b[0]):
                    exclusions.append("positive_area_window_overlap")
                if exclusions:
                    outcomes[group] = {"eligible": False, "exclusions": exclusions}
                    continue
                assert a[1] is not None and b[1] is not None
                assert not np.any(a[1] & b[1])
                outcomes[group] = {
                    "eligible": True,
                    "changed_whole_rows_symmetric_difference_to_zero": {
                        "A": int(np.count_nonzero(a[1] ^ zero[left])),
                        "B": int(np.count_nonzero(b[1] ^ zero[right])),
                        "union": int(
                            np.count_nonzero((a[1] | b[1]) ^ (zero[left] | zero[right]))
                        ),
                    },
                    "effects": score_three(a[1], b[1]),
                }
            perturbed.append({"offset_xy": [dx, dy], "pair_results": outcomes})
        grids[unit] = {
            "step_micrometers_xy": (steps * mpp).tolist(),
            "results": perturbed,
        }

    edges = {}
    for depth in plan["secondary_edge_analysis"]["depth_tile_strides"]:
        inward = depth * native_stride * mpp
        inner = {
            name: contained(tile_lo, tile_hi, bounds + np.r_[inward, -inward])
            for name, bounds in boxes.items()
        }
        assert all(not np.any(inner[name] & ~zero[name]) for name in boxes)
        outer = {name: zero[name] & ~inner[name] for name in boxes}
        edges[str(depth)] = {
            group: {
                "inner": score_three(inner[left], inner[right]),
                "outer": score_three(outer[left], outer[right]),
            }
            for group, (left, right) in pairs.items()
        }

    distances = {
        role: (((xy + tile_width // 2 - center_native[role]) * mpp) ** 2).sum(axis=1)
        for role in boxes
    }
    doses = {}
    for rule in RULES:
        by_role = {role: zero[role] & failures[rule] for role in boxes}
        fixed_subsets = {}
        counts = {}
        for part in ("A", "B"):
            roles = (f"original-{part}", f"control-{part}")
            k = min(int(by_role[role].sum()) for role in roles)
            counts[part] = k
            for role in roles:
                eligible = np.flatnonzero(by_role[role])
                order = np.lexsort((eligible, distances[role][eligible]))
                fixed = np.zeros(len(xy), dtype=bool)
                fixed[eligible[order[:k]]] = True
                assert int(fixed.sum()) == k and not np.any(fixed & ~by_role[role])
                fixed_subsets[role] = fixed
        doses[rule] = {
            "matched_rows_by_field": counts,
            "effects": {
                group: {
                    "A": score(fixed_subsets[left]),
                    "B": score(fixed_subsets[right]),
                    "union": score(fixed_subsets[left] | fixed_subsets[right]),
                }
                for group, (left, right) in pairs.items()
            },
        }

    return {
        "experiment": plan["experiment"],
        "lock_sha256": LOCK_SHA,
        "scope": plan["scope"],
        "zero_geometry_and_effects_match_E271": True,
        "zero_E271_shift_maximum_absolute_error": identity_error,
        "original_head_baseline_replay_absolute_error": baseline_error,
        "maximum_centered_ledger_error": ledger_error,
        "maximum_tested_direct_affine_parity_error": max(
            row["direct_affine_parity_error"] for row in score_cache.values()
        ),
        "number_unique_frozen_intervention_memberships_scored": len(score_cache),
        "common_translation": grids,
        "zero_offset_edge_decomposition": edges,
        "zero_offset_matched_gate_dose": doses,
        "new_images_opened": 0,
        "new_data_transfers": 0,
        "new_model_fits": 0,
        "held_test_rows": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e265-dir", type=Path, required=True)
    parser.add_argument("--e271-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = prior_run.prior.read(
        prior_run.ROOT / "e273-window-jitter-lock.json", LOCK_SHA
    )
    with threadpool_limits(limits=2, user_api="blas"):
        result = examine(plan, load_inputs(plan, args.e265_dir, args.e271_dir))
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
