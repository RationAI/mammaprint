"""Inventory exact disjoint native CM5 matches before localized blinded review."""

import argparse
import io
import math
import os
from pathlib import Path

import audit_e428_blinded_he_cm5_join as archive
import numpy as np


LOCK_SHA = "35991c715348c31481f978cb6237a517d41a66e829d7f22e63bc7b36cb3707e3"
SIDE = 896
PHASES = (0, 250)
MISSES = ("E280", "E285")
PRIVATE_ROLES = {
    "original-A": "miss_original", "original-B": "miss_original",
    "control-A": "miss_geometry", "control-B": "miss_geometry",
    "low_epithelial_target": "correct_low_epi",
    "high_epithelial_comparator": "correct_high_epi",
}


def original_cases(args, pins):
    original = archive.load(args.roster, pins["e418_original_roster"], protected=True)
    require = archive.require
    require(original["experiment"] == "E418" and len(original["cases"]) == 4,
            "The original exact four-case roster changed")
    protected_windows = {
        case: archive.load(path, pins[key], protected=True)["protected_windows"]
        for case, path, key in (
            ("E280", args.e280, "e280_protected_windows"), ("E285", args.e285, "e285_protected_windows"),
        )
    }
    correct = archive.load(args.e300, pins["e300_correct_requests"], protected=True)["matched_control_requests"]
    control_lock = archive.load(args.public / "e296-matched-oof-control-replay-lock.json", pins["e296_correct_lock"])
    mloc = archive.load(args.public / "e378-positive-spatial-disagreement-lock.json", pins["e378_original_lock"])
    cloc = archive.load(args.public / "e305-registered-control-field-effects-lock.json", pins["e305_original_lock"])
    require(
        mloc["experiment"] == "E378" and "500 µm" in mloc["spatial_conditioning"]
        and "shifted by +250 µm" in mloc["spatial_conditioning"]
        and cloc["source_sha256"]["e296_lock"] == pins["e296_correct_lock"]
        and cloc["source_sha256"]["e300_window_request"] == pins["e300_correct_requests"]
        and control_lock["inputs_sha256"]["geometry"] == pins["e295_original_correct_geometry"],
        "Original E378 spatial and E305 band provenance cannot be replayed",
    )
    e265 = io.BytesIO(archive.load_bytes(args.e265, pins["e265_original_miss_geometry"], protected=True))
    e295 = io.BytesIO(archive.load_bytes(args.e295, pins["e295_original_correct_geometry"], protected=True))
    results = {}
    with np.load(e265, allow_pickle=False) as misses, np.load(e295, allow_pickle=False) as corrects:
        for case in MISSES:
            row = original["cases"][case]
            row_key = f"p{row['original_case_ordinal']}"
            require(row["original_mask_geometry_sha256"] == pins["e265_original_miss_geometry"],
                    "Original missed-case tissue/mask geometry lineage differs")
            data = [misses[f"{row_key}_{key}"] for key in ("xy", "mpp", "tissue", "mask")]
            origins = {
                name: np.asarray(value["physical_xyxy_um"][:2])
                for name, value in protected_windows[case].items()
            }
            results[case] = (row, data, origins)
        for source, freeze in zip(correct, control_lock["controls"], strict=True):
            case = f"E305-control-for-{freeze['anchor']}"
            row = original["cases"][case]
            row_key = freeze["phase_key"]
            require(
                row["original_case_slot"] == source["control_slot"]
                and row["original_mask_geometry_sha256"] == pins["e295_original_correct_geometry"],
                "Original correctly scored case order or tissue/mask geometry lineage differs",
            )
            data = [corrects[f"{row_key}_{key}"] for key in (
                "xy", "mpp", "original_tissue_overlap", "production_masks",
            )]
            origins = {
                item["role"]: np.asarray(item["protected_native_l2_continuous_bounds_xyxy"][:2]) * data[1]
                for item in source["fields"]
            }
            results[case] = (row, data, origins)
    return results


def get_original_field(args, spec, case_source, native):
    require = archive.require
    role = spec["field"]
    case, arrays, origins = case_source
    xy, pitch, tissue, masks = arrays
    (field,) = [row for row in case["fields"] if row["field"] == role]
    required = np.asarray(field["required_grid_aligned_l0_xyxy"])
    pos = np.asarray(field["complete_original_tile_rows"])
    extent = np.asarray(field["original_continuous_l2_xyxy"]).reshape(2, 2)
    literal = np.flatnonzero(((xy >= extent[0] - 1e-8) & (xy + 224 <= extent[1] + 1e-8)).all(axis=1))
    require(
        np.array_equal(pos, literal) and len(pos) == spec["original_complete_footprints"]
        and required.tolist() == spec["l0_xyxy"] == native["canonical_l0_xyxy"]
        and np.allclose(pitch, 4 * np.asarray(field["native_pitch_um_xy"]), rtol=0, atol=1e-8)
        and np.allclose(origins[role], extent[0] * pitch, atol=1e-8, rtol=0),
        "Exact original full footprints and protected physical window differ",
    )
    name, expected = (spec[key] for key in ("e421_field_file", "e421_field_sha256"))
    raw = archive.load_bytes(args.pre_score / name, expected, protected=True)
    require(raw == archive.load_bytes(args.pre_score_repeat / name, expected, protected=True),
            "Independently archived original pre-score row body differs")
    with np.load(io.BytesIO(raw), allow_pickle=False) as npz:
        coords, original_masks, signed, gates = [npz[key] for key in (
            "xy_l0", "original_mask_scores_epithelial_cancer", "signed", "gates",
        )]
    xy, tissue, masks = xy[pos], tissue[pos], masks[pos]
    high, epithelial = masks[:, 1] > 0.90, masks[:, 0] > 0.50
    flags = np.stack((high, high & ~epithelial, high & epithelial), axis=1)
    require(
        np.array_equal(4 * xy, coords) and np.array_equal(original_masks, masks)
        and np.array_equal(gates[:, 1:4], flags)
        and np.all(coords >= required[:2]) and np.all(coords + SIDE <= required[2:])
        and np.all(np.isfinite(signed)) and np.all((tissue >= 0) & (tissue <= 1))
        and len(set(map(tuple, coords))) == len(coords),
        "Original CM5 score masks or exact native coverage differ",
    )
    return {
        "coords": coords, "tissue": tissue, "cancer": masks[:, 1], "epi": masks[:, 0],
        "center_um": (xy + 112) * pitch, "origin": origins[role],
        "signed": signed, "bag": spec["original_complete_bag_count"], "flags": flags,
        "original_case": spec["case"], "original_role": role,
    }


def exact_pairs(field, cfg, phase):
    coords = field["coords"]
    target = np.flatnonzero(field["flags"][:, 1])
    control = np.flatnonzero(field["flags"][:, 2])
    tissue, cancer = field["tissue"], field["cancer"]
    t_end = np.asarray(cfg["tissue_upper_inclusive"], dtype=tissue.dtype)
    c_end = np.asarray(cfg["cancer_upper_inclusive"], dtype=cancer.dtype)
    t_band = np.searchsorted(t_end, tissue, side="left")
    c_band = np.searchsorted(c_end, cancer, side="left")
    phase_origin = field["origin"] + phase
    block_size = cfg["spatial_block_side_um"]
    blocks = np.floor((field["center_um"] - phase_origin) / block_size).astype(np.int64)
    strata = np.column_stack((t_band, c_band, blocks))
    agreement = (strata[target, None] == strata[None, control]).all(axis=2)
    disjoint = (np.abs(coords[target, None] - coords[None, control]) >= SIDE).any(axis=2)
    rows, cols = np.nonzero(agreement & disjoint)
    pairs = {(int(a), int(b)) for a, b in zip(target[rows], control[cols], strict=True)}

    # Independent ordinal comparison, mathematical floor and explicit half-open
    # rectangle clipping. Build per-stratum lists of comparators and walk target rows.
    by_stratum = {}
    row_keys = []
    for level_t, level_c, center in zip(tissue, cancer, field["center_um"], strict=True):
        bands = sum(level_t > end for end in t_end), sum(level_c > end for end in c_end)
        cell = tuple(math.floor((point - lower) / block_size)
                     for point, lower in zip(center, phase_origin, strict=True))
        row_keys.append((*bands, *cell))
    for row in control:
        by_stratum.setdefault(row_keys[row], []).append(row)
    independent = set()
    for a in target:
        lo = coords[a]
        for b in by_stratum.get(row_keys[a], []):
            hi = coords[b]
            intersection = math.prod(max(0, min(p + SIDE, q + SIDE) - max(p, q))
                                     for p, q in zip(lo, hi, strict=True))
            if intersection == 0:
                independent.add((int(a), int(b)))
    archive.require(np.array_equal(strata, row_keys) and pairs == independent,
                    "Independently enumerated tissue/cancer/spatial matches differ")
    return pairs


def signed_closure(field, archive_effect, selector, miss):
    evidence = field["signed"][selector]
    size = int(field["bag"])
    k = len(evidence)
    count_key = "removed_tiles" if miss else "removed"
    retained_key = "retained_tiles" if miss else "retained"
    signed_mass = math.fsum(evidence)
    independent_singleton_sum = math.fsum(-float(value) / (size - 1) for value in evidence)
    expected = archive_effect["affine_index_shift"]
    archive.require(
        size > k and size > 1 and k == archive_effect[count_key] and size - k == archive_effect[retained_key]
        and abs(-signed_mass / (size - k) - expected) <= 1e-10
        and abs(independent_singleton_sum * (size - 1) / (size - k) - expected) <= 1e-10
        and (not miss or abs(archive_effect["affine_removed_centered_mass"] - signed_mass) <= 1e-9),
        "Singleton signed-effect direction fails closure against historical deletion arithmetic",
    )


def evidence_checks(fields, miss, correct):
    latter = {row["review_pair"]: row for row in correct["controls"]}
    checks = 0
    for (case, role), field in fields.items():
        if case in MISSES:
            historical = miss["results"][case]["results"][role]["direct_fixed_state_removal"]
            signed_closure(field, historical, field["flags"][:, 1], miss=True)
            checks += 1
        else:
            historic = latter[case.split("-for-")[1]]
            checks += 2
            for kind, sel in (("all", np.ones(len(field["signed"]), dtype=bool)), ("high_cancer", field["flags"][:, 0])):
                signed_closure(field, historic["matched_field_removals"][kind]["fields"][role], sel, miss=False)
            if role == "low_epithelial_target":
                signed_closure(field, historic["within_low_epithelial_field"], field["flags"][:, 1], miss=False)
                checks += 1
    archive.require(checks == 18, "Original signed checks did not cover all fixed original roles")
    return checks


def select(field, pairs):
    evidence = field["signed"]
    coords = field["coords"]
    candidates = sorted({a for a, _ in pairs if evidence[a] < 0})
    if not candidates:
        return None
    def priority(i):
        return float(evidence[i]), *coords[i].tolist()

    target = min(candidates, key=priority)
    archive.require(target == sorted(candidates, key=priority)[0], "Exact adverse target tie break differs")
    candidates = sorted(b for a, b in pairs if a == target)
    tc = np.column_stack((field["tissue"], field["cancer"])).astype(np.float64)

    def distance(row):
        x, y = tc[row] - tc[target]
        dx, dy = coords[row] - coords[target]
        return x*x + y*y, int(dx*dx + dy*dy), *coords[row].tolist()

    comparator = min(candidates, key=distance)
    priorities = np.array([distance(row) for row in candidates])
    rank = np.lexsort((priorities[:, 3], priorities[:, 2], priorities[:, 1], priorities[:, 0]))
    archive.require(comparator == candidates[rank[0]], "Independent continuous closest-comparator rank disagrees")
    return target, comparator


def phase_counts(field, pairs):
    target = {i for i, _ in pairs}
    comparator = {j for _, j in pairs}
    return {
        "admissible_pairs": len(pairs), "matchable_targets": len(target),
        "matchable_comparators": len(comparator),
        "adverse_matchable_targets": int(sum(field["signed"][i] < 0 for i in target)),
    }


def record(field, cfg):
    p0, p250 = (exact_pairs(field, cfg, phase) for phase in PHASES)
    selected = select(field, p0)
    evidence = field["signed"]
    gate = field["flags"]
    all_targets = evidence[gate[:, 1]]
    counts = {
        "complete_original_footprints": len(evidence), "targets": int(gate[:, 1].sum()),
        "comparators": int(gate[:, 2].sum()), "adverse_targets_before_matching": int((all_targets < 0).sum()),
        "primary_0": phase_counts(field, p0), "sensitivity_250": phase_counts(field, p250),
        "pair_matches_exactly_in_both_phases": len(p0 & p250),
        "adverse_pair_matches_exactly_in_both_phases": int(sum(evidence[i] < 0 for i, _ in p0 & p250)),
        "any_adverse_target_shared_phases": len({i for i, _ in p0 if evidence[i] < 0}
                                              & {i for i, _ in p250 if evidence[i] < 0}),
        "selected_primary_target_remains_matchable_phase_250":
            selected is not None and any(i == selected[0] for i, _ in p250),
        "selected_primary_pair_survives_phase_250": selected is not None and selected in p250,
        "selected_primary_pair": selected is not None,
    }
    if selected is None:
        return counts, None
    target, comparator = selected
    t, c = [float(evidence[i]) for i in selected]
    b = field["bag"] - 1
    counts["selected_historical_evidence"] = {
        "target_rank_by_adversity_among_all_field_targets": int((all_targets < t).sum()) + 1,
        "target_centered_evidence": t, "comparator_centered_evidence": c,
        "target_singleton_affine_shift": -t / b, "comparator_singleton_affine_shift": -c / b,
        "abs_tissue_score_difference": abs(float(field["tissue"][target]) - float(field["tissue"][comparator])),
        "abs_cancer_score_difference": abs(float(field["cancer"][target]) - float(field["cancer"][comparator])),
        "native_center_distance_pixels": float(np.linalg.norm(field["coords"][target] - field["coords"][comparator])),
    }
    owner = {
        "field_row_indices_private": list(selected),
        "target_native_xyxy_private": [*field["coords"][target].tolist(), *(field["coords"][target] + SIDE).tolist()],
        "comparator_native_xyxy_private": [
            *field["coords"][comparator].tolist(), *(field["coords"][comparator] + SIDE).tolist(),
        ],
    }
    return counts, owner


def distinct_support(rows):
    outcomes = {
        "any_primary_pair": lambda row: row["primary_0"]["admissible_pairs"] > 0,
        "primary_adverse_pair": lambda row: row["selected_primary_pair"],
        "sensitivity_adverse_feasibility": lambda row: row["sensitivity_250"]["adverse_matchable_targets"] > 0,
        "same_field_adverse_feasible_in_both_phases":
            lambda row: row["selected_primary_pair"] and row["sensitivity_250"]["adverse_matchable_targets"] > 0,
        "same_adverse_target_feasible_in_both_phases": lambda row: row["any_adverse_target_shared_phases"] > 0,
        "any_exact_adverse_pair_feasible_in_both_phases":
            lambda row: row["adverse_pair_matches_exactly_in_both_phases"] > 0,
        "selected_target_remains_matchable_in_sensitivity":
            lambda row: row["selected_primary_target_remains_matchable_phase_250"],
        "exact_selected_pair_survives_sensitivity": lambda row: row["selected_primary_pair_survives_phase_250"],
    }
    return {
        name: {"fields": sum(fn(row) for row in rows),
               "distinct_cases": len({row["anonymous_case"] for row in rows if fn(row)})}
        for name, fn in outcomes.items()
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("lock", "public", "e420", "pre_score", "pre_score_repeat", "roster", "e265",
                "e295", "e280", "e285", "e300", "destination", "output"):
        parser.add_argument("--" + arg.replace("_", "-"), type=Path, required=True)
    args = parser.parse_args()
    lock = archive.load(args.lock, LOCK_SHA)
    pins = lock["input_sha256"]
    archive.load_bytes(Path(archive.__file__), pins["e428_worker"])
    archive.load(args.public / "e428-blinded-he-cm5-join.json", pins["e428_result"])
    source, staged, _ = archive.verified_sources(args, pins)
    originals = original_cases(args, pins)
    fields = {
        archive.key(native): get_original_field(args, staged[archive.key(native)], originals[native["case"]], native)
        for _, native in source.values()
    }
    m_hist = archive.load(args.public / "e378-positive-spatial-disagreement.json", pins["e378_original_signed_effects"])
    c_hist = archive.load(args.public / "e305-registered-control-field-effects-results.json", pins["e305_original_signed_effects"])
    checks = evidence_checks(fields, m_hist, c_hist)
    cfg = lock["phase_and_strata"]
    mapping = {case: f"miss_{i}" for i, case in enumerate(MISSES, 1)}
    mapping.update({f"E305-control-for-{case}": f"correct_{i}" for i, case in enumerate(MISSES, 1)})
    out, owner = [], []
    for (case, role), field in sorted(fields.items()):
        row, selected = record(field, cfg)
        out.append({"anonymous_case": mapping[case], "original_field_code": role,
                    "field_role": PRIVATE_ROLES[role], **row})
        if selected:
            owner.append({"case_private": case, "field_private": role, **selected})
    archive.require(len(out) == 12 and len(mapping) == 4, "Expected the original twelve-field, four-case scope")
    archive.private(args.destination.parent, directory=True)
    args.destination.mkdir(mode=0o700)
    private_sha = archive.write(args.destination / "primary-pair-routing.private.json", owner)
    archive.write(args.output, {
        "experiment": "E429", "status": "coordinates_and_original_evidence_feasibility_only",
        "protocol_sha256": LOCK_SHA, "worker_sha256": archive.digest(Path(__file__).read_bytes()),
        "owner_primary_pair_plan_sha256": private_sha,
        "original_registered_signed_effects_reproduced": checks,
        "independent_pair_enumeration_and_selection_verified": True,
        "view_or_learned_model_output_opened": False, "reader_packets_generated": False,
        "fields": out, "overall_support": distinct_support(out),
        "support_by_role": {r: distinct_support([row for row in out if row["field_role"] == r])
                            for r in sorted(set(PRIVATE_ROLES.values()))},
        "support_by_case": {a: distinct_support([row for row in out if row["anonymous_case"] == a])
                            for a in sorted(mapping.values())},
    })


if __name__ == "__main__":
    main()
