"""Freeze native project-field TILseg joins and replay the historic control draws."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.ml import audit_e416_tilseg_native_components as tilseg


LOCK_SHA = "cc7ff6b59a702dfb094443818a990a624c90900e3e0f83b444608b93db5c3baf"
REPORT = Path("outputs/mask-error-driven-loop-20261205")
CELL = 50
SIDE = 896
AREA = SIDE**2
DRAWS = 4096
CHANNELS = tilseg.CLASSES
ARMS = (
    "all",
    "high_cancer",
    "target",
    "high_cancer_high_epithelial",
    "strict_AND_failure",
    "strict_OR_failure",
    "other_strict_AND_failure",
)
CORRECT_FIELD_ROLES = ("low_epithelial_target", "high_epithelial_comparator")


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def pin(path, digest, *, private=False):
    require(
        not path.is_symlink()
        and (not private or path.stat().st_mode & 0o077 == 0)
        and sha(path) == digest,
        f"Input identity differs for {path.name}",
    )
    return path


def read(path, digest, *, private=False):
    return json.loads(pin(path, digest, private=private).read_bytes())


def write(path, data):
    with path.open("x") as output:
        output.write(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")


def states(masks):
    epithelial, cancer = masks.T
    epi, high = epithelial > 0.50, cancer > 0.90
    return np.column_stack(
        (
            np.ones(len(masks), dtype=bool),
            high,
            high & ~epi,
            high & epi,
            ~(high & epi),
            ~(high | epi),
            ~high,
        )
    )


def sample_rows(support, target, bins, rng):
    require(
        not np.any(target & ~support),
        "Target is not inside the exact high-cancer support",
    )
    selection = []
    for band in np.unique(bins[support]):
        rows = np.flatnonzero(support & (bins == band))
        dose = int(target[rows].sum())
        if dose == 0:
            continue
        if dose == len(rows):
            selection.append(np.broadcast_to(rows, (DRAWS, dose)))
        else:
            selection.append(
                np.asarray(
                    [rng.choice(rows, dose, replace=False) for _ in range(DRAWS)]
                )
            )
    out = (
        np.concatenate(selection, axis=1).astype(np.int32)
        if selection
        else np.empty((DRAWS, 0), dtype=np.int32)
    )
    require(
        out.shape == (DRAWS, int(target.sum())) and np.all(support[out]),
        "Original equal-dose draw identities changed",
    )
    return out


def overlap_links(footprints, native_box, side=SIDE):
    """Use integer half-open source-pixel intersections on the global 50 px lattice."""
    xlo, ylo, xhi, yhi = (int(x) for x in native_box)
    require(
        not any(x % CELL for x in native_box),
        "Native box does not preserve slide-origin phase",
    )
    nx, ny = (xhi - xlo) // CELL, (yhi - ylo) // CELL
    pointer = [0]
    cells, weights = [], []
    for x, y in footprints:
        require(
            xlo <= x < x + side <= xhi and ylo <= y < y + side <= yhi,
            "Original full footprint leaves its verified native grid",
        )
        xx = np.arange((x - xlo) // CELL, (x + side - 1 - xlo) // CELL + 1)
        yy = np.arange((y - ylo) // CELL, (y + side - 1 - ylo) // CELL + 1)
        wx = np.minimum(xlo + (xx + 1) * CELL, x + side) - np.maximum(
            xlo + xx * CELL, x
        )
        wy = np.minimum(ylo + (yy + 1) * CELL, y + side) - np.maximum(
            ylo + yy * CELL, y
        )
        exact = (wx[:, None] * wy[None, :]).ravel()
        require(
            exact.sum() == side**2 and np.all(exact > 0),
            "Original source footprint area did not close",
        )
        weights.extend(exact.tolist())
        cells.extend((xx[:, None] * ny + yy).ravel().tolist())
        pointer.append(len(cells))
    require(
        not cells or max(cells) < nx * ny, "Overlap index beyond aligned source extent"
    )
    return (
        np.asarray(pointer, dtype=np.int32),
        np.asarray(cells, dtype=np.int32),
        np.asarray(weights, dtype=np.int16),
    )


def tile_mass(links, status, probability):
    offsets, cells, weights = links
    flat = status.ravel()
    prob = probability.reshape(-1, 3)
    require(
        np.all((flat == tilseg.SCORED) | (flat == tilseg.BLANK))
        and np.isnan(prob[flat == tilseg.BLANK]).all()
        and np.isfinite(prob[flat == tilseg.SCORED]).all(),
        "Full field output has padding, partial cells or scored blanks",
    )
    count = len(offsets) - 1
    valid = flat[cells] == tilseg.SCORED
    row_keys = np.repeat(np.arange(count), np.diff(offsets))
    projected = np.column_stack(
        [
            np.bincount(
                row_keys[valid],
                weights=weights[valid] * prob[cells[valid], i].astype(np.float64),
                minlength=count,
            )
            for i in range(3)
        ]
    )
    support = np.bincount(
        row_keys[valid], weights=weights[valid], minlength=count
    ).astype(np.int64)
    require(
        np.max(np.abs(projected.sum(axis=1) - support), initial=0) <= 2e-6 * AREA
        and np.all((support >= 0) & (support <= AREA)),
        "Projected native support or probability mass invalid",
    )
    return support, projected


def score_summary(rows, support, mass, centered, original_masks=None):
    n = len(rows)
    total = int(support[rows].sum())
    probability = (
        dict(zip(CHANNELS, (mass[rows].sum(axis=0) / total).tolist(), strict=True))
        if total
        else None
    )
    original = (
        (original_masks[rows] * support[rows, None]).sum(axis=0) / total
        if total and original_masks is not None
        else None
    )
    return {
        "original_footprints": n,
        "fully_classified_footprints": int((support[rows] == AREA).sum()),
        "fully_blank_footprints": int((support[rows] == 0).sum()),
        "partly_classified_footprints": int(
            ((support[rows] > 0) & (support[rows] < AREA)).sum()
        ),
        "nominal_l0_footprint_area_px2": n * AREA,
        "classified_l0_area_px2": total,
        "blank_l0_area_px2": n * AREA - total,
        "area_weighted_raw_probability": probability,
        "original_epithelial_and_cancer_on_same_classified_support": list(original)
        if original is not None
        else None,
        "broad_epithelium_minus_original_epithelial_on_same_support": float(
            probability["broad_epithelium"] - original[0]
        )
        if original is not None
        else None,
        "original_centered_signed_mass": float(centered[rows].sum()),
    }


def pair_delta(left, right):
    a, b = (part["area_weighted_raw_probability"] for part in (left, right))
    old_a, old_b = (
        part["original_epithelial_and_cancer_on_same_classified_support"]
        for part in (left, right)
    )
    gap_a, gap_b = (
        part["broad_epithelium_minus_original_epithelial_on_same_support"]
        for part in (left, right)
    )
    return {
        "original_footprints_left_right": [
            p["original_footprints"] for p in (left, right)
        ],
        "classified_l0_area_left_right_px2": [
            p["classified_l0_area_px2"] for p in (left, right)
        ],
        "blank_l0_area_left_right_px2": [p["blank_l0_area_px2"] for p in (left, right)],
        "left_minus_right_raw_probability": {k: a[k] - b[k] for k in CHANNELS}
        if a is not None and b is not None
        else None,
        "left_minus_right_original_epithelial_and_cancer_on_classified_support": [
            x - y for x, y in zip(old_a, old_b, strict=True)
        ]
        if old_a is not None and old_b is not None
        else None,
        "left_minus_right_tilseg_minus_original_epithelial_gap": gap_a - gap_b
        if gap_a is not None and gap_b is not None
        else None,
    }


def grid_continuity(status, probability, linked_cells):
    from scipy import ndimage

    linked = np.zeros(status.size, dtype=bool)
    linked[np.unique(linked_cells)] = True
    linked = linked.reshape(status.shape)
    out = {}
    for key, include in (
        ("whole_aligned_field", np.ones_like(linked)),
        ("whole_native_cells_touching_original_footprint_union", linked),
    ):
        scored = include & (status == tilseg.SCORED)
        blank = include & (status == tilseg.BLANK)
        labels, n = ndimage.label(blank)
        counts = np.bincount(labels.ravel())[1:]
        out[key] = {
            "complete_native_cells": int(include.sum()),
            "scored_native_cells": int(scored.sum()),
            "blank_native_cells": int(blank.sum()),
            "blank_edge_connected_components": int(n),
            "largest_blank_contiguous_component_cells": int(counts.max(initial=0)),
            "descriptive_mean_channel_by_scored_cell": dict(
                zip(
                    CHANNELS,
                    probability[scored].mean(axis=0, dtype=np.float64).tolist(),
                    strict=True,
                )
            )
            if np.any(scored)
            else None,
        }
    return out


def conditional_summary(arms, dose, n_bag, observed):
    # Each tuple is one field's frozen row-index draw matrix and exact footprint data.
    sizes = [draw.shape[1] for draw, _, _, _ in arms]
    require(sum(sizes) == dose and n_bag > dose, "Original conditional dose changed")
    support = sum(area[draw].sum(axis=1) for draw, area, _, _ in arms)
    numerators = sum(mass[draw].sum(axis=1) for draw, _, mass, _ in arms)
    shift = -sum(signed[draw].sum(axis=1) for draw, _, _, signed in arms) / (
        n_bag - dose
    )
    available = support > 0
    scores = numerators[available] / support[available, None]
    keys = CHANNELS
    return {
        "draws": DRAWS,
        "dose_original_footprints_per_draw": dose,
        "nominal_native_area_px2_per_draw": dose * AREA,
        "draws_with_classified_area": int(available.sum()),
        "fully_blank_draws": int((~available).sum()),
        "min_max_classified_area_px2": [int(support.min()), int(support.max())],
        "mean_classified_area_px2": float(support.mean()),
        "mean_probability_among_assessable_draws": dict(
            zip(keys, scores.mean(axis=0).tolist(), strict=True)
        )
        if len(scores)
        else None,
        "central95_probability_among_assessable_draws": {
            k: np.quantile(scores[:, j], [0.025, 0.975]).tolist()
            for j, k in enumerate(keys)
        }
        if len(scores)
        else None,
        "observed_minus_mean_reference": {
            k: float(observed["area_weighted_raw_probability"][k] - scores[:, j].mean())
            for j, k in enumerate(keys)
        }
        if len(scores) and observed["area_weighted_raw_probability"] is not None
        else None,
        "frozen_signed_evidence_simulated_shift_mean": float(shift.mean()),
        "frozen_signed_evidence_central95_shift": np.quantile(
            shift, [0.025, 0.975]
        ).tolist(),
    }


def fixture():
    from scripts.ml import audit_e364_positive_location_disagreement as miss

    boxes = np.array([[112, 121], [114, 125]], dtype=int)
    grid = (100, 100, 250, 250)
    offsets, ids, weight = overlap_links(boxes, grid, side=106)
    for i, (sx, sy) in enumerate(boxes):
        yy, xx = np.indices((106, 106))
        literal = np.bincount(
            ((xx.ravel() + sx - 100) // 50) * 3 + ((yy.ravel() + sy - 100) // 50),
            minlength=9,
        )
        exact = np.zeros(9, dtype=int)
        sl = slice(offsets[i], offsets[i + 1])
        exact[ids[sl]] = weight[sl]
        require(
            np.array_equal(exact, literal),
            "Literal offset native pixel overlap fixture failed",
        )
    status = np.zeros((3, 3), dtype=np.uint8)
    status[0, 0] = tilseg.BLANK
    probs = np.tile([0.75, 0.125, 0.125], (3, 3, 1)).astype(np.float32)
    probs[status == tilseg.BLANK] = np.nan
    area, mass = tile_mass((offsets, ids, weight), status, probs)
    require(
        np.all(area < 106**2) and np.array_equal(mass[:, 0], area * 0.75),
        "No-blank-imputation or native mass fixture failed",
    )
    rng = np.random.default_rng(42)
    kept = sample_rows(
        np.ones(5, dtype=bool),
        np.array([True, False, False, True, False]),
        np.array([0, 0, 0, 1, 1]),
        rng,
    )
    require(
        kept.shape == (DRAWS, 2) and np.all(kept[:, 0] < 3) and np.all(kept[:, 1] >= 3),
        "Fixed per-stratum dose fixture failed",
    )
    old = miss.sample_mass(
        np.arange(5, dtype=float),
        np.ones(5, dtype=bool),
        np.array([True, False, False, True, False]),
        np.array([0, 0, 0, 1, 1]),
        np.random.default_rng(42),
    )
    require(
        np.array_equal(kept.sum(axis=1), old.samples),
        "Original indexed versus value draw sequence differs",
    )
    fixed_draw = (np.arange(DRAWS) % 2).reshape(-1, 1)
    support = np.array([AREA, 0])
    score = np.array([[0.75 * AREA, 0.125 * AREA, 0.125 * AREA], [0, 0, 0]])
    center = np.array([0.05, -0.05])
    observed = score_summary(np.array([0]), support, score, center)
    fixed = conditional_summary([(fixed_draw, support, score, center)], 1, 5, observed)
    require(
        fixed["fully_blank_draws"] == 2048
        and fixed["dose_original_footprints_per_draw"] == 1
        and fixed["mean_probability_among_assessable_draws"]["broad_epithelium"] == 0.75
        and fixed["observed_minus_mean_reference"]["broad_epithelium"] == 0,
        "All-blank conditional draws were imputed or lost their original dose",
    )


def make_field(case, field, xy, mpp, tissue, masks, centered, expected):
    from scripts.ml import audit_e305_registered_control_field_effects as correct

    ids = np.asarray(field["complete_original_tile_rows"], dtype=np.int64)
    lo, hi = np.asarray(field["original_continuous_l2_xyxy"]).reshape(2, 2)
    use = ((xy >= lo - 1e-8) & (xy + 224 <= hi + 1e-8)).all(axis=1)
    require(
        np.array_equal(ids, np.flatnonzero(use))
        and np.issubdtype(xy.dtype, np.integer),
        "Exact original full tile footprint membership differs",
    )
    require(
        np.allclose(
            np.asarray(field["native_pitch_um_xy"]) * 4, mpp, atol=1e-8, rtol=0
        ),
        "E418 L0 pitch no longer matches original L2",
    )
    selected = states(masks[ids])
    require(
        selected.sum(axis=0)[:3].tolist()
        == [
            expected[k]
            for k in (
                "complete_original_tiles",
                "cancer_gt_0p90",
                "cancer_gt_0p90_epithelial_le_0p50",
            )
        ],
        "Original high-cancer and low-epithelial counts changed",
    )
    bins = 4 * correct.band_index(tissue, correct.TISSUE_END) + correct.band_index(
        masks[:, 1], correct.CANCER_END
    )
    bounds = field["required_grid_aligned_l0_xyxy"]
    links = overlap_links(4 * xy[ids], bounds)
    return {
        "case": case,
        "field": field["field"],
        "ids": ids,
        "xy_l0": 4 * xy[ids],
        "gates": selected,
        "original_mask_scores_epithelial_cancer": masks[ids].astype(np.float64),
        "original_centered": centered[ids],
        "bins": bins[ids],
        "links": links,
        "whole_geom": field,
        "n_case_bag_rows": len(xy),
    }


def verify_shift(reference, shift, key):
    tested = (float(shift.mean()), np.quantile(shift, [0.025, 0.975]))
    require(
        np.allclose(tested[0], reference[key], atol=1e-10, rtol=0)
        and np.allclose(
            tested[1], reference["central_95pct_affine_index_shift"], atol=1e-10, rtol=0
        ),
        "Historic conditional signed shift mean or range failed parity",
    )


def missed_cases(args, pins, plan, sources, public):
    from scripts.ml import audit_e305_registered_control_field_effects as correct
    from scripts.ml import audit_e364_positive_location_disagreement as miss
    from scripts.ml import audit_e378_positive_spatial_disagreement as spatial

    selected = read(args.e48_selection, pins["e48_selection"], private=True)
    joined = read(args.e82_signed_bag_join, pins["e82_signed_bag_join"], private=True)[
        "slides"
    ]
    e185 = read(args.e185_lock, pins["e185_membership_lock"], private=True)
    require(
        e185["inputs_sha256"]["E82_bag_join"] == pins["e82_signed_bag_join"],
        "E82 joined signed bag lineage changed",
    )
    fields, historical = [], {}
    with np.load(
        pin(args.e265_geometry, pins["e265_geometry"], private=True), allow_pickle=False
    ) as arrays:
        for case_i, case in enumerate(("E280", "E285")):
            row = plan[case]
            ordinal = row["original_case_ordinal"]
            enrolled = selected[ordinal]
            require(
                enrolled["strong"]
                and enrolled["sign"] == 1
                and enrolled["raw_l2"] < 0
                and row["original_mask_geometry_sha256"] == pins["e265_geometry"],
                "Exact original wrong-sign grouped OOF case changed",
            )
            (signed,) = [t for t in joined if t["alias"] == enrolled["local_id"]]
            xy, pitch, tissue, masks = (
                arrays[f"p{ordinal}_{n}"] for n in ("xy", "mpp", "tissue", "mask")
            )
            with np.load(
                pin(Path(signed["bag_path"]), signed["bag_sha256"], private=True),
                allow_pickle=False,
            ) as bag:
                original_order = np.lexsort(
                    (bag["tile_xy"][:, 1], bag["tile_xy"][:, 0])
                )
                require(
                    np.array_equal(bag["tile_xy"][original_order], xy)
                    and float(bag["baseline_score"]) == enrolled["raw_l2"]
                    and int(bag["label_sign"]) == 1,
                    "Frozen signed bag or original coordinates changed",
                )
                centered = bag["centered_evidence"][original_order]
            stem = miss.CASES[case]
            selected_source = sources[f"{stem}-selection.json"]
            protected = read(
                getattr(args, case.lower()) / "protected.json",
                selected_source["protected_geometry_sha256"],
                private=True,
            )
            hist = sources[f"{stem}-scores.json"]
            old_members = miss.footprints(
                protected["protected_windows"], xy, pitch, hist["fields"], 2000
            )
            original_locations = (xy + 112) * pitch
            bins = 4 * correct.band_index(
                tissue, correct.TISSUE_END
            ) + correct.band_index(masks[:, 1], correct.CANCER_END)
            original, setting = {}, {}
            rosters = {p["field"]: p for p in row["fields"]}
            observed = {p["field"]: p for p in public[case]}
            simulators = {"same_window": np.random.default_rng(36420261206 + case_i)}
            for idx, phase in enumerate((0, 250)):
                simulators[f"phase_{phase}"] = np.random.default_rng(
                    sources["spatial_lock"]["seeds_by_phase_in_E280_E285_order"][idx][
                        case_i
                    ]
                )
            for name in miss.FIELD_ORDER:
                field = make_field(
                    case,
                    rosters[name],
                    xy,
                    pitch,
                    tissue,
                    masks,
                    centered,
                    observed[name],
                )
                ids = field["ids"]
                require(
                    np.array_equal(old_members[name], np.isin(np.arange(len(xy)), ids)),
                    "Independent E364 native lattice vs E418 membership differs",
                )
                gates = field["gates"]
                dose = int(gates[:, 2].sum())
                previous = sources["e364-positive-location-disagreement.json"][
                    "selected_misses"
                ][case]["fields"][name]
                require(
                    dose == previous["exact_disagreement_state"]["removed_tiles"]
                    and abs(
                        -field["original_centered"][gates[:, 2]].sum()
                        / (len(xy) - dose)
                        - previous["exact_disagreement_state"]["affine_index_shift"]
                    )
                    <= 1e-10,
                    "Old exact target dose or signed effect failed parity",
                )
                field["draws"] = {}
                setting[name] = {}
                for tag, rng in simulators.items():
                    code = (
                        bins[ids]
                        if tag == "same_window"
                        else spatial.spatial_codes(
                            original_locations,
                            np.asarray(
                                protected["protected_windows"][name][
                                    "physical_xyxy_um"
                                ][:2]
                            )
                            + int(tag.split("_")[1]),
                            bins,
                        )[ids]
                    )
                    draws = sample_rows(gates[:, 1], gates[:, 2], code, rng)
                    field["draws"][tag] = draws
                    setting[name][tag] = field["original_centered"][draws].sum(axis=1)
                original[name] = field
                fields.append(field)
            names = {name: (name,) for name in miss.FIELD_ORDER} | {
                "original": ("original-A", "original-B"),
                "control": ("control-A", "control-B"),
            }
            historical[case] = {}
            for key, nameset in names.items():
                dose = sum(int(original[name]["gates"][:, 2].sum()) for name in nameset)
                old_kind = "fields" if len(nameset) == 1 else "pair_unions"
                before = sources["e364-positive-location-disagreement.json"][
                    "selected_misses"
                ][case][old_kind][key]
                phases = sources["e378-positive-spatial-disagreement.json"]["results"][
                    case
                ]["results"][key]
                require(
                    dose
                    == before["exact_disagreement_state"]["removed_tiles"]
                    == phases["direct_fixed_state_removal"]["removed_tiles"],
                    "Frozen field/pair removal doses changed",
                )
                expected = {
                    "same_window": before["same_location_equal_dose"],
                    **{
                        f"phase_{phase}": phases["local_spatial_references"][phase]
                        for phase in ("0", "250")
                    },
                }
                for tag in simulators:
                    verify_shift(
                        expected[tag],
                        -sum(setting[name][tag] for name in nameset) / (len(xy) - dose),
                        "sample_mean_affine_index_shift",
                    )
                historical[case][key] = {
                    "roles": nameset,
                    "target_dose": dose,
                    "original_E364": before,
                    "original_E378": phases,
                }
    return fields, historical


def correct_cases(args, plan, sources, public):
    from scripts.ml import audit_e305_registered_control_field_effects as correct

    require(
        correct.ROLES == CORRECT_FIELD_ROLES,
        "Original correct-control role order changed",
    )
    prior = sources["e296-matched-oof-control-replay-lock.json"]
    pins = prior["inputs_sha256"]
    inputs = {
        key: pin(getattr(args, key), pins[key], private=True)
        for key in correct.source.PRIVATE_INPUTS
    }
    control_pin = sources["e305-registered-control-field-effects-lock.json"][
        "source_sha256"
    ]
    transfer = read(args.e296_transport, control_pin["e296_transport"], private=True)[
        "results"
    ]
    request = read(args.e300_request, control_pin["e300_window_request"], private=True)[
        "matched_control_requests"
    ]
    notes = sources["e301-oof-control-blind-he-results.json"]["fields"]
    history = sources["e305-registered-control-field-effects-results.json"]["controls"]
    selected = json.loads(inputs["selection"].read_bytes())["requests"]
    heads = correct.source.verified_heads(inputs, pins)
    fields, historical = [], {}
    with np.load(inputs["geometry"], allow_pickle=False) as arrays:
        for protocol, req, stored, delivered, before in zip(
            prior["controls"], request, selected, transfer, history, strict=True
        ):
            anchor = protocol["anchor"]
            case = f"E305-control-for-{anchor}"
            key = protocol["phase_key"]
            slot = req["control_slot"]
            old_plan = plan[case]
            picked = stored["control_private"]
            ordinal, fold = picked["ordinal"], picked["fold"]
            require(
                before["review_pair"] == stored["anchor"] == delivered["pair"] == anchor
                and old_plan["original_case_slot"] == slot
                and old_plan["original_mask_geometry_sha256"] == pins["geometry"]
                and picked["correct_positive"]
                and picked["strong_positive"]
                and picked["slide_id"] == heads["slides"][ordinal]
                and picked["family"] == heads["families"][ordinal]
                and fold == int(heads["folds"][ordinal]),
                "Exact originally correct held-OOF case differs",
            )
            xy, pitch, tissue, masks = (
                arrays[f"{key}_{n}"]
                for n in ("xy", "mpp", "original_tissue_overlap", "production_masks")
            )
            require(
                len(xy)
                == protocol["expected_rows"]
                == heads["counts"][ordinal]
                == before["original_rows"],
                "Frozen correct-case full bag size mismatch",
            )
            src = pin(
                getattr(args, f"control_{anchor.lower()}"),
                delivered["sha256"],
                private=True,
            )
            require(
                delivered["status"] == "verified_body"
                and delivered["bytes_read"] == protocol["expected_bytes"],
                "Original E296 transfer proof differs",
            )
            bag = correct.source.original_bag(
                src, protocol["expected_bytes"], xy, heads["means"][ordinal]
            )
            raw = bag.raw[bag.order]
            weight, bias = heads["weights"][fold - 1], heads["intercepts"][fold - 1]
            intact, affine = correct.apply_direct(
                np.zeros(len(raw), bool), raw, weight, bias
            )
            require(
                intact >= 0 and abs(intact - heads["original"][ordinal]) <= 1e-10,
                "Original correct held-head parity changed",
            )
            evidence = raw @ weight + bias
            centered = evidence - evidence.mean()
            require(
                abs(evidence.mean() - affine) <= 1e-10,
                "Original correct-case affine center differs",
            )
            membership, codes = correct.reconstruct_fields(
                xy,
                pitch,
                tissue,
                masks,
                req,
                [note for note in notes if note["control_slot"] == slot],
            )
            observed = {p["field"]: p for p in public[case]}
            rosters = {p["field"]: p for p in old_plan["fields"]}
            for name in correct.ROLES:
                field = make_field(
                    case,
                    rosters[name],
                    xy,
                    pitch,
                    tissue,
                    masks,
                    centered,
                    observed[name],
                )
                ids = field["ids"]
                require(
                    np.array_equal(ids, np.flatnonzero(membership[name]["all"])),
                    "E305 lattice and E418 exact complete membership disagree",
                )
                for gate, column in (("all", 0), ("high_cancer", 1)):
                    prev = before["matched_field_removals"][gate]["fields"][name]
                    rows = field["gates"][:, column]
                    require(
                        prev["removed"] == int(rows.sum())
                        and abs(
                            -centered[ids[rows]].sum() / (len(xy) - rows.sum())
                            - prev["affine_index_shift"]
                        )
                        <= 1e-10,
                        "E305 same-field or equal-dose signed effect changed",
                    )
                field["draws"] = {}
                if name == "low_epithelial_target":
                    high, target = field["gates"][:, 1], field["gates"][:, 2]
                    prev = before["within_low_epithelial_field"]
                    n = int(target.sum())
                    require(
                        n == prev["removed"]
                        and abs(
                            -centered[ids[target]].sum() / (len(xy) - n)
                            - prev["affine_index_shift"]
                        )
                        <= 1e-10,
                        "E305 target state signed evidence differs",
                    )
                    draws = sample_rows(
                        high,
                        target,
                        codes[ids],
                        np.random.default_rng(30520261206 + slot),
                    )
                    verify_shift(
                        before["within_field_location_control"],
                        -centered[ids][draws].sum(axis=1) / (len(xy) - n),
                        "mean_affine_index_shift",
                    )
                    field["draws"]["same_window"] = draws
                fields.append(field)
            historical[case] = before
    return fields, historical


def stage(args, lock):
    from scripts.ml import audit_e305_registered_control_field_effects as correct
    from scripts.ml import audit_e364_positive_location_disagreement as miss
    from scripts.ml import audit_e378_positive_spatial_disagreement as spatial

    pins = lock["pins"]
    for key, module in (
        ("e416_worker", tilseg),
        ("e364_worker", miss),
        ("e378_worker", spatial),
        ("e305_worker", correct),
        ("e296_worker", correct.source),
    ):
        pin(Path(module.__file__), pins[key])
    e418 = read(
        REPORT / "e418-tilseg-project-native-feasibility-lock.json", pins["e418_lock"]
    )
    result = read(
        REPORT / "e418-tilseg-project-native-feasibility.json", pins["e418_result"]
    )
    require(
        e418["experiment"] == "E418"
        and result["owner_private_exact_plan_sha256"] == pins["e418_plan"],
        "E418 receipt changed",
    )
    private = read(args.e418_plan, pins["e418_plan"], private=True)["cases"]
    sources = {
        name: read(REPORT / name, digest)
        for name, digest in e418["source_sha256"].items()
    }
    sources["location_lock"] = read(
        REPORT / "e364-positive-location-disagreement-lock.json", pins["e364_lock"]
    )
    sources["spatial_lock"] = read(
        REPORT / "e378-positive-spatial-disagreement-lock.json", pins["e378_lock"]
    )
    fixture()
    missed, miss_context = missed_cases(args, pins, private, sources, result["fields"])
    controls, control_context = correct_cases(args, private, sources, result["fields"])
    fields = missed + controls
    require(
        len(fields) == 12 and len({(f["case"], f["field"]) for f in fields}) == 12,
        "Expected the original twelve disjoint fields",
    )
    args.destination.mkdir(mode=0o700)
    scope_fields = []
    for ordinal, f in enumerate(fields, start=1):
        stem = f"field-{ordinal:02}"
        target = args.destination / f"{stem}.private.npz"
        offsets, cells, weights = f["links"]
        np.savez_compressed(
            target,
            offsets=offsets,
            cells=cells,
            weights=weights,
            xy_l0=f["xy_l0"],
            gates=f["gates"],
            signed=f["original_centered"],
            original_mask_scores_epithelial_cancer=f[
                "original_mask_scores_epithelial_cancer"
            ],
            **{f"draw_{k}": v for k, v in f["draws"].items()},
        )
        geom = f["whole_geom"]
        scope_fields.append(
            {
                "case": f["case"],
                "field": f["field"],
                "e421_field_file": target.name,
                "e421_field_sha256": sha(target),
                "l0_xyxy": geom["required_grid_aligned_l0_xyxy"],
                "e418_source_metadata_sha256": private[f["case"]][
                    "source_metadata_sha256"
                ],
                "e418_original_mask_geometry_sha256": private[f["case"]][
                    "original_mask_geometry_sha256"
                ],
                "e418_private_source_locator": private[f["case"]]["source_locator"],
                "saved_l0_anchor_exists": geom["l0_anchor_path"] is not None,
                "cells_intersect_original_footprints": len(np.unique(cells)),
                "original_complete_bag_count": f["n_case_bag_rows"],
                "original_complete_footprints": len(f["ids"]),
                "frozen_gate_counts": dict(
                    zip(ARMS, f["gates"].sum(axis=0).tolist(), strict=True)
                ),
                "frozen_draw_comparators": {
                    k: v.shape[1] for k, v in f["draws"].items()
                },
            }
        )
    stage_scope = {
        "experiment": "E421",
        "lock_sha256": LOCK_SHA,
        "worker_sha256": sha(Path(__file__)),
        "e418_plan_sha256": pins["e418_plan"],
        "approved_e420_request_plan_sha256": pins["e420_request_plan"],
        "verified_e420_first_receipt_sha256": pins["e420_verified_first_receipt"],
        "fields": scope_fields,
        "historical_signed_context": miss_context | control_context,
    }
    write(args.destination / "scope.private.json", stage_scope)
    counts = {
        case: {
            "fields": sum(f["case"] == case for f in scope_fields),
            "whole_native_50px_cells": sum(
                (f["l0_xyxy"][2] - f["l0_xyxy"][0])
                * (f["l0_xyxy"][3] - f["l0_xyxy"][1])
                // (CELL**2)
                for f in scope_fields
                if f["case"] == case
            ),
            "complete_original_CM5_footprints": sum(
                f["original_complete_footprints"]
                for f in scope_fields
                if f["case"] == case
            ),
            "native_50px_cells_intersect_original_footprint_union": sum(
                f["cells_intersect_original_footprints"]
                for f in scope_fields
                if f["case"] == case
            ),
            "fixed_cancer_high_epi_low_footprints": sum(
                f["frozen_gate_counts"]["target"]
                for f in scope_fields
                if f["case"] == case
            ),
            "frozen_draw_sets": sum(
                len(f["frozen_draw_comparators"])
                for f in scope_fields
                if f["case"] == case
            ),
        }
        for case in sorted(private)
    }
    require(
        sum(c["whole_native_50px_cells"] for c in counts.values())
        == result["whole_native_grid_cells_required"]
        == 330008,
        "Frozen grid count changed",
    )
    return {
        "experiment": "E421",
        "status": "frozen_offline_geometry_and_controls",
        "lock_sha256": LOCK_SHA,
        "scope_sha256": sha(args.destination / "scope.private.json"),
        "worker_sha256": sha(Path(__file__)),
        "case_counts": counts,
        "native_RGB_or_model_opened": False,
        "synthetic_verified_integer_overlap_for_offset_footprints": True,
        "synthetic_verified_blank_area_and_original_equal_dose_draws": True,
        "actual_historical_signed_dose_draws_and_frozen_target_effects_reproduce": True,
        "expected_decoded_rgb_bytes": 330008 * CELL**2 * 3,
    }


def validate_scope(directory, digest, lock):
    staged = read(directory / "scope.private.json", digest, private=True)
    require(
        staged["lock_sha256"] == LOCK_SHA
        and staged["worker_sha256"] == sha(Path(__file__))
        and staged["e418_plan_sha256"] == lock["pins"]["e418_plan"],
        "Staged exact worker/scope binding differs",
    )
    return staged


def validate_handoff(
    path, digest, stage, *, first_only=False, remaining_receipt_sha=None
):
    delivered = read(path, digest, private=True)
    n = 1 if first_only else 12
    require(
        delivered["experiment"] == "E420"
        and delivered["e418_plan_sha256"] == stage["e418_plan_sha256"]
        and delivered["e420_request_plan_sha256"]
        == stage["approved_e420_request_plan_sha256"]
        and len(delivered["fields"]) == n,
        "E420 handoff differs from the verified request plan and required cardinality",
    )
    indexed = {(row["case"], row["field"]): row for row in delivered["fields"]}
    require(
        len(indexed) == n
        and len({row["field_id"] for row in delivered["fields"]}) == n,
        "Canonical delivery contains duplicate field roles or IDs",
    )
    if first_only:
        require(
            remaining_receipt_sha is None
            and digest == stage["verified_e420_first_receipt_sha256"],
            "F01 scout requires its verified receipt and no remaining stage",
        )
        receipts = (delivered,)
    else:
        require(
            remaining_receipt_sha is not None and len(remaining_receipt_sha) == 64,
            "The complete handoff requires an independently verified remaining-stage receipt",
        )
        receipts = (
            read(
                path.parent / "first/receipt.private.json",
                stage["verified_e420_first_receipt_sha256"],
                private=True,
            ),
            read(
                path.parent / "remaining/receipt.private.json",
                remaining_receipt_sha,
                private=True,
            ),
        )
    certified_fields = []
    for (name, ids), receipt in zip(
        (("first", range(1, 2)), ("remaining", range(2, 13))), receipts, strict=False
    ):
        requests = 49 * len(ids)
        counters = receipt["counters"]
        require(
            receipt["experiment"] == "E420"
            and receipt["stage"] == name
            and receipt["status"] == "verified"
            and receipt["e418_plan_sha256"] == stage["e418_plan_sha256"]
            and receipt["e420_request_plan_sha256"]
            == stage["approved_e420_request_plan_sha256"]
            and [r["field_id"] for r in receipt["fields"]] == [f"F{i:02}" for i in ids]
            and counters["attempted_requests"]
            == counters["verified_responses"]
            == receipt["scope"]["requests"]
            == requests
            and 0
            < counters["declared_body_bytes_read"]
            <= receipt["scope"]["compressed_body_cap_bytes"],
            "Canonical stage receipt differs from the accepted transport and field order",
        )
        certified_fields.extend(receipt["fields"])
    require(
        certified_fields == delivered["fields"]
        and (certified_fields[0]["case"], certified_fields[0]["field"])
        == ("E305-control-for-E280", "low_epithelial_target"),
        "Canonical handoff is not an exact concatenation of the separately verified E420 stage rows",
    )
    expected = {(row["case"], row["field"]) for row in stage["fields"]}
    require(
        set(indexed) <= expected,
        "Canonical delivery contains an unplanned native field",
    )
    for original in stage["fields"]:
        key = original["case"], original["field"]
        if key not in indexed:
            continue
        row = indexed[key]
        x0, y0, x1, y1 = original["l0_xyxy"]
        reg = row["registration"]
        require(
            row["canonical_l0_xyxy"] == original["l0_xyxy"]
            and row["canonical_rgb_shape_yx3"] == [y1 - y0, x1 - x0, 3]
            and row["source_metadata_sha256"] == original["e418_source_metadata_sha256"]
            and row["original_mask_geometry_sha256"]
            == original["e418_original_mask_geometry_sha256"]
            and row["source_locator"].removeprefix("/mnt/")
            == original["e418_private_source_locator"].removeprefix("/mnt/")
            and len(row["canonical_rgb_sha256"]) == 64
            and reg["correlation"] >= 0.90
            and reg["max_abs_shift_l2_pixels"] <= 2
            and reg["local_anchor_correlation"] >= 0.90
            and reg["local_anchor_max_abs_shift_l2_pixels"] <= 2
            and (
                not original["saved_l0_anchor_exists"]
                or reg["retained_l0_anchor_verified"]
            ),
            "E420 canonical grid, source or registration proof differs",
        )
    return indexed


def score(args, lock):
    scope = validate_scope(args.private_stage, args.scope_sha256, lock)
    handoff = validate_handoff(
        args.e420_handoff,
        args.e420_handoff_sha256,
        scope,
        remaining_receipt_sha=args.e420_remaining_receipt_sha256,
    )
    cpu_lock = read(args.e416_lock, lock["pins"]["e416_protocol"])
    read(REPORT / "e416-tilseg-native-components.json", lock["pins"]["e416_result"])
    model, runtime = tilseg.load_model(args, cpu_lock)
    args.destination.mkdir(mode=0o700)
    summary = []
    for spec in scope["fields"]:
        source = handoff[spec["case"], spec["field"]]
        pixels = np.load(
            pin(
                Path(source["canonical_rgb_npy_path"]),
                source["canonical_rgb_sha256"],
                private=True,
            ),
            allow_pickle=False,
            mmap_mode="r",
        )
        require(
            pixels.dtype == np.uint8
            and list(pixels.shape) == source["canonical_rgb_shape_yx3"]
            and pixels.flags.c_contiguous,
            "E420 actual canonical RGB is not the frozen array",
        )
        status, scores = tilseg.tile_forward(
            Image.fromarray(pixels), lambda batch: model.predict(batch, verbose=0)
        )
        require(
            np.all((status == tilseg.SCORED) | (status == tilseg.BLANK)),
            "Canonical aligned field produced partial cells",
        )
        filename = spec["e421_field_file"].replace(
            ".private.npz", ".scores.private.npz"
        )
        output = args.destination / filename
        np.savez_compressed(output, status=status, probability=scores)
        summary.append(
            {
                "case": spec["case"],
                "field": spec["field"],
                "file": filename,
                "sha256": sha(output),
                "scored_native_cells": int((status == tilseg.SCORED).sum()),
                "blank_native_cells": int((status == tilseg.BLANK).sum()),
            }
        )
        print(f"Finished exact field {len(summary)} / 12", flush=True)
    write(
        args.destination / "raw-receipt.private.json",
        {
            "experiment": "E421",
            "lock_sha256": LOCK_SHA,
            "scope_sha256": args.scope_sha256,
            "e420_handoff_sha256": args.e420_handoff_sha256,
            "e420_remaining_receipt_sha256": args.e420_remaining_receipt_sha256,
            "worker_sha256": sha(Path(__file__)),
            "fields": summary,
            "runtime": runtime,
            "actual_release_has_no_cleanup": True,
        },
    )


def reduce(args, lock, *, synthetic_only=False):
    scope = validate_scope(args.private_stage, args.scope_sha256, lock)
    received = read(
        args.raw_folder / "raw-receipt.private.json",
        args.raw_receipt_sha256,
        private=True,
    )
    require(
        received["scope_sha256"] == args.scope_sha256
        and received["worker_sha256"] == sha(Path(__file__))
        and received["actual_release_has_no_cleanup"]
        and len(received["fields"]) == 12,
        "Exact raw inference scope changed",
    )
    if synthetic_only:
        require(
            received.get("synthetic_fixture_only_no_rgb_no_model") is True,
            "Synthetic reduction must stay explicitly marked",
        )
    else:
        require(
            "synthetic_fixture_only_no_rgb_no_model" not in received
            and len(received["e420_handoff_sha256"]) == 64
            and len(received["e420_remaining_receipt_sha256"]) == 64,
            "Synthetic fixture cannot be used as learned output",
        )
        replay = read(
            args.raw_repeat / "raw-receipt.private.json",
            args.raw_repeat_receipt_sha256,
            private=True,
        )
        require(
            replay == received
            and args.raw_receipt_sha256 == args.raw_repeat_receipt_sha256
            and args.raw_repeat != args.raw_folder,
            "Two separately executed raw receipts differ",
        )
        for field in received["fields"]:
            pin(args.raw_repeat / field["file"], field["sha256"], private=True)
    fixtures, staged = {}, {}
    for spec, raw in zip(scope["fields"], received["fields"], strict=True):
        case, role = (spec[k] for k in ("case", "field"))
        require((case, role) == (raw["case"], raw["field"]), "Scored order changed")
        with (
            np.load(
                pin(
                    args.private_stage / spec["e421_field_file"],
                    spec["e421_field_sha256"],
                    private=True,
                ),
                allow_pickle=False,
            ) as original,
            np.load(
                pin(args.raw_folder / raw["file"], raw["sha256"], private=True),
                allow_pickle=False,
            ) as scores,
        ):
            x0, y0, x1, y1 = spec["l0_xyxy"]
            status, prob = scores["status"], scores["probability"]
            require(
                status.shape == ((x1 - x0) // CELL, (y1 - y0) // CELL)
                and prob.shape == (*status.shape, 3),
                "Raw score grid changed",
            )
            require(
                raw["scored_native_cells"] == int((status == tilseg.SCORED).sum())
                and raw["blank_native_cells"] == int((status == tilseg.BLANK).sum()),
                "Native field scored and blank accounting differs",
            )
            area, mass = tile_mass(
                tuple(original[k] for k in ("offsets", "cells", "weights")),
                status,
                prob,
            )
            gates, signed = original["gates"], original["signed"]
            old_masks = original["original_mask_scores_epithelial_cancer"]
            arms = {
                name: score_summary(
                    np.flatnonzero(gates[:, i]), area, mass, signed, old_masks
                )
                for i, name in enumerate(ARMS)
            }
            continuity = grid_continuity(status, prob, original["cells"])
            staged[case, role] = (
                area,
                mass,
                signed,
                gates,
                spec["original_complete_bag_count"],
                {k: original[f"draw_{k}"] for k in spec["frozen_draw_comparators"]},
                old_masks,
            )
        fixtures.setdefault(case, {})[role] = {
            "original_field_arms": arms,
            "within_field_target_minus_same_high_cancer_high_epi": pair_delta(
                arms["target"], arms["high_cancer_high_epithelial"]
            ),
            "blank_and_coordinate_continuity": continuity,
            "native_classifier_tiles": {
                k: raw[k] for k in ("scored_native_cells", "blank_native_cells")
            },
        }
    cases = {}
    for case, frozen in scope["historical_signed_context"].items():
        measurements = fixtures[case]
        pure = case in ("E280", "E285")
        if pure:
            comparisons = {}
            for name, history in frozen.items():
                contexts = [staged[case, row] for row in history["roles"]]
                (n_bag,) = {c[4] for c in contexts}
                area, mass, signed, gates = (
                    np.concatenate([c[i] for c in contexts]) for i in range(4)
                )
                old_mask = np.concatenate([c[6] for c in contexts])
                target = score_summary(
                    np.flatnonzero(gates[:, 2]), area, mass, signed, old_mask
                )
                histories = {
                    "same_window": history["original_E364"]["same_location_equal_dose"],
                    **{
                        f"phase_{phase}": history["original_E378"][
                            "local_spatial_references"
                        ][phase]
                        for phase in ("0", "250")
                    },
                }
                drawn = {}
                for tag, old in histories.items():
                    result = conditional_summary(
                        [(c[5][tag], *c[:3]) for c in contexts],
                        history["target_dose"],
                        n_bag,
                        target,
                    )
                    require(
                        abs(
                            result["frozen_signed_evidence_simulated_shift_mean"]
                            - old["sample_mean_affine_index_shift"]
                        )
                        <= 1e-10,
                        "Comparator join changed original signed reference",
                    )
                    drawn[tag] = result
                comparisons[name] = {
                    "fixed_observed_target": target,
                    "frozen_historic_signed_reference": history,
                    "original_fixed_target_deletion_changes_wrong_sign": history[
                        "original_E364"
                    ]["exact_disagreement_state"]["corrects_original_wrong_sign"],
                    "equal_dose_compartment_reference": drawn,
                }
            cases[case] = {
                "isolated_fields": measurements,
                "field_and_within_case_unions": comparisons,
                "paired_fixed_regions_original_minus_geometry_control_target_unequal_dose": {
                    key: pair_delta(
                        comparisons[f"original{key}"]["fixed_observed_target"],
                        comparisons[f"control{key}"]["fixed_observed_target"],
                    )
                    for key in ("", "-A", "-B")
                },
            }
        else:
            row = staged[case, "low_epithelial_target"]
            target = measurements["low_epithelial_target"]["original_field_arms"][
                "target"
            ]
            adjusted = conditional_summary(
                [(row[5]["same_window"], *row[:3])],
                target["original_footprints"],
                row[4],
                target,
            )
            require(
                abs(
                    adjusted["frozen_signed_evidence_simulated_shift_mean"]
                    - frozen["within_field_location_control"]["mean_affine_index_shift"]
                )
                <= 1e-10,
                "Correct-case signed window control changed",
            )
            pair = {}
            for arm in ("all", "high_cancer"):
                left, right = (
                    measurements[name]["original_field_arms"][arm]
                    for name in CORRECT_FIELD_ROLES
                )
                require(
                    left["original_footprints"] == right["original_footprints"],
                    "Original paired assessment changed its exact dose",
                )
                pair[arm] = {
                    "original_matched_count_per_arm": left["original_footprints"],
                    **pair_delta(left, right),
                }
            cases[case] = {
                "isolated_fields": measurements,
                "paired_fixed_fields": pair,
                "same_window_equal_dose_target_reference": adjusted,
                "frozen_original_E305_signed_reference": frozen,
                "original_fixed_target_deletion_introduces_wrong_sign": frozen[
                    "within_low_epithelial_field"
                ]["introduces_wrong_sign"],
            }
    return {
        "experiment": "E421",
        "lock_sha256": LOCK_SHA,
        "actual_scope_sha256": args.scope_sha256,
        "e420_handoff_sha256": received.get("e420_handoff_sha256"),
        "e420_remaining_receipt_sha256": received.get("e420_remaining_receipt_sha256"),
        "four_prespecified_cases": cases,
        "no_blank_probability_imputation_or_redraw": True,
        "all_original_signed_references_closed": True,
        "classifier_labels_are_broad_tissue_only": True,
        "actual_native_two_pass_byte_identity_verified": not synthetic_only,
        "synthetic_fixture_only": synthetic_only,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    phases = parser.add_subparsers(dest="stage", required=True)
    first = phases.add_parser("stage")
    reviewer = phases.add_parser("validate-handoff")
    reviewer.add_argument("--first-only", action="store_true")
    learned = phases.add_parser("score")
    reduction = phases.add_parser("reduce")
    for phase in (reviewer, learned, reduction):
        phase.add_argument("--private-stage", required=True, type=Path)
        phase.add_argument("--scope-sha256", required=True)
    for phase in (reviewer, learned):
        phase.add_argument("--e420-handoff", required=True, type=Path)
        phase.add_argument("--e420-handoff-sha256", required=True)
        phase.add_argument(
            "--e420-remaining-receipt-sha256", required=(phase is learned)
        )
    for obj, names in (
        (
            first,
            (
                "e418-plan",
                "e48-selection",
                "e82-signed-bag-join",
                "e185-lock",
                "e265-geometry",
                "e280",
                "e285",
                "selection",
                "requests",
                "geometry",
                "e14",
                "e105-bank",
                "e105-manifest",
                "e105-fold-audit",
                "roster",
                "e296-transport",
                "e300-request",
                "control-e280",
                "control-e285",
                "destination",
                "output",
            ),
        ),
        (
            learned,
            (
                "e416-lock",
                "e415-lock",
                "e415-probe",
                "e415-transport",
                "e412-receipt",
                "checkpoint",
                "destination",
            ),
        ),
        (reduction, ("raw-folder", "raw-repeat", "output")),
    ):
        for name in names:
            obj.add_argument(f"--{name}", required=True, type=Path)
    reduction.add_argument("--raw-receipt-sha256", required=True)
    reduction.add_argument("--raw-repeat-receipt-sha256", required=True)
    args = parser.parse_args()
    lock = read(args.lock, LOCK_SHA)
    if args.stage == "stage":
        write(args.output, stage(args, lock))
    elif args.stage == "validate-handoff":
        validate_handoff(
            args.e420_handoff,
            args.e420_handoff_sha256,
            validate_scope(args.private_stage, args.scope_sha256, lock),
            first_only=args.first_only,
            remaining_receipt_sha=args.e420_remaining_receipt_sha256,
        )
        print(
            "Verified first-only F01 E420 metadata, not authorized for scoring"
            if args.first_only
            else "Complete E420 canonical metadata matches all twelve E421 frozen fields; no case RGB opened"
        )
    elif args.stage == "score":
        score(args, lock)
    else:
        write(args.output, reduce(args, lock))


if __name__ == "__main__":
    main()
