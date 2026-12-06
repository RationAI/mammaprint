"""Replay the fixed cancer-high, epithelial-low state in E280/E285 xOpat fields."""

import argparse
import json
import math
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import audit_e258_contiguous_adverse_layout as prior
from scripts.ml import audit_e280_matched_oof_fields as historical
from scripts.ml import audit_e305_registered_control_field_effects as location
from scripts.ml.audit_e265_mask_only_localization import apply_direct
from scripts.ml.audit_e296_matched_oof_controls import (
    float32_projection_bound,
    require,
    verify_pin,
)


LOCK_SHA = "831725d5653eeecc4fd4a0813c0b0335a3ce073fe6a8979fc8fa70a065e001e7"
CASES = {
    "E280": "e280-grouped-oof-matched-window",
    "E285": "e285-second-high-oof-matched-window",
}
FIELD_ORDER = ("original-A", "original-B", "control-A", "control-B")
DRAW_COUNT = 4096


class MassDraws(NamedTuple):
    samples: np.ndarray
    expectation: float
    variance: float
    varying_strata: int


def sample_mass(centered, support, target, strata, rng):
    require(not np.any(target & ~support), "Target leaves the high-cancer support")
    samples = np.zeros(DRAW_COUNT)
    expectation = variance = 0.0
    varying = 0
    for stratum in np.unique(strata[support]):
        eligible = support & (strata == stratum)
        count = int((target & eligible).sum())
        values = centered[eligible]
        if not count:
            continue
        expectation += count * float(values.mean())
        if count == len(values):
            samples += float(values.sum())
            continue
        varying += 1
        variance += (
            count * (len(values) - count) * float(values.var()) / (len(values) - 1)
        )
        samples += [
            float(rng.choice(values, count, replace=False).sum())
            for _ in range(DRAW_COUNT)
        ]
    return MassDraws(samples, expectation, variance, varying)


def summarize_sampling(draws, effect, intact_affine, bound):
    n = effect["retained_tiles"]
    shifts = -sum(d.samples for d in draws) / n
    exact_mean = -sum(d.expectation for d in draws) / n
    sample_se = math.sqrt(sum(d.variance for d in draws) / DRAW_COUNT) / n
    observed = effect["affine_index_shift"]
    worst_margin = float(intact_affine + shifts.max())
    require(
        abs(shifts.mean() - exact_mean) <= 8 * sample_se + prior.TOL,
        "Simulated mean disagrees with finite-population expectation",
    )
    return {
        "draws": DRAW_COUNT,
        "variable_field_strata": sum(d.varying_strata for d in draws),
        "exact_expected_affine_index_shift": exact_mean,
        "sample_mean_affine_index_shift": float(shifts.mean()),
        "central_95pct_affine_index_shift": np.quantile(
            shifts, [0.025, 0.975]
        ).tolist(),
        "observed_minus_exact_mean": observed - exact_mean,
        "fraction_draws_at_least_as_favorable_as_observed": float(
            np.mean(shifts >= observed - prior.TOL)
        ),
        "all_draws_preserve_wrong_sign_certified": bool(worst_margin < -bound),
    }


def project(row, mask, intact, intact_affine, centered, bound):
    removed = int(mask.sum())
    retained = len(mask) - removed
    require(retained > 0, "Deletion removes all original bag rows")
    after, after_affine = apply_direct(mask, row["x"], row["w"], row["b"])
    removed_mass = math.fsum(centered[mask])
    calculated = -removed_mass / retained
    parity = abs(after_affine - intact_affine - calculated)
    require(
        parity <= prior.TOL and abs(after - after_affine) <= bound,
        "Direct retained-mean score disagrees with exact affine shift",
    )
    return {
        "removed_tiles": removed,
        "retained_tiles": retained,
        "index_shift_toward_recorded_positive": after - intact,
        "affine_index_shift": calculated,
        "affine_removed_centered_mass": removed_mass,
        "affine_projection_parity_abs": parity,
        "corrects_original_wrong_sign": after >= 0,
    }


def footprints(windows, xy, pitch, historical_fields, width):
    require(set(windows) == set(FIELD_ORDER), "Historical field scope changed")
    lattice = prior.Lattice(xy, pitch)
    result = {}
    for name in FIELD_ORDER:
        lo, hi = np.asarray(windows[name]["physical_xyxy_um"]).reshape(2, 2)
        center = (lo + hi) / 2
        require(
            np.allclose(hi - lo, width, atol=prior.GEOMETRY_TOL, rtol=0),
            "Wrong native field width",
        )
        (anchor,) = np.flatnonzero(
            np.all(
                np.abs((xy + prior.FOOTPRINT / 2) * pitch - center)
                <= prior.GEOMETRY_TOL,
                axis=1,
            )
        )
        absolute = (
            (xy * pitch >= lo - prior.GEOMETRY_TOL)
            & ((xy + prior.FOOTPRINT) * pitch <= hi + prior.GEOMETRY_TOL)
        ).all(axis=1)
        require(
            np.array_equal(absolute, lattice.direct_membership(anchor, width))
            and int(absolute.sum()) == historical_fields[name]["total_rows"],
            "Exact native full-footprint replay changed",
        )
        result[name] = absolute
    require(
        np.max(np.stack(list(result.values())).sum(0)) == 1,
        "Original windows are not disjoint",
    )
    return result


def score_case(row, arrays, case, seed):
    ordinal = case["geometry"]["selected_case_ordinal"]
    xy, pitch, tissue, masks = (
        arrays[f"p{ordinal}_{n}"] for n in ("xy", "mpp", "tissue", "mask")
    )
    require(
        np.array_equal(row["xy"], xy)
        and np.array_equal(row["mpp"], pitch)
        and np.array_equal(row["score"], tissue)
        and row["sign"] == 1
        and row["baseline"] < 0,
        "Original recorded-positive wrong-sign OOF lineage differs",
    )
    priors = case["scores"]
    geometry = case["geometry"]["protected_windows"]
    width = case["lock"]["control_selection"]["field_width_um"]
    inside = footprints(geometry, xy, pitch, priors["fields"], width)
    intact, intact_affine = apply_direct(
        np.zeros(len(xy), bool), row["x"], row["w"], row["b"]
    )
    centered = row["x"] @ row["w"] + row["b"] - intact_affine
    bound = float32_projection_bound(row["x"], row["w"], row["b"])
    require(
        abs(row["baseline"] - intact) <= prior.TOL
        and abs(intact - intact_affine) <= bound
        and np.max(np.abs(centered - row["z"])) <= prior.TOL,
        "Intact head or exact centered tile evidence changed",
    )
    epi, cancer = masks.T
    ep, high = epi > 0.50, cancer > 0.90
    state = high & ~ep
    strata = 4 * location.band_index(tissue, location.TISSUE_END) + location.band_index(
        cancer, location.CANCER_END
    )
    rules = {
        "full": np.ones(len(xy), bool),
        "strict_AND": ~(ep & high),
        "strict_OR": ~(ep | high),
    }
    rng = np.random.default_rng(seed)
    checks = []

    def replay(mask, expected, draws):
        def exact(removed):
            return project(row, removed, intact, intact_affine, centered, bound)

        verified = {name: exact(mask & filt) for name, filt in rules.items()}
        for name, result in verified.items():
            prev = expected[name]
            error = abs(
                result["index_shift_toward_recorded_positive"] - prev["index_shift"]
            )
            require(
                error <= prior.TOL
                and result["removed_tiles"] == prev["removed_tiles"]
                and result["corrects_original_wrong_sign"] == prev["crosses_zero"],
                "Historical full/AND/OR scores or state counts differ",
            )
            checks.append(error)
        disagreement = exact(mask & state)
        remainder = exact(mask & ~high)
        both = verified["strict_AND"]
        require(
            disagreement["removed_tiles"] + remainder["removed_tiles"]
            == both["removed_tiles"]
            and abs(
                disagreement["affine_removed_centered_mass"]
                + remainder["affine_removed_centered_mass"]
                - both["affine_removed_centered_mass"]
            )
            <= prior.TOL,
            "Component numerators do not reconstruct strict AND",
        )
        return {
            "eligible_high_cancer_tiles": int((mask & high).sum()),
            "exact_disagreement_state": disagreement,
            "other_strict_AND_failures": remainder,
            "exact_strict_AND_failure": both,
            "same_location_equal_dose": summarize_sampling(
                draws, disagreement, intact_affine, bound
            ),
        }

    draws = {
        name: sample_mass(centered, mask & high, mask & state, strata, rng)
        for name, mask in inside.items()
    }
    fields = {
        name: replay(mask, priors["fields"][name]["effects"], [draws[name]])
        for name, mask in inside.items()
    }
    for name, result in fields.items():
        expected = priors["fields"][name]["threshold_state_rows"]
        require(
            result["exact_disagreement_state"]["removed_tiles"]
            == expected["cancer_only"]
            and result["eligible_high_cancer_tiles"]
            == expected["cancer_only"] + expected["both"]
            and result["other_strict_AND_failures"]["removed_tiles"]
            == expected["neither"] + expected["epithelial_only"],
            "Sealed binary gate states changed",
        )
    unions = {}
    for role in ("original", "control"):
        a, b = f"{role}-A", f"{role}-B"
        unions[role] = replay(
            inside[a] | inside[b], priors["pair_effects"][role], [draws[a], draws[b]]
        )
        for part in (
            "exact_disagreement_state",
            "other_strict_AND_failures",
            "exact_strict_AND_failure",
        ):
            require(
                abs(
                    fields[a][part]["affine_removed_centered_mass"]
                    + fields[b][part]["affine_removed_centered_mass"]
                    - unions[role][part]["affine_removed_centered_mass"]
                )
                <= prior.TOL,
                "Disjoint pair union removed mass fails field additivity",
            )
    return {
        "fields": fields,
        "pair_unions": unions,
        "intact_bag_parity_abs": abs(row["baseline"] - intact),
        "historical_full_AND_OR_max_abs_error": max(checks),
    }


def load_cases(args, pins):
    cases = {}
    for ident, stem in CASES.items():
        prefix = ident.lower()
        sel = prior.read(
            prior.REPORT / f"{stem}-selection.json", pins[f"{prefix}_selection"]
        )
        scores = prior.read(
            prior.REPORT / f"{stem}-scores.json", pins[f"{prefix}_scores"]
        )
        lock = prior.read(
            prior.REPORT / f"{stem}-lock.json", sel["selection"]["lock_sha256"]
        )
        geometry = prior.read(
            verify_pin(
                getattr(args, f"{prefix}_geometry"),
                sel["protected_geometry_sha256"],
                ident,
                True,
            ),
            sel["protected_geometry_sha256"],
        )
        verify_pin(
            getattr(args, f"{prefix}_notes"), scores["blind_notes_sha256"], ident, True
        )
        require(
            scores["source_selection_sha256"] == pins[f"{prefix}_selection"]
            and len(sel["fields"]) == 4
            and all(
                field["correlation"] >= 0.90
                and field["max_abs_shift_level2_pixels"] <= 2
                for field in sel["fields"]
            )
            and scores["experiment"] == lock["experiment"] == ident,
            "Historical blinded H&E or registration scope changed",
        )
        cases[ident] = {
            "selection": sel,
            "scores": scores,
            "geometry": geometry,
            "lock": lock,
        }
    require(
        cases["E285"]["selection"]["selection"]["distinct_from_E280_normalized_family"]
        and len({case["geometry"]["selected_case_ordinal"] for case in cases.values()})
        == 2,
        "Original distinct normalized family scope changed",
    )
    (source_pin,) = {
        case["lock"]["pins"]["E48_original_frozen_selected_slides_sha256"]
        for case in cases.values()
    }
    source = prior.read(
        verify_pin(args.e48_selection, source_pin, "E48 selection", True), source_pin
    )
    selected = [
        source[case["geometry"]["selected_case_ordinal"]] for case in cases.values()
    ]
    require(
        len({case["family"] for case in selected}) == 2
        and all(
            case["strong"] and case["sign"] == 1 and case["raw_l2"] < 0
            for case in selected
        ),
        "The two original cases are no longer strong positive misses from distinct families",
    )
    return cases


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "e280-geometry",
        "e285-geometry",
        "e280-notes",
        "e285-notes",
        "e48-selection",
        "native-geometry",
        "e193-worker",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    lock = prior.read(args.lock, LOCK_SHA)
    pins = lock["inputs_sha256"]
    for name, worker in (("e280_worker", historical), ("e305_worker", location)):
        prior.pinned(Path(worker.__file__), pins[name])
    cases = load_cases(args, pins)
    native_pins = {
        case["lock"]["pins"]["E265_native_coordinate_and_tissue_values_sha256"]
        for case in cases.values()
    }
    (native_pin,) = native_pins
    verify_pin(args.native_geometry, native_pin, "E265 original mask geometry", True)
    source = prior.read(
        prior.REPORT / "e258-contiguous-adverse-layout-lock.json", pins["e258_lock"]
    )["source_sha256"]
    e193_lock = prior.read(
        prior.REPORT / "e193-fixed-tissue-removal-bands-lock.json",
        source["e193_input_lock"],
    )
    worker = prior.load_worker(
        args.e193_worker, source["e193_complete_bag_reader"], "e364_original_bag"
    )
    case_order = {
        case["geometry"]["selected_case_ordinal"]: (ident, case, slot)
        for slot, (ident, case) in enumerate(cases.items())
    }
    result = {}
    with (
        np.load(args.native_geometry, allow_pickle=False) as arrays,
        threadpool_limits(limits=2, user_api="blas"),
    ):
        for ordinal, row in enumerate(
            worker.training_inputs(e193_lock["inputs_sha256"])
        ):
            if ordinal in case_order:
                ident, case, slot = case_order[ordinal]
                result[ident] = score_case(row, arrays, case, 36420261206 + slot)
            if len(result) == len(cases):
                break
    require(set(result) == set(CASES), "Two original target slides did not replay")
    positive = prior.read(
        prior.REPORT / "e305-registered-control-field-effects-results.json",
        pins["e305_results"],
    )
    payload = {
        "experiment": "E364",
        "lock_sha256": LOCK_SHA,
        "worker_sha256": prior.sha(Path(__file__)),
        "source_sha256": pins,
        "original_slides_distinct_normalized_accession_families": 2,
        "retained_prior_blinded_observations_without_accessing_image_bytes": True,
        "selected_misses": result,
        "separate_E305_originally_correct_positive_context": [
            {
                "review_pair": control["review_pair"],
                "direct_shift": control["within_low_epithelial_field"][
                    "direct_index_shift"
                ],
                "removed_tiles": control["within_low_epithelial_field"]["removed"],
                "introduces_wrong_sign": control["within_low_epithelial_field"][
                    "introduces_wrong_sign"
                ],
            }
            for control in positive["controls"]
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with args.output.open("x") as f:
        f.write(encoded)


if __name__ == "__main__":
    main()
