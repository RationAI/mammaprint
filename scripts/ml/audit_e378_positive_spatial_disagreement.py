"""Preserve local removal dose when replaying the two registered E364 misses."""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import audit_e364_positive_location_disagreement as e364


LOCK_SHA = "5e292aacd7fb4ec1dfbf24769175b5982056c64e83dc0cef39f3d5172f9e19b3"
prior, location = e364.prior, e364.location
require = e364.require


def spatial_codes(centers, origin, bins):
    xy = np.floor((centers - origin) / 500).astype(np.int64)
    _, blocks = np.unique(xy, axis=0, return_inverse=True)
    require(np.all((bins >= 0) & (bins < 16)), "Invalid original tissue/cancer strata")
    return 16 * blocks + bins


def exact_matching_ceiling(centered, eligible, chosen, codes):
    attainable, independent_max, movable = [], [], 0
    support = eligible & chosen
    for group in np.unique(codes[support]):
        eligible_values = centered[eligible & (codes == group)]
        n = int((support & (codes == group)).sum())
        if n < len(eligible_values):
            movable += n
        attainable.extend(np.partition(eligible_values, n - 1)[:n])
        independent_max.extend(sorted(eligible_values)[:n])
    require(
        len(attainable) == int(chosen.sum())
        and abs(math.fsum(attainable) - math.fsum(independent_max)) <= prior.TOL,
        "Exact conditional ceiling failed independent sorting check",
    )
    return math.fsum(attainable), movable


def spatial_reference(
    regions, target, high, centered, bins, centers, windows, phase, rng
):
    result = {}
    for name, region in regions.items():
        origin = np.asarray(windows[name]["physical_xyxy_um"][:2]) + phase
        codes = spatial_codes(centers, origin, bins)
        eligible, chosen = region & high, region & target
        sample = e364.sample_mass(centered, eligible, chosen, codes, rng)
        best, movable = exact_matching_ceiling(centered, eligible, chosen, codes)
        result[name] = sample, best, movable
    return result


def restrict_location(draws, direct, intact_affine, bound):
    samples, easiest, movable = zip(*draws, strict=True)
    outcome = e364.summarize_sampling(samples, direct, intact_affine, bound)
    maximum = -math.fsum(easiest) / direct["retained_tiles"]
    require(
        maximum >= direct["affine_index_shift"] - prior.TOL
        and maximum >= outcome["central_95pct_affine_index_shift"][1] - prior.TOL,
        "Observed or simulated removal exceeds the exact spatial bound",
    )
    return outcome | {
        "removed_tiles_with_within_stratum_alternatives": sum(movable),
        "exact_maximum_affine_shift_over_matching_subsets": maximum,
        "all_exact_matching_subsets_preserve_wrong_sign_certified": bool(
            intact_affine + maximum + bound < 0
        ),
    }


def evaluate(row, arrays, case, reference, seeds):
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
        "Original positive-index group or tile geometry changed",
    )
    windows = case["geometry"]["protected_windows"]
    regions = e364.footprints(
        windows,
        xy,
        pitch,
        case["scores"]["fields"],
        case["lock"]["control_selection"]["field_width_um"],
    )
    intact, intact_affine = e364.apply_direct(
        np.zeros(len(xy), bool), row["x"], row["w"], row["b"]
    )
    centered = row["x"] @ row["w"] + row["b"] - intact_affine
    bound = e364.float32_projection_bound(row["x"], row["w"], row["b"])
    parity = abs(intact - row["baseline"])
    require(
        parity <= prior.TOL
        and np.max(np.abs(centered - row["z"])) <= prior.TOL
        and abs(intact - intact_affine) <= bound,
        "Original held-head baseline failed",
    )
    epi, cancer = masks.T
    high = cancer > 0.90
    target = high & (epi <= 0.50)
    centers = (xy.astype(float) + prior.FOOTPRINT / 2) * pitch
    bins = 4 * location.band_index(tissue, location.TISSUE_END) + location.band_index(
        cancer, location.CANCER_END
    )
    names = {name: (name,) for name in regions}
    names.update(
        {
            "original": ("original-A", "original-B"),
            "control": ("control-A", "control-B"),
        }
    )
    results = {}
    for name, components in names.items():
        union = np.logical_or.reduce([regions[field] for field in components])
        direct = e364.project(
            row, target & union, intact, intact_affine, centered, bound
        )
        level = "fields" if len(components) == 1 else "pair_unions"
        previous = reference[level][name]
        require(
            direct["removed_tiles"]
            == previous["exact_disagreement_state"]["removed_tiles"]
            and abs(
                direct["affine_index_shift"]
                - previous["exact_disagreement_state"]["affine_index_shift"]
            )
            <= prior.TOL
            and abs(
                direct["index_shift_toward_recorded_positive"]
                - previous["exact_disagreement_state"][
                    "index_shift_toward_recorded_positive"
                ]
            )
            <= prior.TOL,
            "Original E364 state-removal effect did not reproduce",
        )
        results[name] = {
            "direct_fixed_state_removal": direct,
            "prior_E364_same_field_conditional_mean": previous[
                "same_location_equal_dose"
            ]["exact_expected_affine_index_shift"],
            "local_spatial_references": {},
        }
    for phase, seed in zip((0, 250), seeds, strict=True):
        references = spatial_reference(
            regions,
            target,
            high,
            centered,
            bins,
            centers,
            windows,
            phase,
            np.random.default_rng(seed),
        )
        for name, components in names.items():
            results[name]["local_spatial_references"][str(phase)] = restrict_location(
                [references[field] for field in components],
                results[name]["direct_fixed_state_removal"],
                intact_affine,
                bound,
            )
    return {"intact_bag_parity_abs": parity, "results": results}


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
    pins = lock["pins"]
    for key, module in (("e364_worker", e364), ("e258_worker", prior)):
        prior.pinned(Path(module.__file__), pins[key])
    bound = prior.read(
        prior.REPORT / "e364-positive-location-disagreement-lock.json",
        pins["e364_lock"],
    )["inputs_sha256"]
    reference = prior.read(
        prior.REPORT / "e364-positive-location-disagreement.json", pins["e364_result"]
    )["selected_misses"]
    for name, worker in (("e280_worker", e364.historical), ("e305_worker", location)):
        prior.pinned(Path(worker.__file__), bound[name])
    cases = e364.load_cases(args, bound)
    (native_pin,) = {
        case["lock"]["pins"]["E265_native_coordinate_and_tissue_values_sha256"]
        for case in cases.values()
    }
    e364.verify_pin(
        args.native_geometry, native_pin, "E265 original mask geometry", True
    )
    source = prior.read(
        prior.REPORT / "e258-contiguous-adverse-layout-lock.json", bound["e258_lock"]
    )["source_sha256"]
    e193_lock = prior.read(
        prior.REPORT / "e193-fixed-tissue-removal-bands-lock.json",
        source["e193_input_lock"],
    )
    worker = prior.load_worker(
        args.e193_worker, source["e193_complete_bag_reader"], "e378_original_bag"
    )
    case_order = {
        case["geometry"]["selected_case_ordinal"]: (name, i)
        for i, (name, case) in enumerate(cases.items())
    }
    results = {}
    with (
        np.load(args.native_geometry, allow_pickle=False) as arrays,
        threadpool_limits(limits=2, user_api="blas"),
    ):
        for ordinal, row in enumerate(
            worker.training_inputs(e193_lock["inputs_sha256"])
        ):
            if ordinal in case_order:
                name, slot = case_order[ordinal]
                seeds = [
                    phase[slot] for phase in lock["seeds_by_phase_in_E280_E285_order"]
                ]
                results[name] = evaluate(
                    row, arrays, cases[name], reference[name], seeds
                )
                if len(results) == 2:
                    break
    require(set(results) == set(cases), "Original two group OOF misses did not replay")
    with args.output.open("x") as output:
        json.dump(
            {
                "experiment": "E378",
                "lock_sha256": LOCK_SHA,
                "worker_sha256": prior.sha(Path(__file__)),
                "results": results,
            },
            output,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        output.write("\n")


if __name__ == "__main__":
    main()
