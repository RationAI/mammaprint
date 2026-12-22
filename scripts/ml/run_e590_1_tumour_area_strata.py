"""Rerun E590 with the tumour-amount stratum measured before the tile cap (E590-1).

E590 took tertiles of the residual90 tile count of bags that hold at most 3,000
tiles per slide. The cut points were 2,985 and 2,997, so its top two tertiles hold
only slides at the cap and separate them by a few removed ink tiles, not by tumour
amount.

This rerun replaces that factor with the CM5 area in mm2. The frozen selection
manifest that the bags were sampled from records ``grid_count``, the number of
nonoverlapping L1 tiles that passed the same CM5 gates before the cap. Area is
``grid_count`` times the tile footprint at the slide's own resolution. It is
counted before the residual90 filter, which removes 0.6% of the sampled tiles.

Prespecified, as in E590 unless stated:

* Tertiles: 1/3 and 2/3 quantiles of the 1,428 training areas, applied unchanged to
  validation. They are fixed before any label is read.
* Test: the E590 family permutation test on the grouped OOF, for AUROC and MAE.
* Multiplicity: area takes the tile-count slot, so Holm still uses five factors.
* A stratum is flagged only if its stratum-minus-rest 95% CI excludes zero and the
  Holm-adjusted p of its factor is below 0.05 for the same metric.

E590 runs unchanged first and must reproduce its recorded aggregate to 1e-10. Its
capped strata are printed next to the new ones. No slide identifier is emitted.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from preprocessing.slide_statistics import load_membership
from scripts.ml import run_e590_h1_error_strata as e590
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e563_h1_residual90_ridge import STRIDE
from scripts.ml.run_e597_h1_isolated_tiles import load_selection
from scripts.ml.run_l1_mask_pool_ridge import check_file


EXPERIMENT = "E590-1"
AREA = "cm5_area_tertile"


def eligible_tiles(spec, entries, ids, splits, bag_counts):
    """CM5 tiles per slide before the cap and in the capped sample.

    Refuses a selection that is not the capped parent of the E563 bags.
    """
    grid, sampled = (
        np.array([entries[s][key] for s in ids], dtype=np.int64)
        for key in ("grid_count", "tile_count")
    )
    for name, tiles in (("grid_tiles", grid), ("sampled_tiles", sampled)):
        if {s: int(tiles[splits == s].sum()) for s in e590.SPLIT_COUNTS} != spec[name]:
            raise ValueError(f"The selection {name} differ from the recorded totals")
    if (sampled != np.minimum(grid, e590.MAX_TILES)).any() or (
        bag_counts > sampled
    ).any():
        raise ValueError("The E563 bags are not a capped sample of this selection")
    return grid, sampled


def areas_mm2(entries, ids, grid):
    pixel_um2 = np.array([entries[s]["mpp_x"] * entries[s]["mpp_y"] for s in ids])
    return grid * STRIDE**2 * pixel_um2 / 1e6


def describe(area, grid, labels):
    """Label-free size of each tertile and how many of its slides hit the cap."""
    result = {}
    for level in e590.TERTILES:
        mask = labels == level
        result[level] = {
            "slides": int(mask.sum()),
            "median_area_mm2": float(np.median(area[mask])) if mask.any() else None,
            "slides_over_cap": int((grid[mask] > e590.MAX_TILES).sum()),
        }
    return result


def run(config, scratch):
    started = perf_counter()
    roster = load_reference_roster(config)
    ids = np.array(sorted(roster))
    splits = np.array([roster[s]["split"] for s in ids])
    families = np.array([canonical_family(roster[s]["record_num"]) for s in ids])
    train, val = (np.flatnonzero(splits == name) for name in e590.SPLIT_COUNTS)
    rows = dict(zip(e590.COHORTS, (train, val), strict=True))

    # Fix the area strata from label-free fields before any outcome is read.
    entries, selection = load_selection(config["selection"], roster, scratch)
    counts, scores, _ = e590.load_e563(
        config["e563"], config["witness"], ids, train, val
    )
    grid, sampled = eligible_tiles(config["selection"], entries, ids, splits, counts)
    area = areas_mm2(entries, ids, grid)
    cuts = e590.tertile_cuts(area[train])
    strata = {c: e590.tertile_labels(area[r], cuts) for c, r in rows.items()}
    clean = area * counts / sampled
    clean_strata = e590.tertile_labels(clean[train], e590.tertile_cuts(clean[train]))
    capped_strata = e590.tertile_labels(counts[train], e590.tertile_cuts(counts[train]))

    # The original run. Every factor except the tile count is kept as it is.
    result = e590.run(config)
    del result["elapsed_seconds"]
    difference = e590.max_difference(result, config["e590"])
    if difference > e590.TOL:
        raise ValueError("The recorded E590 aggregate did not replay")

    primary = e590.COHORTS[0]
    capped = {
        "strata": result["strata"].pop(e590.TILE),
        "secondary": result["secondary"],
        "heterogeneity": result["cohorts"][primary]["heterogeneity"].pop(e590.TILE),
        "factors": {},
    }
    mapping_path = check_file(config["data_mapping"])
    mapping = load_membership(mapping_path, labels="dev")
    target = np.array([mapping[s].target for s in ids], dtype=np.float64)
    for cohort, cohort_rows in rows.items():
        y, fam = target[cohort_rows], families[cohort_rows]
        draws = e590.stratified_record_draws(y >= 0, fam, e590.DRAWS, e590.SEED)
        factors = result["cohorts"][cohort]["factors"]
        capped["factors"][cohort] = factors.pop(e590.TILE)
        factors[AREA] = e590.summarize_factor(
            y,
            scores[e590.BASELINE][cohort],
            fam,
            strata[cohort],
            e590.TERTILES,
            draws,
        )
        assignment = result["stratum_assignment_sha256"][cohort]
        assignment[AREA] = e590.array_digest(strata[cohort])
        del assignment[e590.TILE]
        coverage = result["join_coverage"][cohort]
        coverage[AREA] = coverage.pop(e590.TILE)

    y, fam = target[train], families[train]
    score = scores[e590.BASELINE][primary]
    formats = e590.slide_formats(mapping_path, roster, ids[train])
    years = e590.accession_years(fam)
    tests = {
        name: e590.permutation_test(
            y, score, fam, strata[primary], e590.TERTILES, blocks, e590.SEED
        )
        for name, blocks in (
            ("primary", np.zeros(len(y), dtype=int)),
            (
                "secondary",
                np.char.add(np.char.add(formats, "-"), years.astype(str)),
            ),
        )
    }
    heterogeneity = result["cohorts"][primary]["heterogeneity"]
    heterogeneity[AREA] = tests["primary"]
    adjusted = {
        metric: e590.holm(
            {factor: test[metric]["p"] for factor, test in heterogeneity.items()},
            len(e590.FACTORS),
        )
        for metric in e590.METRICS
    }
    for factor, test in heterogeneity.items():
        for metric in e590.METRICS:
            test[metric]["holm_p"] = adjusted[metric][factor]

    result["strata"][AREA] = {
        "source": "grid_count and mpp of the frozen L1 CM5 selection manifest",
        "training_cut_points_mm2": cuts,
        "rule": "t1 <= first cut < t2 <= second cut < t3",
        "training": describe(area[train], grid[train], strata[primary]),
        "training_slides_in_another_tertile": {
            "than_capped_tile_count": int((capped_strata != strata[primary]).sum()),
            "after_scaling_by_residual90_share": int(
                (clean_strata != strata[primary]).sum()
            ),
        },
    }
    return result | {
        "experiment": EXPERIMENT,
        "rerun_of": e590.EXPERIMENT,
        "inputs": result["inputs"]
        | {f"selection_{k}": v for k, v in selection.items()},
        "e590_replay": {"tolerance": e590.TOL, "max_abs_difference": difference},
        "flags": e590.flags(result["cohorts"][primary]["factors"], adjusted),
        "secondary": {f"{AREA}_within_format_and_year": tests["secondary"]},
        "replayed_capped_tile_count": capped,
        "elapsed_seconds": perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    result = run(json.loads(args.config.read_bytes()), args.scratch)
    print(json.dumps(result, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
