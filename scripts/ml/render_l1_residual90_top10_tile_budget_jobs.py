"""Render the ten validation-selected L1 AND tile-budget Jobs locally."""

import argparse
import json

from scripts.ml.render_l1_residual90_and_replay_job import replay_config
from scripts.ml.render_l1_residual90_and_tile_budget_job import render_budget_job
from scripts.ml.render_l2_mask_threshold_grid_job import ROOT


CONFIG = "configs/sweeps/l1_residual90_top10_tile_budget.json"
RANKS = range(1, 11)


def directory_name(rank):
    return f"l1-top10-tile-budget-r{rank:02d}-20261209"


def render(rank=None):
    study = json.loads((ROOT / CONFIG).read_text())
    base, cpus = replay_config()
    ordered = study["configs"]
    if [row["rank"] for row in ordered] != list(RANKS):
        raise ValueError("Expected the ten pinned rankings")
    if any((row["level"], row["expected"]["mask"]) != (1, "and") for row in ordered):
        raise ValueError("The pinned top ten must all be L1 AND masks")
    jobs = []
    for selected in ordered:
        i = selected["rank"]
        if rank is not None and i != rank:
            continue
        expected = selected["expected"]
        lock = base["fixed_and_replay"] | {
            "epithelium": expected["epithelium_threshold"],
            "cancer": expected["cancer_threshold"],
            "expected": [base["fixed_and_replay"]["expected"][0], expected],
        }
        config = (
            base
            | {
                key: study[key]
                for key in (
                    "experiment",
                    "tile_budgets",
                    "exact_cohort_minimum",
                    "bootstrap_draws",
                    "bootstrap_seed",
                )
            }
            | {
                "fixed_and_replay": lock,
                "seeds": list(
                    range(
                        study["seed_start"], study["seed_start"] + study["seed_count"]
                    )
                ),
                "candidate_rank": i,
                "run_exact_cohort": i == 1,
                "export_bootstrap": True,
            }
        )
        dirname = directory_name(i)
        jobs.append(
            render_budget_job(
                config,
                f"mammaprint-{dirname}",
                f"/results/{dirname}",
                cpus,
                "32Gi",
            )
        )
    if rank is not None:
        return jobs[0]
    return {"apiVersion": "v1", "kind": "List", "items": jobs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, choices=RANKS)
    args = parser.parse_args()
    print(json.dumps(render(args.rank), indent=2))


if __name__ == "__main__":
    main()
