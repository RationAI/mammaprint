"""Render the fixed L1 mask tile-budget Job locally."""

import json

from scripts.ml.render_l1_residual90_and_replay_job import (
    mount_sweep_weights,
    replay_config,
)
from scripts.ml.render_l2_mask_threshold_grid_job import ROOT, render_threshold_job


CONFIG = "configs/sweeps/l1_residual90_and_tile_budget.json"
JOB_NAME = "mammaprint-l1-residual90-and-tile-budget-20261209"
OUTPUT = "/results/l1-residual90-and-tile-budget-20261209"
ENTRY = "scripts.ml.run_l1_residual90_and_tile_budget"


def render_budget_job(config, name, output, cpus, memory):
    job = render_threshold_job(
        json.dumps(config, sort_keys=True),
        name,
        output,
        cpus,
        memory,
        entry=ENTRY,
        extra_paths=(
            ENTRY.replace(".", "/") + ".py",
            "scripts/ml/fit_magnification_mask_screen.py",
            "ml/__init__.py",
            "ml/ridge_screening.py",
        ),
    )
    return mount_sweep_weights(job, config)


def render():
    config, cpus = replay_config()
    config.update(json.loads((ROOT / CONFIG).read_text()))
    return render_budget_job(config, JOB_NAME, OUTPUT, cpus, "24Gi")


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
