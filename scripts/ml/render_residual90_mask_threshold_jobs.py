"""Render the five independent Residual90 threshold sweep Jobs locally."""

import argparse
import json

import yaml

from scripts.ml.render_l2_mask_threshold_grid_job import (
    CONFIG as DEFAULTS,
)
from scripts.ml.render_l2_mask_threshold_grid_job import (
    ROOT,
    render_threshold_job,
)


CONFIG = "configs/sweeps/residual90_mask_thresholds.json"
LEVELS = (1, 2, 3, 4, 5)
NAME = "mammaprint-residual90-mask-grid"
OUTPUT = "/results/residual90-mask-grid"
DATE = "20261209"


def render(level: int | None = None):
    base = json.loads((ROOT / DEFAULTS).read_text())
    settings = json.loads((ROOT / CONFIG).read_text())
    shared = {
        key: base[key]
        for key in (
            "mapping_path",
            "mapping_sha256",
            "reference_roster",
            "counts",
            "width",
            "alpha",
            "tissue_floor",
            "combined_grid",
            "thresholds",
        )
    }
    jobs = []
    for selected in LEVELS if level is None else (level,):
        spec = dict(settings["levels"][str(selected)])
        cpus, memory = spec.pop("cpu"), spec.pop("memory")
        card = ROOT / f"configs/data/embedded/tissue_only/l{selected}.yaml"
        uris = yaml.safe_load(card.read_text())["uris"]
        config = {
            **shared,
            **spec,
            "experiment": settings["experiment"],
            "residual_cutoff": settings["residual_cutoff"],
            "level": selected,
            "embeddings": {split: uris[split] for split in ("train", "val")},
        }
        jobs.append(
            render_threshold_job(
                json.dumps(config, sort_keys=True),
                f"{NAME}-l{selected}-{DATE}",
                f"{OUTPUT}-l{selected}-{DATE}",
                cpus,
                memory,
            )
        )
    if level is not None:
        return jobs[0]
    return {"apiVersion": "v1", "kind": "List", "items": jobs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=int, choices=LEVELS)
    args = parser.parse_args()
    print(json.dumps(render(args.level), indent=2))


if __name__ == "__main__":
    main()
