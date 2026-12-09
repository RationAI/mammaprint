"""Render the standalone L1 Residual90 AND replay locally."""

import hashlib
import json

from scripts.ml.render_l2_mask_threshold_grid_job import (
    PROJECT,
    ROOT,
    render_threshold_job,
)
from scripts.ml.render_residual90_mask_threshold_jobs import level_config


CONFIG = "configs/sweeps/l1_residual90_and095_085_replay.json"
JOB_NAME = "mammaprint-l1-residual90-and095085-replay-20261209"
OUTPUT = "/results/l1-residual90-and095085-replay-20261209"


def replay_config():
    lock = json.loads((ROOT / CONFIG).read_text())
    config, cpus, _ = level_config(1)
    if (
        hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        != lock["sweep_config_sha256"]
    ):
        raise ValueError(
            "The L1 source configuration no longer matches the completed sweep"
        )
    config.update(lock)
    return config, cpus


def mount_sweep_weights(job, config):
    (container,) = job["spec"]["template"]["spec"]["containers"]
    container["volumeMounts"].append(
        {
            "name": "results",
            "mountPath": config["fixed_and_replay"]["reference_weights"]["path"],
            "subPath": f"{PROJECT}/residual90-mask-grid-l1-20261209/ridge_weights.npz",
            "readOnly": True,
        }
    )
    return job


def render():
    config, cpus = replay_config()
    job = render_threshold_job(
        json.dumps(config, sort_keys=True), JOB_NAME, OUTPUT, cpus, "24Gi"
    )
    return mount_sweep_weights(job, config)


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
