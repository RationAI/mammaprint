"""Render the fixed E541 CPU Job for review."""

import json

from scripts.ml.render_e518_density_veto_job import render_training_policy


JOB = "mammaprint-e541-h1-asymmetric-margins-20261207"
ENTRY = "scripts.ml.run_e541_h1_asymmetric_margins"


def render():
    job = render_training_policy(
        JOB,
        ENTRY,
        "e541-h1-asymmetric-margins",
        extra_files=("scripts/ml/run_e518_density_veto.py",),
    )
    job["spec"].pop("activeDeadlineSeconds", None)
    pod = job["spec"]["template"]["spec"]
    pod.pop("activeDeadlineSeconds", None)
    resources = pod["containers"][0]["resources"]
    for section in ("requests", "limits"):
        resources.get(section, {}).pop("ephemeral-storage", None)
    for volume in pod["volumes"]:
        if volume["name"] == "scratch":
            volume["emptyDir"].pop("sizeLimit", None)
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
