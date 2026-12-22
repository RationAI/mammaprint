"""Render the E649-1 C16 freeze on corrected epithelium scores. Never submits it.

``corrected_job`` expects a single payload variable, but the E649 Job splits its
payload over three. ``repack`` rebuilds the archived Job around the new worker.
"""

import argparse
import base64
import copy
import gzip
import json
import re
import shlex
from pathlib import Path

import yaml

from preprocessing.slide_statistics import digest, file_digest
from scripts.ml.render_corrected_epithelium_job import (
    CARD,
    E636_1,
    PREFIX,
    PRIMARY_SCORE,
    parent_result,
    score_inputs,
)
from scripts.ml.render_e492_nested_optimus_mitosis_job import bootstrap, package_payload
from scripts.ml.render_e628_h1_panther_epithelial_fcos_job import _minimal_package
from scripts.ml.render_e636_test_followup_jobs import E636_RESULTS, PROJECT, SCRATCH
from scripts.ml.render_e648_e636_prototype_naming_job import render as render_e649
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    ROOT,
)
from scripts.ml.run_e649_e636_c16_prototype_naming import ARM


BASE = "e649-1-c16-prototype-naming-r2"
JOB_NAME = f"mammaprint-{BASE}"
ENTRY = "scripts.ml.run_e649_1_c16_prototype_naming"
# E644 and E645 already allow 1e-3 between two fits of the same prototypes. The sign
# metrics ("other_metrics") must still be identical.
REFIT_TOLERANCES = {
    "beta": 1e-3,
    "index_mae": 1e-3,
    "auroc": 1e-3,
    "other_metrics": 1e-10,
}


def score_card():
    return yaml.safe_load((ROOT / CARD).read_text(encoding="utf-8"))


def fit_scores(card):
    """Return the training and validation scores for the config and the Job mounts."""
    files, mounts = score_inputs(("train", "val"), card)
    return {"column": PRIMARY_SCORE, "files": files}, mounts


def container_of(job):
    return job["spec"]["template"]["spec"]["containers"][0]


def archived_config(job):
    env = {row["name"]: row["value"] for row in container_of(job)["env"]}
    encoded = "".join(env[key] for key in sorted(env) if key.startswith(PAYLOAD_ENV))
    return json.loads(
        json.loads(gzip.decompress(base64.b64decode(encoded)))[CONFIG_NAME]
    )


def repack(original, experiment, base, entry, config, mounts, annotations):
    """Run ``entry`` with ``config`` in the runtime of an archived follow-up Job."""
    job = copy.deepcopy(original)
    container = container_of(job)
    payload, payload_sha = package_payload(
        _minimal_package(entry), json.dumps(config, sort_keys=True)
    )
    worker = shlex.split(container["args"][0].rpartition("\nexec ")[2])
    worker = [part.replace(container["name"], base) for part in worker]
    worker[worker.index("-m") + 1] = entry
    worker[2] = re.sub('(?<=printf ").*?(?= failed)', experiment, worker[2])
    name = f"mammaprint-{base}"
    container.update(
        name=base,
        env=[row for row in container["env"] if not row["name"].startswith(PAYLOAD_ENV)]
        + [{"name": key, "value": value} for key, value in payload.items()],
        args=[bootstrap(worker, tuple(payload), payload_sha, scratch=SCRATCH)],
        volumeMounts=container["volumeMounts"] + mounts,
    )
    job["metadata"]["name"] = name
    job["spec"]["template"]["metadata"]["labels"]["app"] = name
    job["metadata"]["annotations"] |= {
        PREFIX + "output-root": f"/mnt/projects/{PROJECT}/{base}",
        PREFIX + "source-payload-sha256": payload_sha,
        PREFIX + "input-config-sha256": digest(config),
        PREFIX + "e636-arm": ARM,
        PREFIX + "rerun-of": original["metadata"]["name"],
        PREFIX + "epithelium-score": config["epithelium_scores"]["column"],
    } | annotations
    return job


def check_selection(result):
    """Repeat the E636 rule: highest validation AUROC, then grouped OOF AUROC."""
    archived = json.loads(E636_RESULTS.read_bytes())["cohorts"]["validation_304"]
    validation, oof = (
        result["cohorts"][cohort]["arm_metrics"]
        for cohort in ("validation_304", "grouped_oof_1428")
    )
    selected = max(
        archived["arm_metrics"],
        key=lambda arm: (validation[arm]["auroc"], oof[arm]["auroc"]),
    )
    if selected != ARM:
        raise ValueError(
            f"E636-1 selects {selected}, but this Job can only freeze {ARM}"
        )


def render(card=None):
    result = parent_result(E636_1, "E636-1")
    check_selection(result)
    scores, mounts = fit_scores(card or score_card())
    original = render_e649(16, retry_2=True)
    # The E642 receipt only confirmed the roster size. This rerun replays E636-1.
    del original["metadata"]["annotations"][PREFIX + "e642-manifest-sha256"]
    config = archived_config(original) | {
        "epithelium_scores": scores,
        "replay_tolerances": REFIT_TOLERANCES,
        "witness": {
            "validation_beta": result["fcos_betas"]["validation_304"][
                "panther_c16_epi"
            ]["interaction"],
            "validation_metrics": result["cohorts"]["validation_304"]["arm_metrics"][
                ARM
            ],
        },
    }
    return repack(
        original,
        "E649-1",
        BASE,
        ENTRY,
        config,
        mounts,
        {
            PREFIX + "scope": "e649-1-corrected-epithelium-c16-freeze-and-review",
            PREFIX + "e636-aggregate-sha256": file_digest(E636_1),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, required=True)
    args = parser.parse_args()
    args.write.write_text(json.dumps(render(), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
