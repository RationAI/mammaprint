"""Render the E613 blinded review-packet CPU Job locally. Never submits it.

The packet Job reads the E613 contributions output, so its manifest digest is only
known after that Job has finished and been verified. Rendering without
``--contributions-manifest-sha256`` gives a draft whose worker refuses to run.
Re-render with the verified digest before asking for submission approval.
"""

import argparse
import hashlib
import json
import re

from scripts.ml.render_e85_e86_storage_local_fit import PROJECT
from scripts.ml.render_e613_h1_concept_contributions_job import JOB as CONTRIBUTIONS_JOB
from scripts.ml.render_e613_h1_concept_contributions_job import WITNESS as E563_WITNESS
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)
from scripts.ml.run_e613_h1_concept_review_packet import (
    CM5_SELECTION_DIGEST,
    CM5_SELECTION_RUN,
)


# r1: the first attempt stopped on an undecodable level-0 block; reads now fall back.
# r2: r1 fell back on the same OpenSlide handle, which keeps the error; reads now
# reopen the slide after a decoding error.
JOB = "mammaprint-e613-h1-concept-review-packet-20261211-r2"
ENTRY = "scripts.ml.run_e613_h1_concept_review_packet"
MANIFEST = "outputs/experiment-overview/evidence/e613-h1-concept-review-packet.job.json"
PREFIX = "mammaprint.rationai.org/"
SCRATCH = "/scratch/artifacts"
CONTRIBUTIONS_ROOT = "/contributions"
PENDING = "<pending>"
# Verified from the completed contributions Job (2026-12-11): exact replay, full coverage.
VERIFIED_CONTRIBUTIONS_MANIFEST_SHA256 = (
    "ceb8bb60f33c07fff23b46582d7c100c182fdafec84e5607e0ce08162646b9e1"
)
RESOURCES = {"cpu": "4", "memory": "8Gi"}
REQUIREMENTS = (
    "numpy==2.4.4",
    "pyarrow==23.0.1",
    "mlflow==3.10.1",
    "requests==2.33.1",
    "pillow==12.1.1",
    "openslide-python==1.4.3",
    "openslide-bin==4.0.1.2",
    "ratiopath @ git+https://github.com/RationAI/ratiopath.git@8eb007e86388767193e73e89a0743f60254af9ec",
)


def render(contributions_manifest_sha256=PENDING):
    pinned = re.fullmatch(r"[a-f0-9]{64}", contributions_manifest_sha256) is not None
    if not pinned and contributions_manifest_sha256 != PENDING:
        raise ValueError("Give the verified contributions manifest SHA-256")
    recorded = json.loads((ROOT / E563_WITNESS).read_bytes())
    oof = recorded["cohorts"]["grouped_oof_1428"]["arm_metrics"]["h1_residual90"]
    config = {
        "contributions_root": CONTRIBUTIONS_ROOT,
        "contributions_manifest_sha256": contributions_manifest_sha256,
        "expected_strong_high_risk_misses": oof["strong_high_risk_misses"],
    }
    config_text = json.dumps(config, sort_keys=True)
    payload, archive_sha = _package_payload(
        (ENTRY.replace(".", "/") + ".py",), config_text
    )
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in REQUIREMENTS:
        command.extend(("--with", requirement))
    command.extend(
        (
            "python",
            "-m",
            ENTRY,
            "--config",
            CONFIG_NAME,
            "--output",
            f"/fit-output/{JOB}",
            "--scratch",
            SCRATCH,
        )
    )
    settings = _cpu_settings("4", payload, mlflow=True)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
        GIT_TERMINAL_PROMPT="0",
    )
    # Requests equal limits. No ephemeral-storage, no scratch size limit, no deadline.
    job = _cpu_manifest(
        JOB,
        {
            PREFIX + "target-context": CONTEXT,
            PREFIX + "scope": "e613-blinded-review-packet-training-slides-only",
            PREFIX + "source-payload-sha256": archive_sha,
            PREFIX + "input-config-sha256": hashlib.sha256(
                config_text.encode()
            ).hexdigest(),
            PREFIX + "output-root": f"/mnt/projects/{PROJECT}/{JOB}",
            PREFIX + "prerequisite-jobs": CONTRIBUTIONS_JOB,
            PREFIX + "contributions-manifest-pinned": "true" if pinned else "false",
            PREFIX + "cm5-selection-run": CM5_SELECTION_RUN,
            PREFIX + "cm5-selection-digest": CM5_SELECTION_DIGEST,
        },
        RESOURCES,
        settings,
        _worker_bootstrap(command, archive_sha, SCRATCH),
        None,
        "e613-review-packet",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"].append(
        {
            "name": "wsi-data",
            "persistentVolumeClaim": {"claimName": "data-ro", "readOnly": True},
        }
    )
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": CONTRIBUTIONS_ROOT,
            "subPath": f"{PROJECT}/{CONTRIBUTIONS_JOB}",
            "readOnly": True,
        },
        {
            "name": "wsi-data",
            "mountPath": "/mnt/data/MOU/breast/mammaprint",
            "subPath": "MOU/breast/mammaprint",
            "readOnly": True,
        },
        {
            "name": "results",
            "mountPath": "/mnt/projects/quality_control/resampled_mammaprint",
            "subPath": "quality_control/resampled_mammaprint",
            "readOnly": True,
        },
        {"name": "results", "mountPath": "/fit-output", "subPath": PROJECT},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contributions-manifest-sha256", default=PENDING)
    parser.add_argument("--write", action="store_true", help=f"Write {MANIFEST}")
    args = parser.parse_args()
    text = json.dumps(render(args.contributions_manifest_sha256), indent=2) + "\n"
    if args.write:
        (ROOT / MANIFEST).write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
