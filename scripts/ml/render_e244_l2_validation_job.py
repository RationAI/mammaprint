"""Render the E244 CPU replay only after an E241 dry run produces a receipt."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from scripts.ml.render_cm5_followup_job import CPU_TORCH_WHEEL
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    IMAGE,
    NAMESPACE,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)


NAME = "mammaprint-e244-l2-validation-cpu-20261206"
PROJECT_DIR = "mammaprint/magnification-mask-screen/20261206-e244-l2-validation"
INPUT = "/approved-input"
OUTPUT = "/approved-output"
WORKER = "scripts/ml/replay_e241_l2_validation.py"
WORKER_SHA = "780e820c9c9d6b9b48c2f403b46775c3e9ab8305c5f0f5fb608fd1790f52ade7"
MEMBERSHIP_SHA = "058526bf9f8b6149b7b2d500d49f2365dc2462316237d3684fe21e0b47381888"
CHECKPOINTS = {
    "baseline": ("09ebab6fb92549d38f56901b7f624800", 37127),
    "bare_real": ("3666208dda3f447681032d5186ce1115", 62831),
    "bare_shuffled": ("79ff17d5a40e4d559e1184b18889a1d9", 79967),
}
SHA256 = re.compile(r"[a-f0-9]{64}")
LIMITS = {"cpu": "4", "memory": "12Gi"}
REQUESTS = LIMITS | {"ephemeral-storage": "6Gi"}
# Same x86_64 CPU wheel as E88; importing its renderer also imports its encoder stack.
CPU_TORCHVISION_WHEEL = (
    "https://download-r2.pytorch.org/whl/cpu/"
    "torchvision-0.26.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl"
    "#sha256=cf547dc0975eb40bc3249be4ccbeb736597d2c3ece305b1c4e5b7a5dd7363567"
)
REQUIREMENTS = (
    f"torch @ {CPU_TORCH_WHEEL}",
    f"torchvision @ {CPU_TORCHVISION_WHEEL}",
    "hydra-core==1.3.2",
    "lightning==2.6.1",
    "pytorch-lightning==2.6.1",
    "torchmetrics==1.9.0",
    "lightning-utilities==0.15.3",
    "matplotlib==3.10.8",
    "mlflow==3.10.1",
    "numpy==2.4.4",
    "pandas==2.3.3",
    "pyarrow==23.0.1",
    "pyyaml==6.0.3",
    "scikit-learn==1.8.0",
    "scipy==1.17.1",
)
WORKER_FILES = (
    "ml/__init__.py",
    "ml/data/__init__.py",
    "ml/data/datamodule.py",
    "ml/data/datasets/__init__.py",
    "ml/data/datasets/_sources.py",
    "ml/data/datasets/labels.py",
    "ml/data/datasets/raw_tiles.py",
    "ml/data/datasets/regional_scale.py",
    "ml/data/datasets/single_scale.py",
    "ml/data/datasets/spatial_scale.py",
    "ml/metrics/__init__.py",
    "ml/metrics/column.py",
    "ml/metrics/logits.py",
    "ml/metrics/regression.py",
    "ml/metrics/summary.py",
    "ml/metrics/thresholded.py",
    "ml/models/__init__.py",
    "ml/models/aggregators/__init__.py",
    "ml/models/aggregators/attention.py",
    "ml/models/aggregators/base.py",
    "ml/models/aggregators/max.py",
    "ml/models/aggregators/mean.py",
    "ml/models/aggregators/spatial_transformer.py",
    "ml/models/aggregators/transformer.py",
    "ml/models/encoders/__init__.py",
    "ml/models/encoders/base.py",
    "ml/models/encoders/identity.py",
    "ml/models/encoders/tile_projector.py",
    "ml/models/encoders/vgg16.py",
    "ml/models/heads/__init__.py",
    "ml/models/heads/base.py",
    "ml/models/heads/linear.py",
    "ml/models/heads/mlp.py",
    "ml/models/module.py",
    "ml/ridge_screening.py",
    "ml/typing.py",
    "preprocessing/__init__.py",
    "preprocessing/slide_statistics.py",
    "scripts/ml/fit_magnification_mask_screen.py",
    "scripts/ml/magnification_mask_policies.py",
    WORKER,
)

# The bootstrapped source package contains repository code and non-case settings.
# No recipe, private membership, input bundle or per-slide output passes through the Job.
RUN = """\
import json, os, stat, sys
from pathlib import Path
import pyarrow as pa
import torch, torchvision
from scripts.ml.replay_e241_l2_validation import replay, require, verify_digest

config = json.loads(Path(sys.argv[1]).read_text())
for path in ('/approved-input', '/approved-output'):
    info = Path(path).stat()
    require(info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o700,
            'The dedicated mount directory must be owned by the worker with mode 0700')
require(torch.__version__ == '2.11.0+cpu' and torch.version.cuda is None
        and torchvision.__version__ == '0.26.0+cpu', 'Wrong CPU runtime')
torch.set_num_threads(4)
pa.set_cpu_count(4)
pa.set_io_thread_count(4)
bundle = Path('/approved-input/bundle.json')
with bundle.open('rb') as handle:
    verify_digest(handle, config['bundle_sha256'])
    require(json.load(handle)['membership']['sha256'] == config['membership_sha256'],
            'Mounted membership differs from the E243 proof')
out = Path('/approved-output/run')
dry = replay(bundle, config['bundle_sha256'], out / 'preflight', dry_run=True)
require(dry['historical_matches_locked_roster'], 'The historical cohort was not reconciled')
replay(bundle, config['bundle_sha256'], out / 'scores')
"""

PRIVATE_WRAPPER = """\
set -euo pipefail
umask 077
if [[ ! -O /approved-output || $(stat -c '%a' /approved-output) != 700 ]]; then
    printf '%s\\n' 'E244 protected output mount is unavailable' >&2
    exit 1
fi
mkdir -m 700 /approved-output/run
if "$@" >/approved-output/run/worker.private.log 2>&1; then
    printf '%s\\n' 'E244 validation-only replay completed; see the protected receipt'
else
    printf '%s\\n' 'E244 validation-only replay failed; see the protected worker log' >&2
    exit 1
fi
"""


def sha256(value):
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def checked_preflight(path):
    receipt = json.loads(path.read_bytes())
    expected = {
        "cohort": "archived_val_304",
        "locked_validation_rows": 304,
        "historical_eligible_rows": 304,
        "historical_matches_locked_roster": True,
        "dry_run_metadata_and_checkpoint_checks_only": True,
        "dataset_split_opened": "val",
        "scored_slide_forwards": 0,
    }
    if not isinstance(receipt, dict) or any(
        type(receipt.get(key)) is not type(value) or receipt[key] != value
        for key, value in expected.items()
    ):
        raise ValueError(
            "An E241 dry-run receipt for the exact archived cohort is required"
        )
    arms = receipt.get("checkpoint_pins", {})
    if (
        not isinstance(arms, dict)
        or set(arms) != set(CHECKPOINTS)
        or not sha256(receipt.get("local_bundle_sha256"))
    ):
        raise ValueError("Dry-run bundle and checkpoint pins are incomplete")
    for arm, (run, step) in CHECKPOINTS.items():
        item = arms[arm]
        if (
            not isinstance(item, dict)
            or (item.get("run_id"), item.get("logged_step")) != (run, step)
            or not sha256(item.get("recipe_sha256"))
            or not sha256(item.get("checkpoint_sha256"))
        ):
            raise ValueError("Dry-run checkpoint identity or digest differs")
    return receipt["local_bundle_sha256"]


def proposal():
    return {
        "kind": "local_proposal_not_a_kubernetes_resource",
        "job_name": NAME,
        "context": CONTEXT,
        "namespace": NAMESPACE,
        "image": IMAGE,
        "platform": "linux/amd64",
        "pvc": "projects-rw",
        "project_input_path": f"/mnt/projects/{PROJECT_DIR}/input",
        "project_output_path": f"/mnt/projects/{PROJECT_DIR}/output",
        "requests": REQUESTS,
        "limits": LIMITS,
        "runtime_deadline": None,
        "storage_limit": None,
        "worker_sha256": WORKER_SHA,
        "membership_sha256": MEMBERSHIP_SHA,
        "archive_validation_rows": 304,
        "seed_zero_checkpoints": CHECKPOINTS,
        "planned_slide_forwards": 912,
        "public_runtime_dependencies": REQUIREMENTS,
        "cluster_input_stage_verified": False,
    }


def render(preflight):
    bundle_sha = checked_preflight(preflight)
    if hashlib.sha256((ROOT / WORKER).read_bytes()).hexdigest() != WORKER_SHA:
        raise ValueError("The replay source differs from the verified E241 worker")
    content = json.dumps(
        {"bundle_sha256": bundle_sha, "membership_sha256": MEMBERSHIP_SHA},
        sort_keys=True,
    )
    payload, source_sha = _package_payload(WORKER_FILES, content)
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in REQUIREMENTS:
        command.extend(("--with", requirement))
    command.extend(("python", "-c", RUN, CONFIG_NAME))
    settings = _cpu_settings("4", payload, mlflow=False)
    settings.update(
        MPLCONFIGDIR="/scratch/matplotlib",
        PYTHONDONTWRITEBYTECODE="1",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        XDG_CACHE_HOME="/scratch/.cache",
    )
    prefix = "mammaprint.rationai.org/"
    job = _cpu_manifest(
        NAME,
        {
            prefix + "target-context": CONTEXT,
            prefix + "stage": "e244-l2-validation-cpu",
            prefix + "source-payload-sha256": source_sha,
            prefix + "input-config-sha256": hashlib.sha256(
                content.encode()
            ).hexdigest(),
            prefix + "archived-input-bundle-sha256": bundle_sha,
            prefix + "output-root": f"/mnt/projects/{PROJECT_DIR}/output/run",
        },
        REQUESTS,
        settings,
        _worker_bootstrap(
            ["/bin/bash", "-c", PRIVATE_WRAPPER, "e244-protected-worker", *command],
            source_sha,
            "/scratch/e244",
        ),
        None,
        "e244-l2-validation",
        resource_limits=LIMITS,
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": INPUT,
            "subPath": f"{PROJECT_DIR}/input",
            "readOnly": True,
        },
        {"name": "results", "mountPath": OUTPUT, "subPath": f"{PROJECT_DIR}/output"},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--proposal", action="store_true", help="Show planned scope")
    mode.add_argument("--preflight-receipt", type=Path, help="Render a future Job")
    args = parser.parse_args()
    print(
        json.dumps(
            proposal() if args.proposal else render(args.preflight_receipt), indent=2
        )
    )


if __name__ == "__main__":
    main()
