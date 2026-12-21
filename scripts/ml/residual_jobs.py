"""Job templates shared by the E661-E663 renderers. Never contacts a cluster.

GPU Jobs follow E568: check out a commit that is already on GitHub, install the
locked environment, then write this branch's new files over it from a checksummed
payload. CPU Jobs follow E595: the entry module and its repository imports travel
in the payload and run in an isolated environment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
from pathlib import Path

from scripts.ml.render_e85_e86_storage_local_fit import PROJECT, RUNTIME
from scripts.ml.render_e563_h1_residual90_ridge_job import JOB as E563_JOB
from scripts.ml.render_e568_h1_cls_patchmean_embed_jobs import (
    REPOSITORY,
    environment,
)
from scripts.ml.render_e586_h1_fold_ensemble_job import WITNESS, witnesses
from scripts.ml.render_e595_e596_e612_h1_tissue_residual90_job import (
    E563_FILES,
    package,
)
from scripts.ml.render_l1_cm5_encoder_fusion_job import FILES
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    PAYLOAD_ENV,
    POOL_REQUIREMENTS,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)
from scripts.ml.run_e584_h1_laplacian_scores import (
    MANIFEST_SHA256,
    SELECTION_DIGEST,
    SELECTION_URI,
    SOURCE_ROOTS,
)


# On GitHub (feat/experiments); every module the GPU workers import is in it or in
# the payload.
REMOTE_BASE = "af4e1c6923ae1b028680527abbb63ceb4276b079"
PREFIX = "mammaprint.rationai.org/"
EVIDENCE = "outputs/experiment-overview/evidence"
E563_INPUT = "/fit-input/e563"
OUTPUT = "/fit-output"
OUTPUT_ROOT = f"/mnt/projects/{PROJECT}"
CHECKOUT = "/scratch/mammaprint"
GPU_RESOURCES = {"cpu": "16", "memory": "64Gi", "nvidia.com/gpu": "1"}
SHM = "12Gi"  # memory-backed /dev/shm for the spawn DataLoader workers


def development_config() -> dict:
    """Pinned roster, label mapping, frozen tile selection and E563 baseline."""
    recorded = json.loads((ROOT / WITNESS).read_bytes())
    pins = {
        key: {"path": f"/fit-input/{FILES[key][0]}", "sha256": FILES[key][2]}
        for key in ("reference_roster", "data_mapping")
    }
    return {
        **pins,
        "selection": {
            "uri": SELECTION_URI,
            "manifest_sha256": MANIFEST_SHA256,
            "digest": SELECTION_DIGEST,
        },
        "e563": {
            "directory": E563_INPUT,
            "manifest_sha256": recorded["manifest_sha256"],
            "head_sha256": recorded["head_sha256"],
        },
        "witnesses": witnesses(recorded),
    }


def _mounts() -> list[dict]:
    """Read-only development inputs plus the shared output directory."""
    read_only = [
        (f"/fit-input/{FILES[key][0]}", FILES[key][1])
        for key in ("reference_roster", "data_mapping")
    ] + [(f"{E563_INPUT}/{n}", f"{PROJECT}/{E563_JOB}/{n}") for n in E563_FILES]
    return [
        {"name": "results", "mountPath": path, "subPath": source, "readOnly": True}
        for path, source in read_only
    ] + [
        {"name": "results", "mountPath": OUTPUT, "subPath": PROJECT},
        {"name": "scratch", "mountPath": "/scratch"},
    ]


def _annotations(config_text: str, payload_sha: str, extra: dict) -> dict:
    values = {
        "target-context": CONTEXT,
        "source-payload-sha256": payload_sha,
        "input-config-sha256": hashlib.sha256(config_text.encode()).hexdigest(),
        **extra,
    }
    return {PREFIX + key: value for key, value in values.items()}


def _check_name(name: str) -> None:
    if len(name) > 57 or not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", name):
        raise ValueError("Invalid Kubernetes job name (the -hf Secret suffix must fit)")


def gpu_job(
    name: str, sources: tuple[str, ...], worker: list[str], config: dict, notes: dict
) -> dict:
    """One A40 Job; ``worker`` is ``[module, *arguments]``."""
    _check_name(name)
    text = json.dumps(config, sort_keys=True)
    payload, payload_sha = _package_payload(sources, text)
    decode = "\n".join(
        (
            "import base64, gzip, hashlib, json, os",
            "from pathlib import Path",
            f"payload = base64.b64decode(os.environ.pop({PAYLOAD_ENV!r}), validate=True)",
            f'if hashlib.sha256(payload).hexdigest() != "{payload_sha}":',
            '    raise ValueError("Worker payload checksum mismatch")',
            "for name, text in json.loads(gzip.decompress(payload)).items():",
            "    path = Path(name)",
            '    if path.is_absolute() or ".." in path.parts:',
            '        raise ValueError(f"Invalid worker payload file: {name}")',
            "    path.parent.mkdir(parents=True, exist_ok=True)",
            '    path.write_text(text, encoding="utf-8")',
        )
    )
    check = (
        'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; '
        'assert "A40" in torch.cuda.get_device_name(0), "Expected an A40"'
    )
    gitlab = 'url."https://${VCS_USER}:${VCS_PASSWORD}@gitlab.ics.muni.cz/".insteadOf'
    script = "\n".join(
        (
            "set +x",
            "set -euo pipefail",
            "umask 077",
            "unset MLFLOW_RUN_ID",
            f'git config --global --replace-all {gitlab} "ssh://git@gitlab.ics.muni.cz/"',
            f'git config --global --add {gitlab} "https://gitlab.ics.muni.cz/"',
            shlex.join(("git", "clone", "--no-checkout", REPOSITORY, CHECKOUT)),
            f"cd {CHECKOUT}",
            f"git checkout --detach {REMOTE_BASE}",
            "uv sync --frozen",
            "unset VCS_USER VCS_PASSWORD",
            shlex.join(("python3", "-c", decode)),
            f"unset {PAYLOAD_ENV}",
            "nvidia-smi --query-gpu=name,memory.total --format=csv",
            shlex.join(("uv", "run", "--frozen", "python", "-c", check)),
            "exec uv run --frozen python -m "
            + shlex.join((worker[0], "--config", CONFIG_NAME, *worker[1:])),
        )
    )
    notes = {"remote-base-commit": REMOTE_BASE, "hf-secret": f"{name}-hf", **notes}
    # Requests equal limits. No ephemeral-storage, no scratch size limit, no deadline.
    job = _cpu_manifest(
        name,
        _annotations(text, payload_sha, notes),
        GPU_RESOURCES,
        {},
        script,
        None,
        "worker",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"nvidia.com/gpu.product": "NVIDIA-A40"}
    pod["volumes"] += [
        {"name": "wsi", "persistentVolumeClaim": {"claimName": "data-ro", "readOnly": True}},
        {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": SHM}},
    ]  # fmt: skip
    container = pod["containers"][0]
    container["env"] = environment(name, payload)
    resampled = SOURCE_ROOTS[1]
    container["volumeMounts"] = [
        *_mounts(),
        {"name": "wsi", "mountPath": "/mnt/data", "readOnly": True},
        {
            "name": "results",
            "mountPath": resampled,
            "subPath": resampled.removeprefix("/mnt/projects/"),
            "readOnly": True,
        },
        {"name": "shm", "mountPath": "/dev/shm"},
    ]
    return job


def cpu_job(
    name: str, worker: list[str], config: dict, notes: dict, resources: dict
) -> dict:
    """One CPU Job; ``worker`` is ``[module, *arguments]``."""
    _check_name(name)
    text = json.dumps(config, sort_keys=True)
    payload, payload_sha = _package_payload(package(worker[0]), text)
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys((*RUNTIME, *POOL_REQUIREMENTS)):
        command.extend(("--with", requirement))
    command.extend(("python", "-m", worker[0], "--config", CONFIG_NAME, *worker[1:]))
    settings = _cpu_settings(resources["cpu"], payload, mlflow=True)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
    )
    job = _cpu_manifest(
        name,
        _annotations(text, payload_sha, notes),
        resources,
        settings,
        _worker_bootstrap(command, payload_sha, "/scratch/artifacts"),
        None,
        "worker",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = _mounts()
    return job


def write_stages(description: str, stages: dict) -> None:
    """CLI: write each stage's ``v1 List`` to its committed evidence path."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    for path, jobs in stages.items():
        target = args.root / path
        listing = {"apiVersion": "v1", "kind": "List", "items": jobs()}
        target.write_text(json.dumps(listing, indent=2) + "\n", encoding="utf-8")
        print(path)
