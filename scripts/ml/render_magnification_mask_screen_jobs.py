"""Render development-only CPU Jobs for the magnification and mask screen."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import re
import shlex
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[2]
CONTEXT = "kubas-cluster"
NAMESPACE = "rationai-jobs-ns"
IMAGE = "cerit.io/rationai/base@sha256:5f4e26b1664ad124b32cdadae2cfb6bd46e966dabeed28ef80884108c3e144ef"
OUTPUT_BASE = PurePosixPath("/results/magnification-mask-screen")
OUTPUT_ROOT = f"{OUTPUT_BASE}/20261204"
CONFIG_NAME = "screen-config.json"
PAYLOAD_ENV = "MAMMAPRINT_MASK_SCREEN_PAYLOAD"
LEVELS = frozenset(range(1, 6))
COMMON = (
    "preprocessing/__init__.py",
    "preprocessing/slide_statistics.py",
    "scripts/ml/magnification_mask_policies.py",
)
MODULES = {
    "pool": "pool_magnification_masks",
    "fit": "fit_magnification_mask_screen",
}
REQUIREMENTS = (
    "numpy==2.4.4",
    "scipy==1.17.1",
    "pyarrow==23.0.1",
    "pyyaml==6.0.3",
    "pandas==2.3.3",
    "scikit-learn==1.8.0",
)
POOL_REQUIREMENTS = ("mlflow==3.10.1", "requests==2.33.1")


def _mounted_path(value: str, parent: PurePosixPath, label: str) -> str:
    path = PurePosixPath(value)
    if path == parent or not path.is_relative_to(parent) or ".." in path.parts:
        raise ValueError(f"{label} must be a path below {parent}")
    return str(path)


def _validate_reference(config: dict) -> None:
    if "reference_roster" not in config:
        return
    reference = config["reference_roster"]
    if not isinstance(reference, dict) or set(reference) != {"path", "sha256"}:
        raise ValueError("reference_roster must contain a path and sha256")
    _mounted_path(reference["path"], PurePosixPath("/results"), "Reference roster")


def _read_config(path: Path) -> tuple[str, dict, str]:
    content = path.read_bytes().decode("utf-8")
    config = json.loads(content)
    levels = config.get("levels")
    if (
        not isinstance(levels, dict)
        or not levels
        or not set(levels) <= {str(level) for level in LEVELS}
    ):
        raise ValueError("Config must declare one or more eligible levels in 1-5")
    for level, entry in levels.items():
        for source in ("tissue", "cm5"):
            if set(entry[source]) != {"train", "val"}:
                raise ValueError(f"L{level} {source} must pin train and val sources")
        if entry["scores"]["mode"] not in {"embedded", "scan"}:
            raise ValueError(f"L{level} has an unknown score mode")
        _validate_reference(entry)
        if "pool_resources" in entry and entry["pool_resources"] not in (
            {"memory": "12Gi"},
            {"memory": "16Gi"},
        ):
            raise ValueError(f"L{level} pool_resources must set 12Gi or 16Gi memory")
    _validate_reference(config)
    _mounted_path(config["mapping_path"], PurePosixPath("/results"), "Mapping")
    if "mapping_sha256" in config and not re.fullmatch(
        r"[0-9a-f]{64}", config["mapping_sha256"]
    ):
        raise ValueError("Expected a lowercase SHA-256 digest for the mapping")
    output_root = _mounted_path(
        config.get("output_root", OUTPUT_ROOT), OUTPUT_BASE, "Output root"
    )
    return content, config, output_root


def _build_payload(stage: str, config: str) -> tuple[str, str]:
    paths = (*COMMON, f"scripts/ml/{MODULES[stage]}.py")
    if stage == "fit":
        paths = (*paths, "ml/__init__.py", "ml/ridge_screening.py")
    return _package_payload(paths, config)


def _package_payload(
    paths: tuple[str, ...], config: str, *, extra_files: dict[str, str] | None = None
) -> tuple[str, str]:
    files = {path: (ROOT / path).read_text(encoding="utf-8") for path in paths}
    files.update(extra_files or {})
    files[CONFIG_NAME] = config
    payload = gzip.compress(json.dumps(files, sort_keys=True).encode(), mtime=0)
    encoded = base64.b64encode(payload).decode()
    if len(encoded) > 120 * 1024:
        raise ValueError(
            "Worker payload is too large for a single environment variable"
        )
    return encoded, hashlib.sha256(payload).hexdigest()


def _worker_bootstrap(
    worker: list[str], digest: str, scratch: str, mapping: tuple[str, str] | None = None
) -> str:
    decode = [
        "import base64, gzip, hashlib, json, os",
        "from pathlib import Path",
        f"payload = base64.b64decode(os.environ.pop({PAYLOAD_ENV!r}), validate=True)",
        f'if hashlib.sha256(payload).hexdigest() != "{digest}":',
        '    raise ValueError("Worker payload checksum mismatch")',
        "for name, text in json.loads(gzip.decompress(payload)).items():",
        "    path = Path(name)",
        '    if path.is_absolute() or ".." in path.parts:',
        '        raise ValueError(f"Invalid worker payload file: {name}")',
        "    path.parent.mkdir(parents=True, exist_ok=True)",
        '    path.write_text(text, encoding="utf-8")',
    ]
    if mapping is not None:
        mapping_path, mapping_hash = mapping
        decode.extend(
            [
                f"with Path({mapping_path!r}).open('rb') as stream:",
                f'    if hashlib.file_digest(stream, "sha256").hexdigest() != "{mapping_hash}":',
                '        raise ValueError("Mapping checksum mismatch")',
            ]
        )
    return "\n".join(
        (
            "set -euo pipefail",
            "umask 077",
            "unset MLFLOW_RUN_ID",
            shlex.join(("mkdir", "-p", "/scratch/worker", scratch)),
            "cd /scratch/worker",
            shlex.join(("python3", "-c", "\n".join(decode))),
            f"unset {PAYLOAD_ENV}",
            "exec " + shlex.join(worker),
        )
    )


def _bootstrap(
    stage: str, level: int | None, config: dict, digest: str, output_root: str
) -> str:
    requirements = (
        (*REQUIREMENTS, *POOL_REQUIREMENTS) if stage == "pool" else REQUIREMENTS
    )
    worker = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in requirements:
        worker.extend(("--with", requirement))
    worker.extend(
        ("python", "-m", f"scripts.ml.{MODULES[stage]}", "--config", CONFIG_NAME)
    )
    if stage == "pool":
        worker.extend(
            (
                "--level",
                str(level),
                "--output",
                f"{output_root}/l{level}",
                "--scratch",
                "/scratch/pool",
                "--workers",
                "4",
            )
        )
    else:
        worker.extend(("--input", output_root, "--output", f"{output_root}/report"))
    mapping = (
        (config["mapping_path"], mapping_hash)
        if stage == "pool" and (mapping_hash := config.get("mapping_sha256"))
        else None
    )
    return _worker_bootstrap(worker, digest, "/scratch/pool", mapping)


def render_job(
    stage: str, config_path: Path, *, level: int | None = None, name: str | None = None
) -> dict:
    content, config, output_root = _read_config(config_path)
    if stage == "pool" and (level not in LEVELS or str(level) not in config["levels"]):
        raise ValueError("A pool Job requires an eligible --level in the config")
    if stage == "fit" and level is not None:
        raise ValueError("The fit Job takes all eligible levels from the config")
    if stage not in MODULES:
        raise ValueError(f"Unknown stage: {stage}")
    suffix = f"l{level}" if stage == "pool" else "fit"
    name = name or f"mammaprint-mask-screen-{suffix}-20261204"
    if len(name) > 61 or not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", name):
        raise ValueError("Invalid Kubernetes job name")
    payload, payload_hash = _build_payload(stage, content)
    pool = stage == "pool"
    threads = "1" if pool else "4"
    settings = _cpu_settings(threads, payload, mlflow=pool)
    has_custom_policies = any(
        "searches" in entry for entry in config["levels"].values()
    )
    memory = "10Gi" if has_custom_policies and len(config["levels"]) > 2 else "8Gi"
    if pool:
        memory = (
            config["levels"][str(level)].get("pool_resources", {}).get("memory", "12Gi")
        )
    resources = {
        "cpu": "4",
        "memory": memory,
        "ephemeral-storage": "10Gi" if pool else "6Gi",
    }
    annotations = {
        "mammaprint.rationai.org/target-context": CONTEXT,
        "mammaprint.rationai.org/source-payload-sha256": payload_hash,
        "mammaprint.rationai.org/input-config-sha256": hashlib.sha256(
            content.encode()
        ).hexdigest(),
        "mammaprint.rationai.org/stage": stage,
        "mammaprint.rationai.org/output-root": output_root,
    }
    if pool:
        annotations["mammaprint.rationai.org/level"] = str(level)
    return _cpu_manifest(
        name,
        annotations,
        resources,
        settings,
        _bootstrap(stage, level, config, payload_hash, output_root),
        "8Gi" if pool else "4Gi",
        "mask-screen",
    )


def _cpu_settings(threads: str, payload: str, *, mlflow: bool) -> dict[str, str]:
    settings = {
        "HTTPS_PROXY": "http://proxy.ics.muni.cz:3128",
        "NO_PROXY": "mlflow-s3.rationai-mlflow,svc.cluster.local,localhost,127.0.0.1",
        "UV_CACHE_DIR": "/scratch/uv-cache",
        "TMPDIR": "/scratch",
        "OPENBLAS_NUM_THREADS": threads,
        "OMP_NUM_THREADS": threads,
        "MKL_NUM_THREADS": threads,
        "CUDA_VISIBLE_DEVICES": "",
        "NVIDIA_VISIBLE_DEVICES": "void",
        PAYLOAD_ENV: payload,
    }
    if mlflow:
        settings.update(
            MLFLOW_TRACKING_URI="http://mlflow-s3.rationai-mlflow",
            MLFLOW_HTTP_REQUEST_TIMEOUT="120",
            MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR="false",
        )
    return settings


def _cpu_manifest(
    name: str,
    annotations: dict[str, str],
    resources: dict[str, str],
    settings: dict[str, str],
    command: str,
    scratch_size: str | None,
    container_name: str,
    *,
    resource_limits: dict[str, str] | None = None,
) -> dict:
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": name, "namespace": NAMESPACE, "annotations": annotations},
        "spec": {
            "backoffLimit": 0,
            "ttlSecondsAfterFinished": 604800,
            "template": {
                "metadata": {"labels": {"app": name}},
                "spec": {
                    "restartPolicy": "Never",
                    "automountServiceAccountToken": False,
                    "securityContext": {
                        "runAsNonRoot": True,
                        "seccompProfile": {"type": "RuntimeDefault"},
                    },
                    "volumes": [
                        {
                            "name": "results",
                            "persistentVolumeClaim": {"claimName": "projects-rw"},
                        },
                        {
                            "name": "scratch",
                            "emptyDir": {"sizeLimit": scratch_size}
                            if scratch_size
                            else {},
                        },
                    ],
                    "containers": [
                        {
                            "name": container_name,
                            "image": IMAGE,
                            "imagePullPolicy": "IfNotPresent",
                            "command": ["/bin/bash", "-c"],
                            "args": [command],
                            "env": [
                                {"name": key, "value": value}
                                for key, value in settings.items()
                            ],
                            "resources": {
                                "requests": resources,
                                "limits": resources
                                if resource_limits is None
                                else resource_limits,
                            },
                            "securityContext": {
                                "runAsUser": 1000,
                                "runAsGroup": 1000,
                                "allowPrivilegeEscalation": False,
                                "capabilities": {"drop": ["ALL"]},
                            },
                            "volumeMounts": [
                                {
                                    "name": "results",
                                    "mountPath": "/results",
                                    "subPath": "mammaprint",
                                },
                                {"name": "scratch", "mountPath": "/scratch"},
                            ],
                        }
                    ],
                },
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=tuple(MODULES))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--level", type=int, choices=sorted(LEVELS))
    parser.add_argument("--job-name")
    args = parser.parse_args()
    job = render_job(args.stage, args.config, level=args.level, name=args.job_name)
    print(json.dumps(job, indent=2))


if __name__ == "__main__":
    main()
