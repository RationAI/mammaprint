"""Render the fixed seven-arm E492 CPU Job without submitting it."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import re
import shlex
from pathlib import Path

from scripts.ml.render_e85_e86_storage_local_fit import PACKAGE, RUNTIME
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    PAYLOAD_ENV,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
)


JOB_NAME = "mammaprint-e492-nested-optimus-mitosis-20261206"
ORIGINAL_MANIFEST = (
    "outputs/mask-error-driven-loop-20261205/e492-optimus-mitosis/e492-job.json"
)
ORIGINAL_MANIFEST_SHA = (
    "30291f5a8690a0aaf57dca9dacddfb1abbe92d1da019fe100b01731360eb5171"
)
OUTPUT_NAME = "20261206-e492-nested-optimus-mitosis"
PROJECT = "mammaprint/magnification-mask-screen"
OUT_MOUNT = "/fit-output"
STORAGE = f"/mnt/projects/{PROJECT}/{OUTPUT_NAME}"
SOURCE_MOUNTS = {
    "roster": ("/fit-input/roster.csv", f"{PROJECT}/20261204/report/roster.csv"),
    "mapping": ("/fit-input/data_mapping.csv", "mammaprint/data_mapping.csv"),
    "l2-pool": ("/fit-input/l2-pooled.npz", f"{PROJECT}/20261204/l2/pooled.npz"),
    "l1-pool": (
        "/fit-input/l1-pooled.npz",
        f"{PROJECT}/20261205-e90-l1-optimus-cm5-split-pool/pooled.npz",
    ),
    "l1-manifest": (
        "/fit-input/l1-manifest.json",
        f"{PROJECT}/20261205-e90-l1-optimus-cm5-split-pool/manifest.json",
    ),
}
BINDER_FILE = "scripts/ml/assemble_e492_train_inputs.py"
FITTER_FILE = "scripts/ml/run_e492_nested_optimus_mitosis.py"
OPERATOR_FILE = "scripts/ml/run_e492_protected_fit.py"
ATTESTATION = (
    "outputs/mask-error-driven-loop-20261205/e153-e130-training-attestation.json"
)
ATTESTATION_SHA = "00c56b66991bc590ef979f126a5effa4c40bcc333481cca4c1e6d044d4d23208"
MODEL_ARMS = (
    "raw_l2_cm5_alpha100",
    "stack_l2_cm5",
    "stack_l2_cm5_mitosis",
    "stack_l1_virchow2_cm5",
    "stack_l1_virchow2_cm5_mitosis",
    "stack_l1_optimus_1_cm5",
    "stack_l1_optimus_1_cm5_mitosis",
)
REQUIREMENTS = RUNTIME
BASE_FILES = (
    *PACKAGE,
    "scripts/ml/e147_cluster_feature_contract.py",
    "scripts/ml/e153_training_attestation.py",
    "scripts/ml/fit_optimus_l1_benchmark.py",
    BINDER_FILE,
    FITTER_FILE,
    OPERATOR_FILE,
    ATTESTATION,
)
SHA256 = re.compile(r"[0-9a-f]{64}")
PART_CHARS = 72 * 1024


def package_payload(
    files: tuple[str, ...],
    config: str,
    *,
    preserve_newlines: bool = False,
    extra_files: dict[str, str] | None = None,
) -> tuple[dict, str]:
    members = {
        name: (
            (ROOT / name).read_bytes().decode("utf-8")
            if preserve_newlines
            else (ROOT / name).read_text(encoding="utf-8")
        )
        for name in files
    }
    members.update(extra_files or {})
    members[CONFIG_NAME] = config
    content = gzip.compress(json.dumps(members, sort_keys=True).encode(), mtime=0)
    encoded = base64.b64encode(content).decode()
    parts = {
        f"{PAYLOAD_ENV}_{part}": encoded[offset : offset + PART_CHARS]
        for part, offset in enumerate(range(0, len(encoded), PART_CHARS))
    }
    if len(parts) > 3:
        raise ValueError("The fixed E492 source payload has grown beyond three chunks")
    return parts, hashlib.sha256(content).hexdigest()


def bootstrap(
    worker: list[str], parts: tuple[str, ...], digest: str, *, scratch="/scratch/e492"
) -> str:
    decode = (
        "import base64, gzip, hashlib, json, os\n"
        "from pathlib import Path\n"
        f"encoded = ''.join(os.environ.pop(name) for name in {parts!r})\n"
        "payload = base64.b64decode(encoded, validate=True)\n"
        f"if hashlib.sha256(payload).hexdigest() != {digest!r}:\n"
        "    raise ValueError('Worker payload checksum mismatch')\n"
        "for name, text in json.loads(gzip.decompress(payload)).items():\n"
        "    path = Path(name)\n"
        "    if path.is_absolute() or '..' in path.parts:\n"
        "        raise ValueError('Invalid packaged worker path')\n"
        "    path.parent.mkdir(parents=True, exist_ok=True)\n"
        "    path.write_text(text, encoding='utf-8')"
    )
    return "\n".join(
        (
            "set -euo pipefail",
            "umask 077",
            "unset MLFLOW_RUN_ID",
            shlex.join(("mkdir", "-p", "/scratch/worker", scratch)),
            "cd /scratch/worker",
            shlex.join(("python3", "-c", decode)),
            shlex.join(("unset", *parts)),
            "exec " + shlex.join(worker),
        )
    )


def verify_pin(path: Path, expected: str) -> None:
    if (
        not SHA256.fullmatch(expected)
        or hashlib.sha256(path.read_bytes()).hexdigest() != expected
    ):
        raise ValueError(f"{path.name} differs from its reviewed SHA-256")


def render(
    input_lock: Path,
    lock_sha: str,
    binder_sha: str,
    fitter_sha: str,
    *,
    retry_1: bool = False,
) -> dict:
    lock_relative = input_lock.resolve(strict=True).relative_to(ROOT)
    if not lock_relative.is_relative_to("outputs"):
        raise ValueError("The reviewed E492 lock must be under the repository outputs")
    for path, digest in (
        (input_lock, lock_sha),
        (ROOT / BINDER_FILE, binder_sha),
        (ROOT / FITTER_FILE, fitter_sha),
        (ROOT / ATTESTATION, ATTESTATION_SHA),
    ):
        verify_pin(path, digest)
    lock = json.loads(input_lock.read_bytes())
    if (
        any(
            lock.get(name) != value
            for name, value in {
                "experiment": "E492",
                "schema_version": 1,
                "scope": "train_only",
                "training_rows": 1428,
                "normalized_family_count": 1413,
                "detector_expected_bytes": 265746,
            }.items()
        )
        or len(lock.get("detector_shards", ())) != 32
    ):
        raise ValueError("The reviewed E492 scope or detector request budget changed")
    config = json.dumps(
        {
            "binder": {
                "lock": {"path": str(lock_relative), "sha256": lock_sha},
                "sources": {name: pair[0] for name, pair in SOURCE_MOUNTS.items()},
            },
            "fitter_sha256": fitter_sha,
            "model_arms": MODEL_ARMS,
        },
        sort_keys=True,
    )
    files = (*BASE_FILES, str(lock_relative))
    parts, source_sha = package_payload(files, config)
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in REQUIREMENTS:
        command.extend(("--with", requirement))
    command.extend(
        (
            "python",
            "-m",
            "scripts.ml.run_e492_protected_fit",
            "--config",
            CONFIG_NAME,
            "--output",
            f"{OUT_MOUNT}/{OUTPUT_NAME}",
            "--scratch",
            "/scratch/e492",
        )
    )
    settings = _cpu_settings("4", "", mlflow=True)
    settings.pop(PAYLOAD_ENV)
    settings.update(parts)
    settings.update(
        HOME="/scratch",
        PYTHONHASHSEED="20261206",
        PYTHONDONTWRITEBYTECODE="1",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        XDG_CACHE_HOME="/scratch/.cache",
    )
    prefix = "mammaprint.rationai.org/"
    limits = {"cpu": "4", "memory": "6Gi"}
    annotations = {
        prefix + "target-context": CONTEXT,
        prefix + "stage": "e492-nested-optimus-mitosis",
        prefix + "input-lock-sha256": lock_sha,
        prefix + "binder-sha256": binder_sha,
        prefix + "fitter-sha256": fitter_sha,
        prefix + "source-payload-sha256": source_sha,
        prefix + "input-config-sha256": hashlib.sha256(config.encode()).hexdigest(),
        prefix + "output-root": STORAGE,
    }
    job_name = JOB_NAME
    if retry_1:
        original_path = ROOT / ORIGINAL_MANIFEST
        verify_pin(original_path, ORIGINAL_MANIFEST_SHA)
        original = json.loads(original_path.read_bytes())["metadata"]["annotations"]
        for key in ("input-lock-sha256", "fitter-sha256", "input-config-sha256"):
            if annotations[prefix + key] != original[prefix + key]:
                raise ValueError(f"The E492 retry must retain the original {key}")
        if binder_sha == original[prefix + "binder-sha256"]:
            raise ValueError("The E492 retry must package the corrected binder")
        annotations[prefix + "retry-of-manifest-sha256"] = ORIGINAL_MANIFEST_SHA
        job_name = f"{JOB_NAME}-r1"
    manifest = _cpu_manifest(
        job_name,
        annotations,
        limits | {"ephemeral-storage": "4Gi"},
        settings,
        bootstrap(command, tuple(parts), source_sha),
        None,
        "e492-nested-optimus-mitosis",
        resource_limits=limits,
    )
    container = manifest["spec"]["template"]["spec"]["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {"name": "results", "mountPath": mount, "subPath": source, "readOnly": True}
        for mount, source in SOURCE_MOUNTS.values()
    ] + [
        {"name": "results", "mountPath": OUT_MOUNT, "subPath": PROJECT},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-lock", type=Path, required=True)
    parser.add_argument("--input-lock-sha256", required=True)
    parser.add_argument("--binder-sha256", required=True)
    parser.add_argument("--fitter-sha256", required=True)
    parser.add_argument("--retry-1", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            render(
                args.input_lock,
                args.input_lock_sha256,
                args.binder_sha256,
                args.fitter_sha256,
                retry_1=args.retry_1,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
