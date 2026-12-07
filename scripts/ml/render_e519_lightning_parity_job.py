"""Render the fixed E519 CPU Job from a committed source snapshot."""

import argparse
import base64
import gzip
import hashlib
import json
import re
import subprocess

from scripts.ml.render_e517_cached_mean_job import AUGMENTED, INPUTS
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONTEXT,
    ROOT,
    _cpu_manifest,
)


JOB = "mammaprint-e519-l2-cache-lightning-cpu-20261207"
CACHE_ANCESTOR = "95df11e64bb3de878544b41194b5b40d9e9c2c80"
ENTRY = "scripts.ml.run_e519_lightning_parity"
ARCHIVE_PATHS = (
    "configs",
    "ml",
    "pyproject.toml",
    "uv.lock",
    "README.md",
    "LICENCE",
    "scripts/ml/benchmark_l2_cached_means.py",
    ENTRY.replace(".", "/") + ".py",
)


def archive(source):
    if not re.fullmatch(r"[0-9a-f]{40}", source):
        raise ValueError("An exact committed source SHA is required")
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", CACHE_ANCESTOR, source],
        cwd=ROOT,
        check=True,
    )
    tarball = subprocess.check_output(
        ["git", "archive", "--format=tar", source, *ARCHIVE_PATHS], cwd=ROOT
    )
    return gzip.compress(tarball, mtime=0)


def render(source):
    payload = archive(source)
    digest = hashlib.sha256(payload).hexdigest()
    encoded = base64.b64encode(payload).decode()
    chunks = {
        f"E519_SOURCE_PART_{i}": encoded[offset : offset + 60_000]
        for i, offset in enumerate(range(0, len(encoded), 60_000))
    }
    names = list(chunks)
    if len(encoded) > 800_000:
        raise ValueError("The sealed source is too large for the Job manifest")
    expansions = " ".join(f'"${{{name}}}"' for name in names)
    bootstrap = "\n".join(
        (
            "set -euo pipefail",
            "umask 077",
            "mkdir -p /scratch/source /scratch/tmp",
            f"printf '%s' {expansions} | base64 --decode > /scratch/source.tar.gz",
            f"printf '%s  %s\\n' {digest} /scratch/source.tar.gz | sha256sum --check --status",
            f"unset {' '.join(names)}",
            "tar --extract --gzip --file=/scratch/source.tar.gz --directory=/scratch/source --no-same-owner",
            "rm /scratch/source.tar.gz",
            "cd /scratch/source",
            "export GIT_TERMINAL_PROMPT=0 GIT_CONFIG_COUNT=1",
            "export GIT_CONFIG_KEY_0=credential.https://gitlab.ics.muni.cz.helper",
            'export GIT_CONFIG_VALUE_0=\'!f() { if [ "$1" = get ]; then printf "%s\\n" "username=$VCS_USER" "password=$VCS_PASSWORD"; fi; }; f\'',
            "uv sync --frozen --no-dev --no-install-project --python 3.12 > /scratch/dependencies.log 2>&1 || { echo 'E519 dependency setup failed'; exit 1; }",
            "unset VCS_USER VCS_PASSWORD GIT_CONFIG_COUNT GIT_CONFIG_KEY_0 GIT_CONFIG_VALUE_0",
            f"exec .venv/bin/python -m {ENTRY} --roster /inputs/roster.csv --augmented /inputs/augmented --scratch /scratch/e519",
        )
    )
    env = {
        "HOME": "/scratch",
        "XDG_CACHE_HOME": "/scratch/.cache",
        "TMPDIR": "/scratch/tmp",
        "UV_CACHE_DIR": "/scratch/uv-cache",
        "UV_PYTHON_INSTALL_DIR": "/scratch/uv-python",
        "HTTPS_PROXY": "http://proxy.ics.muni.cz:3128",
        "NO_PROXY": "mlflow-s3.rationai-mlflow,svc.cluster.local,localhost,127.0.0.1",
        "CUDA_VISIBLE_DEVICES": "",
        "NVIDIA_VISIBLE_DEVICES": "void",
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1",
        "MLFLOW_DISABLE_TELEMETRY": "true",
        "E519_SOURCE_COMMIT": source,
        **chunks,
    }
    prefix = "mammaprint.rationai.org/"
    manifest = _cpu_manifest(
        JOB,
        {
            prefix + "target-context": CONTEXT,
            prefix
            + "scope": "cpu-lightning-parity-generated-targets-e517-train-and-archived-validation",
            prefix + "source-commit": source,
            prefix + "cache-ancestor": CACHE_ANCESTOR,
            prefix + "source-payload-sha256": digest,
            prefix + "output-file": "/scratch/e519/aggregate.json",
        },
        {"cpu": "4", "memory": "12Gi", "ephemeral-storage": "36Gi"},
        env,
        bootstrap,
        "32Gi",
        "parity",
    )
    manifest["spec"]["activeDeadlineSeconds"] = 7200
    pod = manifest["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] = True
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    roster, mount, _ = INPUTS["roster"]
    container["volumeMounts"] = [
        {"name": "results", "mountPath": mount, "subPath": roster, "readOnly": True},
        {
            "name": "results",
            "mountPath": "/inputs/augmented",
            "subPath": AUGMENTED,
            "readOnly": True,
        },
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    for name, key in (("VCS_USER", "username"), ("VCS_PASSWORD", "password")):
        container["env"].append(
            {
                "name": name,
                "valueFrom": {
                    "secretKeyRef": {"name": "gitlab-deploy-token", "key": key}
                },
            }
        )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(render(args.source_commit), indent=2))


if __name__ == "__main__":
    main()
