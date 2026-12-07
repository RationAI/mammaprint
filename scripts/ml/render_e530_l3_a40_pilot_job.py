"""Render the one-A40 E530 operational pilot without using any data source."""

import base64
import gzip
import hashlib
import json
import shlex
import subprocess
from pathlib import Path

from scripts.ml.l3_a40_pilot_configs import TRACKING_URI
from scripts.ml.l3_a40_pilot_run import JOB
from scripts.ml.l3_a40_pilot_stage import FOOTER_SHA, MAPPING_SHA


ROOT = Path(__file__).resolve().parents[2]
BASE = "212a1cf5ceb3f1e76d4f232103e6edbaf37172cc"
CLS = "c765b909e943d04f5d9c814d32dd0a2d8eecfe92"
IMAGE = "cerit.io/rationai/base@sha256:5f4e26b1664ad124b32cdadae2cfb6bd46e966dabeed28ef80884108c3e144ef"
NAMESPACE = "rationai-jobs-ns"
WORK = "/training-scratch"
PREFIX = "mammaprint.rationai.org/"
MODELS = {
    "ml/models/aggregators/transformer.py": "95f75f78fb8e59c6985a2917e4aec7dc537021b934ff21309f63df6f453e15a4",
    "ml/models/aggregators/spatial_transformer.py": "cefe33fd319474afdfc3c721f73cf9bdaa243fa12694cdd328dd34e28e489458",
    "configs/ml/aggregator/spatial_transformer.yaml": "cb3423afb95bb8f44afa2801ef491ac19584ba0cc985d46fbc865792691fb0fa",
}
PRIMITIVES = {
    "scripts/ml/e529_l3_readiness.py": "9d59b167765d237e50e0d6940c81981397b81e7009d6e461f7f5de9252d0484d",
    "scripts/ml/e529_l3_readiness_recovery.py": "1c71981de2463cbd85635d51f3a9b3b5500d943fe5e9b75ee799e3e65237b736",
    "scripts/ml/probe_l3_final_cls_a40.py": "7a6110f49fe63cc3215bb9d9dc4c774e91f70d88e8f5ec78d8b6a7f6d43a25c5",
    "outputs/experiment-overview/evidence/e529-l3-readiness-mapping-20261207.json": MAPPING_SHA,
    "outputs/experiment-overview/evidence/e529-l3-readiness-footer-20261207.json": FOOTER_SHA,
}
HELPERS = tuple(
    f"scripts/ml/l3_a40_pilot_{stem}.py"
    for stem in ("inputs", "dataset", "configs", "stage", "telemetry", "run")
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def package():
    members = {}
    for name in (*MODELS, *PRIMITIVES, *HELPERS):
        body = (ROOT / name).read_bytes()
        expected = MODELS.get(name) or PRIMITIVES.get(name)
        if expected and digest(body) != expected:
            raise ValueError(f"{name} differs from its reviewed digest")
        members[name] = body.decode("utf-8")
    raw = gzip.compress(json.dumps(members, sort_keys=True).encode(), mtime=0)
    encoded = base64.b64encode(raw).decode("ascii")
    chunk = 72 * 1024
    parts = {
        f"E530_PAYLOAD_{i // chunk}": encoded[i : i + chunk]
        for i in range(0, len(encoded), chunk)
    }
    return parts, digest(raw)


def env_list(values):
    return [{"name": name, "value": val} for name, val in values.items()]


def resources(cpu, memory, *, gpu=False):
    requests = {"cpu": cpu, "memory": memory, "ephemeral-storage": "96Gi"}
    limits = {"cpu": cpu, "memory": memory}
    if gpu:
        requests["nvidia.com/gpu"] = limits["nvidia.com/gpu"] = "1"
    return {"requests": requests, "limits": limits}


def mount(subpath, *, read_only):
    return {
        "name": "scratch",
        "mountPath": f"{WORK}/{subpath}",
        "subPath": subpath,
        "readOnly": read_only,
    }


def checked_shell(command):
    subprocess.run(["bash", "-n"], input=command, text=True, check=True)
    # Kubelet preserves escaped shell dollar signs.
    return command.replace("$", "$$")


def render():
    parts, h = package()
    decode = (
        "import base64,gzip,hashlib,json,os\n"
        "from pathlib import Path\n"
        f"raw = base64.b64decode(''.join(os.environ.pop(k) for k in {tuple(parts)!r}), validate=True)\n"
        f"if hashlib.sha256(raw).hexdigest() != {h!r}:\n"
        "    raise ValueError('Pilot payload checksum mismatch')\n"
        "for name, text in json.loads(gzip.decompress(raw)).items():\n"
        "    target = Path(name)\n"
        "    if target.is_absolute() or '..' in target.parts:\n"
        "        raise ValueError('Invalid pilot package path')\n"
        "    target.parent.mkdir(parents=True, exist_ok=True)\n"
        "    target.write_bytes(text.encode())"
    )
    init_body = f"""set -euo pipefail
umask 077
mkdir -p {WORK}/pilot-work {WORK}/uv-python {WORK}/uv-cache {WORK}/tmp {WORK}/home
export GIT_TERMINAL_PROMPT=0
export GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0=credential.https://gitlab.ics.muni.cz.helper
export GIT_CONFIG_VALUE_0='!f() {{ if [ "$1" = get ]; then printf "%s\n" "username=$VCS_USER" "password=$VCS_PASSWORD"; fi; }}; f'
git clone --no-checkout https://github.com/RationAI/mammaprint.git {WORK}/repo
cd {WORK}/repo
git checkout --detach {BASE}
python3 -c {shlex.quote(decode)}
unset {" ".join(parts)}
uv sync --frozen
unset VCS_USER VCS_PASSWORD GIT_CONFIG_COUNT GIT_CONFIG_KEY_0 GIT_CONFIG_VALUE_0
export L3_INIT_SETUP_SECONDS="$SECONDS"
exec .venv/bin/python -B -m scripts.ml.l3_a40_pilot_stage
"""
    subprocess.run(["bash", "-n"], input=init_body, text=True, check=True)
    init = checked_shell(
        shlex.join(
            (
                "timeout",
                "--signal=TERM",
                "--kill-after=30s",
                "2h",
                "/bin/bash",
                "-c",
                init_body,
            )
        )
    )
    app = checked_shell(f"""set -euo pipefail
umask 077
cd {WORK}/repo
unset MLFLOW_RUN_ID MLFLOW_EXPERIMENT_ID MLFLOW_EXPERIMENT_NAME
unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
exec .venv/bin/python -B -m scripts.ml.l3_a40_pilot_run
""")
    env = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "UV_CACHE_DIR": f"{WORK}/uv-cache",
        "UV_PYTHON_INSTALL_DIR": f"{WORK}/uv-python",
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
    }
    init_env = env_list(
        env
        | parts
        | {
            "HOME": f"{WORK}/home",
            "TMPDIR": f"{WORK}/tmp",
            "HTTPS_PROXY": "http://proxy.ics.muni.cz:3128",
            "CUDA_VISIBLE_DEVICES": "",
            "NVIDIA_VISIBLE_DEVICES": "void",
        }
    )
    for name, key in (("VCS_USER", "username"), ("VCS_PASSWORD", "password")):
        init_env.append(
            {
                "name": name,
                "valueFrom": {
                    "secretKeyRef": {"name": "gitlab-deploy-token", "key": key}
                },
            }
        )
    app_env = env_list(
        env
        | {
            "HOME": f"{WORK}/pilot-work",
            "TMPDIR": f"{WORK}/pilot-work",
            "MPLCONFIGDIR": f"{WORK}/pilot-work/matplotlib",
            "MLFLOW_TRACKING_URI": TRACKING_URI,
            "NVIDIA_TF32_OVERRIDE": "0",
        }
    )
    security = {
        "runAsUser": 1000,
        "runAsGroup": 1000,
        "readOnlyRootFilesystem": True,
        "allowPrivilegeEscalation": False,
        "capabilities": {"drop": ["ALL"]},
    }
    common = {
        "image": IMAGE,
        "imagePullPolicy": "IfNotPresent",
        "command": ["/bin/bash", "-c"],
        "securityContext": security,
    }
    annotations = {
        PREFIX + "target-context": "kubas-cluster",
        PREFIX + "source-commit": BASE,
        PREFIX + "cls-config-source": CLS,
        PREFIX + "payload-sha256": h,
        PREFIX + "e529-mapping-receipt-sha256": MAPPING_SHA,
        PREFIX + "e529-footer-receipt-sha256": FOOTER_SHA,
        PREFIX
        + "scope": "one-full-a40-two-serial-seed0-one-epoch-train-val-operational-only",
    }
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": JOB, "namespace": NAMESPACE, "annotations": annotations},
        "spec": {
            "backoffLimit": 0,
            "activeDeadlineSeconds": 21600,
            "ttlSecondsAfterFinished": 604800,
            "template": {
                "metadata": {"labels": {"app": JOB}},
                "spec": {
                    "restartPolicy": "Never",
                    "terminationGracePeriodSeconds": 60,
                    "automountServiceAccountToken": False,
                    "securityContext": {
                        "runAsNonRoot": True,
                        "seccompProfile": {"type": "RuntimeDefault"},
                    },
                    "nodeSelector": {
                        "nvidia.com/gpu.product": "NVIDIA-A40",
                        "kubernetes.io/arch": "amd64",
                    },
                    "volumes": [
                        {
                            "name": "mapping",
                            "persistentVolumeClaim": {
                                "claimName": "projects-rw",
                                "readOnly": True,
                            },
                        },
                        {"name": "scratch", "emptyDir": {}},
                        {
                            "name": "shm",
                            "emptyDir": {"medium": "Memory", "sizeLimit": "8Gi"},
                        },
                    ],
                    "initContainers": [
                        common
                        | {
                            "name": "e530-stage",
                            "args": [init],
                            "env": init_env,
                            "resources": resources("8", "32Gi"),
                            "volumeMounts": [
                                {"name": "scratch", "mountPath": WORK},
                                {
                                    "name": "mapping",
                                    "mountPath": "/input/original-mapping.csv",
                                    "subPath": "mammaprint/data_mapping.csv",
                                    "readOnly": True,
                                },
                            ],
                        }
                    ],
                    "containers": [
                        common
                        | {
                            "name": "e530-trainer",
                            "args": [app],
                            "env": app_env,
                            "resources": resources("8", "48Gi", gpu=True),
                            "volumeMounts": [
                                *(
                                    mount(path, read_only=True)
                                    for path in (
                                        "repo",
                                        "uv-cache",
                                        "uv-python",
                                        "pilot-data",
                                    )
                                ),
                                mount("pilot-work", read_only=False),
                                {"name": "shm", "mountPath": "/dev/shm"},
                            ],
                        }
                    ],
                },
            },
        },
    }


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
