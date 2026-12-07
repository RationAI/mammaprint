"""Render the review-only GPU proposal. This script makes no network calls."""

import argparse
import base64
import gzip
import hashlib
import json
import subprocess
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
WORKER = Path(__file__).with_name("probe_l3_final_cls_gpu.py")
OLD = "212a1cf5ceb3f1e76d4f232103e6edbaf37172cc"
CANDIDATE = "c765b909e943d04f5d9c814d32dd0a2d8eecfe92"
NAME = "mp-l3-transformer-mig24-final-cls-probe-20261207"
MODEL_PATHS = (
    "ml/models/aggregators/transformer.py",
    "ml/models/aggregators/spatial_transformer.py",
)
SOURCE_MANIFEST = (
    REPO
    / "outputs/experiment-overview/evidence/mp-l3-transformer-mig24-memory-probe-20261207.json"
)
OLD_MANIFEST_SHA = "eaa2b9a729af0cae17a7214f36fe1f06d0cc48f78ac8542bb6c5f63fd3ea2f6f"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    prior = SOURCE_MANIFEST.read_bytes()
    assert sha(prior) == OLD_MANIFEST_SHA
    manifest = json.loads(prior)
    observed = set(
        git(
            "diff",
            "--name-only",
            OLD,
            CANDIDATE,
            "--",
            "ml/models",
            "ml/__init__.py",
            "ml/typing.py",
            "uv.lock",
            "pyproject.toml",
            "scripts/ml/training_batch_resources.py",
        )
        .decode()
        .splitlines()
    )
    assert observed == set(MODEL_PATHS)
    patch = git("diff", "--binary", OLD, CANDIDATE, "--", *MODEL_PATHS)
    patch_payload = base64.b64encode(gzip.compress(patch, mtime=0)).decode("ascii")
    worker = WORKER.read_bytes()
    worker_payload = base64.b64encode(worker).decode("ascii")
    script = r"""set -euo pipefail
E524_WORK=/training-scratch/repo
export GIT_TERMINAL_PROMPT=0
export GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0=credential.https://gitlab.ics.muni.cz.helper
export GIT_CONFIG_VALUE_0='!f() { if [ "$1" = get ]; then printf "%s\n" "username=$VCS_USER" "password=$VCS_PASSWORD"; fi; }; f'
git clone --no-checkout https://github.com/RationAI/mammaprint.git "$E524_WORK"
git -C "$E524_WORK" checkout --detach "$1"
cd "$E524_WORK"
printf '%s' "$2" | base64 --decode | gzip -dc > /training-scratch/e524.patch
printf '%s  %s\n' "$3" /training-scratch/e524.patch | sha256sum --check --status
git apply --check /training-scratch/e524.patch
git apply /training-scratch/e524.patch
printf '%s  %s\n' "$4" ml/models/aggregators/transformer.py "$5" ml/models/aggregators/spatial_transformer.py | sha256sum --check --status
printf '%s' "$6" | base64 --decode > /training-scratch/e524_probe.py
printf '%s  %s\n' "$7" /training-scratch/e524_probe.py | sha256sum --check --status
uv sync --frozen
unset VCS_USER VCS_PASSWORD GIT_CONFIG_COUNT GIT_CONFIG_KEY_0 GIT_CONFIG_VALUE_0
export PYTHONPATH="$E524_WORK"
printf '%s\n' 'Starting matched dense synthetic reference'
E524_DENSE_STATUS=0
timeout --signal=TERM --kill-after=15s 360s .venv/bin/python -u /training-scratch/e524_probe.py dense > /training-scratch/e524_dense.json || E524_DENSE_STATUS=$?
cat /training-scratch/e524_dense.json
printf '%s\n' 'Starting matched CLS-query synthetic candidate'
E524_CLS_STATUS=0
timeout --signal=TERM --kill-after=15s 360s .venv/bin/python -u /training-scratch/e524_probe.py cls > /training-scratch/e524_cls.json || E524_CLS_STATUS=$?
cat /training-scratch/e524_cls.json
.venv/bin/python -u /training-scratch/e524_probe.py pair /training-scratch/e524_dense.json "$E524_DENSE_STATUS" /training-scratch/e524_cls.json "$E524_CLS_STATUS"
"""
    metadata = manifest["metadata"]
    metadata["name"] = NAME
    del metadata["annotations"]["mammaprint.rationai.org/batch-id"]
    metadata["annotations"]["mammaprint.rationai.org/e524-candidate-commit"] = CANDIDATE
    metadata["annotations"]["mammaprint.rationai.org/e524-worker-sha256"] = sha(worker)
    metadata["annotations"]["mammaprint.rationai.org/e524-model-overlay-sha256"] = sha(
        patch
    )
    pod = manifest["spec"]["template"]
    pod["metadata"]["labels"]["app"] = NAME
    spec = pod["spec"]
    spec["volumes"] = [
        volume for volume in spec["volumes"] if volume["name"] != "projects"
    ]
    (container,) = spec["containers"]
    container["name"] = "synthetic-probe"
    container["volumeMounts"] = [
        m for m in container["volumeMounts"] if m["name"] != "projects"
    ]
    container["env"] = [
        p
        for p in container["env"]
        if not p["name"].startswith("MLFLOW_") and p["name"] != "TRAIN_POD_UID"
    ]
    model_hashes = [sha(git("show", f"{CANDIDATE}:{path}")) for path in MODEL_PATHS]
    container["args"] = [
        script,
        "e524-probe",
        OLD,
        patch_payload,
        sha(patch),
        *model_hashes,
        worker_payload,
        sha(worker),
    ]
    subprocess.run(["bash", "-n"], input=script.encode(), check=True)
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "manifest": output.name,
                "sha256": sha(output.read_bytes()),
                "bytes": output.stat().st_size,
                "source": OLD,
                "candidate": CANDIDATE,
                "model_overlay_sha256": sha(patch),
                "worker_sha256": sha(worker),
                "target": "kubas-cluster/rationai-jobs-ns",
                "image": container["image"],
                "resources": container["resources"],
                "bounded_gpu_modes": 2,
                "seconds_per_mode": 360,
                "termination_grace_seconds_per_mode": 15,
                "concurrent_gpu_processes": 1,
                "active_deadline_seconds": manifest["spec"]["activeDeadlineSeconds"],
                "project_mounts": 0,
                "raw_bag_inputs": False,
                "model_data_outputs": False,
                "runtime_first_block_backend_profiled": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
