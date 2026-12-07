import base64
import gzip
import hashlib
import json
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

from tests.test_l3_final_cls_gpu_probe import measured


REPO = Path(__file__).resolve().parents[1]
EVIDENCE = REPO / "outputs/experiment-overview/evidence"
SCOPE = json.loads(
    (
        EVIDENCE / "mp-l3-transformer-mig24-final-cls-probe-offline-20261207.json"
    ).read_bytes()
)["scope"]
WORKER = REPO / "scripts/ml/probe_l3_final_cls_gpu.py"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO)


def verify_payload(manifest):
    (container,) = manifest["spec"]["template"]["spec"]["containers"]
    script, _, old, overlay, patch_sha, plain, spatial, encoded, worker_sha = container[
        "args"
    ]
    assert old == SCOPE["source"]
    assert base64.b64decode(encoded) == WORKER.read_bytes()
    assert sha(base64.b64decode(encoded)) == worker_sha == SCOPE["worker_sha256"]
    patch = gzip.decompress(base64.b64decode(overlay))
    assert sha(patch) == patch_sha == SCOPE["model_overlay_sha256"]
    paths = (
        "ml/models/aggregators/transformer.py",
        "ml/models/aggregators/spatial_transformer.py",
    )
    with tempfile.TemporaryDirectory() as temp:
        scratch = Path(temp)
        for path in paths:
            file = scratch / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(git("show", f"{old}:{path}"))
        subprocess.run(
            ["git", "apply", "--check"], cwd=scratch, input=patch, check=True
        )
        subprocess.run(["git", "apply"], cwd=scratch, input=patch, check=True)
        assert [sha((scratch / path).read_bytes()) for path in paths] == [
            plain,
            spatial,
        ]
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    assert [v["name"] for v in manifest["spec"]["template"]["spec"]["volumes"]] == [
        "scratch",
        "shm",
    ]
    assert container["resources"]["requests"]["nvidia.com/mig-2g.24gb"] == "1"
    assert [
        name
        for name in container["resources"]["requests"]
        if name.startswith("nvidia.com/")
    ] == ["nvidia.com/mig-2g.24gb"]
    assert manifest["spec"]["template"]["spec"]["automountServiceAccountToken"] is False
    assert manifest["spec"]["backoffLimit"] == 0
    assert not any("mlflow" in value["name"].lower() for value in container["env"])
    return script


def verify_modes(script, dense_timeout):
    tail = script[
        script.index("printf '%s\\n' 'Starting matched dense synthetic reference'") :
    ]
    with tempfile.TemporaryDirectory() as temp:
        scratch = Path(temp)
        outputs = {
            "dense": measured("dense", 21_000, 21_350),
            "cls": measured("cls", 17_200, 17_480),
        }
        for key, data in outputs.items():
            (scratch / f"{key}.json").write_text(json.dumps(data) + "\n")
        tail = tail.replace(
            "/training-scratch/e524_dense.json", str(scratch / "e524_dense.json")
        )
        tail = tail.replace(
            "/training-scratch/e524_cls.json", str(scratch / "e524_cls.json")
        )
        tail = tail.replace(
            ".venv/bin/python -u /training-scratch/e524_probe.py", "worker"
        )
        preamble = f"""set -euo pipefail
export PYTHONPATH={shlex.quote(str(REPO))}
worker() {{
  case "$1" in
    dense|cls) cat {shlex.quote(str(scratch))}/"$1.json" ;;
    pair) command {shlex.quote(sys.executable)} {shlex.quote(str(WORKER))} "$@" ;;
  esac
}}
timeout() {{
  test "$1" = --signal=TERM
  test "$2" = --kill-after=15s
  test "$3" = 360s
  shift 3
  if [[ "$2" = dense && {int(dense_timeout)} = 1 ]]; then
    return 124
  fi
  "$@"
}}
"""
        result = subprocess.run(
            ["bash", "-c", preamble + tail], capture_output=True, text=True, check=False
        )
        assert not result.stderr, result.stderr
        receipts = [
            json.loads(line)
            for line in result.stdout.splitlines()
            if line.startswith("{")
        ]
        if dense_timeout:
            assert result.returncode == 1 and [row["mode"] for row in receipts] == [
                "cls",
                "pair",
            ]
            assert (
                receipts[-1]["status"] == "invalid_pair"
                and receipts[-1]["dense_child_exit"] == 124
            )
        else:
            assert result.returncode == 0 and [row["mode"] for row in receipts] == [
                "dense",
                "cls",
                "pair",
            ]
            assert (
                receipts[-1]["status"] == "measured_pair"
                and receipts[-1]["passes_pair_gate"] is True
            )


def test_reviewed_manifest_payload_and_pair_settlement():
    raw = (EVIDENCE / SCOPE["manifest"]).read_bytes()
    assert sha(raw) == SCOPE["sha256"]
    script = verify_payload(json.loads(raw))
    verify_modes(script, False)
    verify_modes(script, True)


def test_renderer_reproduces_approved_manifest(tmp_path):
    output = tmp_path / SCOPE["manifest"]
    scope = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "scripts.ml.render_l3_final_cls_gpu_probe",
            "--output",
            str(output),
        ],
        cwd=REPO,
    )
    assert json.loads(scope) == SCOPE
    assert output.read_bytes() == (EVIDENCE / SCOPE["manifest"]).read_bytes()
