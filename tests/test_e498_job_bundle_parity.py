import base64
import gzip
import hashlib
import json
import os
import shlex
import subprocess
import sys

from scripts.ml import render_e492_nested_optimus_mitosis_job as shared
from scripts.ml import render_e498_l1_cm5_feature_fusion_job as e498


def test_byte_preserving_payload_survives_actual_unpacker(tmp_path, monkeypatch):
    sources = {"lf.csv": b"arm,auroc\nH1,0.8\n", "crlf.csv": b"arm,auroc\r\nH1,0.8\r\n"}
    for path, body in sources.items():
        (tmp_path / path).write_bytes(body)
    monkeypatch.setattr(shared, "ROOT", tmp_path)
    parts, digest = shared.package_payload(tuple(sources), "{}", preserve_newlines=True)
    script = shared.bootstrap([sys.executable, "-c", "pass"], tuple(parts), digest)
    pinned_dir = shlex.quote(str(tmp_path / "worker"))
    script = script.replace("/scratch/worker /scratch/e492", pinned_dir, 1).replace(
        "cd /scratch/worker", f"cd {pinned_dir}", 1
    )
    subprocess.run(
        ["bash", "-c", script],
        cwd=tmp_path,
        env=dict(os.environ) | parts,
        capture_output=True,
        check=True,
    )
    for path, body in sources.items():
        assert (tmp_path / "worker" / path).read_bytes() == body


def packaged_metrics(job):
    container = job["spec"]["template"]["spec"]["containers"][0]
    parts = {
        row["name"]: row["value"]
        for row in container["env"]
        if row["name"].startswith(f"{e498.PAYLOAD_ENV}_")
    }
    archive = json.loads(
        gzip.decompress(
            base64.b64decode(
                "".join(parts[name] for name in sorted(parts)), validate=True
            )
        )
    )
    return archive[e498.PARITY_TABLE].encode("utf-8")


def test_e498_retry_restores_original_parity_csv_without_changing_reviewed_original():
    fitter_sha = hashlib.sha256((e498.ROOT / e498.FITTER).read_bytes()).hexdigest()
    initial = e498.render(fitter_sha)
    retry = e498.render(fitter_sha, retry_1=True)
    old_job = (
        e498.ROOT
        / "outputs/mask-error-driven-loop-20261205/e498-l1-feature-fusion/e498-job.json"
    )

    assert (json.dumps(initial, indent=2) + "\n").encode() == old_job.read_bytes()
    assert retry["metadata"]["name"] == e498.RETRY_JOB_NAME
    raw = (e498.ROOT / e498.PARITY_TABLE).read_bytes()
    assert b"\r\n" in raw
    assert packaged_metrics(initial) == raw.replace(b"\r\n", b"\n")
    assert packaged_metrics(retry) == raw
    assert hashlib.sha256(packaged_metrics(retry)).hexdigest() == e498.PARITY_SHA
