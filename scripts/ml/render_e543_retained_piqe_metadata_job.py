"""Render the single E543 Kubas CPU Job offline from pinned source."""

import base64
import gzip
import hashlib
import io
import json
import subprocess
import tarfile

from scripts.ml import render_e492_nested_optimus_mitosis_job as e492
from scripts.ml import render_e536_coordinate_parity_job as e536
from scripts.ml import run_e543_retained_piqe_metadata as worker
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONTEXT,
    PAYLOAD_ENV,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
)


JOB = "mammaprint-e543-retained-piqe-metadata-20261207"
ENTRY = "scripts.ml.run_e543_retained_piqe_metadata"
WORKER = ENTRY.replace(".", "/") + ".py"
PROTOCOL = "outputs/experiment-overview/evidence/e543-retained-piqe-metadata-preregistration.md"
BASE_REVISION = "addc13d1186651f864f31148b4115d1ce33741c2"
SOURCES = tuple(
    sorted(
        {
            *e536.FILES,
            "scripts/ml/audit_e322_negative_oof_joint_matching.py",
            "scripts/ml/audit_e459_fresh_visibility_scope.py",
            "scripts/ml/audit_e465_outcome_neutral_visibility.py",
            "scripts/ml/audit_e473_original_piqe_covariates.py",
            "scripts/ml/audit_e477_retained_piqe_oof.py",
            "scripts/ml/audit_e480_format_conditioned_piqe.py",
            "scripts/ml/fit_e147_cluster_conditional_ridge.py",
            "scripts/ml/prepare_e426_blinded_he_reader_packets.py",
            "scripts/ml/prepare_e453_blinded_negative_review.py",
        }
    )
)
PROJECT = e492.PROJECT
MOUNTS = {
    "roster": e492.SOURCE_MOUNTS["roster"][1],
    "clean": f"{PROJECT}/20261206-e87-l2-augmentation-pool/clean/clean.npz",
    "reference": f"{PROJECT}/20261206-e492-nested-optimus-mitosis/predictions.private.npz",
}
RESOURCE = {"cpu": "4", "memory": "6Gi"}


def sha256(value):
    return hashlib.sha256(value).hexdigest()


def source_payload():
    # Explicit Git tree paths keep unrelated edits and locally protected inputs out.
    raw = subprocess.run(
        ["git", "archive", "--format=tar", BASE_REVISION, "--", *SOURCES],
        cwd=ROOT,
        check=True,
        capture_output=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as content:
        members = {
            member.name: member for member in content.getmembers() if member.isfile()
        }
        if set(members) != set(SOURCES):
            raise ValueError(
                "Pinned E543 package members differ from their source allowlist"
            )
        sources = {
            name: content.extractfile(members[name]).read().decode("utf-8")
            for name in SOURCES
        }
    if sha256(sources[e536.LOCK].encode()) != worker.LOCK_SHA:
        raise ValueError("Pinned E492 training source lock differs")
    for name in (WORKER, PROTOCOL):
        path = ROOT / name
        if path.is_symlink():
            raise ValueError("Expected a regular new E543 source file")
        sources[name] = path.read_bytes().decode("utf-8")
    payload = gzip.compress(json.dumps(sources, sort_keys=True).encode(), mtime=0)
    encoded = base64.b64encode(payload).decode()
    parts = {
        f"{PAYLOAD_ENV}_{part}": encoded[offset : offset + e492.PART_CHARS]
        for part, offset in enumerate(range(0, len(encoded), e492.PART_CHARS))
    }
    return parts, sha256(payload), sha256(sources[PROTOCOL].encode())


def render():
    if set(MOUNTS) != set(worker.PROTECTED):
        raise ValueError("The E543 protected mount allowlist changed")
    parts, payload_sha, protocol_sha = source_payload()
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in e492.REQUIREMENTS:
        command.extend(("--with", requirement))
    command.extend(("python", "-m", ENTRY))
    protected = (
        'if ! "$@" 2>/scratch/e543-worker.private.log; then '
        "printf '%s\\n' 'E543 stopped. See the aggregate failure stage.' >&2; exit 1; fi"
    )
    settings = _cpu_settings(RESOURCE["cpu"], "", mlflow=False)
    settings.pop(PAYLOAD_ENV)
    settings.update(
        parts,
        HOME="/scratch",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        XDG_CACHE_HOME="/scratch/.cache",
        PYTHONDONTWRITEBYTECODE="1",
    )
    prefix = "mammaprint.rationai.org/"
    job = _cpu_manifest(
        JOB,
        {
            prefix + "target-context": CONTEXT,
            prefix + "scope": worker.SCOPE,
            prefix + "source-revision": BASE_REVISION,
            prefix + "source-payload-sha256": payload_sha,
            prefix + "protocol-sha256": protocol_sha,
            prefix + "training-source-lock-sha256": worker.LOCK_SHA,
            prefix + "e480-piqe-csv-sha256": worker.historical.QC_SHA,
            prefix + "output-file": str(worker.OUTPUT),
        },
        RESOURCE,
        settings,
        e492.bootstrap(
            ["/bin/bash", "-c", protected, "e543-protected-fit", *command],
            tuple(parts),
            payload_sha,
        ),
        None,
        "e543-retained-piqe-metadata",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["enableServiceLinks"] = False
    pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] = True
    (container,) = pod["containers"]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": str(worker.PROTECTED[role]),
            "subPath": source,
            "readOnly": True,
        }
        for role, source in MOUNTS.items()
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
