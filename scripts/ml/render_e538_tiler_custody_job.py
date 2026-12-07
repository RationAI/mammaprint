"""Render the single E538 CPU tiler custody Job offline."""

import json

from scripts.ml import render_e492_nested_optimus_mitosis_job as e492
from scripts.ml import render_e536_coordinate_parity_job as e536
from scripts.ml import run_e538_tiler_custody as e538
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONTEXT,
    PAYLOAD_ENV,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
)


JOB = "mammaprint-e538-cm5-tiler-custody-20261207"
ENTRY = "scripts.ml.run_e538_tiler_custody"
COMPANION = "scripts/ml/h1_l2_tile_budget_e537_inputs.py"
COMPANION_SHA = "afc0b7b109d75ccfd282cd667679b163542c542d638f51ac4b13fe1244e86130"
TRANSPORT = "scripts/ml/run_e536_coordinate_parity.py"
TRANSPORT_SHA = "5de1e10416cf1a1e7b530757a42feec8c22abd557fd586cce2e07165dcf3ebe5"
E537_RECEIPT = e538.scorer.E537_AGGREGATE.relative_to(ROOT).as_posix()
MOUNTS = {role: e492.SOURCE_MOUNTS[role][1] for role in ("roster", "mapping")}
FILES = tuple(
    dict.fromkeys(
        (
            *e536.FILES,
            "scripts/ml/audit_e509_p1_pairing.py",
            "scripts/ml/p1_region_statistics.py",
            "scripts/ml/pool_e105_l2_conditional_evidence.py",
            "scripts/ml/pool_e145_cluster_conditional.py",
            "scripts/ml/pool_e150_cluster_feature_cache.py",
            COMPANION,
            E537_RECEIPT,
            ENTRY.replace(".", "/") + ".py",
        )
    )
)


def render():
    for name, digest in (
        (e536.LOCK, e538.scorer.original.binder.LOCK_SHA),
        (e536.COMPILER, e536.COMPILER_SHA),
        (TRANSPORT, TRANSPORT_SHA),
        (COMPANION, COMPANION_SHA),
        (E537_RECEIPT, e538.scorer.E537_AGGREGATE_SHA),
    ):
        e492.verify_pin(ROOT / name, digest)
    if set(MOUNTS) != set(e538.PROTECTED):
        raise ValueError("Fixed E538 protected mount allowlist changed")
    parts, digest = e492.package_payload(FILES, "{}", preserve_newlines=True)
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in e492.REQUIREMENTS:
        command.extend(("--with", requirement))
    command.extend(("python", "-m", ENTRY))
    settings = _cpu_settings("2", "", mlflow=False)
    settings.pop(PAYLOAD_ENV)
    settings.update(
        parts,
        HOME="/scratch",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        XDG_CACHE_HOME="/scratch/.cache",
        PYTHONDONTWRITEBYTECODE="1",
    )
    prefix = "mammaprint.rationai.org/"
    limits = {"cpu": "2", "memory": "4Gi"}
    job = _cpu_manifest(
        JOB,
        {
            prefix + "target-context": CONTEXT,
            prefix + "scope": e538.SCOPE,
            prefix + "source-payload-sha256": digest,
            prefix + "frozen-e536-transport-sha256": TRANSPORT_SHA,
            prefix + "scorer-geometry-sha256": COMPANION_SHA,
            prefix + "e537-aggregate-sha256": e538.scorer.E537_AGGREGATE_SHA,
            prefix + "output-file": str(e538.OUTPUT),
        },
        limits | {"ephemeral-storage": "2Gi"},
        settings,
        e492.bootstrap(command, tuple(parts), digest),
        None,
        "e538-tiler-custody",
        resource_limits=limits,
    )
    job["spec"]["activeDeadlineSeconds"] = 1200
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] = True
    pod["enableServiceLinks"] = False
    (container,) = pod["containers"]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": str(e538.PROTECTED[role]),
            "subPath": source,
            "readOnly": True,
        }
        for role, source in MOUNTS.items()
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
