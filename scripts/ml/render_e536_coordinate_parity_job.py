"""Render the single E536 CPU coordinate verification Job offline."""

import json

from scripts.ml import render_e492_nested_optimus_mitosis_job as e492
from scripts.ml import run_e536_coordinate_parity as e536
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONTEXT,
    PAYLOAD_ENV,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
)


JOB = "mammaprint-e536-coordinate-parity-20261207"
ENTRY = "scripts.ml.run_e536_coordinate_parity"
MOUNTED_MEMBERSHIP = f"{e492.PROJECT}/20261206-e180-input/membership"
MOUNTS = {
    "roster": e492.SOURCE_MOUNTS["roster"][1],
    "mapping": e492.SOURCE_MOUNTS["mapping"][1],
    "membership_manifest": f"{MOUNTED_MEMBERSHIP}/manifest.json",
    "membership_packet": f"{MOUNTED_MEMBERSHIP}/membership.npz",
}
LOCK = "outputs/experiment-overview/evidence/e492-training-source-lock-20261206.json"
COMPILER = "scripts/ml/h1_l2_tile_budget_inputs.py"
COMPILER_SHA = "45448033707f065d03db1f97f5f5404c075137b6cd1ab46a06afb5455768d11c"
FILES = (
    *(name for name in e492.BASE_FILES if name != e492.ATTESTATION),
    "scripts/ml/e180_tissue_membership_contract.py",
    "scripts/ml/evaluate_e511_three_arm_endpoints.py",
    "scripts/ml/export_h1_mil_validation.py",
    "scripts/ml/fit_l1_cm5_encoder_fusion.py",
    "scripts/ml/pool_optimus_matched.py",
    "scripts/ml/run_e512_protected_density.py",
    "scripts/ml/run_e516_cross_scale_density.py",
    "scripts/ml/run_e520_h1_directional_loss.py",
    "scripts/ml/run_e521_l2_dropout_expectation.py",
    "scripts/ml/run_e523_h1_density_exposure.py",
    "scripts/ml/run_e526_accession_transfer.py",
    "scripts/ml/run_e527_h1_mask_corroboration.py",
    "scripts/ml/run_h1_l1_cap_ridge.py",
    LOCK,
    COMPILER,
    ENTRY.replace(".", "/") + ".py",
)


def render():
    e492.verify_pin(ROOT / LOCK, e536.compiler.binder.LOCK_SHA)
    e492.verify_pin(ROOT / COMPILER, COMPILER_SHA)
    if set(MOUNTS) != set(e536.PROTECTED):
        raise ValueError("Fixed E536 mount paths differ from the worker allowlist")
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
            prefix + "scope": e536.SCOPE,
            prefix + "source-payload-sha256": digest,
            prefix + "compiler-sha256": COMPILER_SHA,
            prefix + "e180-manifest-sha256": e536.compiler.E180_MANIFEST_SHA,
            prefix + "output-file": str(e536.OUTPUT),
        },
        limits | {"ephemeral-storage": "2Gi"},
        settings,
        e492.bootstrap(command, tuple(parts), digest),
        None,
        "e536-coordinate-parity",
        resource_limits=limits,
    )
    job["spec"]["activeDeadlineSeconds"] = 1200
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] = True
    (container,) = pod["containers"]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": str(e536.PROTECTED[role]),
            "subPath": source,
            "readOnly": True,
        }
        for role, source in MOUNTS.items()
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
