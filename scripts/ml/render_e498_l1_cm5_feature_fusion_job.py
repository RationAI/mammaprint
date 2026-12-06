"""Render the offline-reviewed training-only E498 job on the existing E497 mounts."""

from __future__ import annotations

import argparse
import hashlib
import json

from scripts.ml.render_e492_nested_optimus_mitosis_job import (
    bootstrap,
    package_payload,
    verify_pin,
)
from scripts.ml.render_l1_cm5_encoder_fusion_job import (
    FILES,
    LIMITS,
    PACKAGE,
    PROJECT,
    REQUESTS,
    RUNTIME,
)
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    PAYLOAD_ENV,
    ROOT,
    _cpu_manifest,
)


JOB_NAME = "mammaprint-e498-l1-cm5-feature-fusion-20261206"
RETRY_JOB_NAME = "mammaprint-e498-l1-cm5-feature-fusion-20261206-r1"
OUTPUT = "20261206-e498-l1-cm5-feature-fusion"
PARENT_JOB = "outputs/mask-error-driven-loop-20261205/l1-cm5-encoder-fusion/job.json"
PARENT_SHA = "090e377f0c4e6ecaac015b5d25ea9934c18c40978235e77f795ec02020bf69fb"
SCOPE = "original-training-oof-only"
FITTER = "scripts/ml/fit_e498_l1_cm5_feature_fusion.py"
BINDER = "scripts/ml/assemble_e492_train_inputs.py"
BINDER_SHA = "72e1dab172a9ac52b5ee5e9373f2f358d15111d546ffbf5c7d467940b83af803"
SOURCE_LOCK = "outputs/mask-error-driven-loop-20261205/e492-training-source-lock.json"
SOURCE_LOCK_SHA = "d38b1a557b5cf27c5ba555e8456228bb39718efdf4a418abb4d6650c13d2a005"
PARITY_TABLE = (
    "outputs/mask-error-driven-loop-20261205/"
    "fit-review-20261206-side/results/e90-l1-optimus/metrics.csv"
)
PARITY_SHA = "1ef3b87b3aa442c706ee11d5eb3d1ec81ea347171fef71e9ba33b6fc3b7a8787"
SOURCE_FILES = (
    *PACKAGE,
    "scripts/ml/fit_optimus_l1_benchmark.py",
    "scripts/ml/fit_l1_cm5_encoder_fusion.py",
    "scripts/ml/e147_cluster_feature_contract.py",
    "scripts/ml/run_e492_protected_fit.py",
    "scripts/ml/run_e498_protected_fit.py",
    BINDER,
    FITTER,
    SOURCE_LOCK,
    PARITY_TABLE,
)


def render(fitter_sha: str, *, retry_1: bool = False) -> dict:
    for path, digest in (
        (FITTER, fitter_sha),
        (BINDER, BINDER_SHA),
        (PARENT_JOB, PARENT_SHA),
        (SOURCE_LOCK, SOURCE_LOCK_SHA),
        (PARITY_TABLE, PARITY_SHA),
    ):
        verify_pin(ROOT / path, digest)
    parent = json.loads((ROOT / PARENT_JOB).read_bytes())
    parent_pod = parent["spec"]["template"]["spec"]
    parent_container = parent_pod["containers"][0]
    mounts = [
        {
            "name": "results",
            "mountPath": f"/fit-input/{filename}",
            "subPath": source,
            "readOnly": True,
        }
        for filename, source, _ in FILES.values()
    ] + [
        {"name": "results", "mountPath": "/fit-output", "subPath": PROJECT},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    if mounts != parent_container["volumeMounts"] or parent_container["resources"] != {
        "limits": LIMITS,
        "requests": REQUESTS,
    }:
        raise ValueError("The reviewed storage mounts or allocation differ from E497")
    pins = {
        name: {"path": f"/fit-input/{filename}", "sha256": digest}
        for name, (filename, _, digest) in FILES.items()
    }
    worker_config = {name: pins[name] for name in ("reference_roster", "data_mapping")}
    worker_config["cm5_pool"] = {name: pins[name] for name in ("pool", "pool_manifest")}
    config = json.dumps(worker_config, sort_keys=True)
    parts, payload_sha = package_payload(
        SOURCE_FILES, config, preserve_newlines=retry_1
    )
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in RUNTIME:
        command.extend(("--with", requirement))
    command.extend(
        (
            "python",
            "-m",
            "scripts.ml.run_e498_protected_fit",
            "--config",
            CONFIG_NAME,
            "--output",
            f"/fit-output/{OUTPUT}",
            "--scratch",
            "/scratch",
        )
    )
    env = {
        item["name"]: item["value"]
        for item in parent_container["env"]
        if not item["name"].startswith(PAYLOAD_ENV)
    }
    env.update(parts)
    prefix = "mammaprint.rationai.org/"
    job = _cpu_manifest(
        RETRY_JOB_NAME if retry_1 else JOB_NAME,
        {
            prefix + "target-context": CONTEXT,
            prefix + "source-payload-sha256": payload_sha,
            prefix + "input-config-sha256": hashlib.sha256(config.encode()).hexdigest(),
            prefix + "training-pool-sha256": pins["pool"]["sha256"],
            prefix + "output-root": f"/mnt/projects/{PROJECT}/{OUTPUT}",
            prefix + "scope": SCOPE,
            prefix + "fitter-sha256": fitter_sha,
            prefix + "matched-source-job-sha256": PARENT_SHA,
        },
        REQUESTS,
        env,
        bootstrap(command, tuple(parts), payload_sha),
        None,
        "e498-feature-fusion",
        resource_limits=LIMITS,
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = parent_pod["nodeSelector"]
    container = pod["containers"][0]
    container["securityContext"] = parent_container["securityContext"]
    container["volumeMounts"] = mounts
    if (
        container["image"] != parent_container["image"]
        or pod["volumes"] != parent_pod["volumes"]
    ):
        raise ValueError("The reviewed E497 image or volumes changed")
    return job


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fitter-sha256", required=True)
    parser.add_argument("--retry-1", action="store_true")
    args = parser.parse_args()
    print(json.dumps(render(args.fitter_sha256, retry_1=args.retry_1), indent=2))


if __name__ == "__main__":
    main()
