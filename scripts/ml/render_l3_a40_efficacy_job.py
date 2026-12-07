"""Render the offline L3 comparison from the verified E530 Job envelope."""

import argparse
import base64
import gzip
import json
from hashlib import sha256

from scripts.ml import l3_a40_efficacy as fit
from scripts.ml import l3_a40_pilot_configs as config
from scripts.ml import l3_a40_pilot_stage as stage
from scripts.ml import l3_a40_pilot_telemetry as telemetry
from scripts.ml import render_e530_l3_a40_pilot_job as pilot


PILOT_MANIFEST_SHA = "f0800f360bfb32e826520cf8e986d17e2f4c3b7330c0adb2347a90557cb89e2d"
SCOPE = "one-full-a40-six-serial-fits-three-paired-seeds-capped-at-30-train-val"
PAYLOAD_KEY = "E530_PAYLOAD_0"


def rendered_bytes(value):
    return (json.dumps(value, indent=2) + "\n").encode()


def replace_once(command, old, new):
    if command.count(old) != 1:
        raise ValueError(f"reviewed E530 command no longer contains one {old!r}")
    return command.replace(old, new, 1)


def render():
    manifest = pilot.render()
    if sha256(rendered_bytes(manifest)).hexdigest() != PILOT_MANIFEST_SHA:
        raise ValueError("the E530 envelope does not reproduce the approved bytes")
    spec = manifest["spec"]
    pod = spec["template"]
    settings = pod["spec"]
    (init,), (trainer,) = settings["initContainers"], settings["containers"]
    (payload,) = [env for env in init["env"] if env["name"].startswith("E530_PAYLOAD_")]
    if payload["name"] != PAYLOAD_KEY:
        raise ValueError("unexpected E530 payload envelope")
    body = base64.b64decode(payload["value"], validate=True)
    members = json.loads(gzip.decompress(body))
    added_path = "scripts/ml/l3_a40_efficacy.py"
    if added_path in members:
        raise ValueError("efficacy runner collides with a sealed E530 file")
    members[added_path] = (pilot.ROOT / added_path).read_text(encoding="utf-8")
    raw = gzip.compress(json.dumps(members, sort_keys=True).encode(), mtime=0)
    encoded = base64.b64encode(raw).decode("ascii")
    if len(encoded) > 72 * 1024:
        raise ValueError("efficacy payload exceeds the reviewed one-variable envelope")
    payload["value"] = encoded
    annotations = manifest["metadata"]["annotations"]
    payload_key = pilot.PREFIX + "payload-sha256"
    new_sha = sha256(raw).hexdigest()
    init["args"][0] = replace_once(init["args"][0], annotations[payload_key], new_sha)
    init["args"][0] = replace_once(
        init["args"][0], "scripts.ml.l3_a40_pilot_stage", f"{fit.MODULE} stage"
    )
    trainer["args"][0] = replace_once(
        trainer["args"][0], "scripts.ml.l3_a40_pilot_run", fit.MODULE
    )
    trainer["args"][0] = replace_once(
        trainer["args"][0],
        "unset MLFLOW_RUN_ID MLFLOW_EXPERIMENT_ID MLFLOW_EXPERIMENT_NAME",
        "unset MLFLOW_RUN_ID MLFLOW_EXPERIMENT_ID MLFLOW_EXPERIMENT_NAME MLFLOW_REGISTRY_URI",
    )
    for container in (init, trainer):
        container["env"].append({"name": "MLFLOW_DISABLE_TELEMETRY", "value": "true"})
    manifest["metadata"]["name"] = pod["metadata"]["labels"]["app"] = fit.JOB
    spec["activeDeadlineSeconds"] = fit.JOB_DEADLINE_SECONDS
    init["name"], trainer["name"] = "l3-stage", "l3-trainer"
    annotations[payload_key] = new_sha
    annotations[pilot.PREFIX + "scope"] = SCOPE
    annotations[pilot.PREFIX + "e530-whole-file-sha256"] = fit.FINGERPRINT

    scope = {
        "experiment": fit.EXPERIMENT,
        "status": "private_draft",
        "job": fit.JOB,
        "target": "kubas-cluster/rationai-jobs-ns",
        "manifest_sha256": sha256(rendered_bytes(manifest)).hexdigest(),
        "manifest_bytes": len(rendered_bytes(manifest)),
        "e530_manifest_sha256": PILOT_MANIFEST_SHA,
        "provenance": annotations,
        "embedded_files_sha256": {
            path: sha256(value.encode()).hexdigest() for path, value in members.items()
        },
        "image": trainer["image"],
        "node_selector": settings["nodeSelector"],
        "init_resources": init["resources"],
        "trainer_resources": trainer["resources"],
        "volumes": settings["volumes"],
        "init_mounts": init["volumeMounts"],
        "trainer_mounts": trainer["volumeMounts"],
        "timeout_seconds": {
            "init": fit.INIT_TIMEOUT_SECONDS,
            "per_fit": fit.FIT_TIMEOUT_SECONDS,
            "job": spec["activeDeadlineSeconds"],
            "command_kill_grace": fit.KILL_GRACE_SECONDS,
            "pod_termination_grace": settings["terminationGracePeriodSeconds"],
        },
        "backoff_limit": spec["backoffLimit"],
        "job_ttl_seconds": spec["ttlSecondsAfterFinished"],
        "fit_order": [
            {"id": fit.fit_id(seed, arm), "seed": seed, "pe_scale": config.ARMS[arm]}
            for seed, arm in fit.FIT_ORDER
        ],
        "max_concurrent_fits": 1,
        "max_epochs": fit.MAX_EPOCHS,
        "early_stopping_patience": 10,
        "staged_files": 1_734,
        "staged_bytes": stage.EXPECTED_BYTES,
        "whole_file_fingerprints_sha256": fit.FINGERPRINT,
        "optimizer_updates_per_epoch": 1_429,
        "validation_batches_per_epoch": 305,
        "fp32_policy": telemetry.FP32_POLICY,
        "cuda_and_nvml_peak_ceiling_percent": 80,
        "epoch_metrics": ["valid/loss", "valid/mse", "valid/mae", "valid/spearman"],
        "checkpoint_rule": "first minimum valid/loss, one checkpoint per fit",
        "primary_endpoint": "paired MAE differences at the selected checkpoint",
        "tracker": config.TRACKING_URI,
        "tracker_artifact_root": fit.ARTIFACT_ROOT,
        "mlflow_usage_telemetry": False,
        "checkpoint_custody": "Job-local scratch",
        "external_output": "sanitized aggregate Kubernetes logs only",
        "test_split": False,
        "vcs_credential_container": init["name"],
        "cluster_access": False,
        "protected_input_reads_at_render": False,
        "submitted": False,
    }
    return manifest, scope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scope", action="store_true", help="print the exact scope instead"
    )
    args = parser.parse_args()
    manifest, scope = render()
    print(json.dumps(scope if args.scope else manifest, indent=2))


if __name__ == "__main__":
    main()
