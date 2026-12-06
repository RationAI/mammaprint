"""Render a protected E85/E86 ridge fit after its exact pool has completed."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from scripts.ml.pool_tiling_values_matched import (
    EMBED_DIM,
    ROSTER_SHA256,
    SPLIT_COUNTS,
    arm_metadata,
    load_plan,
)
from scripts.ml.render_e85_tiling_values_matched_jobs import (
    CARD_COMMIT,
    LOCK_SHA256,
    SCOPES,
    WORKER_SHA256,
)
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    IMAGE,
    NAMESPACE,
    REQUIREMENTS,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)


PROJECT = "mammaprint/magnification-mask-screen"
LOCK = (
    "outputs/mask-error-driven-loop-20261205/tiling-values-datasets/"
    "follow-up-input-lock.json"
)
MAPPING_SHA256 = "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"
L2_REFERENCE_SHA256 = "c31671815c2c1367b75be3a7fb581c323504ef7e6d527021f621d9a17884a387"
FIT_WORKER_SHA256 = "c8730358e4fe46fee192c0d774f3458fd5915a5f730203944f71ffc3f59a43ec"
LIMITS = {"cpu": "4", "memory": "4Gi"}
REQUESTS = LIMITS | {"ephemeral-storage": "4Gi"}
RUNTIME = (*REQUIREMENTS, "threadpoolctl==3.6.0", "requests==2.33.1", "pillow==12.1.1")
FITTER = "scripts.ml.fit_tiling_values_mask_pools"
WORKER_FILE = "scripts/ml/fit_tiling_values_mask_pools.py"
PACKAGE = (
    "ml/__init__.py",
    "ml/ridge_screening.py",
    "preprocessing/__init__.py",
    "preprocessing/slide_statistics.py",
    "scripts/ml/fit_magnification_mask_screen.py",
    WORKER_FILE,
    "scripts/ml/magnification_mask_policies.py",
    "scripts/ml/pool_l1_or_validation.py",
    "scripts/ml/pool_magnification_masks.py",
    "scripts/ml/record_families.py",
    "scripts/ml/run_l1_mask_pool_ridge.py",
    "scripts/ml/run_l1_or_validation.py",
    "scripts/ml/run_l2_cm5_assay_weighting.py",
    "scripts/ml/run_l2_cm5_epithelial_support.py",
    "scripts/ml/run_l2_cm5_kernel_probe.py",
    "scripts/ml/run_l2_cm5_mutils_surrogate.py",
    "scripts/ml/run_l2_cm5_outside_core_diagnostic.py",
    "scripts/ml/run_l2_cm5_score_shape.py",
    "scripts/ml/run_l2_cm5_soft_sign.py",
    "scripts/ml/run_l2_cm5_tile_dispersion.py",
)
INPUT_FILES = (
    ("/fit-input/roster.csv", f"{PROJECT}/20261204/report/roster.csv"),
    ("/fit-input/data_mapping.csv", "mammaprint/data_mapping.csv"),
    ("/fit-input/archived-l2-cm5.npz", f"{PROJECT}/20261204/l2/pooled.npz"),
)

PROTECTED = r"""set -euo pipefail
umask 077
output=$1
coverage_sha=$2
shift 2
if [[ -e "$output" || -L "$output" ]]; then
    printf '%s\n' 'The fit output already exists' >&2
    exit 1
fi
if [[ ! -f /fit-input/pool/coverage.csv || -L /fit-input/pool/coverage.csv ]] ||
    ! printf '%s  %s\n' "$coverage_sha" /fit-input/pool/coverage.csv | sha256sum --strict --status -c; then
    printf '%s\n' 'The pool coverage receipt failed verification' >&2
    exit 1
fi
if ! "$@" </dev/null >/scratch/fit.private.log 2>&1; then
    printf '%s\n' 'The protected grouped ridge fit failed' >&2
    exit 1
fi
if [[ ! -O "$output" || -L "$output" || $(stat -c '%a' "$output") != 700 ||
      ! -f "$output/manifest.json" || -L "$output/manifest.json" ]]; then
    printf '%s\n' 'The protected fit publication failed verification' >&2
    exit 1
fi
read -r digest _ < <(sha256sum "$output/manifest.json")
printf '{"status":"paired_mask_ridge_complete","fit_manifest_sha256":"%s"}\n' "$digest"
"""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_digest(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def scope_paths(scope):
    experiment, parent, _, _ = SCOPES[scope]
    prefix = f"{experiment}-{parent}"
    return (
        f"mammaprint-{prefix}-ridge-fit-20261206",
        f"{PROJECT}/20261205-{prefix}-matched",
        f"20261206-{prefix}-ridge-fit",
    )


def scope_plan(scope):
    _, _, stride, groups = SCOPES[scope]
    plan = load_plan(ROOT / LOCK, LOCK_SHA256, groups)
    if plan["card_commit"] != CARD_COMMIT or plan["stride"] != stride:
        raise ValueError("The pinned card commit or tile geometry changed")
    return plan


def check_producer(raw, pooled_sha, plan):
    receipt = json.loads(raw)
    if not is_digest(pooled_sha) or not is_digest(receipt.get("coverage_sha256")):
        raise ValueError("Expected exact lowercase SHA-256 pool and coverage digests")
    expected = {
        "schema_version": 1,
        "input_lock_sha256": LOCK_SHA256,
        "roster_sha256": ROSTER_SHA256,
        "card_commit": CARD_COMMIT,
        "worker_sha256": WORKER_SHA256,
        "groups": plan["groups"],
        "stride_pixels": plan["stride"],
        "embedding_dim": EMBED_DIM,
        "embedding_parity": "bitwise float32 equality at shared x/y",
        "split_counts": SPLIT_COUNTS,
        "inventory_checks": ["before_member_reads", "after_member_reads"],
        "pooled_sha256": pooled_sha,
        "qc_subset_checks": [
            {"uniform": uniform, "residual": residual}
            for residual, uniform in plan["nesting"]
        ],
    }
    for field, value in expected.items():
        if receipt.get(field) != value:
            raise ValueError(f"The producer receipt differs on {field}")
    covered = {}
    for actual, arm in zip(receipt["arms"], arm_metadata(plan), strict=True):
        counts = actual.get("covered_slides", {})
        if (
            actual != arm | {"covered_slides": counts}
            or set(counts) != set(SPLIT_COUNTS)
            or any(
                type(counts[split]) is not int or not 1 <= counts[split] <= size
                for split, size in SPLIT_COUNTS.items()
            )
        ):
            raise ValueError("The producer receipt has an invalid arm or coverage")
        if arm["role"] == "parent" and counts != SPLIT_COUNTS:
            raise ValueError("The original parent lacks full train/val coverage")
        if arm["role"] == "random" and counts != covered[arm["matched_child_arm_id"]]:
            raise ValueError("A random arm differs from its fixed child coverage")
        covered[arm["arm_id"]] = counts
    inventory = {
        (card, split): spec
        for card, source in plan["sources"].items()
        for split, spec in source["splits"].items()
    }
    for actual in receipt["inventory_receipts"]:
        spec = inventory.pop((actual["card"], actual["split"]), None)
        if spec is None or any(
            actual.get(field) != value for field, value in spec.items()
        ):
            raise ValueError(
                "The producer receipt differs from an exact archive inventory"
            )
    if inventory:
        raise ValueError("The producer receipt lacks a required archive inventory")
    return receipt


def proposal(scope):
    job, source, output = scope_paths(scope)
    children = len(scope_plan(scope)["children"])
    return {
        "kind": "local_proposal_not_a_kubernetes_resource",
        "scope": scope,
        "job_name": job,
        "context": CONTEXT,
        "namespace": NAMESPACE,
        "image": IMAGE,
        "pool": f"/mnt/projects/{source}",
        "output": f"/mnt/projects/{PROJECT}/{output}",
        "writable_mount": f"/mnt/projects/{PROJECT}",
        "requests": REQUESTS,
        "limits": LIMITS,
        "runtime_deadline": None,
        "storage_limit": None,
        "splits": SPLIT_COUNTS,
        "family_purged_grouped_folds": 5,
        "alpha": 100,
        "paired_family_bootstrap_draws": 1000,
        "pool_arms": 1 + 6 * children,
        "max_float32_pool_mean_bytes": (1 + 6 * children)
        * sum(SPLIT_COUNTS.values())
        * EMBED_DIM
        * 4,
        "child_comparisons": children,
        "production_producer_digests_available": False,
    }


def render(scope, producer_path, pooled_sha):
    producer = producer_path.read_bytes()
    receipt = check_producer(producer, pooled_sha, scope_plan(scope))
    if sha256((ROOT / WORKER_FILE).read_bytes()) != FIT_WORKER_SHA256:
        raise ValueError("The reviewed ridge fit worker has changed")

    job_name, source, output_name = scope_paths(scope)
    output = f"/fit-output/{output_name}"
    producer_sha = sha256(producer)
    coverage_sha = receipt["coverage_sha256"]
    config = json.dumps(
        {
            "pool": {"path": "/fit-input/pool/pooled.npz", "sha256": pooled_sha},
            "pool_manifest": {
                "path": "/fit-input/pool/manifest.json",
                "sha256": producer_sha,
            },
            "reference_roster": {"path": INPUT_FILES[0][0], "sha256": ROSTER_SHA256},
            "data_mapping": {"path": INPUT_FILES[1][0], "sha256": MAPPING_SHA256},
            "l2_reference": {"path": INPUT_FILES[2][0], "sha256": L2_REFERENCE_SHA256},
        },
        sort_keys=True,
    )
    payload, source_sha = _package_payload(PACKAGE, config)
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for dependency in RUNTIME:
        command.extend(("--with", dependency))
    command.extend(
        ("python", "-m", FITTER, "--config", CONFIG_NAME, "--output", output)
    )
    settings = _cpu_settings("4", payload, mlflow=False)
    settings.update(
        HOME="/scratch",
        PYTHONHASHSEED="20261205",
        PYTHONDONTWRITEBYTECODE="1",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        XDG_CACHE_HOME="/scratch/.cache",
    )
    annotations = {
        f"mammaprint.rationai.org/{label}": value
        for label, value in {
            "target-context": CONTEXT,
            "stage": "e85-e86-storage-local-matched-ridge",
            "scope": scope,
            "pool-producer-manifest-sha256": producer_sha,
            "pool-bundle-sha256": pooled_sha,
            "pool-coverage-sha256": coverage_sha,
            "fit-worker-sha256": FIT_WORKER_SHA256,
            "source-payload-sha256": source_sha,
            "input-config-sha256": sha256(config.encode()),
            "output-root": f"/mnt/projects/{PROJECT}/{output_name}",
        }.items()
    }
    job = _cpu_manifest(
        job_name,
        annotations,
        REQUESTS,
        settings,
        _worker_bootstrap(
            [
                "/bin/bash",
                "-c",
                PROTECTED,
                "matched-fit",
                output,
                coverage_sha,
                *command,
            ],
            source_sha,
            "/scratch/matched-fit",
        ),
        None,
        "matched-ridge-fit",
        resource_limits=LIMITS,
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {"name": "results", "mountPath": target, "subPath": path, "readOnly": True}
        for target, path in (("/fit-input/pool", source), *INPUT_FILES)
    ] + [
        {"name": "results", "mountPath": "/fit-output", "subPath": PROJECT},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=SCOPES, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--proposal", action="store_true")
    mode.add_argument("--producer-manifest", type=Path)
    parser.add_argument("--pooled-sha256")
    args = parser.parse_args()
    if args.proposal == (args.pooled_sha256 is not None):
        parser.error("--pooled-sha256 is required only with --producer-manifest")
    result = (
        proposal(args.scope)
        if args.proposal
        else render(args.scope, args.producer_manifest, args.pooled_sha256)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
