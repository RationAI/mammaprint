"""Render the H-optimus-1 epithelial weighting CPU Job locally."""

import hashlib
import json

import yaml

from scripts.ml.render_e85_e86_storage_local_fit import PACKAGE, RUNTIME
from scripts.ml.render_l1_cm5_encoder_fusion_job import FILES
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    POOL_REQUIREMENTS,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)


JOB = "mammaprint-e565-h1-epithelial-weighting-20261210"
ENTRY = "scripts.ml.run_e565_h1_epithelial_weighting"
CARD = "configs/data/embedded/cancer_mask_5_h_optimus_1/l1.yaml"
CUSTODY = (
    "outputs/experiment-overview/evidence/h1-parse-residual90-aggregate-20261210.json"
)
WITNESS = "outputs/experiment-overview/evidence/e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json"
PREFIX = "mammaprint.rationai.org/"
SCRATCH = "/scratch/artifacts"


def render():
    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    recorded = json.loads((ROOT / WITNESS).read_bytes())
    custody = json.loads((ROOT / CUSTODY).read_bytes())["custody"]
    published = yaml.safe_load((ROOT / CARD).read_text())["uris"]
    uris = {split: published[split] for split in ("train", "val")}
    inventory = {}
    for split, uri in uris.items():
        receipt = dict(custody[split]["h1_split_archive_inventory"])
        if uri != receipt["uri"]:
            raise ValueError(f"{split} differs from the verified H1 parent archive")
        receipt["members"] = receipt.pop("files")
        inventory[split] = receipt
    config["archive"] = {"uris": uris, "inventory": inventory}
    config["baseline"] = {
        name: {
            metric: cohort["arm_metrics"]["h1_residual90"][metric]
            for metric in ("auroc", "index_mae")
        }
        for name, cohort in recorded["cohorts"].items()
    }
    config_text = json.dumps(config, sort_keys=True)
    paths = (
        *PACKAGE,
        "scripts/ml/fit_optimus_l1_benchmark.py",
        "scripts/ml/run_e563_h1_residual90_ridge.py",
        ENTRY.replace(".", "/") + ".py",
    )
    payload, archive_sha = _package_payload(paths, config_text)
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys((*RUNTIME, *POOL_REQUIREMENTS)):
        command.extend(("--with", requirement))
    command.extend(
        ("python", "-m", ENTRY, "--config", CONFIG_NAME, "--scratch", SCRATCH)
    )
    protected = (
        'if ! "$@" 2>/scratch/worker/e565.private.stderr; then '
        "printf '%s\\n' 'E565 epithelial weighting worker failed.' >&2; exit 1; fi"
    )
    settings = _cpu_settings("4", payload, mlflow=True)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
    )
    job = _cpu_manifest(
        JOB,
        {
            PREFIX + "target-context": CONTEXT,
            PREFIX + "scope": "e565-h1-l1-cm5-residual90-weighting-development-only",
            PREFIX + "source-payload-sha256": archive_sha,
            PREFIX + "input-config-sha256": hashlib.sha256(
                config_text.encode()
            ).hexdigest(),
            PREFIX + "output": "aggregate-json-stdout",
        },
        {"cpu": "4", "memory": "8Gi"},
        settings,
        _worker_bootstrap(
            ["/bin/bash", "-c", protected, JOB, *command], archive_sha, SCRATCH
        ),
        None,
        "e565-epithelial-weighting",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] = True
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": f"/fit-input/{filename}",
            "subPath": source,
            "readOnly": True,
        }
        for filename, source, _ in inputs.values()
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
