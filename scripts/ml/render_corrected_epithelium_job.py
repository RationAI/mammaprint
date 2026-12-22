"""Derive a corrected-epithelium rerun from an archived CPU Job. Never submits it.

The rerun keeps the original image, resources, requirements, inputs and worker
source. It changes the Job name, the epithelium scores and the config entries
that the caller revises, such as the parent metrics to replay.
"""

import base64
import copy
import gzip
import hashlib
import json
import re
from pathlib import Path

import yaml

from scripts.ml.render_e636_test_followup_jobs import E636_REPLAY_NODE
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    ROOT,
    _package_payload,
)


PREFIX = "mammaprint.rationai.org/"
ENTRY = "scripts.ml.run_corrected_epithelium"
CARD = "configs/data/features/epithelium_probability_h1_l1_cm5.yaml"
PRIMARY_SCORE = "epithelium_area_p50"
INPUT = "/fit-input/epithelium-scores-{split}.private.parquet"
EVIDENCE = ROOT / "outputs/experiment-overview/evidence"
# Reruns replay the corrected parent, so these files exist only after it has run.
E565_1 = EVIDENCE / "e565-1-h1-epithelial-weighting-aggregate.json"
E636_1 = EVIDENCE / "e636-1-h1-panther-multiscale-epi-fcos-results.json"
COHORTS = ("grouped_oof_1428", "validation_304")


def pin_to_replay_node(job):
    """Run on the node of E636-1. A prototype refit elsewhere can miss its replay."""
    node = {"key": "metadata.name", "operator": "In", "values": [E636_REPLAY_NODE]}
    job["spec"]["template"]["spec"]["affinity"] = {
        "nodeAffinity": {
            "requiredDuringSchedulingIgnoredDuringExecution": {
                "nodeSelectorTerms": [{"matchFields": [node]}]
            }
        }
    }
    return job


def parent_result(path, experiment):
    """Load the verified aggregate of a corrected parent run."""
    if not path.is_file():
        raise FileNotFoundError(f"Run {experiment} and save {path.name} first")
    result = json.loads(path.read_bytes())
    if result["experiment"] != experiment:
        raise ValueError(f"{path.name} is not an {experiment} result")
    return result


def e565_witness(aggregate):
    """Corrected epithelial-mean metrics in the shape the E628 family replays."""
    return {
        cohort: {
            "arm_metrics": {
                "epithelial_weighted": {
                    metric: aggregate["cohorts"][cohort]["arm_metrics"][
                        "epithelial_weighted"
                    ][metric]
                    for metric in ("auroc", "index_mae")
                }
            }
        }
        for cohort in COHORTS
    }


def score_inputs(splits, card):
    """Return checksum-pinned score files and their read-only PVC mounts."""
    # The test scores stay pending until test use is approved, so they must not
    # block a development rerun.
    pending = [card["artifact_root"], *(card["artifacts"][split] for split in splits)]
    if "<run_id>" in json.dumps(pending):
        raise ValueError("Publish the corrected epithelium scores before rendering")
    root = Path(card["artifact_root"]).relative_to("/mnt/projects")
    files, mounts = {}, []
    for split in splits:
        artifact = card["artifacts"][split]
        path = INPUT.format(split=split)
        files[split] = {"path": path, "sha256": artifact["sha256"]}
        mounts.append(
            {
                "name": "results",
                "mountPath": path,
                "subPath": str(root / artifact["file"]),
                "readOnly": True,
            }
        )
    return files, mounts


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected {old!r} exactly once in the archived command")
    return text.replace(old, new)


def corrected_job(
    original,
    experiment,
    worker,
    name,
    *,
    splits=("train", "val"),
    revise=lambda config: config,
    score=PRIMARY_SCORE,
    annotations=None,
    card=None,
):
    """Rebuild ``original`` as ``experiment`` with corrected epithelium scores.

    ``annotations`` must override every archived annotation that ``revise`` makes
    stale, such as the SHA-256 of a replaced parent aggregate.
    """
    if len(name) > 61 or not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", name):
        raise ValueError("Invalid Kubernetes job name")
    card = card or yaml.safe_load((ROOT / CARD).read_text(encoding="utf-8"))
    files, mounts = score_inputs(splits, card)
    job = copy.deepcopy(original)
    old_name = job["metadata"]["name"]
    container = job["spec"]["template"]["spec"]["containers"][0]
    setting = next(item for item in container["env"] if item["name"] == PAYLOAD_ENV)
    archived = base64.b64decode(setting["value"], validate=True)
    sources = json.loads(gzip.decompress(archived))
    config = revise(json.loads(sources.pop(CONFIG_NAME)))
    config["rerun"] = {"experiment": experiment, "worker": worker}
    config["epithelium_scores"] = {"column": score, "files": files}
    config_text = json.dumps(config, sort_keys=True)
    setting["value"], payload_sha = _package_payload(
        (ENTRY.replace(".", "/") + ".py",), config_text, extra_files=sources
    )

    command = container["args"][0]
    command = replace_once(command, hashlib.sha256(archived).hexdigest(), payload_sha)
    command = replace_once(command, f"-m {worker} ", f"-m {ENTRY} ")
    container["args"] = [command.replace(old_name, name)]
    container["volumeMounts"] = mounts + container["volumeMounts"]
    job["metadata"]["name"] = name
    job["spec"]["template"]["metadata"]["labels"]["app"] = name
    job["metadata"]["annotations"] |= {
        PREFIX + "scope": f"{experiment.lower()}-corrected-epithelium",
        PREFIX + "rerun-of": old_name,
        PREFIX + "epithelium-score": score,
        PREFIX + "source-payload-sha256": payload_sha,
        PREFIX + "input-config-sha256": hashlib.sha256(
            config_text.encode()
        ).hexdigest(),
    }
    job["metadata"]["annotations"] |= annotations or {}
    return job
