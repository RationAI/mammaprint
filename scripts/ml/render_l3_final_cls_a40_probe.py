"""Render the full-A40 variant of the verified paired L3 memory probe offline."""

import argparse
import base64
import hashlib
import json
import subprocess
from pathlib import Path


EVIDENCE = Path("outputs/experiment-overview/evidence")
TEMPLATE = EVIDENCE / "mp-l3-transformer-mig24-final-cls-probe-20261207.json"
TEMPLATE_SHA = "162aa62d0997a3c6bb40f66b010acb6d877b7062405c8d82fe7cd6988e86eab3"
WORKER = Path(__file__).with_name("probe_l3_final_cls_a40.py")
JOB_NAME = "mp-l3-transformer-a40-final-cls-probe-20261207"
NVIDIA_RESOURCE = "nvidia.com/gpu"
SELECTOR = {"nvidia.com/gpu.product": "NVIDIA-A40"}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def render(template, worker):
    if digest(template) != TEMPLATE_SHA:
        raise ValueError("The verified L3 paired manifest has changed")
    manifest = json.loads(template)
    metadata = manifest["metadata"]
    metadata["name"] = JOB_NAME
    annotations = metadata["annotations"]
    prefix = "mammaprint.rationai.org/"
    annotations[prefix + "e524-worker-sha256"] = digest(worker)
    annotations[prefix + "gpu-profile"] = "NVIDIA-A40-full"
    template = manifest["spec"]["template"]
    template["metadata"]["labels"]["app"] = JOB_NAME
    spec = template["spec"]
    spec["nodeSelector"] = SELECTOR
    if spec.get("tolerations"):
        raise ValueError("The A40 placement has no tolerations")
    (container,) = spec["containers"]
    for key in ("requests", "limits"):
        resources = container["resources"][key]
        if resources.pop("nvidia.com/mig-2g.24gb") != "1":
            raise ValueError("The previous probe requested an unexpected device count")
        resources[NVIDIA_RESOURCE] = "1"
    args = container["args"]
    args[-2:] = [base64.b64encode(worker).decode("ascii"), digest(worker)]
    subprocess.run(["bash", "-n"], input=args[0].encode(), check=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    worker = WORKER.read_bytes()
    manifest = render(TEMPLATE.read_bytes(), worker)
    rendered = (json.dumps(manifest, indent=2) + "\n").encode()
    output.write_bytes(rendered)
    spec = manifest["spec"]
    (container,) = spec["template"]["spec"]["containers"]
    annotations = manifest["metadata"]["annotations"]
    prefix = "mammaprint.rationai.org/"
    receipt = {
        "manifest": output.name,
        "sha256": digest(rendered),
        "bytes": len(rendered),
        "template_sha256": TEMPLATE_SHA,
        "source_commit": annotations[prefix + "source-commit"],
        "candidate_commit": annotations[prefix + "e524-candidate-commit"],
        "overlay_sha256": annotations[prefix + "e524-model-overlay-sha256"],
        "worker_sha256": digest(worker),
        "target": "kubas-cluster/rationai-jobs-ns",
        "image": container["image"],
        "node_selector": spec["template"]["spec"]["nodeSelector"],
        "resources": container["resources"],
        "approved_profile": "full NVIDIA A40 only",
        "active_deadline_seconds": spec["activeDeadlineSeconds"],
        "backoff_limit": spec["backoffLimit"],
        "gpu_modes": ["dense", "cls"],
        "seconds_per_mode": 360,
        "kill_grace_seconds_per_mode": 15,
        "train_tiles": 10766,
        "eval_tiles": 7617,
        "dtype": "float32",
        "data_mounts": 0,
        "raw_bag_inputs": False,
        "runtime_first_block_backend_profiled": False,
        "gate": "both valid measured modes; candidate corrected allocator and per-device NVML peaks no more than 80% of actual CUDA visible memory",
    }
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
