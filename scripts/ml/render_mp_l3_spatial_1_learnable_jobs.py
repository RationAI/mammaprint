"""Render the two L3 spatial reruns from the sealed A40 envelope. Never submits them."""

import argparse
import base64
import gzip
import json
from hashlib import sha256

from scripts.ml import l3_a40_efficacy as fit
from scripts.ml import render_l3_a40_coordinate_shuffle_job as original
from scripts.ml import run_mp_l3_spatial_1_learnable as rerun


BASE = original.EVIDENCE / "mp-l3-spatial-transformer-mil-a40.job.json"
WORKER = "scripts/ml/run_mp_l3_spatial_1_learnable.py"
# Save the l3_spatial_pilot_result line of the PE rerun here.
PILOT_RESULT = (
    original.EVIDENCE / "mp-l3-spatial-transformer-mil-1-learnable-pilot.json"
)
PREFIX = "mammaprint.rationai.org/"


def passed_pilot(path):
    """The shuffle control needs a recipe that already learned on the real bags."""
    if not path.is_file():
        raise FileNotFoundError(
            "Run the MP-L3-SPATIAL-TRANSFORMER-MIL-1 pilot and save its "
            f"l3_spatial_pilot_result as {path.name} first"
        )
    raw = path.read_bytes()
    result = json.loads(raw)
    if result["experiment"] != rerun.CONTRASTS["pe"]["experiment"]:
        raise ValueError(f"{path.name} is not a result of the PE rerun")
    if result["training_change"] != rerun.TRAINING_CHANGE:
        raise ValueError("The pilot used a different training recipe")
    if result["verdict"] not in ("pilot learned", "learned"):
        raise ValueError("The pilot did not learn, so the shuffle control cannot run")
    return sha256(raw).hexdigest()


def render(contrast, pilot_result=PILOT_RESULT):
    pilot_sha = passed_pilot(pilot_result) if contrast == "shuffle" else None
    raw = BASE.read_bytes()
    if sha256(raw).hexdigest() != original.BASE_SHA:
        raise ValueError("The archived PE manifest differs from the sealed reference")
    manifest = json.loads(raw)
    spec = manifest["spec"]
    pod = spec["template"]
    (init,), (trainer,) = pod["spec"]["initContainers"], pod["spec"]["containers"]
    (payload,) = [env for env in init["env"] if env["name"] == "E530_PAYLOAD_0"]
    members = json.loads(
        gzip.decompress(base64.b64decode(payload["value"], validate=True))
    )
    added = [WORKER, original.DATASET] if contrast == "shuffle" else [WORKER]
    members |= {path: (original.ROOT / path).read_text() for path in added}
    packed = gzip.compress(json.dumps(members, sort_keys=True).encode(), mtime=0)
    payload["value"] = base64.b64encode(packed).decode("ascii")
    if len(payload["value"]) > 72 * 1024:
        raise ValueError("Payload exceeds the existing envelope")

    name = rerun.job_name(contrast)
    annotations = manifest["metadata"]["annotations"]
    checksum = sha256(packed).hexdigest()
    init["args"][0] = original.replace_once(
        init["args"][0], annotations[PREFIX + "payload-sha256"], checksum
    )
    trainer["args"][0] = original.replace_once(
        trainer["args"][0], f"-m {fit.MODULE}", f"-m {rerun.__name__} {contrast}"
    )
    annotations |= {
        PREFIX + "payload-sha256": checksum,
        PREFIX + "scope": f"{contrast}-contrast-seed-0-pilot-then-seeds-1-2-if-learned",
        PREFIX + "base-manifest-sha256": original.BASE_SHA,
    }
    if pilot_sha:
        annotations[PREFIX + "pilot-result-sha256"] = pilot_sha
    manifest["metadata"]["name"] = pod["metadata"]["labels"]["app"] = name
    del spec["activeDeadlineSeconds"]
    for container in (init, trainer):
        for bounds in container["resources"].values():
            bounds.pop("ephemeral-storage", None)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contrast", choices=rerun.CONTRASTS)
    print(json.dumps(render(parser.parse_args().contrast), indent=2))


if __name__ == "__main__":
    main()
