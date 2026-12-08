"""Render the sealed L3 efficacy envelope with the coordinate-control arms."""

import base64
import gzip
import json
from hashlib import sha256
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "outputs/experiment-overview/evidence"
BASE_SHA = "7d659e8ae7f51e5e6d4382462f12e9a8a235fab21b4c2853cc7d8b452405fa49"
JOB = "mammaprint-l3-a40-coordinate-shuffle"
EXPERIMENT = "MP-L3-SPATIAL-COORDINATE-SHUFFLE"
RUNNER = "scripts/ml/l3_a40_efficacy.py"
DATASET = "scripts/ml/l3_a40_coordinate_shuffle.py"
TARGET = "scripts.ml.l3_a40_coordinate_shuffle.CoordinateControlDataset"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Sealed source lacks one expected match: {old}")
    return source.replace(old, new, 1)


def control_runner(source):
    source = source.replace("pe-zero", "coords-true").replace(
        "pe-point-one", "coords-shuffled"
    )
    edits = (
        (
            'EXPERIMENT = "MP-L3-SPATIAL-TRANSFORMER-MIL"',
            f'EXPERIMENT = "{EXPERIMENT}"',
        ),
        ('JOB = "mammaprint-l3-a40-spatial-pe-comparison"', f'JOB = "{JOB}"'),
        (
            "pilot_config.arm_overrides(stage, admitted, digest, output, arm)",
            'pilot_config.arm_overrides(stage, admitted, digest, output, "pe-point-one")',
        ),
        ("old_dir = output / arm", 'old_dir = output / "pe-point-one"'),
        (
            'f"metadata.run_name=l3-a40-{arm}-seed-0"',
            '"metadata.run_name=l3-a40-pe-point-one-seed-0"',
        ),
        (
            "    require(replacements.keys() <= set(before),",
            f"""    for split in ("train", "val"):
        replacements[f"datamodule.{{split}}._target_={{pilot_config.DATASET}}"] = f"datamodule.{{split}}._target_={TARGET}"
    require(replacements.keys() <= set(before),""",
        ),
        (
            '        f"+logger.artifact_location={ARTIFACT_ROOT}",',
            """        f"+logger.artifact_location={ARTIFACT_ROOT}",
        *(
            override
            for split in ("train", "val")
            for override in (
                f"+datamodule.{split}.shuffle_coordinates={str(arm == 'coords-shuffled').lower()}",
                f"+datamodule.{split}.shuffle_fit_seed={seed}",
            )
        ),""",
        ),
        (
            "pilot_config.comparable(resolved, arm, *paths)",
            """pilot_config.comparable(resolved, "pe-point-one", *paths)
    for split in ("train", "val"):
        resolved["datamodule"][split].update(
            _target_=TARGET, shuffle_coordinates=arm == "coords-shuffled", shuffle_fit_seed=seed
        )""".replace("_target_=TARGET", f'_target_="{TARGET}"'),
        ),
        ("historical[arm][2:]", 'historical["pe-point-one"][2:]'),
        ('"paired_pe_on_minus_off"', '"paired_shuffled_minus_true"'),
    )
    for old, new in edits:
        source = replace_once(source, old, new)
    return source


def render():
    raw = (EVIDENCE / "mp-l3-spatial-transformer-mil-a40.job.json").read_bytes()
    if sha256(raw).hexdigest() != BASE_SHA:
        raise ValueError("The live efficacy manifest differs from the sealed reference")
    manifest = json.loads(raw)
    spec = manifest["spec"]
    pod = spec["template"]
    settings = pod["spec"]
    (init,), (trainer,) = settings["initContainers"], settings["containers"]
    (payload,) = [env for env in init["env"] if env["name"] == "E530_PAYLOAD_0"]
    members = json.loads(
        gzip.decompress(base64.b64decode(payload["value"], validate=True))
    )
    if DATASET in members:
        raise ValueError("Coordinate-control dataset collides with existing payload")
    members[RUNNER] = control_runner(members[RUNNER])
    compile(members[RUNNER], RUNNER, "exec")
    members[DATASET] = (ROOT / DATASET).read_text()
    raw = gzip.compress(json.dumps(members, sort_keys=True).encode(), mtime=0)
    payload["value"] = base64.b64encode(raw).decode("ascii")
    if len(payload["value"]) > 72 * 1024:
        raise ValueError("Payload exceeds the existing envelope")
    annotations = manifest["metadata"]["annotations"]
    (key,) = [key for key in annotations if key.endswith("/payload-sha256")]
    checksum = sha256(raw).hexdigest()
    init["args"][0] = replace_once(init["args"][0], annotations[key], checksum)
    annotations[key] = checksum
    prefix = key.removesuffix("payload-sha256")
    annotations[prefix + "scope"] = (
        "three-paired-seeds-fixed-pe-point-one-true-vs-shuffled"
    )
    annotations[prefix + "base-manifest-sha256"] = BASE_SHA
    manifest["metadata"]["name"] = pod["metadata"]["labels"]["app"] = JOB
    del spec["activeDeadlineSeconds"]
    for container in (init, trainer):
        container["resources"]["requests"].pop("ephemeral-storage", None)
        container["resources"]["limits"].pop("ephemeral-storage", None)
    return manifest


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
